//! Optional host-side `EPContext` disk cache keyed by a deterministic
//! `(graph topology + resolved static shapes + initializer digest + plugin identity/options)`
//! SHA-256 fingerprint.
//!
//! Serialization, deserialization, and hardware/SDK compatibility verification
//! (`GetCompiledModelCompatibilityInfo` / `ValidateCompiledModelCompatibilityInfo`)
//! remain owned by the execution provider itself; this module only manages
//! cache-path naming and lookup.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use nxrt_ep_api::abi::{NativePluginSpec, PluginLibrary, PluginModelCompatibility};
use nxrt_ep_api::{SharedWeightGroup, WeightId};
use nxrt_ir::{Attribute, Dim, Graph, WeightRef};
use nxrt_loader::WeightStore;
use prost::Message;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::error::{Result, SessionError};

const CACHE_SCHEMA_TAG: &[u8] = b"nxrt-epcontext-cache-v5";
const GROUP_MANIFEST_SCHEMA_VERSION: u32 = 1;

static MANIFEST_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Stable 64-hex-character SHA-256 fingerprint identifying one compiled
/// `(model, static shape profile, plugin EP)` artifact.
///
/// Validated at every construction and deserialization boundary so a malformed
/// manifest can never smuggle path separators or traversal segments into the
/// cache root.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct EpContextCacheKey {
    hex: String,
}

impl EpContextCacheKey {
    pub fn as_str(&self) -> &str {
        &self.hex
    }

    /// Parse and validate a 64-character hexadecimal SHA-256 cache key.
    pub fn from_hex(hex: impl AsRef<str>) -> Result<Self> {
        let raw = hex.as_ref();
        if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SessionError::Internal(format!(
                "invalid EPContextCacheKey {raw:?}: expected exactly 64 hexadecimal characters; reject malformed or untrusted cache manifest keys"
            )));
        }
        Ok(Self {
            hex: raw.to_ascii_lowercase(),
        })
    }
}

impl Serialize for EpContextCacheKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Repr<'a> {
            hex: &'a str,
        }
        Repr { hex: &self.hex }.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EpContextCacheKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Repr {
            hex: String,
        }
        let repr = Repr::deserialize(deserializer)?;
        Self::from_hex(&repr.hex).map_err(serde::de::Error::custom)
    }
}

/// One profile entry inside an [`EpContextGroupManifest`] (e.g., `ar64`, `ar1`,
/// `ar128`, or a LoRA/speculative sibling profile).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpContextProfileEntry {
    /// Human-readable profile name (e.g., `"prefill-ar64"`, `"decode-ar1"`).
    pub profile_name: String,
    /// Deterministic SHA-256 cache key of this profile.
    pub cache_key: EpContextCacheKey,
    /// Compiled `*_ctx.onnx` model file path.
    pub ctx_onnx_path: PathBuf,
    /// Paired `.compat` sidecar path.
    pub compat_path: PathBuf,
    /// Plugin EP provider name that produced this compiled artifact.
    pub plugin_provider: String,
    /// Sorted content [`WeightId`] hex digests referenced by this profile.
    #[serde(default)]
    pub weight_ids: Vec<String>,
    /// Unix timestamp (seconds) when this profile was registered.
    pub added_at_unix_secs: u64,
}

/// Group-level on-disk manifest tracking multiple shape/sibling profiles that
/// share weights (and optionally a multi-graph shared binary context) under one
/// [`EpContextDiskCache`].
///
/// Supports incremental addition: registering a new profile (e.g. `ar128`)
/// preserves every existing profile (`ar64`, `ar1`) without invalidating them.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EpContextGroupManifest {
    pub schema_version: u32,
    pub group_id: String,
    /// Sorted union of content [`WeightId`] hex digests across all profiles in
    /// this group.
    #[serde(default)]
    pub shared_weight_ids: Vec<String>,
    /// Optional shared multi-graph compiled binary context path (e.g., a
    /// `QnnContext`-style weight-sharing binary).
    #[serde(default)]
    pub shared_context_blob_path: Option<PathBuf>,
    /// Profiles keyed by `profile_name` for deterministic incremental updates.
    #[serde(default)]
    pub profiles: BTreeMap<String, EpContextProfileEntry>,
}

impl EpContextGroupManifest {
    pub fn new(group_id: impl Into<String>) -> Self {
        Self {
            schema_version: GROUP_MANIFEST_SCHEMA_VERSION,
            group_id: group_id.into(),
            shared_weight_ids: Vec::new(),
            shared_context_blob_path: None,
            profiles: BTreeMap::new(),
        }
    }

    /// Incrementally add or update one profile without disturbing other
    /// profiles in the manifest.
    pub fn upsert_profile(&mut self, profile: EpContextProfileEntry) {
        self.profiles.insert(profile.profile_name.clone(), profile);
        let mut union = BTreeSet::new();
        for entry in self.profiles.values() {
            for wid in &entry.weight_ids {
                union.insert(wid.clone());
            }
        }
        self.shared_weight_ids = union.into_iter().collect();
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn sanitize_group_filename(group_id: &str) -> String {
    let mut h = Sha256::new();
    h.update(group_id.as_bytes());
    let digest = h.finalize();
    let prefix: String = group_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect();
    let short_hash = encode_hex(&digest[..8]);
    if prefix.is_empty() {
        format!("group_{short_hash}.manifest.json")
    } else {
        format!("group_{prefix}_{short_hash}.manifest.json")
    }
}

/// Write to a unique temporary sibling file and atomically replace `path`.
/// Caller must hold the manifest lock when performing read-merge-write updates.
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(parent) = parent {
        std::fs::create_dir_all(parent).map_err(|e| {
            SessionError::Internal(format!(
                "failed to create EPContext cache directory '{}': {e}",
                parent.display()
            ))
        })?;
    }
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("manifest");
    let tmp_name = format!(".{file_name}.tmp.{}.{seq}", std::process::id());
    let tmp = match parent {
        Some(p) => p.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };
    std::fs::write(&tmp, bytes).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        SessionError::Internal(format!(
            "failed to write temporary EPContext cache file '{}': {e}",
            tmp.display()
        ))
    })?;
    if let Err(err) = replace_file_atomically(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(SessionError::Internal(format!(
            "failed to commit EPContext cache file '{}': {err}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn replace_file_atomically(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dst)
}

#[cfg(windows)]
fn replace_file_atomically(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    // On Windows, MoveFileExW with MOVEFILE_REPLACE_EXISTING replaces `dst`
    // atomically without unlinking `dst` on failure.
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    unsafe extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }
    let src_w: Vec<u16> = tmp.as_os_str().encode_wide().chain(Some(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(Some(0)).collect();
    let ok = unsafe {
        MoveFileExW(
            src_w.as_ptr(),
            dst_w.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(unix, windows)))]
fn replace_file_atomically(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dst)
}

/// On-disk file paths for one cache entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EpContextCacheEntry {
    /// Compiled `*_ctx.onnx` model file passed to `ep.context_file_path`.
    pub ctx_onnx_path: PathBuf,
    /// Optional sidecar storing the opaque string returned by
    /// `OrtEp::GetCompiledModelCompatibilityInfo`.
    pub compat_path: PathBuf,
}

fn remove_optional(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

/// The wrapper is the publication point. A plugin that supplies compatibility
/// data must never publish a wrapper after its sidecar failed to commit.
pub(super) fn publish_context(
    path: &Path,
    bytes: &[u8],
    compatibility: Option<&str>,
) -> Result<()> {
    let sidecar = compat_sidecar_path(path);
    if let Some(info) = compatibility {
        if !valid_compatibility(info) {
            return Err(SessionError::Internal(format!(
                "invalid plugin compatibility data for '{}': expected a nonempty string without NUL",
                path.display()
            )));
        }
        atomic_write(&sidecar, info.as_bytes())?;
    } else {
        remove_optional(&sidecar).map_err(|e| {
            SessionError::Internal(format!(
                "could not clear stale EPContext compatibility file '{}': {e}",
                sidecar.display()
            ))
        })?;
    }
    atomic_write(path, bytes)
}

fn valid_compatibility(info: &str) -> bool {
    !info.trim().is_empty() && !info.contains('\0')
}

/// A distributed artifact with an explicit validation requirement cannot
/// rely on the best-effort policy used by a local disk cache.
pub(super) fn require_compatible_plugin(
    plugin: Option<&crate::PluginExecutionProvider>,
    info: &str,
) -> Result<()> {
    let reject = |reason: &str| {
        nxrt_loader::LoaderError::EpContext(format!(
            "embedded context compatibility check failed ({reason}), select the matching plugin and device or rebuild from source"
        ))
    };
    if !valid_compatibility(info) {
        return Err(reject("expected nonempty plugin data without NUL").into());
    }
    let plugin = plugin.ok_or_else(|| reject("no primary plugin"))?;
    match plugin.library()?.validate_compiled_model_compatibility(
        plugin.spec().registration(),
        plugin.spec().device_type(),
        info,
    )? {
        PluginModelCompatibility::Optimal | PluginModelCompatibility::PreferRecompilation => Ok(()),
        PluginModelCompatibility::Unsupported => Err(reject("unsupported target").into()),
        PluginModelCompatibility::Unavailable => Err(reject("validator unavailable").into()),
    }
}

/// Unlock at the end of this lease. Closing one descriptor can leave
/// the lock live while a subprocess still holds a duplicate.
pub(super) struct CacheLock(std::fs::File);

impl Drop for CacheLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

pub(super) struct CacheReader<'a> {
    entry: &'a EpContextCacheEntry,
    lock: CacheLock,
}

impl CacheReader<'_> {
    /// Only a reader that actually probed this entry can attempt replacement.
    /// Withdraw the wrapper before the EP can replace any external blobs.
    /// Keep the exclusive file open through compilation and publication.
    pub(super) fn try_replace(self) -> Option<CacheLock> {
        self.lock.0.unlock().ok()?;
        self.lock.0.try_lock().ok()?;
        remove_optional(&self.entry.ctx_onnx_path).ok()?;
        Some(self.lock)
    }
}

impl EpContextCacheEntry {
    /// Lock a stable sibling: both the wrapper and its sidecar are replaced.
    /// Contention or unavailable locking bypasses this optional cache.
    pub(super) fn try_read(&self) -> Option<CacheReader<'_>> {
        let dir = self.ctx_onnx_path.parent()?;
        std::fs::create_dir_all(dir).ok()?;
        let path = dir.join("context.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .or_else(|_| std::fs::File::open(path))
            .ok()?;
        file.try_lock_shared().ok()?;
        Some(CacheReader {
            entry: self,
            lock: CacheLock(file),
        })
    }

    fn compatible(&self, validate: impl FnOnce(&str) -> Option<PluginModelCompatibility>) -> bool {
        match std::fs::symlink_metadata(&self.compat_path) {
            Err(e) => return e.kind() == std::io::ErrorKind::NotFound,
            Ok(meta) if !meta.is_file() => return false,
            Ok(_) => {}
        }
        let Ok(info) = std::fs::read_to_string(&self.compat_path) else {
            return false;
        };
        // The EP owns the string. Preserve its bytes, including whitespace.
        valid_compatibility(&info)
            && matches!(
                validate(&info),
                Some(
                    PluginModelCompatibility::Optimal
                        | PluginModelCompatibility::PreferRecompilation
                        | PluginModelCompatibility::Unavailable
                )
            )
    }
}

/// Outcome of probing [`EpContextDiskCache`] before compiling a session.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EpContextCacheLookup {
    /// A cached `*_ctx.onnx` exists and passed EP compatibility validation.
    Hit(PathBuf),
    /// No compatible cached entry exists; compile and write to `entry`.
    Miss(EpContextCacheEntry),
}

/// Return the `.compat` sidecar path paired with a compiled `*_ctx.onnx` file.
pub fn compat_sidecar_path(ctx_onnx_path: &Path) -> PathBuf {
    let mut os = ctx_onnx_path.as_os_str().to_os_string();
    os.push(".compat");
    PathBuf::from(os)
}

/// EP-agnostic on-disk cache directory for precompiled `EPContext` models.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EpContextDiskCache {
    root: PathBuf,
}

impl EpContextDiskCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn entry(&self, key: &EpContextCacheKey) -> EpContextCacheEntry {
        // Isolate every cache key in its own subdirectory so plugin-written
        // sidecars (e.g. `<fused_node_name>.ctx` or `*_qnn.bin`) cannot collide
        // across distinct specializations such as AR-N prefill vs AR-1 decode.
        let entry_dir = self.root.join(key.as_str());
        let ctx_onnx_path = entry_dir.join("model_ctx.onnx");
        let compat_path = compat_sidecar_path(&ctx_onnx_path);
        EpContextCacheEntry {
            ctx_onnx_path,
            compat_path,
        }
    }

    /// Probe the cache for `key`. When a `.compat` sidecar is present and
    /// `plugin` implements `ValidateCompiledModelCompatibilityInfo`, delegates
    /// hardware/driver/SDK compatibility checks directly to the EP.
    /// A present sidecar requires a plugin and readable compatibility data.
    /// Device profiles register hardware before validation without creating
    /// an execution instance. A registration error or a negative verdict
    /// means a cache miss. A missing validator on a loaded EP defers to its
    /// compile callback.
    /// This path is a snapshot. SessionBuilder holds the entry through reload.
    pub fn lookup(
        &self,
        key: &EpContextCacheKey,
        plugin: Option<&PluginLibrary>,
        registration: Option<&CStr>,
        device_type: nxrt_ir::DeviceType,
    ) -> EpContextCacheLookup {
        let entry = self.entry(key);
        if entry.ctx_onnx_path.is_file()
            && entry.compatible(|info| {
                plugin?
                    .validate_compiled_model_compatibility(registration, device_type, info)
                    .ok()
            })
        {
            EpContextCacheLookup::Hit(entry.ctx_onnx_path)
        } else {
            EpContextCacheLookup::Miss(entry)
        }
    }

    /// Path to the on-disk JSON manifest for a [`SharedWeightGroup`].
    pub fn group_manifest_path(&self, group_id: &str) -> PathBuf {
        self.root.join(sanitize_group_filename(group_id))
    }

    /// Load an existing group manifest from disk, or `Ok(None)` if none exists yet.
    pub fn load_group_manifest(&self, group_id: &str) -> Result<Option<EpContextGroupManifest>> {
        let path = self.group_manifest_path(group_id);
        if !path.is_file() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path).map_err(|e| {
            SessionError::Internal(format!(
                "failed to read EPContext group manifest '{}': {e}",
                path.display()
            ))
        })?;
        let manifest: EpContextGroupManifest = serde_json::from_str(&text).map_err(|e| {
            SessionError::Internal(format!(
                "invalid EPContext group manifest JSON at '{}': {e}; remove the corrupt manifest to rebuild",
                path.display()
            ))
        })?;
        Ok(Some(manifest))
    }

    /// Incrementally register a compiled profile in `group_id`'s manifest
    /// without invalidating previously cached sibling profiles.
    ///
    /// Serializes the full read-merge-write transaction across both threads
    /// (in-process mutex) and processes (advisory lock on `<manifest>.lock`) so
    /// concurrent session builds never overwrite each other's profiles.
    pub fn register_group_profile(
        &self,
        group_id: &str,
        profile: EpContextProfileEntry,
        shared_context_blob_path: Option<PathBuf>,
    ) -> Result<EpContextGroupManifest> {
        let manifest_path = self.group_manifest_path(group_id);
        if let Some(parent) = manifest_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                SessionError::Internal(format!(
                    "failed to create EPContext cache directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        let _in_proc_guard = MANIFEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut lock_os = manifest_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let lock_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| {
                SessionError::Internal(format!(
                    "failed to open EPContext group manifest lock '{}': {e}",
                    lock_path.display()
                ))
            })?;
        lock_file.lock().map_err(|e| {
            SessionError::Internal(format!(
                "failed to acquire exclusive lock on EPContext group manifest '{}': {e}",
                lock_path.display()
            ))
        })?;

        let _lock = CacheLock(lock_file);
        let mut manifest = self
            .load_group_manifest(group_id)?
            .unwrap_or_else(|| EpContextGroupManifest::new(group_id));
        if let Some(blob) = shared_context_blob_path {
            manifest.shared_context_blob_path = Some(blob);
        }
        manifest.upsert_profile(profile);
        let json = serde_json::to_string_pretty(&manifest).map_err(|e| {
            SessionError::Internal(format!(
                "failed to serialize EPContext group manifest for '{group_id}': {e}"
            ))
        })?;
        atomic_write(&manifest_path, json.as_bytes())?;
        Ok(manifest)
    }

    /// Look up one named profile from `group_id`'s manifest and verify its
    /// cached `*_ctx.onnx` + optional `.compat` sidecar via the EP.
    pub fn lookup_group_profile(
        &self,
        group_id: &str,
        profile_name: &str,
        plugin: Option<&PluginLibrary>,
        registration: Option<&CStr>,
        device_type: nxrt_ir::DeviceType,
    ) -> Result<Option<EpContextCacheLookup>> {
        let Some(manifest) = self.load_group_manifest(group_id)? else {
            return Ok(None);
        };
        let Some(entry) = manifest.profiles.get(profile_name) else {
            return Ok(None);
        };
        Ok(Some(self.lookup(
            &entry.cache_key,
            plugin,
            registration,
            device_type,
        )))
    }

    /// Compute the deterministic model fingerprint using exact verified SHA-256
    /// content digests cached on `WeightStore` and `shared_group` (keyed by
    /// immutable process-unique external mapping IDs and live `Arc<TensorData>`
    /// owners). Never reopens pathnames or substitutes partial-window heuristics,
    /// eliminating TOCTOU and silent collision risks while skipping redundant
    /// multi-GB re-hashing across sibling sessions and warm profile builds.
    pub fn compute_fingerprint_with_group(
        &self,
        graph: &Graph,
        weights: &WeightStore,
        plugin: &NativePluginSpec,
        shared_group: Option<&SharedWeightGroup>,
    ) -> Result<EpContextCacheKey> {
        compute_model_fingerprint_inner(graph, weights, plugin, shared_group)
    }
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_bytes(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn hash_dim(h: &mut Sha256, dim: &Dim) {
    match dim {
        Dim::Static(n) => {
            h.update([1u8]);
            h.update((*n as u64).to_le_bytes());
        }
        Dim::Symbolic(sym) => {
            h.update([2u8]);
            h.update(sym.0.to_le_bytes());
        }
    }
}

fn resolve_weight_digest(
    name: &str,
    weight: &WeightRef,
    weights: &WeightStore,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<[u8; 32]> {
    if matches!(weight, WeightRef::Unresolved { .. }) {
        return Err(SessionError::Internal(format!(
            "cannot fingerprint unresolved initializer '{name}'; bind external weights before computing EPContext cache key"
        )));
    }
    if let (Some(group), WeightRef::External { dims, .. }) = (shared_group, weight)
        && let Some((mapping_id, offset, length, dtype_onnx)) = weights.external_mapping_key(weight)
    {
        if let Some(wid) = group.cached_mapping_digest(mapping_id, offset, length, dtype_onnx, dims)
        {
            let digest = *wid.as_bytes();
            weights.record_verified_external_digest(weight, digest);
            return Ok(digest);
        }
        let digest = weights.content_digest(weight).ok_or_else(|| {
            SessionError::Internal(format!(
                "cannot fingerprint unbound external initializer '{name}'; bind external weights before computing EPContext cache key"
            ))
        })?;
        group.record_mapping_digest(
            mapping_id,
            offset,
            length,
            dtype_onnx,
            dims.clone(),
            WeightId::from_digest(digest),
        );
        return Ok(digest);
    }

    weights.content_digest(weight).ok_or_else(|| {
        SessionError::Internal(format!(
            "cannot fingerprint unbound external initializer '{name}'; bind external weights before computing EPContext cache key"
        ))
    })
}

/// Collect canonical sorted [`WeightId`]s for every bound initializer in `graph`.
pub fn collect_graph_weight_ids(graph: &Graph, weights: &WeightStore) -> Result<Vec<WeightId>> {
    let mut ids = BTreeSet::new();
    for (&vid, wref) in graph.initializers() {
        let name = graph.value(vid).name.as_deref().unwrap_or("<unnamed>");
        let digest = resolve_weight_digest(name, wref, weights, None)?;
        ids.insert(WeightId::from_digest(digest));
    }
    Ok(ids.into_iter().collect())
}
fn hash_attr(
    h: &mut Sha256,
    attr: &Attribute,
    weights: &WeightStore,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<()> {
    match attr {
        Attribute::Int(v) => {
            h.update([1u8]);
            h.update(v.to_le_bytes());
        }
        Attribute::Ints(vs) => {
            h.update([2u8]);
            h.update((vs.len() as u64).to_le_bytes());
            for v in vs {
                h.update(v.to_le_bytes());
            }
        }
        Attribute::Float(v) => {
            h.update([3u8]);
            h.update(v.to_bits().to_le_bytes());
        }
        Attribute::Floats(vs) => {
            h.update([4u8]);
            h.update((vs.len() as u64).to_le_bytes());
            for v in vs {
                h.update(v.to_bits().to_le_bytes());
            }
        }
        Attribute::String(s) => {
            h.update([5u8]);
            hash_bytes(h, s);
        }
        Attribute::Strings(ss) => {
            h.update([6u8]);
            h.update((ss.len() as u64).to_le_bytes());
            for s in ss {
                hash_bytes(h, s);
            }
        }
        Attribute::Tensor(t) => {
            h.update([7u8]);
            hash_tensor_data(h, t);
        }
        Attribute::Graph(sub) => {
            h.update([8u8]);
            hash_graph_body(h, sub, weights, shared_group)?;
        }
        Attribute::Graphs(subs) => {
            h.update([9u8]);
            h.update((subs.len() as u64).to_le_bytes());
            for sub in subs {
                hash_graph_body(h, sub, weights, shared_group)?;
            }
        }
        _ => {
            h.update([99u8]);
            hash_str(h, &format!("{attr:?}"));
        }
    }
    Ok(())
}

fn hash_tensor_data(h: &mut Sha256, t: &nxrt_ir::TensorData) {
    h.update((t.dtype.to_onnx() as u32).to_le_bytes());
    h.update((t.dims.len() as u64).to_le_bytes());
    for &d in &t.dims {
        h.update((d as u64).to_le_bytes());
    }
    hash_bytes(h, t.data.as_slice());
    h.update((t.strings.len() as u64).to_le_bytes());
    for s in t.strings.iter() {
        hash_bytes(h, s);
    }
}

fn hash_file_identity(h: &mut Sha256, path: &Path) {
    hash_str(h, &path.to_string_lossy());
    if let Ok(meta) = std::fs::metadata(path) {
        h.update(meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified()
            && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
        {
            h.update(dur.as_nanos().to_le_bytes());
        }
    }
}

fn hash_value_ref(h: &mut Sha256, graph: &Graph, vid: nxrt_ir::ValueId) {
    h.update(vid.0.to_le_bytes());
    let val = graph.value(vid);
    hash_str(h, val.name.as_deref().unwrap_or(""));
    // Preserve recursive types, nominal state identity and absent rank.
    // Tensor inference can specialize a declaration without replacing it.
    if let Some(ty) = nxrt_loader::encoder::value_info_type(graph, vid) {
        h.update([1]);
        hash_bytes(h, &ty.encode_to_vec());
    } else {
        h.update([0]);
    }
    h.update([
        val.tensor_dtype().is_some() as u8,
        val.tensor_shape().is_some() as u8,
    ]);
    h.update((val.dtype().to_onnx() as u32).to_le_bytes());
    h.update((val.shape().len() as u64).to_le_bytes());
    for dim in val.shape() {
        hash_dim(h, dim);
    }
}

pub(super) fn has_context(graph: &Graph) -> bool {
    graph
        .nodes()
        .values()
        .any(|n| nxrt_ir::is_ep_context_op(&n.op_type, n.domain()))
}

/// Check the decoded artifact before provider preparation. Arena and symbol
/// IDs are graph-local. Match ordered declarations and the equality relation
/// across *both* inputs and outputs after dimension specialization.
pub(super) fn restore_boundary(source: &Graph, cached: &mut Graph) -> Result<()> {
    let mut forward = HashMap::new();
    let mut reverse = HashMap::new();
    let mut same_dim = |(a, b): (&Dim, &Dim)| match (a, b) {
        (Dim::Symbolic(x), Dim::Symbolic(y)) => {
            *forward.entry(*x).or_insert(*y) == *y && *reverse.entry(*y).or_insert(*x) == *x
        }
        _ => a == b,
    };
    let matches = |(left, right): (&[nxrt_ir::ValueId], &[nxrt_ir::ValueId])| {
        left.len() == right.len()
            && left.iter().zip(right).all(|(&x, &y)| {
                let a = source.value(x);
                let b = cached.value(y);
                a.name == b.name
                    && a.tensor_dtype() == b.tensor_dtype()
                    && a.rank() == b.rank()
                    && nxrt_loader::encoder::value_info_type(source, x)
                        == nxrt_loader::encoder::value_info_type(cached, y)
                    && a.shape().iter().zip(b.shape()).all(&mut same_dim)
            })
    };
    if !has_context(cached)
        || ![
            (source.inputs(), cached.inputs()),
            (source.outputs(), cached.outputs()),
        ]
        .into_iter()
        .all(matches)
    {
        return Err(nxrt_loader::LoaderError::EpContext(
            "compiled wrapper is missing EPContext or has a different input/output contract, recompile from the source graph".into()
        ).into());
    }
    for (port, axis) in source.varying_boundary_extents() {
        cached.declare_varying_boundary_extent(port, axis);
    }
    Ok(())
}

fn hash_graph_body(
    h: &mut Sha256,
    graph: &Graph,
    weights: &WeightStore,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<()> {
    // 1. IR version, model metadata properties, & opset imports (sorted).
    h.update(graph.ir_version.unwrap_or(0).to_le_bytes());
    h.update((graph.model_metadata_props.len() as u64).to_le_bytes());
    for prop in graph.model_metadata_props.iter() {
        hash_str(h, &prop.key);
        hash_str(h, &prop.value);
    }
    let mut opsets: Vec<(&String, &u64)> = graph.opset_imports().iter().collect();
    opsets.sort_by_key(|(domain, _)| domain.as_str());
    h.update((opsets.len() as u64).to_le_bytes());
    for (domain, version) in opsets {
        hash_str(h, domain);
        h.update(version.to_le_bytes());
    }

    // 2. Graph inputs & outputs (including canonical ValueId & resolved static shapes).
    let mut axes: Vec<_> = graph.varying_boundary_extents().collect();
    axes.sort_unstable();
    h.update((axes.len() as u64).to_le_bytes());
    for (port, axis) in axes {
        hash_str(h, port);
        h.update((axis as u64).to_le_bytes());
    }
    for port_list in [graph.inputs(), graph.outputs()] {
        h.update((port_list.len() as u64).to_le_bytes());
        for &vid in port_list {
            hash_value_ref(h, graph, vid);
        }
    }

    // 3. Nodes in topological order (including canonical ValueId edges,
    //    effective opset, local version, overload, and subgraphs).
    let order = graph.topological_order()?;
    h.update((order.len() as u64).to_le_bytes());
    for nid in order {
        let node = graph.node(nid);
        h.update(nid.0.to_le_bytes());
        hash_str(h, node.domain());
        hash_str(h, &node.op_type);
        hash_str(h, &node.overload);
        hash_str(h, &node.name);
        h.update(node.version.unwrap_or(-1).to_le_bytes());
        h.update(graph.effective_opset(node).unwrap_or(0).to_le_bytes());
        h.update((node.inputs().len() as u64).to_le_bytes());
        for slot in node.inputs() {
            match slot {
                Some(vid) => {
                    h.update([1u8]);
                    hash_value_ref(h, graph, *vid);
                }
                None => h.update([0u8]),
            }
        }
        h.update((node.outputs().len() as u64).to_le_bytes());
        for slot in node.outputs() {
            match slot {
                Some(vid) => {
                    h.update([1u8]);
                    hash_value_ref(h, graph, *vid);
                }
                None => h.update([0u8]),
            }
        }
        let mut attrs: Vec<(&String, &Attribute)> = node.attributes.iter().collect();
        attrs.sort_by_key(|(k, _)| k.as_str());
        h.update((attrs.len() as u64).to_le_bytes());
        for (k, v) in attrs {
            hash_str(h, k);
            hash_attr(h, v, weights, shared_group)?;
        }
        let mut subs: Vec<(&nxrt_ir::GraphAttribute, &Graph)> = graph
            .subgraphs()
            .iter()
            .filter_map(|((owner, loc), sub)| (*owner == nid).then_some((loc, sub)))
            .collect();
        subs.sort_by_key(|(a, _)| *a);
        h.update((subs.len() as u64).to_le_bytes());
        for (loc, sub) in subs {
            hash_str(h, &loc.name);
            h.update(loc.index.map_or(u64::MAX, |i| i as u64).to_le_bytes());
            hash_graph_body(h, sub, weights, shared_group)?;
        }
    }

    // 4. Retained model-local function bodies (sorted by canonical key).
    let mut funcs: Vec<_> = graph.model_functions.iter().collect();
    funcs.sort_by_key(|(k, _)| (&k.domain, &k.name, &k.overload));
    h.update((funcs.len() as u64).to_le_bytes());
    for (key, func) in funcs {
        hash_str(h, &key.domain);
        hash_str(h, &key.name);
        hash_str(h, &key.overload);
        hash_str(h, &format!("{func:?}"));
    }

    // 5. Initializers (sorted by value name / ValueId), hashing their verified
    //    content SHA-256 digest (cached on `WeightStore` / optional disk index
    //    so warm sibling builds avoid re-reading multi-GB weights).
    let mut inits: Vec<(String, u32, &WeightRef)> = graph
        .initializers()
        .iter()
        .map(|(&vid, w)| {
            let name = graph.value(vid).name.clone().unwrap_or_default();
            (name, vid.0, w)
        })
        .collect();
    inits.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    h.update((inits.len() as u64).to_le_bytes());
    for (name, vid_raw, weight) in inits {
        h.update(vid_raw.to_le_bytes());
        hash_str(h, &name);
        match weight {
            WeightRef::Inline(t)
                if !t.strings.is_empty() || t.dtype == nxrt_ir::DataType::String =>
            {
                h.update([3u8]);
                hash_tensor_data(h, t);
            }
            WeightRef::Inline(_) => {
                h.update([1u8]);
                let digest = resolve_weight_digest(&name, weight, weights, shared_group)?;
                h.update(digest);
            }
            WeightRef::External { .. } => {
                h.update([2u8]);
                let digest = resolve_weight_digest(&name, weight, weights, shared_group)?;
                h.update(digest);
            }
            WeightRef::Unresolved { .. } => {
                return Err(SessionError::Internal(format!(
                    "cannot fingerprint unresolved initializer '{name}'; bind external weights before computing EPContext cache key"
                )));
            }
        }
    }
    Ok(())
}

/// Compute a deterministic SHA-256 cache key for `(graph, weights, plugin_spec)`.
///
/// The fingerprint covers the specialized graph topology, canonical SSA edges,
/// resolved static shapes, subgraphs, retained functions, verified content
/// digests of all bound initializers (cached in-memory on `WeightStore`),
/// plugin binary metadata, and effective session + pre-factory options
/// (ignoring `ep.context_*` cache-control keys).
pub fn compute_model_fingerprint(
    graph: &Graph,
    weights: &WeightStore,
    plugin: &NativePluginSpec,
) -> Result<EpContextCacheKey> {
    compute_model_fingerprint_inner(graph, weights, plugin, None)
}

fn compute_model_fingerprint_inner(
    graph: &Graph,
    weights: &WeightStore,
    plugin: &NativePluginSpec,
    shared_group: Option<&SharedWeightGroup>,
) -> Result<EpContextCacheKey> {
    let mut h = Sha256::new();
    h.update(CACHE_SCHEMA_TAG);

    hash_graph_body(&mut h, graph, weights, shared_group)?;

    // Target plugin identity & effective options (excluding ep.context_*).
    hash_str(&mut h, plugin.provider_name());
    hash_str(
        &mut h,
        plugin
            .registration()
            .and_then(|r| r.to_str().ok())
            .unwrap_or(""),
    );
    hash_str(&mut h, plugin.device_label());
    hash_str(&mut h, &format!("{:?}", plugin.contract()));
    hash_file_identity(&mut h, plugin.library());
    for (k, v) in plugin.options().iter() {
        if k.starts_with("ep.context_") {
            continue;
        }
        hash_str(&mut h, k);
        hash_str(&mut h, v);
    }
    h.update(b"pre_factory");
    for (k, v) in plugin.options().pre_factory_iter() {
        hash_str(&mut h, k);
        hash_str(&mut h, v);
    }

    let digest = h.finalize();
    Ok(EpContextCacheKey {
        hex: encode_hex(&digest),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::abi::{PluginPlacement, PluginSessionOptions};
    use nxrt_ir::{DataType, Node, NodeId, TensorData, static_shape};
    use std::sync::Arc;

    fn make_graph(seq_len: usize, weight_val: f32) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, seq_len, 4]));
        g.add_input(x);
        let w = g.create_named_value("w", DataType::Float32, static_shape([4, 4]));
        let w_bytes: Vec<u8> = (0..16).flat_map(|_| weight_val.to_le_bytes()).collect();
        g.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![4, 4],
                w_bytes,
            ))),
        );
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, seq_len, 4]));
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        g.add_output(y);
        g
    }

    fn make_spec(opts: &[(&str, &str)]) -> NativePluginSpec {
        NativePluginSpec::host(
            PathBuf::from("fake_ep.so"),
            Some("TestEp".into()),
            "TestEp",
            "npu",
            PluginSessionOptions::new(opts.iter().map(|(k, v)| ((*k).into(), (*v).into())))
                .unwrap(),
            PluginPlacement::Exclusive,
        )
        .unwrap()
    }

    #[test]
    fn fingerprint_distinguishes_shapes_weights_and_options_but_ignores_cache_control_keys() {
        let store = WeightStore::new();
        let g_ar1 = make_graph(1, 1.0);
        let g_ar64 = make_graph(64, 1.0);
        let g_ar1_w2 = make_graph(1, 2.0);

        let spec_a = make_spec(&[("mode", "burst")]);
        let spec_a_with_ctx = make_spec(&[
            ("mode", "burst"),
            ("ep.context_enable", "1"),
            ("ep.context_file_path", "/tmp/a_ctx.onnx"),
        ]);
        let spec_b = make_spec(&[("mode", "balanced")]);

        let k_ar1 = compute_model_fingerprint(&g_ar1, &store, &spec_a).unwrap();
        let k_ar1_ctx = compute_model_fingerprint(&g_ar1, &store, &spec_a_with_ctx).unwrap();
        let k_ar64 = compute_model_fingerprint(&g_ar64, &store, &spec_a).unwrap();
        let k_w2 = compute_model_fingerprint(&g_ar1_w2, &store, &spec_a).unwrap();
        let k_opt = compute_model_fingerprint(&g_ar1, &store, &spec_b).unwrap();

        assert_eq!(
            k_ar1, k_ar1_ctx,
            "ep.context_* keys must not perturb cache key"
        );
        assert_ne!(
            k_ar1, k_ar64,
            "AR-1 decode and AR-64 prefill must use separate cache entries"
        );
        assert_ne!(
            k_ar1, k_w2,
            "changed weight payload must invalidate cache key"
        );
        assert_ne!(k_ar1, k_opt, "changed EP option must invalidate cache key");
    }

    #[test]
    fn cache_separates_rank_nominal_type_and_replay_contracts() {
        let store = WeightStore::new();
        let spec = make_spec(&[]);
        let key = |g: &Graph| compute_model_fingerprint(g, &store, &spec).unwrap();
        let mut graph = Graph::new();
        let port = graph.create_named_value("feedback", DataType::Float32, vec![]);
        graph.add_input(port);
        let scalar = key(&graph);
        graph.mark_value_shape_unknown(port);
        assert_ne!(key(&graph), scalar);

        graph
            .value_mut(port)
            .set_declared_type(Some(nxrt_ir::state::kv_cache_type()));
        let kv = key(&graph);
        graph
            .value_mut(port)
            .set_declared_type(Some(nxrt_ir::state::bundle_type()));
        assert_ne!(kv, key(&graph));

        let mut a = make_graph(1, 1.0);
        let mut b = a.clone();
        a.declare_varying_boundary_extent("x", 1);
        assert_ne!(key(&a), key(&b));
        b.declare_varying_boundary_extent("y", 1);
        assert_ne!(key(&a), key(&b));
        b.declare_varying_boundary_extent("x", 1);
        a.declare_varying_boundary_extent("y", 1);
        assert_eq!(key(&a), key(&b));
    }

    fn feedback_graph() -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        g.set_opset_import("com.microsoft", 1);
        // The unused symbol disappears on export.
        g.intern_symbol("unused");
        let rows = g.intern_symbol("rows");
        let mut port =
            |name| g.create_named_value(name, DataType::Float32, vec![rows.into(), 4.into()]);
        let x = port("x");
        let h = port("h");
        let y = port("y");
        let next = port("next");
        g.set_inputs(vec![x, h]);
        g.set_outputs(vec![y, next]);
        g.insert_node(
            Node::new(
                NodeId(0),
                "EPContext",
                vec![Some(x), Some(h)],
                vec![y, next],
            )
            .with_domain("com.microsoft"),
        );
        g
    }

    #[test]
    fn reload_restores_varying_axes_and_requires_the_ordered_feedback_interface() {
        let mut source = feedback_graph();
        source.declare_varying_boundary_extent("next", 0);
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&source)).unwrap();
        let mut cached = nxrt_loader::load_model_bytes(&bytes, &Default::default()).unwrap();
        assert!(!cached.preserves_varying_boundary_extents(&source));
        let rows = cached.intern_symbol("rows");
        assert_ne!(source.intern_symbol("rows"), rows);
        restore_boundary(&source, &mut cached).unwrap();
        assert_eq!(cached.varying_extent_symbols().collect::<Vec<_>>(), [rows]);

        let mut swapped = cached.clone();
        swapped.set_outputs(vec![cached.outputs()[1], cached.outputs()[0]]);
        assert!(restore_boundary(&source, &mut swapped).is_err());
        swapped = cached.clone();
        swapped.set_inputs(vec![cached.inputs()[1], cached.inputs()[0]]);
        assert!(restore_boundary(&source, &mut swapped).is_err());

        let next = cached.outputs()[1];
        let mut resized = cached.clone();
        resized
            .value_mut(next)
            .set_shape(vec![rows.into(), 8.into()]);
        assert!(restore_boundary(&source, &mut resized).is_err());
        // Retain the original declaration but break the inferred equality.
        let split = cached.intern_symbol("other");
        cached
            .value_mut(next)
            .set_shape(vec![split.into(), 4.into()]);
        assert!(restore_boundary(&source, &mut cached).is_err());
        assert!(restore_boundary(&cached, &mut source).is_err());
    }

    #[test]
    fn reload_declines_an_ordinary_model_before_dispatch() {
        let graph = make_graph(1, 1.0);
        let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
        let result = crate::SessionBuilder::new()
            .model_bytes(bytes)
            .build_prepared(None, crate::ContextBuild::Restore(&graph));
        let Err(SessionError::Load(nxrt_loader::LoaderError::EpContext(reason))) = result else {
            panic!("ordinary graph was accepted as a cached EPContext");
        };
        assert!(reason.contains("recompile from the source graph"));
    }

    #[test]
    fn disk_cache_reports_miss_then_hit_after_ctx_file_exists() {
        let dir =
            std::env::temp_dir().join(format!("nxrt-epctx-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cache = EpContextDiskCache::new(&dir);
        let spec = make_spec(&[]);
        let key =
            compute_model_fingerprint(&make_graph(1, 1.0), &WeightStore::new(), &spec).unwrap();

        let EpContextCacheLookup::Miss(entry) = cache.lookup(&key, None, None, spec.device_type())
        else {
            panic!("expected initial cache miss");
        };
        std::fs::create_dir_all(entry.ctx_onnx_path.parent().unwrap()).unwrap();
        std::fs::write(&entry.ctx_onnx_path, b"placeholder").unwrap();
        let EpContextCacheLookup::Hit(hit_path) =
            cache.lookup(&key, None, None, spec.device_type())
        else {
            panic!("expected cache hit after writing ctx file");
        };
        assert_eq!(hit_path, entry.ctx_onnx_path);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecars_require_a_usable_validation_path_and_preserve_plugin_bytes() {
        let dir = std::env::temp_dir().join(format!("nxrt-context-compat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = EpContextDiskCache::new(&dir);
        let spec = make_spec(&[]);
        let key =
            compute_model_fingerprint(&make_graph(1, 1.0), &WeightStore::new(), &spec).unwrap();
        let entry = cache.entry(&key);
        let lookup = || cache.lookup(&key, None, None, spec.device_type());
        let info = " device=7\n";
        publish_context(&entry.ctx_onnx_path, b"model", Some(info)).unwrap();
        assert!(matches!(lookup(), EpContextCacheLookup::Miss(_)));
        for result in [
            PluginModelCompatibility::Optimal,
            PluginModelCompatibility::PreferRecompilation,
            PluginModelCompatibility::Unavailable,
        ] {
            assert!(entry.compatible(|bytes| {
                assert_eq!(bytes, info);
                Some(result)
            }));
        }
        assert!(!entry.compatible(|_| Some(PluginModelCompatibility::Unsupported)));
        assert!(!entry.compatible(|_| None));
        for invalid in [b"".as_slice(), b" \t", b"\xff", b"a\0b"] {
            std::fs::write(&entry.compat_path, invalid).unwrap();
            assert!(!entry.compatible(|_| panic!("malformed data reached the EP")));
        }
        publish_context(&entry.ctx_onnx_path, b"other", None).unwrap();
        assert!(!entry.compat_path.exists());
        assert!(matches!(lookup(), EpContextCacheLookup::Hit(_)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn device_cache_validates_registered_hardware_before_creating_an_ep() {
        use nxrt_ep_api::abi::{
            PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
            PluginHardwareDevice, StrictDevicePluginSpec,
        };
        let (_cleanup, path) = crate::plugin_provider::domain_tests::device_fixture("context");
        let cache = EpContextDiskCache::new(path.parent().unwrap());
        let graph = make_graph(1, 1.);
        let device = nxrt_ir::DeviceType::Custom(42);
        let probe = |name: &str, enumeration, info: &str| {
            // SAFETY: the test owns the compiled fixture and uses only its
            // discovery and validation hooks. No execution buffers are bound.
            let (spec, library) = unsafe {
                let spec = StrictDevicePluginSpec::new(
                    path.clone(),
                    Some(name.into()),
                    "fixture",
                    device,
                    Default::default(),
                    PluginDeviceFactory::Standard(enumeration),
                    PluginDeviceGeometry::Static,
                )
                .unwrap();
                let library = PluginLibrary::open_native(spec.spec()).unwrap();
                (spec, library)
            };
            let spec = spec.spec();
            let key = compute_model_fingerprint(&graph, &WeightStore::new(), spec).unwrap();
            let entry = cache.entry(&key);
            let writer = entry.try_read().unwrap().try_replace().unwrap();
            publish_context(&entry.ctx_onnx_path, b"fixture", Some(info)).unwrap();
            drop(writer);
            matches!(
                cache.lookup(&key, Some(&library), spec.registration(), device),
                EpContextCacheLookup::Hit(_)
            )
        };
        let explicit = |ordinal| {
            PluginDeviceEnumeration::Explicit(PluginHardwareDevice::new(
                nxrt_api::OrtHardwareDeviceType_GPU,
                42,
                ordinal,
            ))
        };
        let automatic = PluginDeviceEnumeration::Plugin;
        assert!(probe("whole", automatic, "no validator"));
        for (name, selection) in [
            ("validate-auto", automatic),
            ("validate-explicit", explicit(7)),
        ] {
            assert!(probe(name, selection, " gpu:7 "));
            for info in ["gpu:8", "callback-error", "future-result"] {
                assert!(!probe(name, selection, info), "{name} accepted {info}");
            }
            assert!(probe(name, selection, "defer"));
            assert!(probe(name, selection, " gpu:7 "));
        }
        assert!(!probe("validate-explicit", explicit(8), " gpu:7 "));
        assert!(!probe("validate-future-abi", automatic, " gpu:7 "));
    }

    #[cfg(unix)]
    #[test]
    fn cache_leases_end_even_with_a_duplicated_file_descriptor() {
        let dir = std::env::temp_dir().join(format!("nxrt-context-lock-{}", std::process::id()));
        let cache = EpContextDiskCache::new(&dir);
        let key =
            compute_model_fingerprint(&make_graph(1, 1.0), &WeightStore::new(), &make_spec(&[]))
                .unwrap();
        let entry = cache.entry(&key);

        // A child process can hold a duplicate between fork and exec.
        let writer = entry.try_read().unwrap().try_replace().unwrap();
        let inherited_writer = writer.0.try_clone().unwrap();
        assert!(entry.try_read().is_none());
        drop(writer);
        let reader = entry
            .try_read()
            .expect("dropping the writer must allow a new reader");
        let inherited_reader = reader.lock.0.try_clone().unwrap();
        assert!(entry.try_read().unwrap().try_replace().is_none());
        drop(reader);
        let retry = entry
            .try_read()
            .unwrap()
            .try_replace()
            .expect("dropping the reader must allow replacement");
        drop((retry, inherited_reader, inherited_writer));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn readers_exclude_replacement_and_failed_sidecar_commit_leaves_a_miss() {
        let dir = std::env::temp_dir().join(format!("nxrt-context-replace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = EpContextDiskCache::new(&dir);
        let spec = make_spec(&[]);
        let key =
            compute_model_fingerprint(&make_graph(1, 1.0), &WeightStore::new(), &spec).unwrap();
        let entry = cache.entry(&key);
        publish_context(&entry.ctx_onnx_path, b"old", None).unwrap();
        let reader = entry.try_read().unwrap();
        let sibling = entry.try_read().unwrap();
        assert!(entry.try_read().unwrap().try_replace().is_none());
        assert!(reader.try_replace().is_none());
        assert_eq!(std::fs::read(&entry.ctx_onnx_path).unwrap(), b"old");
        let writer = sibling.try_replace().unwrap();
        assert!(entry.try_read().is_none());
        assert!(!entry.ctx_onnx_path.exists());
        std::fs::create_dir(&entry.compat_path).unwrap();
        let err = publish_context(&entry.ctx_onnx_path, b"new", Some("device")).unwrap_err();
        assert!(err.to_string().contains("model_ctx.onnx.compat"));
        assert!(!entry.ctx_onnx_path.exists());
        drop(writer);
        std::fs::remove_dir(&entry.compat_path).unwrap();
        let retry = entry.try_read().unwrap().try_replace().unwrap();
        publish_context(&entry.ctx_onnx_path, b"new", Some("device")).unwrap();
        drop(retry);
        assert_eq!(std::fs::read(&entry.ctx_onnx_path).unwrap(), b"new");
        assert!(entry.compatible(|info| {
            assert_eq!(info, "device");
            Some(PluginModelCompatibility::Optimal)
        }));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fingerprint_distinguishes_unnamed_ssa_edge_swaps_and_pre_factory_options() {
        let build_sub_graph = |swap: bool| {
            let mut g = Graph::new();
            g.set_opset_import("", 21);
            let x = g.create_named_value("x", DataType::Float32, static_shape([1, 4]));
            g.add_input(x);
            let a = g.create_value(DataType::Float32, static_shape([1, 4]));
            let b = g.create_value(DataType::Float32, static_shape([1, 4]));
            g.insert_node(Node::new(NodeId(0), "Abs", vec![Some(x)], vec![a]));
            g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![b]));
            let y = g.create_named_value("y", DataType::Float32, static_shape([1, 4]));
            let sub_in = if swap {
                vec![Some(b), Some(a)]
            } else {
                vec![Some(a), Some(b)]
            };
            g.insert_node(Node::new(NodeId(0), "Sub", sub_in, vec![y]));
            g.add_output(y);
            g
        };

        let store = WeightStore::new();
        let spec_0 = make_spec(&[("nxrt.pre_factory.device_id", "0")]);
        let spec_1 = make_spec(&[("nxrt.pre_factory.device_id", "1")]);

        let k_norm = compute_model_fingerprint(&build_sub_graph(false), &store, &spec_0).unwrap();
        let k_swap = compute_model_fingerprint(&build_sub_graph(true), &store, &spec_0).unwrap();
        let k_pref = compute_model_fingerprint(&build_sub_graph(false), &store, &spec_1).unwrap();

        assert_ne!(
            k_norm, k_swap,
            "swapping unnamed SSA inputs must change cache fingerprint"
        );
        assert_ne!(
            k_norm, k_pref,
            "changing nxrt.pre_factory.* options must change cache fingerprint"
        );
    }

    #[test]
    fn group_manifest_supports_incremental_profile_addition_and_lookup() {
        let dir = std::env::temp_dir().join(format!(
            "nxrt-epctx-group-manifest-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cache = EpContextDiskCache::new(&dir);
        let store = WeightStore::new();
        let spec = make_spec(&[]);

        let g_ar64 = make_graph(64, 1.0);
        let g_ar1 = make_graph(1, 1.0);
        let g_ar128 = make_graph(128, 1.0);

        let k64 = compute_model_fingerprint(&g_ar64, &store, &spec).unwrap();
        let k1 = compute_model_fingerprint(&g_ar1, &store, &spec).unwrap();
        let k128 = compute_model_fingerprint(&g_ar128, &store, &spec).unwrap();
        let wids: Vec<String> = collect_graph_weight_ids(&g_ar64, &store)
            .unwrap()
            .into_iter()
            .map(|id| id.to_hex())
            .collect();
        assert_eq!(wids.len(), 1);

        // Register AR-64 and AR-1 first.
        for (name, key) in [("ar64", &k64), ("ar1", &k1)] {
            let entry = cache.entry(key);
            std::fs::create_dir_all(entry.ctx_onnx_path.parent().unwrap()).unwrap();
            std::fs::write(&entry.ctx_onnx_path, b"ctx-blob").unwrap();
            cache
                .register_group_profile(
                    "llm-decoder",
                    EpContextProfileEntry {
                        profile_name: name.into(),
                        cache_key: key.clone(),
                        ctx_onnx_path: entry.ctx_onnx_path,
                        compat_path: entry.compat_path,
                        plugin_provider: "TestEp".into(),
                        weight_ids: wids.clone(),
                        added_at_unix_secs: 100,
                    },
                    Some(dir.join("shared_ctx.bin")),
                )
                .unwrap();
        }

        // Incrementally add AR-128 without invalidating AR-64 or AR-1.
        let e128 = cache.entry(&k128);
        std::fs::create_dir_all(e128.ctx_onnx_path.parent().unwrap()).unwrap();
        std::fs::write(&e128.ctx_onnx_path, b"ctx-blob-128").unwrap();
        let manifest = cache
            .register_group_profile(
                "llm-decoder",
                EpContextProfileEntry {
                    profile_name: "ar128".into(),
                    cache_key: k128.clone(),
                    ctx_onnx_path: e128.ctx_onnx_path.clone(),
                    compat_path: e128.compat_path,
                    plugin_provider: "TestEp".into(),
                    weight_ids: wids.clone(),
                    added_at_unix_secs: 200,
                },
                None,
            )
            .unwrap();

        assert_eq!(manifest.profiles.len(), 3);
        assert!(manifest.profiles.contains_key("ar64"));
        assert!(manifest.profiles.contains_key("ar1"));
        assert!(manifest.profiles.contains_key("ar128"));
        assert_eq!(manifest.shared_weight_ids, wids);
        assert_eq!(
            manifest.shared_context_blob_path,
            Some(dir.join("shared_ctx.bin"))
        );

        let reloaded = cache.load_group_manifest("llm-decoder").unwrap().unwrap();
        assert_eq!(reloaded, manifest);

        let hit = cache
            .lookup_group_profile("llm-decoder", "ar128", None, None, spec.device_type())
            .unwrap()
            .unwrap();
        assert_eq!(hit, EpContextCacheLookup::Hit(e128.ctx_onnx_path));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_key_rejects_malformed_or_traversal_hex_on_parse_and_deserialization() {
        assert!(EpContextCacheKey::from_hex("../escape").is_err());
        assert!(EpContextCacheKey::from_hex("z".repeat(64)).is_err());
        assert!(EpContextCacheKey::from_hex("a/b").is_err());
        let bad_json = r#"{"hex":"../../etc/passwd"}"#;
        assert!(serde_json::from_str::<EpContextCacheKey>(bad_json).is_err());
        let ok = EpContextCacheKey::from_hex("A".repeat(64)).unwrap();
        assert_eq!(ok.as_str(), "a".repeat(64));
    }

    #[test]
    fn verified_mapping_digest_cache_handles_sibling_reuse_and_live_replacement_safely() {
        let dir = std::env::temp_dir().join(format!(
            "nxrt-epctx-fast-digest-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ext_path = dir.join("weights.bin");
        let payload_len = 64 * 1024usize;
        let mut payload = vec![0x2Au8; payload_len];
        std::fs::write(&ext_path, &payload).unwrap();

        let build_ext_graph = |path: &Path| {
            let mut g = Graph::new();
            g.set_opset_import("", 21);
            let x = g.create_named_value("x", DataType::Float32, static_shape([1, 128]));
            g.add_input(x);
            let w = g.create_named_value("w", DataType::Float32, static_shape([128, 128]));
            let wref = WeightRef::External {
                path: path.to_path_buf(),
                offset: 0,
                length: payload_len,
                dtype: DataType::Float32,
                dims: vec![128, 128],
            };
            g.set_initializer(w, wref.clone());
            let y = g.create_named_value("y", DataType::Float32, static_shape([1, 128]));
            g.insert_node(Node::new(
                NodeId(0),
                "MatMul",
                vec![Some(x), Some(w)],
                vec![y],
            ));
            g.add_output(y);
            let mut store = WeightStore::new();
            store.map_external(path).unwrap();
            store.weights.insert(w, wref);
            (g, store)
        };

        let cache = EpContextDiskCache::new(&dir);
        let spec = make_spec(&[]);
        let group = SharedWeightGroup::new("digest-sharing-group");

        // 1. Cold run computes exact SHA-256 and caches it on both WeightStore
        //    and SharedWeightGroup keyed by immutable mapping_id.
        let (g1, store1) = build_ext_graph(&ext_path);
        let k_strict = compute_model_fingerprint(&g1, &store1, &spec).unwrap();
        let k_group1 = cache
            .compute_fingerprint_with_group(&g1, &store1, &spec, Some(&group))
            .unwrap();
        assert_eq!(k_strict, k_group1);
        assert_eq!(store1.cached_digest_count(), 1);

        // 2. Sibling store sharing the exact same admitted Arc<MappedFile> reuses
        //    the verified digest without re-hashing!
        let mut store_sib = WeightStore::new();
        store_sib.seed_shared_external_mappings_from(&store1);
        let k_sib = cache
            .compute_fingerprint_with_group(&g1, &store_sib, &spec, Some(&group))
            .unwrap();
        assert_eq!(k_sib, k_strict);
        assert_eq!(store_sib.cached_digest_count(), 1);

        // 3. Even if the pathname on disk is replaced while `store1` is live,
        //    and a single interior byte outside any head/mid/tail window changes,
        //    a fresh mapping MUST produce a distinct fingerprint (zero TOCTOU /
        //    zero anchor collision!).
        payload[10_001] ^= 0x01;
        std::fs::write(&ext_path, &payload).unwrap();
        let (g2, store2) = build_ext_graph(&ext_path);
        let k_after_interior_edit = cache
            .compute_fingerprint_with_group(&g2, &store2, &spec, Some(&group))
            .unwrap();
        assert_ne!(
            k_after_interior_edit, k_strict,
            "interior single-byte edit on new mapping must never collide"
        );
        // Live original mapping still hashes its own exact admitted bytes.
        let k_live_orig = cache
            .compute_fingerprint_with_group(&g1, &store1, &spec, Some(&group))
            .unwrap();
        assert_eq!(k_live_orig, k_strict);
        drop((g1, store1, store_sib, g2, store2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn distinct_string_initializers_produce_distinct_weight_ids() {
        let make_str_graph = |s: &[u8]| {
            let mut g = Graph::new();
            g.set_opset_import("", 21);
            let v = g.create_named_value("tok", DataType::String, static_shape([1]));
            let mut td = TensorData::from_raw(DataType::String, vec![1], Vec::new());
            td.strings = Arc::new(vec![s.to_vec()]);
            g.set_initializer(v, WeightRef::Inline(Arc::new(td)));
            g.add_output(v);
            g
        };
        let store = WeightStore::new();
        let ids_a = collect_graph_weight_ids(&make_str_graph(b"alpha"), &store).unwrap();
        let ids_b = collect_graph_weight_ids(&make_str_graph(b"bravo"), &store).unwrap();
        assert_ne!(
            ids_a, ids_b,
            "same-shaped string initializers with distinct payloads must have distinct WeightIds"
        );
    }

    #[test]
    fn concurrent_group_manifest_updates_preserve_all_profiles() {
        let dir = std::env::temp_dir().join(format!(
            "nxrt-epctx-concurrent-manifest-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let workers: Vec<_> = (0..8)
            .map(|i| {
                let dir = dir.clone();
                std::thread::spawn(move || {
                    let cache = EpContextDiskCache::new(&dir);
                    let key = EpContextCacheKey::from_hex(format!("{i:064x}")).unwrap();
                    let entry = cache.entry(&key);
                    cache
                        .register_group_profile(
                            "concurrent-group",
                            EpContextProfileEntry {
                                profile_name: format!("profile-{i}"),
                                cache_key: key,
                                ctx_onnx_path: entry.ctx_onnx_path,
                                compat_path: entry.compat_path,
                                plugin_provider: "TestEp".into(),
                                weight_ids: vec![format!("{i:064x}")],
                                added_at_unix_secs: i as u64,
                            },
                            None,
                        )
                        .unwrap();
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        let cache = EpContextDiskCache::new(&dir);
        let manifest = cache
            .load_group_manifest("concurrent-group")
            .unwrap()
            .unwrap();
        assert_eq!(manifest.profiles.len(), 8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_distinguishes_model_metadata_and_inline_string_tensors() {
        let store = WeightStore::new();
        let spec = make_spec(&[]);

        let g1 = make_graph(1, 1.0);
        let mut g2 = g1.clone();
        g2.model_metadata_props = Arc::from([nxrt_ir::onnx::StringStringEntryProto {
            key: "calibration_version".into(),
            value: "v2".into(),
        }]);
        assert_ne!(
            compute_model_fingerprint(&g1, &store, &spec).unwrap(),
            compute_model_fingerprint(&g2, &store, &spec).unwrap(),
            "model_metadata_props changes must invalidate cache fingerprint"
        );

        let add_string_init = |g: &mut Graph, text: &[u8]| {
            let v = g.create_named_value("label", DataType::String, static_shape([1]));
            g.set_initializer(
                v,
                WeightRef::Inline(Arc::new(TensorData {
                    name: None,
                    dtype: DataType::String,
                    dims: vec![1],
                    data: nxrt_ir::TensorBytes::from(Vec::new()),
                    strings: Arc::new(vec![text.to_vec()]),
                })),
            );
        };
        let mut gs1 = g1.clone();
        add_string_init(&mut gs1, b"alpha");
        let mut gs2 = g1;
        add_string_init(&mut gs2, b"beta");
        assert_ne!(
            compute_model_fingerprint(&gs1, &store, &spec).unwrap(),
            compute_model_fingerprint(&gs2, &store, &spec).unwrap(),
            "distinct inline string tensor payloads must produce distinct cache keys"
        );
    }
}
