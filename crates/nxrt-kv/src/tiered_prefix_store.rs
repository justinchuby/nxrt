//! Content-addressed two-tier (RAM hot + SSD cold) block-chained prefix &
//! hybrid recurrent-sidecar store.
//!
//! ## Design
//! - **SHA-256 block chain**: prompts are partitioned into fixed-size blocks
//!   (`default = 256` tokens). Block `i` hashes
//!   `("nxrt-tiered-prefix-v1" || namespace || hash[i-1] || tokens[i*B..(i+1)*B])`
//!   so prefixes from distinct models, quantizations, KV dtypes, or
//!   conditioning identities never collide.
//! - **RAM hot tier**: bounded LRU map providing sub-millisecond prefix hits.
//! - **SSD cold tier**: two-level fanout files
//!   `<dir>/<hex[0..2]>/<hash>.nxkv` paired with exact-boundary recurrent state
//!   sidecars `<dir>/_recurrent_sidecars/<sig>/<hash>.nxrec` for hybrid
//!   GDN/Conv/PLE architectures. Every SSD file carries a versioned header and
//!   SHA-256 integrity digest and is published via `temp -> sync_all -> rename`.
//! - **Async background writer + read-through**: `put` returns immediately
//!   after updating the RAM tier and enqueues the SSD flush on a dedicated
//!   background worker thread. `get` checks `RAM -> pending writes -> SSD`
//!   (promoting SSD hits back into RAM).

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::UNIX_EPOCH;

use cap_std::fs::{Dir, DirBuilder, OpenOptions};
use nxrt_memory_api::{MemoryError, MemoryRole, Tier};
use nxrt_memory_governor::{
    HolderId, MemoryGovernor, MemoryLease, PressureRegistration, PressureResponder,
};
use sha2::{Digest, Sha256};

/// Default block width in tokens for SHA-256 prefix block chaining.
pub const DEFAULT_PREFIX_BLOCK_TOKENS: usize = 256;

/// Version 3 primary `.nxkv` magic: SHA-256 authenticates
/// `magic || block_hash || token_len || payload_len || paired_sidecar_sha256 || payload`,
/// preventing file swapping across hashes, header tampering, and bit-rot.
const BLOCK_MAGIC: &[u8; 8] = b"NXKVBLK3";
/// Version 2 sidecar `.nxrec` magic: SHA-256 authenticates
/// `magic || block_hash || token_len || payload_len || payload`.
const SIDECAR_MAGIC: &[u8; 8] = b"NXRECS02";
/// Primary `.nxkv` header: magic(8) + token_len(8) + payload_len(8) +
/// frame_sha256(32) + paired_sidecar_sha256(32) = 88 bytes.
const KV_HEADER_LEN: usize = 8 + 8 + 8 + 32 + 32;
/// Sidecar `.nxrec` header: magic(8) + token_len(8) + payload_len(8) + frame_sha256(32) = 56 bytes.
const SIDECAR_HEADER_LEN: usize = 8 + 8 + 8 + 32;
const MAX_SINGLE_FRAME_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB hard read cap
const ORPHAN_SIDECAR_GRACE_SECS: u64 = 60;
const DEFAULT_MAX_PENDING_WRITE_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB
const WRITER_QUEUE_CAPACITY: usize = 64;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// 256-bit chained content hash identifying one exact prefix block boundary.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixBlockHash(pub [u8; 32]);

impl PrefixBlockHash {
    pub fn to_hex(self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    pub fn from_hex(s: &str) -> Option<Self> {
        if s.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
        }
        Some(Self(out))
    }

    fn shard_prefix(self) -> String {
        format!("{:02x}", self.0[0])
    }
}

impl std::fmt::Debug for PrefixBlockHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PrefixBlockHash({}..)", &self.to_hex()[..12])
    }
}

/// Compute the chained SHA-256 hashes for every full `block_tokens`-wide block
/// strictly shorter than `tokens.len()` (leaving at least one suffix token so
/// the caller can evaluate final logits), returning `(token_boundary, hash)`.
pub fn compute_prefix_block_chain(
    namespace: &[u8],
    tokens: &[u32],
    block_tokens: usize,
) -> Vec<(usize, PrefixBlockHash)> {
    if block_tokens == 0 || tokens.len() <= block_tokens {
        return Vec::new();
    }
    let full_blocks = (tokens.len() - 1) / block_tokens;
    let mut chain = Vec::with_capacity(full_blocks);
    let mut parent = [0u8; 32];
    let ns_len = (namespace.len() as u64).to_le_bytes();
    let block_w = (block_tokens as u64).to_le_bytes();
    for block_idx in 0..full_blocks {
        let start = block_idx * block_tokens;
        let end = start + block_tokens;
        let mut hasher = Sha256::new();
        hasher.update(b"nxrt-tiered-prefix-v1");
        hasher.update(ns_len);
        hasher.update(namespace);
        hasher.update(block_w);
        hasher.update(parent);
        for &tok in &tokens[start..end] {
            hasher.update(tok.to_le_bytes());
        }
        let digest: [u8; 32] = hasher.finalize().into();
        parent = digest;
        chain.push((end, PrefixBlockHash(digest)));
    }
    chain
}

/// One cached prefix boundary payload: active-trimmed KV bytes plus an
/// optional exact-boundary recurrent sidecar (GDN/Conv/PLE/node states).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TieredPrefixBlock {
    pub token_len: usize,
    pub kv_bytes: Vec<u8>,
    pub recurrent_sidecar: Option<Vec<u8>>,
    /// Short hex-safe signature identifying the recurrent state schema (used to
    /// namespace `_recurrent_sidecars/<sig>/<hash>.nxrec`).
    pub sidecar_sig: String,
}

impl TieredPrefixBlock {
    pub fn total_bytes(&self) -> u64 {
        (self.kv_bytes.len() as u64).saturating_add(
            self.recurrent_sidecar
                .as_ref()
                .map_or(0, |s| s.len() as u64),
        )
    }
}

/// Configuration for [`TieredPrefixStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TieredPrefixConfig {
    /// Directory for the cold SSD tier. `None` runs RAM-only caching.
    pub cache_dir: Option<PathBuf>,
    /// Maximum resident RAM bytes in the hot tier (`0` disables RAM retention).
    pub ram_max_bytes: u64,
    /// Maximum on-disk bytes in the cold SSD tier (`0` disables SSD persistence).
    pub ssd_max_bytes: u64,
    /// Token alignment width per chained block (default: `256`).
    pub block_tokens: usize,
    /// Maximum aggregate bytes queued for background SSD writes before new
    /// writes are dropped gracefully instead of stalling decode.
    pub max_pending_write_bytes: u64,
}

impl TieredPrefixConfig {
    /// Whether the opened store can reuse blocks across independent loads.
    pub fn persists(&self) -> bool {
        self.cache_dir.is_some() && self.ssd_max_bytes > 0
    }
}

impl Default for TieredPrefixConfig {
    fn default() -> Self {
        Self {
            cache_dir: None,
            ram_max_bytes: 2 * 1024 * 1024 * 1024,
            ssd_max_bytes: 16 * 1024 * 1024 * 1024,
            block_tokens: DEFAULT_PREFIX_BLOCK_TOKENS,
            max_pending_write_bytes: DEFAULT_MAX_PENDING_WRITE_BYTES,
        }
    }
}

/// Which tier satisfied a [`TieredPrefixStore::get`] lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieredPrefixHitTier {
    Ram,
    PendingWrite,
    Ssd,
}

/// Live telemetry snapshot for [`TieredPrefixStore`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TieredPrefixStats {
    pub lookups: u64,
    pub ram_hits: u64,
    pub pending_hits: u64,
    pub ssd_hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub ssd_writes_completed: u64,
    pub ssd_writes_dropped: u64,
    pub ram_evictions: u64,
    pub ssd_evictions: u64,
    pub corrupt_rejections: u64,
    /// Cold reads skipped on Host pressure. The SSD entry remains usable.
    pub read_admission_misses: u64,
    /// File bytes read by completed hints, including partial and cancelled reads.
    pub prefetched_bytes: u64,
    pub ram_bytes: u64,
    pub ssd_bytes: u64,
    pub ram_blocks: usize,
    pub ssd_blocks: usize,
    pub restored_tokens: u64,
}

/// Immutable shared payload. The final reader, writer or hot entry to
/// release its pin returns the Host grant after dropping both frames.
#[derive(Clone, Debug)]
pub struct TieredPrefixPin(Arc<ResidentBlock>);

#[derive(Debug)]
struct ResidentBlock {
    block: TieredPrefixBlock,
    _lease: MemoryLease,
}

impl std::ops::Deref for TieredPrefixPin {
    type Target = TieredPrefixBlock;

    fn deref(&self) -> &Self::Target {
        &self.0.block
    }
}

struct RamEntry {
    block: TieredPrefixPin,
    bytes: u64,
    last_access: u64,
}

#[derive(Clone, Debug)]
struct SsdEntry {
    /// Relative path confined inside `TieredPrefixStore::ssd_root` (e.g. `ab/<hash>.nxkv`).
    kv_rel: PathBuf,
    /// Optional relative path confined inside `ssd_root` (e.g. `_recurrent_sidecars/<sig>/<hash>.nxrec`).
    sidecar_rel: Option<PathBuf>,
    bytes: u64,
    last_access: u64,
}

struct StoreState {
    clock: u64,
    ram: HashMap<PrefixBlockHash, RamEntry>,
    ram_bytes: u64,
    pending: HashMap<PrefixBlockHash, TieredPrefixPin>,
    pending_bytes: u64,
    // Only admitted reads and flushes can clone this pin. No lock is
    // needed to relinquish priority on completion or an early error.
    demand: Arc<()>,
    prefetch: Weak<AtomicBool>,
    ssd: HashMap<PrefixBlockHash, SsdEntry>,
    ssd_bytes: u64,
    stats: TieredPrefixStats,
}

struct SharedState(Mutex<StoreState>);

impl SharedState {
    fn lock(&self) -> std::sync::MutexGuard<'_, StoreState> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl PressureResponder for SharedState {
    fn on_pressure(&self, tier: Tier, want: u64) -> Result<u64, MemoryError> {
        if tier != Tier::Host || want == 0 {
            return Ok(0);
        }
        let mut retired = Vec::new();
        let Ok(mut state) = self.0.try_lock() else {
            return Ok(0);
        };
        cancel_prefetch(&state.prefetch);
        let mut released = 0u64;
        while released < want {
            // No weak pins escape. Only a sole hot-tier owner can free bytes.
            let Some((&hash, _)) = state
                .ram
                .iter()
                .filter(|(_, entry)| Arc::strong_count(&entry.block.0) == 1)
                .min_by_key(|(_, entry)| entry.last_access)
            else {
                break;
            };
            let victim = state.evict_ram(hash);
            released = released.saturating_add(victim.bytes);
            retired.push(victim);
        }
        drop(state);
        drop(retired);
        Ok(released)
    }
}

impl StoreState {
    fn demand_io(&self) -> Arc<()> {
        cancel_prefetch(&self.prefetch);
        self.demand.clone()
    }

    fn evict_ram(&mut self, hash: PrefixBlockHash) -> RamEntry {
        let victim = self.ram.remove(&hash).expect("selected RAM entry");
        self.ram_bytes -= victim.bytes;
        self.stats.ram_evictions += 1;
        victim
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn insert_ram(
        &mut self,
        hash: PrefixBlockHash,
        block: TieredPrefixPin,
        limit: u64,
        retired: &mut Vec<RamEntry>,
    ) {
        let bytes = block.total_bytes();
        if limit == 0 || bytes > limit {
            return;
        }
        if let Some(prev) = self.ram.remove(&hash) {
            self.ram_bytes = self.ram_bytes.saturating_sub(prev.bytes);
            retired.push(prev);
        }
        while self.ram_bytes.saturating_add(bytes) > limit {
            let Some((&victim, _)) = self.ram.iter().min_by_key(|(_, e)| e.last_access) else {
                break;
            };
            retired.push(self.evict_ram(victim));
        }
        let stamp = self.tick();
        self.ram.insert(
            hash,
            RamEntry {
                block,
                bytes,
                last_access: stamp,
            },
        );
        self.ram_bytes = self.ram_bytes.saturating_add(bytes);
    }

    fn evict_ssd_to_budget(&mut self, limit: u64) -> Vec<PathBuf> {
        let mut to_remove = Vec::new();
        while self.ssd_bytes > limit {
            let Some((&victim, _)) = self.ssd.iter().min_by_key(|(_, e)| e.last_access) else {
                break;
            };
            if let Some(evicted) = self.ssd.remove(&victim) {
                self.ssd_bytes = self.ssd_bytes.saturating_sub(evicted.bytes);
                self.stats.ssd_evictions += 1;
                to_remove.push(evicted.kv_rel);
                if let Some(sc) = evicted.sidecar_rel {
                    to_remove.push(sc);
                }
            }
        }
        to_remove
    }
}

/// Keep the hint alive while its data would still be useful. Dropping it
/// requests cancellation at the next read boundary without waiting for I/O.
#[must_use = "dropping the handle cancels the prefetch"]
pub struct TieredPrefixPrefetch(Weak<AtomicBool>);

impl Drop for TieredPrefixPrefetch {
    fn drop(&mut self) {
        cancel_prefetch(&self.0);
    }
}

fn cancel_prefetch(signal: &Weak<AtomicBool>) {
    if let Some(cancelled) = signal.upgrade() {
        cancelled.store(true, Ordering::Release);
    }
}

fn writer_channel() -> (SyncSender<WriterMessage>, mpsc::Receiver<WriterMessage>) {
    // One outstanding hint can never take a write slot.
    mpsc::sync_channel(WRITER_QUEUE_CAPACITY + 1)
}

enum WriterMessage {
    Write {
        hash: PrefixBlockHash,
        block: TieredPrefixPin,
    },
    Prefetch {
        cancelled: Arc<AtomicBool>,
        limit: u64,
        kv_rel: PathBuf,
        sidecar_rel: Option<PathBuf>,
    },
    Flush(mpsc::Sender<()>),
}

/// Thread-safe two-tier RAM + SSD content-addressed prefix block store.
pub struct TieredPrefixStore {
    config: TieredPrefixConfig,
    memory: Arc<dyn MemoryGovernor + Send + Sync>,
    holder: HolderId,
    _registration: Option<PressureRegistration>,
    /// Capability-confined root directory handle; every SSD read, write, scan,
    /// prefetch, and unlink operates on relative paths inside this handle so
    /// symlinks or path traversal can never escape `cache_dir`.
    ssd_root: Option<Arc<Dir>>,
    state: Arc<SharedState>,
    writer_tx: Option<SyncSender<WriterMessage>>,
    writer_handle: Option<JoinHandle<()>>,
}

/// Open or create the cache root directory atomically without following a
/// symlinked root (`O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK` on Unix), enforce
/// owner-only directory creation (`0o700`), and verify on the opened handle
/// that the directory is owned by the current effective user and is not
/// group- or world-writable so untrusted local users cannot poison cached KV.
fn open_confined_cache_root(dir: &Path) -> std::io::Result<Arc<Dir>> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};

        let open_dir_fd = || {
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(dir)
        };
        let file = match open_dir_fd() {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let mut builder = fs::DirBuilder::new();
                builder.recursive(true).mode(0o700);
                builder.create(dir)?;
                open_dir_fd()?
            }
            Err(err)
                if err.raw_os_error() == Some(libc::ELOOP)
                    || (err.raw_os_error() == Some(libc::ENOTDIR)
                        && fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink())) =>
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!(
                        "refusing to open symlinked KV cache root '{}'; use a real local directory",
                        dir.display()
                    ),
                ));
            }
            Err(err) => return Err(err),
        };
        let meta = file.metadata()?;
        if !meta.file_type().is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("KV cache root '{}' is not a directory", dir.display()),
            ));
        }
        // SAFETY: `geteuid()` is a thread-safe POSIX syscall with no pointer args.
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "refusing to open KV cache root '{}' owned by uid {} (expected current uid {}); \
                     use a private directory owned by this service user",
                    dir.display(),
                    meta.uid(),
                    euid
                ),
            ));
        }
        let mode = meta.mode() & 0o777;
        if mode & 0o022 != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "refusing to open group/world-writable KV cache root '{}' (mode {:04o}); \
                     run `chmod 0700 {}` so other local users cannot poison cached KV checkpoints",
                    dir.display(),
                    mode,
                    dir.display()
                ),
            ));
        }
        let root = Dir::from_std_file(file);
        Ok(Arc::new(root))
    }

    #[cfg(not(unix))]
    {
        match fs::symlink_metadata(dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!(
                            "refusing to open symlinked KV cache root '{}'; use a real local directory",
                            dir.display()
                        ),
                    ));
                }
                if !meta.file_type().is_dir() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!(
                            "KV cache root '{}' exists but is not a directory",
                            dir.display()
                        ),
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(dir)?;
            }
            Err(err) => return Err(err),
        }
        let root = Dir::open_ambient_dir(dir, cap_std::ambient_authority())?;
        Ok(Arc::new(root))
    }
}

impl TieredPrefixStore {
    /// Open or initialize a two-tier prefix store. When `cache_dir` is set and
    /// `ssd_max_bytes > 0`, opens a capability-confined directory handle and
    /// scans existing `.nxkv` / `_recurrent_sidecars` files so warm prefixes
    /// survive process restarts.
    /// The Host governor covers both frames once across RAM, pending writes
    /// and readers. The configured RAM limit bounds hot retention separately.
    pub fn open(
        config: TieredPrefixConfig,
        memory: Arc<dyn MemoryGovernor + Send + Sync>,
        holder: HolderId,
    ) -> std::io::Result<Self> {
        let block_tokens = config.block_tokens.max(1);
        let config = TieredPrefixConfig {
            block_tokens,
            ..config
        };
        let mut initial = StoreState {
            clock: 0,
            ram: HashMap::new(),
            ram_bytes: 0,
            pending: HashMap::new(),
            pending_bytes: 0,
            demand: Arc::new(()),
            prefetch: Weak::new(),
            ssd: HashMap::new(),
            ssd_bytes: 0,
            stats: TieredPrefixStats::default(),
        };

        let ssd_enabled = config.persists();
        let ssd_root = if let Some(dir) = config.cache_dir.as_ref().filter(|_| ssd_enabled) {
            let root = open_confined_cache_root(dir)?;
            scan_existing_ssd_dir(&root, &mut initial);
            let removed = initial.evict_ssd_to_budget(config.ssd_max_bytes);
            for rel in removed {
                let _ = root.remove_file(&rel);
            }
            Some(root)
        } else {
            None
        };

        let state = Arc::new(SharedState(Mutex::new(initial)));
        let registration = if (config.ram_max_bytes != 0 || ssd_enabled)
            && let Some(registry) = memory.pressure_registry(Tier::Host)
        {
            registry
                .validate(memory.authority_id(Tier::Host), Tier::Host)
                .map_err(std::io::Error::other)?;
            let responder: Arc<dyn PressureResponder> = state.clone();
            Some(
                registry
                    .register(&responder)
                    .map_err(std::io::Error::other)?,
            )
        } else {
            None
        };
        let (writer_tx, writer_handle) = if let Some(root) = ssd_root.as_ref().map(Arc::clone) {
            let (tx, rx) = writer_channel();
            let state_bg = Arc::clone(&state);
            let ssd_limit = config.ssd_max_bytes;
            let handle = std::thread::Builder::new()
                .name("nxrt-kv-ssd-writer".to_owned())
                .spawn(move || writer_loop(root, ssd_limit, state_bg, rx))?;
            (Some(tx), Some(handle))
        } else {
            (None, None)
        };

        Ok(Self {
            config,
            memory,
            holder,
            _registration: registration,
            ssd_root,
            state,
            writer_tx,
            writer_handle,
        })
    }

    pub fn block_tokens(&self) -> usize {
        self.config.block_tokens
    }

    pub fn stats(&self) -> TieredPrefixStats {
        let guard = self.state.lock();
        TieredPrefixStats {
            ram_bytes: guard.ram_bytes,
            ssd_bytes: guard.ssd_bytes,
            ram_blocks: guard.ram.len(),
            ssd_blocks: guard.ssd.len(),
            ..guard.stats
        }
    }

    /// Record restored prefix tokens in telemetry after the caller installs a
    /// hit into live decoder state.
    pub fn record_restored_tokens(&self, tokens: usize) {
        let mut guard = self.state.lock();
        guard.stats.restored_tokens = guard.stats.restored_tokens.saturating_add(tokens as u64);
    }

    /// Insert a prefix block into the RAM hot tier immediately and enqueue an
    /// asynchronous atomic flush to the SSD cold tier when configured.
    /// Transfer the exact grant used to stage the block without reacquiring it.
    pub fn put(
        &self,
        hash: PrefixBlockHash,
        block: TieredPrefixBlock,
        lease: MemoryLease,
    ) -> std::io::Result<()> {
        let bytes = block.total_bytes();
        if lease.authority_id() != Some(self.memory.authority_id(Tier::Host))
            || lease.tier() != Tier::Host
            || lease.bytes() != bytes
            || lease.role() != MemoryRole::KvCache
            || lease.holder() != self.holder
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "cannot publish prefix {hash:?} with a mismatched grant, reserve {bytes} Host KV bytes for {} from the store authority",
                    self.holder
                ),
            ));
        }
        let block = TieredPrefixPin(Arc::new(ResidentBlock {
            block,
            _lease: lease,
        }));
        let mut retired = Vec::new();
        let should_enqueue = {
            let mut guard = self.state.lock();
            guard.stats.puts += 1;
            guard.insert_ram(hash, block.clone(), self.config.ram_max_bytes, &mut retired);
            if self.writer_tx.is_some()
                && bytes <= self.config.ssd_max_bytes
                && !guard.ssd.contains_key(&hash)
                && !guard.pending.contains_key(&hash)
            {
                if guard.pending_bytes.saturating_add(bytes) <= self.config.max_pending_write_bytes
                {
                    cancel_prefetch(&guard.prefetch);
                    guard.pending.insert(hash, block.clone());
                    guard.pending_bytes = guard.pending_bytes.saturating_add(bytes);
                    true
                } else {
                    guard.stats.ssd_writes_dropped += 1;
                    false
                }
            } else {
                false
            }
        };

        if should_enqueue && let Some(tx) = &self.writer_tx {
            match tx.try_send(WriterMessage::Write { hash, block }) {
                Ok(()) => {}
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    let mut guard = self.state.lock();
                    if let Some(removed) = guard.pending.remove(&hash) {
                        guard.pending_bytes =
                            guard.pending_bytes.saturating_sub(removed.total_bytes());
                    }
                    guard.stats.ssd_writes_dropped += 1;
                }
            }
        }
        Ok(())
    }

    /// Look up `hash` across `RAM -> pending writes -> SSD`.
    ///
    /// When `require_sidecar_sig` is `Some(sig)`, an SSD hit is accepted only
    /// if its paired recurrent sidecar under `_recurrent_sidecars/<sig>/` also
    /// exists and passes SHA-256 verification.
    pub fn get(
        &self,
        hash: PrefixBlockHash,
        require_sidecar_sig: Option<&str>,
    ) -> Option<(TieredPrefixPin, TieredPrefixHitTier)> {
        let mut retired = Vec::new();
        let ssd_candidate = {
            let mut guard = self.state.lock();
            guard.stats.lookups += 1;
            if let Some(entry) = guard.ram.get(&hash) {
                let sig_ok = require_sidecar_sig.is_none_or(|sig| {
                    entry.block.recurrent_sidecar.is_some() && entry.block.sidecar_sig == sig
                });
                if sig_ok {
                    let block = entry.block.clone();
                    let stamp = guard.tick();
                    if let Some(e) = guard.ram.get_mut(&hash) {
                        e.last_access = stamp;
                    }
                    guard.stats.ram_hits += 1;
                    return Some((block, TieredPrefixHitTier::Ram));
                }
            }
            if let Some(block) = guard.pending.get(&hash) {
                let sig_ok = require_sidecar_sig.is_none_or(|sig| {
                    block.recurrent_sidecar.is_some() && block.sidecar_sig == sig
                });
                if sig_ok {
                    let block = block.clone();
                    guard.stats.pending_hits += 1;
                    guard.insert_ram(hash, block.clone(), self.config.ram_max_bytes, &mut retired);
                    return Some((block, TieredPrefixHitTier::PendingWrite));
                }
            }
            let stamp = guard.tick();
            if let Some(entry) = guard.ssd.get_mut(&hash) {
                entry.last_access = stamp;
                let candidate = entry.clone();
                Some((candidate, guard.demand_io()))
            } else {
                guard.stats.misses += 1;
                None
            }
        };

        let (entry, _read) = ssd_candidate?;
        let root = self.ssd_root.as_ref()?;
        let sidecar_rel = match require_sidecar_sig {
            Some(sig) => {
                let expected = sidecar_rel_path(sig, hash);
                if is_regular_file_confined(root, &expected) {
                    Some(expected)
                } else {
                    // Evict the SSD index entry only when its own paired
                    // sidecar is gone (incomplete/corrupt entry), NOT when
                    // a caller queries with a different sidecar signature.
                    let own_sidecar_missing = entry
                        .sidecar_rel
                        .as_ref()
                        .is_some_and(|p| !is_regular_file_confined(root, p));
                    let mut guard = self.state.lock();
                    guard.stats.misses += 1;
                    if own_sidecar_missing && let Some(removed) = guard.ssd.remove(&hash) {
                        guard.ssd_bytes = guard.ssd_bytes.saturating_sub(removed.bytes);
                        let _ = root.remove_file(&removed.kv_rel);
                    }
                    return None;
                }
            }
            None => entry.sidecar_rel.clone(),
        };

        let max_read = self.config.ssd_max_bytes.min(MAX_SINGLE_FRAME_BYTES);
        match read_ssd_block(
            root,
            hash,
            &entry.kv_rel,
            sidecar_rel.as_deref(),
            require_sidecar_sig,
            max_read,
            |bytes| {
                self.memory
                    .reserve(Tier::Host, bytes, MemoryRole::KvCache, self.holder)
            },
        ) {
            Ok(block) => {
                let mut guard = self.state.lock();
                guard.stats.ssd_hits += 1;
                guard.insert_ram(hash, block.clone(), self.config.ram_max_bytes, &mut retired);
                Some((block, TieredPrefixHitTier::Ssd))
            }
            Err(err) if err.kind() == std::io::ErrorKind::OutOfMemory => {
                tracing::debug!(hash = %hash.to_hex(), error = %err, "Host pressure skipped cold prefix, trying a shorter cut");
                let mut guard = self.state.lock();
                guard.stats.read_admission_misses += 1;
                guard.stats.misses += 1;
                None
            }
            Err(err) => {
                tracing::warn!(
                    hash = %hash.to_hex(),
                    error = %err,
                    "rejecting corrupt, symlinked, or incomplete SSD prefix block"
                );
                let mut guard = self.state.lock();
                guard.stats.corrupt_rejections += 1;
                guard.stats.misses += 1;
                if let Some(removed) = guard.ssd.remove(&hash) {
                    guard.ssd_bytes = guard.ssd_bytes.saturating_sub(removed.bytes);
                    let _ = root.remove_file(&removed.kv_rel);
                    if let Some(sc) = removed.sidecar_rel {
                        let _ = root.remove_file(&sc);
                    }
                }
                None
            }
        }
    }

    /// Read candidates lazily, deepest first, strictly above `min_tokens`.
    /// Supply a shallow-to-deep chain from [`compute_prefix_block_chain`].
    /// Each item passes storage and length checks. The consumer still has to
    /// validate its state schema and install the entire cut atomically.
    /// Stop after success and release rejected pins before advancing so that
    /// their Host grants can be reclaimed for shorter blocks.
    pub fn prefix_candidates(
        &self,
        chain: &[(usize, PrefixBlockHash)],
        min_tokens: usize,
        require_sidecar_sig: Option<&str>,
    ) -> impl Iterator<Item = (TieredPrefixPin, TieredPrefixHitTier)> {
        chain
            .iter()
            .rev()
            .copied()
            .take_while(move |&(len, _)| len > min_tokens)
            .filter_map(move |(len, hash)| {
                self.get(hash, require_sidecar_sig)
                    .filter(|(block, _)| block.token_len == len)
            })
    }

    /// Warm up to max_bytes across the primary and optional sidecar, including
    /// headers. Only one hint can occupy the worker. Busy, hot and missing
    /// candidates are skipped. Demand reads and writes supersede the hint.
    pub fn prefetch(&self, hash: PrefixBlockHash, max_bytes: u64) -> Option<TieredPrefixPrefetch> {
        let tx = self.writer_tx.as_ref()?;
        let mut state = self.state.0.try_lock().ok()?;
        if max_bytes == 0
            || Arc::strong_count(&state.demand) != 1
            || !state.pending.is_empty()
            || state.prefetch.strong_count() != 0
            || state.ram.contains_key(&hash)
        {
            return None;
        }
        let entry = state.ssd.get(&hash)?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let handle = Arc::downgrade(&cancelled);
        tx.try_send(WriterMessage::Prefetch {
            cancelled,
            limit: max_bytes
                .min(entry.bytes)
                .min(self.config.ssd_max_bytes)
                .min(MAX_SINGLE_FRAME_BYTES),
            kv_rel: entry.kv_rel.clone(),
            sidecar_rel: entry.sidecar_rel.clone(),
        })
        .ok()?;
        state.prefetch = handle.clone();
        Some(TieredPrefixPrefetch(handle))
    }

    /// Block until all previously enqueued background SSD writes have finished.
    pub fn flush(&self) {
        let Some(tx) = &self.writer_tx else {
            return;
        };
        let _flush = self.state.lock().demand_io();
        let (ack_tx, ack_rx) = mpsc::channel();
        if tx.send(WriterMessage::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}

impl Drop for TieredPrefixStore {
    fn drop(&mut self) {
        cancel_prefetch(&self.state.lock().prefetch);
        drop(self.writer_tx.take());
        if let Some(handle) = self.writer_handle.take() {
            let _ = handle.join();
        }
    }
}

fn kv_rel_path(hash: PrefixBlockHash) -> PathBuf {
    PathBuf::from(hash.shard_prefix()).join(format!("{}.nxkv", hash.to_hex()))
}

#[cfg(test)]
fn kv_file_path(dir: &Path, hash: PrefixBlockHash) -> PathBuf {
    dir.join(kv_rel_path(hash))
}

fn sanitize_sig(sig: &str) -> String {
    let cleaned: String = sig
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "default".to_owned()
    } else {
        cleaned
    }
}

fn sidecar_rel_path(sig: &str, hash: PrefixBlockHash) -> PathBuf {
    PathBuf::from("_recurrent_sidecars")
        .join(sanitize_sig(sig))
        .join(format!("{}.nxrec", hash.to_hex()))
}

#[cfg(test)]
fn sidecar_file_path(dir: &Path, sig: &str, hash: PrefixBlockHash) -> PathBuf {
    dir.join(sidecar_rel_path(sig, hash))
}

fn is_regular_file_confined(root: &Dir, rel_path: &Path) -> bool {
    root.symlink_metadata(rel_path)
        .is_ok_and(|meta| meta.file_type().is_file() && !meta.file_type().is_symlink())
}

fn create_confined_dir_all(root: &Dir, rel_dir: &Path) -> std::io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use cap_std::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    root.create_dir_with(rel_dir, &builder)
}

/// Open an existing regular file confined inside `root` without following
/// symlinks and without blocking on FIFOs/devices (`O_NOFOLLOW | O_NONBLOCK`
/// on Unix), then verify on the opened fd that it is a regular file.
fn open_regular_file_confined(
    root: &Dir,
    rel_path: &Path,
) -> std::io::Result<(cap_std::fs::File, cap_std::fs::Metadata)> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = root.open_with(rel_path, &options)?;
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "refusing to read non-regular file in KV cache directory",
        ));
    }
    Ok((file, meta))
}

/// Compute the authenticated SHA-256 digest binding the file's magic, expected
/// block hash, token_len, payload_len, optional paired sidecar commitment, and
/// payload bytes into one tamper-evident commitment.
fn compute_frame_digest(
    magic: &[u8; 8],
    hash: PrefixBlockHash,
    token_len: u64,
    payload_len: u64,
    paired_sidecar_digest: Option<&[u8; 32]>,
    payload: &[u8],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(magic);
    hasher.update(hash.0);
    hasher.update(token_len.to_le_bytes());
    hasher.update(payload_len.to_le_bytes());
    if let Some(sc_digest) = paired_sidecar_digest {
        hasher.update(sc_digest);
    }
    hasher.update(payload);
    hasher.finalize().into()
}

fn write_framed_atomic(
    root: &Dir,
    rel_path: &Path,
    hash: PrefixBlockHash,
    magic: &[u8; 8],
    token_len: usize,
    payload: &[u8],
    paired_sidecar_digest: Option<&[u8; 32]>,
) -> std::io::Result<(u64, [u8; 32])> {
    if let Some(parent) = rel_path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_confined_dir_all(root, parent)?;
    }
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        "{}.tmp.{}.{}",
        rel_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("block"),
        std::process::id(),
        seq
    );
    let tmp_rel = rel_path.with_file_name(tmp_name);
    let token_len_u64 = token_len as u64;
    let payload_len_u64 = payload.len() as u64;
    let digest = compute_frame_digest(
        magic,
        hash,
        token_len_u64,
        payload_len_u64,
        paired_sidecar_digest,
        payload,
    );
    let header_len = if paired_sidecar_digest.is_some() {
        KV_HEADER_LEN
    } else {
        SIDECAR_HEADER_LEN
    };
    let result = (|| -> std::io::Result<(u64, [u8; 32])> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use cap_std::fs::OpenOptionsExt;
            options
                .mode(0o600)
                .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
        }
        let mut file = root.open_with(&tmp_rel, &options)?;
        file.write_all(magic)?;
        file.write_all(&token_len_u64.to_le_bytes())?;
        file.write_all(&payload_len_u64.to_le_bytes())?;
        file.write_all(&digest)?;
        if let Some(sc_digest) = paired_sidecar_digest {
            file.write_all(sc_digest)?;
        }
        file.write_all(payload)?;
        file.sync_all()?;
        drop(file);
        root.rename(&tmp_rel, root, rel_path)?;
        Ok(((header_len + payload.len()) as u64, digest))
    })();
    if result.is_err() {
        let _ = root.remove_file(&tmp_rel);
    }
    result
}

/// Parse both headers on the very handles used for payload reads. This
/// gives an exact combined reservation without trusting stale index sizes.
struct OpenFrame {
    file: cap_std::fs::File,
    token_len: usize,
    payload_len: usize,
    digest: [u8; 32],
    paired_digest: Option<[u8; 32]>,
    magic: &'static [u8; 8],
}

fn open_frame(
    root: &Dir,
    rel_path: &Path,
    expected_magic: &'static [u8; 8],
    has_paired_digest: bool,
    max_payload_bytes: u64,
) -> std::io::Result<OpenFrame> {
    let (mut file, meta) = open_regular_file_confined(root, rel_path)?;
    let file_len = meta.len();
    let header_len = if has_paired_digest {
        KV_HEADER_LEN
    } else {
        SIDECAR_HEADER_LEN
    };
    if file_len < header_len as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "prefix block file shorter than frame header",
        ));
    }
    let mut header = [0u8; KV_HEADER_LEN];
    file.read_exact(&mut header[..header_len])?;
    if &header[0..8] != expected_magic {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid prefix block magic header",
        ));
    }
    let token_len_u64 = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let token_len = usize::try_from(token_len_u64).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "token_len overflows usize")
    })?;
    let payload_len_u64 = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let expected_file_len = (header_len as u64)
        .checked_add(payload_len_u64)
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "frame length overflow")
        })?;
    if payload_len_u64 > max_payload_bytes || expected_file_len != file_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "corrupt prefix block length: header claims {payload_len_u64} bytes (file has {file_len}, limit {max_payload_bytes})"
            ),
        ));
    }
    let payload_len = usize::try_from(payload_len_u64).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "payload_len overflows usize",
        )
    })?;
    let expected_digest: [u8; 32] = header[24..56].try_into().unwrap();
    let paired_digest = has_paired_digest.then(|| header[56..88].try_into().unwrap());
    Ok(OpenFrame {
        file,
        token_len,
        payload_len,
        digest: expected_digest,
        paired_digest,
        magic: expected_magic,
    })
}

impl OpenFrame {
    fn read(self, expected_hash: PrefixBlockHash) -> std::io::Result<Vec<u8>> {
        let Self {
            mut file,
            token_len,
            payload_len,
            digest: expected_digest,
            paired_digest,
            magic: expected_magic,
        } = self;
        let mut payload = Vec::new();
        payload.try_reserve_exact(payload_len).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                format!("prefix block reserve failed: {e}"),
            )
        })?;
        payload.resize(payload_len, 0u8);
        file.read_exact(&mut payload)?;
        // Reject concurrent growth / trailing bytes beyond the declared frame.
        let mut extra = [0u8; 1];
        if file.read(&mut extra)? != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unexpected trailing bytes in prefix block file",
            ));
        }
        let actual_digest = compute_frame_digest(
            expected_magic,
            expected_hash,
            token_len as u64,
            payload_len as u64,
            paired_digest.as_ref(),
            &payload,
        );
        if actual_digest != expected_digest {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "prefix block SHA-256 checksum mismatch",
            ));
        }
        Ok(payload)
    }
}

fn read_ssd_block(
    root: &Dir,
    expected_hash: PrefixBlockHash,
    kv_rel: &Path,
    sidecar_rel: Option<&Path>,
    sidecar_sig: Option<&str>,
    max_payload_bytes: u64,
    reserve: impl FnOnce(u64) -> Result<MemoryLease, MemoryError>,
) -> std::io::Result<TieredPrefixPin> {
    let kv_frame = open_frame(root, kv_rel, BLOCK_MAGIC, true, max_payload_bytes)?;
    let token_len = kv_frame.token_len;
    let expected_sc_digest = kv_frame.paired_digest.unwrap_or([0u8; 32]);
    let has_expected_sc = expected_sc_digest != [0u8; 32];
    let sidecar = match (sidecar_rel, has_expected_sc) {
        (Some(sc_rel), true) => {
            let sc_frame = open_frame(root, sc_rel, SIDECAR_MAGIC, false, max_payload_bytes)?;
            if sc_frame.token_len != token_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "recurrent sidecar token_len {} != KV token_len {token_len}",
                        sc_frame.token_len
                    ),
                ));
            }
            if sc_frame.digest != expected_sc_digest {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "recurrent sidecar digest does not match primary KV generation commitment",
                ));
            }
            Some(sc_frame)
        }
        (None, false) => None,
        (Some(_), false) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unexpected recurrent sidecar for KV-only block",
            ));
        }
        (None, true) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "primary KV block commits to a recurrent sidecar that is missing",
            ));
        }
    };
    let bytes =
        kv_frame.payload_len as u64 + sidecar.as_ref().map_or(0, |frame| frame.payload_len as u64);
    let lease = reserve(bytes)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::OutOfMemory, error))?;
    let block = TieredPrefixBlock {
        token_len,
        kv_bytes: kv_frame.read(expected_hash)?,
        recurrent_sidecar: sidecar.map(|frame| frame.read(expected_hash)).transpose()?,
        sidecar_sig: sidecar_sig.unwrap_or_default().to_owned(),
    };
    Ok(TieredPrefixPin(Arc::new(ResidentBlock {
        block,
        _lease: lease,
    })))
}

fn warm_file(file: impl Read, remaining: &mut u64, cancelled: &AtomicBool) {
    let mut buf = [0u8; 64 * 1024];
    let mut limited = file.take(*remaining);
    while *remaining != 0 && !cancelled.load(Ordering::Acquire) {
        match limited.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => *remaining -= n as u64,
        }
    }
}

fn writer_loop(
    root: Arc<Dir>,
    ssd_limit: u64,
    state: Arc<SharedState>,
    rx: mpsc::Receiver<WriterMessage>,
) {
    while let Ok(msg) = rx.recv() {
        match msg {
            WriterMessage::Write { hash, block } => {
                let kv_rel = kv_rel_path(hash);
                let sidecar_res = if let Some(sc) = &block.recurrent_sidecar {
                    let sc_rel = sidecar_rel_path(&block.sidecar_sig, hash);
                    write_framed_atomic(
                        &root,
                        &sc_rel,
                        hash,
                        SIDECAR_MAGIC,
                        block.token_len,
                        sc,
                        None,
                    )
                    .map(|(n, digest)| (Some(sc_rel), n, digest))
                } else {
                    Ok((None, 0u64, [0u8; 32]))
                };
                // Publish sidecar first, then commit its exact SHA-256 inside
                // the primary `.nxkv` header so both halves belong to one
                // cryptographically verified generation.
                let write_res = sidecar_res.and_then(|(sc_rel, sc_bytes, sc_digest)| {
                    write_framed_atomic(
                        &root,
                        &kv_rel,
                        hash,
                        BLOCK_MAGIC,
                        block.token_len,
                        &block.kv_bytes,
                        Some(&sc_digest),
                    )
                    .map(|(kv_bytes, _)| (sc_rel, kv_bytes.saturating_add(sc_bytes)))
                });
                let evicted_rels = {
                    let mut guard = state.lock();
                    if let Some(pending) = guard.pending.remove(&hash) {
                        guard.pending_bytes =
                            guard.pending_bytes.saturating_sub(pending.total_bytes());
                    }
                    match write_res {
                        Ok((sidecar_rel, disk_bytes)) => {
                            if let Some(prev) = guard.ssd.remove(&hash) {
                                guard.ssd_bytes = guard.ssd_bytes.saturating_sub(prev.bytes);
                            }
                            let stamp = guard.tick();
                            guard.ssd.insert(
                                hash,
                                SsdEntry {
                                    kv_rel,
                                    sidecar_rel,
                                    bytes: disk_bytes,
                                    last_access: stamp,
                                },
                            );
                            guard.ssd_bytes = guard.ssd_bytes.saturating_add(disk_bytes);
                            guard.stats.ssd_writes_completed += 1;
                            guard.evict_ssd_to_budget(ssd_limit)
                        }
                        Err(err) => {
                            tracing::warn!(
                                hash = %hash.to_hex(),
                                error = %err,
                                "background SSD prefix block write failed"
                            );
                            guard.stats.ssd_writes_dropped += 1;
                            Vec::new()
                        }
                    }
                };
                for rel in evicted_rels {
                    let _ = root.remove_file(&rel);
                }
            }
            WriterMessage::Prefetch {
                cancelled,
                limit,
                kv_rel,
                sidecar_rel,
            } => {
                let mut remaining = limit;
                for rel in std::iter::once(kv_rel).chain(sidecar_rel) {
                    if remaining == 0 || cancelled.load(Ordering::Acquire) {
                        break;
                    }
                    if let Ok((file, _)) = open_regular_file_confined(&root, &rel) {
                        warm_file(file, &mut remaining, &cancelled);
                    }
                }
                let mut guard = state.lock();
                guard.stats.prefetched_bytes = guard
                    .stats
                    .prefetched_bytes
                    .saturating_add(limit - remaining);
            }
            WriterMessage::Flush(ack) => {
                let _ = ack.send(());
            }
        }
    }
}

fn mtime_epoch_ms(meta: &cap_std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.into_std().duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis() as u64)
}

fn scan_existing_ssd_dir(root: &Dir, state: &mut StoreState) {
    let now_ms = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let grace_ms = ORPHAN_SIDECAR_GRACE_SECS * 1000;

    // 1. Index sidecars first (strictly non-symlink directories and regular files).
    // Never unlink `.tmp.*` files here because another concurrent process may
    // actively be staging a write in the same cache directory.
    let mut sidecars: HashMap<PrefixBlockHash, (PathBuf, u64, u64)> = HashMap::new();
    let sc_root = Path::new("_recurrent_sidecars");
    if root
        .symlink_metadata(sc_root)
        .is_ok_and(|m| m.file_type().is_dir() && !m.file_type().is_symlink())
        && let Ok(sig_dirs) = root.read_dir(sc_root)
    {
        for sig_entry in sig_dirs.flatten() {
            let Ok(sig_ft) = sig_entry.file_type() else {
                continue;
            };
            if !sig_ft.is_dir() || sig_ft.is_symlink() {
                continue;
            }
            let Ok(sig_name) = sig_entry.file_name().into_string() else {
                continue;
            };
            if sanitize_sig(&sig_name) != sig_name {
                continue;
            }
            let sig_rel = sc_root.join(&sig_name);
            if let Ok(files) = root.read_dir(&sig_rel) {
                for file_entry in files.flatten() {
                    let Ok(ft) = file_entry.file_type() else {
                        continue;
                    };
                    if !ft.is_file() || ft.is_symlink() {
                        continue;
                    }
                    let Ok(name) = file_entry.file_name().into_string() else {
                        continue;
                    };
                    if name.contains(".tmp.") {
                        continue;
                    }
                    if let Some(stem) = name.strip_suffix(".nxrec")
                        && let Some(hash) = PrefixBlockHash::from_hex(stem)
                    {
                        let rel = sig_rel.join(&name);
                        if let Ok(meta) = root.symlink_metadata(&rel)
                            && meta.file_type().is_file()
                            && !meta.file_type().is_symlink()
                        {
                            sidecars.insert(hash, (rel, meta.len(), mtime_epoch_ms(&meta)));
                        }
                    }
                }
            }
        }
    }

    // 2. Index two-level sharded `.nxkv` files (strictly non-symlink dirs/files
    // and matching 2-hex shard prefix).
    let mut discovered: Vec<(u64, PrefixBlockHash, SsdEntry)> = Vec::new();
    if let Ok(shards) = root.read_dir(".") {
        for shard_entry in shards.flatten() {
            let Ok(shard_ft) = shard_entry.file_type() else {
                continue;
            };
            if !shard_ft.is_dir() || shard_ft.is_symlink() {
                continue;
            }
            let Ok(shard_name) = shard_entry.file_name().into_string() else {
                continue;
            };
            if shard_name.len() != 2 || !shard_name.chars().all(|c| c.is_ascii_hexdigit()) {
                continue;
            }
            let shard_rel = PathBuf::from(&shard_name);
            if let Ok(files) = root.read_dir(&shard_rel) {
                for file_entry in files.flatten() {
                    let Ok(ft) = file_entry.file_type() else {
                        continue;
                    };
                    if !ft.is_file() || ft.is_symlink() {
                        continue;
                    }
                    let Ok(name) = file_entry.file_name().into_string() else {
                        continue;
                    };
                    if name.contains(".tmp.") {
                        continue;
                    }
                    if let Some(stem) = name.strip_suffix(".nxkv")
                        && let Some(hash) = PrefixBlockHash::from_hex(stem)
                        && hash.shard_prefix() == shard_name
                    {
                        let rel = shard_rel.join(&name);
                        if let Ok(meta) = root.symlink_metadata(&rel)
                            && meta.file_type().is_file()
                            && !meta.file_type().is_symlink()
                        {
                            let (sc_rel, sc_bytes) = sidecars
                                .remove(&hash)
                                .map_or((None, 0), |(p, b, _)| (Some(p), b));
                            let total = meta.len().saturating_add(sc_bytes);
                            discovered.push((
                                mtime_epoch_ms(&meta),
                                hash,
                                SsdEntry {
                                    kv_rel: rel,
                                    sidecar_rel: sc_rel,
                                    bytes: total,
                                    last_access: 0,
                                },
                            ));
                        }
                    }
                }
            }
        }
    }

    // Order oldest-first so monotonic `clock` reflects mtime LRU order.
    discovered.sort_by_key(|(mtime, _, _)| *mtime);
    for (_, hash, mut entry) in discovered {
        entry.last_access = state.tick();
        state.ssd_bytes = state.ssd_bytes.saturating_add(entry.bytes);
        state.ssd.insert(hash, entry);
    }

    // Reclaim only stale orphan sidecars older than the grace window so a
    // concurrent writer publishing sidecar-before-KV is never disturbed.
    for (_, (orphan_rel, _, mtime)) in sidecars {
        if now_ms.saturating_sub(mtime) > grace_ms {
            let _ = root.remove_file(&orphan_rel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    const HOLDER: HolderId = HolderId::new(1);

    fn open_store(config: TieredPrefixConfig) -> std::io::Result<TieredPrefixStore> {
        let memory = LedgerGovernor::new(LeaseLedger::new(0, 8 << 20, 0));
        TieredPrefixStore::open(config, Arc::new(memory), HOLDER)
    }

    fn put(store: &TieredPrefixStore, hash: PrefixBlockHash, block: TieredPrefixBlock) {
        let lease = store
            .memory
            .reserve(Tier::Host, block.total_bytes(), MemoryRole::KvCache, HOLDER)
            .unwrap();
        store.put(hash, block, lease).unwrap();
    }

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "onnx-genai-tiered-prefix-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn hybrid(tokens: usize) -> TieredPrefixBlock {
        TieredPrefixBlock {
            token_len: tokens,
            kv_bytes: vec![1; tokens * 16],
            recurrent_sidecar: Some(vec![2; 16]),
            sidecar_sig: "hybrid".into(),
        }
    }

    #[test]
    fn prefetch_limits_the_pair_and_never_promotes_or_touches_hot_data() {
        let dir = temp_dir("bounded-hint");
        let config = TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ..Default::default()
        };
        let key = PrefixBlockHash([1; 32]);
        {
            let store = open_store(config.clone()).unwrap();
            put(&store, key, hybrid(2));
            store.flush();
            assert!(store.prefetch(key, 10).is_none());
        }
        let store = open_store(config).unwrap();
        assert!(store.prefetch(key, 0).is_none());
        let limit = KV_HEADER_LEN as u64 + 32 + 7;
        let hint = store.prefetch(key, limit).unwrap();
        // Observe worker completion without requesting cancellation via flush.
        let (tx, rx) = mpsc::channel();
        store
            .writer_tx
            .as_ref()
            .unwrap()
            .send(WriterMessage::Flush(tx))
            .unwrap();
        rx.recv().unwrap();
        drop(hint);
        assert_eq!(store.stats().prefetched_bytes, limit);
        assert_eq!(store.stats().ram_bytes, 0);
        assert_eq!(store.stats().lookups, 0);
        assert_eq!(store.memory.used(Tier::Host), 0);
        let (pin, tier) = store.get(key, Some("hybrid")).unwrap();
        assert_eq!(*pin, hybrid(2));
        assert_eq!(tier, TieredPrefixHitTier::Ssd);
        assert!(store.prefetch(key, 10).is_none());
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn queued_prefetch_yields_to_cancellation_pressure_and_demand_io() {
        let dir = temp_dir("hint-priority");
        let mut store = open_store(TieredPrefixConfig {
            ram_max_bytes: 0,
            cache_dir: Some(dir.clone()),
            ..Default::default()
        })
        .unwrap();
        let key = PrefixBlockHash([1; 32]);
        put(&store, key, hybrid(2));
        store.flush();
        // Hold the worker queue at a deterministic boundary before its first read.
        let (tx, rx) = writer_channel();
        drop(store.writer_tx.replace(tx));
        store.writer_handle.take().unwrap().join().unwrap();
        let next = || {
            let handle = store.prefetch(key, 32).unwrap();
            let WriterMessage::Prefetch { cancelled, .. } = rx.try_recv().unwrap() else {
                panic!("missing hint")
            };
            assert!(!cancelled.load(Ordering::Acquire));
            (handle, cancelled)
        };
        {
            let _demand = store.state.lock().demand_io();
            assert!(store.prefetch(key, 10).is_none());
            let _locked = store.state.lock();
            assert!(store.prefetch(key, 10).is_none());
        }
        {
            let (handle, cancelled) = next();
            drop(handle);
            assert!(cancelled.load(Ordering::Acquire));
            assert!(store.prefetch(key, 10).is_none());
        }
        {
            let (_handle, cancelled) = next();
            let registry = store.memory.pressure_registry(Tier::Host).unwrap();
            assert_eq!(registry.reclaim(1).unwrap(), 0);
            assert!(cancelled.load(Ordering::Acquire));
        }
        {
            let (_handle, cancelled) = next();
            assert_eq!(*store.get(key, Some("hybrid")).unwrap().0, hybrid(2));
            assert!(cancelled.load(Ordering::Acquire));
        }
        let _hint = store.prefetch(key, 32).unwrap();
        for _ in 0..WRITER_QUEUE_CAPACITY {
            assert!(store.prefetch(key, 32).is_none());
        }
        for i in 0..WRITER_QUEUE_CAPACITY {
            put(&store, PrefixBlockHash([(i + 2) as u8; 32]), hybrid(1));
        }
        let WriterMessage::Prefetch { cancelled, .. } = rx.try_recv().unwrap() else {
            panic!("missing hint")
        };
        assert!(cancelled.load(Ordering::Acquire));
        drop(cancelled);
        assert!(store.prefetch(key, 32).is_none());
        assert_eq!(store.stats().ssd_writes_dropped, 0);
        assert_eq!(rx.try_iter().count(), WRITER_QUEUE_CAPACITY);
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn prefetch_stops_between_reads_and_accounts_for_the_inflight_chunk() {
        struct CancelOnRead<'a>(&'a AtomicBool);
        impl Read for CancelOnRead<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                assert!(
                    !self.0.swap(true, Ordering::AcqRel),
                    "read after cancellation"
                );
                Ok(buf.len())
            }
        }
        let cancelled = AtomicBool::new(false);
        let mut remaining = 256 * 1024;
        warm_file(CancelOnRead(&cancelled), &mut remaining, &cancelled);
        assert_eq!(remaining, 192 * 1024);
        warm_file(CancelOnRead(&cancelled), &mut remaining, &cancelled);
        assert_eq!(remaining, 192 * 1024);
    }

    #[test]
    fn candidates_are_lazy_and_stop_above_the_local_cut() {
        let store = open_store(TieredPrefixConfig::default()).unwrap();
        let chain = compute_prefix_block_chain(b"test", &[1, 2, 3, 4, 5, 6], 1);
        for &(tokens, hash) in &chain {
            let mut block = hybrid(tokens);
            match tokens {
                4 => block.token_len = 5,
                3 => block.sidecar_sig = "other".into(),
                _ => {}
            }
            put(&store, hash, block);
        }

        let mut candidates = store.prefix_candidates(&chain, 1, Some("hybrid"));
        assert_eq!(store.stats().lookups, 0);
        assert_eq!(candidates.next().unwrap().0.token_len, 5);
        assert_eq!(store.stats().lookups, 1);
        assert_eq!(candidates.next().unwrap().0.token_len, 2);
        assert!(candidates.next().is_none());
        assert_eq!(store.stats().lookups, 4);
    }

    #[test]
    fn host_pressure_falls_back_to_a_shorter_cut_without_losing_the_deeper_pair() {
        let dir = temp_dir("read-pressure");
        let config = TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ..Default::default()
        };
        let chain = compute_prefix_block_chain(b"test", &[1, 2, 3], 1);
        let deep = chain[1].1;
        {
            let store = open_store(config.clone()).unwrap();
            for &(tokens, hash) in &chain {
                put(&store, hash, hybrid(tokens));
            }
            store.flush();
        }

        let ledger = LeaseLedger::new(0, 48, 0);
        let memory = Arc::new(LedgerGovernor::new(ledger.clone()));
        let store = TieredPrefixStore::open(config, memory.clone(), HOLDER).unwrap();
        let peer = memory
            .reserve(Tier::Host, 1, MemoryRole::KvCache, HolderId::new(2))
            .unwrap();
        let (short, tier) = store
            .prefix_candidates(&chain, 0, Some("hybrid"))
            .next()
            .unwrap();
        assert_eq!((short.token_len, tier), (1, TieredPrefixHitTier::Ssd));
        assert_eq!(ledger.used(Tier::Host), 33);
        assert_eq!(store.stats().read_admission_misses, 1);
        assert_eq!(store.stats().corrupt_rejections, 0);
        assert_eq!(store.stats().ssd_blocks, 2);
        drop(peer);
        // A reader holds the short cut. The cache cannot claim to free it.
        assert!(store.get(deep, Some("hybrid")).is_none());
        assert_eq!(*short, hybrid(1));
        assert_eq!(store.stats().ram_evictions, 0);
        drop(short);
        // The same reservation now reclaims the idle cut and fits exactly.
        let (pin, tier) = store
            .prefix_candidates(&chain, 0, Some("hybrid"))
            .next()
            .unwrap();
        assert_eq!((pin.token_len, tier), (2, TieredPrefixHitTier::Ssd));
        assert_eq!(store.stats().ram_evictions, 1);
        let (peer, hit) = store.get(deep, Some("hybrid")).unwrap();
        assert_eq!(hit, TieredPrefixHitTier::Ram);
        assert_eq!(ledger.used(Tier::Host), 48);
        drop((store, pin));
        assert_eq!(*peer, hybrid(2));
        assert_eq!(ledger.used(Tier::Host), 48);
        drop(peer);
        assert_eq!(ledger.used(Tier::Host), 0);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pending_write_and_reader_share_the_original_grant_until_the_final_drop() {
        let mut store = open_store(TieredPrefixConfig::default()).unwrap();
        let memory = store.memory.clone();
        // Hold the actual writer message instead of racing a background thread.
        let (tx, rx) = mpsc::sync_channel(1);
        store.writer_tx = Some(tx);
        let key = PrefixBlockHash([1; 32]);
        put(&store, key, hybrid(2));
        let (reader, _) = store.get(key, Some("hybrid")).unwrap();
        assert_eq!(memory.used(Tier::Host), 48);
        drop(reader);
        let pressure = memory.pressure_registry(Tier::Host).unwrap();
        assert_eq!(pressure.reclaim(48).unwrap(), 0);
        // Queue saturation must drop only the second pending pin.
        put(&store, PrefixBlockHash([2; 32]), hybrid(1));
        assert_eq!(store.stats().ssd_writes_dropped, 1);
        assert_eq!(pressure.reclaim(80).unwrap(), 32);
        assert_eq!(store.stats().ram_bytes, 48);
        drop(store);
        assert_eq!(memory.used(Tier::Host), 48);
        drop(rx.recv().unwrap());
        assert_eq!(memory.used(Tier::Host), 0);
    }

    #[test]
    fn publication_rejects_foreign_or_partial_host_grants_before_insertion() {
        let store = open_store(TieredPrefixConfig::default()).unwrap();
        let other = open_store(TieredPrefixConfig::default()).unwrap();
        for (authority, bytes, holder) in [
            (&other.memory, 48, HOLDER),
            (&store.memory, 47, HOLDER),
            (&store.memory, 48, HolderId::new(2)),
        ] {
            let grant = authority
                .reserve(Tier::Host, bytes, MemoryRole::KvCache, holder)
                .unwrap();
            let error = store
                .put(PrefixBlockHash([3; 32]), hybrid(2), grant)
                .unwrap_err();
            assert!(error.to_string().contains("48 Host KV bytes"), "{error}");
            assert_eq!(authority.used(Tier::Host), 0);
        }
        assert_eq!(store.stats().puts, 0);
        assert_eq!(store.stats().ram_bytes, 0);
    }

    #[test]
    fn block_chain_hashes_depend_on_namespace_parent_and_tokens() {
        let tokens_a: Vec<u32> = (0..600).collect();
        let mut tokens_b = tokens_a.clone();
        tokens_b[10] = 9999;

        let chain_a = compute_prefix_block_chain(b"model-a", &tokens_a, 256);
        let chain_b = compute_prefix_block_chain(b"model-a", &tokens_b, 256);
        let chain_ns = compute_prefix_block_chain(b"model-b", &tokens_a, 256);

        assert_eq!(chain_a.len(), 2);
        assert_eq!(chain_a[0].0, 256);
        assert_eq!(chain_a[1].0, 512);
        // Diverging in block 0 changes both block 0 and chained block 1.
        assert_ne!(chain_a[0].1, chain_b[0].1);
        assert_ne!(chain_a[1].1, chain_b[1].1);
        // Namespace isolation prevents cross-model collision.
        assert_ne!(chain_a[0].1, chain_ns[0].1);
    }

    #[test]
    fn ram_eviction_falls_back_to_ssd_and_survives_restart_with_sidecar() {
        let dir = temp_dir("restart");
        let tokens: Vec<u32> = (0..520).collect();
        let chain = compute_prefix_block_chain(b"qwen4-f16", &tokens, 256);
        let (tok0, h0) = chain[0];
        let (tok1, h1) = chain[1];

        {
            // Tiny RAM limit so block 1 evicts block 0 from RAM while SSD keeps both.
            let store = open_store(TieredPrefixConfig {
                cache_dir: Some(dir.clone()),
                ram_max_bytes: 64,
                ssd_max_bytes: 1024 * 1024,
                block_tokens: 256,
                max_pending_write_bytes: 1024 * 1024,
            })
            .unwrap();

            put(
                &store,
                h0,
                TieredPrefixBlock {
                    token_len: tok0,
                    kv_bytes: vec![1u8; 40],
                    recurrent_sidecar: Some(vec![7u8; 16]),
                    sidecar_sig: "gdn_v1".to_owned(),
                },
            );
            put(
                &store,
                h1,
                TieredPrefixBlock {
                    token_len: tok1,
                    kv_bytes: vec![2u8; 40],
                    recurrent_sidecar: Some(vec![9u8; 16]),
                    sidecar_sig: "gdn_v1".to_owned(),
                },
            );
            store.flush();

            let (got1, tier1) = store.get(h1, Some("gdn_v1")).unwrap();
            assert_eq!(tier1, TieredPrefixHitTier::Ram);
            assert_eq!(got1.kv_bytes, vec![2u8; 40]);

            // Block 0 was evicted from RAM and must come back from SSD with its sidecar.
            let (got0, tier0) = store.get(h0, Some("gdn_v1")).unwrap();
            assert_eq!(tier0, TieredPrefixHitTier::Ssd);
            assert_eq!(got0.kv_bytes, vec![1u8; 40]);
            assert_eq!(got0.recurrent_sidecar.as_deref(), Some(&[7u8; 16][..]));
            // Mismatched sidecar signature must miss.
            assert!(store.get(h0, Some("other_sig")).is_none());
        }

        // Reopen on the same directory (simulating server restart): cold index
        // recovers both blocks and yields the deepest (512) first.
        {
            let reopened = open_store(TieredPrefixConfig {
                cache_dir: Some(dir.clone()),
                ram_max_bytes: 1024 * 1024,
                ssd_max_bytes: 1024 * 1024,
                block_tokens: 256,
                max_pending_write_bytes: 1024 * 1024,
            })
            .unwrap();
            assert_eq!(reopened.stats().ssd_blocks, 2);
            let (block, tier) = reopened
                .prefix_candidates(&chain, 0, Some("gdn_v1"))
                .next()
                .unwrap();
            assert_eq!(block.token_len, 512);
            assert_eq!(tier, TieredPrefixHitTier::Ssd);
            assert_eq!(block.recurrent_sidecar.as_deref(), Some(&[9u8; 16][..]));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_ssd_block_is_rejected_and_evicted() {
        let dir = temp_dir("corrupt");
        let chain = compute_prefix_block_chain(b"ns", &(0..300).collect::<Vec<_>>(), 256);
        let (tok0, h0) = chain[0];
        let store = open_store(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0, // force SSD reads
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        put(
            &store,
            h0,
            TieredPrefixBlock {
                token_len: tok0,
                kv_bytes: vec![42u8; 64],
                recurrent_sidecar: None,
                sidecar_sig: String::new(),
            },
        );
        store.flush();
        // Flip one byte in the on-disk payload to trigger SHA-256 rejection.
        let path = kv_file_path(&dir, h0);
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&path, &bytes).unwrap();

        assert!(store.get(h0, None).is_none());
        let stats = store.stats();
        assert_eq!(stats.corrupt_rejections, 1);
        assert!(!path.exists());
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssd_budget_evicts_lru_block_and_paired_sidecar() {
        let dir = temp_dir("evict");
        let chain = compute_prefix_block_chain(b"ns", &(0..600).collect::<Vec<_>>(), 256);
        let (_, h0) = chain[0];
        let (_, h1) = chain[1];
        // Each block on disk is (88 + 100) + (56 + 40) = 284 bytes; cap at 350 so only 1 fits.
        let store = open_store(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 350,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        put(
            &store,
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![1u8; 100],
                recurrent_sidecar: Some(vec![3u8; 40]),
                sidecar_sig: "s1".to_owned(),
            },
        );
        store.flush();
        put(
            &store,
            h1,
            TieredPrefixBlock {
                token_len: 512,
                kv_bytes: vec![2u8; 100],
                recurrent_sidecar: Some(vec![4u8; 40]),
                sidecar_sig: "s1".to_owned(),
            },
        );
        store.flush();

        let stats = store.stats();
        assert_eq!(stats.ssd_evictions, 1);
        assert_eq!(stats.ssd_blocks, 1);
        assert!(store.get(h0, Some("s1")).is_none());
        assert!(store.get(h1, Some("s1")).is_some());
        assert!(!sidecar_file_path(&dir, "s1", h0).exists());
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_header_length_and_mismatched_sidecar_generation_are_rejected() {
        let dir = temp_dir("gen_and_len");
        let chain = compute_prefix_block_chain(b"ns", &(0..300).collect::<Vec<_>>(), 256);
        let (_, h0) = chain[0];
        let store = open_store(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        put(
            &store,
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![1u8; 32],
                recurrent_sidecar: Some(vec![2u8; 32]),
                sidecar_sig: "s1".to_owned(),
            },
        );
        store.flush();

        // Replace sidecar with a valid-checksummed file from a DIFFERENT generation.
        let root = open_confined_cache_root(&dir).unwrap();
        let sc_rel = sidecar_rel_path("s1", h0);
        write_framed_atomic(&root, &sc_rel, h0, SIDECAR_MAGIC, 256, &[99u8; 32], None).unwrap();
        assert!(store.get(h0, Some("s1")).is_none());
        assert_eq!(store.stats().corrupt_rejections, 1);

        // Now write a valid block, then forge a 10 TiB payload_len in its header:
        // must fail cleanly before allocation instead of OOMing.
        put(
            &store,
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![3u8; 32],
                recurrent_sidecar: None,
                sidecar_sig: String::new(),
            },
        );
        store.flush();
        let kv_path = kv_file_path(&dir, h0);
        let mut raw = fs::read(&kv_path).unwrap();
        raw[16..24].copy_from_slice(&(10u64 << 40).to_le_bytes());
        fs::write(&kv_path, &raw).unwrap();
        assert!(store.get(h0, None).is_none());
        assert_eq!(store.stats().corrupt_rejections, 2);

        drop(root);
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_swapped_hash_file_and_tampered_token_len_header() {
        let dir = temp_dir("swap_and_header");
        let chain = compute_prefix_block_chain(b"ns", &(0..600).collect::<Vec<_>>(), 256);
        let (_, h0) = chain[0];
        let (_, h1) = chain[1];
        let store = open_store(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        put(
            &store,
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![11u8; 48],
                recurrent_sidecar: None,
                sidecar_sig: String::new(),
            },
        );
        put(
            &store,
            h1,
            TieredPrefixBlock {
                token_len: 512,
                kv_bytes: vec![22u8; 48],
                recurrent_sidecar: None,
                sidecar_sig: String::new(),
            },
        );
        store.flush();

        // 1. Overwrite h1's file with h0's intact bytes: must fail because
        //    the frame SHA-256 commits to the expected block hash.
        let p0 = kv_file_path(&dir, h0);
        let p1 = kv_file_path(&dir, h1);
        let bytes_h0 = fs::read(&p0).unwrap();
        fs::write(&p1, &bytes_h0).unwrap();
        assert!(store.get(h1, None).is_none());
        assert_eq!(store.stats().corrupt_rejections, 1);

        // 2. Flip token_len in h0's header without touching payload: must fail
        //    because the frame SHA-256 authenticates header fields too.
        let mut tampered = bytes_h0;
        tampered[8..16].copy_from_slice(&512u64.to_le_bytes());
        fs::write(&p0, &tampered).unwrap();
        assert!(store.get(h0, None).is_none());
        assert_eq!(store.stats().corrupt_rejections, 2);

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_and_enforces_owner_only_permissions() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dir = temp_dir("symlinks");
        let outside = temp_dir("outside_target");
        let secret_file = outside.join("secret.txt");
        fs::write(&secret_file, b"do-not-read-or-delete").unwrap();

        // 1. Symlinked cache root itself must be refused.
        let symlink_root = outside.join("cache_link");
        symlink(&dir, &symlink_root).unwrap();
        let err = open_store(TieredPrefixConfig {
            cache_dir: Some(symlink_root),
            ram_max_bytes: 0,
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .err()
        .expect("symlinked cache_dir root must be refused");
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);

        // 2. Write a legitimate block and assert owner-only 0o600 permissions.
        let chain = compute_prefix_block_chain(b"ns", &(0..300).collect::<Vec<_>>(), 256);
        let (_, h0) = chain[0];
        let store = open_store(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        put(
            &store,
            h0,
            TieredPrefixBlock {
                token_len: 256,
                kv_bytes: vec![5u8; 32],
                recurrent_sidecar: Some(vec![6u8; 16]),
                sidecar_sig: "s1".to_owned(),
            },
        );
        store.flush();
        let kv_path = kv_file_path(&dir, h0);
        let sc_path = sidecar_file_path(&dir, "s1", h0);
        assert_eq!(
            fs::metadata(&kv_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(&sc_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // 3. Replace kv_path with a symlink pointing to an outside file: `get`
        //    must reject it via O_NOFOLLOW and NEVER read or delete `secret_file`!
        fs::remove_file(&kv_path).unwrap();
        symlink(&secret_file, &kv_path).unwrap();
        assert!(store.get(h0, Some("s1")).is_none());
        assert_eq!(store.stats().corrupt_rejections, 1);
        assert_eq!(
            fs::read(&secret_file).unwrap(),
            b"do-not-read-or-delete",
            "outside symlink target must remain intact"
        );

        // 4. Symlinked shard directory inside cache_dir must be ignored by startup scan.
        let fake_shard_dir = outside.join("fake_shard");
        fs::create_dir_all(&fake_shard_dir).unwrap();
        let fake_hash = PrefixBlockHash([0xee; 32]);
        let fake_file = fake_shard_dir.join(format!("{}.nxkv", fake_hash.to_hex()));
        fs::write(&fake_file, b"outside-data").unwrap();
        symlink(&fake_shard_dir, dir.join("ee")).unwrap();

        drop(store);
        let reopened = open_store(TieredPrefixConfig {
            cache_dir: Some(dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .unwrap();
        assert_eq!(reopened.stats().ssd_blocks, 0);
        assert!(
            fake_file.exists(),
            "startup scan must not follow or delete outside symlinked shard"
        );

        // 5. Group/world-writable cache directory must be refused with PermissionDenied.
        let unsafe_dir = temp_dir("world_writable");
        fs::set_permissions(&unsafe_dir, fs::Permissions::from_mode(0o777)).unwrap();
        let err = open_store(TieredPrefixConfig {
            cache_dir: Some(unsafe_dir.clone()),
            ram_max_bytes: 0,
            ssd_max_bytes: 1024 * 1024,
            block_tokens: 256,
            max_pending_write_bytes: 1024 * 1024,
        })
        .err()
        .expect("world-writable cache root must be refused");
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(err.to_string().contains("chmod 0700"), "{err}");
        let _ = fs::remove_dir_all(&unsafe_dir);

        drop(reopened);
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
    }
}
