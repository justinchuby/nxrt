mod loaded;
pub use loaded::{LoadedModel, ProgramHandle};
use nxrt_engine::response_template;
use std::{
    collections::HashMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::Context;
use nxrt_engine::FimConfig;
use nxrt_engine::{GenerateOptions, GeneratePrompt, GenerateRequest, multimodal::MultimodalSpecs};
use nxrt_metadata::GenerationDefaults;
use nxrt_model_io::{ChatTemplate, Tokenizer};

use crate::{
    driver::EngineDriver, image_generation::ImagePipelineSpec, models_config::ModelSpec,
    state::ServerConfig, tool_protocol::ToolProtocol,
};

/// Policy used to choose which loaded model to evict when the loaded-model cap is
/// exceeded.  Only least-recently-used is implemented today; the enum exists so
/// future policies can be added without changing call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvictionPolicy {
    /// Evict the loaded model with the smallest `last_request_at`.
    #[default]
    Lru,
}

/// All per-model state bundled together.
///
/// Wrapped in `Arc` inside `ModelRegistry` so that route handlers can hold a
/// cheap clone of the pointer while the registry itself is also cheaply cloned
/// by Axum's `State` extractor.
pub struct ModelHandle {
    pub id: String,
    /// Source admitted for this loaded incarnation, independent of its alias.
    pub model_path: Arc<std::path::Path>,
    pub output_constraint: Option<crate::OutputConstraintDefault>,
    pub engine: EngineDriver,
    pub tokenizer: Arc<Tokenizer>,
    pub chat_template: Option<Arc<ChatTemplate>>,
    /// The exact declared tool protocol, resolved at package admission.  The
    /// adapter itself remains server-owned.
    pub tool_protocol: Option<ToolProtocol>,
    /// Retained solely to make an absent declaration actionable at request
    /// admission; it is not used to rediscover or guess a protocol.
    pub tool_protocol_metadata_path: Option<PathBuf>,
    pub model_max_context: Option<usize>,
    /// Deployment defaults and author-controlled override contracts have
    /// distinct request semantics.
    pub generation_policy: Option<GenerationPolicy>,
    pub fim_config: Option<FimConfig>,
    /// Declared image/audio input contracts, or `None` for a single decoder
    /// graph. Shared with the CLI so both front ends admit the same inputs.
    pub multimodal: Option<MultimodalSpecs>,
    pub speech: Option<crate::speech::SpeechCapability>,
    pub image_pipeline: Option<ImagePipelineSpec>,
    pub world_model: Option<crate::world_model::WorldModelSpec>,
    pub response_template: Option<Arc<response_template::ResponseTemplate>>,
    /// Epoch-millisecond timestamp of the last call to `ModelRegistry::resolve`.
    /// Initialised to construction time; updated on every resolve for LRU eviction.
    pub last_request_at: AtomicU64,
    /// When `true`, this model is exempt from LRU count and byte-budget eviction.
    pinned: AtomicBool,
    /// Estimated/governed resident memory footprint (bytes) used by
    /// `--max-loaded-memory` admission and eviction.
    resident_bytes: AtomicU64,
    /// Explicit active request leases guarding this handle against eviction.
    active_requests: AtomicUsize,
    /// Set only after a warmup generation completes successfully.
    warmed: AtomicBool,
    warmup_lock: std::sync::Mutex<()>,
    /// Last: the admitted source/cache outlives every serving consumer.
    pub prepared_model: Option<Arc<nxrt_engine::PreparedModel>>,
}

/// RAII lease marking a [`ModelHandle`] as actively serving an in-flight
/// request so LRU count and byte-budget eviction skip it until the lease drops.
pub struct ModelRequestLease {
    handle: Arc<ModelHandle>,
}

impl Drop for ModelRequestLease {
    fn drop(&mut self) {
        self.handle.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Everything needed to construct a [`ModelHandle`].
///
/// A struct rather than a long positional argument list: the fields are mostly
/// optional and same-typed, so positional construction was easy to get wrong.
pub struct ModelHandleParts {
    pub id: String,
    pub model_path: Arc<std::path::Path>,
    pub estimated_source_bytes: u64,
    pub engine: EngineDriver,
    pub tokenizer: Arc<Tokenizer>,
    pub chat_template: Option<Arc<ChatTemplate>>,
    pub response_template: Option<Arc<response_template::ResponseTemplate>>,
    pub tool_protocol: Option<ToolProtocol>,
    pub tool_protocol_metadata_path: Option<PathBuf>,
    pub model_max_context: Option<usize>,
    pub generation_policy: Option<GenerationPolicy>,
    pub fim_config: Option<FimConfig>,
    pub multimodal: Option<MultimodalSpecs>,
    pub speech: Option<crate::speech::SpeechCapability>,
    pub image_pipeline: Option<ImagePipelineSpec>,
    pub world_model: Option<crate::world_model::WorldModelSpec>,
}

/// A preset supplies fallbacks. A package also limits which controls a
/// caller can override. Never project the latter down to defaults at load.
pub enum GenerationPolicy {
    Preset(GenerationDefaults),
    Package(nxrt_metadata::GenerationContract),
}

impl ModelHandle {
    /// Advertised defaults for inspection. Requests use the full policy.
    pub fn generation_defaults(&self) -> Option<&GenerationDefaults> {
        match self.generation_policy.as_ref()? {
            GenerationPolicy::Preset(defaults) => Some(defaults),
            GenerationPolicy::Package(contract) => contract.defaults.as_ref(),
        }
    }

    pub fn new(parts: ModelHandleParts) -> Self {
        let ModelHandleParts {
            id,
            model_path,
            estimated_source_bytes,
            mut engine,
            tokenizer,
            chat_template,
            response_template,
            tool_protocol,
            tool_protocol_metadata_path,
            model_max_context,
            generation_policy,
            fim_config,
            multimodal,
            speech,
            image_pipeline,
            world_model,
        } = parts;
        // The only place a routable model gets its id, so it is also the only
        // place the engine learns which model's sessions it owns. Everything
        // that keys a session or a lease reads it back off the driver, which is
        // why the two can never disagree.
        engine.bind_model(&id);
        Self {
            id,
            model_path,
            output_constraint: None,
            prepared_model: None,
            engine,
            tokenizer,
            chat_template,
            tool_protocol,
            tool_protocol_metadata_path,
            model_max_context,
            generation_policy,
            fim_config,
            multimodal,
            speech,
            image_pipeline,
            world_model,
            response_template,
            last_request_at: AtomicU64::new(now_millis()),
            pinned: AtomicBool::new(false),
            resident_bytes: AtomicU64::new(estimated_source_bytes),
            active_requests: AtomicUsize::new(0),
            warmed: AtomicBool::new(false),
            warmup_lock: std::sync::Mutex::new(()),
        }
    }

    pub fn is_pinned(&self) -> bool {
        self.pinned.load(Ordering::Acquire)
    }

    pub fn set_pinned(&self, pinned: bool) {
        self.pinned.store(pinned, Ordering::Release);
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes.load(Ordering::Relaxed)
    }

    pub fn acquire_lease(self: &Arc<Self>) -> ModelRequestLease {
        self.active_requests.fetch_add(1, Ordering::AcqRel);
        ModelRequestLease {
            handle: Arc::clone(self),
        }
    }

    pub fn active_request_count(&self) -> usize {
        let explicit = self.active_requests.load(Ordering::Acquire);
        let worker_turns: usize = self
            .engine
            .worker_statuses()
            .into_iter()
            .map(|status| status.worker.active_turns)
            .sum();
        explicit.max(worker_turns)
    }

    /// Session ownership outlives a turn and need not retain a model handle.
    fn is_eviction_protected(handle: &Arc<Self>) -> bool {
        handle.is_pinned()
            || handle.active_requests.load(Ordering::Acquire) > 0
            || Arc::strong_count(handle) > 1
            || handle.engine.workers.has_sessions()
            || handle.engine.workers.has_turns()
    }

    /// Stop this model's engine worker and wait for it to exit.
    ///
    /// **Blocking.** The engine is thread-affine: its ORT sessions, KV pages,
    /// and device allocations are destroyed on the worker thread that created
    /// them, and this is the call that makes that destruction ordered with
    /// respect to the caller instead of merely eventual.
    pub fn shutdown(&self) {
        self.engine.shutdown();
    }

    /// Run one deterministic generation matching the loaded model's output
    /// contract to initialize lazy runtime allocations.
    fn warmup(&self) -> anyhow::Result<Duration> {
        if self.warmed.load(Ordering::Acquire) {
            return Ok(Duration::ZERO);
        }
        let _guard = self
            .warmup_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("model warmup lock poisoned"))?;
        if self.warmed.load(Ordering::Acquire) {
            return Ok(Duration::ZERO);
        }
        let started = Instant::now();
        if let Some(image_pipeline) = &self.image_pipeline {
            let request = image_pipeline.warmup_request(&self.tokenizer, self.model_max_context)?;
            self.engine.warmup_image(request)?;
        } else {
            let prompt = self
                .tokenizer
                .encode("warmup")
                .context("failed to tokenize warmup prompt")?;
            self.engine.warmup(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(prompt),
                options: GenerateOptions {
                    max_new_tokens: 1,
                    max_context: self.model_max_context,
                    ..GenerateOptions::default()
                },
            })?;
        }
        self.warmed.store(true, Ordering::Release);
        Ok(started.elapsed())
    }
}

/// Current registry authority, not a constructor progress journal or backing-release claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelLifecycle {
    Unloaded,
    Loading,
    Loaded,
}
impl ModelLifecycle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::Loading => "loading",
            Self::Loaded => "loaded",
        }
    }
}
/// An effective registry removal/cancellation; pending constructors retain their completion owners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnloadOutcome {
    RemovedReady,
    CancelledPreparing,
}

/// Loaded/available status for a single model, returned by the admin listing.
#[derive(Debug, Clone)]
pub struct ModelStatus {
    pub id: String,
    pub lifecycle: ModelLifecycle,
    pub executable: bool,
    pub cached: bool,
    pub artifacts: Option<crate::model_hub::GgufArtifacts>,
    pub transfer: Option<crate::model_management::TransferSnapshot>,
    pub is_default: bool,
    /// `last_request_at` (epoch millis) if the model is currently loaded.
    pub last_request_at: Option<u64>,
    /// Whether this model is pinned against LRU eviction.
    pub pinned: bool,
    /// Estimated/governed resident bytes while loaded.
    pub resident_bytes: Option<u64>,
    /// Active in-flight requests / turns on this model while loaded.
    pub active_requests: usize,
}

/// Typed 503 when a model estimate cannot fit the loaded-model budget.
#[derive(Debug)]
pub struct ModelMemoryBudgetExceeded {
    pub model: String,
    pub incoming_bytes: u64,
    pub loaded_bytes: u64,
    pub budget_bytes: u64,
    pub blocking: String,
}

impl fmt::Display for ModelMemoryBudgetExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.incoming_bytes > self.budget_bytes {
            return write!(
                f,
                "cannot load model '{}': the on-disk source estimate of {} B alone exceeds \
                 the {} B --max-loaded-memory budget; select a smaller model or raise the limit",
                self.model, self.incoming_bytes, self.budget_bytes,
            );
        }
        write!(
            f,
            "cannot load model '{}' (~{} B): loaded models already use {} B of the \
             {} B --max-loaded-memory budget ({}). Park or close sessions, unpin an idle model, \
             wait for active requests to finish, or raise --max-loaded-memory",
            self.model, self.incoming_bytes, self.loaded_bytes, self.budget_bytes, self.blocking,
        )
    }
}

impl std::error::Error for ModelMemoryBudgetExceeded {}

#[derive(Debug, thiserror::Error)]
pub enum ModelEvictionBlocked {
    #[error(
        "cannot load model '{model}' under --max-loaded-models={limit}. No idle victim available ({blocking}). Park or close sessions, unpin an idle model, wait for active requests, or raise the limit"
    )]
    Count {
        model: String,
        limit: usize,
        blocking: String,
    },
    #[error(
        "cannot load model '{model}' because worker admission on '{victim}' changed during eviction. Retry after active work finishes or park its sessions"
    )]
    Busy { model: String, victim: String },
}

/// Typed 409 error returned by `POST /v1/admin/reload` when an incoming spec
/// collides with a managed cache/preset entry or duplicates an ID.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
pub struct ReloadConflictError {
    pub message: String,
}

/// Summary returned by `POST /v1/admin/reload` / [`ModelRegistry::reload_specs`].
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ReloadReport {
    pub added: Vec<String>,
    pub updated: Vec<String>,
    pub removed: Vec<String>,
    pub unchanged: Vec<String>,
    pub loaded: Vec<String>,
    pub failed: Vec<ReloadFailure>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ReloadFailure {
    pub id: String,
    pub error: String,
}

/// A configured path never grants managed-cache deletion authority.
#[derive(Clone)]
enum Registration {
    Configured(ModelSpec),
    Preset {
        spec: ModelSpec,
        package: Option<Arc<crate::model_cache::PublishedPackage>>,
        // Preserve a cached source shadowed by an operator's router preset.
        cached_source: Option<Arc<crate::model_cache::PublishedPackage>>,
        deduplicate: bool,
    },
    RemotePreset {
        source: Arc<RemotePresetSource>,
        publication: RemotePublication,
        cached_source: Option<Arc<crate::model_cache::PublishedPackage>>,
    },
    Cached(Arc<crate::model_cache::PublishedPackage>),
    Transfer(Arc<crate::model_management::TransferJob>),
}

/// A router declaration is not an executable package or an admitted transfer.
/// Only the registry creates this reservation; the manager validates it against
/// the still-registered declaration before starting a download.
pub struct RemotePresetSource {
    id: String,
    request: crate::model_hub::HubModel,
    runtime: crate::ModelPresetRuntime,
    deduplicate: bool,
}
impl RemotePresetSource {
    pub fn request(&self) -> &crate::model_hub::HubModel {
        &self.request
    }
}
#[derive(Clone)]
enum RemotePublication {
    Pending,
    Transfer(Arc<crate::model_management::TransferJob>),
    Published(Arc<crate::model_cache::PublishedPackage>),
}

impl Registration {
    fn pins_managed_files(
        &self,
        plan: &crate::model_hub::DownloadPlan,
        names: &std::collections::BTreeSet<String>,
    ) -> bool {
        let shares = |package: &Arc<crate::model_cache::PublishedPackage>| {
            package.plan().same_source(plan)
                && package.plan().files().any(|(name, _)| names.contains(name))
        };
        match self {
            Self::Preset {
                package,
                cached_source,
                ..
            } => package.as_ref().is_some_and(shares) || cached_source.as_ref().is_some_and(shares),
            Self::RemotePreset {
                publication,
                cached_source,
                ..
            } => {
                matches!(publication, RemotePublication::Published(package) if shares(package))
                    || cached_source.as_ref().is_some_and(shares)
            }
            _ => false,
        }
    }
    fn spec(&self) -> anyhow::Result<ModelSpec> {
        match self {
            Self::Configured(spec) | Self::Preset { spec, .. } => Ok(spec.clone()),
            Self::Cached(package) => package.executable_spec(),
            Self::RemotePreset {
                source,
                publication: RemotePublication::Published(package),
                ..
            } => {
                let mut spec = package.executable_spec()?;
                spec.id = source.id.clone();
                spec.warmup = source.runtime.warmup;
                spec.preset = Some(source.runtime.clone());
                Ok(spec)
            }
            Self::RemotePreset { source, .. } => Err(anyhow::Error::new(
                crate::model_management::ModelError::unavailable(format!(
                    "remote preset '{}' is unresolved or was cancelled while loading; retry /models/load or inference to resolve its managed source",
                    source.id
                )),
            )),
            Self::Transfer(job) => Err(ModelDownloadPending {
                model: job.id().into(),
            }
            .into()),
        }
    }
    fn package(&self) -> Option<Arc<crate::model_cache::PublishedPackage>> {
        match self {
            Self::Configured(_) | Self::Transfer(_) => None,
            Self::Cached(package)
            | Self::Preset {
                package: Some(package),
                ..
            } => Some(Arc::clone(package)),
            Self::Preset { package: None, .. } => None,
            Self::RemotePreset {
                publication: RemotePublication::Published(package),
                ..
            } => Some(Arc::clone(package)),
            Self::RemotePreset { .. } => None,
        }
    }
}
#[derive(Debug, thiserror::Error)]
#[error(
    "model '{model}' has an incomplete download; wait for completion or POST /models to resume it before inference"
)]
pub struct ModelDownloadPending {
    model: String,
}
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone)]
pub struct ModelLoadObserver(pub Arc<dyn Fn(nxrt_engine::ModelLoadPhase) + Send + Sync>);
#[cfg(any(test, feature = "test-support"))]
impl std::fmt::Debug for ModelLoadObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ModelLoadObserver")
    }
}

/// Mutation cannot forget to invalidate an in-progress model construction.
/// Only immutable map access dereferences; every writable operation cancels
/// the previous ticket before changing or borrowing its registration.
#[derive(Default)]
struct Registrations {
    entries: HashMap<String, Registration>,
    loading: HashMap<String, nxrt_engine::ModelLoadControl>,
}
impl std::ops::Deref for Registrations {
    type Target = HashMap<String, Registration>;
    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}
impl Registrations {
    fn cancel_load(&mut self, id: &str) -> bool {
        if let Some(control) = self.loading.remove(id) {
            control.cancel();
            true
        } else {
            false
        }
    }
    fn insert(&mut self, id: String, value: Registration) -> Option<Registration> {
        self.cancel_load(&id);
        self.entries.insert(id, value)
    }
    fn remove(&mut self, id: &str) -> Option<Registration> {
        self.cancel_load(id);
        self.entries.remove(id)
    }
    fn get_mut(&mut self, id: &str) -> Option<&mut Registration> {
        self.cancel_load(id);
        self.entries.get_mut(id)
    }
    fn begin_load(
        &mut self,
        id: &str,
        control: nxrt_engine::ModelLoadControl,
    ) -> anyhow::Result<nxrt_engine::ModelLoadControl> {
        anyhow::ensure!(
            self.entries.contains_key(id),
            "model '{id}' registration was removed before preparation; register its source and retry"
        );
        self.cancel_load(id);
        self.loading.insert(id.into(), control.clone());
        Ok(control)
    }
    fn finish_load(
        &mut self,
        id: &str,
        control: &nxrt_engine::ModelLoadControl,
    ) -> anyhow::Result<()> {
        control.check(nxrt_engine::ModelLoadPhase::RegistryPublication)?;
        anyhow::ensure!(
            self.loading
                .get(id)
                .is_some_and(|current| current.is_same_load(control))
                && self.entries.contains_key(id),
            "model '{id}' source registration changed during construction; the unregistered candidate was not published, retry against the current source"
        );
        self.loading.remove(id);
        Ok(())
    }
}
// A concrete constructor supervisor remains owned until its actual blocking
// initialization and rejected candidate teardown have completed.
struct LoadOperation {
    control: nxrt_engine::ModelLoadControl,
    done: tokio::sync::watch::Receiver<bool>,
}
/// Dropping an async load waiter is an explicit cancellation policy. The
/// blocking constructor retains the same ticket and observes its checkpoints.
struct LoadWaiter {
    control: nxrt_engine::ModelLoadControl,
    published: bool,
}
impl Drop for LoadWaiter {
    fn drop(&mut self) {
        if !self.published {
            self.control.cancel();
        }
    }
}

/// Cold rollback owns exactly the original ticket, never a replacement load or ready handle.
struct LoadAttemptGuard {
    inner: Arc<RwLock<RegistryInner>>,
    id: String,
    control: nxrt_engine::ModelLoadControl,
    published: bool,
}
impl Drop for LoadAttemptGuard {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        self.control.cancel();
        let mut inner = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        if inner
            .available
            .loading
            .get(&self.id)
            .is_some_and(|current| current.is_same_load(&self.control))
        {
            inner.available.loading.remove(&self.id);
        }
    }
}

/// Mutable interior of the registry, guarded by a single `RwLock`.
struct RegistryInner {
    startup_defaults: Option<crate::ModelPresetRuntime>,
    source_defaults: crate::startup_source::SourceOverrides,
    cached_defaults: HashMap<String, crate::ModelPresetRuntime>,
    /// Currently loaded models, keyed by id.
    models: HashMap<String, LoadedModel>,
    retired: Vec<crate::worker::WorkerExitWitness>,
    /// Loaded ids in insertion order (first load wins for each id).
    order: Vec<String>,
    /// Id of the default model.  Set once at construction and never overwritten,
    /// even if the model is later unloaded (it is lazily reloaded on demand).
    default_id: Option<String>,
    /// Every configured spec, whether currently loaded or not.  Populated fully
    /// at startup so that lazy / unloaded models can be (re)loaded on demand.
    available: Registrations,
    /// Admin pin/unpin overrides persisted across unload/reload cycles.
    pinned_overrides: HashMap<String, bool>,
    /// Estimated byte reservations held by in-flight model loads so concurrent
    /// loads of distinct IDs cannot jointly exceed `--max-loaded-memory`.
    in_flight_load_bytes: HashMap<String, u64>,
    /// Bytes of recently removed/unloaded incarnations whose engine workers have
    /// not yet exited (e.g., still draining an in-flight request).
    retired_bytes: Vec<(Vec<crate::worker::WorkerExitWitness>, u64)>,
}

/// RAII guard releasing an `in_flight_load_bytes` reservation on error,
/// cancellation, or publication.
struct LoadBudgetReservation {
    inner: Arc<RwLock<RegistryInner>>,
    id: String,
    active: bool,
}

impl LoadBudgetReservation {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for LoadBudgetReservation {
    fn drop(&mut self) {
        if self.active
            && let Ok(mut inner) = self.inner.write()
        {
            inner.in_flight_load_bytes.remove(&self.id);
        }
    }
}

#[derive(Debug)]
pub struct RegistryError;

impl fmt::Display for RegistryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("registry lock poisoned")
    }
}

impl std::error::Error for RegistryError {}

#[derive(Debug)]
pub enum WarmupError {
    Registry(RegistryError),
    NotLoaded,
    Failed(anyhow::Error),
}

impl fmt::Display for WarmupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Registry(error) => error.fmt(formatter),
            Self::NotLoaded => formatter.write_str("model is not loaded"),
            Self::Failed(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for WarmupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Registry(error) => Some(error),
            Self::NotLoaded => None,
            Self::Failed(error) => error.source(),
        }
    }
}

/// Registry of models, providing runtime load / unload / lazy-load with LRU
/// eviction.
///
/// The registry is a cheaply-cloneable shared handle: cloning it clones a few
/// `Arc`s, so all callers of the same runtime share one registry.
/// All mutable state lives behind `Arc<RwLock<RegistryInner>>`.
///
/// **Locking discipline:** model preparation and the wait for worker readiness
/// happen outside the lock. Lazy loading waits from `tokio::task::spawn_blocking`,
/// while `Engine::from_dir` itself runs on the new owner worker. The `RwLock` is
/// held only for short synchronous map mutations and never across an `.await`.
#[derive(Clone)]
pub struct ModelRegistry {
    pub(crate) residents: Arc<crate::host::Residents>,
    load_operations: Arc<std::sync::Mutex<Vec<LoadOperation>>>,
    stopping: tokio::sync::watch::Sender<bool>,
    inner: Arc<RwLock<RegistryInner>>,
    /// Server configuration needed to (re)build handles at runtime: engine
    /// config, queue depth, the loaded-model cap and the eviction policy.
    config: Arc<ServerConfig>,
    /// Per-id load guards, ensuring two concurrent requests for the same lazy id
    /// build the model only once; the second waiter observes the first result.
    load_locks: Arc<tokio::sync::Mutex<HashMap<String, std::sync::Weak<tokio::sync::Mutex<()>>>>>,
    policy_lock: Arc<tokio::sync::RwLock<()>>,
    /// Serializes `POST /v1/admin/reload` calls so concurrent reloads diff
    /// against a consistent registry snapshot.
    reload_lock: Arc<tokio::sync::Mutex<()>>,
    authority_provider: Arc<nxrt_engine::ResourceManager>,
    manager: Arc<std::sync::Mutex<Option<crate::model_management::WeakModelManager>>>,
}

fn package_satisfies_remote(
    package: &crate::model_cache::PublishedPackage,
    request: &crate::model_hub::HubModel,
) -> bool {
    package.plan().covers_request(request)
        || (package.plan().is_executable()
            && package.request().revision_identity() == request.revision_identity())
}

fn transfer_for_registration<'a>(
    registration: &'a Registration,
    inner: &'a RegistryInner,
) -> Option<&'a Arc<crate::model_management::TransferJob>> {
    match registration {
        Registration::Transfer(job)
        | Registration::RemotePreset {
            publication: RemotePublication::Transfer(job),
            ..
        } => Some(job),
        Registration::RemotePreset {
            source,
            publication: RemotePublication::Pending,
            ..
        } => match inner.available.get(source.request.id()) {
            Some(
                Registration::Transfer(job)
                | Registration::RemotePreset {
                    publication: RemotePublication::Transfer(job),
                    ..
                },
            ) => Some(job),
            _ => None,
        },
        _ => None,
    }
}

fn remote_download_authorized(
    inner: &RegistryInner,
    request: &crate::model_hub::HubModel,
    reservation: Option<&Arc<RemotePresetSource>>,
) -> bool {
    let Some(reservation) = reservation else {
        return false;
    };
    reservation.request == *request
        && matches!(inner.available.get(&reservation.id), Some(Registration::RemotePreset { source, .. }) if Arc::ptr_eq(source, reservation))
        && matches!(inner.available.get(request.id()), Some(Registration::RemotePreset { source, .. }) if source.request == *request)
}

/// A lookup failure is distinct from a failed constructor. The original
/// constructor errors remain available for callers to classify.
#[derive(Debug, thiserror::Error)]
pub enum ModelResolutionError {
    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error("model '{0}' is a finite program, select its declared application interface")]
    Unsupported(String),
    #[error("no model is ready; register a model or select a configured default")]
    NoDefault,
    #[error("model '{0}' not found")]
    Unknown(String),
    #[error("failed to load model '{id}': {source:#}")]
    Load {
        id: String,
        #[source]
        source: anyhow::Error,
    },
}

mod loading;
mod reload;
mod shutdown;
impl ModelRegistry {
    pub fn bind_model_manager(
        &self,
        manager: crate::model_management::WeakModelManager,
    ) -> anyhow::Result<()> {
        *self.manager.lock().map_err(|_| {
            anyhow::anyhow!("model manager binding lock is poisoned; restart the server")
        })? = Some(manager);
        Ok(())
    }

    pub fn is_remote_preset(&self, id: &str) -> Result<bool, RegistryError> {
        Ok(matches!(
            self.read()?.available.get(id),
            Some(Registration::RemotePreset { .. })
        ))
    }
    pub fn managed_operation_id(&self, id: &str) -> Result<String, RegistryError> {
        let inner = self.read()?;
        Ok(inner
            .available
            .get(id)
            .and_then(|registration| transfer_for_registration(registration, &inner))
            .map_or_else(|| id.to_owned(), |job| job.id().to_owned()))
    }

    pub fn authorizes_remote_download(
        &self,
        request: &crate::model_hub::HubModel,
        reservation: Option<&Arc<RemotePresetSource>>,
    ) -> Result<bool, RegistryError> {
        let inner = self.read()?;
        Ok(remote_download_authorized(&inner, request, reservation))
    }

    pub fn register_remote_preset(
        &self,
        id: String,
        request: crate::model_hub::HubModel,
        runtime: crate::ModelPresetRuntime,
        deduplicate: bool,
    ) -> anyhow::Result<()> {
        let source = Arc::new(RemotePresetSource {
            id: id.clone(),
            request,
            runtime,
            deduplicate,
        });
        let mut inner = self.write()?;
        let (mut publication, cached_source) = match inner.available.get(&id) {
            Some(Registration::RemotePreset {
                source: current, ..
            }) if current.request == source.request
                && current.runtime == source.runtime
                && current.deduplicate == source.deduplicate =>
            {
                return Ok(());
            }
            None => (RemotePublication::Pending, None),
            Some(Registration::Cached(package)) => {
                let publication = if package_satisfies_remote(package, &source.request) {
                    RemotePublication::Published(Arc::clone(package))
                } else {
                    RemotePublication::Pending
                };
                (publication, Some(Arc::clone(package)))
            }
            Some(Registration::Transfer(job)) if job.request() == &source.request => {
                (RemotePublication::Transfer(Arc::clone(job)), None)
            }
            _ => anyhow::bail!(
                "remote preset id '{id}' conflicts with another configured source or a different incomplete transfer; choose a distinct section name or cancel the conflicting transfer"
            ),
        };
        if matches!(publication, RemotePublication::Pending)
            && let Some(Registration::Cached(package)) = inner.available.get(source.request.id())
            && package_satisfies_remote(package, &source.request)
        {
            publication = RemotePublication::Published(Arc::clone(package));
        }
        if inner.default_id.is_none()
            || (source.deduplicate && inner.default_id.as_deref() == Some(source.request.id()))
        {
            inner.default_id = Some(id.clone());
        }
        inner.available.insert(
            id,
            Registration::RemotePreset {
                source,
                publication,
                cached_source,
            },
        );
        Ok(())
    }

    async fn resolve_remote_before_load(&self, id: &str) -> anyhow::Result<()> {
        let source = match self.registration_for(id)? {
            Some(Registration::RemotePreset {
                publication: RemotePublication::Published(_),
                ..
            }) => return Ok(()),
            Some(Registration::RemotePreset { source, .. }) => source,
            _ => return Ok(()),
        };
        let manager = self.manager.lock().map_err(|_| anyhow::anyhow!("model manager binding lock is poisoned; restart the server"))?.as_ref().and_then(|manager| manager.upgrade()).ok_or_else(|| anyhow::anyhow!("remote preset '{id}' needs a live managed downloader; configure --model-cache-dir and restart"))?;
        // Publication takes the source id's load_guard. Do not hold any load
        // guard or registry lock while waiting for metadata, quota or HTTP.
        let package = manager
            .download_for_preset(Arc::clone(&source))
            .await
            .with_context(|| format!("resolve remote preset '{id}' before loading"))?;
        self.publish_remote_preset_source(id, &source, package)
    }

    fn publish_remote_preset_source(
        &self,
        id: &str,
        source: &Arc<RemotePresetSource>,
        package: Arc<crate::model_cache::PublishedPackage>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            package_satisfies_remote(&package, &source.request),
            "remote preset '{id}' resolved a different immutable source selection; keep its original source or delete the conflicting cache entry"
        );
        let mut inner = self.write()?;
        // Concurrent resolvers may finish after the first caller has started
        // construction. Publication of this unchanged declaration is idempotent;
        // do not take a mutable registration borrow that cancels its load ticket.
        match inner.available.get(id) {
            Some(Registration::RemotePreset {
                source: current,
                publication,
                ..
            }) if Arc::ptr_eq(current, source) => {
                if matches!(publication, RemotePublication::Published(_)) {
                    return Ok(());
                }
            }
            _ => anyhow::bail!(
                "remote preset '{id}' changed while its download completed; retry against the current catalog"
            ),
        }
        let Some(Registration::RemotePreset {
            publication,
            cached_source,
            ..
        }) = inner.available.get_mut(id)
        else {
            anyhow::bail!(
                "remote preset '{id}' changed while its download completed; retry against the current catalog"
            )
        };
        if package.id() == id {
            *cached_source = Some(Arc::clone(&package));
        }
        *publication = RemotePublication::Published(package);
        Ok(())
    }

    pub fn aggregate_growth_metrics(
        &self,
    ) -> anyhow::Result<Option<nxrt_engine::MappedGrowthMetrics>> {
        self.authority_provider.aggregate_growth_metrics()
    }

    fn config_for_load(&self) -> anyhow::Result<ServerConfig> {
        let mut config = (*self.config).clone();
        config.engine_config.limits.vram_limit = self.authority_provider.configured_limit()?;
        Ok(config)
    }

    /// Reconfigure the process-wide device policy and every loaded engine.
    ///
    /// The server exposes one unqualified VRAM flag, so this applies to all
    /// device compatibility domains. A failed shrink is rejected by the
    /// provider before either current ledgers or future-load policy changes.
    pub async fn set_vram_limit(
        &self,
        limit: nxrt_engine::ResourceLimit,
    ) -> anyhow::Result<Option<nxrt_engine::ResourceSnapshot>> {
        let _policy = self.policy_lock.write().await;
        if !self.config.engine_config.allow_runtime_override {
            return Err(nxrt_engine::EngineResourceError::RuntimeOverrideDisabled.into());
        }
        let old_limit = self.authority_provider.configured_limit()?;
        let handles = self
            .read()?
            .models
            .values()
            .filter_map(LoadedModel::engine)
            .cloned()
            .collect::<Vec<_>>();
        if handles.is_empty() {
            self.authority_provider.reconfigure_limit(limit)?;
            return Ok(None);
        }
        // Drain and hold every admission permit so no request can consume
        // newly exposed headroom between provider commit and per-engine commit.
        let mut admission_guards = Vec::with_capacity(handles.len());
        for handle in &handles {
            admission_guards.push(
                Arc::clone(&handle.engine.generation_capacity)
                    .acquire_many_owned(handle.engine.generation_capacity_size)
                    .await
                    .map_err(|_| anyhow::anyhow!("engine admission semaphore closed"))?,
            );
        }
        self.authority_provider.reconfigure_limit(limit)?;
        let mut latest = None;
        let mut updated = Vec::new();
        for handle in handles {
            match handle.engine.set_vram_limit(limit).await {
                Ok(Ok(snapshot)) => {
                    latest = Some(snapshot);
                    updated.push(handle);
                }
                Ok(Err(error)) => {
                    let _ = self.authority_provider.reconfigure_limit(old_limit);
                    for updated_handle in updated {
                        let _ = updated_handle.engine.set_vram_limit(old_limit).await;
                    }
                    return Err(error.into());
                }
                Err(error) => {
                    let _ = self.authority_provider.reconfigure_limit(old_limit);
                    for updated_handle in updated {
                        let _ = updated_handle.engine.set_vram_limit(old_limit).await;
                    }
                    return Err(error);
                }
            }
        }
        Ok(latest)
    }

    pub async fn aggregate_resource_snapshot(
        &self,
    ) -> anyhow::Result<Option<nxrt_engine::ResourceSnapshot>> {
        let handle = self.read()?.models.values().next().cloned();
        let Some(handle) = handle else {
            return Ok(None);
        };
        let mut snapshot = match handle {
            LoadedModel::Engine(h) => h.engine.resource_snapshot().await?,
            LoadedModel::Program(h) => h.driver.resources.snapshot(),
        };
        if let Some((used, limit, headroom)) = self.authority_provider.aggregate_vram()? {
            snapshot.vram.used = used;
            snapshot.vram.limit = limit;
            snapshot.vram.headroom = headroom;
            // Keep `resolved_limits.vram_bytes` honest: it is the resolved device
            // (VRAM) capacity limit, which stays `None` when the device capacity
            // could not be measured (#947). The aggregate authority ceiling on a
            // device-less box is a host-RAM-derived advisory bound (surfaced via
            // `vram.limit`), not a measured VRAM capacity, so do not relabel it
            // as one. Only refresh it when a real device capacity was resolved.
            if snapshot.resolved_limits.vram_bytes.is_some() {
                snapshot.resolved_limits.vram_bytes = Some(limit);
            }
        }
        Ok(Some(snapshot))
    }

    pub fn any_loaded(&self) -> Result<Option<Arc<ModelHandle>>, RegistryError> {
        Ok(self
            .read()?
            .models
            .values()
            .find_map(LoadedModel::engine)
            .cloned())
    }

    pub fn memory_strategy_plans(
        &self,
    ) -> Result<Vec<(String, Arc<nxrt_engine::MemoryStrategyPlan>)>, RegistryError> {
        Ok(self
            .read()?
            .models
            .iter()
            .filter_map(|(id, h)| Some((id.clone(), h.engine()?.engine.memory_strategy_plan())))
            .collect())
    }

    pub fn worker_statuses(
        &self,
    ) -> Result<Vec<(String, crate::driver::WorkerRuntimeStatus)>, RegistryError> {
        let inner = self.read()?;
        Ok(Self::collect_workers(&inner))
    }

    pub(crate) fn health(&self) -> Result<crate::RuntimeHealthSnapshot, RegistryError> {
        let (default_model, loading, workers) = {
            let inner = self.read()?;
            let loading = inner
                .default_id
                .as_ref()
                .is_some_and(|id| inner.available.loading.contains_key(id));
            (
                inner.default_id.clone(),
                loading,
                Self::collect_workers(&inner),
            )
        };
        let memory = self
            .authority_provider
            .allocation_registry()
            .release_health()
            .map_err(|_| RegistryError)?;
        let mut report = crate::RuntimeHealthSnapshot {
            state: crate::RuntimeHealth::Healthy,
            ready: false,
            default_model,
            workers,
            quarantined_bytes: 0,
            quarantined_allocations: 0,
            pending_release_bytes: 0,
            oldest_pending_release: Default::default(),
            device_losses: memory.device_losses,
            completion_unknown: memory.completion_unknown,
            lost_mechanisms: 0,
        };
        for m in memory.mechanisms {
            report.quarantined_bytes = report.quarantined_bytes.saturating_add(m.quarantined_bytes);
            report.quarantined_allocations += m.quarantined_allocations;
            report.pending_release_bytes = report
                .pending_release_bytes
                .saturating_add(m.queued_release_bytes);
            report.oldest_pending_release =
                report.oldest_pending_release.max(m.oldest_queued_release);
            report.lost_mechanisms +=
                usize::from(m.lifecycle == nxrt_memory_api::MechanismLifecycle::DeviceLost);
        }
        report.classify(self.is_stopping(), loading);
        Ok(report)
    }

    fn collect_workers(inner: &RegistryInner) -> Vec<(String, crate::driver::WorkerRuntimeStatus)> {
        let mut model_ids = inner.models.keys().cloned().collect::<Vec<_>>();
        model_ids.sort();
        model_ids
            .into_iter()
            .flat_map(|model_id| {
                inner.models[&model_id]
                    .statuses()
                    .into_iter()
                    .map(move |status| (model_id.clone(), status))
            })
            .collect()
    }

    /// Build a registry from a list of specs, loading the eager ones immediately.
    ///
    /// All specs (eager or not) are recorded in `available`.  Eager specs are also
    /// built and inserted into `models`; non-eager specs are left for lazy loading.
    /// The first spec in the list becomes the default model.
    ///
    /// This is a **blocking** constructor (it builds eager models synchronously)
    /// and is only called at startup.
    pub fn from_sources(
        specs: &[ModelSpec],
        cached: Vec<Arc<crate::model_cache::PublishedPackage>>,
        config: ServerConfig,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !specs.is_empty()
                || !cached.is_empty()
                || config.model_cache_dir.is_some()
                || config.engine_config.resources.is_some(),
            "at least one model source is required; configure a model or enable a managed cache"
        );
        let mut available = HashMap::new();
        for spec in specs {
            available.insert(spec.id.clone(), Registration::Configured(spec.clone()));
        }
        for package in cached {
            anyhow::ensure!(
                !available.contains_key(package.id()),
                "cached model '{}' conflicts with an operator-configured model; choose a different configured id or a separate cache",
                package.id()
            );
            available.insert(package.id().into(), Registration::Cached(package));
        }
        let default_id = specs.first().map(|spec| spec.id.clone()).or_else(|| {
            available
                .iter()
                .filter(|(_, source)| match source {
                    Registration::Cached(package) => package.is_executable(),
                    _ => true,
                })
                .map(|(id, _)| id)
                .min()
                .cloned()
        });
        let inner = RegistryInner {
            startup_defaults: None,
            source_defaults: Default::default(),
            cached_defaults: HashMap::new(),
            models: HashMap::new(),
            retired: Vec::new(),
            order: Vec::new(),
            default_id,
            available: Registrations {
                entries: available,
                loading: HashMap::new(),
            },
            pinned_overrides: HashMap::new(),
            in_flight_load_bytes: HashMap::new(),
            retired_bytes: Vec::new(),
        };
        let authority_provider = config
            .engine_config
            .resources
            .as_ref()
            .map(|r| r.manager())
            .unwrap_or_else(|| {
                Arc::new(nxrt_engine::ResourceManager::new(
                    config.engine_config.limits.vram_limit,
                ))
            });
        let registry = Self {
            load_operations: Arc::new(std::sync::Mutex::new(Vec::new())),
            residents: Default::default(),
            stopping: tokio::sync::watch::channel(false).0,
            inner: Arc::new(RwLock::new(inner)),
            config: Arc::new(config.clone()),
            load_locks: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            policy_lock: Arc::new(tokio::sync::RwLock::new(())),
            reload_lock: Arc::new(tokio::sync::Mutex::new(())),
            authority_provider,
            manager: Arc::new(std::sync::Mutex::new(None)),
        };
        for spec in specs.iter().filter(|s| s.eager) {
            if let Some(max_bytes) = config.max_loaded_memory_bytes {
                let incoming_bytes = spec.estimated_source_bytes();
                let pre_evicted = registry.write()?.evict_for_incoming(
                    None,
                    Some(max_bytes),
                    incoming_bytes,
                    &spec.id,
                )?;
                if !pre_evicted.is_empty() {
                    release_handles(pre_evicted);
                }
            }
            tracing::info!(id = %spec.id, path = %spec.path.display(), "loading model");
            let handle = LoadedModel::build(
                spec,
                &config,
                Arc::clone(&registry.authority_provider),
                nxrt_engine::ModelLoadControl::uncancelled(),
            )
            .with_context(|| {
                format!(
                    "failed to load model '{}' from '{}'",
                    spec.id,
                    spec.path.display()
                )
            })?;
            let post_evicted = {
                let mut inner = registry.write()?;
                let evicted = inner.evict_for_incoming(
                    config.max_loaded_models,
                    config.max_loaded_memory_bytes,
                    handle.resident_bytes(),
                    &spec.id,
                )?;
                inner.insert_loaded(handle);
                evicted
            };
            if !post_evicted.is_empty() {
                release_handles(post_evicted);
            }
            if spec.warmup {
                let warmup_registry = registry.clone();
                let warmup_id = spec.id.clone();
                std::thread::spawn(move || warmup_registry.warmup(&warmup_id))
                    .join()
                    .map_err(|_| anyhow::anyhow!("model warmup thread panicked"))?
                    .with_context(|| format!("failed to warm model '{}'", spec.id))?;
            }
        }
        Ok(registry)
    }

    /// Resolve the exact requested model, loading a registered cold model on
    /// demand. Only an empty or whitespace request selects the default.
    pub async fn resolve_or_load(
        &self,
        requested: &str,
    ) -> Result<Arc<ModelHandle>, ModelResolutionError> {
        self.resolve_or_load_resident(requested)
            .await?
            .into_engine()
    }

    pub async fn resolve_or_load_resident(
        &self,
        requested: &str,
    ) -> Result<LoadedModel, ModelResolutionError> {
        if let Some(handle) = self.lookup_resident(requested)? {
            handle
                .last_request_at()
                .store(now_millis(), Ordering::Relaxed);
            return Ok(handle);
        }
        let id = if requested.trim().is_empty() {
            self.default_id()?.ok_or(ModelResolutionError::NoDefault)?
        } else {
            requested.to_owned()
        };
        if !self.contains_available(&id)? {
            return Err(ModelResolutionError::Unknown(requested.to_owned()));
        }
        self.load_resident(&id)
            .await
            .map_err(|source| ModelResolutionError::Load { id, source })
    }

    /// Resolve an already-loaded handle by name, updating `last_request_at`.
    ///
    /// - **Empty / whitespace** — falls back to the default model.
    /// - **Non-empty** — looks up the exact id.
    ///
    /// Returns `None` if the target is not currently loaded (either unknown or a
    /// lazy/unloaded model).  Callers wanting lazy loading use
    /// [`Self::resolve_or_load`].
    pub fn resolve(&self, requested: &str) -> Result<Option<Arc<ModelHandle>>, RegistryError> {
        let handle = self.lookup_loaded(requested)?;
        if let Some(handle) = &handle {
            handle
                .last_request_at
                .store(now_millis(), Ordering::Relaxed);
        }
        Ok(handle)
    }

    /// Inspect committed state without counting UI polling as an inference use
    /// for the eviction policy. Resolution and introspection share this lookup.
    pub fn lookup_loaded(
        &self,
        requested: &str,
    ) -> Result<Option<Arc<ModelHandle>>, RegistryError> {
        Ok(self
            .lookup_resident(requested)?
            .and_then(|h| h.engine().cloned()))
    }

    pub fn lookup_resident(&self, requested: &str) -> Result<Option<LoadedModel>, RegistryError> {
        let inner = self.read()?;
        let id = if requested.trim().is_empty() {
            inner.default_id.as_deref()
        } else {
            Some(requested)
        };
        Ok(id.and_then(|id| inner.models.get(id)).cloned())
    }

    /// Llama discovery and live controls select a model when the catalogue is
    /// plural or its default has not loaded. Inspect under one read lock; never
    /// load a model or update its inference-use timestamp for discovery/control.
    pub fn is_router(&self) -> Result<bool, RegistryError> {
        let inner = self.read()?;
        Ok(inner.available.len() > 1
            || inner
                .default_id
                .as_ref()
                .is_none_or(|id| !inner.models.contains_key(id)))
    }

    pub fn set_startup_source_defaults(
        &self,
        defaults: crate::startup_source::SourceOverrides,
    ) -> anyhow::Result<()> {
        self.write()?.source_defaults = defaults;
        Ok(())
    }
    pub fn select_startup_default(&self, id: &str) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        anyhow::ensure!(
            inner.available.contains_key(id),
            "startup default model '{id}' is absent; register the selected source before choosing its default"
        );
        inner.default_id = Some(id.to_owned());
        Ok(())
    }
    fn materialize_cached_source_policy(&self, id: &str) -> anyhow::Result<()> {
        let (package, defaults, runtime) = {
            let inner = self.read()?;
            if inner.source_defaults.is_empty() {
                return Ok(());
            }
            let Some(Registration::Cached(package)) = inner.available.get(id) else {
                return Ok(());
            };
            if package.plan().is_preset() {
                return Ok(());
            }
            (
                Arc::clone(package),
                inner.source_defaults.clone(),
                inner
                    .cached_defaults
                    .get(id)
                    .cloned()
                    .or_else(|| inner.startup_defaults.clone())
                    .unwrap_or_default(),
            )
        };
        let request = defaults.apply(package.request().clone())?;
        if request == *package.request()
            || (package.plan().is_executable() && request.file() == package.request().file())
            || (request.id() == package.id() && package.plan().covers_request(&request))
        {
            return Ok(());
        }
        self.register_remote_preset(id.to_owned(), request, runtime, false)
    }

    pub fn set_startup_defaults(&self, runtime: crate::ModelPresetRuntime) -> anyhow::Result<()> {
        self.write()?.startup_defaults = Some(runtime);
        Ok(())
    }
    pub fn set_cached_startup_defaults(
        &self,
        id: &str,
        runtime: crate::ModelPresetRuntime,
    ) -> anyhow::Result<()> {
        self.write()?.cached_defaults.insert(id.into(), runtime);
        Ok(())
    }

    /// Register an operator preset without losing the managed package owner.
    /// Cached source deletion remains blocked while any preset owns its assets.
    pub fn register_startup_preset(
        &self,
        spec: ModelSpec,
        package: Option<Arc<crate::model_cache::PublishedPackage>>,
        deduplicate: bool,
    ) -> anyhow::Result<()> {
        let mut inner = self.write()?;
        let cached_source = match inner.available.get(&spec.id) {
            Some(Registration::Cached(current)) => Some(Arc::clone(current)),
            None => None,
            _ => anyhow::bail!(
                "preset id '{}' conflicts with another configured source or transfer; choose a distinct section name",
                spec.id
            ),
        };
        let source_id = package.as_ref().map(|package| package.id().to_owned());
        if inner.default_id.is_none() || (deduplicate && inner.default_id == source_id) {
            inner.default_id = Some(spec.id.clone());
        }
        inner.available.insert(
            spec.id.clone(),
            Registration::Preset {
                spec,
                package,
                cached_source,
                deduplicate,
            },
        );
        Ok(())
    }

    /// Returns `true` if `id` is a configured model (loaded or not).
    pub fn contains_available(&self, id: &str) -> Result<bool, RegistryError> {
        Ok(self.read()?.available.contains_key(id))
    }

    pub fn cached_packages(
        &self,
    ) -> Result<Vec<Arc<crate::model_cache::PublishedPackage>>, RegistryError> {
        Ok(self
            .read()?
            .available
            .values()
            .filter_map(|source| match source {
                Registration::Cached(package) => Some(Arc::clone(package)),
                Registration::Preset {
                    cached_source: Some(package),
                    ..
                }
                | Registration::RemotePreset {
                    cached_source: Some(package),
                    ..
                } => Some(Arc::clone(package)),
                _ => None,
            })
            .collect())
    }
    pub fn cached_request(
        &self,
        id: &str,
    ) -> Result<Option<crate::model_hub::HubModel>, RegistryError> {
        Ok(match self.read()?.available.get(id) {
            Some(Registration::Cached(package)) => Some(package.request().clone()),
            Some(
                Registration::Preset {
                    cached_source: Some(package),
                    ..
                }
                | Registration::RemotePreset {
                    cached_source: Some(package),
                    ..
                },
            ) => Some(package.request().clone()),
            _ => None,
        })
    }
    /// Returns the ids of all currently loaded models in insertion order.
    #[cfg(any(test, feature = "test-support"))]
    pub fn ids(&self) -> Result<Vec<String>, RegistryError> {
        Ok(self.read()?.order.clone())
    }

    /// Returns the id of the default model, or `None` if none is configured.
    pub fn default_id(&self) -> Result<Option<String>, RegistryError> {
        Ok(self.read()?.default_id.clone())
    }

    /// Snapshot of every configured model with its loaded/available status,
    /// ordered by configured id for determinism.
    /// Current authority for a single acknowledgement, using the same classifier as listings/SSE.
    pub fn lifecycle(&self, id: &str) -> Result<ModelLifecycle, RegistryError> {
        Ok(self.read()?.lifecycle(id))
    }

    pub fn statuses(&self) -> Result<Vec<ModelStatus>, RegistryError> {
        let inner = self.read()?;
        let default = inner.default_id.as_deref();
        let hidden: std::collections::HashSet<&str> = inner
            .available
            .values()
            .filter_map(|registration| match registration {
                Registration::Preset {
                    spec,
                    package: Some(package),
                    deduplicate: true,
                    ..
                } if spec.id != package.id() => Some(package.id()),
                Registration::RemotePreset {
                    source,
                    publication: RemotePublication::Published(package),
                    ..
                } if source.deduplicate && source.id != package.id() => Some(package.id()),
                _ => None,
            })
            .collect();
        let mut statuses: Vec<ModelStatus> = inner
            .available
            .keys()
            .filter(|id| !hidden.contains(id.as_str()))
            .map(|id| {
                let loaded = inner.models.get(id);
                let active_transfer = inner
                    .available
                    .get(id)
                    .and_then(|registration| transfer_for_registration(registration, &inner));
                ModelStatus {
                    id: id.clone(),
                    executable: match inner.available.get(id) {
                        Some(Registration::Configured(_) | Registration::Preset { .. }) => true,
                        Some(Registration::Cached(package)) => package.is_executable(),
                        Some(Registration::Transfer(job)) => job.is_executable(),
                        Some(Registration::RemotePreset {
                            publication: RemotePublication::Published(package),
                            ..
                        }) => package.is_executable(),
                        Some(Registration::RemotePreset { .. }) | None => false,
                    },
                    lifecycle: inner.lifecycle(id),
                    cached: matches!(inner.available.get(id), Some(Registration::Cached(_))),
                    artifacts: match inner.available.get(id) {
                        Some(
                            Registration::Cached(package)
                            | Registration::RemotePreset {
                                publication: RemotePublication::Published(package),
                                ..
                            },
                        ) => package.artifacts().cloned(),
                        Some(
                            Registration::Transfer(job)
                            | Registration::RemotePreset {
                                publication: RemotePublication::Transfer(job),
                                ..
                            },
                        ) => job.artifacts().cloned(),
                        _ => active_transfer.and_then(|job| job.artifacts().cloned()),
                    },
                    transfer: active_transfer.map(|job| job.snapshot()),
                    is_default: default == Some(id.as_str()),
                    last_request_at: loaded.map(|h| h.last_request_at().load(Ordering::Relaxed)),
                    pinned: inner.effective_pinned(id),
                    resident_bytes: loaded.map(|h| h.resident_bytes()),
                    active_requests: loaded.map_or(0, |h| h.active_request_count()),
                }
            })
            .collect();
        statuses.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(statuses)
    }

    pub(crate) fn resources(&self) -> Arc<nxrt_engine::ResourceManager> {
        self.authority_provider.clone()
    }
    pub fn is_stopping(&self) -> bool {
        *self.stopping.borrow()
    }
    pub fn stop_receiver(&self) -> tokio::sync::watch::Receiver<bool> {
        self.stopping.subscribe()
    }
    pub fn ensure_running(&self) -> anyhow::Result<()> {
        if self.is_stopping() {
            return Err(crate::shutdown::ServerStopping.into());
        }
        Ok(())
    }

    fn read(&self) -> Result<RwLockReadGuard<'_, RegistryInner>, RegistryError> {
        self.inner.read().map_err(|_| RegistryError)
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, RegistryInner>, RegistryError> {
        self.inner.write().map_err(|_| RegistryError)
    }

    /// Get-or-create the per-id async load guard.
    async fn load_guard(&self, id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self.load_locks.lock().await;
        if let Some(guard) = locks.get(id).and_then(std::sync::Weak::upgrade) {
            return guard;
        }
        locks.retain(|_, guard| guard.strong_count() > 0);
        let guard = Arc::new(tokio::sync::Mutex::new(()));
        locks.insert(id.into(), Arc::downgrade(&guard));
        guard
    }
}

impl Drop for ModelRegistry {
    /// Tear the node down the way an unload does, one model at a time.
    ///
    /// The last registry clone owns every loaded model, so this is where a
    /// server shutdown destroys them: each engine is stopped and joined, and
    /// its device memory released on the worker thread that allocated it,
    /// before the process moves on. Runs only for the final clone — a route
    /// handler dropping its `AppState` clone unloads nothing.
    fn drop(&mut self) {
        if Arc::strong_count(&self.inner) != 1 {
            return;
        }
        let handles = {
            let mut inner = self.inner.write().unwrap_or_else(PoisonError::into_inner);
            inner.order.clear();
            inner.models.drain().map(|(_, handle)| handle).collect()
        };
        release_handles(handles);
    }
}

impl RegistryInner {
    fn lifecycle(&self, id: &str) -> ModelLifecycle {
        if self.models.contains_key(id) {
            ModelLifecycle::Loaded
        } else if self
            .available
            .loading
            .get(id)
            .is_some_and(|ticket| !ticket.is_cancelled())
        {
            ModelLifecycle::Loading
        } else {
            ModelLifecycle::Unloaded
        }
    }

    /// Insert a loaded handle, appending to `order` if the id is new.  Never
    /// changes `default_id` (registration and removal own that policy).
    fn insert_loaded(&mut self, handle: LoadedModel) {
        let id = handle.id().to_owned();
        if !self.models.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.models.insert(id, handle);
    }

    /// Remove a loaded handle from `models` and `order`, returning it so the
    /// caller can stop its worker outside the lock.  The spec stays in
    /// `available` for later reloads.
    fn remove_loaded(&mut self, id: &str) -> Option<LoadedModel> {
        let removed = self.models.remove(id)?;
        let witnesses = removed.workers().exit_witnesses();
        let bytes = removed.resident_bytes();
        self.retired.retain(|owner| !owner.is_complete());
        self.retired.extend(witnesses.iter().cloned());
        self.retired_bytes
            .retain(|(owners, _)| owners.iter().any(|w| !w.is_complete()));
        if bytes > 0 && witnesses.iter().any(|w| !w.is_complete()) {
            self.retired_bytes.push((witnesses, bytes));
        }
        self.order.retain(|existing| existing != id);
        Some(removed)
    }

    fn effective_pinned(&self, id: &str) -> bool {
        if let Some(&override_pin) = self.pinned_overrides.get(id) {
            return override_pin;
        }
        if let Some(handle) = self.models.get(id) {
            return handle.is_pinned();
        }
        match self.available.get(id) {
            Some(Registration::Configured(spec) | Registration::Preset { spec, .. }) => spec.pinned,
            _ => false,
        }
    }

    fn total_loaded_bytes(&self) -> u64 {
        self.models
            .values()
            .fold(0_u64, |acc, h| acc.saturating_add(h.resident_bytes()))
    }

    fn prune_completed_retired_bytes(&mut self) {
        self.retired_bytes
            .retain(|(owners, _)| owners.iter().any(|w| !w.is_complete()));
    }

    fn live_retired_bytes(&self) -> u64 {
        self.retired_bytes
            .iter()
            .filter(|(owners, _)| owners.iter().any(|w| !w.is_complete()))
            .fold(0_u64, |acc, (_, bytes)| acc.saturating_add(*bytes))
    }

    fn other_in_flight_load_bytes(&self, loading_id: &str) -> u64 {
        self.in_flight_load_bytes
            .iter()
            .filter(|(id, _)| id.as_str() != loading_id)
            .fold(0_u64, |acc, (_, bytes)| acc.saturating_add(*bytes))
    }

    fn total_accounted_bytes_excluding_load(&self, loading_id: &str) -> u64 {
        self.total_loaded_bytes()
            .saturating_add(self.other_in_flight_load_bytes(loading_id))
            .saturating_add(self.live_retired_bytes())
    }

    fn blocking_models_summary(&self, loading_id: &str) -> String {
        let mut labels: Vec<String> = self
            .models
            .iter()
            .filter(|(id, _)| id.as_str() != loading_id)
            .map(|(id, handle)| {
                let mut reasons = Vec::new();
                if handle.is_pinned() {
                    reasons.push("pinned");
                }
                if handle.active_request_count() > 0 || handle.retained() {
                    reasons.push("in-flight");
                }
                if handle.workers().has_sessions() {
                    reasons.push("session");
                }
                if reasons.is_empty() {
                    format!("{id} ({} B)", handle.resident_bytes())
                } else {
                    format!(
                        "{id} ({}, {} B)",
                        reasons.join("+"),
                        handle.resident_bytes()
                    )
                }
            })
            .collect();
        for (id, bytes) in &self.in_flight_load_bytes {
            if id != loading_id {
                labels.push(format!("{id} (loading, {bytes} B)"));
            }
        }
        let draining = self.live_retired_bytes();
        if draining > 0 {
            labels.push(format!("draining-workers ({draining} B)"));
        }
        labels.sort();
        if labels.is_empty() {
            "none (model alone exceeds budget)".to_string()
        } else {
            labels.join(", ")
        }
    }

    /// Plan both limits together. Refusal leaves every candidate running.
    fn plan_eviction(
        &self,
        max_loaded: Option<usize>,
        max_bytes: Option<u64>,
        incoming_bytes: u64,
        loading_id: &str,
    ) -> anyhow::Result<Vec<String>> {
        let mut count = self.models.len() + usize::from(!self.models.contains_key(loading_id));
        let initial =
            max_bytes.map_or(0, |_| self.total_accounted_bytes_excluding_load(loading_id));
        let mut bytes = initial;
        let mut victims = Vec::new();
        let memory_error = |budget_bytes| ModelMemoryBudgetExceeded {
            model: loading_id.to_owned(),
            incoming_bytes,
            loaded_bytes: initial,
            budget_bytes,
            blocking: self.blocking_models_summary(loading_id),
        };
        if let Some(limit) = max_bytes
            && incoming_bytes > limit
        {
            return Err(memory_error(limit).into());
        }
        loop {
            let over_bytes = max_bytes.filter(|limit| bytes > limit - incoming_bytes);
            let over_count = max_loaded.filter(|&limit| count > limit);
            if over_bytes.is_none() && over_count.is_none() {
                return Ok(victims);
            }
            let Some(victim) = self.pick_lru_victim_excluding(loading_id, &victims) else {
                if let Some(limit) = over_bytes {
                    return Err(memory_error(limit).into());
                }
                return Err(ModelEvictionBlocked::Count {
                    model: loading_id.to_owned(),
                    limit: over_count.expect("one limit exceeded"),
                    blocking: self.blocking_models_summary(loading_id),
                }
                .into());
            };
            bytes = bytes.saturating_sub(self.models[&victim].resident_bytes());
            count -= 1;
            victims.push(victim);
        }
    }

    fn evict_for_incoming(
        &mut self,
        max_loaded: Option<usize>,
        max_bytes: Option<u64>,
        incoming_bytes: u64,
        loading_id: &str,
    ) -> anyhow::Result<Vec<LoadedModel>> {
        if max_loaded.is_none() && max_bytes.is_none() {
            return Ok(Vec::new());
        }
        self.prune_completed_retired_bytes();
        let victims = self.plan_eviction(max_loaded, max_bytes, incoming_bytes, loading_id)?;
        // Cloned drivers can reserve independently of the registry lock.
        // Seal all admission gates together or withdraw none of the pools.
        let mut idle = Vec::with_capacity(victims.len());
        for id in &victims {
            idle.push(self.models[id].workers().hold_idle().ok_or_else(|| {
                ModelEvictionBlocked::Busy {
                    model: loading_id.to_owned(),
                    victim: id.clone(),
                }
            })?);
        }
        for pool in idle {
            pool.retire();
        }
        let mut evicted = Vec::with_capacity(victims.len());
        for id in victims {
            tracing::info!(%id, loading_id, incoming_bytes, "evicting idle model (LRU)");
            evicted.extend(self.remove_loaded(&id));
        }
        Ok(evicted)
    }

    fn pick_lru_victim_excluding(&self, loading_id: &str, skip: &[String]) -> Option<String> {
        let default = self.default_id.as_deref();
        let evictable = |(id, handle): &(&String, &LoadedModel)| {
            id.as_str() != loading_id && !skip.iter().any(|s| s == *id) && !handle.protected()
        };
        // Prefer evicting a non-default idle unpinned model.
        let non_default = self
            .models
            .iter()
            .filter(|entry| evictable(entry) && Some(entry.0.as_str()) != default)
            .min_by_key(|(_, h)| h.last_request_at().load(Ordering::Relaxed))
            .map(|(id, _)| id.clone());
        if non_default.is_some() {
            return non_default;
        }
        // Fall back to evicting the default only if it is idle, unpinned, and the sole candidate.
        self.models
            .iter()
            .filter(evictable)
            .min_by_key(|(_, h)| h.last_request_at().load(Ordering::Relaxed))
            .map(|(id, _)| id.clone())
    }
}

/// Stop the engine behind a handle the registry has just dropped, if nobody
/// else still holds it.
///
/// A request that is mid-generation holds its own `LoadedModel`; stopping
/// that engine now would abort a caller's live response. In that case the
/// handle is simply released: the worker still shuts itself down and destroys
/// the engine on its own thread when the last in-flight request finishes — what
/// is lost is only the ordering guarantee, which no caller is waiting on.
///
/// **Blocking** in the common case, where this is the last owner.
fn release_handle(handle: LoadedModel) {
    handle.release()
}
fn release_handles(handles: Vec<LoadedModel>) {
    for handle in handles {
        release_handle(handle);
    }
}

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(any(test, feature = "test-support"))]
impl ModelRegistry {
    /// Build an empty registry for unit tests (no models, no available specs).
    pub fn new_for_test() -> Self {
        Self {
            load_operations: Arc::new(std::sync::Mutex::new(Vec::new())),
            residents: Default::default(),
            stopping: tokio::sync::watch::channel(false).0,
            inner: Arc::new(RwLock::new(RegistryInner {
                startup_defaults: None,
                source_defaults: Default::default(),
                cached_defaults: HashMap::new(),
                models: HashMap::new(),
                retired: Vec::new(),
                order: Vec::new(),
                default_id: None,
                available: Registrations::default(),
                pinned_overrides: HashMap::new(),
                in_flight_load_bytes: HashMap::new(),
                retired_bytes: Vec::new(),
            })),
            config: Arc::new(ServerConfig::default()),
            load_locks: Arc::new(tokio::sync::Mutex::new(HashMap::new())),
            policy_lock: Arc::new(tokio::sync::RwLock::new(())),
            reload_lock: Arc::new(tokio::sync::Mutex::new(())),
            manager: Arc::new(std::sync::Mutex::new(None)),
            authority_provider: Arc::new(nxrt_engine::ResourceManager::new(
                ServerConfig::default().engine_config.limits.vram_limit,
            )),
        }
    }

    /// Insert a pre-built handle directly, setting it as default if it is the
    /// first inserted.  Mirrors the old `insert` used by ordering tests.
    pub fn insert_for_test(&self, handle: Arc<ModelHandle>) {
        let mut inner = self.inner.write().unwrap();
        if inner.default_id.is_none() {
            inner.default_id = Some(handle.id.clone());
        }
        inner.insert_loaded(LoadedModel::Engine(handle));
    }

    pub fn poison_for_test(&self) {
        let inner = Arc::clone(&self.inner);
        let _ = std::thread::spawn(move || {
            let _guard = inner.write().expect("test registry lock must be available");
            panic!("poison registry lock for HTTP error test");
        })
        .join();
    }

    /// Enforce eviction directly (used by eviction unit tests).
    pub fn enforce_eviction_for_test(&self, max_loaded: Option<usize>, loading_id: &str) {
        let evicted = {
            let mut inner = self.inner.write().unwrap();
            inner
                .evict_for_incoming(
                    max_loaded,
                    self.config.max_loaded_memory_bytes,
                    0,
                    loading_id,
                )
                .unwrap()
        };
        release_handles(evicted);
    }

    pub fn enforce_memory_eviction_for_test(
        &self,
        max_memory_bytes: u64,
        incoming_bytes: u64,
        loading_id: &str,
    ) -> anyhow::Result<usize> {
        let evicted = {
            let mut inner = self.inner.write().unwrap();
            inner.evict_for_incoming(None, Some(max_memory_bytes), incoming_bytes, loading_id)?
        };
        let count = evicted.len();
        release_handles(evicted);
        Ok(count)
    }

    /// Replace the default model's `fim_config` in place (test-only helper).
    pub fn set_default_fim_config(&self, fim_config: Option<FimConfig>) {
        let mut inner = self.inner.write().unwrap();
        let id = inner
            .default_id
            .clone()
            .expect("registry must have a default model");
        let old_arc = inner.models.remove(&id).expect("default model must exist");
        let old = Arc::try_unwrap(old_arc.into_engine().unwrap())
            .unwrap_or_else(|_| panic!("unique handle ownership during test setup"));
        let new_handle = Arc::new(ModelHandle { fim_config, ..old });
        inner.models.insert(id, LoadedModel::Engine(new_handle));
    }

    pub fn is_warmed_for_test(&self, id: &str) -> bool {
        self.inner
            .read()
            .unwrap()
            .models
            .get(id)
            .and_then(LoadedModel::engine)
            .is_some_and(|handle| handle.warmed.load(Ordering::Acquire))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ModelRegistry {
    pub fn load_for_test(&self, id: &str) -> Option<nxrt_engine::ModelLoadControl> {
        self.read().unwrap().available.loading.get(id).cloned()
    }
    pub fn first_retired_for_test(&self) -> crate::worker::WorkerExitWitness {
        self.read().unwrap().retired[0].clone()
    }
    pub fn unfinished_load_for_test(&self) -> bool {
        self.load_operations
            .lock()
            .unwrap()
            .iter()
            .any(|operation| !*operation.done.borrow())
    }
    pub async fn load_guard_for_test(&self, id: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.load_guard(id).await
    }
    pub fn authorities_for_test(&self) -> &nxrt_engine::ResourceManager {
        &self.authority_provider
    }
}
#[cfg(test)]
mod detached_exit_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod gguf_role_execution_tests;

#[cfg(test)]
mod phase_d_multi_model_tests;
