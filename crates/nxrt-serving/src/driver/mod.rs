use std::sync::{Arc, Mutex};

use anyhow::Context;
use nxrt_engine::{
    EmbeddingOptions, EncodedAudio, EngineMemoryAccounting, EngineResourceError, FimConfig,
    GenerationControl, KvNotApplicable, KvTelemetry, MemoryStrategyPlan, ResourceLimit,
    ResourceSnapshot, ToolCallPolicy,
};
use nxrt_engine::{Engine, GenerateOptions, GenerateRequest, TokenId};
use tokio::sync::{Semaphore, mpsc, oneshot};

use crate::image_generation::{ImageExecutionRequest, ProducedImage};
use crate::lease::{ModelKey, ModelSessionPlacement, SessionLeaseGuard};
use crate::session::{
    SessionCloseMismatch, SessionRegistration, SessionRegistry, SessionRetirement,
};
use crate::worker::ModelInstanceId;
use crate::worker::{
    SessionPlacement, WorkerHandle, WorkerId, WorkerPool, WorkerStartError, WorkerUnavailable,
};
use crate::worker_backing::WorkerBacking;
use crate::world_model::{ProducedWorldOutput, WorldExecutionRequest};
use nxrt_engine::multimodal::MultimodalInput;

mod pins;
pub(crate) mod program;
mod receipt;
#[cfg(test)]
mod tests;
mod types;
mod worker_loop;

use pins::LocalPins;
pub use pins::LocalSessionPin;
#[cfg(feature = "test-support")]
pub use pins::{LeasedPath, PinAction};
use receipt::TurnObserver;
pub use receipt::{TurnOutcome, TurnReceipt};

#[cfg(not(feature = "test-support"))]
pub(crate) use types::DriverCommand;
pub(crate) use types::OwnerEngineWorkerFactory;
#[allow(unused_imports)]
pub use types::QueuedDriverEvent;
use types::*;
pub use types::{
    BatchingReport, DriverEvent, DriverEventReceiver, DriverEventSender, DriverFailure,
    DriverFailureKind, DriverGeneration, GenerateSubmitError, GenerationDelivery, GenerationMedia,
    PoolBackingReport, SpeculativeControlOp, SubmittedPrefill, WorkerPermit,
    WorkerPolicyResolution, WorkerRuntimeStatus, WorkflowFacts, driver_event_channel,
};
#[cfg(feature = "test-support")]
pub use types::{
    CloseTarget, DriverCommand, ForkSource, GenerationTarget, PendingGeneration, SessionImport,
};
pub use types::{DriverSpeechStream, SessionMigrationError, SessionPublication, SpeechEvent};
#[allow(unused_imports)]
#[cfg(feature = "test-support")]
pub use worker_loop::handle_or_defer_during_batch;
use worker_loop::*;

pub use nxrt_engine::{
    SessionTransferLimits, SessionTransferStorage,
    managed::{SlotRestoreEstimate, SlotScope, StateStorageRetention},
};

enum LiveMigration {
    Export {
        registry: crate::session::SessionRegistry,
        client_id: String,
        limits: SessionTransferLimits,
    },
    Checkpoint(SessionRecoveryPoint),
}

/// Select the current state at a logical position or require a specific
/// observed turn. A version can detect edits at an unchanged position.
pub enum SessionForkBoundary {
    Position(nxrt_engine::SessionPosition),
    Version(nxrt_engine::SessionVersion),
}

impl From<nxrt_engine::SessionPosition> for SessionForkBoundary {
    fn from(value: nxrt_engine::SessionPosition) -> Self {
        Self::Position(value)
    }
}

impl From<nxrt_engine::SessionVersion> for SessionForkBoundary {
    fn from(value: nxrt_engine::SessionVersion) -> Self {
        Self::Version(value)
    }
}

/// An opt-in, in-process backup of exactly one registered session revision.
/// Clones share one payload and follow moves made through this point.
/// The last handle releases its capacity. No worker or session lease is retained.
/// Only parked cuts and current cuts from failed, exited workers can
/// cross compatible reloads under the same model key and funding domain.
/// While parked, dropping the last handle discards the detached cut.
#[derive(Clone)]
pub struct SessionRecoveryPoint(Arc<SavedSession>);

struct SavedSession {
    registry: crate::session::SessionRegistry,
    client_id: String,
    transfer: nxrt_engine::SessionTransfer,
    // Hold only for lease acquisition or the final routing decision.
    // Always lock the point before the registry, never during I/O.
    owner: Mutex<RecoveryOwner>,
}

struct LiveRevision {
    stamp: nxrt_engine::SessionRevision,
    exit: crate::worker::OwnerExit,
}

impl LiveRevision {
    fn on_owner(stamp: nxrt_engine::SessionRevision) -> anyhow::Result<Self> {
        Ok(Self {
            stamp,
            exit: crate::worker::OwnerExit::current()?,
        })
    }
}

struct RecoveryOwner {
    binding: ModelSessionPlacement,
    // None means this point alone owns the detached cut. Its last binding
    // remains the model-instance identity and exclusive transfer lease key.
    revision: Option<LiveRevision>,
    // Portability alone never grants an independent writer.
    branch: Result<(), nxrt_engine::SessionForkError>,
}

impl SessionRecoveryPoint {
    /// Encoded bytes retained once across all clones, excluding filesystem
    /// blocks, allocator metadata and transient codec workspace.
    pub fn retained_bytes(&self) -> u64 {
        self.0.transfer.retained_bytes()
    }

    /// Logical shared slot payload held under existing grants, separate
    /// from the encoded bytes. Multiple points can pin the same history.
    pub fn pinned_slot_bytes(&self) -> u64 {
        self.0.transfer.pinned_slot_bytes()
    }

    pub fn storage(&self) -> SessionTransferStorage {
        self.0.transfer.storage()
    }

    /// True after detachment until successful resume, shared by all clones.
    /// A false result does not prove that a live revision is still current.
    pub fn is_parked(&self) -> anyhow::Result<bool> {
        Ok(self.0.owner()?.revision.is_none())
    }
}

impl RecoveryOwner {
    fn is_current(&self) -> bool {
        self.revision
            .as_ref()
            .is_some_and(|revision| revision.stamp.is_current())
    }

    fn require_failed_exit(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.revision
                .as_ref()
                .is_some_and(|revision| revision.exit.failed()),
            "session owner has not failed and exited; migrate live sessions or wait for failure cleanup"
        );
        Ok(())
    }

    fn lease_current(&self, point: &SavedSession) -> anyhow::Result<SessionLeaseGuard> {
        anyhow::ensure!(
            self.revision.is_some(),
            "session is parked, call resume_checkpoint before using the live session"
        );
        let source = point
            .registry
            .acquire(self.binding.clone(), &point.client_id)?;
        anyhow::ensure!(
            self.is_current(),
            "session checkpoint is stale. Use a point for the last committed revision or rebuild the session"
        );
        Ok(source)
    }
}

impl RestoreProbe {
    fn run(self, engine: &Engine) -> anyhow::Result<SlotRestoreEstimate> {
        let point = self
            .point
            .upgrade()
            .context("checkpoint released before estimation")?;
        // The binding may have moved while queued. Serialize with transfer
        // and turn publication, including the single Disk cursor. Never
        // keep the point lock across I/O or a provider call.
        let source = {
            let owner = point.owner()?;
            if owner.revision.is_some() {
                let lease = owner.lease_current(&point)?;
                if lease.placement().instance() != self.instance {
                    owner.require_failed_exit()?;
                }
                lease
            } else {
                point
                    .registry
                    .acquire_unpublished(owner.binding.clone(), &point.client_id)?
            }
        };
        if source.placement().instance() != self.instance {
            point.check_reload(engine)?;
        }
        point.transfer.estimate_slot_restore(engine)
    }
}

impl SavedSession {
    fn owner(&self) -> anyhow::Result<std::sync::MutexGuard<'_, RecoveryOwner>> {
        self.owner.lock().map_err(|_| anyhow::anyhow!(
            "session recovery owner changed during a panic, inspect placement and checkpoint the live session again"
        ))
    }

    fn publication_owner(
        &self,
        source: &SessionLeaseGuard,
    ) -> anyhow::Result<std::sync::MutexGuard<'_, RecoveryOwner>> {
        self.registry.validate_source(source)?;
        let owner = self.owner()?;
        anyhow::ensure!(
            source.binding() == &owner.binding && (owner.revision.is_none() || owner.is_current()),
            "session checkpoint is stale, obtain a new point from the current owner"
        );
        Ok(owner)
    }

    fn live_owner(
        &self,
        source: &SessionLeaseGuard,
    ) -> anyhow::Result<std::sync::MutexGuard<'_, RecoveryOwner>> {
        let owner = self.publication_owner(source)?;
        anyhow::ensure!(owner.revision.is_some(), "resume the parked session first");
        Ok(owner)
    }

    fn require_portable(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.transfer.storage() != SessionTransferStorage::SharedSlots,
            "shared slots cannot follow model eviction or reload, capture MigratableSlots, Host or Disk before parking or recovering across instances"
        );
        Ok(())
    }

    fn check_reload(&self, engine: &Engine) -> anyhow::Result<()> {
        self.require_portable()?;
        self.transfer.check_funding(engine)
    }

    fn park(&self, source: &SessionLeaseGuard) -> anyhow::Result<()> {
        self.require_portable()?;
        let mut owner = self.live_owner(source)?;
        self.registry.detach(&self.client_id, source, || false)?;
        owner.revision = None;
        Ok(())
    }

    fn publish_move(
        &self,
        source: &SessionLeaseGuard,
        binding: ModelSessionPlacement,
        revision: LiveRevision,
        branch: Result<(), nxrt_engine::SessionForkError>,
        resume: Option<crate::session::PendingBinding>,
    ) -> anyhow::Result<()> {
        let mut owner = self.publication_owner(source)?;
        anyhow::ensure!(
            owner.revision.is_none() == resume.is_some(),
            "checkpoint ownership changed before import, inspect placement and retry"
        );
        if let Some(slot) = resume {
            slot.publish(binding.clone(), || false)?;
        } else {
            self.registry
                .publish_migration(&self.client_id, source, binding.clone())?;
        }
        // A move may restrict the captured rights, never extend them.
        owner.binding = binding;
        owner.revision = Some(revision);
        if owner.branch.is_ok() {
            owner.branch = branch;
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct EngineDriver {
    stopping: Arc<std::sync::atomic::AtomicBool>,
    /// The owner threads that execute the model. Every command
    /// names the worker it must reach rather than assuming there is only one.
    pub(crate) workers: WorkerPool,
    pub parallel_policy: WorkerPolicyResolution,
    execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    pub adapters: Option<Arc<crate::lora::LoraState>>,
    pub(crate) native_slots: Arc<WorkerBacking<Option<Arc<crate::slots::NativeSlot>>>>,
    /// Which model this engine was loaded as, bound once by
    /// [`ModelHandle::new`](crate::registry::ModelHandle::new).
    ///
    /// The routing layer's lease and session maps span every loaded model, and
    /// a placement is only unique within one engine, so every key they build
    /// has to name the model too. Reading that name off the driver — rather
    /// than off whatever id the caller was carrying — is what makes the key a
    /// caller cannot get wrong.
    pub model: ModelKey,
    pub generation_capacity: Arc<Semaphore>,
    pub generation_capacity_size: u32,
    /// Lock-free mirror of the KV page pool, readable during a generation.
    pub kv_telemetry: Arc<KvTelemetry>,
    /// Latest engine-ledger snapshot, readable without a driver-thread round trip.
    pub resource_snapshot: Arc<Mutex<Option<ResourceSnapshot>>>,
    pub memory_strategy_plan: Arc<MemoryStrategyPlan>,
    /// Live model-wide device/host/disk ledgers shared by every worker.
    pub memory_accounting: Option<EngineMemoryAccounting>,
    /// Honest, decode-path-sourced batching report for this engine, resolved at
    /// startup. Surfaced over `/v1/resources` and `/v1/debug/kv` so an operator
    /// sees `batch_supported=false` / effective max batch = 1 directly instead of
    /// inferring it from a debug-level "using per-request engine path" log line.
    pub batching: Arc<BatchingReport>,
    /// What the loaded package's serialized workflow says, read once at
    /// startup. Facts about the document, not about which executor runs it.
    pub workflow_facts: WorkflowFacts,
    pub runtime_sampling: bool,
    /// Actual loaded owner fact, not the requested backend or workflow shape.
    pub has_native_decode_session: bool,
    pub graph_pcm_output: Option<String>,
    /// Exact mode resolved by the loaded owner, not inferred from CLI defaults.
    pub speculation: crate::speculation::ResolvedSpeculation,
    pub reranking: Option<Arc<nxrt_metadata::task_profiles::RerankingContract>>,
    pub decision: Option<Arc<nxrt_metadata::decision::DecisionContract>>,
    pub transcription: Option<Arc<nxrt_metadata::transcription::TranscriptionContract>>,
    pub realtime: Option<Arc<nxrt_metadata::realtime::RealtimeContract>>,
    /// One lock-free KV mirror per worker. The legacy aggregate fields continue
    /// to report worker 0; debug/status expose this full list.
    worker_kv_telemetry: Arc<WorkerBacking<Arc<KvTelemetry>>>,
}

/// State constructed, used, and destroyed entirely inside one worker thread.
///
/// `DropProbe` is `()` in production. Tests use the final field to observe that
/// the preceding `Engine` has already been dropped on the worker thread.
struct EngineWorkerState<DropProbe> {
    stopping: Arc<std::sync::atomic::AtomicBool>,
    native_slot: Option<Arc<crate::slots::NativeSlot>>,
    engine: Engine,
    commands: Option<mpsc::Receiver<DriverCommand>>,
    continuous_batch_supported: bool,
    max_batch: usize,
    max_queue_depth: usize,
    generation_capacity: Arc<Semaphore>,
    resource_snapshot: Arc<Mutex<Option<ResourceSnapshot>>>,
    worker_count: usize,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
    _drop_probe: DropProbe,
    _execution_observation: nxrt_engine::execution_metrics::WorkerObservation,
}

struct EngineWorkerReady {
    adapters: Option<Arc<crate::lora::LoraState>>,
    native_slot: Option<Arc<crate::slots::NativeSlot>>,
    batching: Arc<BatchingReport>,
    kv_telemetry: Arc<KvTelemetry>,
    resource_snapshot: Arc<Mutex<Option<ResourceSnapshot>>>,
    memory_strategy_plan: Arc<MemoryStrategyPlan>,
    memory_accounting: Option<EngineMemoryAccounting>,
    workflow_facts: WorkflowFacts,
    runtime_sampling: bool,
    has_native_decode_session: bool,
    graph_pcm_output: Option<String>,
    speculation: crate::speculation::ResolvedSpeculation,
    reranking: Option<Arc<nxrt_metadata::task_profiles::RerankingContract>>,
    decision: Option<Arc<nxrt_metadata::decision::DecisionContract>>,
    transcription: Option<Arc<nxrt_metadata::transcription::TranscriptionContract>>,
    realtime: Option<Arc<nxrt_metadata::realtime::RealtimeContract>>,
}

/// Owned scheduling and observation authority installed on an engine worker.
struct WorkerPoolStorage {
    handles: WorkerBacking<Arc<WorkerHandle>>,
    ready: WorkerBacking<EngineWorkerReady>,
    telemetry: WorkerBacking<Arc<KvTelemetry>>,
    slots: WorkerBacking<Option<Arc<crate::slots::NativeSlot>>>,
    report: PoolBackingReport,
}
impl WorkerPoolStorage {
    fn allocate(engine: &Engine, count: usize) -> anyhow::Result<Self> {
        let scope = engine.external_host_allocation_scope().context(
            "obtain the loaded Engine's canonical Host/process scope for serving metadata",
        )?;
        // Admit the complete real backing cohort before allocating any of it.
        let handles = WorkerBacking::admit(&scope, count, "worker handle table")?;
        let ready = WorkerBacking::admit(&scope, count, "worker readiness table")?;
        let telemetry = WorkerBacking::admit(&scope, count, "worker KV observation table")?;
        let slots = WorkerBacking::admit(&scope, count, "physical Native slot table")?;
        let retained_payload_bytes = handles
            .bytes()
            .checked_add(telemetry.bytes())
            .and_then(|bytes| bytes.checked_add(slots.bytes()))
            .context("worker pool retained payload arithmetic overflow; reduce --parallel")?;
        let report = PoolBackingReport {
            retained_payload_bytes,
            startup_readiness_payload_bytes: ready.bytes(),
            physical_bytes: None,
            opaque_runtime_bytes: None,
        };
        Ok(Self {
            handles: handles.allocate()?,
            ready: ready.allocate()?,
            telemetry: telemetry.allocate()?,
            slots: slots.allocate()?,
            report,
        })
    }
}
struct StartingWorkers(Option<WorkerBacking<Arc<WorkerHandle>>>, ModelInstanceId);
impl StartingWorkers {
    fn push(&mut self, worker: Arc<WorkerHandle>) -> anyhow::Result<()> {
        if let Err(error) = self
            .0
            .as_mut()
            .expect("startup backing retained until commit")
            .push(Arc::clone(&worker))
        {
            worker.shutdown();
            return Err(error);
        }
        Ok(())
    }
    fn commit(mut self) -> WorkerPool {
        WorkerPool::new(self.0.take().expect("startup backing commits once"), self.1)
    }
}
impl Drop for StartingWorkers {
    fn drop(&mut self) {
        if let Some(handles) = self.0.take()
            && !handles.is_empty()
        {
            WorkerPool::new(handles, self.1).shutdown();
        }
    }
}

struct EngineWorkerConfig {
    stopping: Arc<std::sync::atomic::AtomicBool>,
    max_batch: usize,
    max_queue_depth: usize,
    generation_capacity: Arc<Semaphore>,
    worker_count: usize,
    observation: nxrt_engine::execution_metrics::ExecutionObservation,
}

fn prepare_engine_worker<DropProbe>(
    mut engine: Engine,
    rx: mpsc::Receiver<DriverCommand>,
    drop_probe: DropProbe,
    config: EngineWorkerConfig,
) -> anyhow::Result<(EngineWorkerState<DropProbe>, EngineWorkerReady)> {
    let EngineWorkerConfig {
        stopping,
        max_batch,
        max_queue_depth,
        generation_capacity,
        worker_count,
        observation,
    } = config;
    // Only the registry can see outstanding leases. An independent LRU
    // could retire a committed owner during export or a pending turn.
    engine.require_explicit_session_close();
    let embedding_service = engine.embedding_adapter_service()?;
    let adapters = engine
        .adapter_service()
        .or(embedding_service)
        .map(|contract| {
            crate::lora::LoraState::new(
                contract,
                crate::lora::AdapterCapabilities {
                    generation: engine.adapter_service().is_some(),
                    sessions: engine.adapter_service().is_some()
                        && engine.supports_adapter_sessions(),
                    embeddings: embedding_service.is_some(),
                },
                engine.startup_adapter_selection(),
                Some(engine.adapter_cache_max_entries()),
            )
        })
        .transpose()?;
    let transcription = nxrt_metadata::transcription::transcription_contract(engine.metadata())
        .map_err(anyhow::Error::msg)?
        .map(Arc::new);
    let decision = nxrt_metadata::decision::decision_contract(engine.metadata())?.map(Arc::new);
    let realtime = nxrt_metadata::realtime::realtime_contract(engine.metadata())
        .map_err(anyhow::Error::msg)?
        .map(Arc::new);
    let reranking =
        nxrt_metadata::task_profiles::reranking_contract(engine.metadata())?.map(Arc::new);
    let batching = Arc::new(BatchingReport::from_capability(
        &engine.batching_capability(),
        max_batch,
    ));
    let effective_max_batch = batching.effective_max_batch;
    let continuous_batch_supported = engine.continuous_batch_manager(effective_max_batch).is_ok();
    let memory_accounting = Some(engine.resources().memory_accounting());
    let kv_telemetry = Arc::new(KvTelemetry::default());
    if engine.attach_kv_telemetry(Arc::clone(&kv_telemetry)) {
        kv_telemetry.set_applicable();
    } else {
        kv_telemetry.set_not_applicable(KvNotApplicable::CacheCannotPage);
    }
    let memory_strategy_plan = Arc::new(engine.memory_strategy_plan().clone());
    let workflow_facts = WorkflowFacts {
        components: engine.workflow_component_count(),
        graph_components: engine.workflow_graph_component_count(),
        declares_generation_loop: engine.workflow_declares_generation_loop(),
    };
    let resource_snapshot = Arc::new(Mutex::new(Some(engine.resource_snapshot())));
    let runtime_sampling = engine.supports_runtime_sampling();
    let has_native_decode_session = engine.decode_backend()
        == nxrt_engine::EngineDecodeBackend::Native
        && engine.has_native_decode_session();
    let speculation =
        crate::speculation::ResolvedSpeculation::from_mode(engine.resolved_speculative_mode());
    let native_slot = crate::slots::NativeSlot::from_engine(&engine);
    let ready = EngineWorkerReady {
        adapters,
        native_slot: native_slot.clone(),
        batching,
        kv_telemetry,
        resource_snapshot: Arc::clone(&resource_snapshot),
        memory_strategy_plan,
        memory_accounting,
        workflow_facts,
        runtime_sampling,
        has_native_decode_session,
        graph_pcm_output: engine.graph_pcm_output(),
        speculation,
        reranking,
        decision,
        transcription,
        realtime,
    };
    Ok((
        EngineWorkerState {
            stopping,
            native_slot,
            engine,
            commands: Some(rx),
            continuous_batch_supported,
            max_batch: effective_max_batch,
            max_queue_depth,
            generation_capacity,
            resource_snapshot,
            worker_count,
            _not_send: std::marker::PhantomData,
            _drop_probe: drop_probe,
            _execution_observation: observation.enter_worker(),
        },
        ready,
    ))
}

fn worker_start_error(error: WorkerStartError<anyhow::Error>) -> anyhow::Error {
    match error {
        WorkerStartError::ThreadSpawn(error) => {
            anyhow::Error::new(error).context("failed to spawn engine worker thread")
        }
        WorkerStartError::Initialization(error) => {
            error.context("engine worker initialization failed")
        }
        WorkerStartError::InitializationPanicked(message) => {
            anyhow::anyhow!("engine worker initialization panicked: {message}")
        }
        WorkerStartError::InitializationChannelClosed => {
            anyhow::anyhow!("engine worker exited before reporting initialization")
        }
    }
}

impl EngineDriver {
    /// Construct the complete detached registry fixture inside the driver owner.
    /// It has a closed command channel and zero admission capacity, so it cannot
    /// claim execution support; its fresh observation authority is never shared
    /// with another fixture. Keep the authority field private to this module.
    #[cfg(any(test, feature = "test-support"))]
    pub fn detached_registry_stub() -> Self {
        let (tx, _rx) = mpsc::channel(1);
        EngineDriver {
            execution_metrics: Arc::new(Default::default()),
            adapters: None,
            native_slots: Arc::new(WorkerBacking::for_test(vec![])),
            parallel_policy: WorkerPolicyResolution::resolve(crate::ParallelWorkerCount::ONE, None)
                .unwrap(),
            reranking: None,
            decision: None,
            transcription: None,
            realtime: None,
            runtime_sampling: false,
            has_native_decode_session: false,
            graph_pcm_output: None,
            speculation: crate::speculation::ResolvedSpeculation::None,
            workflow_facts: crate::driver::WorkflowFacts {
                components: 0,
                graph_components: 0,
                declares_generation_loop: false,
            },
            // A pool of one detached worker: a command channel with no engine
            // thread behind it, so shutting it down joins nothing.
            workers: crate::worker::WorkerPool::single(crate::worker::WorkerHandle::detached(
                crate::worker::WorkerId::PRIMARY,
                tx,
            )),
            model: crate::lease::ModelKey::new(""),
            stopping: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            generation_capacity: Arc::new(Semaphore::new(0)),
            generation_capacity_size: 0,
            // A test double drives no engine, so there is no pool to
            // mirror. Left in the default `Unknown` state rather than
            // asserted not-applicable: nothing here has determined a
            // decode path, and "pending" is the only claim that holds.
            kv_telemetry: Default::default(),
            worker_kv_telemetry: Arc::new(WorkerBacking::for_test(vec![Default::default()])),
            resource_snapshot: Default::default(),
            memory_strategy_plan: Arc::new(nxrt_engine::MemoryStrategyPlan::unknown(
                0,
                None,
                "registry test stub",
            )),
            memory_accounting: None,
            // A stub drives no engine, so it advertises the honest "no
            // batching" report used by every non-batching backend.
            batching: Arc::new(crate::driver::BatchingReport::single_sequence_stub()),
        }
    }

    /// Start one worker and construct its engine inside that OS thread.
    ///
    /// The construction closure may return a small, `Send`-safe payload derived
    /// from the engine for the surrounding model handle. The engine itself
    /// never crosses the thread boundary.
    pub fn start<Ready, Build>(
        build_engine: Build,
        max_batch: usize,
        max_queue_depth: usize,
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready)> + Send + 'static,
    {
        Self::start_inner(
            move || {
                let (engine, ready) = build_engine()?;
                Ok((engine, ready, None))
            },
            crate::ParallelWorkerCount::ONE,
            max_batch,
            max_queue_depth,
            (),
            Arc::new(|_| Ok(())),
            execution_metrics,
        )
    }

    /// Start a pool after the primary owner verifies independent execution.
    /// Each worker builds, runs and drops its Engine on the owning thread.
    pub(crate) fn start_workers<Ready, Build>(
        build_engine: Build,
        worker_policy: crate::ParallelWorkerCount,
        max_batch: usize,
        max_queue_depth: usize,
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready, Arc<OwnerEngineWorkerFactory>)>
            + Send
            + 'static,
    {
        Self::start_inner(
            move || {
                let (engine, ready, factory) = build_engine()?;
                Ok((engine, ready, Some(factory)))
            },
            worker_policy,
            max_batch,
            max_queue_depth,
            (),
            Arc::new(|_| Ok(())),
            execution_metrics,
        )
    }

    fn start_inner<Ready, Build, DropProbe>(
        build_engine: Build,
        worker_policy: crate::ParallelWorkerCount,
        max_batch: usize,
        max_queue_depth: usize,
        drop_probe: DropProbe,
        before_additional_worker: Arc<dyn Fn(WorkerId) -> anyhow::Result<()> + Send + Sync>,
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready, Option<Arc<OwnerEngineWorkerFactory>>)>
            + Send
            + 'static,
        DropProbe: Send + 'static,
    {
        anyhow::ensure!(
            max_queue_depth > 0 && max_queue_depth <= Semaphore::MAX_PERMITS,
            "max_queue_depth {max_queue_depth} is outside Tokio's supported nonzero admission range; choose 1..={}",
            Semaphore::MAX_PERMITS
        );
        worker_policy.get().checked_mul(max_queue_depth).context("--parallel multiplied by max_queue_depth overflows queued command capacity; reduce workers or queue depth")?;
        let model_instance = ModelInstanceId::allocate()?;
        let (commands, rx) = mpsc::channel(max_queue_depth);
        let stopping = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let primary_stopping = stopping.clone();
        let generation_capacity = Arc::new(Semaphore::new(max_queue_depth));
        let driver_capacity = generation_capacity.clone();
        let worker_id = WorkerId::PRIMARY;
        let primary_metrics = Arc::clone(&execution_metrics);
        let (worker, (ready_payload, factory, worker_ready, parallel_policy, storage)) =
            WorkerHandle::spawn(
                worker_id,
                format!("onnx-genai-batch-driver-{worker_id}"),
                commands,
                move || -> anyhow::Result<_> {
                    let (engine, ready_payload, factory) = build_engine().with_context(|| {
                        format!("failed to construct engine on worker {worker_id}")
                    })?;
                    let mut parallel_policy =
                        WorkerPolicyResolution::resolve(worker_policy, factory.as_deref())?;
                    let worker_count = parallel_policy.resolved;
                    let storage = WorkerPoolStorage::allocate(&engine, worker_count)?;
                    parallel_policy.backing = Some(storage.report.clone());
                    let (state, worker_ready) = prepare_engine_worker(
                        engine,
                        rx,
                        drop_probe,
                        EngineWorkerConfig {
                            stopping: primary_stopping,
                            max_batch,
                            max_queue_depth,
                            generation_capacity: driver_capacity,
                            worker_count,
                            observation:
                                nxrt_engine::execution_metrics::ExecutionObservation::Enabled(
                                    primary_metrics,
                                ),
                        },
                    )?;
                    Ok((
                        state,
                        (
                            ready_payload,
                            factory,
                            worker_ready,
                            parallel_policy,
                            storage,
                        ),
                    ))
                },
                run_engine_driver,
            )
            .map_err(worker_start_error)
            .with_context(|| format!("failed to start engine worker {worker_id}"))?;
        let worker_count = parallel_policy.resolved;
        let WorkerPoolStorage {
            handles,
            ready: mut worker_readies,
            telemetry: mut telemetry_backing,
            slots: mut slot_backing,
            report: _,
        } = storage;
        let mut worker_handles = StartingWorkers(Some(handles), model_instance);
        worker_handles.push(worker)?;
        worker_readies.push(worker_ready)?;
        if worker_count > 1 {
            let factory = factory.ok_or_else(|| {
                anyhow::anyhow!(
                    "owner-thread worker factory was not returned for requested worker count {worker_count}"
                )
            })?;
            for index in 1..worker_count {
                let worker_id = WorkerId::new(index);
                let (commands, rx) = mpsc::channel(max_queue_depth);
                let factory = Arc::clone(&factory);
                let driver_capacity = Arc::clone(&generation_capacity);
                let before_additional_worker = Arc::clone(&before_additional_worker);
                let worker_metrics = Arc::clone(&execution_metrics);
                let worker_stopping = stopping.clone();
                let started = WorkerHandle::spawn(
                    worker_id,
                    format!("onnx-genai-batch-driver-{worker_id}"),
                    commands,
                    move || -> anyhow::Result<_> {
                        before_additional_worker(worker_id)?;
                        let engine = factory.build_worker().with_context(|| {
                            format!("failed to construct engine on worker {worker_id}")
                        })?;
                        prepare_engine_worker(
                            engine,
                            rx,
                            (),
                            EngineWorkerConfig {
                                stopping: worker_stopping,
                                max_batch,
                                max_queue_depth,
                                generation_capacity: driver_capacity,
                                worker_count,
                                observation:
                                    nxrt_engine::execution_metrics::ExecutionObservation::Enabled(
                                        worker_metrics,
                                    ),
                            },
                        )
                    },
                    run_engine_driver,
                )
                .map_err(worker_start_error)
                .with_context(|| format!("failed to start engine worker {worker_id}"));
                match started {
                    Ok((worker, ready)) => {
                        worker_handles.push(worker)?;
                        worker_readies.push(ready)?;
                    }
                    Err(error) => {
                        drop(worker_handles);
                        return Err(error.context(format!(
                            "owner-thread worker-pool startup was rolled back after {index} of \
                             {worker_count} worker(s) became ready; reduce --parallel to fit the canonical server memory quota or increase that quota"
                        )));
                    }
                }
            }
        }
        let first_ready = worker_readies
            .first()
            .expect("at least one worker reported ready");
        for (index, ready) in worker_readies.iter().enumerate().skip(1) {
            let native_owner_differs =
                ready.has_native_decode_session != first_ready.has_native_decode_session;
            if native_owner_differs
                || ready.graph_pcm_output != first_ready.graph_pcm_output
                || ready.batching.supported != first_ready.batching.supported
                || ready.batching.effective_max_batch != first_ready.batching.effective_max_batch
                || ready.decision != first_ready.decision
                || ready.reranking != first_ready.reranking
                || ready.speculation != first_ready.speculation
                || ready.workflow_facts.components != first_ready.workflow_facts.components
                || ready.workflow_facts.graph_components
                    != first_ready.workflow_facts.graph_components
            {
                drop(worker_handles);
                anyhow::bail!(
                    "engine worker {index} resolved capabilities that differ from worker 0; \
                     all workers were shut down and the model was not loaded"
                );
            }
        }
        tracing::info!(
            batch_supported = first_ready.batching.supported,
            requested_max_batch = first_ready.batching.requested_max_batch,
            effective_max_batch = first_ready.batching.effective_max_batch,
            reason = %first_ready.batching.reason,
            "resolved batching capability",
        );
        for ready in worker_readies.iter() {
            telemetry_backing.push(Arc::clone(&ready.kv_telemetry))?;
            slot_backing.push(ready.native_slot.clone())?;
        }
        let worker_kv_telemetry = Arc::new(telemetry_backing);
        let native_slots = Arc::new(slot_backing);
        let first_ready = worker_readies.remove_first()?;
        let workers = worker_handles.commit();
        if let Err(error) = workers.bind_stopping(stopping.clone()) {
            workers.shutdown();
            return Err(error);
        }
        tracing::info!(workers = workers.len(), "engine worker pool started",);
        Ok((
            Self {
                // Rebound by `ModelHandle::new`, which is the first thing that
                // knows the id this engine was loaded as.
                model: ModelKey::new(""),
                stopping,
                workers,
                parallel_policy,
                execution_metrics,
                adapters: first_ready.adapters,
                native_slots,
                generation_capacity,
                generation_capacity_size: u32::try_from(max_queue_depth).unwrap_or(u32::MAX),
                kv_telemetry: Arc::clone(&first_ready.kv_telemetry),
                resource_snapshot: first_ready.resource_snapshot,
                memory_strategy_plan: first_ready.memory_strategy_plan,
                memory_accounting: first_ready.memory_accounting,
                batching: first_ready.batching,
                workflow_facts: first_ready.workflow_facts,
                runtime_sampling: first_ready.runtime_sampling,
                has_native_decode_session: first_ready.has_native_decode_session,
                graph_pcm_output: first_ready.graph_pcm_output.clone(),
                speculation: first_ready.speculation,
                reranking: first_ready.reranking,
                decision: first_ready.decision,
                transcription: first_ready.transcription,
                realtime: first_ready.realtime,
                worker_kv_telemetry,
            },
            ready_payload,
        ))
    }

    #[cfg(test)]
    fn start_with_drop_probe<Ready, Build, DropProbe>(
        build_engine: Build,
        max_batch: usize,
        max_queue_depth: usize,
        drop_probe: DropProbe,
        execution_metrics: Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    ) -> anyhow::Result<(Self, Ready)>
    where
        Ready: Send + 'static,
        Build: FnOnce() -> anyhow::Result<(Engine, Ready)> + Send + 'static,
        DropProbe: Send + 'static,
    {
        Self::start_inner(
            move || {
                let (engine, ready) = build_engine()?;
                Ok((engine, ready, None))
            },
            crate::ParallelWorkerCount::ONE,
            max_batch,
            max_queue_depth,
            drop_probe,
            Arc::new(|_| Ok(())),
            execution_metrics,
        )
    }

    /// Stop every worker and wait for the engine to be destroyed.
    ///
    /// Idempotent. **Blocking**: callers on an async task must go through
    /// `spawn_blocking`, because this waits for the worker to finish whatever
    /// it is running. When it returns, the engine's sessions, KV pages, and
    /// device allocations have been released on the thread that created them,
    /// and later commands report the stopped owner with a reload remedy.
    pub fn request_shutdown(&self) {
        self.stopping
            .store(true, std::sync::atomic::Ordering::Release);
        self.generation_capacity.close();
        self.workers.request_shutdown();
    }
    pub fn join_shutdown(&self) {
        self.workers.join_shutdown();
    }
    pub fn shutdown(&self) {
        self.request_shutdown();
        self.join_shutdown();
    }

    /// The sender for a session-bound command, addressed to the worker that
    /// owns the session's state.
    fn session_commands(
        &self,
        session: SessionPlacement,
    ) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        self.workers.validate_placement(session)?;
        self.workers.sender_for(session.worker)
    }

    /// The sender for a command bound to no session.
    fn primary_commands(&self) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        self.workers.primary_sender()
    }

    fn reserve_stateless_command(
        &self,
    ) -> Result<(mpsc::Sender<DriverCommand>, WorkerPermit), GenerateSubmitError> {
        self.reserve_command_on(None)
            .map(|(_, commands, permit)| (commands, permit))
    }

    fn reserve_command_on(
        &self,
        selected: Option<WorkerId>,
    ) -> Result<(WorkerId, mpsc::Sender<DriverCommand>, WorkerPermit), GenerateSubmitError> {
        let (worker, turn) = match selected {
            Some(worker) => (
                worker,
                self.workers
                    .reserve_turn(worker)
                    .map_err(generate_submit_worker_error)?,
            ),
            None => self
                .workers
                .reserve_stateless_turn()
                .map_err(generate_submit_worker_error)?,
        };
        let admission = self
            .generation_capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| GenerateSubmitError::Overloaded)?;
        let commands = self
            .workers
            .sender_for(worker)
            .map_err(generate_submit_worker_error)?;
        Ok((
            worker,
            commands,
            WorkerPermit::new(admission, turn, &self.execution_metrics),
        ))
    }

    pub fn worker_statuses(&self) -> Vec<WorkerRuntimeStatus> {
        self.workers
            .statuses()
            .into_iter()
            .enumerate()
            .map(|(index, worker)| WorkerRuntimeStatus {
                parallel_policy: self.parallel_policy.clone(),
                worker,
                kv: self.worker_kv_telemetry[index].snapshot(),
            })
            .collect()
    }

    /// What the loaded package's serialized workflow declares.
    pub fn workflow_facts(&self) -> WorkflowFacts {
        self.workflow_facts
    }

    /// The KV page pool mirror.
    ///
    /// Deliberately not a command round-trip. `/metrics` and `/v1/resources`
    /// must answer while the driver thread is inside an inline generation, and
    /// a command could not be serviced until that generation finished -- which
    /// is precisely when the pool is worth reading.
    pub fn kv_telemetry(&self) -> &Arc<KvTelemetry> {
        &self.kv_telemetry
    }

    /// The resolved, decode-path-sourced batching report for this engine.
    pub fn batching(&self) -> &BatchingReport {
        &self.batching
    }

    /// Bind this engine to the id it was loaded as.
    ///
    /// Called once, by [`ModelHandle::new`](crate::registry::ModelHandle::new),
    /// which is the only constructor of a routable model. Everything that keys
    /// a session or a lease reads the model from here, so the handle's id and
    /// the driver's are the same string by construction rather than by
    /// convention.
    pub fn bind_model(&mut self, id: &str) {
        self.model = ModelKey::new(id);
    }

    /// The model whose sessions this engine owns.
    pub fn validate_session_binding(&self, binding: &ModelSessionPlacement) -> anyhow::Result<()> {
        self.validate_model_key(binding)?;
        self.workers
            .validate_placement(binding.placement())
            .map_err(anyhow::Error::new)
    }

    fn validate_model_key(&self, binding: &ModelSessionPlacement) -> anyhow::Result<()> {
        anyhow::ensure!(
            binding.model() == &self.model,
            "session belongs to model '{}' and cannot be continued on model '{}'",
            binding.model(),
            self.model
        );
        Ok(())
    }

    /// A conversation in *this* engine, as the globally unique key the routing
    /// layer's maps use.
    pub fn binding(&self, placement: SessionPlacement) -> ModelSessionPlacement {
        ModelSessionPlacement::new(self.model.clone(), placement)
    }

    /// Create and publish a fresh session. A placement read from a registry
    /// cannot be registered again. To share a prefix, fork the conversation.
    /// Only a trusted host should select a Native prefix partition.
    ///
    /// Close any eviction on its owning driver. A failed registration
    /// retires the unpublished session before returning the error.
    ///
    /// A copied placement cannot publish another client binding.
    /// ```compile_fail,E0624
    /// use nxrt_serving::{lease::ModelSessionPlacement, session::SessionRegistry};
    /// fn alias(registry: &SessionRegistry, binding: ModelSessionPlacement) {
    ///     registry.insert("alias".into(), binding).unwrap();
    /// }
    /// ```
    pub async fn register_session(
        &self,
        registry: &SessionRegistry,
        client_id: String,
        worker: Option<WorkerId>,
        scope: Option<nxrt_engine::PrefixCacheScope>,
    ) -> anyhow::Result<SessionRegistration> {
        let binding = self.binding(self.open_session(worker, scope).await?);
        match registry.insert(client_id.clone(), binding.clone()) {
            Ok(evicted) => Ok(SessionRegistration { binding, evicted }),
            Err(error) => {
                let lease = registry.acquire_unpublished(binding, &client_id)?;
                self.close_session(SessionRetirement(lease)).await.with_context(|| {
                    format!("registration refused ({error}), could not retire the unpublished session. Check worker health")
                })?;
                Err(error.into())
            }
        }
    }

    pub(crate) async fn open_session(
        &self,
        worker: Option<WorkerId>,
        scope: Option<nxrt_engine::PrefixCacheScope>,
    ) -> anyhow::Result<SessionPlacement> {
        let pending = self.enqueue_session_creation_on(worker, scope).await?;
        let engine_session_id = pending
            .response
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))??;
        pending
            .acknowledgement
            .send(())
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        Ok(SessionPlacement::new(
            pending.worker,
            engine_session_id,
            self.workers.model_instance(),
        ))
    }

    /// Publish on the source worker so progress never depends on a route
    /// polling an intermediate offer. After publication a lost response
    /// cannot revoke the child.
    /// The source lease and child must use the same session registry.
    /// Pass the observed `SessionVersion` after an external wait. A
    /// `SessionPosition` selects the current turn at that length.
    pub async fn fork_session(
        &self,
        registry: crate::session::SessionRegistry,
        source: SessionLeaseGuard,
        boundary: impl Into<SessionForkBoundary>,
        child_id: String,
    ) -> anyhow::Result<SessionPublication> {
        self.submit_fork(
            registry,
            ForkSource::Live(source, boundary.into()),
            child_id,
        )
        .await
    }

    async fn submit_fork(
        &self,
        registry: SessionRegistry,
        source: ForkSource,
        child_id: String,
    ) -> anyhow::Result<SessionPublication> {
        self.validate_session_binding(source.binding())?;
        if let ForkSource::Live(lease, _) = &source {
            registry.validate_source(lease)?;
        }
        let child = registry.admit_binding(child_id)?;
        let worker = source.binding().placement().worker;
        let reservation = self.workers.reserve_session_on(worker)?;
        let (response, rx) = oneshot::channel();
        self.workers
            .sender_for(worker)?
            .send(DriverCommand::ForkSession {
                source,
                reservation,
                child,
                response,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "fork worker stopped before receiving the request, retry on a live worker"
                )
            })?;
        rx.await.context(
            "fork worker stopped before replying, inspect session placement before retrying",
        )?
    }

    /// Select an observed direct child of a named session. The
    /// worker keeps both leases through publication and leaves the child
    /// runnable. A lost reply can follow a commit. Reconcile the parent
    /// version before retrying, never substitute a newer child stamp.
    pub async fn promote_session_at_version(
        &self,
        parent: SessionLeaseGuard,
        expected_parent: nxrt_engine::SessionVersion,
        child: SessionLeaseGuard,
        selected: nxrt_engine::SessionVersion,
    ) -> anyhow::Result<nxrt_engine::SessionVersion> {
        self.promote_session_path_at_version(parent, expected_parent, Vec::new(), child, selected)
            .await
    }

    /// Select one live descendant without replacing any intermediate.
    /// Pair every intermediate lease with its observed version in fork
    /// order, excluding the endpoints. Acquire them from one registry on
    /// the same worker. The worker holds all leases through publication.
    /// After a lost reply, reconcile the destination before retrying.
    pub async fn promote_session_path_at_version(
        &self,
        parent: SessionLeaseGuard,
        expected_parent: nxrt_engine::SessionVersion,
        intermediates: Vec<(SessionLeaseGuard, nxrt_engine::SessionVersion)>,
        child: SessionLeaseGuard,
        selected: nxrt_engine::SessionVersion,
    ) -> anyhow::Result<nxrt_engine::SessionVersion> {
        self.validate_leased_version(&parent, &expected_parent)?;
        self.validate_path_member(&parent, &child, &selected)?;
        let path = self.lease_path(&parent, intermediates)?;
        let (response, rx) = oneshot::channel();
        self.session_commands(parent.placement())?
            .send(DriverCommand::PromoteSession {
                parent,
                expected_parent,
                path,
                child,
                selected,
                response,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!("promotion worker stopped before receiving the selection")
            })?;
        rx.await.context(
            "promotion worker stopped before replying, reconcile the parent before retrying",
        )?
    }

    async fn enqueue_session_creation_on(
        &self,
        worker: Option<WorkerId>,
        scope: Option<nxrt_engine::PrefixCacheScope>,
    ) -> anyhow::Result<PendingSessionCreation> {
        let reservation = match worker {
            Some(worker) => self.workers.reserve_session_on(worker),
            None => self.workers.reserve_session_placement(),
        }
        .map_err(anyhow::Error::new)?;
        let worker = reservation.worker();
        let (response, rx) = tokio::sync::oneshot::channel();
        let (acknowledgement, acknowledgement_rx) = std::sync::mpsc::sync_channel(1);
        self.workers
            .sender_for(worker)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::CreateSession {
                scope,
                reservation,
                acknowledgement: acknowledgement_rx,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        Ok(PendingSessionCreation {
            worker,
            acknowledgement,
            response: rx,
        })
    }

    /// Close a session, under the lease that proves no turn is in flight on it.
    ///
    /// Taking the guard by value rather than a placement is the point: closing
    /// a conversation is a mutation, and a close that raced a live turn would
    /// destroy the state that turn is mid-way through writing. The lease is
    /// released when this returns, and never before the engine has answered.
    /// Query or mutate the Engine's hot-switchable speculative proposer pool
    /// (zero trunk reload).
    pub async fn speculative_control(
        &self,
        operation: SpeculativeControlOp,
    ) -> anyhow::Result<nxrt_engine::SpeculativePoolStatus> {
        if !matches!(operation, SpeculativeControlOp::Status) && self.workers.len() > 1 {
            anyhow::bail!(
                "model-wide speculative pool mutations require --parallel 1 (model '{}' runs {} independent workers); use per-request \"speculative\" overrides or restart with --parallel 1",
                self.model,
                self.workers.len()
            );
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.primary_commands()
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SpeculativeControl {
                operation,
                response: tx,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        rx.await
            .map_err(|_| anyhow::anyhow!("engine driver dropped speculative control reply"))?
    }

    /// Once polled, a valid close continues through queue backpressure
    /// even if the caller disconnects. Only the worker retires the session.
    /// On a routing error, downcast to [`SessionCloseMismatch`] to recover
    /// the unused retirement. Never retry after an uncertain acknowledgement.
    ///
    /// A turn lease cannot close a registered session.
    /// ```compile_fail,E0308
    /// use nxrt_serving::{driver::EngineDriver, lease::SessionLeaseGuard};
    /// async fn close_turn(driver: &EngineDriver, turn: SessionLeaseGuard) {
    ///     driver.close_session(turn).await.unwrap();
    /// }
    /// ```
    pub async fn close_session(&self, retirement: SessionRetirement) -> anyhow::Result<()> {
        self.enqueue_session_close(retirement)
            .await?
            .await
            .context(
                "worker stopped before confirming session close. Inspect the owner before retrying",
            )?
    }

    /// Keep the binding live until its worker validates the observed turn.
    /// The worker owns the lease through detachment and close.
    pub(crate) async fn close_session_at_version(
        &self,
        registry: SessionRegistry,
        client_id: String,
        source: SessionLeaseGuard,
        expected: nxrt_engine::SessionVersion,
    ) -> anyhow::Result<()> {
        self.validate_session_binding(source.binding())?;
        let placement = source.placement();
        let accounting = self
            .workers
            .worker(placement.worker)?
            .session_close_accounting();
        let (response, rx) = oneshot::channel();
        self.session_commands(placement)?
            .send(DriverCommand::CloseSession {
                target: CloseTarget::AtVersion {
                    source,
                    registry,
                    client_id,
                    expected,
                },
                accounting,
                response,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!("worker stopped before accepting close. Check session placement")
            })?;
        rx.await.context(
            "worker stopped before confirming close. Reconcile the session before retrying",
        )?
    }

    fn lease_session(
        &self,
        registry: &crate::session::SessionRegistry,
        client_id: &str,
    ) -> anyhow::Result<SessionLeaseGuard> {
        let binding = registry
            .inspect_placement(client_id)?
            .context("session source is not bound; create the serving session first")?;
        self.validate_session_binding(&binding)?;
        Ok(registry.acquire(binding, client_id)?)
    }

    async fn export_session(
        &self,
        registry: crate::session::SessionRegistry,
        client_id: String,
        source: SessionLeaseGuard,
        expected: Option<nxrt_engine::SessionVersion>,
        limits: SessionTransferLimits,
    ) -> anyhow::Result<(SessionLeaseGuard, SessionRecoveryPoint)> {
        let (response, exported) = oneshot::channel();
        self.session_commands(source.placement())?
            .send(DriverCommand::ExportSession {
                expected,
                registry,
                client_id,
                source,
                limits,
                response,
            })
            .await
            .map_err(|_| {
                anyhow::anyhow!("source worker stopped before exporting the session checkpoint")
            })?;
        exported
            .await
            .context("source worker did not acknowledge session export")?
    }

    /// Save an idle session without moving its owner. Refresh the
    /// point after every committed turn that must survive a worker failure.
    pub async fn checkpoint_session(
        &self,
        registry: crate::session::SessionRegistry,
        client_id: String,
        limits: SessionTransferLimits,
    ) -> anyhow::Result<SessionRecoveryPoint> {
        let source = self.lease_session(&registry, &client_id)?;
        let (_, point) = self
            .export_session(registry, client_id, source, None, limits)
            .await?;
        Ok(point)
    }

    /// Save exactly the turn observed by the caller. The owner checks
    /// under the export lease before acquiring any Host or Disk grant.
    /// A stale version cannot recover a prior history. Fork before releasing
    /// the owner if the branch must survive independent edits to the parent.
    pub async fn checkpoint_session_at_version(
        &self,
        registry: crate::session::SessionRegistry,
        client_id: String,
        expected: nxrt_engine::SessionVersion,
        limits: SessionTransferLimits,
    ) -> anyhow::Result<SessionRecoveryPoint> {
        let source = self.lease_session(&registry, &client_id)?;
        let (_, point) = self
            .export_session(registry, client_id, source, Some(expected), limits)
            .await?;
        Ok(point)
    }

    /// The destination owns the lease through publication, even on disconnect.
    async fn import_session(
        &self,
        point: &SessionRecoveryPoint,
        source: SessionLeaseGuard,
        reservation: crate::worker::SessionPlacementReservation,
        action: SessionImport,
    ) -> Result<(SessionLeaseGuard, SessionPublication), SessionMigrationError> {
        let destination = self
            .workers
            .sender_for(reservation.worker())
            .map_err(|error| SessionMigrationError::Refused(error.into()))?;
        let (response, imported) = oneshot::channel();
        destination
            .send(DriverCommand::ImportSession {
                action,
                source,
                point: point.clone(),
                reservation,
                response,
            })
            .await
            .map_err(|_| {
                SessionMigrationError::Refused(anyhow::anyhow!(
                    "destination worker stopped before receiving the capsule; placement is unchanged"
                ))
            })?;
        migration_ack(imported.await)
    }

    /// Take the exact owner lease before trusting the revision. A live
    /// transfer holds it through publication just like a fresh export.
    fn lease_checkpoint(&self, point: &SessionRecoveryPoint) -> anyhow::Result<SessionLeaseGuard> {
        let point = &point.0;
        let owner = point.owner()?;
        self.validate_session_binding(&owner.binding)?;
        owner.lease_current(point)
    }

    /// Detach the current cut and close its live session. Keep a point handle
    /// until resume. Neither a worker slot nor the client ID is reserved while
    /// parked. Quiesce routing for this ID before giving it up.
    ///
    /// After detachment, even a lost close acknowledgement leaves the point
    /// parked. Inspect [SessionRecoveryPoint::is_parked] after a disconnect.
    pub async fn park_checkpoint(
        &self,
        point: &SessionRecoveryPoint,
    ) -> Result<(), SessionMigrationError> {
        let prepare = async {
            let source = self.lease_checkpoint(point)?;
            let placement = source.placement();
            let accounting = self
                .workers
                .worker(placement.worker)?
                .session_close_accounting();
            let permit = self
                .session_commands(placement)?
                .reserve_owned()
                .await
                .context("source stopped before parking, recover on a surviving worker")?;
            let (response, closed) = oneshot::channel();
            // No suspension or fallible work between detachment and dispatch.
            // Close retains the lease until the old owner has finished.
            point.0.park(&source)?;
            permit.send(DriverCommand::CloseSession {
                target: CloseTarget::Detached(SessionRetirement(source)),
                accounting,
                response,
            });
            Ok((placement, closed))
        };
        let (source_placement, closed) = prepare.await.map_err(SessionMigrationError::Refused)?;
        closed
            .await
            .context("source worker stopped before confirming close")
            .and_then(|result| result)
            .map_err(|error| SessionMigrationError::ParkedRetirementFailed {
                source_placement,
                error,
            })
    }

    /// Estimate opaque slot storage on one managed worker before a move,
    /// fork, resume or recovery. The point must be current or parked.
    /// A different model instance requires a parked point or failed owner
    /// exit, the same model key and funding, and compatible workflow identity.
    ///
    /// No target session, placement or name is reserved. The target briefly
    /// leases the source while reading the inventory. A busy or stale point
    /// is refused. A fitting estimate grants no publication or fork rights.
    pub async fn estimate_checkpoint_restore(
        &self,
        point: &SessionRecoveryPoint,
        target: WorkerId,
    ) -> anyhow::Result<SlotRestoreEstimate> {
        self.validate_model_key(&point.0.owner()?.binding)?;
        let (response, result) = oneshot::channel();
        self.workers
            .sender_for(target)?
            .send(DriverCommand::EstimateCheckpointRestore {
                probe: RestoreProbe {
                    point: Arc::downgrade(&point.0),
                    instance: self.model_instance(),
                },
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("destination worker stopped before restore estimation"))?;
        result
            .await
            .context("destination worker stopped during restore estimation")?
    }

    /// Restore a parked cut under its original model key and session registry.
    /// A new instance must share the funding domain and pass the Engine's
    /// full state file checks. Its worker count and local IDs may differ.
    /// Publication requires the original name to be free and never evicts.
    /// A refused restore keeps the point parked. After dispatch, publication
    /// may finish even if the caller disconnects.
    pub async fn resume_checkpoint(
        &self,
        point: &SessionRecoveryPoint,
        target: WorkerId,
    ) -> Result<SessionPublication, SessionMigrationError> {
        let prepare = || -> anyhow::Result<_> {
            let saved = &point.0;
            let owner = saved.owner()?;
            self.validate_model_key(&owner.binding)?;
            anyhow::ensure!(
                owner.revision.is_none(),
                "checkpoint is not parked, inspect placement or park the current cut first"
            );
            // Only one clone may read a Disk cursor or publish this cut.
            let source = saved
                .registry
                .acquire_unpublished(owner.binding.clone(), &saved.client_id)?;
            let slot = saved.registry.admit_binding(saved.client_id.clone())?;
            Ok((source, self.workers.reserve_session_on(target)?, slot))
        };
        let (source, reservation, slot) = prepare().map_err(SessionMigrationError::Refused)?;
        let (_, publication) = self
            .import_session(point, source, reservation, SessionImport::Resume(slot))
            .await?;
        Ok(publication)
    }

    /// Restore a current checkpoint as an independent session on a live peer.
    /// The parent retains its placement and recovery point. No local child,
    /// new capture, or promotion edge is created. A pinned point retains the
    /// immutable frame on sibling workers. For local forks use [Self::fork_session].
    ///
    /// Only a fresh child ID can be published. A disconnect before publication
    /// discards the child. Inspect the registry after a lost acknowledgement.
    pub async fn fork_checkpoint(
        &self,
        point: &SessionRecoveryPoint,
        target: WorkerId,
        child_id: String,
    ) -> Result<SessionPublication, SessionMigrationError> {
        let prepare = || -> anyhow::Result<_> {
            let source = self.lease_checkpoint(point)?;
            point.0.live_owner(&source)?.branch.clone()?;
            let child = point.0.registry.admit_binding(child_id)?;
            anyhow::ensure!(
                source.placement().worker != target,
                "checkpoint fork needs a peer worker, use fork_session for a local child"
            );
            self.session_commands(source.placement())
                .context("recover the failed source before branching from its checkpoint")?;
            Ok((source, self.workers.reserve_session_on(target)?, child))
        };
        let (source, reservation, child) = prepare().map_err(SessionMigrationError::Refused)?;
        let (_, publication) = self
            .import_session(point, source, reservation, SessionImport::Fork(child))
            .await?;
        Ok(publication)
    }

    /// Resume on a surviving worker or compatible reloaded model after
    /// the original owner failed and exited. No replay or
    /// rollback to an older cut is permitted. A refused import can be retried
    /// with the same point. Success moves that point to the new owner, so
    /// it can recover again until a commit, replacement or close. Inspect
    /// placement after an uncertain reply.
    pub async fn recover_session(
        &self,
        point: &SessionRecoveryPoint,
        target: WorkerId,
    ) -> Result<SessionPublication, SessionMigrationError> {
        let prepare = || -> anyhow::Result<_> {
            let source = {
                let owner = point.0.owner()?;
                self.validate_model_key(&owner.binding)?;
                let source = owner.lease_current(&point.0)?;
                owner.require_failed_exit()?;
                source
            };
            let from = source.placement();
            anyhow::ensure!(
                from.instance() != self.model_instance() || from.worker != target,
                "recover the session on a different, healthy worker"
            );
            let reservation = self.workers.reserve_session_on(target)?;
            Ok((source, reservation))
        };
        let (source, reservation) = prepare().map_err(SessionMigrationError::Refused)?;
        let (_, publication) = self
            .import_session(point, source, reservation, SessionImport::Move)
            .await?;
        Ok(publication)
    }

    /// Move a live session using an existing checkpoint. The same point
    /// protects the destination immediately, including on caller disconnect.
    /// Use [`Self::recover_session`] if the source has failed and exited.
    pub async fn migrate_checkpoint(
        &self,
        point: &SessionRecoveryPoint,
        target: WorkerId,
    ) -> Result<SessionPublication, SessionMigrationError> {
        self.migrate_session_with_retirement(
            LiveMigration::Checkpoint(point.clone()),
            target,
            async |driver, lease| driver.close_session(SessionRetirement(lease)).await,
        )
        .await
    }

    /// Transfer an idle session under one lease. Both pinned modes share slots among managed peers.
    /// Once queued, the relocation owns its lease even if the caller disconnects.
    /// Use [`Self::migrate_checkpoint`] to retain an existing recovery point.
    pub async fn migrate_session(
        &self,
        registry: crate::session::SessionRegistry,
        client_id: String,
        target: WorkerId,
        limits: SessionTransferLimits,
    ) -> Result<SessionPublication, SessionMigrationError> {
        self.migrate_session_with_retirement(
            LiveMigration::Export {
                registry,
                client_id,
                limits,
            },
            target,
            async |driver, lease| driver.close_session(SessionRetirement(lease)).await,
        )
        .await
    }

    async fn migrate_session_with_retirement<F>(
        &self,
        migration: LiveMigration,
        target: WorkerId,
        retire: impl FnOnce(Self, SessionLeaseGuard) -> F + Send + 'static,
    ) -> Result<SessionPublication, SessionMigrationError>
    where
        F: std::future::Future<Output = anyhow::Result<()>> + Send,
    {
        let source = match &migration {
            LiveMigration::Export {
                registry,
                client_id,
                ..
            } => self.lease_session(registry, client_id),
            LiveMigration::Checkpoint(point) => self.lease_checkpoint(point).and_then(|source| {
                // Retirement needs a reachable owner. Only recovery can
                // bypass this check after confirmed thread exit.
                self.session_commands(source.placement()).context(
                    "cannot migrate from an unavailable worker. After a failure, wait for exit and call recover_session"
                )?;
                Ok(source)
            }),
        }
        .map_err(SessionMigrationError::Refused)?;
        let from = source.placement();
        if from.worker == target {
            return Err(SessionMigrationError::Refused(anyhow::anyhow!(
                "migration must target a different serving worker"
            )));
        }
        let reservation = self
            .workers
            .reserve_session_on(target)
            .map_err(|error| SessionMigrationError::Refused(error.into()))?;
        let driver = self.clone();
        tokio::spawn(async move {
            let (source, point) = match migration {
                LiveMigration::Export {
                    registry,
                    client_id,
                    limits,
                } => driver
                    .export_session(registry, client_id, source, None, limits)
                    .await
                    .map_err(SessionMigrationError::Refused)?,
                LiveMigration::Checkpoint(point) => (source, point),
            };
            let (source, publication) = driver
                .import_session(&point, source, reservation, SessionImport::Move)
                .await?;
            if let Err(error) = retire(driver, source).await {
                return Err(SessionMigrationError::RetirementFailed {
                    destination: Box::new(publication),
                    source_placement: from,
                    error,
                });
            }
            Ok(publication)
        })
        .await
        .context("serving session migration task stopped")
        .map_err(SessionMigrationError::Uncertain)?
    }

    async fn enqueue_session_close(
        &self,
        retirement: SessionRetirement,
    ) -> anyhow::Result<oneshot::Receiver<anyhow::Result<()>>> {
        if let Err(cause) = self.validate_session_binding(retirement.binding()) {
            return Err(SessionCloseMismatch {
                retirement,
                model: self.model.clone(),
                cause,
            }
            .into());
        }
        let session = retirement.placement();
        let accounting = self
            .workers
            .worker(session.worker)?
            .session_close_accounting();
        let (response, rx) = tokio::sync::oneshot::channel();
        let commands = self.session_commands(session)?;
        let command = DriverCommand::CloseSession {
            target: CloseTarget::Detached(retirement),
            accounting,
            response,
        };
        let stopped = || {
            anyhow::anyhow!(
                "worker {} stopped before accepting session close. Check worker health before opening a new session",
                session.worker
            )
        };
        match commands.try_send(command) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Closed(_)) => return Err(stopped()),
            Err(mpsc::error::TrySendError::Full(command)) => {
                // The registry already removed this binding. Keep its lease
                // and accounting alive until the bounded queue accepts them.
                // Dropping the caller detaches the send instead of cancelling it.
                tokio::spawn(async move { commands.send(command).await })
                    .await
                    .context("session close task stopped. Inspect worker health before retrying")?
                    .map_err(|_| stopped())?;
            }
        }
        Ok(rx)
    }

    /// Tokens attended ahead of the prompt and the subset re-prefilled.
    pub async fn session_prefill_carry(
        &self,
        session: SessionPlacement,
    ) -> anyhow::Result<nxrt_engine::SessionPrefillCarry> {
        let (response, rx) = tokio::sync::oneshot::channel();
        self.session_commands(session)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SessionPrefillCarry {
                session_id: session.engine_session_id,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        rx.await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    /// Observe the named decoder or workflow under its exclusive lease.
    /// The stamp retains no model buffers and cannot authorize another owner.
    pub async fn session_version(
        &self,
        lease: &SessionLeaseGuard,
    ) -> anyhow::Result<nxrt_engine::SessionVersion> {
        self.validate_session_binding(lease.binding())?;
        let placement = lease.placement();
        let (response, rx) = oneshot::channel();
        self.session_commands(placement)?
            .send(DriverCommand::SessionVersion {
                session_id: placement.engine_session_id,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        rx.await.context("engine driver stopped")?
    }

    pub async fn session_token_count(&self, session: SessionPlacement) -> anyhow::Result<usize> {
        let (response, rx) = tokio::sync::oneshot::channel();
        self.session_commands(session)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SessionTokenCount {
                session_id: session.engine_session_id,
                response,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        rx.await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    /// Submit one generation, whatever the package shape.
    ///
    /// The runtime resolves how to execute it, so a route no longer chooses
    /// between a text command and a pipeline command: it passes the session it
    /// has and any multimodal attachments. The engine resolves the named
    /// decoder or workflow state and binds the declared inputs.
    ///
    /// A session-bound turn arrives holding its exclusive lease, taken by the
    /// routing layer before this call. Nothing here can take it: by the time a
    /// command is being built the caller has already occupied a queue slot, and
    /// a refusal decided here would be a refusal decided too late.
    pub async fn generate_on(
        &self,
        session: Option<SessionLeaseGuard>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<MultimodalInput>,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        self.submit_generation(
            session,
            request,
            tool_call_policy,
            input.map(GenerationMedia::Tensors),
            delivery_mode,
            selected_worker,
        )
        .await
    }

    pub async fn submit_generation(
        &self,
        session: Option<SessionLeaseGuard>,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<GenerationMedia>,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        // HTTP chat and completion requests carry their complete rendered prompt,
        // including when a named session or slot supplies reusable decoder state.
        request.options.session_prompt_mode = nxrt_engine::SessionPromptMode::Full;
        self.enqueue_generation(
            session.map_or(GenerationTarget::Request(None), |lease| {
                GenerationTarget::Session(GenerationSession {
                    lease,
                    observer: None,
                })
            }),
            request,
            tool_call_policy,
            input,
            delivery_mode,
            selected_worker,
        )
        .await
    }

    /// Submit a full Native prompt in a trusted reuse partition. The host
    /// assigns the scope after authorization, independently of any wire fields.
    /// The same scope applies to a lone request and a continuous batch row.
    pub async fn submit_in_scope(
        &self,
        scope: nxrt_engine::PrefixCacheScope,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        request.options.session_prompt_mode = nxrt_engine::SessionPromptMode::Full;
        self.enqueue_generation(
            GenerationTarget::Request(Some(scope)),
            request,
            tool_call_policy,
            None,
            delivery_mode,
            selected_worker,
        )
        .await
    }

    /// Submit a turn against an observed version. Workflows use their
    /// declared inputs. For a Native decoder use Append only for exact
    /// token extensions, or Full to reconcile an edited prompt.
    /// The worker checks the stamp before admission even for streaming turns.
    /// Pair the receipt with Finished. After failure inspect [TurnReceipt::outcome]
    /// and reconcile with the current owner before deciding what to retry.
    pub async fn generate_at_version(
        &self,
        lease: SessionLeaseGuard,
        expected: nxrt_engine::SessionVersion,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<GenerationMedia>,
        delivery_mode: GenerationDelivery,
    ) -> Result<(DriverGeneration, TurnReceipt), GenerateSubmitError> {
        self.observe_generation(
            lease,
            Some(expected),
            request,
            tool_call_policy,
            input,
            delivery_mode,
        )
        .await
    }

    /// Retain the exact committed boundary for the caller. The lease already
    /// identifies the worker. A checked request also verifies its base there.
    pub(crate) async fn observe_generation(
        &self,
        lease: SessionLeaseGuard,
        expected: Option<nxrt_engine::SessionVersion>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<GenerationMedia>,
        delivery_mode: GenerationDelivery,
    ) -> Result<(DriverGeneration, TurnReceipt), GenerateSubmitError> {
        let (observer, receipt) = TurnObserver::pair(expected);
        let generation = self
            .enqueue_generation(
                GenerationTarget::Session(GenerationSession {
                    lease,
                    observer: Some(observer),
                }),
                request,
                tool_call_policy,
                input,
                delivery_mode,
                None,
            )
            .await?;
        Ok((generation, receipt))
    }

    async fn enqueue_generation(
        &self,
        target: GenerationTarget,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        input: Option<GenerationMedia>,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        let session = target.session();
        if let Some(bound) = session {
            self.validate_session_binding(bound.lease.binding())
                .map_err(|error| {
                    GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error))
                })?;
        }
        self.apply_adapter_defaults(&mut request).map_err(|error| {
            GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error))
        })?;
        // A session-bound generation goes to the worker holding its KV state;
        // a stateless one goes to the worker that serves unbound work.
        debug_assert!(
            session.is_none_or(|bound| bound.lease.model() == &self.model),
            "a turn's lease names the engine it runs on",
        );
        let placement = session.map(|bound| bound.lease.placement());
        if let (Some(slot), Some(placement)) = (selected_worker, placement)
            && slot != placement.worker
        {
            return Err(GenerateSubmitError::Failed(
                DriverFailure::from_engine_error(&anyhow::anyhow!(
                    "id_slot={} conflicts with this session's owner slot {}; retain its slot or start a new session",
                    slot.index(),
                    placement.worker.index()
                )),
            ));
        }
        let owner = placement.map(|p| p.worker).or(selected_worker);
        let (worker, commands, permit) = self.reserve_command_on(owner)?;
        let (events, rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let (admission, admission_rx) = oneshot::channel();
        crate::metrics::generation_queued();
        // The guard moves into the command, and the command moves into `send`.
        // A send that fails hands both back on this task, where the guard drops
        // and the session is immediately leasable again — no release call to
        // forget on the one exit path that never reaches the worker.
        if commands
            .send(DriverCommand::Generate(Box::new(PendingGeneration {
                delivery_mode,
                target,
                request,
                tool_call_policy,
                input,
                admission,
                events,
                permit,
            })))
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        Ok(DriverGeneration {
            worker,
            admission: admission_rx,
            events: rx,
        })
    }

    /// Run a small generation while blocking the calling thread. Used only by
    /// startup and the administrative warmup path, never request generation.
    fn apply_adapter_defaults(&self, request: &mut GenerateRequest) -> anyhow::Result<()> {
        if request.options.adapter_selection.is_none()
            && let Some(adapters) = &self.adapters
        {
            request.options.adapter_selection = Some(adapters.selection(None)?);
        }
        Ok(())
    }

    pub fn warmup(&self, mut request: GenerateRequest) -> anyhow::Result<()> {
        self.apply_adapter_defaults(&mut request)?;
        let (worker, turn) = self
            .workers
            .reserve_stateless_turn()
            .map_err(anyhow::Error::new)?;
        let admission_permit = self
            .generation_capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| anyhow::anyhow!("generation capacity exceeded"))?;
        let permit = WorkerPermit::new(admission_permit, turn, &self.execution_metrics);
        let (events, mut receiver) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let (admission, _admission_rx) = oneshot::channel();
        let command = DriverCommand::Generate(Box::new(PendingGeneration {
            delivery_mode: GenerationDelivery::Buffered,
            target: GenerationTarget::Request(None),
            request,
            tool_call_policy: ToolCallPolicy::Disabled,
            input: None,
            admission,
            events,
            permit,
        }));
        self.workers
            .sender_for(worker)
            .map_err(anyhow::Error::new)?
            .blocking_send(command)
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        while let Some(event) = receiver.blocking_recv() {
            match event {
                DriverEvent::Token(_) => {}
                DriverEvent::PromptProgress(_) => {}
                DriverEvent::WorkflowPublications(_) => {}
                DriverEvent::Finished(_) => return Ok(()),
                DriverEvent::Error(error) => anyhow::bail!(error.message),
            }
        }
        anyhow::bail!("generation stream ended before result")
    }

    pub async fn transcribe(
        &self,
        request: nxrt_engine::transcription::PreparedTranscription,
    ) -> Result<nxrt_engine::transcription::TranscriptionResult, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        commands
            .send(DriverCommand::Transcribe {
                request: Box::new(request),
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub async fn decide(
        &self,
        request: nxrt_engine::decision::PreparedDecision,
    ) -> Result<nxrt_engine::decision::DecisionResult, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        commands
            .send(DriverCommand::Decide {
                request: Box::new(request),
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub async fn decide_batch(
        &self,
        request: nxrt_engine::decision::DecisionBatchRequest,
    ) -> Result<nxrt_engine::decision::DecisionBatchResult, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        let control = GenerationControl::new();
        struct CancelDecision(GenerationControl);
        impl Drop for CancelDecision {
            fn drop(&mut self) {
                self.0.cancel();
            }
        }
        // Closing the actual HTTP future cancels queued or active work through
        // the same control observed at every workflow-node boundary.
        let _cancel = CancelDecision(control.clone());
        commands
            .send(DriverCommand::DecideBatch {
                request: Box::new(request),
                control,
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub async fn score_pair(
        &self,
        pair: nxrt_engine::ranking::PreparedRerankingPair,
    ) -> Result<nxrt_engine::ranking::RerankingScore, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        commands
            .send(DriverCommand::ScorePair {
                pair: Box::new(pair),
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub async fn stream_speech(
        &self,
        request: GenerateRequest,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
    ) -> Result<DriverSpeechStream, GenerateSubmitError> {
        if !self.has_native_decode_session
            && self.graph_pcm_output.as_deref() != Some(audio_output.as_str())
        {
            return Err(GenerateSubmitError::Failed(DriverFailure {
                message: format!(
                    "speech output '{audio_output}' cannot use stream=true because this loaded owner has no actual Native decoder owner or independent graph PCM append loop; use stream=false or load a package with a supported Native decoder"
                ),
                kind: DriverFailureKind::InvalidRequest,
            }));
        }
        let (commands, permit) = self.reserve_stateless_command()?;
        let (admission, response) = oneshot::channel();
        let (events, receiver) = mpsc::channel(DRIVER_OUTPUT_BUFFER);
        let authority = nxrt_engine::pipeline::StreamingGenerationControl::new();
        // Construct the cancellation owner before enqueueing: dropping a pending
        // HTTP future also cancels a command waiting for its worker.
        crate::metrics::generation_queued();
        let mut stream = DriverSpeechStream {
            receiver,
            pending: None,
            admission: Some(response),
            authority: authority.clone(),
            _driver: self.clone(),
            enqueue_pending: true,
        };
        if commands
            .send(DriverCommand::StreamSpeech {
                request: Box::new(request),
                audio_output,
                format,
                authority,
                admission,
                events,
                permit,
            })
            .await
            .is_err()
        {
            return Err(GenerateSubmitError::DriverStopped);
        }
        stream.enqueue_pending = false;
        Ok(stream)
    }

    pub async fn synthesize_speech(
        &self,
        request: GenerateRequest,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
    ) -> Result<EncodedAudio, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, response) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::SynthesizeSpeech {
                input: SpeechInput::Generation {
                    request: Box::new(request),
                    audio_output,
                    format,
                },
                reply,
                permit,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        response
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(|error| GenerateSubmitError::Failed(DriverFailure::from_engine_error(&error)))
    }

    pub async fn generate_image(
        &self,
        request: ImageExecutionRequest,
    ) -> Result<anyhow::Result<ProducedImage>, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, receiver) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::GenerateImage {
                request: Box::new(request),
                reply,
                permit,
                track_metrics: true,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        receiver
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)
    }

    pub async fn run_world_workflow(
        &self,
        request: WorldExecutionRequest,
    ) -> Result<anyhow::Result<ProducedWorldOutput>, GenerateSubmitError> {
        let (commands, permit) = self.reserve_stateless_command()?;
        let (reply, receiver) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::RunWorldWorkflow {
                request: Box::new(request),
                reply,
                permit,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        receiver
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)
    }

    pub fn warmup_image(&self, request: ImageExecutionRequest) -> anyhow::Result<()> {
        let (commands, permit) = self
            .reserve_stateless_command()
            .map_err(|error| match error {
                GenerateSubmitError::Overloaded => anyhow::anyhow!("generation capacity exceeded"),
                GenerateSubmitError::DriverStopped => anyhow::anyhow!("engine driver stopped"),
                GenerateSubmitError::Failed(failure) => anyhow::anyhow!(failure.message),
            })?;
        let (reply, receiver) = oneshot::channel();
        commands
            .blocking_send(DriverCommand::GenerateImage {
                request: Box::new(request),
                reply,
                permit,
                track_metrics: false,
            })
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        receiver
            .blocking_recv()
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))??;
        Ok(())
    }

    pub async fn prefill_on(
        &self,
        request: nxrt_engine::PrefillRequest,
        selected: Option<WorkerId>,
    ) -> Result<SubmittedPrefill, GenerateSubmitError> {
        let (worker, commands, permit) = self.reserve_command_on(selected)?;
        let (events, progress) = driver_event_channel(16);
        let control = generation_control_for_events(&events);
        let (reply, result) = oneshot::channel();
        let (admission, admitted) = oneshot::channel();
        commands
            .send(DriverCommand::Prefill {
                request,
                admission,
                control,
                reply,
                permit,
            })
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?;
        Ok(SubmittedPrefill {
            worker,
            admission: admitted,
            progress,
            result,
        })
    }

    pub async fn generate_fim_on(
        &self,
        tokens: Vec<u32>,
        fim_config: FimConfig,
        options: GenerateOptions,
        delivery_mode: GenerationDelivery,
        selected_worker: Option<WorkerId>,
    ) -> Result<DriverGeneration, GenerateSubmitError> {
        let (worker, turn) = match selected_worker {
            Some(worker) => (
                worker,
                self.workers
                    .reserve_turn(worker)
                    .map_err(generate_submit_worker_error)?,
            ),
            None => self
                .workers
                .reserve_stateless_turn()
                .map_err(generate_submit_worker_error)?,
        };
        let admission = self
            .generation_capacity
            .clone()
            .try_acquire_owned()
            .map_err(|_| GenerateSubmitError::Overloaded)?;
        let permit = WorkerPermit::new(admission, turn, &self.execution_metrics);
        let commands = self
            .workers
            .sender_for(worker)
            .map_err(generate_submit_worker_error)?;

        let (events, rx) = driver_event_channel(DRIVER_OUTPUT_BUFFER);
        let (admission, admission_rx) = oneshot::channel();
        crate::metrics::generation_queued();
        if commands
            .send(DriverCommand::GenerateFim {
                delivery_mode,
                tokens,
                fim_config,
                options: Box::new(options),
                admission,
                events,
                permit,
            })
            .await
            .is_err()
        {
            crate::metrics::generation_queue_cancelled();
            return Err(GenerateSubmitError::DriverStopped);
        }
        Ok(DriverGeneration {
            worker,
            admission: admission_rx,
            events: rx,
        })
    }

    pub async fn embed(
        &self,
        input_ids: Vec<TokenId>,
        options: EmbeddingOptions,
    ) -> anyhow::Result<Vec<f32>> {
        self.enqueue_embedding(input_ids, options)
            .await?
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?
    }

    async fn enqueue_embedding(
        &self,
        input_ids: Vec<TokenId>,
        options: EmbeddingOptions,
    ) -> anyhow::Result<oneshot::Receiver<anyhow::Result<Vec<f32>>>> {
        let (worker, turn) = self
            .workers
            .reserve_stateless_turn()
            .map_err(anyhow::Error::new)?;
        let admission = Arc::clone(&self.generation_capacity)
            .acquire_owned()
            .await
            .map_err(|_| anyhow::anyhow!("engine admission semaphore closed"))?;
        let permit = WorkerPermit::new(admission, turn, &self.execution_metrics);
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.workers
            .sender_for(worker)
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::Embed {
                input_ids,
                options,
                reply,
                permit,
            })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        Ok(rx)
    }

    pub async fn resource_snapshot(&self) -> anyhow::Result<ResourceSnapshot> {
        let mut snapshot = self
            .resource_snapshot
            .lock()
            .expect("resource snapshot mirror lock poisoned")
            .clone()
            .ok_or_else(|| anyhow::anyhow!("resource governor is not available for this model"))?;
        if let Some(accounting) = &self.memory_accounting {
            accounting.refresh_snapshot(&mut snapshot);
        }
        Ok(snapshot)
    }

    pub fn memory_strategy_plan(&self) -> Arc<MemoryStrategyPlan> {
        Arc::clone(&self.memory_strategy_plan)
    }

    pub async fn set_vram_limit(
        &self,
        limit: ResourceLimit,
    ) -> anyhow::Result<Result<ResourceSnapshot, EngineResourceError>> {
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.primary_commands()
            .map_err(anyhow::Error::new)?
            .send(DriverCommand::SetVramLimit { limit, reply })
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))?;
        let mut result = rx
            .await
            .map_err(|_| anyhow::anyhow!("engine driver stopped"))??;
        if let Ok(snapshot) = &mut result
            && let Some(accounting) = &self.memory_accounting
        {
            accounting.refresh_snapshot(snapshot);
        }
        Ok(result)
    }
}

impl EngineDriver {
    /// Count actual independent owners, regardless of decoder row width.
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }
    pub fn model_instance(&self) -> ModelInstanceId {
        self.workers.model_instance()
    }
    pub fn check_primary(&self) -> Result<(), WorkerUnavailable> {
        self.workers.primary_sender().map(drop)
    }
    /// Slots that support serial native state operations.
    pub fn slot_ids(&self) -> impl Iterator<Item = WorkerId> + '_ {
        self.native_slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_ref().map(|_| WorkerId::new(i)))
    }
    pub fn slot_index(&self, worker: WorkerId) -> Option<usize> {
        self.native_slots
            .get(worker.index())?
            .as_ref()
            .map(|_| worker.index())
    }
    #[cfg(feature = "test-support")]
    pub fn test_workers(&self) -> &WorkerPool {
        &self.workers
    }
    #[cfg(feature = "test-support")]
    pub fn test_slots(&self) -> &[Option<Arc<crate::slots::NativeSlot>>] {
        &self.native_slots
    }
}
