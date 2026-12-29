use std::thread;
use std::time::Instant;
use std::{sync::Arc, time::Duration};

use anyhow::Context;
use nxrt_engine::{
    BatchingCapability, EmbeddingOptions, EncodedAudio, EngineGovernorError, FimConfig,
    GenerationControl, GovernorSnapshot, ResourceLimit, SchedulerAdmissionError, ToolCallPolicy,
};
use nxrt_engine::{
    Engine, GenerateOptions, GenerateRequest, GenerateResult, GenerateToken, SessionId, TokenId,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use crate::image_generation::{ImageExecutionRequest, ProducedImage};
use crate::lease::SessionLeaseGuard;
use crate::metrics::GenerationMetrics;
use crate::worker::{
    SessionCloseAccounting, SessionPlacement, SessionPlacementReservation, WorkerId,
    WorkerStatusSnapshot, WorkerTurnGuard, WorkerUnavailable,
};
#[cfg(any(test, feature = "test-support"))]
use crate::worker::{WorkerHandle, WorkerPool};
use crate::world_model::{ProducedWorldOutput, WorldExecutionRequest};
pub use nxrt_engine::GenerationMedia;

use super::*;

/// The wire request's publication mode, carried independently of callbacks.
/// A token callback is also used to collect buffered results and cannot select
/// the transaction or cancellation strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationDelivery {
    Buffered,
    Streaming,
}
impl GenerationDelivery {
    pub fn from_stream(stream: bool) -> Self {
        if stream {
            Self::Streaming
        } else {
            Self::Buffered
        }
    }
}

pub(super) const DRIVER_OUTPUT_BUFFER: usize = 16;
pub(super) const MICROBATCH_MIN_WAIT: Duration = Duration::from_millis(2);
pub(super) const MICROBATCH_MAX_WAIT: Duration = Duration::from_millis(12);
pub(super) const MICROBATCH_SETTLE_WAIT: Duration = Duration::from_millis(1);
pub(super) const MICROBATCH_POLL_WAIT: Duration = Duration::from_micros(250);

pub(crate) enum OwnerEngineWorkerFactory {
    NativeCpu(Box<nxrt_engine::NativeCpuEngineWorkerFactory>),
    Invocation(Box<nxrt_engine::InvocationWorkerFactory>),
    Managed(Box<nxrt_engine::managed::ManagedWorkerFactory>),
    Serial { reason: String },
}
impl OwnerEngineWorkerFactory {
    pub(super) fn build_worker(&self) -> anyhow::Result<Engine> {
        match self {
            Self::NativeCpu(factory) => factory.build_worker(),
            Self::Invocation(factory) => factory.build_worker(),
            Self::Managed(factory) => factory.build_worker(),
            Self::Serial { reason } => {
                anyhow::bail!("this profile admits one owner: {reason}; use --parallel 1")
            }
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PoolBackingReport {
    pub retained_payload_bytes: u64,
    pub startup_readiness_payload_bytes: u64,
    // Addressable Vec payload grants do not establish physical allocator/RSS
    // facts. Opaque channel/Arc/runtime metadata and OS stacks stay unknown.
    pub(super) physical_bytes: Option<u64>,
    pub(super) opaque_runtime_bytes: Option<u64>,
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct WorkerPolicyResolution {
    pub requested: crate::ParallelWorkerCount,
    pub resolved: usize,
    pub reason: String,
    pub backing: Option<PoolBackingReport>,
}
impl WorkerPolicyResolution {
    pub(super) fn resolve(
        requested: crate::ParallelWorkerCount,
        factory: Option<&OwnerEngineWorkerFactory>,
    ) -> anyhow::Result<Self> {
        let (independent_owners, reason) = match factory {
            Some(OwnerEngineWorkerFactory::NativeCpu(_)) => (true,"Native CPU owners load independent engines and charge each allocation to the canonical server quota; no shared KV or shared-weight claim".to_owned()),
            Some(OwnerEngineWorkerFactory::Invocation(_) | OwnerEngineWorkerFactory::Managed(_)) => (true, "Native workflow owners share immutable Host weights and use private sessions under the same memory authority".to_owned()),
            Some(OwnerEngineWorkerFactory::Serial { reason }) => (false,reason.clone()),
            None => (false,"one independently owned executor was explicitly requested".to_owned()),
        };
        let resolved = match requested {
            crate::ParallelWorkerCount::Auto => {
                if independent_owners {
                    requested.get()
                } else {
                    1
                }
            }
            crate::ParallelWorkerCount::Fixed(count) => {
                anyhow::ensure!(
                    count.get() == 1 || independent_owners,
                    "--parallel {} requires independent owner capability that this profile does not declare: {reason}; use --parallel 1",
                    count.get()
                );
                count.get()
            }
        };
        Ok(Self {
            requested,
            resolved,
            reason,
            backing: None,
        })
    }
}

/// The serialized workflow, as an operator-facing summary.
#[derive(Debug, Clone, Copy)]
pub struct WorkflowFacts {
    pub components: usize,
    pub graph_components: usize,
    pub declares_generation_loop: bool,
}

#[derive(Debug, Clone)]
pub struct WorkerRuntimeStatus {
    pub parallel_policy: WorkerPolicyResolution,
    pub worker: WorkerStatusSnapshot,
    pub kv: nxrt_engine::KvTelemetrySnapshot,
}

/// Server-facing summary of an engine's batching capability, combining the
/// engine's structural [`BatchingCapability`] with the operator's requested
/// `--max-batch` and the width that actually took effect.
#[derive(Debug, Clone)]
pub struct BatchingReport {
    /// Whether the decode path can advance more than one sequence per step.
    pub supported: bool,
    /// The `--max-batch` width the operator asked for (or the default).
    pub requested_max_batch: usize,
    /// The width that actually takes effect after clamping to what the decode
    /// path can honor.
    pub effective_max_batch: usize,
    /// Operator-facing reason string naming the backend / decode path.
    pub reason: String,
}

impl BatchingReport {
    pub(super) fn from_capability(capability: &BatchingCapability, requested: usize) -> Self {
        Self {
            supported: capability.supports_batching(),
            requested_max_batch: requested,
            effective_max_batch: capability.effective_max_batch(requested),
            reason: capability.reason().to_string(),
        }
    }

    /// A placeholder report for registry test doubles that drive no engine.
    #[cfg(any(test, feature = "test-support"))]
    pub fn single_sequence_stub() -> Self {
        Self {
            supported: false,
            requested_max_batch: 1,
            effective_max_batch: 1,
            reason: "test stub handle: no engine, single-sequence".to_string(),
        }
    }
}

/// Receiver lifetime cancels provisional prompt work through its control probe.
pub struct SubmittedPrefill {
    pub worker: WorkerId,
    pub admission: oneshot::Receiver<Result<(), DriverFailure>>,
    pub progress: DriverEventReceiver,
    pub result: oneshot::Receiver<Result<nxrt_engine::PrefillResult, DriverFailure>>,
}

#[derive(Debug, Clone)]
pub enum SpeculativeControlOp {
    Status,
    Switch(nxrt_engine::SpeculativeMode),
    Attach {
        kind: nxrt_engine::SpeculativeSidecarKind,
        path: std::path::PathBuf,
        activate: Option<nxrt_engine::SpeculativeMode>,
    },
    Detach {
        kind: nxrt_engine::SpeculativeSidecarKind,
    },
}

/// The worker publishes a new observation before releasing the turn lease.
/// Use it only with the matching Finished result. Dropping this handle
/// never cancels execution or pins any conversation data.
#[derive(Clone)]
pub struct TurnReceipt(Arc<ObservedTurn>);

struct ObservedTurn {
    expected: Option<nxrt_engine::SessionVersion>,
    committed: std::sync::OnceLock<CommittedTurn>,
}

/// One observation of the same owner, before its next turn or retirement.
struct CommittedTurn {
    version: Option<nxrt_engine::SessionVersion>,
    tokens: Result<usize, String>,
}

impl TurnReceipt {
    pub(super) fn new(expected: Option<nxrt_engine::SessionVersion>) -> Self {
        Self(Arc::new(ObservedTurn {
            expected,
            committed: Default::default(),
        }))
    }

    pub(super) fn expected(&self) -> Option<&nxrt_engine::SessionVersion> {
        self.0.expected.as_ref()
    }

    pub(super) fn record(&self, engine: &nxrt_engine::Engine, id: nxrt_engine::SessionId) {
        // Observation failure cannot undo a successful turn. Never substitute
        // the base version or look up a later owner's position.
        let _ = self.0.committed.set(CommittedTurn {
            version: engine.session_version(id).ok(),
            tokens: engine.session_token_count(id).map_err(|e| format!("{e:#}")),
        });
    }

    /// None before completion or when no reusable version was captured.
    /// Reconcile with the current owner before sending another delta.
    pub fn committed_version(&self) -> Option<nxrt_engine::SessionVersion> {
        self.0.committed.get()?.version.clone()
    }

    /// Logical position of this turn. Read only with its Finished event.
    pub fn committed_token_count(&self) -> anyhow::Result<usize> {
        let observation = self.0.committed.get().ok_or_else(|| anyhow::anyhow!(
            "no committed session count available. Wait for this turn's Finished event or reconcile the session after failure"
        ))?;
        observation.tokens.as_ref().copied().map_err(|cause| anyhow::anyhow!(
            "session token count unavailable after commit: {cause}. Reconcile the session before retrying"
        ))
    }
}

/// The lease is the sole authority for routing and session identity.
pub struct GenerationSession {
    pub(super) lease: SessionLeaseGuard,
    pub(super) receipt: Option<TurnReceipt>,
}

/// Publication intent for a private, restored session.
pub enum SessionImport {
    Move,
    Resume(crate::session::PendingBinding),
    Fork(crate::session::PendingBinding),
}

/// A detached owner must retire even after disconnect. A caller asking
/// to discard an observed turn has no such authority until validation.
pub enum CloseTarget {
    Detached(SessionRetirement),
    AtVersion {
        source: SessionLeaseGuard,
        registry: SessionRegistry,
        client_id: String,
        expected: nxrt_engine::SessionVersion,
    },
}

/// The source remains alive through the final decision. A saved cut owns
/// no lease and never requires a lookup by a potentially recycled name.
pub enum ForkSource {
    Live(SessionLeaseGuard, SessionForkBoundary),
    Pinned(super::LocalSessionPin),
}

impl ForkSource {
    pub(super) fn binding(&self) -> &crate::lease::ModelSessionPlacement {
        match self {
            Self::Live(lease, _) => lease.binding(),
            Self::Pinned(pin) => pin.binding(),
        }
    }
}

// A queued request must not retain a potentially large checkpoint or
// prevent a live turn, park or resume while waiting for the target.
pub struct RestoreProbe {
    pub(super) point: std::sync::Weak<SavedSession>,
    pub(super) instance: ModelInstanceId,
}

pub enum DriverCommand {
    Shutdown,
    SpeculativeControl {
        operation: SpeculativeControlOp,
        response: oneshot::Sender<anyhow::Result<nxrt_engine::SpeculativePoolStatus>>,
    },
    Realtime(crate::realtime::RealtimeCommand),
    Slot {
        operation: crate::slots::SlotOperation,
        response: oneshot::Sender<anyhow::Result<serde_json::Value>>,
        _permit: OwnedSemaphorePermit,
    },
    CreateSession {
        scope: Option<nxrt_engine::PrefixCacheScope>,
        reservation: SessionPlacementReservation,
        acknowledgement: std::sync::mpsc::Receiver<()>,
        response: tokio::sync::oneshot::Sender<anyhow::Result<SessionId>>,
    },
    ForkSession {
        source: ForkSource,
        reservation: SessionPlacementReservation,
        child: crate::session::PendingBinding,
        response: oneshot::Sender<anyhow::Result<SessionPublication>>,
    },
    PinSession {
        source: SessionLeaseGuard,
        expected: nxrt_engine::SessionVersion,
        response: oneshot::Sender<anyhow::Result<super::LocalSessionPin>>,
    },
    ApplyPin {
        target: SessionLeaseGuard,
        expected: nxrt_engine::SessionVersion,
        pin: super::LocalSessionPin,
        action: super::pins::PinAction,
        response: oneshot::Sender<anyhow::Result<nxrt_engine::SessionVersion>>,
    },
    PromoteSession {
        parent: SessionLeaseGuard,
        expected_parent: nxrt_engine::SessionVersion,
        path: super::pins::LeasedPath,
        child: SessionLeaseGuard,
        selected: nxrt_engine::SessionVersion,
        response: oneshot::Sender<anyhow::Result<nxrt_engine::SessionVersion>>,
    },
    CloseSession {
        target: CloseTarget,
        accounting: SessionCloseAccounting,
        response: tokio::sync::oneshot::Sender<anyhow::Result<()>>,
    },
    ExportSession {
        source: SessionLeaseGuard,
        expected: Option<nxrt_engine::SessionVersion>,
        registry: crate::session::SessionRegistry,
        client_id: String,
        limits: super::SessionTransferLimits,
        response: oneshot::Sender<anyhow::Result<(SessionLeaseGuard, super::SessionRecoveryPoint)>>,
    },
    MeasureSlotRetention {
        query: std::sync::Weak<super::pins::RetentionQuery>,
        response: oneshot::Sender<anyhow::Result<StateStorageRetention>>,
    },
    EstimateCheckpointRestore {
        probe: RestoreProbe,
        response: oneshot::Sender<anyhow::Result<SlotRestoreEstimate>>,
    },
    ImportSession {
        action: SessionImport,
        source: SessionLeaseGuard,
        point: super::SessionRecoveryPoint,
        reservation: SessionPlacementReservation,
        response: oneshot::Sender<anyhow::Result<(SessionLeaseGuard, SessionPublication)>>,
    },
    SessionVersion {
        session_id: SessionId,
        response: oneshot::Sender<anyhow::Result<nxrt_engine::SessionVersion>>,
    },
    SessionTokenCount {
        session_id: SessionId,
        response: tokio::sync::oneshot::Sender<anyhow::Result<usize>>,
    },
    /// Tokens this session will put in front of the next turn's prompt.
    SessionPrefillCarry {
        session_id: SessionId,
        response: tokio::sync::oneshot::Sender<anyhow::Result<nxrt_engine::SessionPrefillCarry>>,
    },
    /// Generate, from whatever the request carried.
    ///
    /// One command, because there is one runtime beneath it. A session id is
    /// the conversation this request continues; `input` is the application
    /// tensors it arrived with (an image, an audio window). Either may be
    /// absent, and neither says anything about what kind of package is loaded —
    /// which is the point: a route no longer has to know.
    Generate(Box<PendingGeneration>),
    StreamSpeech {
        request: Box<GenerateRequest>,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
        authority: nxrt_engine::pipeline::StreamingGenerationControl,
        admission: oneshot::Sender<Result<nxrt_engine::pipeline::AudioStreamFormat, DriverFailure>>,
        events: mpsc::Sender<SpeechEvent>,
        permit: WorkerPermit,
    },
    SynthesizeSpeech {
        request: Box<GenerateRequest>,
        audio_output: String,
        format: nxrt_engine::AudioOutputFormat,
        reply: oneshot::Sender<anyhow::Result<EncodedAudio>>,
        permit: WorkerPermit,
    },
    GenerateImage {
        request: Box<ImageExecutionRequest>,
        reply: oneshot::Sender<anyhow::Result<ProducedImage>>,
        permit: WorkerPermit,
        track_metrics: bool,
    },
    RunWorldWorkflow {
        request: Box<WorldExecutionRequest>,
        reply: oneshot::Sender<anyhow::Result<ProducedWorldOutput>>,
        permit: WorkerPermit,
    },
    GenerateFim {
        tokens: Vec<u32>,
        fim_config: FimConfig,
        options: Box<GenerateOptions>,
        delivery_mode: GenerationDelivery,
        admission: oneshot::Sender<Result<(), DriverFailure>>,
        events: DriverEventSender,
        permit: WorkerPermit,
    },
    Prefill {
        request: nxrt_engine::PrefillRequest,
        admission: oneshot::Sender<Result<(), DriverFailure>>,
        control: GenerationControl,
        reply: oneshot::Sender<Result<nxrt_engine::PrefillResult, DriverFailure>>,
        permit: WorkerPermit,
    },
    Transcribe {
        request: Box<nxrt_engine::transcription::PreparedTranscription>,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::transcription::TranscriptionResult>>,
        permit: WorkerPermit,
    },
    Decide {
        request: Box<nxrt_engine::decision::PreparedDecision>,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::decision::DecisionResult>>,
        permit: WorkerPermit,
    },
    DecideBatch {
        request: Box<nxrt_engine::decision::DecisionBatchRequest>,
        control: GenerationControl,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::decision::DecisionBatchResult>>,
        permit: WorkerPermit,
    },
    ScorePair {
        pair: Box<nxrt_engine::ranking::PreparedRerankingPair>,
        reply: oneshot::Sender<anyhow::Result<nxrt_engine::ranking::RerankingScore>>,
        permit: WorkerPermit,
    },
    Embed {
        input_ids: Vec<TokenId>,
        options: EmbeddingOptions,
        reply: tokio::sync::oneshot::Sender<anyhow::Result<Vec<f32>>>,
        permit: WorkerPermit,
    },
    #[cfg(any(test, feature = "test-support"))]
    ResourceSnapshot(tokio::sync::oneshot::Sender<anyhow::Result<GovernorSnapshot>>),
    #[cfg(any(test, feature = "test-support"))]
    MemoryPlanHoldings(
        tokio::sync::oneshot::Sender<Vec<(&'static str, nxrt_memory_api::Tier, u64)>>,
    ),
    SetVramLimit {
        limit: ResourceLimit,
        reply: tokio::sync::oneshot::Sender<
            anyhow::Result<Result<GovernorSnapshot, EngineGovernorError>>,
        >,
    },
    #[cfg(any(test, feature = "test-support"))]
    BarrierGenerate {
        session_id: SessionId,
        barrier: Arc<std::sync::Barrier>,
        request: Box<GenerateRequest>,
        response: std::sync::mpsc::SyncSender<anyhow::Result<GenerateResult>>,
    },
    #[cfg(any(test, feature = "test-support"))]
    Block {
        entered: std::sync::mpsc::SyncSender<()>,
        release: std::sync::mpsc::Receiver<()>,
    },
    #[cfg(any(test, feature = "test-support"))]
    Panic,
}

#[derive(Debug)]
pub enum DriverEvent {
    PromptProgress(nxrt_engine::pipeline::PromptProgress),
    Token(GenerateToken),
    WorkflowPublications(Vec<serde_json::Value>),
    Finished(GenerateResult),
    Error(DriverFailure),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverFailureKind {
    Internal,
    InvalidRequest,
    SessionConflict,
    MemoryOverload,
    WorkerUnavailable,
    /// The caller asked the loaded package for something it cannot serve as
    /// asked. Carried as the engine's own type so a status code never depends
    /// on the wording of a message.
    PackageExecution(nxrt_engine::PackageExecutionError),
}

#[derive(Debug, Clone)]
pub struct DriverFailure {
    pub message: String,
    pub kind: DriverFailureKind,
}

/// Queue item and route-visible frame are distinct: one slot owns an entire
/// committed block, while the receiver retains its funding during SSE framing.
// Keep frames inline in the bounded queue to avoid an extra allocation per token.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum QueuedDriverEvent {
    Frame(DriverEvent),
    Batch(nxrt_engine::CommittedTokenBatch),
}
impl From<DriverEvent> for QueuedDriverEvent {
    fn from(frame: DriverEvent) -> Self {
        Self::Frame(frame)
    }
}
#[derive(Clone)]
pub struct DriverEventSender(pub(super) mpsc::Sender<QueuedDriverEvent>);
impl DriverEventSender {
    pub fn try_send(
        &self,
        event: impl Into<QueuedDriverEvent>,
    ) -> Result<(), mpsc::error::TrySendError<Box<QueuedDriverEvent>>> {
        // Keep the entire failed queue owner available for retry without a
        // large Result stack slot; boxing does not unwrap or release its grant.
        self.0.try_send(event.into()).map_err(|error| match error {
            mpsc::error::TrySendError::Full(event) => {
                mpsc::error::TrySendError::Full(Box::new(event))
            }
            mpsc::error::TrySendError::Closed(event) => {
                mpsc::error::TrySendError::Closed(Box::new(event))
            }
        })
    }
    #[cfg(any(test, feature = "test-support"))]
    pub async fn send(
        &self,
        event: DriverEvent,
    ) -> Result<(), mpsc::error::SendError<Box<QueuedDriverEvent>>> {
        self.0
            .send(event.into())
            .await
            .map_err(|error| mpsc::error::SendError(Box::new(error.0)))
    }
    pub fn is_closed(&self) -> bool {
        self.0.is_closed()
    }
    #[cfg(any(test, feature = "test-support"))]
    pub async fn closed(&self) {
        self.0.closed().await;
    }
}
pub struct DriverEventReceiver {
    pub(super) receiver: mpsc::Receiver<QueuedDriverEvent>,
    pub(super) pending: Option<nxrt_engine::CommittedTokenEvents>,
}
impl DriverEventReceiver {
    pub(super) fn pending_token(&mut self) -> Option<DriverEvent> {
        let token = self.pending.as_mut().and_then(Iterator::next);
        if token.is_none() {
            self.pending = None;
        }
        token.map(DriverEvent::Token)
    }
    pub async fn recv(&mut self) -> Option<DriverEvent> {
        loop {
            if let Some(token) = self.pending_token() {
                return Some(token);
            }
            match self.receiver.recv().await? {
                QueuedDriverEvent::Frame(frame) => return Some(frame),
                QueuedDriverEvent::Batch(batch) => self.pending = Some(batch.into_iter()),
            }
        }
    }
    pub fn blocking_recv(&mut self) -> Option<DriverEvent> {
        loop {
            if let Some(token) = self.pending_token() {
                return Some(token);
            }
            match self.receiver.blocking_recv()? {
                QueuedDriverEvent::Frame(frame) => return Some(frame),
                QueuedDriverEvent::Batch(batch) => self.pending = Some(batch.into_iter()),
            }
        }
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn try_recv(&mut self) -> Result<DriverEvent, mpsc::error::TryRecvError> {
        loop {
            if let Some(token) = self.pending_token() {
                return Ok(token);
            }
            match self.receiver.try_recv()? {
                QueuedDriverEvent::Frame(frame) => return Ok(frame),
                QueuedDriverEvent::Batch(batch) => self.pending = Some(batch.into_iter()),
            }
        }
    }
}
pub fn driver_event_channel(capacity: usize) -> (DriverEventSender, DriverEventReceiver) {
    let (sender, receiver) = mpsc::channel(capacity);
    (
        DriverEventSender(sender),
        DriverEventReceiver {
            receiver,
            pending: None,
        },
    )
}

pub(super) struct NativeBatchSink {
    pub(super) events: DriverEventSender,
    pub(super) metrics: std::sync::Arc<std::sync::Mutex<GenerationMetrics>>,
}
pub(super) struct NativeBatchPermit {
    pub(super) permit: mpsc::OwnedPermit<QueuedDriverEvent>,
    pub(super) metrics: std::sync::Arc<std::sync::Mutex<GenerationMetrics>>,
}
impl nxrt_engine::TokenBatchPermit for NativeBatchPermit {
    fn publish(self: Box<Self>, batch: nxrt_engine::CommittedTokenBatch) {
        if !batch.is_empty() {
            self.metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .token();
        }
        self.permit.send(QueuedDriverEvent::Batch(batch));
    }
}
impl nxrt_engine::TokenBatchSink for NativeBatchSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn nxrt_engine::TokenBatchPermit>> {
        let deadline = Instant::now() + DELIVERY_GRACE;
        loop {
            match self.events.0.clone().try_reserve_owned() {
                Ok(permit) => {
                    return Ok(Box::new(NativeBatchPermit {
                        permit,
                        metrics: self.metrics.clone(),
                    }));
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(DriverDeliveryError::Disconnected.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) if Instant::now() >= deadline => {
                    return Err(DriverDeliveryError::Stalled.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) => thread::sleep(DELIVERY_RETRY_INTERVAL),
            }
        }
    }
}

pub enum SpeechEvent {
    Batch(nxrt_engine::pipeline::CommittedPcmBatch),
    Error(DriverFailure),
    Finished,
}

/// Owns cancellation and the driver until the raw response body is dropped.
/// One pending batch iterator may coexist with the bounded channel.
pub struct DriverSpeechStream {
    pub(super) receiver: mpsc::Receiver<SpeechEvent>,
    pub(super) pending:
        Option<<nxrt_engine::pipeline::CommittedPcmBatch as IntoIterator>::IntoIter>,
    pub(super) admission:
        Option<oneshot::Receiver<Result<nxrt_engine::pipeline::AudioStreamFormat, DriverFailure>>>,
    pub(super) authority: nxrt_engine::pipeline::StreamingGenerationControl,
    pub(super) _driver: EngineDriver,
    pub(super) enqueue_pending: bool,
}
impl Drop for DriverSpeechStream {
    fn drop(&mut self) {
        self.authority.cancel();
        if self.enqueue_pending {
            crate::metrics::generation_queue_cancelled();
        }
    }
}
impl DriverSpeechStream {
    pub async fn admitted(
        &mut self,
    ) -> Result<nxrt_engine::pipeline::AudioStreamFormat, GenerateSubmitError> {
        self.admission
            .take()
            .ok_or_else(|| {
                GenerateSubmitError::Failed(DriverFailure::internal(
                    "speech admission already consumed",
                ))
            })?
            .await
            .map_err(|_| GenerateSubmitError::DriverStopped)?
            .map_err(GenerateSubmitError::Failed)
    }
    pub async fn next_audio(&mut self) -> Result<Option<EncodedAudio>, DriverFailure> {
        loop {
            if let Some(pending) = &mut self.pending {
                for audio in pending.by_ref() {
                    if !audio.bytes.is_empty() {
                        return Ok(Some(audio));
                    }
                }
                self.pending = None;
            }
            match self.receiver.recv().await {
                Some(SpeechEvent::Batch(batch)) => self.pending = Some(batch.into_iter()),
                Some(SpeechEvent::Error(error)) => return Err(error),
                Some(SpeechEvent::Finished) => return Ok(None),
                None => {
                    return Err(DriverFailure::internal(
                        "speech worker closed before reporting completion",
                    ));
                }
            }
        }
    }
}
pub(super) struct NativePcmSink {
    pub(super) events: mpsc::Sender<SpeechEvent>,
}
pub(super) struct NativePcmPermit {
    pub(super) permit: mpsc::OwnedPermit<SpeechEvent>,
}
impl nxrt_engine::pipeline::PcmBatchPermit for NativePcmPermit {
    fn publish(self: Box<Self>, batch: nxrt_engine::pipeline::CommittedPcmBatch) {
        self.permit.send(SpeechEvent::Batch(batch));
    }
}
impl nxrt_engine::pipeline::PcmBatchSink for NativePcmSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn nxrt_engine::pipeline::PcmBatchPermit>> {
        let deadline = Instant::now() + DELIVERY_GRACE;
        loop {
            match self.events.clone().try_reserve_owned() {
                Ok(permit) => return Ok(Box::new(NativePcmPermit { permit })),
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(DriverDeliveryError::Disconnected.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) if Instant::now() >= deadline => {
                    return Err(DriverDeliveryError::Stalled.into());
                }
                Err(mpsc::error::TrySendError::Full(_)) => thread::sleep(DELIVERY_RETRY_INTERVAL),
            }
        }
    }
}
pub(super) fn deliver_speech_event(events: &mpsc::Sender<SpeechEvent>, mut event: SpeechEvent) {
    let deadline = Instant::now() + DELIVERY_GRACE;
    loop {
        match events.try_send(event) {
            Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => return,
            Err(mpsc::error::TrySendError::Full(_)) if Instant::now() >= deadline => return,
            Err(mpsc::error::TrySendError::Full(returned)) => {
                event = returned;
                thread::sleep(DELIVERY_RETRY_INTERVAL);
            }
        }
    }
}

/// Exact destination observed by the worker before making the binding
/// visible. The stamp identifies the published turn even when another
/// request commits before the caller receives the reply. It holds no lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionPublication {
    placement: SessionPlacement,
    version: nxrt_engine::SessionVersion,
}

impl SessionPublication {
    pub(super) fn new(
        worker: WorkerId,
        instance: crate::worker::ModelInstanceId,
        version: nxrt_engine::SessionVersion,
    ) -> Self {
        Self {
            placement: SessionPlacement::new(worker, version.session_id(), instance),
            version,
        }
    }

    pub fn placement(&self) -> SessionPlacement {
        self.placement
    }

    /// Use this stamp to guard the next write. A later lookup by name
    /// may already describe another turn.
    pub fn version(&self) -> &nxrt_engine::SessionVersion {
        &self.version
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SessionMigrationError {
    #[error("session transfer refused before publication, no placement change was made: {0:#}")]
    Refused(#[source] anyhow::Error),
    #[error(
        "destination {destination:?} is committed but source {source_placement:?} retirement failed; use the destination and do not retry migration: {error:#}"
    )]
    RetirementFailed {
        destination: Box<SessionPublication>,
        source_placement: SessionPlacement,
        #[source]
        error: anyhow::Error,
    },
    #[error(
        "checkpoint is parked but source {source_placement:?} close failed. Check the worker and resume the point on a healthy worker: {error:#}"
    )]
    ParkedRetirementFailed {
        source_placement: SessionPlacement,
        #[source]
        error: anyhow::Error,
    },
    #[error(
        "session transfer publication could not be confirmed, inspect placement before retrying: {0:#}"
    )]
    Uncertain(#[source] anyhow::Error),
}

pub(super) fn migration_ack<T>(
    result: Result<anyhow::Result<T>, oneshot::error::RecvError>,
) -> Result<T, SessionMigrationError> {
    result
        .context("destination worker did not acknowledge publication")
        .map_err(SessionMigrationError::Uncertain)?
        .map_err(SessionMigrationError::Refused)
}

pub struct DriverGeneration {
    pub worker: WorkerId,
    pub admission: oneshot::Receiver<Result<(), DriverFailure>>,
    pub events: DriverEventReceiver,
}

pub(super) struct PendingSessionCreation {
    pub(super) worker: WorkerId,
    pub(super) acknowledgement: std::sync::mpsc::SyncSender<()>,
    pub(super) response: oneshot::Receiver<anyhow::Result<SessionId>>,
}

impl std::fmt::Display for DriverFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for DriverFailure {}

impl DriverFailure {
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: DriverFailureKind::Internal,
        }
    }

    pub fn from_engine_error(error: &anyhow::Error) -> Self {
        if error.is::<nxrt_engine::SessionVersionConflict>() {
            return Self {
                message: error.to_string(),
                kind: DriverFailureKind::SessionConflict,
            };
        }
        if error
            .chain()
            .any(|cause| cause.is::<crate::shutdown::ServerStopping>())
        {
            return Self {
                message: error.to_string(),
                kind: DriverFailureKind::WorkerUnavailable,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<nxrt_preprocess::image::InvalidEncodedImage>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error.chain().any(|source| {
            source.is::<nxrt_engine::multimodal::windowed_image::WindowedImageKvLimitExceeded>()
                || source.is::<nxrt_engine::multimodal::windowed_audio::InvalidWindowedAudio>()
                || source.is::<nxrt_engine::multimodal::projected_media::InvalidMediaInput>()
        }) {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<nxrt_engine::ProcessorConfigurationError>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error
            .chain()
            .any(|source| source.is::<nxrt_engine::ContextLimitError>())
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(prefix) = error
            .chain()
            .find_map(|source| source.downcast_ref::<nxrt_engine::ConstraintPrefixError>())
        {
            return Self {
                message: prefix.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if error.is::<nxrt_engine::decision::DecisionPreparationError>()
            || error.is::<nxrt_engine::InvalidNativeSessionPrompt>()
        {
            return Self {
                message: format!("{error:#}"),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(limit) = error.chain().find_map(|source| {
            source.downcast_ref::<nxrt_engine::decision::DecisionInputLimitError>()
        }) {
            return Self {
                message: limit.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        if let Some(limit) = error.chain().find_map(|source| {
            source.downcast_ref::<nxrt_engine::transcription::TranscriptionLimitError>()
        }) {
            return Self {
                message: limit.to_string(),
                kind: DriverFailureKind::InvalidRequest,
            };
        }
        let memory_overload = nxrt_engine::decoded_text_resource_limit(error)
            || error.chain().any(|source| {
                matches!(
                    source.downcast_ref::<SchedulerAdmissionError>(),
                    Some(SchedulerAdmissionError::ByteBudget { .. })
                ) || matches!(
                    source.downcast_ref::<nxrt_memory_api::MemoryError>(),
                    Some(
                        nxrt_memory_api::MemoryError::TierExhausted { .. }
                            | nxrt_memory_api::MemoryError::CapacityUnavailable { .. },
                    )
                )
            });
        let capability = nxrt_engine::package_execution_error(error);
        Self {
            // Anyhow's Display shows only the outermost context, which for a
            // decode failure is the generic "forward pass failed" wrapper. The
            // alternate form keeps the whole chain, and this message is the
            // only thing the client ever sees.
            message: match &capability {
                // A capability refusal already says exactly what happened; the
                // chain would add the interpreter frames it happened in, which
                // are not the caller's business.
                Some(capability) => capability.to_string(),
                None => format!("{error:#}"),
            },
            kind: match (capability, memory_overload) {
                (Some(capability), _) => DriverFailureKind::PackageExecution(capability),
                (None, true) => DriverFailureKind::MemoryOverload,
                (None, false) => DriverFailureKind::Internal,
            },
        }
    }

    fn from_worker_unavailable(error: WorkerUnavailable) -> Self {
        Self {
            message: error.to_string(),
            kind: DriverFailureKind::WorkerUnavailable,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum GenerateSubmitError {
    #[error("generation queue is full, retry when a request finishes")]
    Overloaded,
    #[error("generation driver stopped, reload the model before retrying")]
    DriverStopped,
    #[error(transparent)]
    Failed(#[from] DriverFailure),
}

pub(super) fn generate_submit_worker_error(error: WorkerUnavailable) -> GenerateSubmitError {
    match error {
        WorkerUnavailable::Busy(_) => GenerateSubmitError::Overloaded,
        WorkerUnavailable::Failed(_) | WorkerUnavailable::ForeignInstance { .. } => {
            GenerateSubmitError::Failed(DriverFailure::from_worker_unavailable(error))
        }
        WorkerUnavailable::Unknown { .. } | WorkerUnavailable::Stopped(_) => {
            GenerateSubmitError::DriverStopped
        }
    }
}

pub(super) struct DriverRoute {
    pub(super) admission: Option<oneshot::Sender<Result<(), DriverFailure>>>,
    pub(super) events: DriverEventSender,
    pub(super) _permit: WorkerPermit,
    pub(super) metrics: GenerationMetrics,
}

/// A leased conversation always uses its registered scope. Only a
/// standalone request may bring a host-assigned partition of its own.
pub enum GenerationTarget {
    Request(Option<nxrt_engine::PrefixCacheScope>),
    Session(GenerationSession),
}

impl GenerationTarget {
    pub(super) fn session(&self) -> Option<&GenerationSession> {
        match self {
            Self::Session(session) => Some(session),
            Self::Request(_) => None,
        }
    }
}

pub struct PendingGeneration {
    pub target: GenerationTarget,
    pub input: Option<GenerationMedia>,
    pub request: GenerateRequest,
    pub tool_call_policy: ToolCallPolicy,
    pub delivery_mode: GenerationDelivery,
    pub admission: oneshot::Sender<Result<(), DriverFailure>>,
    pub events: DriverEventSender,
    pub permit: WorkerPermit,
}

impl PendingGeneration {
    pub(super) fn batchable(&self) -> bool {
        matches!(self.target, GenerationTarget::Request(_))
            && self.input.is_none()
            && !self.tool_call_policy.observes_output()
    }
}

pub struct WorkerPermit {
    pub(super) _admission: OwnedSemaphorePermit,
    pub(super) _turn: WorkerTurnGuard,
    pub(super) execution_request: nxrt_engine::execution_metrics::ExecutionRequest,
}

impl WorkerPermit {
    pub(super) fn new(
        admission: OwnedSemaphorePermit,
        turn: WorkerTurnGuard,
        metrics: &Arc<nxrt_engine::execution_metrics::ExecutionMetrics>,
    ) -> Self {
        Self {
            _admission: admission,
            _turn: turn,
            execution_request: metrics.queued(),
        }
    }

    pub(super) fn start(&mut self) {
        if let Err(error) = self.execution_request.start() {
            tracing::error!(%error, "execution metrics coverage unavailable");
        }
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn untracked(admission: OwnedSemaphorePermit) -> Self {
        let (commands, _rx) = mpsc::channel(1);
        let pool = WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands));
        Self::new(
            admission,
            pool.reserve_turn(WorkerId::PRIMARY)
                .expect("detached test worker is reachable"),
            &Arc::new(Default::default()),
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct MicrobatchAdmission<'a> {
    pub(super) stopping: &'a std::sync::atomic::AtomicBool,
    pub(super) max_queue_depth: usize,
    pub(super) generation_capacity: &'a Semaphore,
    pub(super) worker_count: usize,
}
