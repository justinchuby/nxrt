#![deny(unfulfilled_lint_expectations)]
//! Generation engine.
//!
//! The core orchestrator that ties together:
//! - Native sessions (model execution)
//! - KV cache manager (memory)
//! - Scheduler (batching)
//! - Logit processors (sampling)
//! - Speculative decoding (acceleration)

mod context_limit;
pub use context_limit::ContextLimitError;
pub(crate) mod batched;
pub mod byte_grammar;
mod byte_stream;
pub mod config;
pub use nxrt_loader::OnnxLoadLimits;
mod startup_lora;
pub use startup_lora::StartupLoraAdapter;
pub(crate) mod connector_bridge;
pub mod decision;
pub(crate) mod decode;
pub(crate) mod decode_loop;
mod decoded_text_control;
pub use decoded_text_control::{TextResources, decoded_text_resource_limit};
pub mod embedding;
pub mod engine;
pub use engine::{
    GgufImportPolicy, ImageInputContract, ImportedKvStorage, KvStoragePlan, PreparedModel,
};
pub use nxrt_ir::packed_arithmetic::ArithmeticPreference;
mod model_load_control;
pub use model_load_control::{ModelLoadCancelled, ModelLoadControl, ModelLoadPhase};
pub mod application;
pub mod fim;
pub mod gbnf;
pub mod indentation;
mod json_prefix;
mod keyed_weights;
#[cfg(test)]
mod keyed_weights_tests;
pub(crate) mod kv_bridge;
pub(crate) mod kv_sizing;
pub mod logits;
pub mod logits_batch;
pub mod multimodal;
pub mod processor_memory;
pub mod processor_workspace;
pub mod reasoning_spans;
mod state_identity;
pub use logits::PreparedProcessorChain;
mod canonical_decode_bound;
#[cfg(test)]
mod channel_delivery_tests;
pub use canonical_decode_bound::TokenTextFragments;
mod generation_probabilities;
pub use generation_probabilities::GenerationLogprobs;
mod channel_xml;
mod generation_payload;
mod response_channels;
pub use response_channels::{ChannelTextFragments, ResponseChannels};
mod native_file_publication;

mod processor_history;
mod publication_decoder;
mod text_publication;
pub use generation_payload::{
    OwnedBytes, OwnedBytesBuilder, PreparedBytesAppend, PreparedTextAppend, PreparedTokenAppend,
    TokenIds, TokenIdsBuilder, TokenIdsIntoIter, Utf8Text, Utf8TextBuilder,
};
pub use logits_batch::{LogitsBatch, LogitsRow};
pub use processor_memory::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorElement,
    ProcessorExternalAdmission,
};
pub use processor_workspace::ProcessorWorkspace;
pub mod managed;
mod memory_authority;
mod resources;
pub use resources::{ResourceBinding, ResourceManager};
mod model_f32_weights;
pub mod native_decode;
pub mod native_decode_device;
mod native_model_source;
pub(crate) mod native_speculative;
mod packaged_context;
pub use packaged_context::{EpContextApproval, StagePreparation};
pub mod pipeline;
pub use pipeline::{SessionStateFileSummary, WorkflowStateFileLimits};
mod session_revision;
pub use session_revision::SessionRevision;
pub mod pipeline_cache;
pub(crate) mod platform_capacity;
mod prediction_limit;
pub(crate) mod processors;
pub mod ranking;
pub mod realtime;
pub mod reasoning;
mod response_constraint;
pub mod response_template;
pub mod runtime_trace;
pub mod sampling;
#[cfg(test)]
pub(crate) mod session;
pub mod speculative;
mod task_inputs;
pub mod text_execution;
mod text_projection;
pub mod tokenization;
mod tool_catalog;
pub mod transcription;

pub use engine::{
    InvalidNativeSessionPrompt, ManagedSessionOffer, NativeSessionCheckpoint, NativeSessionLimit,
    NativeSessionSnapshot, NativeSessionVersion, NativeSlotState, NativeStateFileReadError,
    NativeStateFileSummary, SessionCheckpoint, SessionFileOptions, SessionRetirementFailure,
    SessionTransfer, SessionTransferLimits, SessionTransferStorage, SessionVersion,
    SessionVersionConflict, WorkflowSessionVersion,
};
pub use native_decode::NativeStateFileLimits;

pub use config::{
    BackendConfig, DecoderAdmissionPolicy, NativeStateFilePolicy, ProcessorAdmissionRequirement,
    ProcessorConfigurationError,
};
pub use nxrt_scheduler::policy::{AdmissionExpired, AdmissionOptions};
pub use nxrt_scheduler::{Priority, SchedulerAdmissionError};

pub use batched::{
    BatchOccupancy, BatchingCapability, ContinuousBatchAdmission, ContinuousBatchDiagnostic,
    ContinuousBatchEvent, ContinuousBatchHandle, ContinuousBatchManager,
    ContinuousBatchRowDiagnostic,
};
pub use config::{
    LoadedSidecarInfo, SpeculativePoolConfig, SpeculativePoolStatus, SpeculativeSidecarKind,
    SpeculativeStrategyStats,
};
pub use connector_bridge::{ConnectorLookupOutcome, ConnectorStats};
pub use embedding::{EmbeddingOptions, EmbeddingPooling};
pub use engine::graph_port_contracts;
pub use engine::{
    AdaptivePConfig, DecisionSource, DevicePolicy, DevicePolicyParseError, DryConfig,
    DynamicTemperatureConfig, Eagle3Config, Engine, EngineConfig, EngineConfigError,
    EngineDecodeBackend, EngineResourceError, EngineResources, FinishReason, GenerateConstraint,
    GenerateOptions, GeneratePrompt, GenerateRequest, GenerateResult, GenerateToken,
    GenerateTokenCallback, GenerationBudgetCap, GenerationTimings, GrammarActivation,
    GrammarCollation, GrammarSpelling, GrammarTrigger, InvocationWorkerFactory, KvConnectorBackend,
    KvConnectorConfig, LayerWeightBytes, LimitParseError, LogprobSource, MemoryPolicyApplication,
    MemoryStrategy, MemoryStrategyDecision, MemoryStrategyPlan, MirostatConfig, MirostatVersion,
    MtpCacheScope, MtpConfig, MtpHiddenLayout, MtpWeightSource, NativeCpuEngineWorkerFactory,
    NgramDraftWidth, NgramKeyWidth, NgramMapConfig, NgramMapKind, NgramMapMinHits, NgramModConfig,
    NgramModMatchWidth, NgramModMaximumDraft, NgramModMinimumDraft, NgramSimpleConfig,
    PackageExecutionError, PrefillRequest, PrefillResult, PrioritizedGenerateRequest,
    PrioritizedGenerateResult, RewindTokenCount, RuntimeSamplingUnavailableReason, SamplerSequence,
    SamplerStage, SamplingOverrides, ScheduledGenerateArrival, SessionForkError,
    SessionForkParticipant, SessionForkParticipantKind, SessionForkPlan, SessionId,
    SessionPosition, SessionPrefillCarry, SessionPromptMode, SpeculativeMode, TokenLogprob,
    ToolCallPolicy, TopLogprobs, WeightAccessPattern, WeightPlacementReport, XtcConfig,
    package_execution_error, parse_device_policy, parse_resource_limit,
    resolve_device_vram_limit_bytes,
};
pub use fim::{FimConfig, InfillOrder};
pub use logits::{
    Constraint, ConstraintPrefixError, ConstraintProcessor, LogitProcessor, ProcessorChain,
    ProcessorChainBuilder, ProcessorContext, ProcessorSignal, StopSequence, TokenId,
    validate_json_prefix,
};
pub use memory_authority::{
    DeviceCompatibilityDomain, DeviceMemoryAuthority, EngineMemoryAccounting, HostMemoryAuthority,
};
pub use native_decode::{
    CompressedRecordStateInfo, CompressedStateLoadRefusal, CompressedStatePathStats,
    CompressedStateTensorPhase, CompressedStateTransitionRefusal, CudaGraphDebugStats,
    CudaKvDebugStats, NATIVE_DECODER_CAPTURED_STEP_INPUT_DECODES,
    NATIVE_SESSION_INCREMENTAL_PREFILL_TEST_HITS, NativeDecodeCudaOptions, NativeDecodeExtent,
    NativeDecodeMetadataRefusal, NativeDecodeSession, NativeExternalKvDecoder,
    NativeRecurrentSnapshot, NativeStateOperation, NativeStateOperationRefusal,
    StaticKvDualGraphConfig, StaticKvDualGraphDecoder, StaticKvDualStats, StaticKvModelSource,
    compressed_state_map_lookups, native_cuda_provider_construction_attempts,
};
pub use native_decode_device::{
    NativeDecodeDevice, NativePluginHostArenaCapacities, NativePluginHostResources,
    StrictDevicePluginSpec,
};
pub use nxrt_kv::{
    Applicability, CachePriority, KvCapacityGrowth, KvDType, KvNotApplicable, KvTelemetry,
    KvTelemetrySnapshot, LocalTieredConfig, PrefixCacheScope,
};
pub use nxrt_metadata::GenerationDefaults;
/// Re-exported so every caller reads one classification. This is layer 1 —
/// "this workflow executes one ONNX graph and that graph is a decoder" — and
/// the loader's executor choice is layer 2 of the same classification.
pub use nxrt_metadata::is_single_decoder_workflow;
pub use nxrt_model_io::PackagePreview;
pub use nxrt_scheduler::{
    FixedCapacity, HostEnvironment, ResourceChange, ResourceLimit, ResourceLimits,
    ResourceSnapshot, adaptive_host_ram_budget, adaptive_os_memory_reserve,
    resolve_host_ram_budget, resolve_host_ram_limit, resolve_limit,
};
pub use platform_capacity::{
    adaptive_host_ram_budget_bytes, adaptive_host_ram_budget_bytes_with_reserve,
    env_os_memory_reserve_bytes, host_ram_total_bytes,
};
/// Provider interop and process-wide backend tuning helpers.
///
/// Kept outside the crate root so the default engine surface stays focused on
/// backend-agnostic generation and session management.
pub mod interop {
    pub use nxrt_ep_api::ExternalDeviceAllocation;
    pub use nxrt_ep_cpu::set_decode_thread_budget as set_cpu_decode_thread_budget;
}
pub use nxrt_memory_governor::AllocationRegistry;
pub use nxrt_memory_governor::MappedGrowthMetrics;

/// Executor phase costs from the native runtime, as `(phase, total_ns, calls)`.
///
/// Use `NXRT_PROFILE=phases` to split out control-flow costs such as
/// `exec_if` and child setup. Activation planning is a separate opt-in.
pub fn executor_phase_stats() -> Vec<(&'static str, u128, u64)> {
    nxrt_session::diagnostics::exec_phase_stats()
}

/// Latest native activation-memory planner measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivationMemoryPlanSummary {
    pub complete: bool,
    pub peak_bytes: u64,
    pub naive_bytes: u64,
    pub savings_ratio: f64,
    pub unknown_sizes: usize,
}

impl From<nxrt_session::ActivationMemoryPlanStats> for ActivationMemoryPlanSummary {
    fn from(stats: nxrt_session::ActivationMemoryPlanStats) -> Self {
        Self {
            complete: stats.complete,
            peak_bytes: stats.peak_bytes as u64,
            naive_bytes: stats.naive_bytes as u64,
            savings_ratio: stats.savings_ratio,
            unknown_sizes: stats.unknown_sizes,
        }
    }
}

/// What a virtual-memory arena has done to physical memory.
///
/// Backend-agnostic on purpose. The counters currently come from the native
/// CUDA arena, but nothing in this shape is CUDA-specific: any allocator that
/// reserves address space and commits it on demand answers the same six
/// questions, so a second backend can report here without the CLI changing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmmArenaStats {
    /// Granules mapped since the process started.
    pub commits: u64,
    /// Granules unmapped since the process started.
    pub releases: u64,
    /// Physical bytes mapped right now.
    pub committed_bytes: u64,
    /// Address space reserved right now. The gap between this and
    /// `committed_bytes` is what the approach buys.
    pub reserved_bytes: u64,
    /// High-water mark of `committed_bytes`.
    pub peak_committed_bytes: u64,
    /// Spans handed out. Many allocations per commit is granule sharing
    /// working; one commit per allocation means every small tensor costs a
    /// whole granule.
    pub allocations: u64,
    /// Times a granule was released whose reference count was already zero.
    /// **Anything but zero is a bug** in the allocator's accounting.
    pub ref_underflows: u64,
    /// Times a byte counter would have gone negative and was clamped.
    /// **Anything but zero is a bug** in the allocator's accounting.
    pub byte_underflows: u64,
    /// Committed bytes the adopted memory governor did not record.
    /// **Anything but zero is a fault** because admission sees understated use.
    pub unaccounted_committed_bytes: u64,
}

pub use nxrt_session::DecodePrecision;
pub use pipeline::generation::CommittedOutputDeliveryError;
pub use pipeline::{
    AdapterActivation, AdapterLifecycleDiagnostic, AdapterSelection, AudioOutputFormat,
    EncodedAudio, GenerationBoundary, GenerationCancelled, GenerationControl, GenerationStopReason,
    PipelineGenerateRequest, PipelineTensors, RetainedTensor, RetainedWorkflowPass, RowPlan,
    RowScopedState, RowTable, StagedOutputCheckpoint, StagedOutputObservation,
    StagedOutputObservationError, ToolCallStagedOutputObserver, WorkflowSessionCheckpoint,
    WorkflowStateValue, is_missing_required_input, select_portable_adapter_source,
};
pub use sampling::{CategoricalSampler, GreedySampler, Sampler};
pub use speculative::{
    Eagle3Proposer, LinearEmbedder, LinearLmHead, LmHead, MtpProposer, NgramProposer,
    ProposalPrefix, SpeculativeAcceptContext, SpeculativeProposal, SpeculativeProposer,
    SpeculativeProposerContext, SpeculativeStats, TokenEmbedder, argmax,
};

/// Keep ordinary test fixtures on Native CPU regardless of accelerator settings.
#[cfg(test)]
pub(crate) fn fixture_engine_config() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..EngineConfig::default()
    }
}
pub mod token_candidate;
pub use token_candidate::{TokenCandidate, TokenCandidateSource};

mod realtime_mask;

pub mod constraint_workspace;
pub use constraint_workspace::PreparedConstraint;

/// Execution-side metrics, independent of HTTP response publication.
pub mod execution_metrics;
mod serving;
pub use serving::operation;
pub use serving::{BatchReceiver, GenerationMedia, ServingCallbacks, ServingRequest};
mod token_batch;
pub use token_batch::{
    CommittedTokenBatch, CommittedTokenEvents, TokenBatchPermit, TokenBatchSink,
};

/// Opt-in test instrumentation hooks (feature-gated, not part of the stable SDK).
#[cfg(any(
    feature = "workflow-test-support",
    test,
    feature = "test-output-staging"
))]
#[doc(hidden)]
pub mod test_support {
    #[cfg(any(test, feature = "workflow-test-support"))]
    pub mod workflow_package;

    #[cfg(any(test, feature = "test-output-staging"))]
    pub use crate::config::{NativeStreamTestCancellation, NativeStreamTestGate};
    #[cfg(feature = "workflow-test-support")]
    pub use crate::config::{
        WorkflowProviderTestExecution, WorkflowProviderTestObserver,
        WorkflowSelectionTestCancellation, WorkflowSelectionTestGate,
    };
}
mod contextual_decoder;
mod contextual_search;
mod regex_stream;
mod strip_domain;

mod regex_program;
mod regex_replace;

#[cfg(test)]
extern crate self as nxrt_engine;
#[cfg(test)]
mod native_workflow_parity;
