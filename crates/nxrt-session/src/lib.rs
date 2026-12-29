//! # `nxrt-session`
//!
//! The user-facing session and inference API for the ORT 2.0 runtime.
//! Design goal: **zero-config by default** — the user
//! never has to know what an execution provider is; the runtime auto-detects
//! hardware and picks a strategy.
//!
//! **Phase 1 skeleton:** the intent-based [`SessionBuilder`] and
//! [`InferenceSession`] surfaces are defined; `build`/`run` bodies are
//! `todo!()` pending the sequential executor (Phase 1 task `ort2-session`).
//!
//! ```ignore
//! let mut session = nxrt_session::load("model.onnx")?;
//! let outputs = session.run(&[("input_ids", &tensor)])?;
//! ```

// SessionError intentionally preserves rich, structured diagnostics in the
// public API; boxing it would be an API and behavior change rather than a lint fix.
#![allow(clippy::result_large_err)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use nxrt_ir::{DataType, DeviceType, Shape};
use nxrt_tracer::{Args, SpanGuard};

pub use epcontext::{
    CompiledPartition, EpContextPlacement, dump_session_ep_context, load_ep_context_nodes,
};
pub use epcontext_cache::{
    EpContextCacheEntry, EpContextCacheKey, EpContextCacheLookup, EpContextDiskCache,
    EpContextGroupManifest, EpContextProfileEntry, StageFingerprint, collect_graph_weight_ids,
    compat_sidecar_path, compute_model_fingerprint, compute_stage_fingerprint,
    compute_stage_fingerprint_if,
};
pub use error::SessionError;
pub use executor::{
    ActivationMemoryPlanStats, CacheStats, CaptureDecline, CaptureDeclineReport, CapturePathKind,
    ControlFlowStats, DeviceAllocationCounts, DeviceGraphCaptureResult, DeviceGraphReplayResult,
    ExecutionProviderDecline, ExecutionProviderFallbackReport, SeamReason,
};
pub use nxrt_cost_model::{
    DynamicShapeSupport, EpHardwareProfile, ExecutionPhase, MemoryTopology, PhaseKind,
    PlacementCostModel, QuantizationFormat, RooflineRegime, WorkloadClass,
};
pub use nxrt_ep_api::{
    EpArtifactNamespace, SharedEpContextArtifact, SharedEpWeightArtifact, SharedWeightGroup,
    SharedWeightGroupStats, SharedWeightRecord, SharedWeightRegistration, SharedWeightSessionGuard,
    WeightId,
};
pub use placement::{
    EpCandidate, EpResourceSummary, KvPlacementPreference, LoweredCoverCost,
    PartitionPlacementRecord, PhasePlacementOverride, PlacementControl, PlacementPlan,
    PlacementPlanner, PlacementRationale, PublicDeviceCopyCost, RegionSelector,
};
pub mod diagnostics {
    //! Process-wide executor profiling, dense-weight prefetch telemetry, and
    //! double-buffer scheduling helpers.
    pub use crate::executor::{
        DENSE_WEIGHT_PREFETCH_LOOKAHEAD_ENV, DensePrefetchGapStats, PrefetchStep,
        dense_prefetch_gap_stats, dense_weight_prefetch_lookahead_nodes, drive_double_buffer,
        enable_activation_memory_plan_for_process, enable_exec_phase_profile_for_process,
        exec_phase_stats, plan_double_buffer, print_exec_phase_profile,
        reset_dense_prefetch_gap_stats, reset_exec_phase_profile,
    };
}
pub use nxrt_ep_api::DeviceBuffer;
pub use nxrt_ep_api::DeviceGraphSlot;
pub use nxrt_ep_api::WorkspaceRequirement;
pub use nxrt_executor::{
    DeviceBindingOutputs, SessionBufferAllocation, SessionBufferStorage, SessionOutput,
    WorkspaceBounds, WorkspacePreparationReport,
};
pub use nxrt_loader::OnnxLoadLimits;
#[cfg(test)]
mod selected_sibling_tests;
mod session_build;
mod session_plan;
mod shape_specialization;
pub use shape_specialization::apply_dimension_overrides;
mod sibling_storage;
pub use sibling_storage::{HostExecutorFunding, SiblingStoragePolicy};
mod cpu_workers;
#[cfg(test)]
mod load_limit_tests;
pub use cpu_workers::CpuWorkerPlan;
pub use external_tensor_binding::ExternalTensorBinding;
pub use nxrt_ep_cpu::CpuExecutionProvider;
pub use nxrt_executor::selected::RegionInputs;

/// Authority for one bounded private replay on the issuing session.
/// Only the session may open the underlying execution permit.
#[must_use = "finish the temporary Host arena to restore the original session"]
pub struct HostArenaTicket(executor::HostArenaTicket);
pub use nxrt_executor::{
    NodeExecutionStateGraphStep, NodeExecutionStatePath, NodeStateVisitResult,
};
pub use nxrt_loader::{
    EpContextDumpConfig, EpContextPartition, Model as EncoderModel, ModelMetadata,
};
pub use plugin_provider::PluginExecutionProvider;
pub mod plugin_interop {
    //! Low-level native execution-provider plugin ABI and host-staging interop.
    pub mod amdgpu;
    pub mod cuda;
    pub use crate::plugin_provider::{ResidentProgram, StrictDeviceRegionOffer};
    pub use nxrt_ep_api::abi::{
        CompletedDeviceDispatch, ExternalDeviceInvocation, NativePluginSpec, PendingDeviceDispatch,
        PluginCalls, PluginContract, PluginDeviceAllocation, PluginDeviceEnumeration,
        PluginDeviceFactory, PluginDeviceGeometry, PluginDeviceInput, PluginDeviceIo,
        PluginDeviceOutput, PluginDeviceStream, PluginDeviceTensor, PluginHardwareDevice,
        PluginOutputDisposition, PluginPlacement, PreparedBudgetedDispatch, PreparedDeviceDispatch,
        PreparedDeviceInvocation, StagedDeviceRefill, StrictDevicePluginSpec, is_plugin_fused_node,
        plugin_host_kv_tail_rows, plugin_host_retained_kv_tail_rows, plugin_shape_graph,
        plugin_supports_host_alias,
    };
    #[cfg(feature = "staged-kv-tail-test-probe")]
    pub use nxrt_ep_api::abi::{
        plugin_staged_caller_sized_kv_tail_rows_for_test, plugin_uses_kernel_sized_outputs_for_test,
    };
}
pub use nxrt_tensor::{
    DeviceBindingTransferStats, DeviceIoBinding, ExternalMemorySpec, HostTensorAllocator,
    PendingHostTensor, PersistentInputBacking, Tensor, TensorError,
};
pub use session_build::cpu_allocator;
mod epcontext;
pub mod epcontext_cache;
use nxrt_executor::selected as executor;
mod external_tensor_binding;
mod fp16_decode;
pub mod hetero;
pub use hetero::SessionExecutionLane;
pub mod placement;
mod plugin_provider;
pub mod state;
pub use nxrt_ep_api::HostTensorRef;
pub use nxrt_tensor::map_sequence;
pub use nxrt_tensor::sequence;
pub(crate) use nxrt_tensor::tensor;
#[cfg(all(test, target_os = "macos"))]
#[path = "tensor/mlx_input_backing_tests.rs"]
mod mlx_input_backing_tests;

fn trace_span(name: &'static str, cat: &'static str) -> Option<SpanGuard> {
    nxrt_tracer::global_context()
        .filter(|trace| trace.is_enabled())
        .map(|trace| trace.span(name, cat))
}

pub use nxrt_executor::OpsetVersion;

mod error {
    use super::OpsetVersion;

    struct UnsupportedOpRemediation<'a> {
        opset: OpsetVersion,
        domain: &'a str,
    }

    impl std::fmt::Display for UnsupportedOpRemediation<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            if self.opset == OpsetVersion::Undeclared {
                write!(
                    f,
                    "declare an opset_import for domain {:?} in the model, ",
                    self.domain
                )?;
            }
            f.write_str(
                "enable another EP that supports this operator and opset, convert or decompose \
                 the model operator, or file an nxrt issue with the model details",
            )
        }
    }

    fn unsupported_op_remediation(
        opset: OpsetVersion,
        domain: &str,
    ) -> UnsupportedOpRemediation<'_> {
        UnsupportedOpRemediation { opset, domain }
    }

    /// Errors produced by the session layer.
    #[non_exhaustive]
    #[derive(Debug, thiserror::Error)]
    pub enum SessionError {
        #[error(transparent)]
        StateConflict(#[from] crate::state::StateConflict),

        #[error(
            "state profile {profile} failed during {phase} on {provider}: {source}. Discard this attempt and check the provider and binding before retrying"
        )]
        StateProvider {
            profile: &'static str,
            phase: &'static str,
            provider: String,
            #[source]
            source: nxrt_ep_api::EpError,
        },
        #[error(
            "cannot allocate Host checkpoint field #{index} of a {bytes}-byte fixed state: {source}. Free Host capacity or retain the device version"
        )]
        CheckpointAllocation {
            index: usize,
            bytes: usize,
            #[source]
            source: nxrt_tensor::TensorError,
        },
        #[error(
            "cannot stage fixed output #{index}: {source}. Provide a dense Host tensor and enough Host capacity for private outputs"
        )]
        FixedOutputStaging {
            index: usize,
            #[source]
            source: nxrt_tensor::TensorError,
        },
        #[error(
            "resident Device standby unavailable: {source}. Retry after completion or explicitly replace or remove the standby before publication"
        )]
        ResidentStandby {
            #[source]
            source: nxrt_ep_api::EpError,
        },
        #[error(
            "resident feed failed at graph input {input}: {source}. Check the port, transfer capacity and both runtimes before retrying"
        )]
        ResidentFeed {
            input: usize,
            #[source]
            source: nxrt_ep_api::EpError,
        },
        #[error(
            "resident handoff failed at slot {slot:?}: {source}. Discard this transfer and check both device runtimes"
        )]
        ResidentHandoff {
            slot: String,
            #[source]
            source: nxrt_ep_api::EpError,
        },
        #[error(
            "cannot recover slot {slot:?} at invocation {step} with {rows} rows: {source}. The attempt was discarded. Retry with retained history"
        )]
        SlotRecoveryFailed {
            slot: String,
            step: usize,
            rows: usize,
            #[source]
            source: Box<SessionError>,
        },
        #[error("Host cover alternative #{index}: {source}")]
        HostCoverAlternative {
            index: usize,
            #[source]
            source: Box<SessionError>,
        },
        #[error(
            "semantic state inventory for {node} failed: {source}; implement the selected provider's complete node-state inventory before capture or restore"
        )]
        NodeExecutionStateInventory {
            node: crate::NodeExecutionStatePath,
            #[source]
            source: std::sync::Arc<nxrt_ep_api::EpError>,
        },
        #[error("node execution-state visitor for {node} failed: {source}")]
        ExecutionStateVisitor {
            node: crate::NodeExecutionStatePath,
            #[source]
            source: Box<dyn std::error::Error + Send + Sync>,
        },
        #[error("portable node execution state is unsupported: {reason}")]
        UnsupportedExecutionState { reason: String },
        #[error(
            "CPU worker plan is unsupported: {reason}; keep a single executor or supply a supported external-mapped CPU graph"
        )]
        UnsupportedCpuWorkerPlan { reason: String },
        #[error(
            "fallback_execution_provider '{provider}' is bound to {device:?}; pass a CPU provider initialized with this session's memory resources"
        )]
        InvalidFallbackProvider {
            provider: String,
            device: nxrt_ir::DeviceId,
        },
        #[error("session not initialized")]
        NotInitialized,

        #[error("input not found: {name}")]
        InputNotFound { name: String },

        #[error("invalid model dimension overrides: {0}")]
        InvalidDimensionOverrides(String),

        #[error("invalid varying boundary extent: {0}")]
        InvalidVaryingBoundaryExtent(String),

        #[error("unknown session option: {key}")]
        UnknownOption { key: String },

        #[error("invalid value {value:?} for session option {key:?}: expected one of {expected}")]
        InvalidOption {
            key: String,
            value: String,
            expected: String,
        },

        #[error("no model source: set a path or bytes on the builder")]
        NoModelSource,

        #[error(transparent)]
        ParameterOverlay(#[from] nxrt_ir::parameter_overlay::ParameterOverlayError),

        #[error(
            "compiled adapter parameter {parameter:?} lost its original immutable source owner: {source}"
        )]
        ParameterBaseOwner {
            parameter: String,
            #[source]
            source: nxrt_loader::LoaderError,
        },

        #[error("execution provider unavailable: {0}")]
        ExecutionProviderUnavailable(String),

        #[error(
            "CUDA execution required by SessionRuntimePolicy::require_cuda, but CPU fallback is needed: \
             {unsupported_nodes}"
        )]
        HeterogeneousPlacementRequired { unsupported_nodes: String },

        #[error("CUDA kernel creation failed for {op_type} at {node}, opset {opset}: {source}")]
        CudaKernelCreationFailed {
            node: String,
            op_type: String,
            opset: OpsetVersion,
            source: nxrt_ep_api::EpError,
        },

        #[error("provider '{provider}' failed to build {region}: {source}")]
        RegionBuild {
            provider: String,
            region: String,
            #[source]
            source: nxrt_ep_api::EpError,
        },

        #[error("the ordered provider cannot cover the whole graph: {reason}")]
        OrderedProviderDeclined { reason: String },

        #[doc(hidden)]
        #[error("a legacy Host region cannot use the selected boundary: {reason}")]
        LegacyHostBoundaryDeclined { reason: String },

        #[error(transparent)]
        ExecutionPolicy(Box<dyn std::error::Error + Send + Sync>),

        #[error("heterogeneous execution unavailable: {placement_summary}")]
        HeterogeneousExecutionUnsupported { placement_summary: String },

        #[error(
            "model source is preserved faithfully but is not executable by this runtime: {reason}"
        )]
        UnsupportedModel { reason: String },

        #[error(
            "unsupported operator {domain}::{op_type}: no available execution provider has a \
             kernel; node {node}, opset {opset}; decline reason: {reason}; consulted execution \
             providers (priority order): {execution_providers}. To fix: {remediation}",
            remediation = unsupported_op_remediation(*.opset, .domain)
        )]
        UnsupportedOp {
            op_type: String,
            domain: String,
            node: String,
            opset: OpsetVersion,
            reason: String,
            execution_providers: String,
        },

        #[error("value has a non-static (symbolic) shape and no binding to resolve it: {value}")]
        DynamicShape { value: String },

        #[error(
            "symbol {symbol} bound to conflicting sizes {first} and {second} across bound inputs"
        )]
        SymbolConflict {
            symbol: String,
            first: usize,
            second: usize,
        },

        #[error("input {name}: rank mismatch (graph declares rank {expected}, got {got})")]
        RankMismatch {
            name: String,
            expected: usize,
            got: usize,
        },

        #[error("no inferred shape for value {value} produced by op {op}")]
        UnresolvedShape { value: String, op: String },

        #[error(
            "{provider} executor {executor} provider artifacts are pending at readiness epoch \
             {readiness_epoch}: {reason}; no kernel execution or capture was started"
        )]
        ExecutionProviderArtifactsPending {
            provider: String,
            executor: u64,
            readiness_epoch: u64,
            reason: String,
        },

        #[error(
            "{provider} executor {executor} provider-artifact finalization failed at readiness \
             epoch {readiness_epoch}: {reason}; no kernel execution or capture was started"
        )]
        ExecutionProviderArtifactFinalizationFailed {
            provider: String,
            executor: u64,
            readiness_epoch: u64,
            reason: String,
        },
        #[error("cannot commit provider artifacts after staged buffer cleanup failed: {source}")]
        ArtifactCommitCleanupFailed {
            #[source]
            source: nxrt_ep_api::EpError,
        },

        #[error(
            "session build failed: {build}; exact provider-artifact rollback also failed: \
             {rollback}"
        )]
        ExecutionProviderArtifactRollbackFailed {
            #[source]
            build: Box<SessionError>,
            rollback: nxrt_ep_api::EpError,
        },

        #[error(
            "cannot size Native tensor storage for value '{value}' with dtype Undefined (dims {dims:?}): the element type is unresolved; run or fix ONNX type inference, or supply a valid explicit tensor type before execution"
        )]
        UnresolvedTensorType { value: String, dims: Vec<usize> },

        #[error(transparent)]
        Tensor(nxrt_tensor::TensorError),

        #[error(
            "op {op} produced {got} data-dependent output shape(s) but has {expected} output(s)"
        )]
        OutputShapeCountMismatch {
            op: String,
            expected: usize,
            got: usize,
        },

        #[error(
            "runtime broadcast shape resolution failed for node {node} ({domain}::{op_type}): \
             concrete input shapes {input_shapes:?} are not broadcast-compatible, so no valid \
             elementwise output shape exists. To fix: update the model or runtime inputs so each \
             aligned dimension is equal or one of them is 1"
        )]
        RuntimeBroadcastIncompatible {
            node: String,
            domain: String,
            op_type: String,
            input_shapes: Vec<Vec<usize>>,
        },

        #[error("input {name}: dtype mismatch (expected {expected}, got {got})")]
        DtypeMismatch {
            name: String,
            expected: String,
            got: String,
        },

        #[error("input {name}: shape mismatch (expected {expected:?}, got {got:?})")]
        ShapeMismatch {
            name: String,
            expected: Vec<usize>,
            got: Vec<usize>,
        },

        #[error("internal executor error: {0}")]
        Internal(String),

        #[error("Sequence op {op}: {reason}")]
        SequenceOp { op: String, reason: String },
        #[error("ONNX Optional operator {op}: {reason}")]
        OptionalOp { op: String, reason: String },

        #[error("control-flow op {op}: {reason}")]
        ControlFlow { op: String, reason: String },

        #[error(
            "EPContext reference node (main_context=0) has no matching primary \
             (source={source_key:?}, partition_name={partition_name:?})"
        )]
        DanglingEpContext {
            source_key: Option<String>,
            partition_name: Option<String>,
        },

        #[error(
            "EPContext export failed: operator {domain}::{op_type} at node {node} has \
             in-memory IR version {node_version}, but the graph-level opset_import for \
             domain '{domain}' is {graph_version}. Why: Node.version supports mixed-opset \
             graph rewrites in memory, but ONNX protobuf has no per-node version field, so \
             writing this graph would silently claim the wrong operator version. How to fix: \
             export before EP fusion, or disable the fusion for an export run"
        )]
        EpContextMixedNodeVersion {
            op_type: String,
            node: String,
            domain: String,
            node_version: u64,
            graph_version: String,
        },

        #[error(transparent)]
        Load(#[from] nxrt_loader::LoaderError),

        #[error(transparent)]
        Ep(#[from] nxrt_ep_api::EpError),

        #[error(transparent)]
        Ir(#[from] nxrt_ir::IrError),

        #[error(transparent)]
        Graph(#[from] nxrt_ir::GraphError),

        #[error(transparent)]
        Optimize(#[from] nxrt_ir::graph_rewrite::OptimizerError),

        #[error(transparent)]
        ShapeInfer(#[from] nxrt_shape_inference::ShapeInferError),
    }

    impl SessionError {
        pub(crate) fn shape_overflow(value: String, dims: Vec<usize>) -> Self {
            nxrt_tensor::TensorError::ShapeOverflow { value, dims }.into()
        }

        pub(crate) fn unsupported_op(
            node: &nxrt_ir::Node,
            node_id: nxrt_ir::NodeId,
            opset: u64,
            execution_providers: impl Into<String>,
            reason: impl Into<String>,
        ) -> Self {
            nxrt_executor::UnsupportedOperator::new(
                node,
                node_id,
                opset,
                execution_providers,
                reason,
            )
            .into()
        }
    }

    impl From<nxrt_executor::UnsupportedOperator> for SessionError {
        fn from(error: nxrt_executor::UnsupportedOperator) -> Self {
            Self::UnsupportedOp {
                op_type: error.op_type,
                domain: error.domain,
                node: error.node,
                opset: error.opset,
                reason: error.reason,
                execution_providers: error.execution_providers,
            }
        }
    }

    impl From<nxrt_executor::PreparationError> for SessionError {
        fn from(error: nxrt_executor::PreparationError) -> Self {
            use nxrt_executor::PreparationError as E;
            match error {
                E::Load(source) => Self::Load(source),
                E::Ep(source) => Self::Ep(source),
                E::ShapeInfer(source) => Self::ShapeInfer(source),
                E::Optimize(source) => Self::Optimize(source),
                E::Internal(reason) => Self::Internal(reason),
                E::DanglingEpContext {
                    source_key,
                    partition_name,
                } => Self::DanglingEpContext {
                    source_key,
                    partition_name,
                },
                E::EpContextMixedNodeVersion {
                    op_type,
                    node,
                    domain,
                    node_version,
                    graph_version,
                } => Self::EpContextMixedNodeVersion {
                    op_type,
                    node,
                    domain,
                    node_version,
                    graph_version,
                },
                E::UnsupportedOp(source) => (*source).into(),
            }
        }
    }

    impl From<nxrt_executor::RuntimeError> for SessionError {
        fn from(error: nxrt_executor::RuntimeError) -> Self {
            use nxrt_executor::RuntimeError as E;
            match error {
                E::UnsupportedRegionBoundary { reason } => {
                    Self::HeterogeneousExecutionUnsupported {
                        placement_summary: reason,
                    }
                }
                E::NodeExecutionStateInventory { node, source } => {
                    Self::NodeExecutionStateInventory { node, source }
                }
                E::ExecutionStateVisitor { node, source } => {
                    Self::ExecutionStateVisitor { node, source }
                }
                E::UnsupportedExecutionState { reason } => {
                    Self::UnsupportedExecutionState { reason }
                }
                E::ExecutionProviderArtifactsPending {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                } => Self::ExecutionProviderArtifactsPending {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                },
                E::ExecutionProviderArtifactFinalizationFailed {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                } => Self::ExecutionProviderArtifactFinalizationFailed {
                    provider,
                    executor,
                    readiness_epoch,
                    reason,
                },
                E::ArtifactCommitCleanupFailed { source } => {
                    Self::ArtifactCommitCleanupFailed { source }
                }
                E::CudaKernelCreationFailed {
                    node,
                    op_type,
                    opset,
                    source,
                } => Self::CudaKernelCreationFailed {
                    node,
                    op_type,
                    opset,
                    source,
                },
                E::UnsupportedOp(source) => (*source).into(),
                E::Internal(reason) => Self::Internal(reason),
                E::Ep(source) => Self::Ep(source),
                E::Preparation(source) => source.into(),
                E::Load(source) => Self::Load(source),
                E::Graph(source) => Self::Graph(source),
                E::Ir(source) => Self::Ir(source),
                E::ShapeInfer(source) => Self::ShapeInfer(source),
                E::Tensor(source) => source.into(),
                E::InputNotFound { name } => Self::InputNotFound { name },
                E::SymbolConflict {
                    symbol,
                    first,
                    second,
                } => Self::SymbolConflict {
                    symbol,
                    first,
                    second,
                },
                E::RankMismatch {
                    name,
                    expected,
                    got,
                } => Self::RankMismatch {
                    name,
                    expected,
                    got,
                },
                E::DtypeMismatch {
                    name,
                    expected,
                    got,
                } => Self::DtypeMismatch {
                    name,
                    expected,
                    got,
                },
                E::ShapeMismatch {
                    name,
                    expected,
                    got,
                } => Self::ShapeMismatch {
                    name,
                    expected,
                    got,
                },
                E::UnresolvedShape { value, op } => Self::UnresolvedShape { value, op },
                E::UnresolvedTensorType { value, dims } => {
                    Self::UnresolvedTensorType { value, dims }
                }
                E::OutputShapeCountMismatch { op, expected, got } => {
                    Self::OutputShapeCountMismatch { op, expected, got }
                }
                E::RuntimeBroadcastIncompatible {
                    node,
                    domain,
                    op_type,
                    input_shapes,
                } => Self::RuntimeBroadcastIncompatible {
                    node,
                    domain,
                    op_type,
                    input_shapes,
                },
                E::SequenceOp { op, reason } => Self::SequenceOp { op, reason },
                E::OptionalOp { op, reason } => Self::OptionalOp { op, reason },
                E::ControlFlow { op, reason } => Self::ControlFlow { op, reason },
                E::UnsupportedModel { reason } => Self::UnsupportedModel { reason },
                E::UnsupportedCpuWorkerPlan { reason } => Self::UnsupportedCpuWorkerPlan { reason },
                E::InvalidFallbackProvider { provider, device } => {
                    Self::InvalidFallbackProvider { provider, device }
                }
                E::CoverageDeclined(report) => Self::OrderedProviderDeclined {
                    reason: report.to_string(),
                },
                E::OrderedProviderDeclined { reason } => Self::OrderedProviderDeclined { reason },
                E::ExecutionProviderArtifactRollbackFailed { build, rollback } => {
                    Self::ExecutionProviderArtifactRollbackFailed {
                        build: Box::new((*build).into()),
                        rollback,
                    }
                }
                error @ E::DeviceGraphCleanupFailed { .. } => {
                    Self::ExecutionPolicy(Box::new(error))
                }
                E::Composition(error) => match error.downcast::<Self>() {
                    Ok(session) => *session,
                    Err(source) => Self::ExecutionPolicy(source),
                },
            }
        }
    }

    impl From<nxrt_tensor::TensorError> for SessionError {
        fn from(error: nxrt_tensor::TensorError) -> Self {
            match error {
                nxrt_tensor::TensorError::Ep(source) => Self::Ep(source),
                nxrt_tensor::TensorError::Ir(source) => Self::Ir(source),
                nxrt_tensor::TensorError::SequenceOp { op, reason } => {
                    Self::SequenceOp { op, reason }
                }
                other => Self::Tensor(other),
            }
        }
    }

    impl From<nxrt_tensor::sequence::SequenceError> for SessionError {
        fn from(error: nxrt_tensor::sequence::SequenceError) -> Self {
            nxrt_tensor::TensorError::from(error).into()
        }
    }

    /// Session `Result` alias.
    pub type Result<T> = std::result::Result<T, SessionError>;
}

use error::Result;

/// Metadata describing a model input or output.
#[derive(Clone, Debug)]
pub struct IoMeta {
    pub name: String,
    pub dtype: DataType,
    pub shape: Shape,
}

/// Intent-based device preference. The runtime maps this to concrete
/// EPs during `build`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DevicePreference {
    /// Pick the best available device automatically.
    #[default]
    Auto,
    /// Prefer CPU execution.
    Cpu,
    /// Prefer a GPU / accelerator, optionally by ordinal.
    Gpu { index: Option<u32> },
    /// Pin to a specific device class + ordinal.
    Explicit { device_type: DeviceType, index: u32 },
}

/// A shape to pre-compile kernels for at session init.
#[derive(Clone, Debug)]
pub struct WarmupShape {
    pub input_name: String,
    pub shape: Vec<usize>,
}

/// Decoder-wide numeric precision for the session's decode graph.
///
/// This is a generic, model-agnostic knob selected via
/// [`SessionBuilder::decode_precision`]. The default,
/// [`DecodePrecision::Model`], runs the graph exactly as authored, so default
/// runtime behaviour is byte-identical to a build with no precision knob at all.
///
/// [`DecodePrecision::Fp16`] requests a whole-decoder fp32→fp16 rewrite (see
/// `fp16_decode`). It only takes effect on a GPU device and only for an
/// fp32-activation int4/block-32 quantized decoder (fp32-scale `MatMulNBits`);
/// for every other model — including native fp16-activation models — it is a
/// strict no-op, leaving the graph bit-identical.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecodePrecision {
    /// Run the decoder at the precision authored in the model graph (default).
    #[default]
    Model,
    /// Cast an fp32-activation int4/block-32 decoder to a fully fp16 graph so a
    /// GPU backend runs it through the fp16-fused decode kernels. No-op unless
    /// the session targets a GPU and the graph is fp32-activation quantized.
    Fp16,
}

pub use nxrt_loader::KeyedWeightFile;

type Provider = std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>;

/// Initialized native execution providers in descending priority.
///
/// The first provider is mandatory. The session never discovers additional
/// providers; the standalone CPU fallback follows the explicitly configured list.
#[derive(Clone)]
pub struct ExecutionProviderOrder {
    primary: Provider,
    additional: Vec<Provider>,
}

impl ExecutionProviderOrder {
    pub fn new(primary: Provider) -> Self {
        Self {
            primary,
            additional: Vec::new(),
        }
    }

    /// Append a lower-priority provider.
    pub fn then(mut self, provider: Provider) -> Self {
        self.additional.push(provider);
        self
    }
}

/// An ONNX wrapper authorized by the host for one concrete tensor stage.
/// Authenticate any plugin compatibility claim together with the bytes.
pub struct EmbeddedEpContext {
    pub wrapper: Vec<u8>,
    /// Optional independently authenticated claim. Capture also stores this
    /// claim in the wrapper. Restore enforces both and rejects disagreement.
    pub compatibility: Option<String>,
}

/// An authorized wrapper, a planning miss, or a fatal resolution error.
pub type ContextResolution =
    std::result::Result<Option<EmbeddedEpContext>, Box<dyn std::error::Error + Send + Sync>>;

/// A stage-local search in host order. Each step may deliver one authenticated
/// wrapper, finish with source planning, or fail. Dropping the iterator must
/// leave unvisited payloads untouched.
pub type ContextCandidates = std::result::Result<
    Box<dyn Iterator<Item = ContextResolution>>,
    Box<dyn std::error::Error + Send + Sync>,
>;
type ResolveContext =
    dyn Fn(&nxrt_ir::Graph, &nxrt_loader::WeightStore) -> ContextCandidates + Send + Sync;

type ReplanContext =
    dyn Fn(&str) -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>> + Send + Sync;
type CaptureContext = dyn Fn(
        StageFingerprint,
        EmbeddedEpContext,
    ) -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>
    + Send
    + Sync;

struct FixedFeedbackOptions {
    allocation: state::FixedPoolAllocation,
    capacity: nxrt_ep_api::state_region::FeedbackCapacity,
    limits: state::ResidentTransferLimits,
    host: HostTensorAllocator,
}

/// Reusable execution choices for sibling graphs and their tensor stages.
/// A provider order alone selects independent sessions. Opting into a weight
/// group shares immutable resources only, never a mutable state binding.
#[derive(Clone)]
pub struct SessionResources {
    fixed_bundles: Option<std::sync::Arc<FixedFeedbackOptions>>,
    providers: ExecutionProviderOrder,
    weights: Option<SharedWeightGroup>,
    resolve_context: Option<std::sync::Arc<ResolveContext>>,
    capture_context: Option<std::sync::Arc<CaptureContext>>,
    replan_context: Option<std::sync::Arc<ReplanContext>>,
}

impl From<ExecutionProviderOrder> for SessionResources {
    fn from(providers: ExecutionProviderOrder) -> Self {
        Self {
            providers,
            fixed_bundles: None,
            weights: None,
            resolve_context: None,
            capture_context: None,
            replan_context: None,
        }
    }
}

impl SessionResources {
    /// Require whole-program fixed feedback for native bundle-only invocations.
    /// Every such component needs static feedback, an exact movable EP and a
    /// Host allocator. Budgets apply per component, including a cold upload
    /// and all Host outputs. KV and ordinary tensor sessions are unaffected.
    /// On-demand and scoped allocation require a reusable factory at open.
    /// Each new pool must obtain funding and can retry after a refusal.
    /// Scoped components exchange complete Host cuts on component switches.
    #[must_use]
    pub fn fixed_bundle_feedback(
        mut self,
        allocation: state::FixedPoolAllocation,
        capacity: nxrt_ep_api::state_region::FeedbackCapacity,
        limits: state::ResidentTransferLimits,
        host: HostTensorAllocator,
    ) -> Self {
        self.fixed_bundles = Some(std::sync::Arc::new(FixedFeedbackOptions {
            allocation,
            capacity,
            limits,
            host,
        }));
        self
    }

    /// Use the same group for every tensor session built from this configuration.
    #[must_use]
    pub fn weight_sharing_group(mut self, group: &SharedWeightGroup) -> Self {
        self.weights = Some(group.clone());
        self
    }

    /// Check for an existing authorization policy before binding a resolver.
    pub fn has_ep_context_resolver(&self) -> bool {
        self.resolve_context.is_some()
    }

    /// Resolve a trusted artifact once per tensor stage preparation. Includes
    /// lazy projections and sibling components. Native row dispatch never
    /// needs to lower a graph just to attempt a lookup.
    ///
    /// Match the exact graph and weights plus the host's semantics, target
    /// and execution options. Return None to plan normally. Approval, read
    /// and restore errors must propagate. No mutable state travels with a hit.
    #[must_use]
    pub fn ep_context_resolver(
        self,
        resolve: impl Fn(&nxrt_ir::Graph, &nxrt_loader::WeightStore) -> ContextResolution
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.ep_context_candidates(move |graph, weights| {
            Ok(Box::new(std::iter::once(resolve(graph, weights))))
        })
    }

    /// Resolve a finite, lazy sequence once per stage. Only a validated,
    /// explicitly authorized incompatibility can advance the iterator.
    /// Exhaustion or an explicit Ok(None) selects source planning. This
    /// lets a file cache installation terminate the search immediately.
    /// Every error is terminal, including a failed restore after admission.
    #[must_use]
    pub fn ep_context_candidates(
        mut self,
        resolve: impl Fn(&nxrt_ir::Graph, &nxrt_loader::WeightStore) -> ContextCandidates
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.resolve_context = Some(std::sync::Arc::new(resolve));
        self
    }

    /// Authorize continuing the host's plan after the primary plugin explicitly
    /// rejects a resolver-selected target. Check each exact claim separately.
    /// Approval allows the next authorized candidate, then source planning if
    /// exhausted. Return an error to veto. The default is to fail preparation.
    ///
    /// A validator failure, unavailable validator, malformed wrapper, host
    /// denial or compilation error is always fatal. Direct builds stay strict.
    #[must_use]
    pub fn replan_incompatible_ep_context(
        mut self,
        authorize: impl Fn(&str) -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.replan_context = Some(std::sync::Arc::new(authorize));
        self
    }

    /// Require a self-contained EPContext from each tensor stage compiled on
    /// a resolver miss or authorized replan. Requires a whole primary Device
    /// plugin. Incompatible with overlays, disk caching, file export and
    /// compiled Host covers.
    ///
    /// Called after successful stage preparation and configured warmup, never
    /// on restore. Errors fail preparation. Stage callbacks can be concurrent.
    /// Stage the bytes privately until the entire workload succeeds. Supply
    /// the target profile and authenticate the wrapper and any compatibility
    /// claim together before distribution.
    #[must_use]
    pub fn capture_ep_context(
        mut self,
        capture: impl Fn(
            StageFingerprint,
            EmbeddedEpContext,
        ) -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.capture_context = Some(std::sync::Arc::new(capture));
        self
    }

    /// Start a fresh builder. Only building a session attaches it to the group.
    pub fn builder(&self) -> SessionBuilder {
        let mut builder = InferenceSession::builder().execution_providers(self.providers.clone());
        builder.resolve_context = self.resolve_context.clone();
        builder.capture_context = self.capture_context.clone();
        builder.replan_context = self.replan_context.clone();
        match &self.weights {
            Some(group) => builder.weight_sharing_group(group),
            None => builder,
        }
    }
}

/// Explicit runtime execution policies supplied to [`SessionBuilder`].
///
/// `nxrt-session` does not read process-global GenAI configuration;
/// callers pass these policies explicitly via [`SessionBuilder::runtime_policy`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct SessionRuntimePolicy {
    /// Reject session build instead of falling back to CPU when CUDA cannot
    /// claim every executable node.
    pub require_cuda: bool,
    /// Log build-time and KV-pinning capture-disqualifying symbol diagnostics
    /// to stderr.
    pub log_growing_symbols: bool,
}

impl SessionRuntimePolicy {
    /// Set [`Self::require_cuda`].
    #[must_use]
    pub fn with_require_cuda(mut self, require_cuda: bool) -> Self {
        self.require_cuda = require_cuda;
        self
    }

    /// Set [`Self::log_growing_symbols`].
    #[must_use]
    pub fn with_log_growing_symbols(mut self, log_growing_symbols: bool) -> Self {
        self.log_growing_symbols = log_growing_symbols;
        self
    }
}

/// Fixed covers are already priced or compiled against their source graph.
/// Export may optimize privately but must keep serializable source imports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PreparationOptions {
    #[default]
    Provider,
    Fixed,
    Export,
}

struct SessionExecutionConfig {
    try_host_root: bool,
    preparation: PreparationOptions,
    load_limits: nxrt_loader::OnnxLoadLimits,
    runtime_policy: SessionRuntimePolicy,
    sibling_storage: Option<SiblingStoragePolicy>,
    providers: ExecutionProviderOrder,
    fallback_provider: Option<Provider>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    shared_weights: Option<std::sync::Arc<SharedWeightSessionGuard>>,
    placement_plan: Option<placement::PreparedPlacement>,
}

/// An admitted ONNX source with its graph, model metadata and weight owners.
/// Clone this source to build multiple Session shape profiles without rereading
/// the original model or remapping its external weights.
#[derive(Clone)]
pub struct PreparedSessionModel {
    graph: nxrt_ir::Graph,
    weights: std::sync::Arc<nxrt_loader::WeightStore>,
    model_dir: PathBuf,
    model_path: Option<PathBuf>,
    metadata: ModelMetadata,
}

impl PreparedSessionModel {
    /// Inspect the prepared IR graph before shape specialization or EP compilation.
    pub fn graph(&self) -> &nxrt_ir::Graph {
        &self.graph
    }
}

enum ModelSource {
    Path(PathBuf),
    Bytes(Vec<u8>),
    Bound(PreparedSessionModel),
    Keyed {
        graph: nxrt_ir::Graph,
        files: Vec<KeyedWeightFile>,
    },
}

/// How [`SessionBuilder`] selects execution providers.
#[non_exhaustive]
pub enum ExecutionPolicy {
    /// Auto-select a built-in execution provider for the requested hardware.
    Auto(DevicePreference),
    /// Use an explicit ordered list of execution providers instead of
    /// auto-selection.
    Explicit(ExecutionProviderOrder),
}

impl Default for ExecutionPolicy {
    fn default() -> Self {
        Self::Auto(DevicePreference::default())
    }
}

type HostCoverAdmission = Box<dyn FnMut(&hetero::HeterogeneousPlan) -> Result<bool> + Send + Sync>;

enum ContextBuild<'a> {
    Source,
    Embedded {
        wrapper: &'a [u8],
        compatibility: Option<&'a str>,
    },
    Restore(&'a nxrt_ir::Graph),
}

/// Builder for advanced session configuration.
#[derive(Default)]
pub struct SessionBuilder {
    dimension_overrides: Vec<(String, usize, usize)>,
    varying_boundary_extents: Vec<(String, usize)>,
    load_limits: nxrt_loader::OnnxLoadLimits,
    runtime_policy: SessionRuntimePolicy,
    sibling_storage: Option<SiblingStoragePolicy>,
    model_source: Option<ModelSource>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    keyed_weight_files: Vec<KeyedWeightFile>,
    external_mapping_admission:
        Option<std::sync::Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>>,
    shared_external_mappings: Option<std::sync::Arc<std::sync::Mutex<nxrt_loader::WeightStore>>>,
    execution_policy: ExecutionPolicy,
    cpu_fallback_provider: Option<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    warmup_shapes: Vec<WarmupShape>,
    decode_precision: DecodePrecision,
    ep_context_cache_dir: Option<PathBuf>,
    resolve_context: Option<std::sync::Arc<ResolveContext>>,
    capture_context: Option<std::sync::Arc<CaptureContext>>,
    replan_context: Option<std::sync::Arc<ReplanContext>>,
    weight_sharing_group: Option<SharedWeightGroup>,
    weight_sharing_profile_name: Option<String>,
    placement_control: Option<PlacementControl>,
    placement_cost_model: Option<PlacementCostModel>,
    compiled_host_placement: Option<HostCoverAdmission>,
    options: HashMap<String, String>,
}

impl SessionBuilder {
    /// Fix a named model input or output axis at build time. Every occurrence
    /// of the same ONNX dimension symbol takes the supplied extent.
    /// A session built this way accepts inputs consistent with that shape.
    pub fn dimension_override(
        mut self,
        port: impl Into<String>,
        axis: usize,
        extent: usize,
    ) -> Self {
        self.dimension_overrides.push((port.into(), axis, extent));
        self
    }

    /// Declare that a named input or output axis can vary across invocations.
    /// Capture uses the axis's final symbol as a conservative shape dependency;
    /// it does not change shapes, allocation sizes, or legal input values.
    pub fn varying_boundary_extent(mut self, port: impl Into<String>, axis: usize) -> Self {
        self.varying_boundary_extents.push((port.into(), axis));
        self
    }

    /// Coarse limits applied before ONNX decoding and model expansion.
    /// These do not govern caller-created IR graphs or total process RSS.
    pub fn load_limits(mut self, limits: nxrt_loader::OnnxLoadLimits) -> Self {
        self.load_limits = limits;
        self
    }

    /// Supply explicit runtime execution policies (CUDA fallback rejection and
    /// capture-symbol diagnostics) instead of reading process-global config.
    pub fn runtime_policy(mut self, policy: SessionRuntimePolicy) -> Self {
        self.runtime_policy = policy;
        self
    }

    /// Select actual Host funding for optional executor header backing. Managed
    /// Engine callers must supply their existing Host/process capability.
    pub fn sibling_executor_storage(mut self, policy: SiblingStoragePolicy) -> Self {
        self.sibling_storage = Some(policy);
        self
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// Require admission before opening or mapping each unique external weight file.
    /// The mapping retains its returned lease until the final shared store is dropped.
    pub fn external_weight_mapping_admission(
        mut self,
        admission: std::sync::Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>,
    ) -> Self {
        self.external_mapping_admission = Some(admission);
        self
    }

    /// Share already-admitted external file mappings across sibling sessions in
    /// the same package while preserving `read_model_binary` limits, TextProto and ProtoJSON
    /// support, and provider-aware function loading.
    pub fn shared_external_mappings(
        mut self,
        shared: std::sync::Arc<std::sync::Mutex<nxrt_loader::WeightStore>>,
    ) -> Self {
        self.shared_external_mappings = Some(shared);
        self
    }

    /// Load the model from a file path, replacing any previously configured model source.
    pub fn model(mut self, path: impl AsRef<Path>) -> Self {
        self.model_source = Some(ModelSource::Path(path.as_ref().to_path_buf()));
        self
    }

    /// Transfer encoded model ownership without an unchecked intermediate copy,
    /// replacing any previously configured model source. Admission is applied
    /// at build time using the final configured limits.
    pub fn model_bytes(mut self, bytes: Vec<u8>) -> Self {
        self.model_source = Some(ModelSource::Bytes(bytes));
        self
    }

    /// Supply an already loaded graph and its original weight owners,
    /// replacing any previously configured model source.
    pub fn model_graph(
        self,
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
    ) -> Self {
        self.model_graph_in(graph, weights, Path::new("."))
    }

    /// Supply a bound graph and preserve its base directory for relative assets.
    pub fn model_graph_in(
        self,
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
    ) -> Self {
        self.prepared_model(PreparedSessionModel {
            graph,
            weights,
            model_dir: model_dir.to_owned(),
            model_path: None,
            metadata: ModelMetadata::default(),
        })
    }

    /// Supply a previously loaded model with its original directory and metadata,
    /// replacing any previously configured model source.
    pub fn prepared_model(mut self, model: PreparedSessionModel) -> Self {
        self.model_source = Some(ModelSource::Bound(model));
        self
    }

    /// Admit and load the model without shape specialization or EP compilation.
    /// Keep the same primary provider when building profiles so model-local
    /// function lowering stays consistent with its capability declaration.
    pub fn prepare_model(mut self) -> Result<PreparedSessionModel> {
        let providers = self.resolve_providers()?;
        self.load_model_source(&providers.primary)
    }

    /// Bind caller-built IR to named original GGUF/SafeTensors sources before
    /// the ordinary optimization/provider pipeline, replacing any previously
    /// configured model source. No ONNX file is produced. Mapping admission,
    /// load limits and execution resources remain those of this builder; no
    /// standalone/default provider is constructed here.
    pub fn model_graph_with_keyed_weights(
        mut self,
        graph: nxrt_ir::Graph,
        files: Vec<KeyedWeightFile>,
    ) -> Self {
        self.model_source = Some(ModelSource::Keyed { graph, files });
        self
    }
    /// Retain explicitly prepared native arenas throughout this session.
    /// Child plans borrow these same scopes without per-run/expert admission.
    /// This is retained capacity, not an automatic idle-return policy.
    ///
    /// Cold executor construction binds the final loaded `WeightStore` sources
    /// into a fresh context while preserving this context and its existing
    /// sources. Every mapped source with a recognized `ResourceMappingAdmission`
    /// receipt must share this resource domain, even if unused by the graph;
    /// foreign-domain receipts fail construction. Unknown/custom receipts are
    /// not certified and remain eligible for copying. Binding does not repeat
    /// mapping funding or add per-run admission.
    ///
    /// Compiled Device regions retain the bound scopes with the program.
    /// Independent invocations may outlive the session and keep the same
    /// scopes until their last use.
    pub fn execution_resources(
        mut self,
        resources: std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>,
    ) -> Self {
        self.execution_resources = Some(resources);
        self
    }

    /// Add a keyed GGUF or SafeTensors file for external initializers with no
    /// ONNX location. May be called more than once for a sharded weight set.
    pub fn keyed_weight_file(mut self, file: KeyedWeightFile) -> Self {
        self.keyed_weight_files.push(file);
        self
    }

    /// Set the provider selection policy, replacing any prior [`Self::device`],
    /// [`Self::execution_provider`], or [`Self::execution_providers`] call.
    pub fn execution_policy(mut self, policy: ExecutionPolicy) -> Self {
        self.execution_policy = policy;
        self
    }

    /// Auto-select a built-in provider for `pref`, replacing any previously
    /// configured explicit execution provider list. Built-in CUDA and ROCm
    /// prefer the whole graph, then certified mixed placement when eligible.
    pub fn device(mut self, pref: DevicePreference) -> Self {
        self.execution_policy = ExecutionPolicy::Auto(pref);
        self
    }

    /// Use an explicitly constructed execution provider, replacing any prior
    /// [`Self::device`] or [`Self::execution_providers`] selection.
    ///
    /// For an explicitly trusted Device plugin (including CUDA), bind a
    /// [`plugin_interop::StrictDevicePluginSpec`] to a CPU staging provider
    /// using [`PluginExecutionProvider::new`]. An exclusive plugin's load or
    /// claim failure does not
    /// select another provider. The session still exposes host-staged inputs
    /// and outputs, not resident allocations on the plugin's execution device.
    pub fn execution_provider(
        mut self,
        execution_provider: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
    ) -> Self {
        self.execution_policy =
            ExecutionPolicy::Explicit(ExecutionProviderOrder::new(execution_provider));
        self
    }

    /// Replace any prior device or provider selection with this ordered
    /// provider list.
    pub fn execution_providers(mut self, providers: ExecutionProviderOrder) -> Self {
        self.execution_policy = ExecutionPolicy::Explicit(providers);
        self
    }

    /// CPU provider used for heterogeneous CPU node placement and whole-session
    /// CPU fallback. Its configured factories/resources are shared with every
    /// executor sibling.
    pub fn cpu_fallback_provider(
        mut self,
        provider: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
    ) -> Self {
        self.cpu_fallback_provider = Some(provider);
        self
    }

    pub fn warmup(mut self, shapes: Vec<WarmupShape>) -> Self {
        self.warmup_shapes = shapes;
        self
    }

    /// Enable optional host-side `EPContext` disk caching in `dir`.
    ///
    /// When the primary provider is a [`PluginExecutionProvider`], `nxrt`
    /// hashes the specialized graph topology, resolved static shapes,
    /// initializers, and plugin options into a SHA-256 fingerprint, delegates
    /// compatibility validation (`ValidateCompiledModelCompatibilityInfo`) and
    /// binary serialization (`ep.context_enable=1` + `ep.context_file_path`)
    /// to the plugin EP, and reloads cached `*_ctx.onnx` files on subsequent
    /// runs. Reload checks the ordered source ports and restores varying axes
    /// before provider preparation. A mismatched interface triggers recompilation.
    pub fn ep_context_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.ep_context_cache_dir = Some(dir.into());
        self
    }

    /// Select the decoder-wide numeric precision (see [`DecodePrecision`]).
    /// Defaults to [`DecodePrecision::Model`] (graph as authored); selecting
    /// [`DecodePrecision::Fp16`] opts into the fp32→fp16 decode rewrite, which
    /// only takes effect on a GPU fp32-activation quantized decoder.
    pub fn decode_precision(mut self, precision: DecodePrecision) -> Self {
        self.decode_precision = precision;
        self
    }

    /// Join a general cross-session [`SharedWeightGroup`] so immutable weights
    /// (keyed by content [`WeightId`]), EP-compiled weight artifacts, and
    /// multi-graph shared binary contexts are deduplicated across arbitrary
    /// sibling sessions (prefill + decode, multi-context buckets, speculative
    /// draft + verify, LoRA/overlay siblings, or concurrent serving sessions).
    pub fn weight_sharing_group(mut self, group: &SharedWeightGroup) -> Self {
        self.weight_sharing_group = Some(group.clone());
        self
    }

    /// Optional profile label identifying this session within its
    /// [`SharedWeightGroup`] and on-disk [`EpContextGroupManifest`] (e.g.
    /// `"prefill-ar64"`, `"decode-ar1"`, `"ar128"`).
    pub fn weight_sharing_profile_name(mut self, name: impl Into<String>) -> Self {
        self.weight_sharing_profile_name = Some(name.into());
        self
    }

    /// Attach dynamic caller [`PlacementControl`] (hard region pins, EP
    /// exclusions, exclusive EP requirement, device byte ceilings, latency vs.
    /// memory bias, KV placement policy, and phase overrides).
    pub fn placement_control(mut self, control: PlacementControl) -> Self {
        self.placement_control = Some(control);
        self
    }

    /// Supply a calibrated [`PlacementCostModel`] used when evaluating
    /// [`Self::placement_control`] during session construction.
    pub fn placement_cost_model(mut self, cost_model: PlacementCostModel) -> Self {
        self.placement_cost_model = Some(cost_model);
        self
    }

    /// Select a complete Host cover from the explicitly configured providers'
    /// compiled offers, instead of assigning individual nodes. Uses any hard
    /// `placement_control` and `placement_cost_model` supplied to this builder.
    /// Selected offers retain their priced work through compilation.
    /// With a weight sharing group, eligible compilers join before discovery.
    /// Candidate covers share the session's immutable initializer backing.
    /// `admit_resources` checks memory and residency for complete alternatives
    /// before requesting missing lowered-work estimates or pricing. It must
    /// not compile, mutate providers, or reserve resources for a trial cover.
    /// With partial pins, discovery may retry around the pinned nodes if no
    /// complete cover reached `admit_resources`. A veto never triggers
    /// rediscovery. With mixing disabled, exhausting the trial budget reserves
    /// at most one extra trial per eligible provider whose exact whole offer
    /// has not been tried. Normal early stopping still applies.
    /// Inspect the result with `heterogeneous_plan` and `lowered_cover_cost`.
    pub fn compiled_host_placement(
        mut self,
        admit_resources: impl FnMut(&hetero::HeterogeneousPlan) -> Result<bool> + Send + Sync + 'static,
    ) -> Self {
        self.compiled_host_placement = Some(Box::new(admit_resources));
        self
    }

    /// Set a namespaced option. Unknown keys — and unknown values for a known
    /// key — are rejected at [`Self::build`].
    ///
    /// # Recognized options
    ///
    /// | Key                     | Values                       | Default  | Effect |
    /// |-------------------------|------------------------------|----------|--------|
    /// | `"ep.context_enable"`   | `"0"`/`"1"`/`"false"`/`"true"` | `"0"`  | Dump a `*_ctx.onnx` EPContext model after compile. |
    /// | `"ep.context_file_path"`| any path                     | `<orig>_ctx.onnx` | Output path for the generated context model. |
    /// | `"ep.context_embed_mode"`| `"0"` (external) / `"1"` (embed) | `"1"` | How the compiled blob is stored in each EPContext node. |
    ///
    /// Each provider prepares its own executable graph. Use ONNX tooling for explicit model conversion.
    pub fn option(mut self, key: &str, value: &str) -> Self {
        self.options.insert(key.to_string(), value.to_string());
        self
    }

    /// Parse every set session option in a single pass, rejecting any unknown
    /// key or unparseable value up front (no silent compat shim — an
    /// unrecognized key is a typo, never a no-op).
    ///
    /// * `"ep.context_enable"` → [`EpContextDumpConfig::enable`]
    ///   (`1`/`0`/`true`/`false`, case-insensitive).
    /// * `"ep.context_file_path"` → [`EpContextDumpConfig::file_path`] (an empty
    ///   value clears it back to the `<orig>_ctx.onnx` default).
    /// * `"ep.context_embed_mode"` → [`EpContextDumpConfig::embed_mode`]
    ///   (`0` external file / `1` embed; any other value is rejected).
    fn parse_options(options: &HashMap<String, String>) -> Result<EpContextDumpConfig> {
        let mut ctx = EpContextDumpConfig::default();
        for (key, value) in options {
            match key.as_str() {
                "ep.context_enable" => {
                    ctx.enable = parse_bool_option(key, value)?;
                }
                "ep.context_file_path" => {
                    // Empty/unset ⇒ None (fall back to `<orig>_ctx.onnx`).
                    ctx.file_path = if value.trim().is_empty() {
                        None
                    } else {
                        Some(PathBuf::from(value))
                    };
                }
                "ep.context_embed_mode" => {
                    ctx.embed_mode = parse_embed_mode(key, value)?;
                }
                // No compat shim: an unrecognized key is a typo, not a silent
                // no-op.
                _ => return Err(SessionError::UnknownOption { key: key.clone() }),
            }
        }
        Ok(ctx)
    }

    /// Load and validate the source, then prepare a private candidate
    /// for each selected provider or partition. Portable passes refresh
    /// shape information before the provider compiles new fused nodes.
    /// A declined ordered candidate leaves the next provider's source intact.
    ///
    /// Device selection keeps CPU as the default and selects CUDA only when
    /// explicitly requested in a CUDA-enabled build. "Compile" resolves a
    /// kernel per node into the shape-keyed cache.
    pub fn build(self) -> Result<InferenceSession> {
        self.build_prepared(None, ContextBuild::Source)
            .map(|(session, _)| session)
    }

    /// Restore a host-authorized ONNX wrapper against the configured source.
    /// The caller must independently match graph, weights, semantics and target
    /// and authenticate the wrapper and any plugin compatibility string together.
    /// This checks the source boundary and provider admission, not equivalence.
    /// A captured or explicit compatibility string requires a positive plugin
    /// verdict. If both are present they must match byte for byte.
    /// A rejected wrapper returns an error without silently compiling the source.
    pub fn build_with_embedded_ep_context(
        self,
        wrapper: &[u8],
        compatibility: Option<&str>,
    ) -> Result<InferenceSession> {
        self.build_prepared(
            None,
            ContextBuild::Embedded {
                wrapper,
                compatibility,
            },
        )
        .map(|(session, _)| session)
    }

    /// Lower proven ordinary matrix updates before optimization and compilation.
    /// The returned port layout belongs to this exact loaded graph; source
    /// WeightStore ownership and the original model I/O values are preserved.
    pub fn build_with_parameter_overlays(
        self,
        sources: &[nxrt_ir::parameter_overlay::ParameterSource],
    ) -> Result<(
        InferenceSession,
        Vec<nxrt_ir::parameter_overlay::ParameterInputLayout>,
    )> {
        self.build_prepared(Some(sources), ContextBuild::Source)
    }

    fn resolve_providers(&mut self) -> Result<ExecutionProviderOrder> {
        // EP selection is graph-independent (it only inspects the requested
        // device / explicit override), so resolve it *before* loading. The
        // loader then keeps a function-call node as an op — instead of inlining
        // it into its body — whenever this EP's claim gate reports a fused kernel
        // for it (the general "keep-as-op iff a kernel claims it, else inline"
        // policy). With no fused kernel the predicate declines and inlining is
        // byte-identical to the default path.

        let mut span = trace_span("session.select_execution_provider", "session");
        let providers = match std::mem::take(&mut self.execution_policy) {
            ExecutionPolicy::Explicit(providers) => providers,
            ExecutionPolicy::Auto(device) => {
                ExecutionProviderOrder::new(select_execution_provider(&device)?)
            }
        };
        let ep = &providers.primary;
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("provider", ep.name().to_string())
                    .with("device", ep.device_type().trace_name().into_owned())
                    .with("device_index", ep.device_id().index as u64),
            );
        }
        Ok(providers)
    }

    fn load_model_source(&mut self, provider: &Provider) -> Result<PreparedSessionModel> {
        let keep_as_op = |node: &nxrt_ir::Node,
                          opset: u64,
                          dtypes: &[nxrt_ir::DataType],
                          function: &nxrt_ir::onnx::FunctionProto,
                          has_local_calls: bool| {
            provider.retains_model_function(node, opset, dtypes, function, has_local_calls)
        };
        let (graph, weights, model_dir, model_path, metadata) = match self.model_source.take() {
            Some(ModelSource::Bound(mut model)) => {
                if !self.keyed_weight_files.is_empty() {
                    return Err(nxrt_loader::LoaderError::GraphBuild(
                            "model_graph(graph, store) already supplies bound weight owners and cannot also use keyed_weight_file; use model_graph_with_keyed_weights(graph, files) to bind unresolved initializers, or supply only the original bound store".into(),
                        ).into());
                }
                model.graph.refresh_model_function_specializations();
                return Ok(model);
            }
            Some(ModelSource::Keyed { graph, mut files }) => {
                files.append(&mut self.keyed_weight_files);
                let (graph, weights) = nxrt_loader::bind_graph_keyed_weights(
                    graph,
                    &files,
                    self.external_mapping_admission.clone(),
                    &self.load_limits,
                )?;
                (
                    graph,
                    weights,
                    PathBuf::from("."),
                    None,
                    ModelMetadata::default(),
                )
            }
            Some(ModelSource::Path(path)) => {
                let path = std::path::absolute(&path)
                    .map_err(|source| nxrt_loader::LoaderError::Io { path, source })?;
                // The EPContext load path resolves `embed_mode=0` external blob
                // paths relative to the model file's directory, so
                // retain it (same base dir the loader used for external data).
                let model_dir = path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                let bytes = nxrt_loader::read_model_binary(&path, &self.load_limits)?;
                let metadata = {
                    let mut span = trace_span("load.model_metadata", "load");
                    let metadata = model_metadata_from_bytes(&bytes, &self.load_limits)?;
                    if let Some(span) = span.as_mut() {
                        span.set_args(
                            Args::new()
                                .bytes(bytes.len() as u64)
                                .with("metadata_props", metadata.metadata_props.len() as u64),
                        );
                    }
                    metadata
                };
                let (g, w) = if let Some(shared) = &self.shared_external_mappings {
                    nxrt_loader::load_model_bytes_with_keyed_weights_filtered_and_shared_mappings(
                        &bytes,
                        &model_dir,
                        &self.keyed_weight_files,
                        &keep_as_op,
                        self.external_mapping_admission.clone(),
                        shared,
                        &self.load_limits,
                    )?
                } else {
                    nxrt_loader::load_model_bytes_with_keyed_weights_filtered(
                        &bytes,
                        &model_dir,
                        &self.keyed_weight_files,
                        &keep_as_op,
                        self.external_mapping_admission.clone(),
                        &self.load_limits,
                    )?
                };
                (g, w, model_dir, Some(path), metadata)
            }
            Some(ModelSource::Bytes(bytes)) => {
                let metadata = {
                    let mut span = trace_span("load.model_metadata", "load");
                    let metadata = model_metadata_from_bytes(&bytes, &self.load_limits)?;
                    if let Some(span) = span.as_mut() {
                        span.set_args(
                            Args::new()
                                .bytes(bytes.len() as u64)
                                .with("metadata_props", metadata.metadata_props.len() as u64),
                        );
                    }
                    metadata
                };
                let (g, w) = nxrt_loader::load_model_bytes_with_keyed_weights_filtered(
                    &bytes,
                    ".",
                    &self.keyed_weight_files,
                    &keep_as_op,
                    self.external_mapping_admission.clone(),
                    &self.load_limits,
                )?;
                (g, w, PathBuf::from("."), None, metadata)
            }
            None => return Err(SessionError::NoModelSource),
        };
        Ok(PreparedSessionModel {
            graph,
            weights,
            model_dir,
            model_path,
            metadata,
        })
    }

    // Both disk cache hits and explicitly supplied artifacts must retain
    // the caller's execution policy, funding and sibling resource ownership.
    fn context_builder(&self, providers: ExecutionProviderOrder) -> Self {
        let mut builder = Self::new()
            .execution_providers(providers)
            .load_limits(self.load_limits)
            .runtime_policy(self.runtime_policy)
            .warmup(self.warmup_shapes.clone());
        for (port, axis, extent) in &self.dimension_overrides {
            builder = builder.dimension_override(port.clone(), *axis, *extent);
        }
        if let Some(storage) = self.sibling_storage.clone() {
            builder = builder.sibling_executor_storage(storage);
        }
        if let Some(cpu) = self.cpu_fallback_provider.clone() {
            builder = builder.cpu_fallback_provider(cpu);
        }
        if let Some(group) = &self.weight_sharing_group {
            builder = builder.weight_sharing_group(group);
        }
        if let Some(profile_name) = &self.weight_sharing_profile_name {
            builder = builder.weight_sharing_profile_name(profile_name.clone());
        }
        builder.execution_resources = self.execution_resources.clone();
        builder.external_mapping_admission = self.external_mapping_admission.clone();
        builder
    }

    fn prepare_signature(
        &self,
        graph: &mut nxrt_ir::Graph,
        source: Option<&nxrt_ir::Graph>,
    ) -> Result<()> {
        // A provider rewrite or dead-code elimination must never silently drop
        // an experimental state requirement before its admission checks.
        state::require_portable(graph)?;
        executor::prepare_execution(graph)?;
        apply_dimension_overrides(graph, &self.dimension_overrides)?;
        if let Some(source) = source {
            epcontext_cache::restore_boundary(source, graph)?;
        } else {
            shape_specialization::declare_varying_extents(graph, &self.varying_boundary_extents)?;
        }
        Ok(())
    }

    fn build_prepared(
        mut self,
        sources: Option<&[nxrt_ir::parameter_overlay::ParameterSource]>,
        context: ContextBuild<'_>,
    ) -> Result<(
        InferenceSession,
        Vec<nxrt_ir::parameter_overlay::ParameterInputLayout>,
    )> {
        let ep_context_config = Self::parse_options(&self.options)?;
        if self.resolve_context.is_some() && !matches!(context, ContextBuild::Source) {
            return Err(nxrt_loader::LoaderError::EpContext(
                "two context sources configured, choose either a resolver or an explicit wrapper"
                    .into(),
            )
            .into());
        }
        if self.compiled_host_placement.is_some() {
            let unsupported = [
                (
                    !matches!(self.execution_policy, ExecutionPolicy::Explicit(_)),
                    "configure an explicit order of Host compilers",
                ),
                (
                    ep_context_config.enable || self.ep_context_cache_dir.is_some(),
                    "disable EPContext export and caching",
                ),
                (
                    self.runtime_policy.require_cuda,
                    "disable require_cuda for a Host-only cover",
                ),
                (
                    self.runtime_policy.log_growing_symbols,
                    "disable growing-symbol diagnostics for compiled Host covers",
                ),
                (
                    self.cpu_fallback_provider.is_some(),
                    "include any CPU compiler in the explicit provider order instead of configuring a separate fallback",
                ),
                (
                    self.sibling_storage.is_some(),
                    "omit sibling storage for a compiled Host cover",
                ),
                (
                    !self.varying_boundary_extents.is_empty(),
                    "use fixed Host boundary extents",
                ),
                (
                    sources.is_some_and(|sources| !sources.is_empty()),
                    "omit parameter overlays for a compiled Host cover",
                ),
            ];
            if let Some((_, reason)) = unsupported.into_iter().find(|&(blocked, _)| blocked) {
                return Err(SessionError::HeterogeneousExecutionUnsupported {
                    placement_summary: format!("compiled Host placement: {reason}"),
                });
            }
        }

        let allows_host_root = !ep_context_config.enable
            && !self.runtime_policy.require_cuda
            && !self.runtime_policy.log_growing_symbols
            && sources.is_none_or(|sources| sources.is_empty());
        let preparation = if ep_context_config.enable {
            PreparationOptions::Export
        } else if self.placement_cost_model.is_some()
            || self.compiled_host_placement.is_some()
            || self
                .placement_control
                .as_ref()
                .is_some_and(PlacementControl::fixes_source)
        {
            PreparationOptions::Fixed
        } else {
            PreparationOptions::Provider
        };
        let target_is_gpu = match &self.execution_policy {
            ExecutionPolicy::Auto(device) => device_preference_is_gpu(device),
            ExecutionPolicy::Explicit(order) => !order.primary.device_type().is_host_accessible(),
        };
        let providers = self.resolve_providers()?;
        let PreparedSessionModel {
            mut graph,
            weights,
            model_dir,
            model_path,
            metadata: model_metadata,
        } = self.load_model_source(&providers.primary)?;
        let restore = match context {
            ContextBuild::Restore(source) => Some(source),
            _ => None,
        };
        self.prepare_signature(&mut graph, restore)?;

        let parameter_inputs = if let Some(sources) = sources.filter(|sources| !sources.is_empty())
        {
            let names = nxrt_ir::parameter_overlay::resolve_parameter_sources(&graph, sources)?;
            let lowered =
                nxrt_ir::parameter_overlay::plan_parameter_overlays(graph, &names)?.lower()?;
            let (lowered, inputs) = lowered.into_parts();
            graph = lowered;
            inputs
        } else {
            Vec::new()
        };

        // Decoder precision rewrite (opt-in). Applied here — on the freshly
        // loaded graph, before the I/O signature (`IoMeta`) is computed and
        // before EP optimization — so the KV/logits buffers and the executor
        // graph agree on the rewritten dtype. A strict no-op for the default
        // `DecodePrecision::Model`, for non-GPU devices, and for any graph that
        // is not an fp32-activation quantized decoder, so the default path and
        // native fp16 models stay bit-identical.
        {
            let nodes_before = graph.num_nodes();
            let mut span = trace_span("session.fp16_decode", "session");
            fp16_decode::maybe_convert_decode_fp16(
                &mut graph,
                &weights,
                self.decode_precision,
                target_is_gpu,
            );
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("nodes_before", nodes_before as u64)
                        .with("nodes_after", graph.num_nodes() as u64)
                        .with("device_gpu", target_is_gpu),
                );
            }
        }

        // Select only after the effective tensor signature is known. The
        // inner wrapper builder never inherits the resolver. A miss leaves
        // the original placement and disk-cache choices intact.
        let allow_embedded = parameter_inputs.is_empty()
            && self.compiled_host_placement.is_none()
            && !ep_context_config.enable
            && self.ep_context_cache_dir.is_none();
        let admitted = self.resolve_stage_context(
            &graph,
            &weights,
            &providers.primary,
            context,
            allow_embedded,
        )?;
        let capture = if admitted.is_none()
            && let Some(sink) = self.capture_context.take()
        {
            Some(epcontext::StageCapture::new(
                sink,
                compute_stage_fingerprint(&graph, &weights)?,
            ))
        } else {
            None
        };
        // A persistent root retains its allocation owner. Sibling headers
        // are funded separately when a sibling is requested.
        let can_plan_controlled_regions = allows_host_root
            && self.sibling_storage.is_none()
            && capture.is_none()
            && self.cpu_fallback_provider.is_none()
            && self.varying_boundary_extents.is_empty()
            && self.ep_context_cache_dir.is_none()
            && admitted.is_none();

        // Required interchange lowering precedes source-coordinate placement.
        lower_ingress(&mut graph, &weights, !ep_context_config.enable)?;

        let mut providers = providers;
        let shared_weight_guard: Option<std::sync::Arc<SharedWeightSessionGuard>> =
            if let Some(group) = &self.weight_sharing_group {
                // Explicit Host cover discovery filters out excluded and
                // incompatible providers before attaching its actual issuers.
                if self.compiled_host_placement.is_none() {
                    for provider in std::iter::once(&providers.primary).chain(&providers.additional)
                    {
                        provider.attach_shared_weight_group(group)?;
                    }
                }
                let label = self
                    .weight_sharing_profile_name
                    .clone()
                    .or_else(|| {
                        model_path
                            .as_deref()
                            .and_then(Path::file_stem)
                            .and_then(|s| s.to_str())
                            .map(str::to_owned)
                    })
                    .unwrap_or_else(|| "session".to_owned());
                let guard = std::sync::Arc::new(group.attach_session(label));
                let mut deduplicated_inline: Vec<(
                    nxrt_ir::ValueId,
                    std::sync::Arc<nxrt_ir::TensorData>,
                )> = Vec::new();
                for (&vid, wref) in graph.initializers() {
                    if let Some(digest) = weights.content_digest(wref) {
                        let wid = WeightId::from_digest(digest);
                        let byte_len = weights.bytes(wref).map_or(0, |b| b.len());
                        let host_backing: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> =
                            match wref {
                                nxrt_ir::WeightRef::Inline(tensor) => {
                                    Some(std::sync::Arc::clone(tensor)
                                        as std::sync::Arc<dyn std::any::Any + Send + Sync>)
                                }
                                _ => weights.retained_bytes(wref).map(|tb| {
                                    std::sync::Arc::new(tb)
                                        as std::sync::Arc<dyn std::any::Any + Send + Sync>
                                }),
                            };
                        let reg = guard.register_weight(
                            wid,
                            wref.dtype(),
                            wref.dims().to_vec(),
                            byte_len,
                            host_backing,
                        );
                        // Rebind duplicate inline initializers to the group's
                        // canonical `Arc<TensorData>` so sibling sessions truly
                        // share one physical host allocation.
                        if reg.was_deduplicated
                            && matches!(wref, nxrt_ir::WeightRef::Inline(_))
                            && let Some(canonical_any) = reg.canonical_backing
                            && let Ok(canonical_tensor) =
                                canonical_any.downcast::<nxrt_ir::TensorData>()
                            && canonical_tensor.dtype == wref.dtype()
                            && canonical_tensor.dims == wref.dims()
                        {
                            deduplicated_inline.push((vid, canonical_tensor));
                        }
                    }
                }
                for (vid, canonical_tensor) in deduplicated_inline {
                    graph.set_initializer(vid, nxrt_ir::WeightRef::Inline(canonical_tensor));
                }
                Some(guard)
            } else {
                None
            };

        if let Some(admit_resources) = self.compiled_host_placement.take() {
            let mut session = self.build_compiled_host_cover(
                graph,
                weights,
                model_path.as_deref(),
                providers,
                admit_resources,
                shared_weight_guard,
            )?;
            session.model_metadata = model_metadata;
            session.ep_context_config = ep_context_config;
            warmup_configured_session(&mut session, &self.warmup_shapes)?;
            return Ok((session, parameter_inputs));
        }

        // Do not store transient residency pins on the public plan. Keep
        // them through provider preparation, including every early error.
        let (placement_plan, _placement_pins) = if let Some(control) = self.placement_control.take()
        {
            let candidates = placement_candidates(&providers);
            let mut planner = PlacementPlanner::new(candidates).with_control(control);
            if let Some(guard) = &shared_weight_guard {
                planner = planner.with_shared_weight_group(guard.group());
            }
            if let Some(cost_model) = self.placement_cost_model.take() {
                planner = planner.with_cost_model(cost_model);
            }
            let region_planning = placement::SessionRegionPlanning {
                resources: self.execution_resources.as_ref(),
                model_path: model_path.as_deref(),
                preparation,
            };
            let (plan, pins) = planner.plan_for_build(
                &graph,
                Some(&weights),
                &self.load_limits,
                can_plan_controlled_regions.then_some(region_planning),
            )?;
            (Some(plan), pins)
        } else {
            (None, Default::default())
        };

        let mut cache_writer = None;
        let mut pending_manifest_profile: Option<(PathBuf, String, EpContextProfileEntry)> = None;

        let plan_allows_primary_plugin_cache = placement_plan.as_ref().is_none_or(|plan| {
            plan.report
                .heterogeneous
                .node_placement
                .values()
                .all(|&ep| ep == nxrt_ep_api::EpId(0))
        });

        if let Some((compiled, owner)) = admitted {
            if !plan_allows_primary_plugin_cache || epcontext_cache::has_context(&graph) {
                return Err(nxrt_loader::LoaderError::EpContext(
                    "embedded restore requires an ordinary source on the primary provider, supply the original tensor graph and compatible placement".into()
                ).into());
            }
            let primary = providers
                .primary
                .as_any()
                .and_then(|any| any.downcast_ref::<PluginExecutionProvider>());
            if let Some(plugin) = primary {
                providers.primary = std::sync::Arc::new(plugin.without_ep_context_dump()?);
            }
            let (mut restored, _) = self
                .context_builder(providers)
                .model_graph(compiled, owner)
                .build_prepared(None, ContextBuild::Restore(&graph))?;
            restored.model_metadata = model_metadata;
            restored.placement_plan = placement_plan.map(|prepared| prepared.report);
            return Ok((restored, parameter_inputs));
        }

        if let Some(capture) = &capture {
            let Some(plugin) = providers
                .primary
                .as_any()
                .and_then(|any| any.downcast_ref::<PluginExecutionProvider>())
                .filter(|plugin| {
                    plan_allows_primary_plugin_cache
                        && !epcontext_cache::has_context(&graph)
                        && plugin.spec().contract().resident_binding().is_some()
                        && !plugin.has_ep_context_configuration()
                })
            else {
                return Err(nxrt_loader::LoaderError::EpContext(
                    "capture requires an ordinary source on one primary Device plugin with file export disabled".into()
                ).into());
            };
            providers.primary = std::sync::Arc::new(plugin.with_ep_context_capture(&capture.slot));
        }

        if let Some(cache_dir) = self.ep_context_cache_dir.as_deref()
            && plan_allows_primary_plugin_cache
            && parameter_inputs.is_empty()
            && !epcontext_cache::has_context(&graph)
            && let Some(plugin) = providers
                .primary
                .as_any()
                .and_then(|any| any.downcast_ref::<PluginExecutionProvider>())
            && plugin.spec().options().get("ep.context_enable") != Some("1")
            && let Ok(library) = plugin.library()
        {
            let cache = epcontext_cache::EpContextDiskCache::new(cache_dir);
            let key = compute_model_fingerprint(&graph, &weights, plugin.spec())?;
            let entry = cache.entry(&key);
            let make_manifest_profile =
                |target_path: &Path| -> Result<Option<(PathBuf, String, EpContextProfileEntry)>> {
                    let Some(group) = &self.weight_sharing_group else {
                        return Ok(None);
                    };
                    let profile_name = self
                        .weight_sharing_profile_name
                        .clone()
                        .unwrap_or_else(|| key.as_str()[..16].to_owned());
                    let weight_ids = epcontext_cache::collect_graph_weight_ids(&graph, &weights)?
                        .into_iter()
                        .map(|id| id.to_hex())
                        .collect();
                    let now_secs = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs());
                    Ok(Some((
                        cache_dir.to_path_buf(),
                        group.group_id().to_owned(),
                        EpContextProfileEntry {
                            profile_name,
                            cache_key: key.clone(),
                            ctx_onnx_path: target_path.to_path_buf(),
                            compat_path: epcontext_cache::compat_sidecar_path(target_path),
                            plugin_provider: plugin.spec().provider_name().to_owned(),
                            weight_ids,
                            added_at_unix_secs: now_secs,
                        },
                    )))
                };
            let reader = entry.try_read();
            if reader.is_some()
                && let epcontext_cache::EpContextCacheLookup::Hit(ctx_path) = cache.lookup(
                    &key,
                    Some(library),
                    plugin.spec().registration(),
                    plugin.spec().device_type(),
                )
                && let Ok(reload_ep) = plugin.without_ep_context_dump()
            {
                let mut reload_providers = providers.clone();
                reload_providers.primary = std::sync::Arc::new(reload_ep);
                let reload_builder = self.context_builder(reload_providers).model(&ctx_path);
                if let Ok((mut cached_session, _)) =
                    reload_builder.build_prepared(None, ContextBuild::Restore(&graph))
                {
                    // The wrapper describes the compiled graph, not the caller's model.
                    cached_session.model_metadata = model_metadata;
                    cached_session.placement_plan = placement_plan.map(|prepared| prepared.report);
                    if let Some((dir, group_id, profile_entry)) = make_manifest_profile(&ctx_path)?
                    {
                        let manifest_cache = epcontext_cache::EpContextDiskCache::new(dir);
                        manifest_cache.register_group_profile(&group_id, profile_entry, None)?;
                    }
                    return Ok((cached_session, parameter_inputs));
                }
            }
            // Release the read lease before attempting replacement. Another
            // user of the entry can finish undisturbed while we compile locally.
            if let Some(writer) = reader.and_then(|guard| guard.try_replace()) {
                cache_writer = Some(writer);
                pending_manifest_profile = make_manifest_profile(&entry.ctx_onnx_path)?;
                let dump_ep = plugin
                    .with_ep_context_cache_target(&entry.ctx_onnx_path)
                    .map_err(SessionError::Ep)?;
                providers.primary = std::sync::Arc::new(dump_ep);
            }
        }

        let original_weights = std::sync::Arc::clone(&weights);
        let mut session = InferenceSession::from_parts_with_model_path(
            graph,
            weights,
            &model_dir,
            model_path,
            ep_context_config,
            model_metadata,
            SessionExecutionConfig {
                try_host_root: allows_host_root,
                preparation,
                load_limits: self.load_limits,
                runtime_policy: self.runtime_policy,
                sibling_storage: self.sibling_storage,
                providers,
                fallback_provider: self.cpu_fallback_provider,
                execution_resources: self.execution_resources,
                shared_weights: shared_weight_guard,
                placement_plan,
            },
        )?;
        if let Some((cache_dir, group_id, profile_entry)) = pending_manifest_profile
            && profile_entry.ctx_onnx_path.is_file()
        {
            let cache = epcontext_cache::EpContextDiskCache::new(cache_dir);
            cache.register_group_profile(&group_id, profile_entry, None)?;
        }
        drop(cache_writer);
        // Packed overlay capabilities are published only after the actual
        // provider has compiled the base without expanding its original matrix.
        for ports in &parameter_inputs {
            for (original, compiled) in ports.compiled_packed_sources(session.graph())? {
                original_weights
                    .validate_shared_backing(original, session.exec.weights(), compiled)
                    .map_err(|source| SessionError::ParameterBaseOwner {
                        parameter: ports.parameter().name().to_owned(),
                        source,
                    })?;
            }
        }
        warmup_configured_session(&mut session, &self.warmup_shapes)?;
        if let Some(capture) = capture {
            capture.finish(session.graph(), &self.load_limits)?;
        }
        Ok((session, parameter_inputs))
    }

    fn build_compiled_host_cover(
        &mut self,
        mut graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_path: Option<&Path>,
        providers: ExecutionProviderOrder,
        admit_resources: HostCoverAdmission,
        shared_weights: Option<std::sync::Arc<SharedWeightSessionGuard>>,
    ) -> Result<InferenceSession> {
        executor::prepare_execution(&mut graph)?;
        graph.normalize_domains();
        nxrt_loader::validate_model_for_native_execution(&graph)?;
        let mut control = self.placement_control.take().unwrap_or_default();
        let model = self.placement_cost_model.take().unwrap_or_default();
        let candidates = placement_candidates(&providers);
        let resources = self.execution_resources.take();
        let mut incompatible = Vec::new();
        if let Some(resources) = &resources {
            for candidate in &candidates {
                if !control.excluded_eps.contains(&candidate.ep)
                    && let Err(error) = resources.validate_provider(candidate.provider.as_ref())
                {
                    control.excluded_eps.insert(candidate.ep);
                    incompatible.push(format!("EpId({}): {error}", candidate.ep.0));
                }
            }
        }
        let with_resource_context = |error| {
            if incompatible.is_empty() {
                return error;
            }
            let detail = incompatible.join("; ");
            match error {
                SessionError::HeterogeneousExecutionUnsupported { placement_summary } => {
                    SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "{placement_summary}. Incompatible resources: {detail}"
                        ),
                    }
                }
                SessionError::Internal(reason) => {
                    SessionError::Internal(format!("{reason}. Incompatible resources: {detail}"))
                }
                error => error,
            }
        };
        let offers = hetero::HostRegionOffers::query_for_providers(
            std::sync::Arc::new(graph),
            weights,
            model_path,
            candidates,
            &self.load_limits,
            hetero::HostOfferConstraints::Resolve {
                control: control.clone(),
                shared_weights: shared_weights.as_deref(),
            },
            PreparationOptions::Fixed,
            |_, _| true,
        )
        .map_err(&with_resource_context)?;
        let allow_split = session_build::hetero_placement_env_enabled(true);
        let selected = offers
            .search_with_policy(model, control, allow_split, true, admit_resources)
            .map_err(with_resource_context)?;
        selected.build_session(resources, shared_weights)
    }
}

fn placement_candidates(providers: &ExecutionProviderOrder) -> Vec<EpCandidate> {
    std::iter::once(&providers.primary)
        .chain(&providers.additional)
        .enumerate()
        .map(|(index, provider)| {
            EpCandidate::from_provider(nxrt_ep_api::EpId(index as u32), provider.clone())
        })
        .collect()
}

fn warmup_configured_session(session: &mut InferenceSession, shapes: &[WarmupShape]) -> Result<()> {
    if !shapes.is_empty() {
        let mut span = trace_span("session.warmup", "session");
        session.warmup(shapes)?;
        if let Some(span) = span.as_mut() {
            span.set_args(Args::new().with("shape_count", shapes.len() as u64));
        }
    }
    Ok(())
}

/// Whether a [`DevicePreference`] targets a GPU / accelerator (non-host) device.
/// Used to gate GPU-only graph rewrites such as the fp16 decode precision mode.
fn device_preference_is_gpu(preference: &DevicePreference) -> bool {
    match preference {
        DevicePreference::Gpu { .. } => true,
        DevicePreference::Explicit { device_type, .. } => !device_type.is_host_accessible(),
        DevicePreference::Auto | DevicePreference::Cpu => false,
    }
}

fn select_execution_provider(
    preference: &DevicePreference,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    match preference {
        // The zero-configuration default does not probe or select a GPU.
        DevicePreference::Auto | DevicePreference::Cpu => session_build::auto_detect_cpu_ep(),
        DevicePreference::Explicit {
            device_type: DeviceType::Cpu,
            index: 0,
        } => session_build::auto_detect_cpu_ep(),
        DevicePreference::Gpu { index } => cuda_execution_provider(index.unwrap_or(0)),
        DevicePreference::Explicit {
            device_type: DeviceType::Cuda,
            index,
        } => cuda_execution_provider(*index),
        #[cfg(target_os = "linux")]
        DevicePreference::Explicit {
            device_type: DeviceType::Rocm,
            index,
        } => amdgpu_plugin_provider(*index),
        DevicePreference::Explicit { device_type, index } => {
            Err(SessionError::ExecutionProviderUnavailable(format!(
                "{device_type:?}:{index} is not implemented by nxrt-session"
            )))
        }
    }
}

#[cfg(target_os = "linux")]
fn amdgpu_plugin_provider(
    index: u32,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    use crate::plugin_interop::amdgpu::{
        AMDGPU_ORDINAL_OPTION, AMDGPU_PROVIDER_NAME, discover_amdgpu_plugin_library,
    };
    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
        StrictDevicePluginSpec,
    };

    let library = discover_amdgpu_plugin_library()?;
    let options = PluginSessionOptions::new([(
        format!("nxrt.pre_factory.{AMDGPU_ORDINAL_OPTION}"),
        index.to_string(),
    )])?;
    // SAFETY: Explicit ROCm selection loads the trusted first-party image from
    // the installation, whose HIP transfers and kernels complete synchronously.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            library,
            None,
            AMDGPU_PROVIDER_NAME,
            DeviceType::Rocm,
            options,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Static,
        )
    }?;
    let provider = PluginExecutionProvider::new(spec, session_build::auto_detect_cpu_ep()?)?
        .prefer_probed_mixed_device_placement(index);
    Ok(std::sync::Arc::new(provider))
}

/// Dynamically discover and wrap `nxrt-ep-cuda` as an
/// [`nxrt_ep_api::ExecutionProvider`] without statically linking
/// `nxrt-ep-cuda`.
///
/// Forwards registered wheel search roots (`set_cuda_plugin_search_paths`),
/// the target GPU `ordinal`, an optional [`nxrt_ep_api::offload::DeviceOffloadPolicy`],
/// and an optional host [`nxrt_memory_governor::MemoryGovernor`] via
/// `nxrt_ep_query_extensions_v1` (`configure` + `create_governed_factory`).
pub fn load_cuda_plugin_provider(
    ordinal: u32,
    offload_policy: Option<nxrt_ep_api::offload::DeviceOffloadPolicy>,
    governor: Option<std::sync::Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>>,
    cpu: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    use crate::plugin_interop::cuda;
    use nxrt_ep_api::abi::{
        GovernedDeviceMemory, PluginDeviceEnumeration, PluginDeviceFactory, PluginSessionOptions,
    };

    let library = cuda::discover_cuda_plugin_library()?;
    let entries: Vec<(String, String)> =
        cuda::cuda_plugin_pre_factory_pairs(ordinal, offload_policy)
            .map_err(|error| SessionError::ExecutionProviderUnavailable(error.to_string()))?
            .into_iter()
            .map(|(key, value)| (format!("nxrt.pre_factory.{key}"), value))
            .collect();
    let options = PluginSessionOptions::new(entries)?;
    let factory = match governor {
        Some(gov) => {
            let governed = GovernedDeviceMemory::new(ordinal, gov).map_err(|error| {
                SessionError::ExecutionProviderUnavailable(format!(
                    "cannot bind governed CUDA plugin memory on device {ordinal}: {error}"
                ))
            })?;
            PluginDeviceFactory::Governed(governed)
        }
        None => PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
    };
    // SAFETY: `discover_cuda_plugin_library` resolved a local first-party CUDA
    // plugin image (or explicit absolute `NXRT_CUDA_EP_LIB` override).
    // `staged_device` preserves CPU fallback for unclaimed operators while
    // dispatching claimed subgraphs on CUDA.
    let spec = unsafe {
        nxrt_ep_api::abi::NativePluginSpec::staged_device(
            library,
            None,
            "cuda_ep",
            nxrt_ir::DeviceType::Cuda,
            options,
            factory,
        )
    }?;
    let provider = PluginExecutionProvider::new(spec, cpu)?;
    Ok(std::sync::Arc::new(provider))
}

#[cfg(feature = "cuda")]
fn cuda_execution_provider(
    index: u32,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    use crate::plugin_interop::cuda;
    use nxrt_ep_api::abi::{GovernedDeviceMemory, PluginDeviceGeometry};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};
    use std::sync::Arc;

    if nxrt_ep_api::offload::DeviceOffloadPolicy::from_env().enabled {
        return Err(SessionError::ExecutionProviderUnavailable(format!(
            "CUDA:{index} uses the strict Device plugin, which requires resident weights; disable CUDA weight offload or select CPU explicitly"
        )));
    }
    let library = cuda::discover_cuda_plugin_library()?;
    let unavailable = |reason: &dyn std::fmt::Display| {
        SessionError::ExecutionProviderUnavailable(format!(
            "CUDA:{index} could not open the Device memory budget for plugin '{}': {reason}; verify the NVIDIA driver and device ordinal or select CPU explicitly",
            library.display(),
        ))
    };
    let ordinal = i32::try_from(index).map_err(|error| unavailable(&error))?;
    let info = nxrt_cuda_memory::cudart::device_memory_info(ordinal)
        .map_err(|error| unavailable(&error))?;
    if info.total_bytes == 0 {
        return Err(unavailable(&"the driver reported zero total VRAM"));
    }
    let ledger =
        LeaseLedger::new_for_device(DeviceKey::device(index), info.free_bytes as u64, 0, 0);
    let memory = GovernedDeviceMemory::new(index, Arc::new(LedgerGovernor::new(ledger)))
        .map_err(|error| unavailable(&error))?;
    // SAFETY: discovery selects the trusted first-party CUDA plugin image.
    let spec =
        unsafe { cuda::configured_device_spec(library, memory, PluginDeviceGeometry::Static) }?;
    let provider = PluginExecutionProvider::new(spec, session_build::auto_detect_cpu_ep()?)?;
    // The existing Device envelope is also the upper limit on one region's
    // scratch. Every live allocation still goes through that same governor.
    Ok(Arc::new(
        provider.prefer_mixed_device_placement(info.free_bytes),
    ))
}

#[cfg(not(feature = "cuda"))]
fn cuda_execution_provider(
    index: u32,
) -> Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    Err(SessionError::ExecutionProviderUnavailable(format!(
        "CUDA:{index} requires nxrt-session's `cuda` feature and the CUDA-enabled plugin; rebuild and install the plugin or select CPU explicitly"
    )))
}

fn model_metadata_from_bytes(
    bytes: &[u8],
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<ModelMetadata> {
    let model = nxrt_loader::proto::decode_model(bytes, limits)?;
    Ok(ModelMetadata {
        ir_version: model.ir_version,
        producer_name: model.producer_name,
        producer_version: model.producer_version,
        domain: model.domain,
        model_version: model.model_version,
        doc_string: (!model.doc_string.is_empty()).then_some(model.doc_string),
        graph_name: model.graph.map(|graph| graph.name).unwrap_or_default(),
        metadata_props: model
            .metadata_props
            .into_iter()
            .map(|entry| (entry.key, entry.value))
            .collect(),
    })
}

/// Parse a boolean-ish session-option value. Accepts `1`/`0` and
/// `true`/`false` (case-insensitive), mirroring how ORT's C API treats its
/// `int`-typed `ep.context_enable` flag while also allowing the textual form.
/// Any other value is a typo, surfaced as [`SessionError::InvalidOption`].
fn parse_bool_option(key: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(SessionError::InvalidOption {
            key: key.to_string(),
            value: value.to_string(),
            expected: "0, 1, true, false".to_string(),
        }),
    }
}

/// Parse the `ep.context_embed_mode` option: `0` = external sidecar
/// file, `1` = embed the blob inline. Any other value is rejected with
/// [`SessionError::InvalidOption`].
fn parse_embed_mode(key: &str, value: &str) -> Result<u8> {
    match value.trim() {
        "0" => Ok(0),
        "1" => Ok(1),
        _ => Err(SessionError::InvalidOption {
            key: key.to_string(),
            value: value.to_string(),
            expected: "0, 1".to_string(),
        }),
    }
}

fn lower_ingress(
    graph: &mut nxrt_ir::Graph,
    weights: &std::sync::Arc<nxrt_loader::WeightStore>,
    allow_opset_bump: bool,
) -> Result<()> {
    if !graph
        .nodes()
        .values()
        .any(|n| n.domain() == "com.microsoft" && n.op_type != "EPContext")
        || graph.validate().is_err()
    {
        return Ok(());
    }
    let pass = nxrt_optimizer::MicrosoftDomainLowering::with_config(
        nxrt_optimizer::MicrosoftDomainLoweringConfig {
            allow_opset_bump,
            ..Default::default()
        },
    );
    let ctx =
        nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(std::sync::Arc::new(
            nxrt_executor::WeightStoreInitializerResolver(weights.clone()),
        ));
    nxrt_optimizer::run_passes(graph, &[Box::new(pass)], &ctx)?;
    Ok(())
}

impl PreparationOptions {
    fn normalize_validate_source(self, graph: &mut nxrt_ir::Graph) -> Result<()> {
        graph.normalize_domains();
        if self != Self::Export {
            nxrt_loader::validate_native_source(graph)?;
        } else {
            nxrt_loader::validate_model_for_native_execution(graph)?;
        }
        Ok(())
    }

    fn pass_context(
        self,
        weights: &std::sync::Arc<nxrt_loader::WeightStore>,
    ) -> nxrt_ir::graph_rewrite::PassContext {
        let mut ctx = nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(
            std::sync::Arc::new(nxrt_executor::WeightStoreInitializerResolver(
                weights.clone(),
            )),
        );
        if self == Self::Fixed {
            ctx = ctx.with_required_only();
        }
        if self == Self::Export {
            ctx = ctx.with_serializable_graph().with_preserved_opsets();
        }
        ctx
    }
}

/// Coarse traffic phase selected by a BlockQuantizedMoE observer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockQuantizedMoeTrafficPhase {
    Load,
    Warmup,
    Prefill,
    Decode,
}

/// Request identity used to arm session-owned BlockQuantizedMoE traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQuantizedMoeTrafficConfig {
    pub request_id: u32,
}

/// One explicit phase snapshot from the production device record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockQuantizedMoeTrafficSnapshot {
    pub phase: BlockQuantizedMoeTrafficPhase,
    pub request_id: u32,
    pub traffic: nxrt_ep_api::BlockQuantizedMoeTraffic,
}

/// Exclusive session/request owner for FreeToken-style BlockQuantizedMoE
/// observability. The borrow prevents arm/disarm from racing execution, while
/// captured graphs retain the exact immutable device record they reference.
///
/// ```compile_fail
/// # use nxrt_session::{
/// #     BlockQuantizedMoeTrafficConfig, InferenceSession,
/// # };
/// # fn concurrent_reconfiguration(session: &mut InferenceSession) {
/// let observer = session
///     .observe_block_quantized_moe_traffic(BlockQuantizedMoeTrafficConfig {
///         request_id: 1,
///     })
///     .unwrap();
/// let _ = session.run_with_device_bindings(&[], &mut []);
/// drop(observer);
/// # }
/// ```
pub struct BlockQuantizedMoeTrafficObserver<'a> {
    plan: &'a mut session_plan::SessionPlan,
    inputs: &'a [IoMeta],
    phase: BlockQuantizedMoeTrafficPhase,
    request_id: u32,
    active: bool,
}

fn validate_warmup_shapes(inputs: &[IoMeta], shapes: &[WarmupShape]) -> Result<()> {
    for ws in shapes {
        if !inputs.iter().any(|m| m.name == ws.input_name) {
            return Err(SessionError::InputNotFound {
                name: ws.input_name.clone(),
            });
        }
    }
    Ok(())
}

impl BlockQuantizedMoeTrafficObserver<'_> {
    // Only the counters belong to the selected executor. Use the session
    // plan for every execution, workspace request and graph operation.
    fn counters(&mut self) -> Result<&mut executor::Executor> {
        self.plan
            .require_persistent_mut("BlockQuantizedMoE traffic observation")
    }

    pub fn reset_phase(&mut self, phase: BlockQuantizedMoeTrafficPhase) -> Result<()> {
        let counters = self.counters()?;
        counters.finish_device_validation_boundary()?;
        counters.reset_block_quantized_moe_traffic()?;
        self.phase = phase;
        Ok(())
    }

    pub fn snapshot(&mut self) -> Result<BlockQuantizedMoeTrafficSnapshot> {
        let counters = self.counters()?;
        counters.finish_device_validation_boundary()?;
        let traffic = counters.snapshot_block_quantized_moe_traffic()?;
        Ok(BlockQuantizedMoeTrafficSnapshot {
            phase: self.phase,
            request_id: self.request_id,
            traffic,
        })
    }

    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<WorkspacePreparationReport> {
        self.plan
            .prepare_with_device_bindings(inputs, bindings, None)
    }

    pub fn warmup(&mut self, shapes: &[WarmupShape]) -> Result<()> {
        validate_warmup_shapes(self.inputs, shapes)?;
        self.plan.warmup(None)
    }

    pub fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.plan.run_with_device_bindings(inputs, bindings)
    }

    pub fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        self.plan.try_capture_with_device_bindings(inputs, bindings)
    }

    pub fn replay_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphReplayResult> {
        self.plan.replay_device_graph(bindings)
    }

    pub fn reset_device_graph(&mut self) -> Result<bool> {
        self.plan.reset_device_graph()
    }

    pub fn finish(mut self) -> Result<()> {
        self.cleanup()
    }

    fn cleanup(&mut self) -> Result<()> {
        let counters = self.counters()?;
        let validation = counters.finish_device_validation_boundary();
        let disarm = counters.disarm_block_quantized_moe_traffic();
        if disarm.is_ok() {
            self.active = false;
        }
        match (validation, disarm) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error.into()),
            (Err(validation), Err(disarm)) => Err(SessionError::Internal(format!(
                "BlockQuantizedMoE observer validation failed: {validation}; cleanup also failed: \
                 {disarm}"
            ))),
        }
    }
}

impl Drop for BlockQuantizedMoeTrafficObserver<'_> {
    fn drop(&mut self) {
        if self.active
            && let Err(error) = self.cleanup()
        {
            eprintln!(
                "[nxrt-session] BlockQuantizedMoE observer drop observed a cleanup \
                 failure after attempting validation and graph-safe disarm: {error}"
            );
        }
    }
}

/// A loaded model ready to run inference.
/// Loaded, executable inference session.
///
/// Executor artifact authority is private to the native runtime and cannot be
/// named through the session API:
///
/// ```compile_fail
/// use nxrt_session::executor::ExecutorArtifactConfig;
/// ```
pub struct InferenceSession {
    inputs: Vec<IoMeta>,
    outputs: Vec<IoMeta>,
    model_metadata: ModelMetadata,
    exec: session_plan::SessionPlan,
    runtime_policy: SessionRuntimePolicy,
    /// Decode-specialized sibling executor whose single-trip recurrent `Scan`
    /// bodies are inlined into the parent graph (Inc-1b PR-2). Built lazily and
    /// only when [`InferenceSession::enable_decode_inline`] is called on a model
    /// that is on the hybrid single-trip Scan path; `None` otherwise (the
    /// default), so no sibling heap backing or header grant exists until an
    /// eligible plan is actually built. It
    /// shares `exec`'s `Arc<WeightStore>` and `Arc<dyn ExecutionProvider>`, so a
    /// decode step routed to it binds the identical persistent state buffers.
    decode_inline_exec: Option<sibling_storage::OwnedSibling>,
    /// Private verification context, allocated lazily. Direct captures
    /// use the Verify slot. Routed recordings belong to execution lanes.
    verify_exec: Option<sibling_storage::OwnedSibling>,
    /// EPContext dump config parsed from the `ep.context_*` session options.
    /// Drives [`InferenceSession::export_ep_context`]; disabled by
    /// default so an ordinary session never touches the dump path.
    ep_context_config: EpContextDumpConfig,
    sibling_storage: Option<SiblingStoragePolicy>,
    /// RAII membership handle keeping this session's references in its
    /// [`SharedWeightGroup`] alive until the session drops.
    shared_weights: Option<std::sync::Arc<SharedWeightSessionGuard>>,
    /// Explicit inspectable [`PlacementPlan`] when built with
    /// [`SessionBuilder::placement_control`].
    placement_plan: Option<PlacementPlan>,
    lowered_cover_cost: Option<LoweredCoverCost>,
}

fn io_meta(graph: &nxrt_ir::Graph, values: &[nxrt_ir::ValueId]) -> Vec<IoMeta> {
    values
        .iter()
        .map(|&vid| {
            let v = graph.value(vid);
            IoMeta {
                name: v.name.clone().unwrap_or_default(),
                dtype: v.dtype(),
                shape: v.shape().to_vec(),
            }
        })
        .collect()
}

impl InferenceSession {
    /// Borrow declared initial codecs without mutating live kernel progression.
    /// This is a reset/cold-owner boundary, not an implicit per-request reseed.
    pub fn visit_initial_node_execution_states(
        &self,
        mut visitor: impl FnMut(
            &NodeExecutionStatePath,
            &dyn nxrt_ep_api::NodeRunState,
        ) -> NodeStateVisitResult,
    ) -> Result<()> {
        if self.decode_inline_exec.is_some() || self.verify_exec.is_some() {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "initial node state requires explicit sibling provenance; implement a complete logical-node inventory before resetting this session".into(),
            });
        }
        self.exec.visit_initial_node_execution_states(&mut visitor)
    }
    /// Borrow every semantic node-state codec under exclusive session access.
    /// The visitor admits and supplies its own payload/undo storage; this method
    /// does not allocate serialized buffers or certify a full workflow snapshot.
    /// Provider inventory is resolved before invoking the first visitor.
    pub fn visit_node_execution_states(
        &mut self,
        mut visitor: impl FnMut(
            &NodeExecutionStatePath,
            &dyn nxrt_ep_api::NodeRunState,
        ) -> NodeStateVisitResult,
    ) -> Result<()> {
        if self.decode_inline_exec.is_some() || self.verify_exec.is_some() {
            return Err(SessionError::UnsupportedExecutionState {
                reason: "node execution-state access requires explicit sibling provenance; disable inline/verify executors or supply a complete shared logical-node inventory before capture or restore".into(),
            });
        }
        self.exec.visit_node_execution_states(&mut visitor)
    }
    /// Original canonical initializer owners, independent of optimized graph
    /// liveness. Sharing this store retains existing mapping grants and inline
    /// payloads; it does not admit additional payload allocations.
    pub fn initializer_store(&self) -> &std::sync::Arc<nxrt_loader::WeightStore> {
        self.exec.weights()
    }

    /// Primary entry point: load a model with auto device detection.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::builder().model(path).build()
    }

    /// Load a model from an in-memory buffer.
    pub fn load_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::builder().model_bytes(bytes).build()
    }

    /// Build a session directly from an in-memory IR [`Graph`](nxrt_ir::Graph).
    ///
    /// Initializer bytes are read from the graph's inline [`WeightRef`](nxrt_ir::WeightRef)s, so no
    /// on-disk model or weight store is required. Useful for programmatically
    /// constructed graphs and tests.
    pub fn from_graph(mut graph: nxrt_ir::Graph) -> Result<Self> {
        let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
        let providers = ExecutionProviderOrder::new(session_build::auto_detect_cpu_ep()?);
        lower_ingress(&mut graph, &weights, true)?;
        // No on-disk model: `embed_mode=0` external EPContext blobs resolve
        // relative to the current directory (consistent with the loader's
        // in-memory `base_dir` default).
        Self::from_parts(
            graph,
            weights,
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                try_host_root: true,
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers,
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
    }

    /// Build a session from an in-memory IR [`Graph`](nxrt_ir::Graph)
    /// with a caller-supplied execution provider and weight store.
    ///
    /// Like [`Self::from_graph`] but lets the caller choose the execution
    /// provider (e.g. a native CUDA EP) and supply the [`WeightStore`](nxrt_loader::WeightStore) whose
    /// mmap backs the graph's initializer [`WeightRef`](nxrt_ir::WeightRef)s. This is how the MTP
    /// draft LM-head projection reuses the target model's already-loaded int4
    /// `MatMulNBits` initializers zero-copy on the native CUDA EP, without
    /// re-exporting a sidecar or dequantising the weight host-side.
    /// `fallback` supplies the initialized CPU provider and its session resources;
    /// `None` selects the standalone CPU defaults if fallback is needed.
    pub fn from_graph_with_provider(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        provider: std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>,
        fallback: Option<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>>,
    ) -> Result<Self> {
        Self::from_graph_with_providers(
            graph,
            weights,
            model_dir,
            ExecutionProviderOrder::new(provider),
            fallback,
        )
    }

    /// Build a session from in-memory IR with explicitly ordered native providers.
    ///
    /// The ordered path prefers a whole-graph provider. Supported static graphs
    /// can otherwise split across providers unless `NXRT_HETERO=0`.
    pub fn from_graph_with_providers(
        mut graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        providers: ExecutionProviderOrder,
        fallback: Option<Provider>,
    ) -> Result<Self> {
        lower_ingress(&mut graph, &weights, true)?;
        Self::from_parts(
            graph,
            weights,
            model_dir,
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                try_host_root: true,
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers,
                fallback_provider: fallback,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
    }

    fn from_parts(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        ep_context_config: EpContextDumpConfig,
        model_metadata: ModelMetadata,
        execution: SessionExecutionConfig,
    ) -> Result<Self> {
        Self::from_parts_with_model_path(
            graph,
            weights,
            model_dir,
            None,
            ep_context_config,
            model_metadata,
            execution,
        )
    }

    fn from_parts_with_model_path(
        graph: nxrt_ir::Graph,
        weights: std::sync::Arc<nxrt_loader::WeightStore>,
        model_dir: &Path,
        model_path: Option<PathBuf>,
        ep_context_config: EpContextDumpConfig,
        model_metadata: ModelMetadata,
        execution: SessionExecutionConfig,
    ) -> Result<Self> {
        let SessionExecutionConfig {
            try_host_root,
            preparation,
            load_limits,
            runtime_policy,
            sibling_storage,
            providers,
            fallback_provider,
            execution_resources,
            shared_weights,
            placement_plan,
        } = execution;
        // Establish the canonical-domain invariant for programmatically built
        // graphs (the loader already normalizes at proto-materialization time):
        // the default ONNX domain is `""`, never `"ai.onnx"`. The executor and
        // validators rely on this, comparing `domain.is_empty()` directly.
        let mut graph = graph;
        executor::prepare_execution(&mut graph)?;
        {
            let mut span = trace_span("session.normalize_validate", "session");
            preparation.normalize_validate_source(&mut graph)?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("nodes", graph.num_nodes() as u64)
                        .with("values", graph.values().len() as u64),
                );
            }
        }

        let (inputs, outputs) = {
            let mut span = trace_span("session.io_meta", "session");
            let inputs = io_meta(&graph, graph.inputs());
            let outputs = io_meta(&graph, graph.outputs());
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("inputs", inputs.len() as u64)
                        .with("outputs", outputs.len() as u64),
                );
            }
            (inputs, outputs)
        };
        // Native providers bind graph-local kernels before placement. Plugin
        // providers restore their own nodes while compiling the candidate.
        let ep = &providers.primary;
        if ep.handles_ep_context_in_custom_passes() {
            // A filename passed to a plugin cannot represent a pinned package mapping.
            if weights.is_package_backed() {
                epcontext::require_embedded(&graph)?;
            }
            epcontext::validate_ep_context_nodes_before_plugin(&graph, model_dir)?;
        } else {
            let eps: [(nxrt_ep_api::EpId, &dyn nxrt_ep_api::ExecutionProvider); 1] =
                [(nxrt_ep_api::EpId(0), ep.as_ref())];
            let mut span = trace_span("session.epcontext_restore", "session");
            nxrt_executor::bind_ep_context_nodes(
                &mut graph,
                model_dir,
                &weights,
                &eps,
                shared_weights.as_deref(),
            )?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("provider", ep.name().to_string())
                        .with("model_dir", model_dir.display().to_string()),
                );
            }
        }

        let mut exec = {
            let mut span = trace_span("session.executor_build", "session");
            let exec = crate::session_build::build_ordered(
                graph,
                weights,
                providers,
                fallback_provider,
                execution_resources,
                runtime_policy,
                preparation,
                ep_context_config.enable,
                &load_limits,
                model_path,
                shared_weights.clone(),
                placement_plan.as_ref().map(|p| &p.report.heterogeneous),
                try_host_root,
            )?;
            if let Some(span) = span.as_mut() {
                span.set_args(Args::new().with("cache_entries", exec.cache_stats().entries as u64));
            }
            exec
        };
        let placement_plan = match (placement_plan, exec.routed_mut()) {
            (Some(prepared), Some((routing, _))) => {
                routing.publish_placement(prepared)?;
                None
            }
            (prepared, _) => prepared.map(|p| p.report),
        };
        Ok(Self {
            // A complete Device region retains the caller's strict policy.
            runtime_policy: runtime_policy
                .with_require_cuda(runtime_policy.require_cuda && !exec.has_host_partitions()),
            sibling_storage,
            ep_context_config,
            shared_weights,
            placement_plan,
            ..Self::with_plan(exec, inputs, outputs, model_metadata)
        })
    }

    pub(crate) fn from_region_plan(exec: session_plan::SessionPlan) -> Self {
        let graph = exec.graph();
        let inputs = io_meta(graph, graph.inputs());
        let outputs = io_meta(graph, graph.outputs());
        Self::with_plan(exec, inputs, outputs, ModelMetadata::default())
    }

    fn with_plan(
        exec: session_plan::SessionPlan,
        inputs: Vec<IoMeta>,
        outputs: Vec<IoMeta>,
        model_metadata: ModelMetadata,
    ) -> Self {
        Self {
            inputs,
            outputs,
            model_metadata,
            exec,
            runtime_policy: SessionRuntimePolicy::default(),
            decode_inline_exec: None,
            sibling_storage: None,
            verify_exec: None,
            ep_context_config: EpContextDumpConfig::default(),
            shared_weights: None,
            placement_plan: None,
            lowered_cover_cost: None,
        }
    }

    /// Return the [`SharedWeightGroup`] this session participates in, if any.
    pub fn weight_sharing_group(&self) -> Option<&SharedWeightGroup> {
        self.shared_weights
            .as_deref()
            .map(SharedWeightSessionGuard::group)
    }

    /// Return the inspectable assignment and estimates from the placement
    /// planner. A routed program reports the same compiled cover as
    /// [`Self::heterogeneous_plan`]. Explicit compiled Host placement
    /// uses that view and [`Self::lowered_cover_cost`] instead.
    /// Restoring an EPContext preserves the original source assignment
    /// because the cached wrapper uses a different graph.
    pub fn placement_plan(&self) -> Option<&PlacementPlan> {
        self.placement_plan
            .as_ref()
            .or_else(|| self.exec.routing()?.placement_plan())
    }

    /// The estimates used to choose this compiled Host cover, when present.
    pub fn lowered_cover_cost(&self) -> Option<&LoweredCoverCost> {
        self.lowered_cover_cost.as_ref()
    }

    /// Start a configuration builder.
    pub fn builder() -> SessionBuilder {
        SessionBuilder::new()
    }

    /// Visit directly managed resident/shared primary-executor handles without
    /// allocating a collection. Mixed plans have no primary executor and report
    /// no handles here. This is not a complete arena/kernel/provider or
    /// sibling-executor inventory. Borrowed/unmanaged handles are omitted; do
    /// not infer an allocation's absence or residency solely from this view.
    pub fn visit_primary_managed_buffers<'a>(
        &'a self,
        mut visitor: impl FnMut(SessionBufferAllocation<'a>),
    ) {
        // Region-local ValueIds cannot be reported as source graph values.
        if let Some(exec) = self.exec.single() {
            exec.visit_primary_managed_buffers(&mut visitor);
        }
    }

    /// Run inference with named inputs, returning the graph outputs in order.
    pub fn run(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<Tensor>> {
        self.exec.run(inputs)
    }

    /// Run with contiguous host bytes whose owner remains borrowed until return.
    /// Applies the same alignment, immutable-use, dtype and shape guards as
    /// `run`; padding is excluded and input aliases are removed on unwind too.
    /// Uses ordinary storage planning: executor-owned input staging may remain
    /// allocated across calls. This differs from `run_scoped_host_inputs`, whose
    /// eligible Host inputs enter the invocation-scoped external-binding path.
    /// Mixed plans validate every input before dispatch and borrow the same
    /// views for each region. Graph outputs always own their storage.
    pub fn run_host_inputs(&mut self, inputs: &[(&str, HostTensorRef<'_>)]) -> Result<Vec<Tensor>> {
        self.exec.run_host_inputs(inputs)
    }

    /// Execute with invocation-scoped Host inputs. Eligible aligned read-only
    /// inputs become external loans and do not resize executor-owned input
    /// staging. Inputs also published as graph outputs retain the existing
    /// owned-staging fallback. Every loan ends on return, error or unwind;
    /// scoped addresses cannot enter capture/replay or pinned workspace lanes.
    /// Requires tensor outputs and synchronous Host access wherever an input
    /// is lent directly. Compiled Device regions upload into private storage.
    pub fn run_scoped_host_inputs(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.exec.run_scoped_host_inputs(inputs)
    }

    /// Check the loaded storage/inventory and exact Host funding without
    /// executing inputs, allocating an arena or issuing a reservation.
    pub fn validate_temporary_host_arena(
        &self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
    ) -> Result<()> {
        self.exec.validate_temporary_host_arena(funding)
    }
    /// Prepare a bounded synchronous Host storage transaction. Preserve
    /// every participating region's activation containers by move.
    /// Semantic KV/RNG state must be restored separately by its complete owner.
    pub fn begin_temporary_host_arena(
        &mut self,
        funding: &nxrt_ep_api::resources::ResourceFunding,
        maximum_runs: usize,
    ) -> Result<HostArenaTicket> {
        self.exec.begin_temporary_host_arena(funding, maximum_runs)
    }
    /// Retire transaction-issued backing and restore original live storage.
    /// Unborrowed idle blocks may be reissued and physically released. A failed
    /// provider cleanup permanently invalidates reuse and retains real ownership.
    pub fn finish_temporary_host_arena(&mut self, ticket: HostArenaTicket) -> Result<()> {
        self.exec.finish_temporary_host_arena(ticket)
    }
    pub fn run_in_temporary_host_arena(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        ticket.0.execute(self.exec.instance_id(), || {
            self.exec.run_scoped_host_inputs(inputs)
        })
    }
    pub fn run_in_temporary_host_arena_with_device_bindings(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        ticket.0.execute(self.exec.instance_id(), || {
            self.exec
                .run_scoped_host_inputs_with_device_bindings(inputs, bindings)
        })
    }
    /// Reject semantic writes while storage retirement is unresolved.
    pub fn ensure_original_host_arena(&self) -> Result<()> {
        self.exec.ensure_original_host_arena()
    }

    /// Attach the shared runtime trace context. When enabled, the executor opens
    /// one span per executed op so kernels can attach kernel-variant and
    /// capture-rejection reasons to a live span. Defaults to a disabled no-op
    /// context, so untraced runs pay only a single relaxed atomic load per op.
    pub fn set_trace_context(&mut self, trace: nxrt_tracer::TraceContext) {
        self.exec.set_trace_context(trace);
    }

    /// Run inference and preserve tensor, map, or sequence outputs.
    pub fn run_outputs(&mut self, inputs: &[(&str, &Tensor)]) -> Result<Vec<SessionOutput>> {
        self.exec.run_outputs(inputs)
    }

    /// Run with tensor inputs and explicitly declared, typed Host maps.
    pub fn run_outputs_with_maps(
        &mut self,
        inputs: &[(&str, &Tensor)],
        maps: &[(&str, &map_sequence::MapValue)],
    ) -> Result<Vec<SessionOutput>> {
        self.exec.run_outputs_with_maps(inputs, maps)
    }

    /// F5 Stage 1 decode-plan memo activity counters `(primed, rebuilt, replayed,
    /// ineligible)` over this session's lifetime. `replayed > 0` after a decode
    /// run proves the memo actually engaged on the real (persistent-KV-binding)
    /// path; the coordinator's on-model A/B reads this to reject a vacuous pass.
    pub fn decode_memo_counts(&self) -> (u64, u64, u64, u64) {
        self.exec
            .native_regions()
            .map(|exec| exec.decode_memo_counts())
            .fold((0, 0, 0, 0), |(a, b, c, d), (w, x, y, z)| {
                (a + w, b + x, c + y, d + z)
            })
    }

    /// F5 Stage 2 view-plan activity counters `(views_reused, dispatch_elided)`
    /// over this session's lifetime. Both `> 0` after a decode run prove the
    /// invariant zero-copy view reuse and pure-view dispatch elision actually
    /// fired on the real path (not a vacuous pass); an on-model A/B reads this
    /// alongside [`Self::decode_memo_counts`].
    pub fn decode_view_plan_counts(&self) -> (u64, u64) {
        self.exec
            .native_regions()
            .map(|exec| exec.decode_view_plan_counts())
            .fold((0, 0), |(a, b), (x, y)| (a + x, b + y))
    }

    /// Most recent activation-memory planner measurement. Mixed plans have
    /// independent region lifetimes and no whole-plan measurement.
    ///
    /// Populated only by measured top-level eager runs, after concrete shapes
    /// and zero-copy view aliases are known. Stage-2 replay and nested runs skip
    /// re-planning and leave the last measured result. The planner's
    /// `naive_bytes` is an upper-bound activation-owner baseline, not the
    /// executor's exact current allocation behavior (in-place aliases and
    /// sequences can allocate less).
    pub fn activation_memory_plan_stats(&self) -> Option<ActivationMemoryPlanStats> {
        self.exec.single()?.activation_memory_plan_stats()
    }

    /// How many times the single-trip `Scan` inline dual-path
    /// (`NXRT_SCAN_INLINE_SINGLE_TRIP`) engaged over this session's
    /// lifetime. `> 0` after a decode run proves the runtime `trip_count == 1`
    /// inline path actually fired (not a silently gated-out pass); an on-model
    /// flag-on/flag-off A/B reads this alongside the token stream to prove the
    /// dual-path is both engaged and byte-exact.
    pub fn scan_inline_single_trip_count(&self) -> u64 {
        self.exec
            .native_regions()
            .map(|exec| exec.scan_inline_single_trip_count())
            .sum()
    }

    /// Run with persistent device allocations supplying graph inputs and,
    /// optionally, aliasing graph outputs. Bound outputs are returned as `None`
    /// because their bytes remain resident in the caller-owned allocation.
    /// Allocate each binding through this session or a sibling sharing its
    /// provider instance. Read-only Host inputs can also use a certified
    /// sharing peer outside capture. Matching device IDs alone are insufficient.
    /// On a routed plan, inputs must have a single consuming Host region
    /// and outputs must be terminal.
    /// An alias in that region requires [Self::prepare_host_alias]. Each binding needs
    /// its full static extent and stays borrowed until the region completes.
    pub fn run_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.exec.run_with_device_bindings(inputs, bindings)
    }

    /// Synchronously loan eligible read-only Host inputs while retaining actual
    /// caller-owned device I/O allocations (including in-place KV). Captures of
    /// loaned inputs share their borrow; misaligned/movable-output inputs use
    /// owned staging. Temporary addresses never enter graph capture signatures
    /// or survive return/error/unwind. Compiled Device readers use their
    /// ordinary owned uploads. Bound ports still require a compatible writer.
    pub fn run_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_scoped_host_inputs_with_device_bindings(inputs, bindings)
    }

    /// Run with compact loans for certified terminal KV outputs and original
    /// retained Host history. All other outputs keep ordinary metadata.
    pub fn run_host_inputs_with_retained_kv_tails(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_with_caller_sized_kv_tails(inputs, bindings, pairs, positions, true, None)
    }

    /// Evidence-only synchronous run with exact draft-shaped loans for named,
    /// certified terminal K/V outputs on caller-sized plugin partitions. Other
    /// outputs retain the ordinary caller-sized shape and allocation contract.
    #[cfg(feature = "staged-kv-tail-test-probe")]
    #[doc(hidden)]
    pub fn run_host_inputs_with_caller_sized_kv_tails_for_test(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
        pairs: &[(&str, &str)],
        positions: &str,
    ) -> Result<DeviceBindingOutputs> {
        self.exec
            .run_with_caller_sized_kv_tails(inputs, bindings, pairs, positions, false, None)
    }

    /// Arm production BlockQuantizedMoE traffic before capture and hold
    /// exclusive session ownership through all observed phases.
    pub fn observe_block_quantized_moe_traffic(
        &mut self,
        config: BlockQuantizedMoeTrafficConfig,
    ) -> Result<BlockQuantizedMoeTrafficObserver<'_>> {
        self.exec.ensure_original_host_arena()?;
        let armed = self
            .exec
            .run_identity("BlockQuantizedMoE traffic observation", |exec| {
                Ok(exec.arm_block_quantized_moe_traffic(config.request_id)?)
            })?;
        if armed == 0 {
            return Err(SessionError::Internal(
                "session has no prepared BlockQuantizedMoE kernel to observe".into(),
            ));
        }
        Ok(BlockQuantizedMoeTrafficObserver {
            plan: &mut self.exec,
            inputs: &self.inputs,
            phase: BlockQuantizedMoeTrafficPhase::Load,
            request_id: config.request_id,
            active: true,
        })
    }

    /// Reserve known metadata workspace bounds without launching kernels. Inspect
    /// Complete versus Deferred; unresolved demand is admitted at actual eager
    /// dispatch, and neither report grants capture readiness.
    /// Both execution and preparation reject duplicate or conflicting input
    /// owners. Direct preparation can use partial feeds for metadata bounds.
    /// Routed plans validate the full source invocation. Serial regions on
    /// the same synchronous provider share each lifetime peak. Independent
    /// lanes contribute separate capacity. For Device scratch certification,
    /// use [SessionExecutionLane::prepare_with_device_bindings].
    pub fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<WorkspacePreparationReport> {
        self.exec
            .prepare_with_device_bindings(inputs, bindings, None)
    }

    pub fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<Option<nxrt_memory_governor::MappedGrowthGrant>> {
        Ok(self
            .exec
            .memory_owner()
            .prepare_mapped_growth(bytes, role)?)
    }

    pub fn release_mapped_growth(&self, bytes: u64, role: nxrt_memory_api::MemoryRole) {
        self.exec.memory_owner().release_mapped_growth(bytes, role);
    }

    /// Locations of graph nodes that declare owned kernel workspace.
    pub fn workspace_node_locations(&self) -> &[String] {
        self.exec.workspace_node_locations()
    }

    /// Prepare a sibling that inlines single-trip recurrent Scan bodies.
    /// Returns false when no eligible Scan exists. The original and rebuilt
    /// plans must both prove all mutable state travels through explicit ports.
    /// A hidden generator or unknown inventory leaves the original plan intact.
    pub fn enable_decode_inline(&mut self) -> Result<bool> {
        if self.decode_inline_exec.is_none() {
            self.decode_inline_exec = session_build::build_decode_inline_sibling(
                &mut self.exec,
                self.runtime_policy,
                self.sibling_storage.as_ref(),
            )?;
        }
        Ok(self.decode_inline_exec.is_some())
    }

    /// Whether a decode-inline sibling executor is built and ready to run.
    pub fn decode_inline_ready(&self) -> bool {
        self.decode_inline_exec.is_some()
    }

    /// Run one decode step through the decode-inline sibling executor (eager),
    /// binding the identical persistent device buffers `bindings` supplies so
    /// recurrent-state continuity across the prefill→decode boundary is
    /// preserved. Only valid for a **single-trip** (scan-axis
    /// extent 1) decode step: the caller must route any extent≠1 step to
    /// [`Self::run_with_device_bindings`] (the main exec) instead — the
    /// decode-inline graph is specialized to one iteration and would otherwise
    /// run a wrongly-collapsed graph.
    ///
    /// Errors if [`Self::enable_decode_inline`] has not built a sibling.
    pub fn run_decode_inline_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "decode-inline executor requested but not built; call enable_decode_inline first"
                    .into(),
            )
        })?;
        exec.run_with_device_bindings(inputs, bindings)
    }

    /// Scoped Host-input counterpart of the eager decode-inline entry point.
    /// It preserves the same persistent KV/state owners and never captures a
    /// temporary Host address. Enable the sibling before choosing this API.
    pub fn run_decode_inline_host_inputs_with_device_bindings(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| SessionError::Internal("decode-inline scoped Host executor is not built; call enable_decode_inline before selecting this entry point".into()))?;
        exec.run_scoped_host_inputs_with_device_bindings(inputs, bindings)
    }

    /// Inc-1b PR-3: capture-record one decode step of the **decode-inline
    /// sibling** into a device graph (`cohaagen-inc1b-pr3-scope.md`, bucket-A).
    /// Mirrors [`Self::try_capture_with_device_bindings`] but drives the sibling
    /// executor instead of the main one, so the inlined-body ops fold into the
    /// CUDA graph exactly like any other kernel — the same segmenter/warm-seeded
    /// machinery, no #443/#543 shared-capture-code change. The sibling shares the
    /// main executor's `Arc<dyn ExecutionProvider>` (one EP graph slot + one
    /// capture-error latch), so callers MUST keep the main decode capture machine
    /// dormant while routing single-token decode here (no double-capture).
    ///
    /// Errors if [`Self::enable_decode_inline`] has not built a sibling.
    pub fn try_capture_decode_inline_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "decode-inline capture requested but no sibling built; call enable_decode_inline first"
                    .into(),
            )
        })?;
        exec.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Replay the decode-inline sibling's installed device graph. Mirrors
    /// [`Self::replay_device_graph`] on the sibling executor.
    ///
    /// Errors if [`Self::enable_decode_inline`] has not built a sibling.
    pub fn replay_decode_inline_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphReplayResult> {
        let exec = self.decode_inline_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "decode-inline replay requested but no sibling built; call enable_decode_inline first"
                    .into(),
            )
        })?;
        exec.replay_device_graph(bindings)
    }

    /// Invalidate the decode-inline sibling's installed device graph (before
    /// reset, KV-bucket growth, shape change, or binding destruction). A no-op
    /// returning `false` when no sibling has been built. Because the sibling
    /// shares the main executor's EP, the underlying EP graph + capture-error
    /// latch are also cleared by [`Self::reset_device_graph`]; this additionally
    /// clears the sibling executor's host-side capture schedule so it re-warms
    /// rather than replaying a stale graph.
    pub fn reset_decode_inline_device_graph(&mut self) -> Result<bool> {
        match self.decode_inline_exec.as_deref_mut() {
            Some(exec) => exec.reset_device_graph(),
            None => Ok(false),
        }
    }

    /// Number of captured device-graph segments installed by the most recent
    /// [`Self::try_capture_decode_inline_with_device_bindings`] call on the
    /// sibling (`0` when no sibling, or nothing captured; `>= 1` once the
    /// inlined body folds; `>= 2` when eager seams split it). Backs the PR-3
    /// capture-engagement test.
    pub fn decode_inline_captured_graph_segment_count(&self) -> usize {
        self.decode_inline_exec
            .as_deref()
            .and_then(|plan| plan.single())
            .map(|exec| exec.captured_segment_count())
            .unwrap_or(0)
    }

    /// Structured segment boundaries from the sibling's most recent capture (one
    /// entry per eager seam node between captured segments, with its seam kind and
    /// `CaptureSupport` decline reason). Empty for a whole-subgraph capture or no
    /// sibling.
    pub fn decode_inline_capture_segmentation(&self) -> &[CaptureDecline] {
        self.decode_inline_exec
            .as_deref()
            .and_then(|plan| plan.single())
            .map(|exec| exec.capture_segmentation())
            .unwrap_or(&[])
    }

    /// Prepare private execution resources for speculative verification.
    /// Both the primary and rebuilt plans must prove that all mutable
    /// state is explicit. Direct executors use the Verify graph slot.
    /// Routed plans share the selected region schedule and stateless Device
    /// calls. Use distinct input and output bindings for updates, since
    /// in-place approvals belong to the original writer.
    /// Repeated calls reuse the same prepared context.
    pub fn enable_verify_sibling(&mut self) -> Result<bool> {
        if self.verify_exec.is_none() {
            let mut sibling = session_build::build_verify_sibling(
                &mut self.exec,
                self.runtime_policy,
                self.sibling_storage.as_ref(),
            )?;
            sibling.pin_fixed_capacity_kv_capture_symbols();
            self.verify_exec = Some(sibling);
        }
        Ok(self.verify_exec.is_some())
    }

    /// Whether the verify-dedicated sibling executor is built and ready to run.
    pub fn verify_sibling_ready(&self) -> bool {
        self.verify_exec.is_some()
    }

    /// Execute one verify step with the sibling's private workspace.
    /// Requires [Self::enable_verify_sibling]. Routed plans validate each
    /// binding against the corresponding writer in this context.
    pub fn run_verify_sibling_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        let exec = self.verify_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "verify sibling requested but not built; call enable_verify_sibling first".into(),
            )
        })?;
        exec.run_with_device_bindings(inputs, bindings)
    }

    /// Try to record one verification step after [Self::enable_verify_sibling].
    /// Routed plans return [DeviceGraphCaptureResult::NotCapturable] before
    /// executing the step. Use [Self::execution_lanes_with_verify] to retain
    /// eligible region recordings across interleaved runs.
    pub fn try_capture_verify_sibling_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        let exec = self.verify_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "verify sibling capture requested but no sibling built; call enable_verify_sibling first".into(),
            )
        })?;
        exec.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Replay the verify-dedicated sibling's installed `Verify`-slot device graph.
    /// Only [`DeviceGraphReplayResult::NotExecuted`] permits an eager retry.
    /// Errors if
    /// [`Self::enable_verify_sibling`] has not built a sibling.
    pub fn replay_verify_sibling_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphReplayResult> {
        let exec = self.verify_exec.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(
                "verify sibling replay requested but no sibling built; call enable_verify_sibling first".into(),
            )
        })?;
        exec.replay_device_graph(bindings)
    }

    /// Invalidate the verify-dedicated sibling's installed device graph. A no-op
    /// returning `false` when no sibling has been built.
    pub fn reset_verify_sibling_device_graph(&mut self) -> Result<bool> {
        match self.verify_exec.as_deref_mut() {
            Some(exec) => exec.reset_device_graph(),
            None => Ok(false),
        }
    }

    /// Number of captured device-graph segments installed by the most recent
    /// verify-sibling capture (`0` when no sibling or nothing captured).
    pub fn verify_sibling_captured_graph_segment_count(&self) -> usize {
        self.verify_exec
            .as_deref()
            .and_then(|plan| plan.single())
            .map(|exec| exec.captured_segment_count())
            .unwrap_or(0)
    }

    /// Allocate through the region that consumes this input. See
    /// [Self::run_with_device_bindings] for restrictions on routed plans.
    pub fn allocate_device_binding(
        &self,
        input_name: impl Into<String>,
        output_name: Option<impl Into<String>>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        let input_name = input_name.into();
        let output_name = output_name.map(Into::into);
        let exec = self.exec.binding_executor(
            Some(input_name.as_str()),
            output_name.as_deref(),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_binding(
            input_name,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Allocate a fixed-stride persistent binding. An empty `input_name`
    /// creates an output-only binding whose logical output may be a subshape of
    /// the capture-stable physical allocation.
    pub fn allocate_device_binding_fixed_strides(
        &self,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        let input_name = input_name.into();
        let output_name = output_name.into();
        let exec = self.exec.binding_executor(
            (!input_name.is_empty()).then_some(input_name.as_str()),
            Some(output_name.as_str()),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_binding_fixed_strides(
            input_name,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Allocate a persistent binding whose virtual allocation is larger than
    /// the shape currently exposed to kernels.
    ///
    /// Lazy device allocators use `committed_ranges` to map only the parts that
    /// are live. Eager allocators preserve the old behaviour and commit the
    /// whole allocation, so callers must gate memory-sensitive use on
    /// [`InferenceSession::commits_on_demand`].
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_device_binding_committed(
        &self,
        input_name: impl Into<String>,
        output_name: Option<impl Into<String>>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
        allocation_bytes: usize,
        committed_ranges: Vec<std::ops::Range<usize>>,
    ) -> Result<DeviceIoBinding> {
        let input_name = input_name.into();
        let output_name = output_name.map(Into::into);
        let exec = self.exec.binding_executor(
            Some(input_name.as_str()),
            output_name.as_deref(),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_binding_committed(
            input_name,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
            allocation_bytes,
            committed_ranges,
        )?)
    }

    /// Bind a persistent buffer the **caller** allocated on this session's
    /// execution device.
    ///
    /// [`Self::allocate_device_binding`] has the execution provider allocate,
    /// which puts the bytes outside any budget kept elsewhere. This entry point
    /// is for the opposite arrangement: a memory manager owns the allocation and
    /// lends it to the session, so device memory can be leased, pooled, or
    /// migrated by code this crate knows nothing about.
    ///
    /// The session **borrows**; dropping the binding does not free the buffer.
    ///
    /// # Safety
    ///
    /// * `ptr` must be non-null, on this session's device, correctly aligned,
    ///   and at least `len_bytes` long; `len_bytes` must cover
    ///   `physical_shape` (this part is checked and reported).
    /// * The allocation must outlive the returned binding and every run that
    ///   reads or writes it, including a captured device graph that recorded
    ///   its address.
    /// * Nothing else may write to the memory while the binding is live.
    pub unsafe fn device_binding_from_external_memory(
        &self,
        spec: crate::tensor::ExternalMemorySpec,
    ) -> Result<DeviceIoBinding> {
        let exec = self.exec.binding_executor(
            spec.bind_input.then_some(spec.input_name.as_str()),
            spec.output_name.as_deref(),
            spec.dtype,
            &spec.physical_shape,
            &spec.logical_shape,
        )?;
        // SAFETY: delegated to this function's contract.
        unsafe { Ok(exec.device_binding_from_external_memory(spec)?) }
    }

    /// Allocate a persistent buffer for a graph output without also binding it
    /// as an input.
    pub fn allocate_device_output_binding(
        &self,
        output_name: impl Into<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        let output_name = output_name.into();
        let exec = self.exec.binding_executor(
            None,
            Some(output_name.as_str()),
            dtype,
            &physical_shape,
            &logical_shape,
        )?;
        Ok(exec.allocate_device_output_binding(
            output_name,
            dtype,
            physical_shape,
            logical_shape,
        )?)
    }

    /// Execute once while recording the kernel launches into a device graph.
    ///
    /// `NotCapturable` declines this step before execution, so callers may retry
    /// eagerly with the same inputs and bindings. Routed plans decline here
    /// because their Device recordings belong to [Self::execution_lane].
    /// Errors, including unresolved prior submissions, grant no retry.
    pub fn try_capture_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        self.exec.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Replay the installed device graph after the caller has refreshed any
    /// persistent scalar inputs. Only [`DeviceGraphReplayResult::NotExecuted`]
    /// permits an eager retry. A retired graph may have completed this step.
    /// On error, discard the result and propagate the failure.
    pub fn replay_device_graph(
        &mut self,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphReplayResult> {
        self.exec.replay_device_graph(bindings)
    }

    /// Invalidate the installed device graph before reset, rewind, shape change,
    /// or binding destruction. Routed plans check outstanding completion
    /// and return `false` because no session-owned graph was installed.
    pub fn reset_device_graph(&mut self) -> Result<bool> {
        self.exec.reset_device_graph()
    }

    /// Which captured-graph slot the main executor currently drives.
    pub fn main_exec_graph_slot(&self) -> DeviceGraphSlot {
        self.exec
            .single()
            .map_or(DeviceGraphSlot::Primary, |exec| exec.graph_slot())
    }

    /// Route the **main** executor's CUDA-graph capture/replay/reset to the given
    /// slot. The main executor defaults to [`DeviceGraphSlot::Primary`]; native
    /// MTP self-speculative decode retargets it to [`DeviceGraphSlot::Verify`]
    /// around each fixed M=k+1 verify forward so that forward captures/replays
    /// into an independent slot, then switches back to `Primary` for the M=1
    /// decode. Because the executor now holds **per-slot** host capture state,
    /// the switch is a pure retarget — it does NOT reset the other slot's
    /// installed graph — so `Primary` (M=1) and `Verify` (M=k+1) graphs coexist
    /// and each replays across steps.
    ///
    /// Safe to leave at Primary (the default) for every non-MTP path, which keeps
    /// greedy byte-identical: all main-exec graph calls then route to the same
    /// single slot they always did.
    pub fn set_main_exec_graph_slot(&mut self, slot: DeviceGraphSlot) -> Result<()> {
        Ok(self
            .exec
            .require_persistent_mut("device-graph slot selection")?
            .set_graph_slot(slot)?)
    }

    /// Whether all Native regions of this session retain their workspace
    /// across runs. An opaque Device-only plan has no Native workspace.
    pub fn main_exec_workspace_lane_pinned(&self) -> bool {
        let mut regions = self.exec.native_regions();
        !regions.as_slice().is_empty() && regions.all(|region| region.workspace_lane_pinned())
    }

    /// Pin or unpin the Native workspace lanes across runs. Pinning keeps the
    /// workspace peaks available between calls and can increase live memory.
    /// It does not pin sibling sessions or opaque Device captures.
    pub fn set_main_exec_pin_workspace_lane(&mut self, pin: bool) {
        for region in self.exec.native_regions_mut() {
            region.set_pin_workspace_lane(pin);
        }
    }

    /// Pin the fixed-capacity KV sequence-axis symbols CONSTANT so CUDA-graph
    /// capture ADMITS the attention nodes (`GroupQueryAttention` in particular)
    /// instead of vetoing each as a growing-seq eager seam. Returns the total
    /// number of symbols pinned across this session's executors.
    ///
    /// Call this ONLY once the engine has bound fixed-capacity, device-resident
    /// KV (physical `[.., max_len, ..]`, valid length read on-device) and CUDA
    /// graphs are enabled — see
    /// [`executor::Executor::pin_fixed_capacity_kv_capture_symbols`] for the full
    /// correctness argument. A growing/paged KV decoder must NOT call this.
    pub fn pin_fixed_capacity_kv_capture_symbols(&mut self) -> usize {
        let mut pinned = self.exec.pin_fixed_capacity_kv_capture_symbols();
        if let Some(inline) = self.decode_inline_exec.as_deref_mut() {
            pinned += inline.pin_fixed_capacity_kv_capture_symbols();
        }
        if let Some(verify) = self.verify_exec.as_deref_mut() {
            pinned += verify.pin_fixed_capacity_kv_capture_symbols();
        }
        pinned
    }

    /// Number of captured device-graph segments installed by the most recent
    /// [`Self::try_capture_with_device_bindings`] call.
    ///
    /// `1` for a whole-subgraph capture; `>= 2` when the CUDA EP claimed the
    /// subgraph but split it into segments around non-capturable seam nodes.
    pub fn captured_graph_segment_count(&self) -> usize {
        self.exec
            .single()
            .map_or(0, |exec| exec.captured_segment_count())
    }

    /// Structured, transparent segment boundaries from the most recent capture:
    /// one entry per non-capturable seam node the EP ran eagerly between captured
    /// segments (with its structural seam kind and `CaptureSupport` decline reason).
    /// Empty for a whole-subgraph capture.
    pub fn capture_segmentation(&self) -> &[CaptureDecline] {
        self.exec
            .single()
            .map_or(&[], |exec| exec.capture_segmentation())
    }

    /// Read (without clearing) any latching device capture-safety error recorded
    /// during graph replay, as a raw violation bitmask (zero when none). Callers
    /// poll this at the per-step logits sync to fail before consuming a token
    /// produced from an out-of-range captured replay.
    pub fn check_device_capture_error(&self) -> Result<u32> {
        // Only a capture owner can have recorded a replay error. Polling
        // unrelated regions here would synchronize each provider.
        match self.exec.single() {
            Some(exec) => Ok(exec.check_device_capture_error()?),
            None => Ok(0),
        }
    }

    pub fn device_allocation_counts(&self) -> Option<DeviceAllocationCounts> {
        self.exec
            .memory_owner()
            .device_allocation_counts()
            .map(|(allocations, frees)| DeviceAllocationCounts { allocations, frees })
    }

    pub fn raw_device_allocation_site_stats(
        &self,
    ) -> Vec<nxrt_ep_api::RawDeviceAllocationSiteStats> {
        self.exec.memory_owner().raw_device_allocation_site_stats()
    }

    /// Place any long-lived device memory this session's provider holds under
    /// `governor`.
    ///
    /// A provider that keeps a standing pool -- the CUDA weight-residency cache
    /// is one -- otherwise sizes it for itself, which is a second claim on
    /// memory the governor is already dividing up. Returns the bytes now
    /// governed; zero means this provider holds no standing pool.
    /// Whether the memory behind this session commits physically as it is used.
    ///
    /// Answered by the allocator rather than by the backend, so a caller does
    /// not need to know whether it is holding a native session or an ONNX
    /// Runtime one -- both reach the same `DeviceAllocator` seam.
    pub fn commits_on_demand(&self) -> bool {
        self.exec.memory_owner().commits_on_demand()
    }

    pub fn adopt_memory_governor(
        &self,
        governor: &dyn nxrt_memory_governor::MemoryGovernor,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> Result<u64> {
        Ok(self
            .exec
            .memory_owner()
            .adopt_memory_governor(governor, tier, holder)?)
    }

    /// Release each intermediate value's buffer once its last consumer has run.
    ///
    /// Off by default: a session that records a device graph needs stable buffer
    /// addresses across the recording run and its replays, and freeing lets the
    /// allocator hand out a different address next time. Enable it on graphs that
    /// never capture -- a prompt-phase vision encoder is the motivating case,
    /// where holding all 2545 intermediates at once cost ~20x the live set.
    pub fn set_release_dead_values(&mut self, enabled: bool) {
        for region in self.exec.native_regions_mut() {
            region.set_release_dead_values(enabled);
        }
    }

    pub fn set_weight_residency_budget(&self, budget_bytes: u64) -> Result<Option<u64>> {
        Ok(self
            .exec
            .memory_owner()
            .set_weight_residency_budget(budget_bytes)?)
    }

    pub fn max_lazy_weight_working_set_bytes(&self) -> u64 {
        self.exec
            .native_regions()
            .map(|exec| exec.max_lazy_weight_working_set_bytes())
            .max()
            .unwrap_or(0)
    }

    /// Construct owned host tensors through this session's allocation domain.
    /// Returned tensors retain their provider and allocation owners independently
    /// of the session lifetime. No implicit cross-device transfer is performed.
    pub fn host_tensor_allocator(&self) -> Result<HostTensorAllocator> {
        Ok(HostTensorAllocator::new(
            self.exec.allocation_provider().clone(),
        )?)
    }

    pub fn device_id(&self) -> nxrt_ir::DeviceId {
        self.exec.device_id()
    }

    /// Report why an explicitly requested accelerator session was assigned
    /// entirely to CPU. For mixed placement, use
    /// [`Self::heterogeneous_placement_report`] instead.
    pub fn execution_provider_fallback_report(&self) -> Option<&ExecutionProviderFallbackReport> {
        self.exec.single()?.execution_provider_fallback_report()
    }

    /// Per-provider node counts and cross-provider transfer count for an
    /// heterogeneous session. `None` for the single-EP path.
    pub fn heterogeneous_placement_report(&self) -> Option<&str> {
        self.exec.heterogeneous_placement_report()
    }

    /// The first graph operation dispatched by the session's host executor
    /// rather than through an EP kernel, if any. Host-side tensor transfers
    /// are not graph operations.
    pub fn host_graph_op(&self) -> Option<&nxrt_ir::Node> {
        self.exec.single()?.host_graph_op()
    }

    /// Input metadata.
    pub fn inputs(&self) -> &[IoMeta] {
        &self.inputs
    }

    /// Output metadata.
    pub fn outputs(&self) -> &[IoMeta] {
        &self.outputs
    }

    /// Model-level metadata from the source `ModelProto`.
    pub fn model_metadata(&self) -> &ModelMetadata {
        &self.model_metadata
    }

    /// Kernel-cache statistics; useful to observe warmup/run reuse.
    pub fn cache_stats(&self) -> CacheStats {
        self.exec.cache_stats()
    }

    /// Control-flow subgraph build/run statistics. A Loop or Scan body with a
    /// stable input-shape signature should build once and run many times.
    pub fn control_flow_stats(&self) -> ControlFlowStats {
        self.exec.control_flow_stats()
    }

    /// Pre-compile kernels for common shapes to avoid first-inference latency.
    /// Phase-1 minimal: the compiled plan's shapes already key the
    /// cache, so this repopulates it for the plan; `shapes` are validated to
    /// name real inputs. Mixed Host plans also prepare eligible private
    /// boundaries for reuse within the session's admitted Host budget.
    /// Boundaries with identical geometry and provider pairs can share one
    /// allocation after the earlier value's last synchronous reader.
    /// A routed verification context gets its own backing, including when
    /// verification is enabled after this call.
    pub fn warmup(&mut self, shapes: &[WarmupShape]) -> Result<()> {
        validate_warmup_shapes(&self.inputs, shapes)?;
        self.exec.warmup(self.verify_exec.as_deref_mut())
    }

    /// The EPContext dump configuration parsed from the `ep.context_*` session
    /// options. Disabled by default.
    pub fn ep_context_config(&self) -> &EpContextDumpConfig {
        &self.ep_context_config
    }

    /// The session's (post-optimize) compiled graph.
    ///
    /// This is the graph the executor runs and the same one
    /// [`Self::export_ep_context`] serialises — a caller identifying the
    /// [`NodeId`](nxrt_ir::NodeId)s of a compiled partition (the
    /// [`CompiledPartition::covered_nodes`]) must read them from here so they
    /// reference the exact nodes the exporter will splice out. This is the
    /// compiler-integration seam: a real compiling EP inspects this graph to
    /// choose the subgraphs it claims.
    pub fn graph(&self) -> &nxrt_ir::Graph {
        self.exec.graph()
    }

    /// Executor ownership identity used by provider lifecycle diagnostics.
    #[doc(hidden)]
    pub fn executor_instance_id(&self) -> nxrt_ep_api::executor_artifacts::ExecutorInstanceId {
        self.exec.instance_id()
    }

    /// Export a `com.microsoft::EPContext` context-cache model for this session
    /// (dump path), driven by the `ep.context_*` session options
    /// ([`Self::ep_context_config`]).
    ///
    /// `orig_path` is the source model path the default output location
    /// (`<orig>_ctx.onnx`) is derived from when `ep.context_file_path` is unset.
    /// `partitions` are the EP-compiled partitions to serialise — each names the
    /// [`ExecutionProvider`](nxrt_ep_api::ExecutionProvider) that
    /// compiled it, so the driver pulls the blob + SDK version via
    /// [`save_partition_context`](nxrt_ep_api::ExecutionProvider::save_partition_context) and
    /// the `source` key via
    /// [`context_source_keys`](nxrt_ep_api::ExecutionProvider::context_source_keys)
    /// (nothing is hardcoded).
    ///
    /// When `ep.context_enable` is `false` (the default) this is a **no-op**: no
    /// EP `save_partition_context` is called and no files are written; it returns the path
    /// it *would* have written to.
    ///
    /// Select partitions from [`Self::graph`] after optimization. A provider
    /// can require its exact compiled node and graph name so re-export uses
    /// the same binary as execution even when sessions share a provider.
    pub fn export_ep_context(
        &self,
        orig_path: &Path,
        partitions: &[CompiledPartition],
    ) -> Result<PathBuf> {
        if self.ep_context_config.enable {
            nxrt_executor::validate_ep_context_opsets(self.exec.graph())?;
        }
        let model = EncoderModel::new(self.exec.graph()).with_weights(self.exec.weights().as_ref());
        dump_session_ep_context(&model, orig_path, partitions, &self.ep_context_config)
    }
}

/// Load a model. Auto-detects the best available hardware.
///
/// This is the primary entry point — no configuration required.
pub fn load(path: impl AsRef<Path>) -> Result<InferenceSession> {
    InferenceSession::load(path)
}

#[cfg(test)]
mod device_binding_tests {
    use super::*;
    #[cfg(feature = "cuda")]
    use nxrt_ir::Attribute;
    #[cfg(feature = "cuda")]
    use nxrt_ir::static_shape;
    use nxrt_ir::{Graph, Node, NodeId};

    #[test]
    fn persistent_binding_aliases_input_output_and_suppresses_materialization() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let length = graph.intern_symbol("length");
        let input = graph.create_named_value("input", DataType::Float32, vec![length.into()]);
        graph.add_input(input);
        let output = graph.create_named_value("output", DataType::Float32, vec![length.into()]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![output],
        ));
        graph.add_output(output);
        let mut session = InferenceSession::from_graph(graph).unwrap();
        let mut binding = session
            .allocate_device_binding("input", Some("output"), DataType::Float32, vec![4], vec![2])
            .unwrap();
        let ptr = binding.device_ptr();
        let bytes = [-2.0f32, 3.0, -4.0, 5.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        binding.write_bytes(0, &bytes).unwrap();

        let outputs = session
            .run_with_device_bindings(&[], std::slice::from_mut(&mut binding))
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].is_none());
        assert_eq!(binding.device_ptr(), ptr);
        assert_eq!(binding.logical_shape(), &[2]);
        let values = binding
            .read_bytes()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![0.0, 3.0, -4.0, 5.0]);
        assert_eq!(
            binding.transfer_stats(),
            DeviceBindingTransferStats {
                host_upload_calls: 1,
                host_upload_bytes: 16,
                host_download_calls: 1,
                host_download_bytes: 16,
            }
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_replay_uses_persistent_io_without_device_allocations() {
        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping session CUDA graph test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let input = graph.create_named_value("input", DataType::Int64, static_shape([1]));
        graph.add_input(input);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        graph.add_output(output);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                try_host_root: false,
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();
        let mut input = session
            .allocate_device_binding("input", None::<String>, DataType::Int64, vec![1], vec![1])
            .unwrap();
        let output = session
            .allocate_device_output_binding("output", DataType::Float32, vec![1], vec![1])
            .unwrap();
        input.write_bytes(0, &7i64.to_le_bytes()).unwrap();
        let mut bindings = vec![input, output];
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 7.0);

        input_write(&mut bindings[0], 11);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 11.0);

        let before = session.device_allocation_counts().unwrap();
        // Fixed lane policy cannot retire the direct session recording.
        session.execution_lane().disable_fixed_sequences().unwrap();
        input_write(&mut bindings[0], 23);
        assert_eq!(
            session.replay_device_graph(&mut bindings).unwrap(),
            DeviceGraphReplayResult::Replayed
        );
        assert_eq!(read_bound_f32(&mut bindings[1]), 23.0);
        assert_eq!(session.device_allocation_counts().unwrap(), before);
        assert!(session.execution_lane().reset_device_graph().unwrap());
        assert!(!session.reset_device_graph().unwrap());

        input_write(&mut bindings[0], 31);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 31.0);
        input_write(&mut bindings[0], 47);
        assert_eq!(
            session.replay_device_graph(&mut bindings).unwrap(),
            DeviceGraphReplayResult::Replayed
        );
        assert_eq!(read_bound_f32(&mut bindings[1]), 47.0);
        assert!(session.reset_device_graph().unwrap());
    }

    /// The main executor can drive the **Verify** captured-graph slot (the second
    /// independent slot added for option-c) end-to-end through the session +
    /// executor layers, not just at the raw EP: retargeting the slot, capturing,
    /// replaying with persistent I/O, and resetting all succeed on the Verify
    /// slot exactly as they do on Primary. This is the executor-level lift of the
    /// EP-level `primary_and_verify_graph_slots_are_independent` proof — the
    /// plumbing native MTP verify capture will drive.
    #[cfg(feature = "cuda")]
    #[test]
    fn main_exec_drives_verify_graph_slot_end_to_end() {
        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping session Verify-slot test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let input = graph.create_named_value("input", DataType::Int64, static_shape([1]));
        graph.add_input(input);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        cast.attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast);
        graph.add_output(output);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                try_host_root: false,
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();

        // Default routing is Primary; retarget the main executor to Verify.
        assert_eq!(session.main_exec_graph_slot(), DeviceGraphSlot::Primary);
        session
            .set_main_exec_graph_slot(DeviceGraphSlot::Verify)
            .unwrap();
        assert_eq!(session.main_exec_graph_slot(), DeviceGraphSlot::Verify);

        let mut input = session
            .allocate_device_binding("input", None::<String>, DataType::Int64, vec![1], vec![1])
            .unwrap();
        let output = session
            .allocate_device_output_binding("output", DataType::Float32, vec![1], vec![1])
            .unwrap();
        input.write_bytes(0, &7i64.to_le_bytes()).unwrap();
        let mut bindings = vec![input, output];
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        assert_eq!(read_bound_f32(&mut bindings[1]), 7.0);

        // Capture into the Verify slot and replay with persistent I/O (no new
        // device allocations across the replay) — the same guarantees Primary has.
        input_write(&mut bindings[0], 11);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 11.0);

        let before = session.device_allocation_counts().unwrap();
        input_write(&mut bindings[0], 23);
        assert_eq!(
            session.replay_device_graph(&mut bindings).unwrap(),
            DeviceGraphReplayResult::Replayed
        );
        assert_eq!(read_bound_f32(&mut bindings[1]), 23.0);
        assert_eq!(session.device_allocation_counts().unwrap(), before);
        assert!(session.reset_device_graph().unwrap());

        // Switching back to Primary keeps the API working (resets the Verify slot
        // on the way out) — proving the retarget is reversible and inert.
        session
            .set_main_exec_graph_slot(DeviceGraphSlot::Primary)
            .unwrap();
        assert_eq!(session.main_exec_graph_slot(), DeviceGraphSlot::Primary);
        input_write(&mut bindings[0], 31);
        assert!(matches!(
            session
                .try_capture_with_device_bindings(&[], &mut bindings)
                .unwrap(),
            DeviceGraphCaptureResult::Captured(_)
        ));
        assert_eq!(read_bound_f32(&mut bindings[1]), 31.0);
        input_write(&mut bindings[0], 47);
        assert_eq!(
            session.replay_device_graph(&mut bindings).unwrap(),
            DeviceGraphReplayResult::Replayed
        );
        assert_eq!(read_bound_f32(&mut bindings[1]), 47.0);
        assert!(session.reset_device_graph().unwrap());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn segmented_cuda_graph_claims_whole_subgraph_around_eager_seam() {
        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping segmented session CUDA graph test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        // A decoder-like chain with a deliberately non-capturable node in the
        // middle: input -> Cast(f32) -> Clip(min/max attrs) -> Cast(i64) -> out.
        // Cast is CUDA-graph capture-safe (it skips its trailing sync while the
        // stream is capturing); Clip declines capture, so it forces a segment
        // boundary while remaining CUDA-placed. Over integer inputs and a wide
        // clip the chain round-trips to the identity.
        let n = 4usize;
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let input = graph.create_named_value("input", DataType::Int64, static_shape([n]));
        graph.add_input(input);
        let as_float = graph.create_named_value("as_float", DataType::Float32, static_shape([n]));
        let mut cast_in = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![as_float]);
        cast_in
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(cast_in);
        let clipped = graph.create_named_value("clipped", DataType::Float32, static_shape([n]));
        let mut clip = Node::new(NodeId(1), "Clip", vec![Some(as_float)], vec![clipped]);
        clip.attributes
            .insert("min".into(), Attribute::Float(-1000.0));
        clip.attributes
            .insert("max".into(), Attribute::Float(1000.0));
        graph.insert_node(clip);
        let output = graph.create_named_value("output", DataType::Int64, static_shape([n]));
        let mut cast_out = Node::new(NodeId(2), "Cast", vec![Some(clipped)], vec![output]);
        cast_out
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
        graph.insert_node(cast_out);
        graph.add_output(output);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                try_host_root: false,
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();

        let input_binding = session
            .allocate_device_binding("input", None::<String>, DataType::Int64, vec![n], vec![n])
            .unwrap();
        let output_binding = session
            .allocate_device_output_binding("output", DataType::Int64, vec![n], vec![n])
            .unwrap();
        let mut bindings = vec![input_binding, output_binding];

        // Warmup / eager reference for input A (also warms the shape-keyed
        // kernels the capture pass requires).
        let values_a = [-2i64, 3, -4, 5];
        write_bound_i64(&mut bindings[0], &values_a);
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let eager_a = read_bound_i64_vec(&mut bindings[1]);
        assert_eq!(
            eager_a,
            values_a.to_vec(),
            "Cast∘Clip∘Cast round-trips ints"
        );

        // Segmented capture: the whole subgraph is still claimed and run on the
        // CUDA EP even though Clip is not capturable.
        match session
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap()
        {
            DeviceGraphCaptureResult::Captured(outputs) => {
                assert!(
                    outputs.iter().all(Option::is_none),
                    "device-bound outputs must not materialize to host"
                );
            }
            DeviceGraphCaptureResult::NotCapturable(report) => {
                panic!(
                    "expected the CUDA EP to claim the whole subgraph via segmented capture, \
                     got a full decline: {report}"
                );
            }
        }
        // Whole-subgraph claim, split into two captured segments around one seam.
        assert_eq!(
            session.captured_graph_segment_count(),
            2,
            "Clip should split the plan into two captured Cast segments"
        );
        let seams = session.capture_segmentation();
        assert_eq!(seams.len(), 1, "exactly one eager seam node (Clip)");
        assert_eq!(seams[0].op_type, "Clip");
        // Token-exact: the segmented capture pass matches the eager reference.
        assert_eq!(read_bound_i64_vec(&mut bindings[1]), eager_a);

        // Segmented replay for a new input B interleaves the two captured Cast
        // segment graphs with the eager Clip seam, and stays token-exact.
        let values_b = [7i64, -1, 0, -8];
        write_bound_i64(&mut bindings[0], &values_b);
        assert_eq!(
            session.replay_device_graph(&mut bindings).unwrap(),
            DeviceGraphReplayResult::Replayed
        );
        let replay_b = read_bound_i64_vec(&mut bindings[1]);

        // Independent eager reference for input B.
        assert!(session.reset_device_graph().unwrap());
        write_bound_i64(&mut bindings[0], &values_b);
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let eager_b = read_bound_i64_vec(&mut bindings[1]);
        assert_eq!(
            replay_b, eager_b,
            "segmented replay must be bit-identical to eager execution"
        );
        assert_eq!(replay_b, values_b.to_vec());
    }

    /// Inc-1b PR-3 capture-engagement (Harry #588 rec #2, #3): the
    /// decode-inline sibling folds its inlined body ops into a captured device
    /// graph (`decode_inline_captured_graph_segment_count() >= 1`) while staying
    /// byte-exact with the eager sibling run — and the shared-EP invalidation path
    /// (`reset_decode_inline_device_graph`) drops that graph cleanly. Distinct
    /// (non-aliased) present/past bindings, so each run is idempotent
    /// for a fixed input and the eager vs captured comparison is exact.
    #[cfg(feature = "cuda")]
    #[test]
    fn decode_inline_sibling_folds_body_into_captured_graph_byte_exact() {
        use nxrt_ir::Dim;

        let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
            eprintln!("skipping decode-inline capture-engagement test: CUDA runtime unavailable");
            return;
        };
        nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

        const W: usize = 3;
        // Hybrid single-trip recurrent Scan: state threaded through the body,
        // one scan input at decode extent 1. Body: present = state + scan_in;
        // scan_out = present * scan_in. Distinct present/past (no in-place alias).
        let mut body = Graph::new();
        body.set_opset_import("", 17);
        let state = body.create_named_value("state", DataType::Float32, static_shape([W]));
        let scan_in = body.create_named_value("scan_in", DataType::Float32, static_shape([W]));
        body.add_input(state);
        body.add_input(scan_in);
        let present = body.create_named_value("present", DataType::Float32, static_shape([W]));
        body.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(state), Some(scan_in)],
            vec![present],
        ));
        let y = body.create_named_value("y", DataType::Float32, static_shape([W]));
        body.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(present), Some(scan_in)],
            vec![y],
        ));
        body.add_output(present);
        body.add_output(y);

        let mut graph = Graph::new();
        graph.set_opset_import("", 17);
        let seq = graph.intern_symbol("seq");
        let past_state =
            graph.create_named_value("past_state", DataType::Float32, static_shape([W]));
        graph.add_input(past_state);
        let x =
            graph.create_named_value("x", DataType::Float32, vec![Dim::from(seq), Dim::Static(W)]);
        graph.add_input(x);
        let present_state =
            graph.create_named_value("present_state", DataType::Float32, static_shape([W]));
        let scan_out = graph.create_named_value(
            "scan_out",
            DataType::Float32,
            vec![Dim::from(seq), Dim::Static(W)],
        );
        let mut scan = Node::new(
            NodeId(0),
            "Scan",
            vec![Some(past_state), Some(x)],
            vec![present_state, scan_out],
        );
        scan.attributes
            .insert("num_scan_inputs".to_string(), Attribute::Int(1));
        let scan_id = graph.insert_node(scan);
        graph.set_subgraph(scan_id, "body", body);
        graph.add_output(present_state);
        graph.add_output(scan_out);

        let mut session = InferenceSession::from_parts(
            graph,
            std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            Path::new("."),
            EpContextDumpConfig::default(),
            ModelMetadata::default(),
            SessionExecutionConfig {
                preparation: PreparationOptions::default(),
                load_limits: nxrt_loader::OnnxLoadLimits::default(),
                runtime_policy: SessionRuntimePolicy::default(),
                sibling_storage: None,
                providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
                try_host_root: false,
                fallback_provider: None,
                execution_resources: None,
                shared_weights: None,
                placement_plan: None,
            },
        )
        .unwrap();

        assert!(
            session.enable_decode_inline().unwrap(),
            "single-trip recurrent Scan must yield a decode-inline sibling"
        );

        // Persistent device bindings: past_state + x as inputs, present_state +
        // scan_out as outputs (every graph output MUST be persistently bound for
        // capture). Decode extent 1, so x is [1, W].
        let mut past = session
            .allocate_device_binding(
                "past_state",
                None::<String>,
                DataType::Float32,
                vec![W],
                vec![W],
            )
            .unwrap();
        let mut x_bind = session
            .allocate_device_binding(
                "x",
                None::<String>,
                DataType::Float32,
                vec![1, W],
                vec![1, W],
            )
            .unwrap();
        let present_bind = session
            .allocate_device_output_binding("present_state", DataType::Float32, vec![W], vec![W])
            .unwrap();
        let scan_bind = session
            .allocate_device_output_binding("scan_out", DataType::Float32, vec![1, W], vec![1, W])
            .unwrap();
        let write_f32 = |b: &mut DeviceIoBinding, v: &[f32]| {
            let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            b.write_bytes(0, &bytes).unwrap();
        };
        let read_f32 = |b: &mut DeviceIoBinding| -> Vec<f32> {
            b.read_bytes()
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        write_f32(&mut past, &[1.0, 2.0, 3.0]);
        write_f32(&mut x_bind, &[0.5, 1.5, 2.5]);
        let mut bindings = vec![past, x_bind, present_bind, scan_bind];

        // Eager warmup (also warms the shape-keyed kernels capture requires).
        session
            .run_decode_inline_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let eager_present = read_f32(&mut bindings[2]);
        let eager_scan = read_f32(&mut bindings[3]);
        // present = past + x ; scan_out = present * x.
        assert_eq!(eager_present, vec![1.5, 3.5, 5.5]);
        assert_eq!(eager_scan, vec![0.75, 5.25, 13.75]);

        // Capture pass: the inlined body (Add + Mul) must fold into >= 1 captured
        // device-graph segment (Harry #2: segment growth over the body) while
        // staying byte-exact with the eager reference (Harry #3: the inlined
        // interior shapes were warm-seeded so capture engages).
        match session
            .try_capture_decode_inline_with_device_bindings(&[], &mut bindings)
            .unwrap()
        {
            DeviceGraphCaptureResult::Captured(outputs) => {
                assert!(
                    outputs.iter().all(Option::is_none),
                    "device-bound outputs must not materialize to host"
                );
            }
            DeviceGraphCaptureResult::NotCapturable(report) => {
                panic!("decode-inline body did not fold into a captured graph: {report}");
            }
        }
        assert!(
            session.decode_inline_captured_graph_segment_count() >= 1,
            "the inlined body must fold into at least one captured segment (engagement proof)"
        );
        assert_eq!(
            read_f32(&mut bindings[2]),
            eager_present,
            "captured present-state must be byte-exact"
        );
        assert_eq!(
            read_f32(&mut bindings[3]),
            eager_scan,
            "captured scan-out must be byte-exact"
        );

        // Replay stays byte-exact for the same inputs.
        assert_eq!(
            session
                .replay_decode_inline_device_graph(&mut bindings)
                .unwrap(),
            DeviceGraphReplayResult::Replayed
        );
        assert_eq!(read_f32(&mut bindings[2]), eager_present);
        assert_eq!(read_f32(&mut bindings[3]), eager_scan);

        // Shared-EP invalidation drops the sibling graph cleanly.
        assert!(session.reset_decode_inline_device_graph().unwrap());
        assert_eq!(
            session.decode_inline_captured_graph_segment_count(),
            0,
            "reset must clear the sibling's captured schedule"
        );
    }

    #[cfg(feature = "cuda")]
    fn write_bound_i64(binding: &mut DeviceIoBinding, values: &[i64]) {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        binding.write_bytes(0, &bytes).unwrap();
    }

    #[cfg(feature = "cuda")]
    fn read_bound_i64_vec(binding: &mut DeviceIoBinding) -> Vec<i64> {
        binding
            .read_bytes()
            .unwrap()
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect()
    }

    #[cfg(feature = "cuda")]
    fn input_write(binding: &mut DeviceIoBinding, value: i64) {
        binding.write_bytes(0, &value.to_le_bytes()).unwrap();
    }

    #[cfg(feature = "cuda")]
    fn read_bound_f32(binding: &mut DeviceIoBinding) -> f32 {
        let bytes = binding.read_bytes().unwrap();
        f32::from_le_bytes(bytes.try_into().unwrap())
    }
}

#[cfg(test)]
mod option_tests {
    use super::*;

    fn opts(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn ctx_of(pairs: &[(&str, &str)]) -> Result<EpContextDumpConfig> {
        SessionBuilder::parse_options(&opts(pairs))
    }

    #[test]
    fn optimization_folds_shape_after_inferring_slice_with_folded_bounds() {
        use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, TensorData, WeightRef, static_shape};

        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 14);
        let data = graph.create_named_value("data", DataType::Float32, static_shape([4]));
        let start = graph.create_named_value("start", DataType::Int64, static_shape([1]));
        let end = graph.create_named_value("end", DataType::Int64, static_shape([1]));
        let axis = graph.create_symbol(None);
        let sliced =
            graph.create_named_value("sliced", DataType::Float32, vec![Dim::Symbolic(axis)]);
        let output = graph.create_named_value("output", DataType::Int64, static_shape([1]));
        graph.add_input(data);
        graph.add_output(output);
        graph.set_initializer(
            start,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 1i64.to_le_bytes().to_vec()).into(),
            ),
        );
        graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(data)], vec![end]));
        graph.insert_node(Node::new(
            NodeId(1),
            "Slice",
            vec![Some(data), Some(start), Some(end)],
            vec![sliced],
        ));
        graph.insert_node(Node::new(
            NodeId(2),
            "Shape",
            vec![Some(sliced)],
            vec![output],
        ));

        let weights = std::sync::Arc::new(nxrt_loader::WeightStore::new());
        let ep = session_build::auto_detect_cpu_ep().unwrap();
        let ctx = PreparationOptions::Provider.pass_context(&weights);
        nxrt_ep_ops::optimize::standard(&mut graph, &ctx, ep.as_ref()).unwrap();

        let WeightRef::Inline(output_data) = &graph.initializers()[&output] else {
            panic!("expected an inline output for Shape(Slice(...))");
        };
        assert_eq!(&output_data.data[..], &3i64.to_le_bytes());
    }

    #[test]
    fn runtime_policy_propagates_to_executor_and_enforces_ordered_cuda_requirement() {
        use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};

        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let input = graph.create_named_value("x", DataType::Float32, static_shape([1]));
        let output = graph.create_named_value("y", DataType::Float32, static_shape([1]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![output],
        ));

        let cpu = session_build::auto_detect_cpu_ep().unwrap();
        let policy = SessionRuntimePolicy::default().with_log_growing_symbols(true);
        let session = SessionBuilder::new()
            .model_graph(
                graph.clone(),
                std::sync::Arc::new(nxrt_loader::WeightStore::new()),
            )
            .execution_provider(cpu.clone())
            .runtime_policy(policy)
            .build()
            .unwrap();
        assert_eq!(session.runtime_policy, policy);

        let err = match SessionBuilder::new()
            .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
            .execution_providers(ExecutionProviderOrder::new(cpu.clone()).then(cpu))
            .runtime_policy(SessionRuntimePolicy::default().with_require_cuda(true))
            .build()
        {
            Err(err) => err,
            Ok(_) => panic!("require_cuda with non-CUDA primary in ordered list must fail"),
        };
        assert!(matches!(err, SessionError::ExecutionProviderUnavailable(_)));
    }

    #[test]
    fn explicit_execution_provider_is_retained_by_builder() {
        let builder =
            SessionBuilder::new().execution_provider(session_build::auto_detect_cpu_ep().unwrap());
        assert!(matches!(
            builder.execution_policy,
            ExecutionPolicy::Explicit(_)
        ));
        let overridden = builder.device(DevicePreference::Cpu);
        assert!(matches!(
            overridden.execution_policy,
            ExecutionPolicy::Auto(DevicePreference::Cpu)
        ));
    }

    #[test]
    fn model_source_setters_are_mutually_exclusive() {
        let bytes_last = SessionBuilder::new()
            .model("/nonexistent/ignored.onnx")
            .model_bytes(vec![1, 2, 3]);
        assert!(matches!(
            bytes_last.model_source.as_ref(),
            Some(ModelSource::Bytes(bytes)) if bytes == &[1, 2, 3]
        ));

        let path_last = SessionBuilder::new()
            .model_bytes(vec![1, 2, 3])
            .model("/tmp/selected.onnx");
        assert!(matches!(
            path_last.model_source.as_ref(),
            Some(ModelSource::Path(path)) if path == Path::new("/tmp/selected.onnx")
        ));
    }

    #[test]
    fn inference_rejects_compiler_switches_and_unknown_keys() {
        for (key, value) in [
            ("optimization", "all"),
            ("opset_conversion", "auto"),
            ("optimisation", "all"),
        ] {
            assert!(
                matches!(ctx_of(&[(key, value)]), Err(SessionError::UnknownOption { key: rejected }) if rejected == key)
            );
        }
    }

    #[test]
    fn basic_folding_does_not_enable_fusion() {
        let passes = nxrt_optimizer::default_passes();
        assert_eq!(
            passes.iter().map(|pass| pass.name()).collect::<Vec<_>>(),
            ["ConstantFolding", "DeadNodeElimination"]
        );
    }

    // ── EPContext dump options ──────────────────────────────────────────────

    #[test]
    fn ep_context_defaults_to_disabled() {
        let ctx = ctx_of(&[]).unwrap();
        assert_eq!(ctx, EpContextDumpConfig::default());
        assert!(!ctx.enable);
        assert_eq!(ctx.file_path, None);
        assert_eq!(ctx.embed_mode, 1);
    }

    #[test]
    fn ep_context_enable_parses_bool_forms() {
        for (v, want) in [
            ("1", true),
            ("0", false),
            ("true", true),
            ("TRUE", true),
            ("false", false),
            ("False", false),
        ] {
            let ctx = ctx_of(&[("ep.context_enable", v)]).unwrap();
            assert_eq!(ctx.enable, want, "value {v:?}");
        }
    }

    #[test]
    fn ep_context_enable_rejects_garbage() {
        let err = ctx_of(&[("ep.context_enable", "yes")]).unwrap_err();
        assert!(matches!(
            err,
            SessionError::InvalidOption { key, value, .. }
                if key == "ep.context_enable" && value == "yes"
        ));
    }

    #[test]
    fn ep_context_file_path_parses_and_empty_clears() {
        let ctx = ctx_of(&[("ep.context_file_path", "/out/net_ctx.onnx")]).unwrap();
        assert_eq!(ctx.file_path, Some(PathBuf::from("/out/net_ctx.onnx")));

        // Empty value falls back to the `<orig>_ctx.onnx` default (None).
        let ctx = ctx_of(&[("ep.context_file_path", "")]).unwrap();
        assert_eq!(ctx.file_path, None);
    }

    #[test]
    fn ep_context_embed_mode_parses_and_rejects() {
        assert_eq!(
            ctx_of(&[("ep.context_embed_mode", "0")])
                .unwrap()
                .embed_mode,
            0
        );
        assert_eq!(
            ctx_of(&[("ep.context_embed_mode", "1")])
                .unwrap()
                .embed_mode,
            1
        );

        let err = ctx_of(&[("ep.context_embed_mode", "2")]).unwrap_err();
        assert!(matches!(
            err,
            SessionError::InvalidOption { key, value, expected }
                if key == "ep.context_embed_mode" && value == "2" && expected == "0, 1"
        ));
    }

    #[test]
    fn ep_context_options_combine() {
        let ctx = SessionBuilder::parse_options(&opts(&[
            ("ep.context_enable", "1"),
            ("ep.context_file_path", "/tmp/out_ctx.onnx"),
            ("ep.context_embed_mode", "0"),
        ]))
        .unwrap();
        assert!(ctx.enable);
        assert_eq!(ctx.file_path, Some(PathBuf::from("/tmp/out_ctx.onnx")));
        assert_eq!(ctx.embed_mode, 0);
    }
}

#[cfg(test)]
mod host_tensor_tests;

pub use nxrt_tensor::{HostElement, OwnedHostArray, PendingHostArray};

pub mod kv_storage;
#[cfg(all(test, target_os = "macos"))]
mod mlx_controlflow_semantic_tests;
