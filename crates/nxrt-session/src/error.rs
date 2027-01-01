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

fn unsupported_op_remediation(opset: OpsetVersion, domain: &str) -> UnsupportedOpRemediation<'_> {
    UnsupportedOpRemediation { opset, domain }
}

/// Errors produced by the session layer.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error(
        "failed to {operation} TensorBundle {schema:?} field {field:?}: {source}. Discard partial output and retry with an intact stream"
    )]
    BundleFieldIo {
        operation: &'static str,
        schema: String,
        field: String,
        #[source]
        source: std::io::Error,
    },

    #[error(
        "failed to {operation} exact KV row {row}: {source}. Discard partial output and retry with an intact stream"
    )]
    KvRowIo {
        operation: &'static str,
        row: usize,
        #[source]
        source: std::io::Error,
    },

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

    #[error(transparent)]
    KernelCreationFailed(Box<nxrt_executor::KernelCreationFailure>),

    #[error("provider '{provider}' failed to build {region}: {source}")]
    RegionBuild {
        provider: String,
        region: String,
        #[source]
        source: nxrt_ep_api::EpError,
    },

    #[error("the ordered provider cannot cover the whole graph: {reason}")]
    OrderedProviderDeclined { reason: String },

    #[error(transparent)]
    ExecutionPolicy(Box<dyn std::error::Error + Send + Sync>),

    #[error("heterogeneous execution unavailable: {placement_summary}")]
    HeterogeneousExecutionUnsupported { placement_summary: String },

    #[error("model source is preserved faithfully but is not executable by this runtime: {reason}")]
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

    #[error("symbol {symbol} bound to conflicting sizes {first} and {second} across bound inputs")]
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

    #[error("op {op} produced {got} data-dependent output shape(s) but has {expected} output(s)")]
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
        nxrt_executor::UnsupportedOperator::new(node, node_id, opset, execution_providers, reason)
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
            E::UnsupportedRegionBoundary { reason } => Self::HeterogeneousExecutionUnsupported {
                placement_summary: reason,
            },
            E::NodeExecutionStateInventory { node, source } => {
                Self::NodeExecutionStateInventory { node, source }
            }
            E::ExecutionStateVisitor { node, source } => {
                Self::ExecutionStateVisitor { node, source }
            }
            E::UnsupportedExecutionState { reason } => Self::UnsupportedExecutionState { reason },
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
            E::KernelCreationFailed(failure) => Self::KernelCreationFailed(failure),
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
            E::UnresolvedTensorType { value, dims } => Self::UnresolvedTensorType { value, dims },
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
            error @ E::DeviceGraphCleanupFailed { .. } => Self::ExecutionPolicy(Box::new(error)),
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
            nxrt_tensor::TensorError::SequenceOp { op, reason } => Self::SequenceOp { op, reason },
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
