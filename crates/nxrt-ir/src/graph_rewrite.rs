//! Dependency-light graph rewrite contracts; execution lives in the optimizer.
use crate::{Graph, GraphError, IrError, Node, NodeId, TensorBytes, WeightRef};
use std::sync::Arc;

/// A convenience `Result` alias for optimizer operations.
pub type Result<T> = std::result::Result<T, OptimizerError>;

/// Crate-level error for the optimization pipeline.
#[derive(Debug, thiserror::Error)]
pub enum OptimizerError {
    /// Recognition failed rather than simply declining an ineligible match.
    #[error("IR pattern recognition failed: {0}")]
    Pattern(#[from] crate::pattern::PatternError),
    /// A pass left the graph in a structurally invalid state. Raised by the
    /// default [`OptimizationPass::postconditions`]
    /// check (debug builds).
    #[error("graph invariant violated after pass '{pass}': {errors:?}")]
    PostconditionFailed {
        /// The pass whose postcondition failed.
        pass: String,
        /// The structural defects found by `graph.validate()`.
        errors: Vec<GraphError>,
    },

    /// A rewrite requested an operation the IR rejected.
    #[error(transparent)]
    Ir(#[from] IrError),

    /// A fusion could not be applied safely (e.g. malformed match).
    #[error("fusion '{0}' could not be applied")]
    Fusion(String),

    /// An execution candidate lacks coverage. This is not a failed rewrite or compile.
    #[error("provider '{provider}' declined the graph: {reason}")]
    ProviderDeclined { provider: String, reason: String },

    /// A provider operation failed. Placement must surface the error rather
    /// than treating it as missing coverage.
    #[error("provider '{provider}' failed while {operation}: {source}")]
    ProviderOperationFailed {
        provider: String,
        operation: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// A provider could not establish a rewrite it needs to execute the graph.
    /// This is independent of the caller's limits on optional rewrites.
    #[error(
        "provider '{provider}' requires {requirement}, but preparing the graph failed: {source}"
    )]
    RequiredRewrite {
        provider: String,
        requirement: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

impl From<Vec<GraphError>> for OptimizerError {
    fn from(errors: Vec<GraphError>) -> Self {
        OptimizerError::Ir(IrError::GraphInvalid(errors))
    }
}

/// Resolves graph initializer descriptors to their backing bytes.
pub trait InitializerResolver: Send + Sync {
    /// Resolve an initializer descriptor to its raw little-endian bytes.
    fn bytes<'a>(&'a self, weight: &'a WeightRef) -> Option<&'a [u8]>;

    /// Retain the original immutable bytes and their backing/admission owners.
    /// A borrowed slice is insufficient for a compiled plan that escapes this pass.
    fn retained_bytes(&self, weight: &WeightRef) -> Option<TensorBytes> {
        match weight {
            WeightRef::Inline(tensor) => Some(tensor.data.clone()),
            WeightRef::External { .. } | WeightRef::Unresolved { .. } => None,
        }
    }
}

// Caller limits only. Providers choose the actual passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RewriteLimit {
    #[default]
    Unrestricted,
    PreserveOpsets,
    FoldingOnly,
    RequiredOnly,
}

/// Shared, read-only context threaded through every pass.
///
/// Passes can resolve initializers and inspect the model path. Providers
/// choose rewrites within the caller's limits on folding, opset changes
/// and serialization. The context carries no provider selection policy.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct PassContext {
    initializer_resolver: Option<Arc<dyn InitializerResolver>>,
    model_path: Option<std::path::PathBuf>,
    require_serializable_graph: bool,
    limit: RewriteLimit,
    // Phase 2b (deferred): pub cost_model: Arc<CostModel>,
    //                      pub ep_registry: Arc<EpRegistry>,
    //                      pub target_devices: Vec<DeviceId>,
}

impl std::fmt::Debug for PassContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PassContext")
            .field(
                "initializer_resolver",
                &self.initializer_resolver.as_ref().map(|_| "<resolver>"),
            )
            .field("model_path", &self.model_path)
            .field("limit", &self.limit)
            .field(
                "require_serializable_graph",
                &self.require_serializable_graph,
            )
            .finish()
    }
}

impl PassContext {
    /// A context with no device/cost information (the Phase-1 default).
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach the model file path (or a synthetic file path inside `model_dir`)
    /// so EP passes can resolve relative external artifacts such as EPContext bins.
    #[must_use]
    pub fn with_model_path(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.model_path = Some(path.into());
        self
    }

    /// The model path associated with this graph, if known.
    pub fn model_path(&self) -> Option<&std::path::Path> {
        self.model_path.as_deref()
    }

    /// Require portable operators instead of rewrites that rely on in-memory
    /// artifacts which cannot survive a graph round trip.
    #[must_use]
    pub fn with_serializable_graph(mut self) -> Self {
        self.require_serializable_graph = true;
        self
    }

    pub fn requires_serializable_graph(&self) -> bool {
        self.require_serializable_graph
    }

    /// Keep operator versions fixed when the caller has pinned the imports.
    #[must_use]
    pub fn with_preserved_opsets(mut self) -> Self {
        if self.limit == RewriteLimit::Unrestricted {
            self.limit = RewriteLimit::PreserveOpsets;
        }
        self
    }

    pub fn preserves_opsets(&self) -> bool {
        self.limit != RewriteLimit::Unrestricted
    }

    /// Limit a private candidate to constant folding and dead-node cleanup.
    /// This also pins versions regardless of the order of caller constraints.
    #[must_use]
    pub fn with_folding_only(mut self) -> Self {
        if self.limit != RewriteLimit::RequiredOnly {
            self.limit = RewriteLimit::FoldingOnly;
        }
        self
    }

    pub fn folding_only(&self) -> bool {
        self.limit == RewriteLimit::FoldingOnly
    }

    /// Forbid every optional rewrite, including folding and version changes.
    /// A provider still applies the rewrites it needs to execute the graph.
    /// This also pins versions regardless of the order of caller constraints.
    #[must_use]
    pub fn with_required_only(mut self) -> Self {
        self.limit = RewriteLimit::RequiredOnly;
        self
    }

    pub fn required_only(&self) -> bool {
        self.limit == RewriteLimit::RequiredOnly
    }

    /// Attach the resolver that exposes inline or externally mapped initializer
    /// bytes to passes that rewrite immutable weights.
    pub fn with_initializer_resolver(mut self, resolver: Arc<dyn InitializerResolver>) -> Self {
        self.initializer_resolver = Some(resolver);
        self
    }

    /// Original cold initializer source, borrowed only while a pass compiles.
    pub fn initializer_resolver(&self) -> Option<&dyn InitializerResolver> {
        self.initializer_resolver.as_deref()
    }

    /// Resolve an initializer's raw bytes. Inline initializers are always
    /// available; external references require an attached resolver. Unresolved
    /// declarations need explicit storage binding before payload-dependent passes.
    pub fn initializer_bytes<'b>(&'b self, weight: &'b WeightRef) -> Option<&'b [u8]> {
        match weight {
            WeightRef::Inline(tensor) => Some(&tensor.data),
            WeightRef::Unresolved { .. } => None,
            WeightRef::External { .. } => self.initializer_resolver.as_deref()?.bytes(weight),
        }
    }
}

/// A structurally closed region with a single replacement rooted at an
/// existing node. A plugin must still prove it can execute the replacement
/// with the source graph's exact partition boundary before claiming it.
pub struct ClosedReplacement {
    pub source_nodes: Vec<NodeId>,
    pub replacement: Node,
}

/// Exact source and replacement operands for consuming a canonical packed call
/// in a strict Device rewrite. The adapter verifies the source declaration and
/// initializer binding independently; this declaration is not authorization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedRewriteMember {
    pub node: NodeId,
    pub function: crate::ModelFunctionKey,
    pub operands: [crate::ValueId; 2],
    pub result: crate::ValueId,
    pub replacement_weight_input: usize,
}

pub struct DeviceClosedReplacement {
    pub region: ClosedReplacement,
    pub packed_members: Vec<PackedRewriteMember>,
}

/// Advisory predicate for optional fusions. Given the unmodified graph, a
/// source node and the proposed replacement, return true to keep the source
/// available for later optimization. The replacement has no graph ID yet.
pub type FusionBoundary = Arc<dyn Fn(&Graph, &Node, &Node) -> bool + Send + Sync>;

/// A graph rewrite that preserves the structural invariants of the IR.
pub trait OptimizationPass: Send + Sync {
    /// A short, stable name for logging and error messages.
    fn name(&self) -> &str;

    /// Install a preference on passes that can leave individual operations
    /// exposed. Correctness must never depend on a pass honoring this hint.
    fn set_fusion_boundary(&mut self, _boundary: FusionBoundary) {}

    /// Apply the rewrite in place.
    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()>;

    /// Regions this pass can recognize before capability partitioning.
    fn closed_replacements(&self, _: &Graph) -> Result<Vec<ClosedReplacement>> {
        Ok(Vec::new())
    }

    /// Strict Device proposals may additionally declare exactly which verified
    /// packed calls they consume. Ordinary proposals declare none.
    fn closed_device_replacements(&self, graph: &Graph) -> Result<Vec<DeviceClosedReplacement>> {
        Ok(self
            .closed_replacements(graph)?
            .into_iter()
            .map(|region| DeviceClosedReplacement {
                region,
                packed_members: Vec::new(),
            })
            .collect())
    }

    /// Request existing, trusted Reshape shape operands for closed-region
    /// recognition. This evidence does not authorize removal or storage binding.
    fn uses_owned_reshape_facts(&self) -> bool {
        false
    }

    /// Invariants that must hold after this pass. The default requires the
    /// graph to pass full structural validation (`Graph::validate`).
    fn postconditions(&self, graph: &Graph) -> Result<()> {
        graph
            .validate()
            .map_err(|errors| OptimizerError::PostconditionFailed {
                pass: self.name().to_string(),
                errors,
            })
    }
}
