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
pub use nxrt_ep_api::WorkspaceRequirement;
pub use nxrt_executor::{
    DeviceBindingOutputs, KernelCreationFailure, SessionBufferAllocation, SessionBufferStorage,
    SessionOutput, WorkspaceBounds, WorkspacePreparationReport,
};
pub use nxrt_loader::OnnxLoadLimits;
#[cfg(test)]
mod selected_sibling_tests;
mod session_build;
mod session_plan;
mod shape_specialization;
pub use shape_specialization::apply_dimension_overrides;
mod bound_program;
mod sibling_storage;
pub use bound_program::{BoundProgram, ProgramTarget};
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

    /// Resolve only the platform's app-bundled image.
    /// Model paths, metadata and caller strings never participate in library selection.
    #[cfg(any(target_os = "android", target_os = "ios"))]
    pub(crate) fn bundled_drift() -> crate::Result<crate::PluginExecutionProvider> {
        if std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY").is_some() {
            return Err(crate::SessionError::ExecutionProviderUnavailable(
                "Remove the Drift development library override before using the bundled provider"
                    .into(),
            ));
        }
        #[cfg(target_os = "android")]
        let (image, backend) = ("libnxrt_ep_drift.so", "opengl_es");
        #[cfg(target_os = "ios")]
        let (image, backend) = (
            "@executable_path/Frameworks/NXRTDrift.framework/NXRTDrift",
            "metal",
        );
        let spec = NativePluginSpec::host(
            image.into(),
            Some(format!("ml_drift:{backend}")),
            "ml_drift",
            backend,
            Default::default(),
            PluginPlacement::Exclusive,
        )?;
        Ok(crate::PluginExecutionProvider::new(
            spec,
            crate::session_build::auto_detect_cpu_ep()?,
        )?)
    }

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
mod device_request;
pub use device_request::{DevicePlacement, DeviceRequest};
mod epcontext;
pub mod epcontext_cache;
use nxrt_executor::selected as executor;
mod external_tensor_binding;
mod fp16_decode;
pub mod hetero;
pub use hetero::{ExecutionRegion, SessionExecutionLane};
pub mod admission;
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

mod error;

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
    /// Use a component-specific provider order without losing the worker's
    /// shared weights, context resolver or fixed feedback configuration.
    #[must_use]
    pub fn with_providers(mut self, providers: ExecutionProviderOrder) -> Self {
        self.providers = providers;
        self
    }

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

/// A retained source and its configured resources for compiling an
/// alternate graph with the same immutable initializer bindings.
pub struct ProfileSource {
    model: PreparedSessionModel,
    context: SessionBuilder,
    providers: ExecutionProviderOrder,
}
impl ProfileSource {
    pub fn graph(&self) -> &nxrt_ir::Graph {
        self.model.graph()
    }
    /// Compile a connected graph whose weight IDs are local to the result.
    /// Each source proves ownership of its mapped slices before compilation.
    pub fn connected_builder(&self, graph: nxrt_ir::Graph, peer: &Self) -> Result<SessionBuilder> {
        let mut weights = nxrt_loader::WeightStore::new();
        for source in [self, peer] {
            for weight in source.model.graph.initializers().values() {
                weights.retain_profile_weight(&source.model.weights, weight)?;
            }
        }
        for (&id, weight) in graph.initializers() {
            if matches!(weight, nxrt_ir::WeightRef::External { .. }) {
                weights.validate_shared_backing(weight, &weights, weight)?;
            }
            weights.weights.insert(id, weight.clone());
        }
        let mut builder = self.context.context_builder(self.providers.clone());
        builder.decode_precision = self.context.decode_precision;
        Ok(builder.prepared_model(PreparedSessionModel {
            graph,
            weights: std::sync::Arc::new(weights),
            model_dir: self.model.model_dir.clone(),
            model_path: self.model.model_path.clone(),
            metadata: self.model.metadata.clone(),
        }))
    }
    pub fn builder(&self, graph: nxrt_ir::Graph) -> SessionBuilder {
        let mut builder = self.context.context_builder(self.providers.clone());
        builder.decode_precision = self.context.decode_precision;
        builder.prepared_model(PreparedSessionModel {
            graph,
            weights: self.model.weights.clone(),
            model_dir: self.model.model_dir.clone(),
            model_path: self.model.model_path.clone(),
            metadata: self.model.metadata.clone(),
        })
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

mod compiled_build;
mod prepared_build;
mod provider_setup;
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

    /// Admit an immutable source once and retain the configured builder for
    /// the primary execution. A graph profile can subsequently share the
    /// primary session's initializer store without reopening mapped files.
    pub fn with_profile_source(mut self) -> Result<(Self, Box<ProfileSource>)> {
        let providers = self.resolve_providers()?;
        let model = self.load_model_source(&providers.primary)?;
        self.execution_policy = ExecutionPolicy::Explicit(providers.clone());
        self.keyed_weight_files.clear();
        let mut context = self.context_builder(providers.clone());
        context.decode_precision = self.decode_precision;
        let profile = Box::new(ProfileSource {
            model: model.clone(),
            context,
            providers,
        });
        Ok((self.prepared_model(model), profile))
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
/// and an optional host [`nxrt_memory_governor::MemoryAuthority`] via
/// `nxrt_ep_query_extensions_v1` (`configure` + `create_governed_factory`).
pub fn load_cuda_plugin_provider(
    ordinal: u32,
    offload_policy: Option<nxrt_ep_api::offload::DeviceOffloadPolicy>,
    governor: Option<std::sync::Arc<dyn nxrt_memory_governor::MemoryAuthority + Send + Sync>>,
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
    use nxrt_memory_governor::{LeaseLedger, MemoryLedger};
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
    let memory = GovernedDeviceMemory::new(index, Arc::new(MemoryLedger::new(ledger)))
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
    use nxrt_ir::Attribute;
    // Lower the parent first so any opset bump pins the original operators
    // in nested scopes before those scopes introduce newer operators.
    let imported = graph.opset_import("com.microsoft");
    if graph
        .nodes()
        .values()
        .any(|n| nxrt_optimizer::MicrosoftDomainLowering::is_ingress_candidate(n, imported))
        && graph.validate().is_ok()
    {
        let pass = nxrt_optimizer::MicrosoftDomainLowering::with_config(
            nxrt_optimizer::MicrosoftDomainLoweringConfig {
                allow_opset_bump,
                ..Default::default()
            },
        );
        let ctx = nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(
            std::sync::Arc::new(nxrt_executor::WeightStoreInitializerResolver(
                weights.clone(),
            )),
        );
        nxrt_optimizer::run_passes(graph, &[Box::new(pass)], &ctx)?;
    }
    // A model with only standard control flow at its root can still have
    // legacy operators in its branches. Both forms of graph storage occur
    // before provider preparation. Avoid taking mutable handles on leaf nodes.
    for child in graph.subgraph_values_mut() {
        lower_ingress(child, weights, allow_opset_bump)?;
    }
    let owners: Vec<_> = graph
        .nodes()
        .iter()
        .filter_map(|(id, n)| {
            n.attributes
                .values()
                .any(|a| matches!(a, Attribute::Graph(_) | Attribute::Graphs(_)))
                .then_some(id)
        })
        .collect();
    for id in owners {
        for attr in graph.node_mut(id).attributes_mut().values_mut() {
            match attr {
                Attribute::Graph(child) => lower_ingress(child, weights, allow_opset_bump)?,
                Attribute::Graphs(children) => {
                    for child in children {
                        lower_ingress(child, weights, allow_opset_bump)?;
                    }
                }
                _ => {}
            }
        }
    }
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
    armed: smallvec::SmallVec<bool, 1>,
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
    fn settle_counters(&mut self) -> Result<()> {
        for (region, &active) in self.plan.native_regions_mut().zip(&self.armed) {
            if active {
                region.finish_device_validation_boundary()?;
            }
        }
        Ok(())
    }

    pub fn reset_phase(&mut self, phase: BlockQuantizedMoeTrafficPhase) -> Result<()> {
        self.settle_counters()?;
        for (region, &active) in self.plan.native_regions_mut().zip(&self.armed) {
            if active {
                region.reset_block_quantized_moe_traffic()?;
            }
        }
        self.phase = phase;
        Ok(())
    }

    pub fn snapshot(&mut self) -> Result<BlockQuantizedMoeTrafficSnapshot> {
        self.settle_counters()?;
        let traffic = executor::Executor::snapshot_region_traffic(
            self.plan
                .native_regions()
                .zip(&self.armed)
                .filter_map(|(r, &armed)| armed.then_some(r)),
        )?;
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
        // Even on validation failure every armed region needs disarming.
        let mut validation = Ok(());
        let mut disarm = Ok(());
        for (region, active) in self.plan.native_regions_mut().zip(&mut self.armed) {
            if !*active {
                continue;
            }
            validation = validation.and(region.finish_device_validation_boundary());
            let result = region.disarm_block_quantized_moe_traffic();
            *active = result.is_err();
            disarm = disarm.and(result);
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
        if self.armed.contains(&true)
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

mod diagnostic_queries;
mod execution_controls;
impl InferenceSession {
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
        governor: &dyn nxrt_memory_governor::MemoryAuthority,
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
        self.exec.set_release_dead_values(enabled);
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

    /// Cumulative kernel-cache statistics across the current Native regions.
    /// Dispatch prebinding excludes workspace preparation. A rebind installs
    /// a new key and counts as a miss while reusing the compiled instance.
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

    /// The session graph in the namespace used for public ports and export.
    /// A routed plan keeps its source graph here, even for one compiled region.
    /// Use [`Self::whole_native_graph`] for private whole-program metadata.
    ///
    /// This is the graph
    /// [`Self::export_ep_context`] serialises — a caller identifying the
    /// [`NodeId`](nxrt_ir::NodeId)s of a compiled partition (the
    /// [`CompiledPartition::covered_nodes`]) must read them from here so they
    /// reference the exact nodes the exporter will splice out. This is the
    /// compiler-integration seam: a real compiling EP inspects this graph to
    /// choose the subgraphs it claims.
    pub fn graph(&self) -> &nxrt_ir::Graph {
        self.exec.graph()
    }

    /// Inspect a direct program or the compiled Host region covering the
    /// entire session. A Native region alongside Device work does not qualify.
    ///
    /// Port names and IDs are local to this graph. This is not permission to
    /// alias a port or to bypass the session's binding and publication checks.
    pub fn whole_native_graph(&self) -> Option<&nxrt_ir::Graph> {
        if let Some(plan) = self.heterogeneous_plan() {
            let [region] = plan.partitions.as_slice() else {
                return None;
            };
            if !region.is_compiled_host() {
                return None;
            }
        }
        Some(self.exec.native_regions().next()?.graph())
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
mod device_binding_tests;

#[cfg(test)]
mod option_tests;

#[cfg(test)]
mod host_tensor_tests;

pub use nxrt_tensor::{HostElement, OwnedHostArray, PendingHostArray};

pub mod kv_storage;
#[cfg(all(test, target_os = "macos"))]
mod mlx_controlflow_semantic_tests;
