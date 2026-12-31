use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[cfg(test)]
use nxrt_ep_api::abi::plugin_shape_graph;
use nxrt_ep_api::abi::{
    ExternalDeviceInvocation, NativePluginSpec, PLUGIN_FUSED_DOMAIN, PLUGIN_FUSED_OP,
    PluginDeviceGeometry, PluginLibrary, PluginOutputDisposition, PluginPartitionArtifact,
    PreparedDeviceInvocation, StrictDeviceProbe, StrictDeviceRegionDiscovery, SubgraphClaim,
    is_plugin_fused_node as is_plugin_fused, shared_tensor::PluginSharedTensorAllocator,
};
use nxrt_ep_api::{
    CaptureRegionShapeStatus, DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence,
    KernelMatch, SourceRegionClaim, StructuralCaptureDecline, abi::PluginCompiledKernel,
    abi::PluginExecutionPlan,
};
use nxrt_ir::{
    Attribute, DataType, DeviceId, DeviceType, Graph, Node, NodeId, Shape, TensorLayout, ValueId,
};

use nxrt_ir::graph_rewrite::{InitializerResolver, OptimizationPass, OptimizerError, PassContext};
use nxrt_tracer::{Args, annotate_current_span_with};

const FUSION_ID_ATTR: &str = "native_plugin_fusion_id";

#[derive(Clone, Debug)]
enum EpContextOverride {
    DumpTo(std::path::PathBuf),
    Capture(std::sync::Weak<OnceLock<crate::EmbeddedEpContext>>),
    SuppressDump,
}

/// A borrowed, complete Device region with the session's ordered ports.
/// Source inspection and all output policies use the same compiled kernel.
pub struct ResidentProgram<'a> {
    session: &'a crate::InferenceSession,
    owner: &'a PluginExecutionProvider,
    kernel: &'a PluginCompiledKernel,
}

impl crate::InferenceSession {
    /// Resolve the session's complete Device program once. Partial claims,
    /// remapped ports and forwarded outputs need the execution lane.
    pub fn resident_program(&self) -> nxrt_ep_api::Result<ResidentProgram<'_>> {
        let incomplete = || {
            EpError::KernelFailed(
                "resident invocation requires one complete Device region in session port order. \
                 Use the session execution lane for routed ports or multiple regions"
                    .into(),
            )
        };
        let (owner, kernel) = self
            .exec
            .routing()
            .and_then(|routes| routes.whole_device_kernel())
            .ok_or_else(incomplete)?;
        let source = self.graph();
        let names_match = |values: &[ValueId], ports: &[crate::IoMeta]| {
            values
                .iter()
                .map(|&value| source.value(value).name.as_deref())
                .eq(ports.iter().map(|port| Some(port.name.as_str())))
        };
        if !names_match(source.inputs(), self.inputs())
            || !names_match(source.outputs(), self.outputs())
        {
            return Err(EpError::KernelFailed(
                "resident invocation requires Session ports in compiled partition order; rebuild the Session without remapping the compiled boundary".into(),
            ));
        }
        Ok(ResidentProgram {
            session: self,
            owner,
            kernel,
        })
    }
}

impl<'a> ResidentProgram<'a> {
    pub(crate) fn session(&self) -> &'a crate::InferenceSession {
        self.session
    }

    /// Require the exact instance when the caller selected a trusted provider.
    pub fn require_owner(self, expected: &PluginExecutionProvider) -> nxrt_ep_api::Result<Self> {
        if !Arc::ptr_eq(&self.owner.identity, &expected.identity) {
            return Err(EpError::KernelFailed(
                "compiled Device region belongs to a different provider instance. Prepare the invocation with the provider that compiled the session".into(),
            ));
        }
        Ok(self)
    }

    /// Ordered source graph before private plugin lowering.
    pub fn source(&self) -> &'a Graph {
        self.session.graph()
    }

    /// Prepare an independent invocation with one disposition per output.
    /// Keep prior state until the enclosing transaction commits. Invoking the
    /// handle alone does not publish session state.
    pub fn prepare(
        &self,
        dispositions: &[PluginOutputDisposition],
    ) -> nxrt_ep_api::Result<PreparedDeviceInvocation> {
        self.kernel.prepare_device_invocation(dispositions)
    }

    /// Prepare a named external producer binding. Release the session lock
    /// before acquiring the producer or running this independent invocation.
    pub fn prepare_external(&self, input: &str) -> crate::Result<ExternalDeviceInvocation> {
        if !self.session.inputs().iter().any(|port| port.name == input) {
            return Err(crate::SessionError::InputNotFound { name: input.into() });
        }
        Ok(self.kernel.prepare_external_device_invocation()?)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DevicePlacement {
    Whole,
    Governed(usize),
    #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
    Probe {
        ordinal: u32,
    },
}

/// A native execution provider that dispatches plugin-claimed fused subgraphs
/// through the Native plugin bridge with the placement policy of its spec.
pub struct PluginExecutionProvider {
    cpu: Arc<dyn ExecutionProvider>,
    identity: Arc<PluginIdentity>,
    function_matcher: std::sync::OnceLock<Option<PluginFunctionMatcher>>,
    fusion_min_net_score: i64,
    ep_context_override: Option<EpContextOverride>,
    device_placement: Option<DevicePlacement>,
}

/// A strict Device offer bound to its provider, source projection, and
/// initializer resolver. Selection does not let the caller replace any of
/// those inputs or split the offered region before compilation.
pub struct StrictDeviceRegionOffer<'a> {
    provider: &'a PluginExecutionProvider,
    source: &'a Graph,
    initializers: &'a dyn InitializerResolver,
    admission: Arc<StrictDeviceAdmission>,
}

/// Evidence for one exact source claim, reusable only with its original
/// source graph, provider registration and initializer store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StrictDeviceAdmission {
    pub(super) ports: DeviceRegionPorts,
    stream_aware: bool,
    verification: Vec<(NodeId, Option<std::num::NonZeroU8>)>,
    model_path: Option<Arc<Path>>,
    geometry: PluginDeviceGeometry,
}

/// Compile owns immutable initializers. Placement sees them in the source
/// claim, while execution binds only the confirmed invocation ports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DeviceRegionPorts {
    whole_source: bool,
    pub(super) claim: Arc<SourceRegionClaim>,
    pub(super) runtime_inputs: Arc<[ValueId]>,
}

impl DeviceRegionPorts {
    fn whole(view: &nxrt_ir::GraphView<'_>, mut claim: SourceRegionClaim) -> Self {
        let runtime_inputs = Arc::from(claim.input_values.as_slice());
        // The strict ABI has already checked complete membership and ordered
        // the invocation. Recover only referenced weights in first-use order.
        if !view.graph().initializers().is_empty() || !view.graph().sparse_initializers().is_empty()
        {
            let mut seen = HashSet::new();
            for node in view.nodes() {
                for input in view.node_dependencies(node) {
                    if view.is_initializer(input) && seen.insert(input) {
                        claim.input_values.push(view.value_id(input));
                    }
                }
            }
        }
        Self {
            whole_source: true,
            claim: Arc::new(claim),
            runtime_inputs,
        }
    }

    fn cut(claim: SourceRegionClaim, invocation: SubgraphClaim) -> Self {
        Self {
            whole_source: false,
            claim: Arc::new(claim),
            runtime_inputs: invocation.input_values.into(),
        }
    }
}

pub(crate) enum DeviceOffers<'a> {
    Whole {
        ports: DeviceRegionPorts,
        kernel: PluginCompiledKernel,
        context: Option<Box<PendingDeviceContext>>,
    },
    Cuts {
        whole_decline: EpError,
        offers: Vec<StrictDeviceRegionOffer<'a>>,
        retry: Option<DeviceRemainderRetry>,
    },
}

/// Compile can return a context before the plan has accepted the claim.
/// Only accepted partitions may be published, including on the export path.
pub(crate) struct PendingDeviceContext {
    target: ContextTarget,
    partitions: Vec<(SubgraphClaim, nxrt_ep_api::abi::PluginEpContextNode)>,
    compatibility: Option<String>,
}

enum ContextTarget {
    Cache(std::path::PathBuf),
    Capture(Arc<OnceLock<crate::EmbeddedEpContext>>),
    Export(Option<std::path::PathBuf>),
}

impl ContextTarget {
    fn requested(spec: &NativePluginSpec, context: Option<&EpContextOverride>) -> Option<Self> {
        if spec.options().get("ep.context_enable") != Some("1") {
            return None;
        }
        Some(match context {
            Some(EpContextOverride::Capture(slot)) => Self::Capture(slot.upgrade()?),
            Some(EpContextOverride::DumpTo(path)) => Self::Cache(path.clone()),
            Some(EpContextOverride::SuppressDump) => return None,
            None => Self::Export(
                spec.options()
                    .get("ep.context_file_path")
                    .filter(|path| !path.is_empty())
                    .map(Into::into),
            ),
        })
    }
}

impl PendingDeviceContext {
    pub(crate) fn publish(
        &self,
        graph: &Graph,
        initializers: Option<&dyn InitializerResolver>,
        model_path: Option<&Path>,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        let path = match &self.target {
            ContextTarget::Capture(slot) => {
                let compiled = plugin_ep_context_graph(graph, &self.partitions, initializers)
                    .map_err(OptimizerError::Fusion)?;
                let mut model = nxrt_loader::Model::new(&compiled);
                let key = crate::epcontext::COMPATIBILITY;
                if model.metadata.metadata_props.iter().any(|(k, _)| k == key) {
                    return Err(OptimizerError::Fusion(format!(
                        "source uses reserved EPContext key {key}, remove it before capture"
                    )));
                }
                if let Some(claim) = &self.compatibility {
                    model
                        .metadata
                        .metadata_props
                        .push((key.into(), claim.clone()));
                }
                let wrapper = nxrt_loader::encode_model(&model).map_err(|e| {
                    OptimizerError::Fusion(format!("encode embedded EPContext: {e}"))
                })?;
                return slot.set(crate::EmbeddedEpContext {
                    wrapper,
                    compatibility: self.compatibility.clone(),
                }).map_err(|_| OptimizerError::Fusion(
                    "multiple EPContexts for one stage, capture a single complete Device claim".into()
                ));
            }
            ContextTarget::Cache(path) => Some(path.as_path()),
            ContextTarget::Export(path) => path.as_deref(),
        };
        if let Err(err) = write_plugin_ep_context_model(
            graph,
            &self.partitions,
            path,
            model_path,
            initializers,
            self.compatibility.as_deref(),
        ) {
            if matches!(self.target, ContextTarget::Export(_)) {
                return Err(OptimizerError::Fusion(format!(
                    "write plugin EPContext model: {err}"
                )));
            }
            eprintln!("[onnx-genai-warning] optional EPContext disk cache write skipped: {err}");
        }
        Ok(())
    }
}

pub(crate) struct DeviceRemainderRetry {
    remaining: usize,
    declined: HashMap<NodeId, Vec<SubgraphClaim>>,
}

pub(crate) struct DeviceRemainderBudget<'a> {
    pub remaining: &'a mut usize,
    pub requires_device: &'a dyn Fn(NodeId) -> bool,
    pub needs_confirmation: &'a dyn Fn(&SourceRegionClaim) -> bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) enum WholeDeviceAdmission<'a> {
    #[default]
    Probe,
    // Only valid for the same source and governed registration in this build.
    PreviousDecline(&'a str),
}

pub(crate) const MAX_OPTIONAL_DEVICE_REGION_PROBES: usize = 64;
const MAX_OPTIONAL_HOST_REGION_PROBES: usize = 64;

pub(crate) fn validate_static_device_source_offer(
    projection: &Graph,
    claim: &SourceRegionClaim,
) -> nxrt_ep_api::Result<()> {
    StrictDeviceProbe::validate_static_ports(
        projection,
        claim
            .input_values
            .iter()
            .chain(&claim.output_values)
            .copied(),
    )?;
    if !projection.model_functions.is_empty() {
        StrictDeviceProbe::validate_retained_functions(projection, claim.node_ids.iter().copied())?;
    }
    Ok(())
}

enum StrictDeviceRegions<'a> {
    Remaining {
        retained: &'a [&'a [NodeId]],
        required: bool,
    },
    Exact {
        claims: Vec<SourceRegionClaim>,
        required: bool,
        recovery_budget: Option<&'a mut usize>,
    },
    RawCandidates(Vec<SourceRegionClaim>),
}

pub(crate) fn propose_remaining_device_regions(
    ports: &nxrt_ep_api::abi::OrtGraphView<'_, '_>,
    retained: &[&[NodeId]],
) -> nxrt_ep_api::Result<Vec<SourceRegionClaim>> {
    Ok(ports
        .partition_remaining_nodes(retained, |_| true)?
        .into_iter()
        .map(Into::into)
        .collect())
}

/// One discovery scope binds every confirmed region to the same source,
/// resolver and registration, regardless of how the cuts were proposed.
struct DeviceOfferSource<'a> {
    provider: &'a PluginExecutionProvider,
    graph: &'a Graph,
    initializers: &'a dyn InitializerResolver,
    model_path: Option<Arc<Path>>,
    geometry: PluginDeviceGeometry,
}

impl<'a> DeviceOfferSource<'a> {
    fn offer(
        &self,
        region: &Graph,
        ports: DeviceRegionPorts,
        stream_aware: bool,
    ) -> StrictDeviceRegionOffer<'a> {
        StrictDeviceRegionOffer {
            provider: self.provider,
            source: self.graph,
            initializers: self.initializers,
            admission: Arc::new(StrictDeviceAdmission {
                ports,
                stream_aware,
                verification: changed_plugin_verification(self.graph, region),
                model_path: self.model_path.clone(),
                geometry: self.geometry,
            }),
        }
    }
}

/// Compile one program or a selected set with the same effective registration.
/// Only a selected batch needs the repeated-Compile and stream guarantees.
struct RegionCompiler<'a> {
    spec: &'a NativePluginSpec,
    library: &'a PluginLibrary,
    cpu: &'a Arc<dyn ExecutionProvider>,
    initializers: Option<&'a dyn InitializerResolver>,
    model_path: Option<&'a Path>,
}

impl RegionCompiler<'_> {
    fn compile<'g>(
        &self,
        graph: &'g Graph,
        requirement: nxrt_ep_api::abi::PluginClaimRequirement,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::abi::PluginGraphCompilation<'g>> {
        let geometry = self
            .spec
            .contract()
            .resident_binding()
            .map_or(PluginDeviceGeometry::Static, |(_, geometry)| geometry);
        // SAFETY: the strict spec constructor certifies explicit extents.
        unsafe {
            PluginExecutionPlan::compile_region_with_geometry(
                graph,
                self.initializers,
                self.library,
                self.spec.registration(),
                self.spec.device_label(),
                self.cpu.clone(),
                requirement,
                geometry,
                self.model_path,
            )
        }
    }

    /// SAFETY: the caller certifies repeated Compile on this registration.
    unsafe fn compile_batch(
        &self,
        offers: &[StrictDeviceRegionOffer<'_>],
        geometry: PluginDeviceGeometry,
        stream_aware: bool,
    ) -> nxrt_ep_api::Result<Vec<PluginCompiledKernel>> {
        // SAFETY: repeated Compile is certified by the caller and geometry
        // was admitted on this same registration.
        unsafe {
            PluginExecutionPlan::compile_strict_device_regions(
                offers.iter().map(StrictDeviceRegionOffer::materialize),
                self.initializers,
                self.library,
                self.spec.registration(),
                self.spec.device_label(),
                self.cpu.clone(),
                geometry,
                self.model_path,
                stream_aware,
            )
        }
    }
}

impl<'a> StrictDeviceRegionOffer<'a> {
    /// Rebind an admission after the selected plan has checked the original
    /// source graph, provider, ordered claim and initializer-store identity.
    pub(crate) fn from_selected_admission(
        provider: &'a PluginExecutionProvider,
        source: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        admission: Arc<StrictDeviceAdmission>,
    ) -> Self {
        Self {
            provider,
            source,
            initializers,
            admission,
        }
    }

    pub(crate) fn admission(&self) -> &Arc<StrictDeviceAdmission> {
        &self.admission
    }

    pub fn claim(&self) -> &SourceRegionClaim {
        &self.admission.ports.claim
    }

    /// Ordered invocation inputs, without the provider-owned initializers.
    pub fn runtime_inputs(&self) -> &[ValueId] {
        &self.admission.ports.runtime_inputs
    }

    fn materialize(&self) -> nxrt_ep_api::Result<Cow<'_, Graph>> {
        let mut region = if self.admission.ports.whole_source {
            Cow::Borrowed(self.source)
        } else {
            Cow::Owned(isolate_strict_device_region(self.source, self.claim())?)
        };
        if !self.admission.verification.is_empty() {
            let region = region.to_mut();
            for &(id, tag) in &self.admission.verification {
                region
                    .node_mut(id)
                    .set_verified_function_specialization(tag);
            }
        }
        Ok(region)
    }

    /// Compile the selected region without probing any alternate region or
    /// falling back. The strict compiler revalidates the complete boundary.
    pub fn compile(self) -> nxrt_ep_api::Result<PluginCompiledKernel> {
        let provider = self.provider;
        let (spec, library) = provider
            .identity
            .effective_configuration(provider.ep_context_override.as_ref())?;
        let graph = self.materialize()?;
        let compilation = RegionCompiler {
            spec: &spec,
            library: &library,
            cpu: &provider.cpu,
            initializers: Some(self.initializers),
            model_path: self.admission.model_path.as_deref(),
        }
        .compile(
            &graph,
            nxrt_ep_api::abi::PluginClaimRequirement::AtLeastOneNode,
        )?;
        compilation.plan().kernel(0).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "provider '{}' did not compile the selected Device region {:?}; query a new offer after correcting the provider configuration",
                provider.name(),
                self.claim().node_ids,
            ))
        })
    }

    /// Compile selected regions from one source and provider on one runtime.
    /// Kernels are returned in offer order. The selected regions must be
    /// disjoint and schedulable as indivisible units alongside the uncovered
    /// source nodes. An error publishes no kernels.
    ///
    /// # Safety
    /// The configured Device plugin must keep earlier compute infos valid
    /// until released, even if a later GetCapability or Compile on that EP
    /// fails. A strict Device registration alone does not certify this.
    pub unsafe fn compile_together(
        offers: Vec<Self>,
    ) -> nxrt_ep_api::Result<Vec<PluginCompiledKernel>> {
        if offers.is_empty() {
            return Ok(Vec::new());
        }
        // SAFETY: caller guarantees repeated compilation on this provider.
        unsafe { DeviceBatch::new(&offers)?.compile() }
    }
}

/// Keep the stream proof tied to the exact immutable offers until Compile.
pub(crate) struct DeviceBatch<'s, 'a> {
    offers: &'s [StrictDeviceRegionOffer<'a>],
    first: &'s StrictDeviceRegionOffer<'a>,
}

impl<'s, 'a> DeviceBatch<'s, 'a> {
    pub(crate) fn new(offers: &'s [StrictDeviceRegionOffer<'a>]) -> nxrt_ep_api::Result<Self> {
        let Some(first) = offers.first() else {
            return Err(EpError::KernelFailed(
                "a Device batch needs at least one offer; select a complete cover before compiling"
                    .into(),
            ));
        };
        if offers
            .iter()
            .any(|offer| offer.admission.stream_aware != first.admission.stream_aware)
        {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' reported conflicting stream capabilities for the same Device registration; use one stable factory configuration for all cuts",
                first.provider.name(),
            )));
        }
        Ok(Self { offers, first })
    }

    pub(crate) fn stream_aware(&self) -> bool {
        self.first.admission.stream_aware
    }

    /// Requires the same repeated-Compile guarantee as compile_together.
    pub(crate) unsafe fn compile(self) -> nxrt_ep_api::Result<Vec<PluginCompiledKernel>> {
        let Self { offers, first } = self;
        if offers.iter().any(|offer| {
            !std::ptr::eq(offer.provider, first.provider)
                || !std::ptr::eq(offer.source, first.source)
                || !std::ptr::eq(offer.initializers, first.initializers)
                || offer.admission.geometry != first.admission.geometry
                || offer.admission.model_path != first.admission.model_path
        }) {
            return Err(EpError::KernelFailed(
                "selected Device regions must use the exact same source, initializer resolver, model path, and provider configuration; query them together before compiling".into(),
            ));
        }
        let cache = nxrt_ir::GraphViewCache::build(first.source)?;
        let view = nxrt_ir::GraphView::new(first.source, &cache);
        let members: Vec<_> = offers
            .iter()
            .map(|offer| offer.claim().node_ids.as_slice())
            .collect();
        nxrt_ep_api::abi::OrtGraphView::new(&view)
            .partition_remaining_nodes(&members, |_| false)?;

        let provider = first.provider;
        let (spec, library) = provider
            .identity
            .effective_configuration(provider.ep_context_override.as_ref())?;
        let compiler = RegionCompiler {
            spec: &spec,
            library: &library,
            cpu: &provider.cpu,
            initializers: Some(first.initializers),
            model_path: first.admission.model_path.as_deref(),
        };
        // SAFETY: the caller certifies repeated Compile on this exact provider.
        unsafe {
            compiler.compile_batch(
                offers,
                first.admission.geometry,
                first.admission.stream_aware,
            )
        }
    }
}

fn isolate_strict_device_region(
    graph: &Graph,
    claim: &SourceRegionClaim,
) -> Result<Graph, nxrt_ir::IrError> {
    let mut region =
        graph.isolate_region(&claim.node_ids, &claim.input_values, &claim.output_values)?;
    region.set_inputs(strict_device_runtime_inputs(graph, &claim.input_values).collect());
    Ok(region)
}

fn isolate_host_plugin_region(
    graph: &Graph,
    claim: &SourceRegionClaim,
) -> nxrt_ep_api::Result<Graph> {
    let mut region =
        graph.isolate_region(&claim.node_ids, &claim.input_values, &claim.output_values)?;
    region.set_inputs(
        claim
            .input_values
            .iter()
            .copied()
            .filter(|&id| !graph.is_constant_initializer(id))
            .collect(),
    );
    Ok(region)
}

pub(crate) fn strict_device_runtime_inputs<'a>(
    graph: &'a Graph,
    inputs: &'a [ValueId],
) -> impl Iterator<Item = ValueId> + 'a {
    inputs
        .iter()
        .copied()
        .filter(|id| !graph.is_initializer(*id) || graph.inputs().contains(id))
}

// Call only after validating unique, live members and exact source ports.
// Equal runtime ports alone are insufficient: isolation can prune initializers.
fn repeats_device_invocation(graph: &Graph, source: &Graph, claim: &SourceRegionClaim) -> bool {
    claim.node_ids.len() == source.num_nodes()
        && strict_device_runtime_inputs(graph, &claim.input_values)
            .eq(source.inputs().iter().copied())
        && claim.output_values == source.outputs()
        && claim
            .input_values
            .iter()
            .filter(|&&id| source.is_initializer(id))
            .count()
            == source.initializers().len() + source.sparse_initializers().len()
}

fn previously_declined_device_cut(
    graph: &Graph,
    declined: &HashMap<NodeId, Vec<SubgraphClaim>>,
    nodes: &[NodeId],
    inputs: &[ValueId],
    outputs: &[ValueId],
) -> bool {
    nodes
        .iter()
        .min()
        .and_then(|id| declined.get(id))
        .is_some_and(|prior| {
            prior.iter().any(|claim| {
                claim.node_ids.len() == nodes.len()
                    && claim.output_values == outputs
                    && strict_device_runtime_inputs(graph, &claim.input_values)
                        .eq(strict_device_runtime_inputs(graph, inputs))
                    && nodes
                        .iter()
                        .all(|id| claim.node_ids.binary_search(id).is_ok())
            })
        })
}

fn remember_declined_device_cut(
    declined: &mut HashMap<NodeId, Vec<SubgraphClaim>>,
    mut claim: SubgraphClaim,
) {
    claim.node_ids.sort_unstable();
    declined.entry(claim.node_ids[0]).or_default().push(claim);
}

fn resolve_device_model_path(model_path: Option<&Path>) -> nxrt_ep_api::Result<Option<Arc<Path>>> {
    model_path
        .map(|path| {
            std::path::absolute(path).map(Arc::from).map_err(|error| {
                EpError::KernelFailed(format!(
                    "cannot resolve strict Device model path '{}': {error}; supply an absolute source path",
                    path.display(),
                ))
            })
        })
        .transpose()
}

struct PluginFunctionMatcher {
    callback: ModelFunctionCallback,
    library: PluginLibrary,
}

enum ModelFunctionCallback {
    Image(nxrt_ep_api::abi::RetainModelFunction),
    Configured,
}

impl PluginFunctionMatcher {
    fn load(library: &PluginLibrary, spec: &NativePluginSpec) -> Option<Self> {
        use nxrt_ep_api::abi::{
            PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry,
        };
        let callback = if matches!(
            spec.contract().resident_binding(),
            Some((
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Symbolic
            ))
        ) && spec.options().pre_factory_iter().next().is_some()
            && library.has_configured_model_function_matcher()
        {
            ModelFunctionCallback::Configured
        } else {
            // SAFETY: this matcher retains the image and calls the function
            // only with a live encoded FunctionProto.
            ModelFunctionCallback::Image(unsafe { library.retain_model_function()? })
        };
        Some(Self {
            callback,
            library: library.clone(),
        })
    }

    fn retains(&self, function: &nxrt_ir::onnx::FunctionProto, opset: u64) -> bool {
        self.classify(function, opset) != 0
    }

    fn classify(&self, function: &nxrt_ir::onnx::FunctionProto, opset: u64) -> u8 {
        use prost::Message as _;
        const MAX_DECLARATION_BYTES: usize = 16 * 1024;
        if function.encoded_len() > MAX_DECLARATION_BYTES {
            return 0;
        }
        let bytes = function.encode_to_vec();
        match self.callback {
            ModelFunctionCallback::Configured => {
                // SAFETY: this variant is acquired only for the pinned
                // plugin-enumerated standard strict symbolic Device profile.
                unsafe {
                    self.library
                        .classify_configured_model_function(&bytes, opset)
                }
                .unwrap_or(0)
            }
            ModelFunctionCallback::Image(callback) => {
                // SAFETY: the plugin stays loaded and these bytes remain live
                // for this synchronous call.
                unsafe { callback(bytes.as_ptr(), bytes.len(), opset) }
            }
        }
    }
}

struct PluginIdentity {
    spec: NativePluginSpec,
    image: OnceLock<PluginLibrary>,
}

impl PluginIdentity {
    fn effective_configuration(
        &self,
        context: Option<&EpContextOverride>,
    ) -> nxrt_ep_api::Result<(Cow<'_, NativePluginSpec>, Cow<'_, PluginLibrary>)> {
        let library = self.library()?;
        let spec = match context {
            None => return Ok((Cow::Borrowed(&self.spec), Cow::Borrowed(library))),
            Some(EpContextOverride::Capture(slot)) if slot.strong_count() > 0 => {
                self.spec.with_embedded_ep_context()?
            }
            Some(EpContextOverride::DumpTo(path)) => {
                self.spec.with_ep_context_options(true, Some(path))?
            }
            Some(EpContextOverride::SuppressDump | EpContextOverride::Capture(_)) => {
                self.spec.with_ep_context_options(false, None)?
            }
        };
        let library = library.clone().with_session_config(spec.options().clone());
        Ok((Cow::Owned(spec), Cow::Owned(library)))
    }

    fn library(&self) -> nxrt_ep_api::Result<&PluginLibrary> {
        if let Some(library) = self.image.get() {
            return Ok(library);
        }
        // SAFETY: only explicitly configured trusted plugin images reach a provider.
        let library = unsafe { PluginLibrary::open_native(&self.spec) }?;
        // Concurrent callers use whichever loaded image this provider pins
        // first, including when a package update replaces the path on disk.
        Ok(self.image.get_or_init(|| library))
    }

    fn function_matcher(&self) -> Option<PluginFunctionMatcher> {
        PluginFunctionMatcher::load(self.library().ok()?, &self.spec)
    }
}
fn artifact_kernel(
    node: &Node,
    provider: &Arc<PluginIdentity>,
) -> nxrt_ep_api::Result<PluginCompiledKernel> {
    Ok(PluginPartitionArtifact::for_owner(node, provider)?
        .kernel()
        .clone())
}

pub(crate) fn resident_device_plugin(
    provider: &dyn ExecutionProvider,
) -> Option<&PluginExecutionProvider> {
    provider
        .as_any()?
        .downcast_ref::<PluginExecutionProvider>()
        .filter(|plugin| plugin.spec().contract().resident_binding().is_some())
}

impl PluginExecutionProvider {
    pub(crate) fn verifies_live_device_functions(&self, graph: &Graph) -> bool {
        self.verifies_device_function_members(graph, graph.nodes().keys())
    }

    pub(crate) fn verifies_device_function_members(
        &self,
        graph: &Graph,
        members: impl IntoIterator<Item = NodeId>,
    ) -> bool {
        if !graph.subgraphs().is_empty() {
            return false;
        }
        let matcher = self
            .function_matcher
            .get_or_init(|| self.identity.function_matcher());
        members.into_iter().all(|id| {
            let Some(node) = graph.try_node(id) else {
                return false;
            };
            let key = nxrt_ir::ModelFunctionKey::from_node(node);
            if !graph.model_functions.contains_key(&key) {
                return true;
            }
            // A permissive matcher is not proof of the canonical Device body.
            nxrt_ir::gguf_functions::verify_model_function_in_catalog(&graph.model_functions, &key)
                .is_some_and(|(_, tag)| {
                    verified_model_function(graph, graph, id, matcher.as_ref()) == Some(tag.get())
                })
        })
    }

    /// Discover compilation-ready strict Device regions. Already retained
    /// regions are indivisible and excluded from the returned offers. With
    /// none retained, only a complete source claim is considered.
    pub fn strict_device_region_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        retained: &[&[NodeId]],
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            model_path,
            StrictDeviceRegions::Remaining {
                retained,
                required: false,
            },
        )
    }

    pub(crate) fn strict_device_cover_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        retained: &[&[NodeId]],
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            None,
            StrictDeviceRegions::Remaining {
                retained,
                required: true,
            },
        )
    }

    pub(crate) fn strict_exact_device_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        regions: Vec<SourceRegionClaim>,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.assigned_device_offers(graph, initializers, None, regions, true)
    }

    pub(crate) fn assigned_device_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        claims: Vec<SourceRegionClaim>,
        required: bool,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            model_path,
            StrictDeviceRegions::Exact {
                claims,
                required,
                recovery_budget: None,
            },
        )
    }

    /// Pins specify owners, not fused boundaries. When a proposed cut cleanly
    /// declines, ask this provider for a complete cover of just that cut.
    pub(crate) fn pinned_device_cover_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        claims: Vec<SourceRegionClaim>,
        required: bool,
        recovery_budget: &mut usize,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            model_path,
            StrictDeviceRegions::Exact {
                claims,
                required,
                recovery_budget: Some(recovery_budget),
            },
        )
    }

    pub(crate) fn confirm_raw_device_candidates<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        claims: Vec<SourceRegionClaim>,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            model_path,
            StrictDeviceRegions::RawCandidates(claims),
        )
    }

    pub(crate) fn source_device_candidates<'g>(
        &self,
        graph: &'g Graph,
        initializers: &dyn InitializerResolver,
        model_path: Option<&Path>,
    ) -> nxrt_ep_api::Result<(Cow<'g, Graph>, Vec<SourceRegionClaim>)> {
        let model_path = resolve_device_model_path(model_path)?;
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let projection = self.device_proposal_projection(graph);
        let claims = StrictDeviceProbe::source_candidates(
            &projection,
            Some(initializers),
            &library,
            spec.registration(),
            model_path.as_deref(),
            self.cpu.resource_domain(),
        )?
        .into_iter()
        .map(Into::into)
        .collect();
        Ok((projection, claims))
    }

    pub(crate) fn source_device_remainder_candidates(
        &self,
        graph: &Graph,
        initializers: &dyn InitializerResolver,
        model_path: Option<&Path>,
        retained: &[&[NodeId]],
        budget: DeviceRemainderBudget<'_>,
    ) -> nxrt_ep_api::Result<Vec<SourceRegionClaim>> {
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let boundary = nxrt_ep_api::abi::OrtGraphView::new(&view);
        let mut cuts = propose_remaining_device_regions(&boundary, retained)?;
        let requires_device =
            |claim: &SourceRegionClaim| claim.node_ids.iter().copied().any(budget.requires_device);
        cuts.sort_by_key(|claim| !requires_device(claim));
        let model_path = resolve_device_model_path(model_path)?;
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let mut probe =
            StrictDeviceProbe::new(&library, spec.registration(), PluginDeviceGeometry::Static)?;
        let mut claims = Vec::new();
        let mut reserved = 0;
        for cut in cuts {
            // A projection query and at least one novel confirmation must
            // fit without consuming slots already needed by required offers.
            if budget.remaining.saturating_sub(reserved) <= 1 {
                break;
            }
            *budget.remaining -= 1;
            let source = isolate_strict_device_region(graph, &cut)?;
            let projection = self.device_proposal_projection(&source);
            for claim in probe
                .propose(
                    &projection,
                    Some(initializers),
                    model_path.as_deref(),
                    self.cpu.resource_domain(),
                )?
                .into_iter()
                .map(SourceRegionClaim::from)
            {
                if requires_device(&claim) && (budget.needs_confirmation)(&claim) {
                    reserved += 1;
                }
                claims.push(claim);
            }
        }
        Ok(claims)
    }

    fn offered_governed_device_cuts<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        retained: &[&[NodeId]],
        confirmed: &[StrictDeviceRegionOffer<'_>],
        retry: Option<DeviceRemainderRetry>,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let boundary = nxrt_ep_api::abi::OrtGraphView::new(&view);
        let model_path = resolve_device_model_path(model_path)?;
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let mut probe =
            StrictDeviceProbe::new(&library, spec.registration(), PluginDeviceGeometry::Static)?;
        let mut remaining = retry
            .as_ref()
            .map_or(MAX_OPTIONAL_DEVICE_REGION_PROBES, |retry| retry.remaining);
        let mut bindable = Vec::new();
        let mut discover = |source: &Graph, is_remainder: bool| {
            if is_remainder {
                // Unlike the one whole-source callback, a retained cover
                // can produce arbitrarily many discovery projections.
                remaining -= 1;
            }
            let projection = self.device_proposal_projection(source);
            let proposals = probe.propose(
                &projection,
                Some(initializers),
                model_path.as_deref(),
                self.cpu.resource_domain(),
            )?;
            for claim in proposals.into_iter().map(SourceRegionClaim::from) {
                if !boundary.classify_boundary(&claim).is_exact() {
                    return Err(EpError::KernelFailed(format!(
                        "provider '{}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                        self.name(),
                        claim.node_ids,
                    )));
                }
                let already_probed = match &retry {
                    Some(retry) => {
                        claim.node_ids.len() < 2
                            || previously_declined_device_cut(
                                graph,
                                &retry.declined,
                                &claim.node_ids,
                                &claim.input_values,
                                &claim.output_values,
                            )
                    }
                    None => repeats_device_invocation(graph, source, &claim),
                };
                if already_probed || remaining == 0 {
                    continue;
                }
                if let Err(reason) = validate_static_device_source_offer(&projection, &claim) {
                    tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining unbindable Device source offer");
                    continue;
                }
                remaining -= 1;
                bindable.push(claim);
            }
            Ok(remaining > 1)
        };
        if retained.is_empty() {
            discover(graph, false)?;
        } else {
            let covered: HashSet<_> = confirmed
                .iter()
                .flat_map(|offer| offer.claim().node_ids.iter().copied())
                .collect();
            // This complement supplies provider discovery context only.
            // It never authorizes a region that the provider did not offer.
            for remainder in propose_remaining_device_regions(&boundary, retained)? {
                if retry.is_some() && remainder.node_ids.len() < 2 {
                    continue;
                }
                if remainder.node_ids.iter().any(|id| covered.contains(id)) {
                    // Exact confirmation cannot accept part of a remainder.
                    continue;
                }
                let source = isolate_strict_device_region(graph, &remainder)?;
                if !discover(&source, true)? {
                    break;
                }
            }
        }
        drop(probe);
        self.confirm_raw_device_candidates(graph, initializers, model_path.as_deref(), bindable)
    }

    pub(crate) fn refine_automatic_device_remainders<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        confirmed: &[StrictDeviceRegionOffer<'a>],
        retry: DeviceRemainderRetry,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        let retained: Vec<_> = confirmed
            .iter()
            .map(|offer| offer.claim().node_ids.as_slice())
            .collect();
        self.offered_governed_device_cuts(
            graph,
            initializers,
            model_path,
            &retained,
            &[],
            Some(retry),
        )
    }

    pub(crate) fn device_proposal_projection<'g>(&self, graph: &'g Graph) -> Cow<'g, Graph> {
        let matcher = self
            .function_matcher
            .get_or_init(|| self.identity.function_matcher());
        verified_plugin_projection(Cow::Borrowed(graph), matcher.as_ref())
    }

    pub(crate) fn automatic_device_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        policy: crate::hetero::DeviceCoverPolicy,
        permit_cuts: bool,
        whole: WholeDeviceAdmission<'_>,
    ) -> nxrt_ep_api::Result<DeviceOffers<'a>> {
        use crate::hetero::DeviceCoverPolicy;
        use nxrt_ep_api::abi::OrtGraphView;
        let model_path = resolve_device_model_path(model_path)?;
        let Some((_, geometry)) = self.spec().contract().resident_binding() else {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' needs a strict Device registration to discover mixed offers",
                self.name(),
            )));
        };
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let partition = OrtGraphView::new(&view);
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let matcher = self
            .function_matcher
            .get_or_init(|| self.identity.function_matcher());
        let projection = verified_plugin_projection(Cow::Borrowed(graph), matcher.as_ref());
        let domain = self.cpu.resource_domain();
        let source = DeviceOfferSource {
            provider: self,
            graph,
            initializers,
            model_path: model_path.clone(),
            geometry,
        };

        // Whole compilation checks geometry and GetCapability before Compile.
        // Only its pre-Compile decline can authorize searching for cuts.
        let whole_attempt = match whole {
            WholeDeviceAdmission::PreviousDecline(reason) => {
                Err(EpError::DeviceClaimDeclined(reason.to_owned()))
            }
            WholeDeviceAdmission::Probe => RegionCompiler {
                spec: &spec,
                library: &library,
                cpu: &self.cpu,
                initializers: Some(initializers),
                model_path: model_path.as_deref(),
            }
            .compile(
                &projection,
                nxrt_ep_api::abi::PluginClaimRequirement::AtLeastOneNode,
            ),
        };
        let whole_decline = match whole_attempt {
            Ok(compilation) => {
                let [claim] = compilation.claims() else {
                    return Err(EpError::KernelFailed(format!(
                        "provider '{}' must compile exactly one complete Device claim. Check the strict plugin registration",
                        self.name(),
                    )));
                };
                let kernel = compilation.plan().kernel(0).ok_or_else(|| EpError::KernelFailed(format!(
                        "provider '{}' omitted the complete Device kernel. Check the plugin Compile callback", self.name(),
                    )))?;
                let plan = compilation.plan();
                let context = match (
                    ContextTarget::requested(&spec, self.ep_context_override.as_ref()),
                    plan.ep_context_nodes().first(),
                ) {
                    (Some(target), Some(Some(node))) => Some(Box::new(PendingDeviceContext {
                        target,
                        partitions: vec![(claim.clone(), node.clone())],
                        compatibility: plan.compatibility_info().map(str::to_owned),
                    })),
                    _ => None,
                };
                return Ok(DeviceOffers::Whole {
                    ports: DeviceRegionPorts::whole(&view, claim.clone().into()),
                    kernel,
                    context,
                });
            }
            Err(decline @ EpError::DeviceClaimDeclined(_)) => decline,
            Err(error) => return Err(error),
        };
        if !permit_cuts || matches!(policy, DeviceCoverPolicy::WholeDevice(_)) {
            return Ok(DeviceOffers::Cuts {
                whole_decline,
                offers: Vec::new(),
                retry: None,
            });
        }

        let candidates = StrictDeviceProbe::source_candidates(
            &projection,
            Some(initializers),
            &library,
            spec.registration(),
            model_path.as_deref(),
            domain,
        )?;
        // Isolating a proposal currently clones source arenas; bound this
        // optional search rather than probing every leaf of a large miss.
        let mut remaining_probes = MAX_OPTIONAL_DEVICE_REGION_PROBES;
        let mut probe = StrictDeviceProbe::new(&library, spec.registration(), geometry)?;
        let mut confirm = |candidate: &SubgraphClaim,
                           remaining_probes: &mut usize|
         -> nxrt_ep_api::Result<_> {
            if *remaining_probes == 0 {
                return Ok(None);
            }
            let mut claim = SourceRegionClaim::from(candidate.clone());
            if !partition.classify_boundary(&claim).is_exact() {
                return Err(EpError::KernelFailed(format!(
                    "provider '{}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                    self.name(),
                    claim.node_ids,
                )));
            }
            if repeats_device_invocation(&projection, &projection, &claim) {
                tracing::trace!(
                    provider = self.name(),
                    "skipping an identical declined whole Device invocation"
                );
                return Ok(None);
            }
            if geometry == PluginDeviceGeometry::Static
                && let Err(reason) = StrictDeviceProbe::validate_static_ports(
                    &projection,
                    claim
                        .input_values
                        .iter()
                        .chain(&claim.output_values)
                        .copied(),
                )
            {
                tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining unbindable Device cut before exact probing");
                return Ok(None);
            }
            if !projection.model_functions.is_empty()
                && let Err(reason) = StrictDeviceProbe::validate_retained_functions(
                    &projection,
                    claim.node_ids.iter().copied(),
                )
            {
                tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining unverified Device functions before exact probing");
                return Ok(None);
            }
            *remaining_probes -= 1;
            let region = isolate_strict_device_region(&projection, &claim)?;
            match probe.confirm(&region, Some(initializers), model_path.as_deref(), domain)? {
                StrictDeviceRegionDiscovery::Complete {
                    claim: accepted,
                    lowered_work,
                    stream_aware,
                } => {
                    claim.lowered_work = lowered_work;
                    Ok(Some(source.offer(
                        &region,
                        DeviceRegionPorts::cut(claim, accepted),
                        stream_aware,
                    )))
                }
                StrictDeviceRegionDiscovery::Declined(reason) => {
                    tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining Device placement candidate");
                    Ok(None)
                }
            }
        };
        let mut claims = Vec::new();
        let mut offers = Vec::new();
        let mut members = std::collections::HashMap::new();
        let mut declined = HashMap::new();
        for candidate in candidates {
            if remaining_probes == 0 {
                break;
            }
            if candidate.node_ids.iter().any(|id| members.contains_key(id)) {
                continue;
            }
            if let Some(offer) = confirm(&candidate, &mut remaining_probes)? {
                members.extend(candidate.node_ids.iter().map(|&id| (id, offers.len())));
                claims.push(candidate);
                offers.push(Some(offer));
            } else {
                remember_declined_device_cut(&mut declined, candidate);
            }
        }
        for index in view.nodes() {
            if remaining_probes == 0 {
                break;
            }
            let id = view.node_id(index);
            if members.contains_key(&id) {
                continue;
            }
            // A legacy singleton can lower to work the ordinary registry
            // never claimed in source coordinates.
            let singleton =
                SourceRegionClaim::from_membership(&view, &[index], |node| node == index);
            if previously_declined_device_cut(
                graph,
                &declined,
                &singleton.node_ids,
                &singleton.input_values,
                &singleton.output_values,
            ) {
                continue;
            }
            let candidate = SubgraphClaim {
                ep_id: nxrt_ep_api::EpId(0),
                node_ids: singleton.node_ids,
                input_values: singleton.input_values,
                output_values: singleton.output_values,
                meta_def: None,
            };
            if let Some(offer) = confirm(&candidate, &mut remaining_probes)? {
                members.insert(id, offers.len());
                claims.push(candidate);
                offers.push(Some(offer));
            }
        }
        if claims.is_empty() {
            return Ok(DeviceOffers::Cuts {
                whole_decline,
                offers: Vec::new(),
                retry: None,
            });
        }
        let coalesced = partition.coalesce_claims(&claims).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "provider '{}' returned Device offers that do not form an acyclic cover; correct the capability callback",
                self.name(),
            ))
        })?;
        let mut result = Vec::with_capacity(coalesced.len());
        for candidate in coalesced {
            let mut components: Vec<_> = candidate.node_ids.iter().map(|id| members[id]).collect();
            components.sort_unstable();
            components.dedup();
            if components.len() > 1
                && !previously_declined_device_cut(
                    graph,
                    &declined,
                    &candidate.node_ids,
                    &candidate.input_values,
                    &candidate.output_values,
                )
            {
                if let Some(offer) = confirm(&candidate, &mut remaining_probes)? {
                    result.push(offer);
                    continue;
                }
                remember_declined_device_cut(&mut declined, candidate);
            }
            result.extend(components.into_iter().map(|index| {
                offers[index]
                    .take()
                    .expect("coalescing does not split source claims")
            }));
        }
        let retry = (self.is_governed_static_device() && remaining_probes > 1).then_some(
            DeviceRemainderRetry {
                remaining: remaining_probes,
                declined,
            },
        );
        Ok(DeviceOffers::Cuts {
            whole_decline,
            offers: result,
            retry,
        })
    }

    fn discover_strict_device_regions<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        selection: StrictDeviceRegions<'_>,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        let Some((_, geometry)) = self.spec().contract().resident_binding() else {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' is not configured for strict Device execution; use the strict Device profile to discover closed Device offers",
                self.name(),
            )));
        };
        let model_path = resolve_device_model_path(model_path)?;
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let matcher = self
            .function_matcher
            .get_or_init(|| self.identity.function_matcher());
        let require_complete_cover = match &selection {
            StrictDeviceRegions::Remaining { required, .. }
            | StrictDeviceRegions::Exact { required, .. } => *required,
            StrictDeviceRegions::RawCandidates(_) => false,
        };
        let exact = matches!(&selection, StrictDeviceRegions::Exact { .. });
        let reuse_probe = matches!(&selection, StrictDeviceRegions::RawCandidates(_))
            || self.is_governed_static_device();
        let mut batch_probe = reuse_probe
            .then(|| StrictDeviceProbe::new(&library, spec.registration(), geometry))
            .transpose()?;
        let mut discover = |candidate: &Graph| match &mut batch_probe {
            Some(probe) => probe.confirm(
                candidate,
                Some(initializers),
                model_path.as_deref(),
                self.cpu.resource_domain(),
            ),
            None => PluginExecutionPlan::discover_strict_device_claim(
                candidate,
                Some(initializers),
                &library,
                spec.registration(),
                geometry,
                model_path.as_deref(),
                self.cpu.resource_domain(),
            ),
        };
        let required_decline = |label: std::fmt::Arguments<'_>, reason: &EpError| {
            EpError::KernelFailed(format!(
                "provider '{}' declined {label}: {reason}; choose an admitted cut or move unsupported nodes to Host",
                self.name(),
            ))
        };
        let source = DeviceOfferSource {
            provider: self,
            graph,
            initializers,
            model_path: model_path.clone(),
            geometry,
        };
        if matches!(&selection, StrictDeviceRegions::Remaining { retained, .. } if retained.is_empty())
        {
            let region = verified_plugin_projection(Cow::Borrowed(graph), matcher.as_ref());
            let (claim, lowered_work, stream_aware) = match discover(&region)? {
                StrictDeviceRegionDiscovery::Complete {
                    claim,
                    lowered_work,
                    stream_aware,
                } => (claim, lowered_work, stream_aware),
                StrictDeviceRegionDiscovery::Declined(reason) => {
                    if require_complete_cover {
                        return Err(required_decline(
                            format_args!(
                                "required Device region of {} nodes starting at {:?}",
                                region.num_nodes(),
                                region.nodes().keys().next(),
                            ),
                            &reason,
                        ));
                    }
                    tracing::trace!(provider = self.name(), %reason, "declining strict Device offer");
                    return Ok(Vec::new());
                }
            };
            let mut claim = SourceRegionClaim::from(claim);
            claim.lowered_work = lowered_work;
            return Ok(vec![source.offer(
                &region,
                DeviceRegionPorts::whole(&view, claim),
                stream_aware,
            )]);
        }
        let boundary = nxrt_ep_api::abi::OrtGraphView::new(&view);
        let (claims, mut recovery_budget) = match selection {
            StrictDeviceRegions::Remaining { retained, .. } => {
                (propose_remaining_device_regions(&boundary, retained)?, None)
            }
            StrictDeviceRegions::Exact {
                claims,
                recovery_budget,
                ..
            } => (claims, recovery_budget),
            StrictDeviceRegions::RawCandidates(claims) => (claims, None),
        };
        let mut offers = Vec::new();
        // Isolating a flat cut preserves its source scope and function
        // catalog. The image and catalog stay fixed for this confirmation batch.
        let mut flat_proofs = (!graph.model_functions.is_empty() && graph.subgraphs().is_empty())
            .then(|| PluginFunctionProofs::new(graph, matcher.as_ref()));
        for (index, mut claim) in claims.into_iter().enumerate() {
            let mut region = isolate_strict_device_region(graph, &claim)?;
            if let Some(proofs) = &mut flat_proofs {
                for (id, tag) in proofs.tag_changes(&region) {
                    region
                        .node_mut(id)
                        .set_verified_function_specialization(tag);
                }
            } else {
                region =
                    verified_plugin_projection(Cow::Owned(region), matcher.as_ref()).into_owned();
            }
            match discover(&region)? {
                StrictDeviceRegionDiscovery::Complete {
                    claim: discovery,
                    lowered_work,
                    stream_aware,
                } => {
                    claim.lowered_work = lowered_work;
                    offers.push(source.offer(
                        &region,
                        DeviceRegionPorts::cut(claim, discovery),
                        stream_aware,
                    ));
                }
                StrictDeviceRegionDiscovery::Declined(reason) => {
                    if let Some(budget) = recovery_budget.as_deref_mut()
                        && *budget > 1
                        && validate_static_device_source_offer(&region, &claim).is_ok()
                    {
                        *budget -= 1;
                        let (projection, candidates) = self.source_device_candidates(
                            &region,
                            initializers,
                            model_path.as_deref(),
                        )?;
                        for candidate in &candidates {
                            if !boundary.classify_boundary(candidate).is_exact() {
                                return Err(EpError::KernelFailed(format!(
                                    "provider '{}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                                    self.name(),
                                    candidate.node_ids,
                                )));
                            }
                        }
                        // The raw callback has already validated disjoint live
                        // membership against this isolated cut.
                        let covers_cut = candidates
                            .iter()
                            .map(|candidate| candidate.node_ids.len())
                            .sum::<usize>()
                            == region.num_nodes();
                        let repeats_decline = matches!(candidates.as_slice(), [candidate]
                            if repeats_device_invocation(graph, &region, candidate));
                        if covers_cut
                            && !repeats_decline
                            && candidates.len() <= *budget
                            && candidates.iter().all(|candidate| {
                                validate_static_device_source_offer(&projection, candidate).is_ok()
                            })
                        {
                            *budget -= candidates.len();
                            let expected = candidates.len();
                            let recovered = self.confirm_raw_device_candidates(
                                graph,
                                initializers,
                                model_path.as_deref(),
                                candidates,
                            )?;
                            if recovered.len() == expected {
                                offers.extend(recovered);
                                continue;
                            }
                        }
                    }
                    if require_complete_cover {
                        let label = if exact {
                            format!(
                                "proposed Device region #{index} with source nodes {:?}",
                                claim.node_ids
                            )
                        } else {
                            format!(
                                "required Device region of {} nodes starting at {:?}",
                                region.num_nodes(),
                                region.nodes().keys().next(),
                            )
                        };
                        return Err(required_decline(format_args!("{label}"), &reason));
                    }
                    tracing::trace!(provider = self.name(), %reason, "declining strict Device offer");
                    if exact {
                        break;
                    }
                }
            }
        }
        Ok(offers)
    }

    fn allows_cpu_fallback(&self) -> bool {
        self.identity.spec.contract().allows_cpu_fallback()
    }

    /// Bind a cold plugin spec to the CPU provider used for Host staging and,
    /// where the profile permits it, CPU fallback. The image is loaded lazily.
    pub fn new(
        spec: impl Into<NativePluginSpec>,
        cpu: Arc<dyn ExecutionProvider>,
    ) -> nxrt_ep_api::Result<Self> {
        if cpu.device_type() != DeviceType::Cpu {
            return Err(EpError::KernelFailed(format!(
                "plugin CPU fallback '{}' is bound to {:?}; pass an initialized CPU provider with this session's resources",
                cpu.name(),
                cpu.device_id()
            )));
        }
        let spec = spec.into();
        spec.contract()
            .validate_workspace_domain(cpu.resource_domain())?;
        Ok(Self {
            cpu,
            identity: Arc::new(PluginIdentity {
                spec,
                image: OnceLock::new(),
            }),
            function_matcher: std::sync::OnceLock::new(),
            fusion_min_net_score: 0,
            ep_context_override: None,
            device_placement: None,
        })
    }

    /// Override the minimum estimated net fusion score required before a
    /// plugin claim is accepted when CPU fallback is allowed (default `0`).
    #[must_use]
    pub fn with_fusion_min_net_score(mut self, min_net_score: i64) -> Self {
        self.fusion_min_net_score = min_net_score;
        self
    }

    /// Permit automatic Host/Device region placement for this governed
    /// strict-static registration. Disabling heterogeneous placement still
    /// admits a complete cover made only of this provider's Device regions.
    /// An explicit whole-graph assignment can also use those regions without
    /// changing the assigned provider or recruiting Host work.
    /// This pins the exact plugin image to check its
    /// independent ComputeInfo guarantee. A whole Device graph remains
    /// preferred; an incomplete mixed cover does not authorize all-CPU fallback.
    pub fn with_mixed_device_placement(
        &self,
        scratch_bytes_per_region: usize,
    ) -> nxrt_ep_api::Result<Self> {
        if !self.is_governed_static_device() {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' needs a governed strict static Device registration for ordinary mixed placement; select that profile or keep the whole-provider path",
                self.name(),
            )));
        }
        if !self.library()?.supports_independent_compute_infos() {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' at '{}' does not certify independent Compile batches; install a compatible plugin or keep whole-provider placement",
                self.name(),
                self.spec().library().display(),
            )));
        }
        Ok(Self {
            cpu: self.cpu.clone(),
            identity: self.identity.clone(),
            function_matcher: OnceLock::new(),
            fusion_min_net_score: self.fusion_min_net_score,
            ep_context_override: self.ep_context_override.clone(),
            device_placement: Some(DevicePlacement::Governed(scratch_bytes_per_region)),
        })
    }

    #[cfg(any(
        feature = "cuda",
        all(test, any(target_os = "linux", target_os = "macos"))
    ))]
    pub(crate) fn prefer_mixed_device_placement(mut self, scratch_bytes_per_region: usize) -> Self {
        self.device_placement = Some(DevicePlacement::Governed(scratch_bytes_per_region));
        self
    }

    #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
    pub(crate) fn prefer_probed_mixed_device_placement(mut self, ordinal: u32) -> Self {
        self.device_placement = Some(DevicePlacement::Probe { ordinal });
        self
    }

    /// A standard plugin may enumerate its own ordinal during Compile.
    /// Every split cover needs its assignment before any region compiles.
    pub(crate) fn region_device(
        &self,
        policy: crate::hetero::DeviceCoverPolicy,
    ) -> crate::Result<Option<DeviceId>> {
        use crate::hetero::DeviceCoverPolicy;
        use nxrt_ep_api::abi::{PluginDeviceEnumeration, PluginDeviceFactory};
        let assigned = |index| DeviceId::new(self.spec().device_type(), index);
        let binding = self.spec().contract().resident_binding();
        match (binding, policy) {
            (Some((PluginDeviceFactory::Governed(memory), PluginDeviceGeometry::Static)), _)
            | (Some((PluginDeviceFactory::Governed(memory), _)), DeviceCoverPolicy::WholeDevice(_)) =>
                Ok(Some(assigned(memory.ordinal()))),
            (
                Some((PluginDeviceFactory::Standard(PluginDeviceEnumeration::Explicit(candidate)), _)),
                DeviceCoverPolicy::WholeDevice(_),
            ) => Ok(Some(assigned(candidate.ordinal()))),
            (
                Some((PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin), _)),
                DeviceCoverPolicy::WholeDevice(_),
            ) => {
                #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
                if let Some(DevicePlacement::Probe { ordinal }) = self.device_placement {
                    return Ok(Some(assigned(ordinal)));
                }
                Ok(None)
            }
            _ => Err(crate::SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "the selected mixed Device path requires a governed strict Device registration with static geometry".into(),
            }),
        }
    }

    pub(crate) fn is_governed_static_device(&self) -> bool {
        matches!(
            self.spec().contract().resident_binding(),
            Some((
                nxrt_ep_api::abi::PluginDeviceFactory::Governed(_),
                PluginDeviceGeometry::Static
            )),
        )
    }

    pub(crate) fn requests_governed_device_cover(&self) -> bool {
        matches!(self.device_placement, Some(DevicePlacement::Governed(_)))
            && self.is_governed_static_device()
            && !self.has_ep_context_configuration()
    }

    pub(crate) fn has_ep_context_configuration(&self) -> bool {
        self.ep_context_override.is_some()
            || self
                .spec()
                .options()
                .get("ep.context_enable")
                .is_some_and(|value| value != "0")
    }

    pub(crate) fn device_placement(&self) -> nxrt_ep_api::Result<Option<DevicePlacement>> {
        if self.spec().contract().resident_binding().is_none() {
            return Ok(None);
        }
        // A plugin context belongs to the complete primary claim.
        if self.has_ep_context_configuration() || self.spec().contract().uses_symbolic_geometry() {
            return Ok(Some(DevicePlacement::Whole));
        }
        let Some(memory) = self.device_placement else {
            return Ok(Some(DevicePlacement::Whole));
        };
        let library = self.library()?;
        if !library.supports_independent_compute_infos() {
            tracing::trace!(
                provider = self.name(),
                "keeping strict Device placement without independent Compile batches"
            );
            return Ok(Some(DevicePlacement::Whole));
        }
        let eligible = match memory {
            DevicePlacement::Whole => false,
            DevicePlacement::Governed(_) => self.is_governed_static_device(),
            #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
            DevicePlacement::Probe { .. } => {
                use nxrt_ep_api::abi::{PluginDeviceEnumeration, PluginDeviceFactory, extensions};
                let required = extensions::CAP_PROBE_DEVICE_MEMORY_V1
                    | extensions::CAP_CREATE_CONFIGURED_FACTORY_V1;
                matches!(
                    self.spec().contract().resident_binding(),
                    Some((
                        PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                        PluginDeviceGeometry::Static
                    ))
                ) && library.extension_capabilities() & required == required
            }
        };
        Ok(Some(if eligible {
            memory
        } else {
            DevicePlacement::Whole
        }))
    }

    #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
    pub(crate) fn probe_governed_mixed_device(
        &self,
        ordinal: u32,
    ) -> nxrt_ep_api::Result<Option<(Self, usize)>> {
        use nxrt_ep_api::abi::{GovernedDeviceMemory, StrictDevicePluginSpec};
        use nxrt_memory_api::DeviceKey;
        use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

        let library = self.library()?;
        let info = library.probe_device_memory(ordinal)?.ok_or_else(|| {
            EpError::KernelFailed(format!(
                "provider '{}' lost the Device memory probe for ordinal {ordinal}; install a compatible plugin or use strict placement",
                self.name(),
            ))
        })?;
        if info.free_bytes == 0 {
            return Ok(None);
        }
        let ledger = LeaseLedger::new_for_device(DeviceKey::device(ordinal), info.free_bytes, 0, 0);
        let memory = GovernedDeviceMemory::new(ordinal, Arc::new(LedgerGovernor::new(ledger)))?;
        let spec = self.spec();
        let registration = spec.registration().map(|name| name.to_str().map(str::to_owned))
            .transpose()
            .map_err(|error| EpError::KernelFailed(format!(
                "provider '{}' has an invalid registration name for a governed retry: {error}; select a UTF-8 registration name", self.name(),
            )))?;
        // SAFETY: this retry reuses the already pinned trusted plugin image
        // and changes only its factory to the certified governed registration.
        let governed = unsafe {
            StrictDevicePluginSpec::new_configured(
                spec.library().to_path_buf(),
                registration,
                spec.provider_name(),
                spec.device_type(),
                spec.options().clone(),
                memory,
                PluginDeviceGeometry::Static,
            )
        }?;
        let spec = NativePluginSpec::from(governed);
        let image = library.clone().with_native_spec(&spec)?;
        Ok(Some((
            Self {
                cpu: self.cpu.clone(),
                identity: Arc::new(PluginIdentity {
                    spec,
                    image: OnceLock::from(image),
                }),
                function_matcher: OnceLock::new(),
                fusion_min_net_score: self.fusion_min_net_score,
                ep_context_override: None,
                device_placement: None,
            },
            usize::try_from(info.free_bytes).unwrap_or(usize::MAX),
        )))
    }

    pub(crate) fn host_context(&self) -> &Arc<dyn ExecutionProvider> {
        &self.cpu
    }

    /// Return this provider's immutable plugin configuration.
    pub fn spec(&self) -> &NativePluginSpec {
        &self.identity.spec
    }

    /// Return the lazily opened plugin image for compatibility queries.
    pub fn library(&self) -> nxrt_ep_api::Result<&PluginLibrary> {
        self.identity.library()
    }

    /// Clone this provider configured to dump an `EPContext` model to `ctx_path`
    /// while preserving the exact `Arc<PluginIdentity>` for resident invocation.
    pub(super) fn with_ep_context_cache_target(
        &self,
        ctx_path: &std::path::Path,
    ) -> nxrt_ep_api::Result<Self> {
        let _ = self
            .identity
            .spec
            .with_ep_context_options(true, Some(ctx_path))?;
        Ok(self.with_context_override(EpContextOverride::DumpTo(ctx_path.to_owned())))
    }

    pub(super) fn with_ep_context_capture(
        &self,
        slot: &Arc<OnceLock<crate::EmbeddedEpContext>>,
    ) -> Self {
        // The retained provider cannot keep a stage or its compiled bytes alive.
        self.with_context_override(EpContextOverride::Capture(Arc::downgrade(slot)))
    }

    /// Clone this provider with `ep.context_enable` and `ep.context_file_path`
    /// cleared while preserving `Arc<PluginIdentity>` so reloading a cached
    /// `*_ctx.onnx` never overwrites it or breaks resident invocation.
    pub(super) fn without_ep_context_dump(&self) -> nxrt_ep_api::Result<Self> {
        let _ = self.identity.spec.with_ep_context_options(false, None)?;
        Ok(self.with_context_override(EpContextOverride::SuppressDump))
    }

    fn with_context_override(&self, mode: EpContextOverride) -> Self {
        Self {
            cpu: self.cpu.clone(),
            identity: self.identity.clone(),
            function_matcher: std::sync::OnceLock::new(),
            fusion_min_net_score: self.fusion_min_net_score,
            ep_context_override: Some(mode),
            device_placement: self.device_placement,
        }
    }

    /// Discover the optional shared allocator attached to this provider's
    /// exact plugin image and registration.
    pub fn shared_tensor_allocator(
        &self,
    ) -> nxrt_ep_api::Result<Option<Arc<PluginSharedTensorAllocator>>> {
        self.identity
            .library()?
            .shared_tensor_allocator(self.identity.spec.registration())
    }
}

/// Private ABI permutation, fixed once during compilation. The kernel owns its
/// independent plugin plan; compiling a body never replaces the enclosing plan.
struct TensorBodyKernel {
    kernel: PluginCompiledKernel,
    input_count: usize,
    input_order: Vec<usize>,
    output_order: Vec<usize>,
}
impl TensorBodyKernel {
    fn inputs<'a>(
        &self,
        inputs: &[nxrt_ep_api::TensorView<'a>],
        outputs: usize,
    ) -> nxrt_ep_api::Result<smallvec::SmallVec<nxrt_ep_api::TensorView<'a>, 8>> {
        if inputs.len() != self.input_count || outputs != self.output_order.len() {
            return Err(EpError::KernelFailed(format!(
                "plugin tensor body expected {} input and {} output slots, got {} and {outputs}; preserve the compiled runtime boundary",
                self.input_count,
                self.output_order.len(),
                inputs.len()
            )));
        }
        Ok(self.input_order.iter().map(|&slot| inputs[slot]).collect())
    }
}
impl nxrt_ep_api::Kernel for TensorBodyKernel {
    fn uses_workspace(&self) -> bool {
        self.kernel.uses_workspace()
    }

    fn execute(
        &self,
        inputs: &[nxrt_ep_api::TensorView],
        outputs: &mut [nxrt_ep_api::TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[nxrt_ep_api::TensorView],
        outputs: &mut [nxrt_ep_api::TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let workspace = kernel_execution_context.workspace();

        let inputs = self.inputs(inputs, outputs.len())?;
        let mut loans: Vec<_> = outputs.iter_mut().map(Some).collect();
        let mut ordered = Vec::with_capacity(self.output_order.len());
        for &slot in &self.output_order {
            let output = loans[slot].take().ok_or_else(|| {
                EpError::KernelFailed(
                    "plugin tensor body repeats an output loan; rebuild the compiled boundary"
                        .into(),
                )
            })?;
            let mut view = nxrt_ep_api::TensorMut::new(
                output.data,
                output.dtype,
                output.shape,
                output.strides,
                output.device,
            )
            .with_byte_offset(output.byte_offset);
            if output.is_absent() {
                view = view.mark_absent();
            }
            ordered.push(view);
        }
        self.kernel.execute_in_context(
            &inputs,
            &mut ordered,
            kernel_execution_context.for_workspace(workspace),
        )
    }
    fn has_kernel_sized_outputs(&self) -> bool {
        self.kernel.has_kernel_sized_outputs()
    }
    fn execute_kernel_sized(
        &self,
        inputs: &[nxrt_ep_api::TensorView],
        requested: &[bool],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<Vec<Option<nxrt_ep_api::KernelSizedOutput>>> {
        let workspace = kernel_execution_context.workspace();

        let inputs = self.inputs(inputs, requested.len())?;
        let requested: smallvec::SmallVec<_, 4> = self
            .output_order
            .iter()
            .map(|&slot| requested[slot])
            .collect();
        let values = self.kernel.execute_kernel_sized(
            &inputs,
            &requested,
            kernel_execution_context.for_workspace(workspace),
        )?;
        if values.len() != self.output_order.len() {
            return Err(EpError::KernelFailed(
                "plugin tensor body changed its output arity; preserve the compiled claim outputs"
                    .into(),
            ));
        }
        let mut outputs: Vec<_> = std::iter::repeat_with(|| None)
            .take(self.output_order.len())
            .collect();
        for (value, &slot) in values.into_iter().zip(&self.output_order) {
            outputs[slot] = value;
        }
        Ok(outputs)
    }
}

fn compiled_partition_node(
    claim: &nxrt_ep_api::abi::SubgraphClaim,
    artifact: Arc<PluginPartitionArtifact>,
    device: DeviceType,
    index: usize,
) -> Node {
    let mut node = Node::new(
        NodeId(0),
        PLUGIN_FUSED_OP,
        claim.input_values.iter().copied().map(Some).collect(),
        claim.output_values.clone(),
    );
    let ordinal = artifact.kernel().registered_device_ordinal().unwrap_or(0);
    node.set_runtime_artifact(artifact);
    node.set_domain(PLUGIN_FUSED_DOMAIN);
    node.name = format!("native_plugin_fused_{index}");
    node.attributes
        .insert(FUSION_ID_ATTR.to_string(), Attribute::Int(index as i64));
    node.device = Some(DeviceId::new(device, ordinal));
    node
}

struct SharedHostAllocator(Arc<PluginSharedTensorAllocator>);

// SAFETY: construction requires explicit Host access and the exact fallback
// context. The V2 ABI gives each tensor an exclusive stable address and
// synchronous release. Its owner pins the allocator and plugin image.
unsafe impl nxrt_ep_api::SharedHostAllocator for SharedHostAllocator {
    fn supports_dtype(&self, dtype: DataType) -> bool {
        self.0.supports_dtype(dtype)
    }

    fn allocate(
        &self,
        dtype: DataType,
        shape: &[usize],
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::ExternalDeviceAllocation + Send + Sync>> {
        Ok(Box::new(self.0.allocate(dtype, shape)?))
    }
}

impl nxrt_ep_api::HostRegionCompiler for PluginExecutionProvider {
    fn shares_host_buffers_with(&self, fallback: &Arc<dyn ExecutionProvider>) -> bool {
        if Arc::ptr_eq(&self.cpu, fallback) {
            return true;
        }
        self.cpu
            .as_any()
            .and_then(|provider| provider.downcast_ref::<nxrt_ep_cpu::CpuExecutionProvider>())
            .zip(
                fallback.as_any().and_then(|provider| {
                    provider.downcast_ref::<nxrt_ep_cpu::CpuExecutionProvider>()
                }),
            )
            .is_some_and(|(cpu, fallback)| cpu.shares_host_allocation_context(fallback))
    }

    fn shared_host_allocator(
        &self,
        peer: &Arc<dyn ExecutionProvider>,
    ) -> nxrt_ep_api::Result<Option<Arc<dyn nxrt_ep_api::SharedHostAllocator>>> {
        if !self.spec().contract().host_accessible() || !self.shares_host_buffers_with(peer) {
            return Ok(None);
        }
        let Some(allocator) = self
            .shared_tensor_allocator()?
            .filter(|a| a.is_host_accessible())
        else {
            return Ok(None);
        };
        Ok(Some(Arc::new(SharedHostAllocator(allocator))))
    }

    fn automatic_host_fallback(&self) -> Option<Arc<dyn ExecutionProvider>> {
        let spec = self.spec();
        (spec.contract().host_accessible()
            && spec.contract().allows_cpu_fallback()
            && self.ep_context_override.is_none()
            && spec.options().get("ep.context_enable") != Some("1"))
        .then(|| self.cpu.clone())
    }

    fn prefers_automatic_host_offer(
        &self,
        graph: &Graph,
        claim: &nxrt_ep_api::SourceRegionClaim,
    ) -> bool {
        let model = PluginFusionCostModel {
            plugin_device: self.spec().device_type(),
        };
        model
            .estimate(
                graph,
                &claim.node_ids,
                &claim.input_values,
                &claim.output_values,
            )
            .net_score
            >= self.fusion_min_net_score
    }

    fn compile_selected_host_region(
        &self,
        graph: &Graph,
        claim: &nxrt_ep_api::SourceRegionClaim,
        context: &PassContext,
        execution_resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::PreparedHostRegion> {
        use nxrt_ep_api::Kernel;
        use nxrt_ep_api::abi::PluginClaimRequirement;

        if context.requires_serializable_graph() {
            return Err(EpError::KernelFailed(format!(
                "plugin '{}' cannot export a selected Host region's in-process artifact; use the whole-provider EPContext export path",
                self.name(),
            )));
        }
        if let Some(resources) = execution_resources {
            resources.validate_provider(self)?;
        }
        let initializers = context.initializer_resolver().ok_or_else(|| {
            EpError::KernelFailed(format!(
                "plugin '{}' requires an initializer resolver for a selected Host region; supply the original model weights",
                self.name(),
            ))
        })?;
        let members: HashSet<_> = claim.node_ids.iter().copied().collect();
        let matcher = self.identity.function_matcher();
        let spec = self.spec();
        let library = self.library()?;
        let compile = |source| {
            PluginExecutionPlan::compile_selected_host_claims(
                source,
                Some(initializers),
                library,
                spec.registration(),
                spec.device_label(),
                self.cpu.clone(),
                PluginClaimRequirement::AllowNoNodes,
                context.model_path(),
                &mut |offers, selected| {
                    if let Some(index) = offers.iter().position(|reported| {
                        reported.node_ids.len() == members.len()
                            && reported.node_ids.iter().copied().collect::<HashSet<_>>() == members
                            && reported.input_values == claim.input_values
                            && reported.output_values == claim.output_values
                            && verified_host_source_members(
                                source,
                                &reported.node_ids,
                                matcher.as_ref(),
                            )
                    }) {
                        selected[index] = true;
                    }
                },
            )
        };
        // Reproduce the exact function proof seen at discovery. In particular
        // an exporter-specific VJP uses different nonfinite arithmetic.
        let projection = verified_plugin_projection(Cow::Borrowed(graph), matcher.as_ref());
        let graph = projection.as_ref();
        let mut compilation = compile(graph)?;
        let isolated;
        if compilation.claims().is_empty() && claim.node_ids.len() < graph.num_nodes() {
            // No Compile ran on the full source. A retained-cut offer can
            // only be reproduced on the exact boundary the provider saw.
            let cache = nxrt_ir::GraphViewCache::build(graph)?;
            let view = nxrt_ir::GraphView::new(graph, &cache);
            if nxrt_ep_api::abi::OrtGraphView::new(&view)
                .classify_boundary(claim)
                .is_exact()
            {
                isolated = isolate_host_plugin_region(graph, claim)?;
                compilation = compile(&isolated)?;
            }
        }
        if compilation.claims().len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' did not reproduce the selected Host claim for nodes {:?} with its ordered ports; replan placement against the current plugin and graph",
                self.name(),
                claim.node_ids,
            )));
        }
        if let Some(resources) = execution_resources {
            compilation.bind_host_resources(resources.clone())?;
        }
        let artifact = compilation.retain_partition(0, self.identity.clone())?;
        if artifact.kernel().has_kernel_sized_outputs() {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' compiled kernel-sized outputs for Host nodes {:?}; mixed execution requires caller-sized outputs",
                self.name(),
                claim.node_ids,
            )));
        }
        let mut node =
            compiled_partition_node(&compilation.claims()[0], artifact, spec.device_type(), 0);
        node.version = Some(1);
        Ok(nxrt_ep_api::PreparedHostRegion::Artifact(Box::new(node)))
    }
}

impl ExecutionProvider for PluginExecutionProvider {
    fn optimize_graph(
        &self,
        graph: &mut Graph,
        _context: &PassContext,
        execution_resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
        _scope: nxrt_ep_api::GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        for node in graph.nodes().values().filter(|node| is_plugin_fused(node)) {
            PluginPartitionArtifact::for_owner(node, &self.identity)
                .and_then(|artifact| {
                    artifact
                        .kernel()
                        .check_bound_resources(execution_resources.map(Arc::as_ref))
                })
                .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
        }
        Ok(())
    }

    fn host_region_compiler(&self) -> Option<&dyn nxrt_ep_api::HostRegionCompiler> {
        self.spec().contract().host_accessible().then_some(self)
    }

    fn independent_regions(&self) -> Option<nxrt_ep_api::source_region::IndependentRegions<'_>> {
        if self.allows_cpu_fallback() {
            self.cpu.independent_regions()
        } else {
            None
        }
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> nxrt_ep_api::NodeWeightDelivery {
        if is_plugin_fused(node) {
            nxrt_ep_api::NodeWeightDelivery::Resident
        } else {
            self.cpu.weight_delivery(node, opset)
        }
    }

    fn expert_bank_metadata(
        &self,
        graph: &Graph,
        node: &Node,
    ) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::ExpertBankMetadata>> {
        if is_plugin_fused(node) {
            Ok(Vec::new())
        } else {
            self.cpu.expert_bank_metadata(graph, node)
        }
    }

    // Ordinary Host buffers and workspace are allocated and freed by this
    // same CPU owner. Device-private plugin resources remain independent.
    fn host_payload_funding(&self) -> Option<nxrt_ep_api::HostPayloadFunding> {
        self.cpu.host_payload_funding()
    }

    fn resource_domain(&self) -> Option<&nxrt_ep_api::resources::ResourceDomain> {
        self.cpu.resource_domain()
    }

    fn workspace_preparation_context(&self) -> nxrt_ep_api::WorkspaceContextReader {
        self.cpu.workspace_preparation_context()
    }

    fn prepare_static_constants(
        &self,
        node: &Node,
        opset: u64,
        constant_inputs: &[bool],
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
    ) -> nxrt_ep_api::Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        self.cpu
            .prepare_static_constants(node, opset, constant_inputs, constants)
    }

    fn name(&self) -> &str {
        self.identity.spec.provider_name()
    }

    fn device_type(&self) -> DeviceType {
        self.identity.spec.device_type()
    }

    fn device_id(&self) -> DeviceId {
        // The executor binds host tensors here; the fused node separately
        // records the plugin's execution device.
        DeviceId::cpu()
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        if is_plugin_fused(op) || (op.op_type == "EPContext" && op.domain() == "com.microsoft") {
            return KernelMatch::Supported {
                workspace_planning: nxrt_ep_api::WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous(); op.outputs().len()],
            };
        }
        if !self.allows_cpu_fallback() {
            return KernelMatch::unsupported(format!(
                "{} did not claim '{}' ({}); CPU fallback is disabled",
                self.name(),
                op.name,
                op.op_type
            ));
        }
        self.cpu
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &nxrt_ir::onnx::FunctionProto,
        has_local_calls: bool,
    ) -> bool {
        (!has_local_calls
            && self
                .function_matcher
                .get_or_init(|| self.identity.function_matcher())
                .as_ref()
                .is_some_and(|matcher| {
                    node.attributes.is_empty() && matcher.retains(function, opset)
                }))
            || (self.allows_cpu_fallback()
                && self
                    .cpu
                    .retains_model_function(node, opset, dtypes, function, has_local_calls))
    }

    fn nested_graph_policy(&self) -> nxrt_ep_api::NestedGraphPolicy {
        if self.allows_cpu_fallback() {
            self.cpu.nested_graph_policy()
        } else {
            nxrt_ep_api::NestedGraphPolicy::PartitionIndependently
        }
    }

    fn claim_source_regions(
        &self,
        graph: &Graph,
        initializers: &dyn nxrt_ir::graph_rewrite::InitializerResolver,
        model_path: Option<&std::path::Path>,
        retained: &[&[NodeId]],
    ) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::SourceRegionClaim>> {
        if self.spec().contract().resident_binding().is_some() {
            let mut offers =
                self.strict_device_region_offers(graph, initializers, model_path, retained)?;
            let covered = retained.iter().map(|nodes| nodes.len()).sum::<usize>()
                + offers
                    .iter()
                    .map(|offer| offer.claim().node_ids.len())
                    .sum::<usize>();
            if covered < graph.num_nodes()
                && graph.subgraphs().is_empty()
                && self.requests_governed_device_cover()
                && matches!(self.device_placement()?, Some(DevicePlacement::Governed(_)))
            {
                let recovered = self.offered_governed_device_cuts(
                    graph,
                    initializers,
                    model_path,
                    retained,
                    &offers,
                    None,
                )?;
                offers.extend(recovered);
            }
            return Ok(offers
                .into_iter()
                .map(|offer| {
                    Arc::unwrap_or_clone(Arc::unwrap_or_clone(offer.admission).ports.claim)
                })
                .collect());
        }
        let library = self.library()?;
        let host_compiler = self.host_region_compiler().is_some();
        let matcher = host_compiler
            .then(|| self.identity.function_matcher())
            .flatten();
        let mut probe = nxrt_ep_api::abi::PluginCapabilityProbe::new(
            library,
            self.identity.spec.registration(),
        );
        let mut query = |projection: &Graph| {
            Ok::<_, EpError>(
                probe
                    .query(
                        projection,
                        Some(initializers),
                        model_path,
                        self.cpu.resource_domain(),
                    )?
                    .into_iter()
                    .filter(|claim| {
                        !host_compiler
                            || verified_host_source_members(
                                graph,
                                &claim.node_ids,
                                matcher.as_ref(),
                            )
                    })
                    .map(Into::into)
                    .collect::<Vec<SourceRegionClaim>>(),
            )
        };
        let cache = nxrt_ir::GraphViewCache::build(graph).map_err(|error| {
            EpError::KernelFailed(format!(
                "cannot query '{}' plugin capabilities for this graph: {error}; provide a valid graph",
                self.name()
            ))
        })?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let source = nxrt_ep_api::abi::OrtGraphView::new(&view);
        if host_compiler && !retained.is_empty() {
            source.validate_retained_source_regions(retained.iter().copied())?;
        }
        let mut offers = query(graph)?;
        if !host_compiler || retained.is_empty() {
            return Ok(offers);
        }
        let occupied: HashSet<_> = retained
            .iter()
            .flat_map(|ids| ids.iter().copied())
            .collect();
        let overlaps_retained =
            |claim: &SourceRegionClaim| claim.node_ids.iter().any(|id| occupied.contains(id));
        for claim in offers.iter().filter(|claim| overlaps_retained(claim)) {
            if !source.classify_boundary(claim).is_closed() {
                return Err(EpError::KernelFailed(format!(
                    "provider '{}' proposed an invalid Host region for nodes {:?} overlapping retained work; return unique source members and a complete boundary",
                    self.name(),
                    claim.node_ids,
                )));
            }
        }
        offers.retain(|claim| !overlaps_retained(claim));

        let offered: HashSet<_> = offers
            .iter()
            .filter(|claim| source.classify_boundary(claim).is_closed())
            .flat_map(|claim| claim.node_ids.iter().copied())
            .collect();
        if occupied.len() + offered.len() == graph.num_nodes() {
            return Ok(offers);
        }
        let mut query_cut = |cut: &SourceRegionClaim| {
            let region = isolate_host_plugin_region(graph, cut)?;
            query(&region)
        };
        let mut remaining = MAX_OPTIONAL_HOST_REGION_PROBES;
        for cut in source
            .partition_remaining_nodes(retained, |index| !offered.contains(&view.node_id(index)))?
        {
            if remaining == 0 {
                break;
            }
            let cut = SourceRegionClaim::from(cut);
            remaining -= 1;
            for candidate in query_cut(&cut)? {
                if !source.classify_boundary(&candidate).is_exact() {
                    return Err(EpError::KernelFailed(format!(
                        "provider '{}' proposed an inexact source boundary for Host nodes {:?}; correct the capability callback before selecting this cover",
                        self.name(),
                        candidate.node_ids,
                    )));
                }
                if candidate.node_ids.len() == cut.node_ids.len()
                    && candidate.input_values == cut.input_values
                    && candidate.output_values == cut.output_values
                {
                    offers.push(candidate);
                } else if remaining > 0 {
                    remaining -= 1;
                    if query_cut(&candidate)?.contains(&candidate) {
                        offers.push(candidate);
                    }
                }
            }
        }
        if remaining == 0 {
            tracing::debug!(
                provider = self.name(),
                "retained Host refinement reached its capability probe limit"
            );
        }
        Ok(offers)
    }

    fn claim_graph(&self, graph: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
        use nxrt_ep_api::Kernel;
        let mut claims = Vec::new();
        let mut seen = HashSet::new();
        if self.allows_cpu_fallback() {
            for id in self.cpu.claim_graph(graph)? {
                let node = graph.try_node(id).ok_or_else(|| EpError::KernelFailed(format!(
                    "plugin CPU fallback '{}' claimed missing graph node #{}; return only live nodes from this graph",
                    self.cpu.name(), id.0,
                )))?;
                if is_plugin_fused(node) || !seen.insert(id) {
                    return Err(EpError::KernelFailed(format!(
                        "plugin CPU fallback '{}' returned an overlapping or duplicate graph claim for node #{} '{}'; preserve plugin artifact ownership and claim each fallback node once",
                        self.cpu.name(),
                        id.0,
                        node.name,
                    )));
                }
                claims.push(id);
            }
        }
        for (id, node) in graph
            .nodes()
            .iter()
            .filter(|(_, node)| is_plugin_fused(node))
        {
            if artifact_kernel(node, &self.identity)?.has_kernel_sized_outputs() {
                claims.push(id);
            }
        }
        Ok(claims)
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        if is_plugin_fused(request.node) || !self.allows_cpu_fallback() {
            return self.get_kernel(request.node, shapes, opset);
        }
        // Preserve the complete original graph, immutable resolver, resources,
        // positional boundary and executor scope. Leaf get_kernel loses the
        // capability needed by independently placed fallback expert bodies.
        self.cpu.get_graph_kernel(request, shapes, opset)
    }

    fn get_tensor_body_kernel(
        &self,
        request: nxrt_ep_api::TensorBodyRequest<'_>,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        let graph = request.isolate()?;
        let (claim, kernel) = PluginExecutionPlan::compile_tensor_body(
            &graph,
            request.initializer_resolver,
            self.identity.library()?,
            self.identity.spec.registration(),
            self.identity.spec.device_label(),
            self.cpu.clone(),
        )?;
        if request.output_storage == nxrt_ep_api::TensorBodyOutputStorage::KernelOwned
            && !nxrt_ep_api::Kernel::has_kernel_sized_outputs(&kernel)
        {
            return Err(EpError::KernelFailed("plugin tensor body was compiled for caller-provided output storage; request CallerProvided instead of implicit owned-output allocation".into()));
        }
        let slots = |values: &[nxrt_ir::ValueId], boundary: &[nxrt_ir::ValueId], kind: &str| {
            values.iter().map(|value| boundary.iter().position(|slot| slot == value).ok_or_else(||
                EpError::KernelFailed(format!("plugin tensor body {kind} {value:?} is outside its runtime boundary; preserve complete claim boundaries"))
            )).collect::<nxrt_ep_api::Result<Vec<_>>>()
        };
        let input_order = slots(&claim.input_values, request.inputs, "input")?;
        let output_order = slots(&claim.output_values, request.outputs, "output")?;
        if output_order.len() != request.outputs.len()
            || output_order.iter().copied().collect::<HashSet<_>>().len() != request.outputs.len()
        {
            return Err(EpError::KernelFailed("plugin tensor body does not produce each requested output exactly once; request outputs supported by the complete claim".into()));
        }
        Ok(Box::new(TensorBodyKernel {
            kernel,
            input_count: request.inputs.len(),
            input_order,
            output_order,
        }))
    }

    fn create_node_run_state(
        &self,
        op: &Node,
        opset: u64,
    ) -> nxrt_ep_api::Result<Option<Box<dyn nxrt_ep_api::NodeRunState>>> {
        if !is_plugin_fused(op) {
            return self.cpu.create_node_run_state(op, opset);
        }
        artifact_kernel(op, &self.identity)?.require_stateless_semantic_inventory()?;
        Ok(None)
    }
    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
        if is_plugin_fused(op) {
            return Ok(Box::new(artifact_kernel(op, &self.identity)?));
        }
        if !self.allows_cpu_fallback() {
            return Err(EpError::KernelFailed(format!(
                "{} did not claim '{}' ({}); CPU fallback is disabled",
                self.name(),
                op.name,
                op.op_type
            )));
        }
        self.cpu.get_kernel(op, shapes, opset)
    }

    fn plan_capture_region(
        &self,
        node: &Node,
        shape_status: CaptureRegionShapeStatus,
    ) -> Option<StructuralCaptureDecline> {
        self.cpu.plan_capture_region(node, shape_status)
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.cpu.allocate(size, alignment)
    }

    // Host fallback and plugin Compute scratch use the same CPU resource domain.
    // Forward the complete owner lifecycle, not just the raw allocator: the
    // default workspace adapter would bypass the CPU's funded execution pool.
    fn synchronous_host_workspace(&self) -> Option<&dyn nxrt_ep_api::SynchronousHostWorkspace> {
        self.cpu.synchronous_host_workspace()
    }

    fn allocate_workspace(
        &self,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceAllocation> {
        self.cpu.allocate_workspace(capacity, alignment, role)
    }

    fn replace_workspace(
        &self,
        old: &mut Option<nxrt_ep_api::WorkspaceAllocation>,
        capacity: nxrt_ep_api::CapacityRange,
        alignment: usize,
        role: nxrt_memory_api::MemoryRole,
    ) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceAllocation> {
        self.cpu.replace_workspace(old, capacity, alignment, role)
    }

    fn deallocate_workspace(
        &self,
        workspace: nxrt_ep_api::WorkspaceAllocation,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.deallocate_workspace(workspace)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        self.cpu.deallocate(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.cpu.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.cpu.copy_async(src, dst, size)
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.cpu.sync()
    }

    fn requires_exclusive_graph_claim(&self) -> bool {
        !self.allows_cpu_fallback()
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn handles_ep_context_in_custom_passes(&self) -> bool {
        true
    }

    fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
        // This wrapper has no separate preparation phase: it consumes each
        // fallback phase here exactly once, around its own device partition.
        let allow_cpu_fallback = self.allows_cpu_fallback();
        let mut passes = if allow_cpu_fallback {
            self.cpu.partition_preparation_passes()
        } else {
            Vec::new()
        };
        passes.push(Box::new(PluginFusionPass {
            identity: self.identity.clone(),
            cpu: self.cpu.clone(),
            function_matcher: self.identity.function_matcher(),
            min_net_score: self.fusion_min_net_score,
            ep_context_override: self.ep_context_override.clone(),
        }));
        if allow_cpu_fallback {
            passes.extend(self.cpu.custom_passes());
        }
        passes
    }
}

struct PluginFusionPass {
    cpu: Arc<dyn ExecutionProvider>,
    identity: Arc<PluginIdentity>,
    function_matcher: Option<PluginFunctionMatcher>,
    min_net_score: i64,
    ep_context_override: Option<EpContextOverride>,
}

#[derive(Clone, Debug)]
struct ClaimCostEstimate {
    node_count: usize,
    op_arity: usize,
    runtime_input_count: usize,
    boundary_bytes: Option<u64>,
    constant_foldable: bool,
    all_boundary_inputs_on_plugin: bool,
    fixed_overhead_score: i64,
    transfer_penalty_score: i64,
    benefit_score: i64,
    net_score: i64,
}

impl ClaimCostEstimate {
    fn empty() -> Self {
        Self {
            node_count: 0,
            op_arity: 0,
            runtime_input_count: 0,
            boundary_bytes: Some(0),
            constant_foldable: true,
            all_boundary_inputs_on_plugin: true,
            fixed_overhead_score: 0,
            transfer_penalty_score: 0,
            benefit_score: 0,
            net_score: i64::MIN,
        }
    }
}

#[derive(Clone, Debug)]
/// One claim's cost decision, for the trace.
///
/// Whether it was accepted and its position are not recorded: the two lists
/// are kept separate, and the audit groups claims by the shape of the decision
/// rather than reporting them positionally.
struct ClaimDecisionAudit {
    estimate: ClaimCostEstimate,
    reason: String,
}

struct PluginFusionCostModel {
    plugin_device: DeviceType,
}

impl PluginFusionCostModel {
    const NODE_SCORE: i64 = 1_000;
    const ARITY_SCORE: i64 = 125;
    const RUNTIME_INPUT_SCORE: i64 = 500;
    const UNKNOWN_BOUNDARY_SCORE: i64 = 1_500;
    const BOUNDARY_KIB_SCORE: i64 = 1;
    const FIXED_ABI_OVERHEAD_SCORE: i64 = 1_500;
    const NON_HOST_TRANSFER_PENALTY_PER_KIB: i64 = 4;

    fn estimate(
        &self,
        graph: &Graph,
        nodes: &[NodeId],
        inputs: &[ValueId],
        outputs: &[ValueId],
    ) -> ClaimCostEstimate {
        let node_count = nodes.len();
        let mut op_arity = 0usize;
        for &node_id in nodes {
            let node = graph.node(node_id);
            op_arity += node.input_values().count();
            op_arity += node.outputs().len();
        }
        let runtime_input_count = inputs
            .iter()
            .filter(|&&value_id| is_runtime_input(graph, value_id))
            .count();
        let constant_foldable = runtime_input_count == 0;
        let all_boundary_inputs_on_plugin = inputs
            .iter()
            .filter(|&&value_id| is_runtime_input(graph, value_id))
            .all(|&value_id| {
                graph
                    .value(value_id)
                    .device
                    .is_some_and(|device| device.device_type == self.plugin_device)
            });
        let boundary_bytes = boundary_bytes(graph, inputs, outputs);
        let boundary_kib = boundary_bytes.map(|bytes| bytes.div_ceil(1024) as i64);
        let byte_score = boundary_kib
            .map(|kib| kib * Self::BOUNDARY_KIB_SCORE)
            .unwrap_or(Self::UNKNOWN_BOUNDARY_SCORE);
        let benefit_score = node_count as i64 * Self::NODE_SCORE
            + op_arity as i64 * Self::ARITY_SCORE
            + runtime_input_count as i64 * Self::RUNTIME_INPUT_SCORE
            + byte_score;
        let transfer_penalty_score =
            if self.plugin_device.is_host_accessible() || all_boundary_inputs_on_plugin {
                0
            } else {
                boundary_kib
                    .map(|kib| kib * Self::NON_HOST_TRANSFER_PENALTY_PER_KIB)
                    .unwrap_or(Self::UNKNOWN_BOUNDARY_SCORE)
            };
        let fixed_overhead_score = Self::FIXED_ABI_OVERHEAD_SCORE;
        let net_score = benefit_score - fixed_overhead_score - transfer_penalty_score;
        ClaimCostEstimate {
            node_count,
            op_arity,
            runtime_input_count,
            boundary_bytes,
            constant_foldable,
            all_boundary_inputs_on_plugin,
            fixed_overhead_score,
            transfer_penalty_score,
            benefit_score,
            net_score,
        }
    }
}

fn model_function_catalog<'a>(graph: &'a Graph, inherited: &'a Graph) -> &'a Graph {
    if graph.model_functions.is_empty() {
        inherited
    } else {
        graph
    }
}

/// Zero means an ordinary node. A local function needs a matching classification
/// for both its original protobuf and the actual executable body.
fn verified_model_function(
    graph: &Graph,
    catalog: &Graph,
    node_id: NodeId,
    matcher: Option<&PluginFunctionMatcher>,
) -> Option<u8> {
    let node = graph.node(node_id);
    let key = nxrt_ir::ModelFunctionKey::from_node(node);
    let Some(function) = catalog.model_functions.get(&key) else {
        return Some(0);
    };
    let matcher = matcher?;
    if !node.attributes.is_empty() {
        return None;
    }
    let opset = graph.effective_opset(node).unwrap_or(0);
    verify_function_definition(function, catalog, matcher, opset)
}

fn verify_function_definition(
    function: &nxrt_ir::ModelFunction,
    catalog: &Graph,
    matcher: &PluginFunctionMatcher,
    opset: u64,
) -> Option<u8> {
    let classify = |declaration: &nxrt_ir::onnx::FunctionProto| {
        let local = nxrt_ir::function_has_local_calls(declaration, |domain, name, overload| {
            catalog
                .model_functions
                .contains_key(&nxrt_ir::ModelFunctionKey::new(domain, name, overload))
        });
        if local {
            0
        } else {
            matcher.classify(declaration, opset)
        }
    };
    let declared = classify(&function.declaration);
    (declared != 0
        && nxrt_loader::encode_model_function(function)
            .is_ok_and(|body| classify(&body) == declared))
    .then_some(declared)
}

fn verified_model_functions(
    graph: &Graph,
    inherited: &Graph,
    node_id: NodeId,
    matcher: Option<&PluginFunctionMatcher>,
) -> bool {
    let catalog = model_function_catalog(graph, inherited);
    verified_model_function(graph, catalog, node_id, matcher).is_some()
        && graph
            .subgraphs()
            .iter()
            .filter(|((id, _), _)| *id == node_id)
            .all(|(_, body)| {
                body.nodes()
                    .keys()
                    .all(|id| verified_model_functions(body, catalog, id, matcher))
            })
}

fn verified_host_source_members(
    graph: &Graph,
    members: &[NodeId],
    matcher: Option<&PluginFunctionMatcher>,
) -> bool {
    members
        .iter()
        .all(|&id| verified_model_functions(graph, graph, id, matcher))
}

fn uncovered_exclusive_nodes<'a>(
    graph: &'a Graph,
    covered: &'a HashSet<NodeId>,
) -> impl Iterator<Item = (NodeId, &'a Node)> + 'a {
    graph.nodes().iter().filter(|(id, node)| {
        !is_plugin_fused(node)
            && !crate::executor::is_container_op(&node.op_type, node.domain())
            && !covered.contains(id)
    })
}

fn has_model_function_catalog(graph: &Graph) -> bool {
    !graph.model_functions.is_empty() || graph.subgraphs().values().any(has_model_function_catalog)
}

fn changed_plugin_verification(
    source: &Graph,
    region: &Graph,
) -> Vec<(NodeId, Option<std::num::NonZeroU8>)> {
    region
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            let tag = node.verified_function_specialization();
            (source.node(id).verified_function_specialization() != tag).then_some((id, tag))
        })
        .collect()
}

fn verified_plugin_projection<'graph>(
    mut graph: Cow<'graph, Graph>,
    matcher: Option<&PluginFunctionMatcher>,
) -> Cow<'graph, Graph> {
    if !has_model_function_catalog(&graph) {
        return graph;
    }
    // Strict Device regions have no child graphs. Reuse the source when
    // its tags agree with the pinned image, including for large catalogs.
    if graph.subgraphs().is_empty() {
        for (id, tag) in PluginFunctionProofs::new(&graph, matcher).tag_changes(&graph) {
            graph
                .to_mut()
                .node_mut(id)
                .set_verified_function_specialization(tag);
        }
        return graph;
    }
    let mut projection = graph.as_ref().clone();
    attach_model_function_specializations(&graph, &graph, &mut projection, matcher);
    Cow::Owned(projection)
}

struct PluginFunctionProofs<'a> {
    catalog: &'a Graph,
    matcher: Option<&'a PluginFunctionMatcher>,
    verified: std::collections::HashMap<(&'a nxrt_ir::ModelFunctionKey, u64), Option<u8>>,
}

impl<'a> PluginFunctionProofs<'a> {
    fn new(catalog: &'a Graph, matcher: Option<&'a PluginFunctionMatcher>) -> Self {
        Self {
            catalog,
            matcher,
            verified: Default::default(),
        }
    }

    fn tag_changes(&mut self, graph: &Graph) -> Vec<(NodeId, Option<std::num::NonZeroU8>)> {
        // A tag stamped at ingress is not the pinned plugin's authorization.
        // A missing matcher clears any retained tags on the private projection.
        graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| {
                let tag = self
                    .matcher
                    .filter(|_| node.attributes.is_empty())
                    .and_then(|matcher| {
                        let key = nxrt_ir::ModelFunctionKey::from_node(node);
                        let (key, function) = self.catalog.model_functions.get_key_value(&key)?;
                        let opset = graph.effective_opset(node).unwrap_or(0);
                        *self.verified.entry((key, opset)).or_insert_with(|| {
                            verify_function_definition(function, self.catalog, matcher, opset)
                        })
                    })
                    .filter(|&tag| tag > 1)
                    .and_then(std::num::NonZeroU8::new);
                (tag != node.verified_function_specialization()).then_some((id, tag))
            })
            .collect()
    }
}

fn attach_model_function_specializations(
    graph: &Graph,
    inherited: &Graph,
    projection: &mut Graph,
    matcher: Option<&PluginFunctionMatcher>,
) {
    let catalog = model_function_catalog(graph, inherited);
    for (id, tag) in PluginFunctionProofs::new(catalog, matcher).tag_changes(graph) {
        projection
            .node_mut(id)
            .set_verified_function_specialization(tag);
    }
    for (key, body) in graph.subgraphs() {
        if let Some(target) = projection.subgraph_mut(key.0, &key.1) {
            attach_model_function_specializations(body, catalog, target, matcher);
        }
    }
}

impl OptimizationPass for PluginFusionPass {
    fn name(&self) -> &str {
        "plugin_ep_fusion"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        // A selected Host artifact is already compiled. Validate ownership
        // before skipping discovery. If any source nodes remain, query the
        // complete graph and let the ABI bridge exclude artifact reclaims.
        let mut lowered = 0;
        for node in graph.nodes().values().filter(|node| is_plugin_fused(node)) {
            artifact_kernel(node, &self.identity)
                .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
            lowered += 1;
        }
        if lowered != 0
            && lowered == graph.num_nodes()
            && self.identity.spec.contract().host_accessible()
        {
            return Ok(());
        }
        use nxrt_ep_api::abi::PluginClaimRequirement;
        const MAX_MODEL_FUNCTION_EXPANSION_ROUNDS: usize = 8;
        let (effective_spec, effective_library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())
            .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
        let spec = effective_spec.as_ref();
        let library = effective_library.as_ref();
        let allow_cpu_fallback = spec.contract().allows_cpu_fallback();
        let staged_partitions = spec.contract().stages_device_io();
        let cost_model = PluginFusionCostModel {
            plugin_device: spec.device_type(),
        };
        let host_plugin = spec.contract().host_accessible();
        let exclusive_host = host_plugin && !allow_cpu_fallback;
        let min_net_score = self.min_net_score;

        let mut final_groups = Vec::new();
        let mut final_ep_context: Vec<(
            nxrt_ep_api::abi::SubgraphClaim,
            nxrt_ep_api::abi::PluginEpContextNode,
        )> = Vec::new();
        let mut final_compat_info: Option<String> = None;
        for round in 0..=MAX_MODEL_FUNCTION_EXPANSION_ROUNDS {
            let has_model_function_calls = nxrt_executor::contains_model_function_calls(graph);
            let can_expand_declined_functions =
                round < MAX_MODEL_FUNCTION_EXPANSION_ROUNDS && has_model_function_calls;
            let requirement = if exclusive_host
                || (allow_cpu_fallback
                    && (staged_partitions || has_model_function_calls || round > 0))
                || can_expand_declined_functions
            {
                PluginClaimRequirement::AllowNoNodes
            } else {
                PluginClaimRequirement::AtLeastOneNode
            };
            let projection =
                verified_plugin_projection(Cow::Borrowed(graph), self.function_matcher.as_ref());
            let plugin_graph = projection.as_ref();
            let mut declined = Vec::new();
            let mut exclusive_host_coverage = None;
            let compilation = if host_plugin {
                PluginExecutionPlan::compile_selected_host_claims(
                    plugin_graph,
                    ctx.initializer_resolver(),
                    library,
                    spec.registration(),
                    spec.device_label(),
                    self.cpu.clone(),
                    requirement,
                    ctx.model_path(),
                    &mut |offers, selected| {
                        for (claim, select) in offers.iter().zip(selected.iter_mut()) {
                            if claim.node_ids.is_empty() {
                                declined.push(ClaimDecisionAudit {
                                    estimate: ClaimCostEstimate::empty(),
                                    reason: "empty plugin claim".to_string(),
                                });
                                continue;
                            }
                            if !verified_host_source_members(graph, &claim.node_ids, self.function_matcher.as_ref()) {
                                continue;
                            }
                            if !allow_cpu_fallback {
                                *select = true;
                                continue;
                            }
                            let estimate = cost_model.estimate(graph, &claim.node_ids, &claim.input_values, &claim.output_values);
                            *select = estimate.net_score >= min_net_score;
                            if !*select {
                                let reason = format!(
                                    "estimated net score {} is below configured plugin fusion min_net_score={min_net_score}",
                                    estimate.net_score
                                );
                                declined.push(ClaimDecisionAudit { estimate, reason });
                            }
                        }
                        if !allow_cpu_fallback {
                            let covered = offers.iter().zip(selected.iter())
                                .filter(|&(_, &select)| select)
                                .flat_map(|(claim, _)| claim.node_ids.iter().copied())
                                .collect();
                            if uncovered_exclusive_nodes(graph, &covered).next().is_some() {
                                selected.fill(false);
                            }
                            exclusive_host_coverage = Some(covered);
                        }
                    },
                )
            } else {
                RegionCompiler {
                    spec, library, cpu: &self.cpu, initializers: ctx.initializer_resolver(), model_path: ctx.model_path(),
                }.compile(plugin_graph, requirement)
            }
            .map_err(|err| match err {
                EpError::DeviceClaimDeclined(reason) => OptimizerError::ProviderDeclined {
                    provider: spec.provider_name().to_owned(),
                    reason,
                },
                error => OptimizerError::Fusion(error.to_string()),
            })?;
            let plan = compilation.plan();

            let mut groups = Vec::new();
            let mut staged_ep_context = Vec::new();
            let mut accepted = Vec::new();
            for (index, claim) in compilation.claims().iter().enumerate() {
                if claim.node_ids.is_empty() {
                    declined.push(ClaimDecisionAudit {
                        estimate: ClaimCostEstimate::empty(),
                        reason: "empty plugin claim".to_string(),
                    });
                    continue;
                }
                if claim.node_ids.iter().any(|&id| {
                    !verified_model_functions(graph, graph, id, self.function_matcher.as_ref())
                }) {
                    continue;
                }
                let estimate = cost_model.estimate(
                    graph,
                    &claim.node_ids,
                    &claim.input_values,
                    &claim.output_values,
                );
                let artifact = compilation
                    .retain_partition(index, self.identity.clone())
                    .map_err(|error| OptimizerError::Fusion(error.to_string()))?;
                let node = compiled_partition_node(claim, artifact, spec.device_type(), index);
                groups.push((claim.node_ids.clone(), node));
                if let Some(ctx_node) = plan.ep_context_nodes().get(index).and_then(Clone::clone) {
                    staged_ep_context.push((claim.clone(), ctx_node));
                }
                accepted.push(ClaimDecisionAudit {
                    estimate,
                    reason: if staged_partitions {
                        "explicit staged Device partition"
                    } else if allow_cpu_fallback {
                        "estimated net benefit meets threshold"
                    } else {
                        "exclusive plugin execution requested"
                    }
                    .to_string(),
                });
            }
            let compatibility_info = plan.compatibility_info().map(str::to_owned);
            drop(compilation);
            // A declined function may expose a body with its own older opset.
            // Give the plugin a fresh preparation round before direct Host
            // dispatch. Leave calls that the fallback can execute intact.
            if !allow_cpu_fallback || can_expand_declined_functions {
                let covered = exclusive_host_coverage.unwrap_or_else(|| {
                    groups
                        .iter()
                        .flat_map(|(ids, _)| ids.iter().copied())
                        .collect()
                });
                if can_expand_declined_functions {
                    let declined_functions: Vec<NodeId> = graph
                        .nodes()
                        .iter()
                        .filter_map(|(id, node)| {
                            (!is_plugin_fused(node)
                                && !covered.contains(&id)
                                && graph.model_functions.contains_key(
                                    &nxrt_ir::ModelFunctionKey::new(
                                        node.domain(),
                                        node.op_type.as_str(),
                                        node.overload.as_str(),
                                    ),
                                )
                                && (!allow_cpu_fallback
                                    || !nxrt_ep_api::capability::node_capability(
                                        graph,
                                        node,
                                        self.cpu.as_ref(),
                                    )
                                    .is_supported()))
                            .then_some(id)
                        })
                        .collect();
                    if !declined_functions.is_empty()
                        && nxrt_executor::expand_model_function_nodes(
                            graph,
                            &declined_functions,
                            &nxrt_loader::OnnxLoadLimits::default(),
                        )
                        .map_err(|err| OptimizerError::Fusion(err.to_string()))?
                    {
                        continue;
                    }
                }
                if !allow_cpu_fallback {
                    // Optional and sequence values are owned by the native executor.
                    // Their structural operators are never CPU EP fallback.
                    if let Some((id, node)) = uncovered_exclusive_nodes(graph, &covered).next() {
                        let reason = format!(
                            "plugin {} did not claim node #{} '{}' ({}); CPU fallback is disabled",
                            spec.library().display(),
                            id.0,
                            node.name,
                            node.op_type
                        );
                        return Err(if exclusive_host {
                            OptimizerError::ProviderDeclined {
                                provider: spec.provider_name().to_owned(),
                                reason: format!(
                                    "{reason}; select a provider that covers this node or configure CPU fallback"
                                ),
                            }
                        } else {
                            OptimizerError::Fusion(reason)
                        });
                    }
                }
            }
            annotate_plugin_fusion_decisions(&accepted, &declined, min_net_score);
            final_groups = groups;
            final_ep_context = staged_ep_context;
            final_compat_info = compatibility_info;
            break;
        }
        let groups = final_groups;
        if groups.is_empty() {
            return Ok(());
        }
        // Standard ORT EPContext dump contract: write `*_ctx.onnx` only after
        // placement accepts the claims, using only accepted partitions.
        if !final_ep_context.is_empty()
            && let Some(target) = ContextTarget::requested(spec, self.ep_context_override.as_ref())
        {
            PendingDeviceContext {
                target,
                partitions: final_ep_context,
                compatibility: final_compat_info,
            }
            .publish(graph, ctx.initializer_resolver(), ctx.model_path())?;
        }
        let graph_outputs = graph.outputs().iter().copied().collect::<HashSet<_>>();
        // Declare the domain these fused nodes live in. While they were
        // (wrongly) in `com.microsoft` this was covered by the import the
        // contrib fusions already record; our own domain has no such
        // coincidence to rely on, and a graph carrying operators from a domain
        // it never imported is not self-consistent.
        graph.ensure_opset_import(PLUGIN_FUSED_DOMAIN, 1);
        graph.replace_node_groups(groups, &graph_outputs);
        Ok(())
    }
}

fn is_runtime_input(graph: &Graph, value_id: nxrt_ir::ValueId) -> bool {
    !graph.initializers().contains_key(&value_id)
}

fn boundary_bytes(graph: &Graph, inputs: &[ValueId], outputs: &[ValueId]) -> Option<u64> {
    inputs
        .iter()
        .filter(|&&value_id| is_runtime_input(graph, value_id))
        .chain(outputs.iter())
        .try_fold(0u64, |total, &value_id| {
            let value = graph.value(value_id);
            if !graph.value_shape_is_known(value_id) || !graph.value_type_is_known(value_id) {
                return None;
            }
            let dims = nxrt_ir::as_static_shape(value.shape())?;
            let elements = dims
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))?;
            let bytes = if matches!(value.dtype(), DataType::String | DataType::Undefined) {
                return None;
            } else {
                value.dtype().checked_storage_bytes(elements)?
            };
            total.checked_add(bytes as u64)
        })
}

/// Serialize a plugin-compiled `*_ctx.onnx` model using the `EPContext` nodes
/// emitted by `OrtEp::Compile` for accepted partitions.
fn write_plugin_ep_context_model(
    source_graph: &Graph,
    accepted_ep_context: &[(
        nxrt_ep_api::abi::SubgraphClaim,
        nxrt_ep_api::abi::PluginEpContextNode,
    )],
    explicit_path: Option<&Path>,
    model_path: Option<&std::path::Path>,
    initializer_resolver: Option<&dyn nxrt_ir::graph_rewrite::InitializerResolver>,
    compatibility_info: Option<&str>,
) -> std::result::Result<(), String> {
    let out_path = if let Some(path) = explicit_path {
        path.to_owned()
    } else if let Some(orig) = model_path {
        let stem = orig.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        orig.with_file_name(format!("{stem}_ctx.onnx"))
    } else {
        std::path::PathBuf::from("model_ctx.onnx")
    };

    let compiled = plugin_ep_context_graph(source_graph, accepted_ep_context, initializer_resolver)
        .map_err(|e| format!("build EPContext model '{}': {e}", out_path.display()))?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&compiled))
        .map_err(|e| format!("encode EPContext model '{}': {e}", out_path.display()))?;
    crate::epcontext_cache::publish_context(&out_path, &bytes, compatibility_info)
        .map_err(|e| e.to_string())
}

fn plugin_ep_context_graph(
    source_graph: &Graph,
    accepted_ep_context: &[(SubgraphClaim, nxrt_ep_api::abi::PluginEpContextNode)],
    initializer_resolver: Option<&dyn InitializerResolver>,
) -> std::result::Result<Graph, String> {
    let mut ctx_graph = source_graph.clone();
    // Map each value name to its live ValueId in ctx_graph so the plugin's
    // EPContext node binds to the exact boundary values.
    let mut name_to_id = std::collections::HashMap::new();
    for (id, value) in ctx_graph.values().iter() {
        if let Some(name) = value.name.as_deref().filter(|n| !n.is_empty()) {
            name_to_id.insert(name.to_owned(), id);
        }
    }

    let mut has_ms_domain = false;
    let mut ctx_groups = Vec::new();
    for (claim, ctx_node) in accepted_ep_context {
        let non_init_inputs: Vec<nxrt_ir::ValueId> = claim
            .input_values
            .iter()
            .copied()
            .filter(|id| !ctx_graph.is_constant_initializer(*id))
            .collect();
        let resolved_inputs: Vec<Option<nxrt_ir::ValueId>> = if !ctx_node.inputs.is_empty()
            && ctx_node
                .inputs
                .iter()
                .all(|n| n.is_empty() || name_to_id.contains_key(n))
        {
            ctx_node
                .inputs
                .iter()
                .map(|n| {
                    if n.is_empty() {
                        None
                    } else {
                        name_to_id.get(n).copied()
                    }
                })
                .collect()
        } else {
            non_init_inputs.into_iter().map(Some).collect()
        };
        let resolved_outputs: Vec<nxrt_ir::ValueId> = if !ctx_node.outputs.is_empty()
            && ctx_node.outputs.iter().all(|n| name_to_id.contains_key(n))
        {
            ctx_node
                .outputs
                .iter()
                .filter_map(|n| name_to_id.get(n).copied())
                .collect()
        } else {
            claim.output_values.clone()
        };

        let mut replacement = Node::new(
            NodeId(0),
            ctx_node.op_type.clone(),
            resolved_inputs,
            resolved_outputs,
        );
        replacement.set_domain(ctx_node.domain.clone());
        replacement.name = ctx_node.name.clone();
        for (k, v) in &ctx_node.attributes {
            replacement.attributes.insert(k.clone(), v.clone());
        }
        // Materialize the com.microsoft::EPContext schema default (`main_context = 1`)
        // when the plugin omitted it on a primary node, matching ORT Graph::Resolve.
        if ctx_node.domain == "com.microsoft" && ctx_node.op_type == "EPContext" {
            has_ms_domain = true;
            replacement
                .attributes
                .entry("main_context".to_string())
                .or_insert(Attribute::Int(1));
        } else if ctx_node.domain == "com.microsoft" {
            has_ms_domain = true;
        }
        ctx_groups.push((claim.node_ids.clone(), replacement));
    }
    let graph_outputs: HashSet<_> = ctx_graph.outputs().iter().copied().collect();
    if has_ms_domain {
        ctx_graph.ensure_opset_import("com.microsoft", 1);
    }
    ctx_graph.replace_node_groups(ctx_groups, &graph_outputs);

    // Prune initializers no longer consumed by any remaining node, explicit
    // output, or lexical capture of a surviving subgraph (weights inside
    // compiled partitions now live in the EPContext payload / sidecar bin).
    let mut used_values = HashSet::new();
    for node in ctx_graph.nodes().values() {
        used_values.extend(node.input_values());
    }
    for captured in ctx_graph.captured_inputs_by_node().values() {
        used_values.extend(captured.iter().copied());
    }
    used_values.extend(ctx_graph.outputs().iter().copied());
    let unused_inits: Vec<nxrt_ir::ValueId> = ctx_graph
        .initializers()
        .keys()
        .copied()
        .filter(|id| !used_values.contains(id))
        .collect();
    for id in unused_inits {
        ctx_graph.remove_initializer(id);
    }
    // Materialize surviving external initializers (e.g., partial dumps with
    // retained CPU fallback nodes or captured subgraphs) so encode_model can
    // serialize them without a separate WeightStore.
    if let Some(resolver) = initializer_resolver {
        let external_inits: Vec<(nxrt_ir::ValueId, nxrt_ir::WeightRef)> = ctx_graph
            .initializers()
            .iter()
            .filter(|(_, w)| matches!(w, nxrt_ir::WeightRef::External { .. }))
            .map(|(&id, w)| (id, w.clone()))
            .collect();
        for (id, weight) in external_inits {
            if let nxrt_ir::WeightRef::External { dtype, dims, .. } = &weight
                && let Some(bytes) = resolver.retained_bytes(&weight)
            {
                let name = ctx_graph.value(id).name.clone();
                ctx_graph.set_initializer(
                    id,
                    nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
                        name,
                        dtype: *dtype,
                        dims: dims.clone(),
                        data: bytes,
                        strings: Arc::new(Vec::new()),
                    })),
                );
            }
        }
    }

    Ok(ctx_graph)
}

fn annotate_plugin_fusion_decisions(
    accepted: &[ClaimDecisionAudit],
    declined: &[ClaimDecisionAudit],
    min_net_score: i64,
) {
    annotate_current_span_with(|| {
        let accepted_nodes: usize = accepted
            .iter()
            .map(|decision| decision.estimate.node_count)
            .sum();
        let declined_nodes: usize = declined
            .iter()
            .map(|decision| decision.estimate.node_count)
            .sum();
        Args::new()
            .with(
                "plugin_claims_total",
                (accepted.len() + declined.len()) as u64,
            )
            .with("plugin_claims_accepted", accepted.len() as u64)
            .with("plugin_claims_declined", declined.len() as u64)
            .with("plugin_claim_nodes_accepted", accepted_nodes as u64)
            .with("plugin_claim_nodes_declined", declined_nodes as u64)
            .with("plugin_fusion_min_net_score", min_net_score)
            .with("plugin_claims_declined_detail", decision_details(declined))
            .with("plugin_claims_accepted_detail", decision_details(accepted))
    });
}

/// Summarise declined claims for the trace.
///
/// Grouped rather than listed. A plugin that claims every constant in a model
/// declines them all for the same reason, and writing one line each made this
/// field 24 KB -- 11% of a whole trace -- to say one thing 96 times. The
/// grouping keeps the counts exact and shows one worked example per reason, so
/// the arithmetic is still checkable without the repetition.
fn decision_details(decisions: &[ClaimDecisionAudit]) -> String {
    if decisions.is_empty() {
        return String::new();
    }
    let mut groups: Vec<(String, usize, String)> = Vec::new();
    for decision in decisions {
        let estimate = &decision.estimate;
        // The shape of the decision, not its exact numbers: claims that differ
        // only in which constant they hold are one group.
        let key = format!(
            "nodes={},constant_foldable={},inputs_on_plugin={},net={}",
            estimate.node_count,
            estimate.constant_foldable,
            estimate.all_boundary_inputs_on_plugin,
            estimate.net_score,
        );
        if let Some(group) = groups.iter_mut().find(|(k, _, _)| *k == key) {
            group.1 += 1;
        } else {
            let example = format!(
                "arity={},runtime_inputs={},boundary_bytes={},benefit={},fixed_overhead={},transfer_penalty={},reason={}",
                estimate.op_arity,
                estimate.runtime_input_count,
                estimate
                    .boundary_bytes
                    .map(|bytes| bytes.to_string())
                    .unwrap_or_else(|| "unknown".to_string()),
                estimate.benefit_score,
                estimate.fixed_overhead_score,
                estimate.transfer_penalty_score,
                decision.reason,
            );
            groups.push((key, 1, example));
        }
    }
    groups
        .into_iter()
        .map(|(key, count, example)| format!("{count}x[{key},{example}]"))
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
pub(crate) mod domain_tests {
    use super::*;
    use crate::plugin_interop::PluginPlacement;
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    use crate::plugin_interop::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::{EpId, abi::SubgraphClaim};
    use nxrt_ir::{DataType, ValueId, static_shape};
    use std::path::PathBuf;

    #[test]
    fn whole_device_ports_keep_runtime_order_and_only_referenced_weights() {
        use nxrt_ir::{GraphView, GraphViewCache, TensorData, WeightRef};
        let mut graph = Graph::new();
        let [x, y, unused, a, b, out] = ["x", "y", "unused", "a", "b", "out"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        graph.set_inputs(vec![y, x]);
        graph.add_output(out);
        for id in [unused, a, b] {
            graph.set_initializer(
                id,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    1_f32.to_ne_bytes().to_vec(),
                ))),
            );
        }
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "Sum",
            [b, x, a, y, b].map(Some).to_vec(),
            vec![out],
        ));
        let cache = GraphViewCache::build(&graph).unwrap();
        let ports = DeviceRegionPorts::whole(
            &GraphView::new(&graph, &cache),
            SourceRegionClaim {
                node_ids: vec![node],
                input_values: graph.inputs().to_vec(),
                output_values: graph.outputs().to_vec(),
                lowered_work: None,
            },
        );
        assert_eq!(ports.runtime_inputs.as_ref(), [y, x]);
        assert_eq!(ports.claim.input_values, [y, x, b, a]);
        assert_eq!(ports.claim.output_values, [out]);
    }

    #[test]
    fn model_attributes_cannot_authorize_a_plugin_kernel() {
        let provider = Arc::new(PluginIdentity {
            spec: NativePluginSpec::host(
                "unused".into(),
                None,
                "fixture",
                "cpu",
                Default::default(),
                PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            image: OnceLock::new(),
        });
        let mut forged = Node::new(NodeId(0), PLUGIN_FUSED_OP, vec![], vec![]);
        forged.set_domain(PLUGIN_FUSED_DOMAIN);
        forged
            .attributes
            .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
        assert!(artifact_kernel(&forged, &provider).is_err());
        forged.set_runtime_artifact(Arc::new(17usize));
        assert!(
            artifact_kernel(&forged, &provider).is_err(),
            "wrong opaque implementation type is not authority"
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn readback_address(path: &std::path::Path) -> impl Fn(usize) -> usize + use<> {
        // SAFETY: tests build and own this image. The callback returns only
        // address bits from the last two downloads on the calling thread.
        let fixture = unsafe { libloading::Library::new(path) }.unwrap();
        move |age| unsafe {
            fixture
                .get::<unsafe extern "C" fn(usize) -> usize>(b"fixture_readback_address\0")
                .unwrap()(age)
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn device_fixture(label: &str) -> (impl Drop, PathBuf) {
        compile_device_fixture(label, "plugin_device_profile.c")
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    pub(crate) fn compile_device_fixture(label: &str, source: &str) -> (impl Drop, PathBuf) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);
        let fixture = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        // Separate images keep C statics private even when parallel tests share a label.
        // Bazel's checkout is read-only, so use its writable test directory when supplied.
        let dir = std::env::var_os("TEST_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| manifest.join("target"))
            .join(format!("device-{label}-{}-{fixture}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let cleanup = Cleanup(dir.clone());
        let library = dir.join("fixture.so");
        assert!(
            std::process::Command::new("cc")
                .args(["-shared", "-fPIC", "-I"])
                .arg(manifest.join("../nxrt-ort-sys/third_party/onnxruntime/include"))
                .arg(manifest.join("tests/fixtures").join(source))
                .arg("-o")
                .arg(&library)
                .status()
                .expect("compile fake ORT plugin")
                .success()
        );
        (cleanup, library)
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn staged_claims_keep_independent_ports_without_resident_rights() {
        let (_cleanup, library) = device_fixture("staged-pair");
        let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
        // SAFETY: The local fixture negates the declared FP32 vectors and
        // completes the pending element at Flush before dropping its address.
        let spec = unsafe {
            NativePluginSpec::staged_device(
                library,
                Some("staged-pair".into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            )
        }
        .unwrap();
        let staged = Arc::new(PluginExecutionProvider::new(spec, cpu.clone()).unwrap());
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let mut outputs = Vec::new();
        for (name, width) in [("x", 1), ("y", 3)] {
            let x = graph.create_named_value(name, DataType::Float32, static_shape([width]));
            let y = graph.create_named_value(
                format!("out_{name}"),
                DataType::Float32,
                static_shape([width]),
            );
            graph.add_input(x);
            graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
            outputs.push(y);
        }
        outputs.reverse();
        graph.set_outputs(outputs);
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_providers(
                crate::ExecutionProviderOrder::new(staged.clone()).then(cpu.clone()),
            )
            .cpu_fallback_provider(cpu)
            .build()
            .unwrap();
        assert_eq!(session.graph().nodes().len(), 2);
        for node in session.graph().nodes().values() {
            let kernel = artifact_kernel(node, &staged.identity).unwrap();
            assert!(kernel.supports_device_stream());
            for error in [
                kernel.prepare_external_device_invocation().err().unwrap(),
                kernel
                    .prepare_device_invocation(&[PluginOutputDisposition::Resident])
                    .err()
                    .unwrap(),
            ] {
                assert!(
                    error.to_string().contains("staged Device partitions"),
                    "{error}"
                );
            }
        }
        for value in [7., -2.] {
            let x = crate::Tensor::from_f32(&[1], &[value]).unwrap();
            let y = crate::Tensor::from_f32(&[3], &[1., value, -5.]).unwrap();
            let out = session.run(&[("y", &y), ("x", &x)]).unwrap();
            assert_eq!(out[0].to_vec_f32(), [-1., -value, 5.]);
            assert_eq!(out[1].to_vec_f32(), [-value]);
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn trusted_device_entry_point_compiles_only_complete_closed_regions() {
        let (_cleanup, library) = device_fixture("profile");
        let cpu = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
                nxrt_ep_cpu::CpuMemoryResources::default(),
                nxrt_ep_cpu::CpuBackend::Generic,
            ),
        );
        let cold_load = |provider: &PluginExecutionProvider| {
            let pass = provider
                .custom_passes()
                .into_iter()
                .find(|p| p.name() == "plugin_ep_fusion")
                .unwrap();
            pass.run(&mut Graph::new(), &PassContext::new())
                .unwrap_err()
                .to_string()
        };
        let host = PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                library.clone(),
                None,
                "fixture",
                "custom:42",
                Default::default(),
                crate::plugin_interop::PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap();
        assert!(cold_load(&host).contains("fixture reached Host CreateEp"));
        let trusted_spec = |registration| unsafe {
            StrictDevicePluginSpec::new(
                library.clone(),
                registration,
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )
            .unwrap()
        };
        let device = PluginExecutionProvider::new(trusted_spec(None), cpu.clone()).unwrap();
        assert!(device.requires_exclusive_graph_claim());
        let ledger = nxrt_memory_governor::LeaseLedger::new_for_device(
            nxrt_memory_api::DeviceKey::device(0),
            1 << 20,
            0,
            0,
        );
        let memory = nxrt_ep_api::abi::GovernedDeviceMemory::new(
            0,
            Arc::new(nxrt_memory_governor::LedgerGovernor::new(ledger)),
        )
        .unwrap();
        // SAFETY: this fixture is a trusted image. Checking admission does
        // not invoke its factory or presume that it implements this profile.
        let uncertified = unsafe {
            StrictDevicePluginSpec::new(
                library.clone(),
                None,
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Governed(memory),
                PluginDeviceGeometry::Static,
            )
        }
        .unwrap();
        let uncertified = PluginExecutionProvider::new(uncertified, cpu.clone()).unwrap();
        let error = uncertified.with_mixed_device_placement(0).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("does not certify independent Compile batches")
        );
        assert!(matches!(
            uncertified
                .prefer_mixed_device_placement(1 << 20)
                .device_placement()
                .unwrap(),
            Some(super::DevicePlacement::Whole)
        ));
        let error = cold_load(&device);
        assert!(
            error.contains("fixture reached Device CreateEp with its exact hardware"),
            "{error}"
        );

        let graph = |extent| {
            let mut graph = Graph::new();
            let x = graph.create_named_value("x", DataType::Float32, static_shape([extent]));
            let y = graph.create_named_value("y", DataType::Float32, static_shape([extent]));
            let z = graph.create_named_value("z", DataType::Float32, static_shape([extent]));
            graph.add_input(x);
            graph.add_output(z);
            graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
            graph.insert_node(Node::new(NodeId(1), "Relu", vec![Some(y)], vec![z]));
            graph
        };
        // SAFETY: this is the same trusted fixture and standard registration.
        let image = unsafe { PluginLibrary::open_native(trusted_spec(None).spec()) }.unwrap();
        let compile = |graph: &Graph, registration: &std::ffi::CStr| {
            PluginExecutionPlan::compile_with_device_label(
                graph,
                None,
                &image,
                Some(registration),
                "custom:42",
                cpu.clone(),
                nxrt_ep_api::abi::PluginClaimRequirement::AtLeastOneNode,
            )
        };
        let valid = graph(2);
        let compile_batch = |registration: &std::ffi::CStr| {
            // SAFETY: the batch fixture retains earlier ComputeInfos across
            // Compile callbacks and gives each result its own allocation.
            unsafe {
                PluginExecutionPlan::compile_strict_device_regions(
                    [Ok(&valid), Ok(&valid)],
                    None,
                    &image,
                    Some(registration),
                    "custom:42",
                    cpu.clone(),
                    PluginDeviceGeometry::Static,
                    None,
                    false,
                )
            }
        };
        let error = compile_batch(c"missing-release").err().unwrap().to_string();
        assert!(error.contains("require ReleaseNodeComputeInfos"), "{error}");
        let error = compile_batch(c"batch-failure").err().unwrap().to_string();
        assert!(
            error.contains("selected Device region 1")
                && error.contains("injected second region Compile failure"),
            "{error}"
        );
        drop(compile(&valid, c"batch-check").unwrap());
        let kernels = compile_batch(c"batch-success").unwrap();
        assert_eq!(kernels.len(), 2);
        assert!(
            kernels
                .iter()
                .all(|kernel| kernel.registered_device_ordinal() == Some(7))
        );
        drop(kernels);
        drop(compile(&valid, c"batch-check").unwrap());
        let probe = |graph: &Graph, registration: &std::ffi::CStr| {
            let discovery = PluginExecutionPlan::discover_strict_device_claim(
                graph,
                None,
                &image,
                Some(registration),
                PluginDeviceGeometry::Static,
                None,
                None,
            )?;
            Ok::<_, EpError>(match discovery {
                StrictDeviceRegionDiscovery::Complete { claim, .. } => Some(claim),
                StrictDeviceRegionDiscovery::Declined(_) => None,
            })
        };
        let offer = probe(&valid, c"claim-only").unwrap().unwrap();
        assert_eq!(offer.input_values, valid.inputs());
        assert_eq!(offer.output_values, valid.outputs());
        let error = compile(&valid, c"claim-only").err().unwrap().to_string();
        assert!(
            error.contains("claim-only fixture must not run Compile"),
            "{error}"
        );
        assert!(probe(&valid, c"partial").unwrap().is_none());
        assert!(probe(&graph(0), c"unavailable").unwrap().is_none());

        let mut mixed = valid.clone();
        let edge = mixed.outputs()[0];
        let terminal = mixed.create_named_value("terminal", DataType::Float32, static_shape([2]));
        let retained = [mixed.insert_node(Node::new(
            NodeId(0),
            "Abs",
            vec![Some(edge)],
            vec![terminal],
        ))];
        mixed.set_outputs(vec![terminal]);
        let plugin =
            PluginExecutionProvider::new(trusted_spec(Some("claim-only".into())), cpu.clone())
                .unwrap();
        let resolver =
            nxrt_executor::WeightStoreInitializerResolver(&nxrt_loader::WeightStore::new());
        let error = plugin
            .claim_source_regions(&mixed, &resolver, None, &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains("wrong graph node count"), "{error}");
        let offers = plugin
            .claim_source_regions(&mixed, &resolver, None, &[&retained])
            .unwrap();
        let [offer] = offers.as_slice() else {
            panic!("expected one source claim for the remaining Device region: {offers:?}");
        };
        assert_eq!(offer.node_ids.len(), 2);
        assert!(
            offer
                .node_ids
                .iter()
                .all(|id| valid.try_node(*id).is_some())
        );
        assert_eq!(offer.input_values, valid.inputs());
        assert_eq!(offer.output_values, [edge]);
        let query = || {
            plugin
                .strict_device_region_offers(&mixed, &resolver, None, &[&retained])
                .unwrap()
                .pop()
                .unwrap()
        };
        // SAFETY: the overlap check rejects both offers before invoking Compile.
        let overlap = unsafe { StrictDeviceRegionOffer::compile_together(vec![query(), query()]) };
        let error = overlap.err().unwrap().to_string();
        assert!(error.contains("overlap"), "{error}");
        let mut selected = plugin
            .strict_device_region_offers(&mixed, &resolver, None, &[&retained])
            .unwrap();
        let selected = selected.pop().unwrap();
        assert_eq!(selected.claim(), offer);
        assert_eq!(selected.runtime_inputs(), valid.inputs());
        let error = selected.compile().err().unwrap().to_string();
        assert!(
            error.contains("claim-only fixture must not run Compile"),
            "{error}"
        );
        let plugin =
            PluginExecutionProvider::new(trusted_spec(Some("path-aware".into())), cpu.clone())
                .unwrap();
        let mut path_offers = plugin
            .strict_device_region_offers(
                &mixed,
                &resolver,
                Some(Path::new("selected-source.onnx")),
                &[&retained],
            )
            .unwrap();
        let offer = path_offers.pop().unwrap();
        assert_eq!(
            offer.compile().unwrap().registered_device_ordinal(),
            Some(7)
        );

        let error = compile(&valid, c"domain-add-failure")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("CustomOpDomain_Add"), "{error}");
        for _ in 0..2 {
            drop(compile(&valid, c"domain-success").unwrap());
        }
        let (claims, plan) = compile(&valid, c"whole").unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].node_ids.len(), 2);
        assert_eq!(claims[0].input_values, valid.inputs());
        assert_eq!(claims[0].output_values, valid.outputs());
        assert!(
            plan.kernel(0)
                .unwrap()
                .require_stateless_semantic_inventory()
                .is_ok()
        );
        drop(plan);
        let partial = compile(&valid, c"partial").err().unwrap().to_string();
        assert!(
            partial.contains("did not claim the complete graph"),
            "{partial}"
        );
        let invalid = compile(&graph(0), c"whole").err().unwrap().to_string();
        assert!(invalid.contains("empty or oversized"), "{invalid}");

        use nxrt_ep_api::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
        use nxrt_ir::{TensorData, WeightRef};
        let mut weighted = Graph::new();
        let mut value =
            |name| weighted.create_named_value(name, DataType::Float32, static_shape([1]));
        let (x, y, w, sum, out) = (
            value("x"),
            value("y"),
            value("w"),
            value("sum"),
            value("out"),
        );
        weighted.add_input(x);
        weighted.add_input(y);
        weighted.add_output(out);
        weighted.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                6_f32.to_ne_bytes().to_vec(),
            ))),
        );
        weighted.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(w), Some(x)],
            vec![sum],
        ));
        weighted.insert_node(Node::new(
            NodeId(1),
            "Sub",
            vec![Some(sum), Some(y)],
            vec![out],
        ));
        let missing_opt_in = compile(&weighted, c"whole").err().unwrap().to_string();
        assert!(
            missing_opt_in.contains("drop_constant_initializers"),
            "{missing_opt_in}"
        );
        assert!(probe(&weighted, c"whole").unwrap().is_none());
        let offer = probe(&weighted, c"initializer").unwrap().unwrap();
        assert_eq!(offer.input_values, [x, y]);
        assert_eq!(offer.output_values, [out]);
        let plugin =
            PluginExecutionProvider::new(trusted_spec(Some("initializer".into())), cpu.clone())
                .unwrap();
        let mut offers = plugin
            .strict_device_region_offers(&weighted, &resolver, None, &[])
            .unwrap();
        let offer = offers.pop().unwrap();
        assert_eq!(offer.claim().input_values, [x, y, w]);
        assert_eq!(offer.runtime_inputs(), [x, y]);
        {
            let DeviceOffers::Whole { ports, .. } = plugin
                .automatic_device_offers(
                    &weighted,
                    &resolver,
                    None,
                    crate::hetero::DeviceCoverPolicy::WholeDevice(EpId(0)),
                    false,
                    WholeDeviceAdmission::Probe,
                )
                .unwrap()
            else {
                panic!("the initializer fixture must compile one complete Device region");
            };
            assert_eq!(ports.claim.input_values, offer.claim().input_values);
            assert_eq!(ports.claim.output_values, offer.claim().output_values);
            assert_eq!(ports.runtime_inputs.as_ref(), offer.runtime_inputs());
        }
        assert_eq!(
            offer.compile().unwrap().registered_device_ordinal(),
            Some(7)
        );
        let mut unresolved = weighted.clone();
        unresolved.set_initializer(
            w,
            WeightRef::Unresolved {
                dtype: DataType::Float32,
                dims: vec![1],
            },
        );
        let error = compile(&unresolved, c"initializer")
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("immutable dense backing"), "{error}");
        let (claims, plan) = compile(&weighted, c"initializer").unwrap();
        assert_eq!(claims[0].input_values, [x, y]);
        assert_eq!(claims[0].output_values, [out]);
        let kernel = plan.kernel(0).unwrap();
        drop(plan);
        for (x, y, expected) in [(5_f32, 2_f32, 9_f32), (1., 4., 3.)] {
            let view = |v: &f32| {
                TensorView::new(
                    DevicePtr(std::ptr::from_ref(v).cast()),
                    DataType::Float32,
                    &[1],
                    &[1],
                    DeviceId::cpu(),
                )
            };
            let mut result = f32::NAN;
            let output = TensorMut::new(
                DevicePtrMut(std::ptr::from_mut(&mut result).cast()),
                DataType::Float32,
                &[1],
                &[1],
                DeviceId::cpu(),
            );
            kernel
                .execute(&[view(&x), view(&y)], &mut [output])
                .unwrap();
            assert_eq!(result, expected);
        }

        use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
        {
            use nxrt_ir::Dim;
            use std::collections::HashMap;
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 13);
            let past = graph.intern_symbol("past");
            let present = graph.intern_symbol("present");
            let input =
                graph.create_named_value("past", DataType::Float32, vec![Dim::Symbolic(past)]);
            let weight = graph.create_named_value("weight", DataType::Float32, static_shape([1]));
            let sum = graph.create_named_value("sum", DataType::Float32, vec![Dim::Symbolic(past)]);
            let output = graph.create_named_value(
                "present",
                DataType::Float32,
                vec![Dim::Symbolic(present)],
            );
            graph.add_input(input);
            graph.add_output(output);
            graph.set_initializer(
                weight,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    vec![1],
                    6_f32.to_ne_bytes().to_vec(),
                ))),
            );
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(input), Some(weight)],
                vec![sum],
            ));
            let mut concat = Node::new(
                NodeId(1),
                "Concat",
                vec![Some(sum), Some(weight)],
                vec![output],
            );
            concat.attributes.insert("axis".into(), Attribute::Int(0));
            graph.insert_node(concat);
            assert!(
                compile(&graph, c"explicit-extents")
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("concrete shape")
            );
            // SAFETY: the fixture supports the staged Device profile above.
            let staged = unsafe {
                NativePluginSpec::staged_device(
                    library.clone(),
                    Some("explicit-extents".into()),
                    "fixture",
                    DeviceType::Custom(42),
                    Default::default(),
                    PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                )
            }
            .unwrap();
            let staged_image = image.clone().with_native_spec(&staged).unwrap();
            // SAFETY: the fixture sizes writes from the concrete input and GetOutput.
            let result = unsafe {
                PluginExecutionPlan::compile_with_explicit_device_extents(
                    &graph,
                    None,
                    &staged_image,
                    Some(c"explicit-extents"),
                    "custom:42",
                    cpu.clone(),
                )
            };
            assert!(
                result
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("require strict Device")
            );
            // SAFETY: the fixture completes all stream work and validates
            // the concrete output geometry before writing.
            let spec = unsafe {
                StrictDevicePluginSpec::new(
                    library.clone(),
                    Some("explicit-extents".into()),
                    "fixture",
                    DeviceType::Custom(42),
                    Default::default(),
                    PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                    PluginDeviceGeometry::Symbolic,
                )
            }
            .unwrap();
            let provider = Arc::new(PluginExecutionProvider::new(spec, cpu.clone()).unwrap());
            let build = || {
                crate::InferenceSession::builder()
                    .model_graph(graph.clone(), Default::default())
                    .device(crate::DevicePreference::Cpu)
                    .execution_provider(provider.clone())
                    .build()
                    .unwrap()
            };
            let mut session = build();
            assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
            // The output-only symbol has no implicit relation to the input.
            let empty = crate::Tensor::from_f32(&[0], &[]).unwrap();
            let err = session.run(&[("past", &empty)]).unwrap_err();
            assert!(err.to_string().contains("unresolved symbol"), "{err}");
            let other = build();
            let program = session
                .resident_program()
                .unwrap()
                .require_owner(&provider)
                .unwrap();
            let resident = program
                .prepare(&[PluginOutputDisposition::Resident])
                .unwrap();
            let readback = program.prepare(&[PluginOutputDisposition::Host]).unwrap();
            let foreign = other
                .resident_program()
                .unwrap()
                .require_owner(&provider)
                .unwrap()
                .prepare(&[PluginOutputDisposition::Resident])
                .unwrap();
            drop((session, other));
            // SAFETY: this test built the fixture and reads its counter only
            // between synchronous invocations.
            let fixture = unsafe { libloading::Library::new(&library) }.unwrap();
            let streams = unsafe {
                fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_device_stream_creations\0")
            }
            .unwrap();
            let seed = 7_f32.to_ne_bytes();
            let first = HashMap::from([(past, 1), (present, 2)]);
            let before = unsafe { streams() };
            assert!(
                resident
                    .run(vec![PluginDeviceInput::Host(&seed)], None)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("requires explicit invocation extents")
            );
            assert!(
                resident
                    .run(
                        vec![PluginDeviceInput::Host(&[])],
                        Some(&HashMap::from([(past, 0)]))
                    )
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("unresolved symbol")
            );
            assert_eq!(unsafe { streams() }, before);
            let empty = resident
                .resolve_resident(Some(&HashMap::from([(past, 0), (present, 1)])))
                .unwrap();
            let stream = resident.open_device_stream().unwrap();
            let seed_port = empty.upload_input(&stream, 0, &[], &mut None).unwrap();
            let mut reclaimed = Some(seed_port.try_into_allocation().ok().unwrap());
            let seed_port = empty.upload_input(&stream, 0, &[], &mut reclaimed).unwrap();
            assert!(reclaimed.is_none());
            let mut loans = vec![stream.allocate(size_of::<f32>()).unwrap()];
            let initial = empty
                .prepare_budgeted_dispatch(
                    &stream,
                    [Ok(&seed_port)],
                    &mut loans,
                    &mut Vec::new(),
                    0,
                )
                .unwrap()
                .run()
                .unwrap()
                .outputs
                .remove(0);
            let mut outputs = resident
                .run(vec![PluginDeviceInput::Resident(&initial)], Some(&first))
                .unwrap();
            let PluginDeviceOutput::Resident(owner) = outputs.remove(0) else {
                panic!("expected resident output")
            };
            let next = HashMap::from([(past, 2), (present, 3)]);
            let before = unsafe { streams() };
            assert!(
                readback
                    .run(vec![PluginDeviceInput::Resident(&owner)], Some(&first))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("distinct completed")
            );
            assert!(
                foreign
                    .run(vec![PluginDeviceInput::Resident(&owner)], Some(&next))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("this exact runtime")
            );
            assert!(
                readback
                    .run(vec![PluginDeviceInput::Host(&seed)], Some(&next))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("Host input 0 needs 8 bytes")
            );
            assert_eq!(
                unsafe { streams() },
                before,
                "invalid bindings must not create an invocation stream"
            );
            let outputs = readback
                .run(vec![PluginDeviceInput::Resident(&owner)], Some(&next))
                .unwrap();
            let expected: Vec<_> = [21_f32, 12., 6.]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect();
            assert!(
                matches!(&outputs[..], [PluginDeviceOutput::Host(bytes)] if *bytes == expected)
            );
        }

        let resident_provider = || {
            PluginExecutionProvider::new(trusted_spec(Some("resident".into())), cpu.clone())
                .map(Arc::new)
                .unwrap()
        };
        let provider = resident_provider();
        let mut resident_graph = graph(1);
        resident_graph.set_opset_import(String::new(), 13);
        let session = crate::InferenceSession::builder()
            .model_graph(resident_graph, Arc::new(nxrt_loader::WeightStore::new()))
            .device(crate::DevicePreference::Cpu)
            .execution_provider(provider.clone())
            .build()
            .unwrap();
        let seed = 7_f32.to_ne_bytes();
        let dispositions = [PluginOutputDisposition::Resident];
        assert!(
            session
                .resident_program()
                .unwrap()
                .require_owner(&resident_provider())
                .err()
                .unwrap()
                .to_string()
                .contains("different provider instance")
        );
        let plan = session
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap()
            .prepare(&dispositions)
            .unwrap();
        let outputs = plan
            .run(vec![PluginDeviceInput::Host(&seed)], None)
            .unwrap();
        let [PluginDeviceOutput::Resident(output)] = outputs.as_slice() else {
            panic!("expected a resident output");
        };
        for _ in 0..2 {
            let next = plan
                .run(vec![PluginDeviceInput::Resident(output)], None)
                .unwrap();
            assert_eq!(next.len(), 1);
        }
        drop((plan, kernel));

        let build_session = |mut graph: Graph, registration: &str| {
            graph.set_opset_import(String::new(), 24);
            let provider = PluginExecutionProvider::new(
                trusted_spec(Some(registration.to_owned())),
                cpu.clone(),
            )
            .unwrap();
            let provider = Arc::new(provider);
            let session = crate::InferenceSession::builder()
                .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
                .device(crate::DevicePreference::Gpu { index: Some(42) })
                .execution_provider(provider.clone())
                .build()?;
            Ok::<_, crate::SessionError>((session, provider))
        };
        let mut mixed = graph(2);
        mixed.set_opset_import(String::new(), 29);
        let weight =
            mixed.create_named_value("staged_weight", DataType::Float32, static_shape([1]));
        mixed.set_initializer(
            weight,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                10_f32.to_ne_bytes().to_vec(),
            ))),
        );
        mixed.node_mut(NodeId(0)).set_op_type("Add");
        mixed.push_input(NodeId(0), Some(weight));
        mixed.node_mut(NodeId(1)).set_op_type("Neg");
        // SAFETY: the fake Device plugin completes all work before readback.
        let staged_spec = unsafe {
            NativePluginSpec::staged_device(
                library.clone(),
                Some("staged".into()),
                "fixture",
                DeviceType::Custom(42),
                Default::default(),
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            )
        }
        .unwrap();
        let staged = Arc::new(PluginExecutionProvider::new(staged_spec, cpu.clone()).unwrap());
        assert!(!staged.requires_exclusive_graph_claim());
        let mut mixed_session = crate::InferenceSession::builder()
            .model_graph(mixed, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_providers(
                crate::ExecutionProviderOrder::new(staged.clone()).then(cpu.clone()),
            )
            .cpu_fallback_provider(cpu.clone())
            .build()
            .unwrap();
        assert_eq!(mixed_session.graph().nodes().len(), 2);
        assert!(mixed_session.graph().nodes().values().any(is_plugin_fused));
        assert!(
            mixed_session
                .graph()
                .nodes()
                .values()
                .any(|node| node.op_type == "Neg")
        );
        let input = crate::Tensor::from_f32(&[2], &[-3., 2.]).unwrap();
        // SAFETY: this test built the fixture above and owns its synchronous
        // session; the counter is read only before and after the invocation.
        let fixture = unsafe { libloading::Library::new(&library) }.unwrap();
        let calls = unsafe {
            fixture.get::<unsafe extern "C" fn() -> usize>(b"fixture_staged_compute_calls\0")
        }
        .unwrap();
        assert_eq!(unsafe { calls() }, 0);
        let output = mixed_session.run(&[("x", &input)]).unwrap();
        assert_eq!(unsafe { calls() }, 1);
        // The fixture uses the weight it read in Compile; native Neg negates both values.
        assert_eq!(output[0].to_vec_f32(), [-7., -12.]);
        let fused = mixed_session
            .graph()
            .nodes()
            .values()
            .find(|node| is_plugin_fused(node))
            .unwrap();
        let replay = plugin_shape_graph(fused).unwrap();
        assert_eq!(replay.inputs().len(), 1);
        assert_eq!(replay.outputs().len(), 1);
        assert_eq!(replay.nodes().len(), 1);
        assert!(replay.nodes().values().any(|node| node.op_type == "Add"));
        let kernel = artifact_kernel(fused, &staged.identity).unwrap();
        assert!(
            kernel
                .prepare_external_device_invocation()
                .err()
                .unwrap()
                .to_string()
                .contains("staged Device partitions")
        );
        assert!(
            kernel
                .prepare_device_invocation(&dispositions)
                .err()
                .unwrap()
                .to_string()
                .contains("staged Device partitions")
        );
        drop(mixed_session);

        // SAFETY: this fixture exports a synchronous writer of three counters.
        // The borrowed symbol cannot outlive the loaded library.
        let builds =
            unsafe { fixture.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }
                .unwrap();
        let stats = || {
            let mut counts = [0; 3];
            unsafe { builds(counts.as_mut_ptr()) };
            counts
        };
        let before = stats();
        let (mut session, provider) = build_session(weighted, "initializer").unwrap();
        let region = &session.heterogeneous_plan().unwrap().partitions[0];
        assert_eq!(region.nodes.len(), 2);
        assert_eq!(region.device, DeviceId::new(DeviceType::Custom(42), 7));
        let program = session
            .resident_program()
            .unwrap()
            .require_owner(&provider)
            .unwrap();
        assert_eq!(program.source().num_nodes(), 2);
        assert_eq!(stats(), before.map(|value| value + 1));
        for error in [
            program
                .prepare(&[PluginOutputDisposition::Resident])
                .err()
                .unwrap()
                .to_string(),
            program.prepare_external("x").err().unwrap().to_string(),
        ] {
            assert!(error.contains("stream-aware plugin"), "{error}");
        }
        let invocation = program.prepare(&[PluginOutputDisposition::Host]).unwrap();
        assert!(invocation.try_open_device_stream().unwrap().is_none());
        assert!(invocation.open_device_stream().is_err());
        assert_eq!(session.device_id(), DeviceId::cpu());
        let x = crate::Tensor::from_f32(&[1], &[5.]).unwrap();
        let y = crate::Tensor::from_f32(&[1], &[2.]).unwrap();
        let outputs = session.run(&[("x", &x), ("y", &y)]).unwrap();
        assert_eq!(outputs[0].device(), DeviceId::cpu());
        assert_eq!(outputs[0].to_vec_f32(), vec![9.]);
        let changed = crate::Tensor::from_f32(&[1], &[6.]).unwrap();
        let outputs = session.run(&[("x", &changed), ("y", &y)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), vec![10.]);
        assert_eq!(stats(), before.map(|value| value + 1));
        drop(invocation);
        drop(session);

        let (session, provider) = build_session(valid.clone(), "whole").unwrap();
        let session = Arc::new(std::sync::Mutex::new(session));
        let plan = {
            let locked = session.lock().unwrap();
            assert!(
                locked
                    .resident_program()
                    .unwrap()
                    .require_owner(&resident_provider())
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("different provider instance")
            );
            let program = locked
                .resident_program()
                .unwrap()
                .require_owner(&provider)
                .unwrap();
            assert!(matches!(program.prepare_external("missing"),
                Err(crate::SessionError::InputNotFound { name }) if name == "missing"));
            program.prepare_external("x").unwrap()
        };
        let payload = Box::new([5.0_f32, 2.0]);
        unsafe {
            plan.run(move |stream| {
                assert_ne!(stream, 0);
                assert!(
                    session.try_lock().is_ok(),
                    "producer must run outside the Session lock"
                );
                Ok(payload.as_ptr() as usize)
            })
        }
        .unwrap();

        let payload = Box::new([5.0_f32, 2.0]);
        let bytes = unsafe { plan.run_to_host(move |_| Ok(payload.as_ptr() as usize)) }.unwrap();
        assert_eq!(
            bytes,
            [6.0_f32.to_ne_bytes(), 2.0_f32.to_ne_bytes()].concat()
        );

        let error = build_session(valid, "partial").err().unwrap().to_string();
        assert!(
            error.contains("did not claim the complete graph"),
            "{error}"
        );

        let fallback: Arc<dyn ExecutionProvider> = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap(),
        );
        let host = Arc::new(
            PluginExecutionProvider::new(
                NativePluginSpec::host(
                    library.clone(),
                    Some("host-add".into()),
                    "fixture",
                    "cpu",
                    Default::default(),
                    crate::plugin_interop::PluginPlacement::AllowCpuFallback,
                )
                .unwrap(),
                fallback.clone(),
            )
            .unwrap(),
        );
        let mut source = Graph::new();
        source.set_opset_import("", 29);
        let [x, bias, sum, y] = ["x", "bias", "sum", "y"]
            .map(|name| source.create_named_value(name, DataType::Float32, static_shape([2])));
        source.set_inputs(vec![x, bias]);
        source.set_outputs(vec![y]);
        source.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(bias)],
            vec![sum],
        ));
        let cpu_node = source.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
        let build = |source| {
            crate::session_build::build_ordered_with_mode(
                source,
                Arc::new(nxrt_loader::WeightStore::new()),
                crate::ExecutionProviderOrder::new(host.clone()),
                false,
                true,
                Some(fallback.clone()),
                None,
                &Default::default(),
            )
            .unwrap()
        };
        let mut plan = build(source.clone());
        let Some(execution) = plan.routing() else {
            panic!("the Host plugin Add and linked CPU Relu should form a complete mixed cover");
        };
        assert_eq!(execution.compiled_host_partition_count(), 2);
        assert!(
            execution
                .placement_report()
                .contains("0 cross-provider transfer(s)")
        );
        let input = crate::Tensor::from_f32(&[2], &[-5., 4.]).unwrap();
        let bias = crate::Tensor::from_f32(&[2], &[3., 2.]).unwrap();
        assert_eq!(
            plan.run(&[("x", &input), ("bias", &bias)]).unwrap()[0].to_vec_f32(),
            [0., 6.],
        );
        drop(plan);

        // The unscoped CPU compiler cannot own RNG state. This is a
        // discovery decline, so the existing mixed leaf path stays available.
        source.node_mut(cpu_node).set_op_type("RandomUniformLike");
        let mut plan = build(source);
        let Some(execution) = plan.routing() else {
            panic!(
                "a declined CPU offer must preserve the admitted Host plugin and CPU leaf split"
            );
        };
        assert_eq!(execution.compiled_host_partition_count(), 1);
        let outputs = plan.run(&[("x", &input), ("bias", &bias)]).unwrap();
        assert_eq!(outputs[0].shape, [2]);
        assert!(
            outputs[0]
                .to_vec_f32()
                .iter()
                .all(|value| (0.0..1.0).contains(value))
        );
    }

    #[test]
    fn model_shape_graph_attribute_without_actual_artifact_is_not_runtime_metadata() {
        let mut graph = Graph::new();
        graph.set_opset_import(PLUGIN_FUSED_DOMAIN, 1);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
        graph.add_input(x);
        graph.add_output(y);
        let mut forged = Node::new(NodeId(0), PLUGIN_FUSED_OP, vec![Some(x)], vec![y]);
        forged.set_domain(PLUGIN_FUSED_DOMAIN);
        forged
            .attributes
            .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
        forged.attributes.insert(
            "native_plugin_shape_graph".into(),
            Attribute::Graph(Box::default()),
        );
        assert!(
            plugin_shape_graph(&forged).is_none(),
            "model Graph attributes cannot select private shape replay metadata"
        );
        assert!(
            nxrt_ep_api::abi::plugin_host_retained_kv_tail_rows(&forged, "x", "y", "x").is_none()
        );
        graph.insert_node(forged);
        let error = nxrt_loader::validate_model_for_native_execution(&graph).unwrap_err();
        assert!(
            matches!(
                error,
                nxrt_loader::LoaderError::UnsupportedControlFlow { .. }
            ),
            "{error}"
        );
    }

    #[test]
    fn semantic_inventory_delegates_cpu_nodes_and_refuses_uncompiled_fused_nodes() {
        let cpu = Arc::new(
            nxrt_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
                nxrt_ep_cpu::CpuMemoryResources::default(),
                nxrt_ep_cpu::CpuBackend::Generic,
            ),
        );
        let provider = PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                PathBuf::from("not-loaded-plugin.dylib"),
                None,
                "unknown",
                "unknown",
                Default::default(),
                crate::plugin_interop::PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu,
        )
        .unwrap();
        let add = Node::new(NodeId(1), "Add", vec![], vec![]);
        assert!(provider.create_node_run_state(&add, 29).unwrap().is_none());
        let mut custom = Node::new(NodeId(2), "UnregisteredStatefulOp", vec![], vec![]);
        custom.set_domain("unknown.test");
        assert!(provider.create_node_run_state(&custom, 1).is_err());
        let mut forged = Node::new(NodeId(3), PLUGIN_FUSED_OP, vec![], vec![]);
        forged.set_domain(PLUGIN_FUSED_DOMAIN);
        forged
            .attributes
            .insert(FUSION_ID_ATTR.into(), Attribute::Int(0));
        assert!(provider.create_node_run_state(&forged, 1).is_err());
    }

    /// The fused operator must live in our domain, not someone else's.
    ///
    /// It is invented here and means "a subgraph some plugin claimed"; it has
    /// no meaning outside this runtime and no specification anyone else wrote.
    /// Putting it in `com.microsoft` — which it was, briefly — asserts a
    /// provenance that does not exist and collides the moment they define an
    /// operator by this name. A reader uses the domain to decide whose
    /// definition applies, so this is a factual claim about the graph.
    #[test]
    fn the_fused_operator_is_in_this_runtimes_own_domain() {
        assert_eq!(PLUGIN_FUSED_DOMAIN, nxrt_ir::RUNTIME_DOMAIN);
        assert_ne!(PLUGIN_FUSED_DOMAIN, "com.microsoft");
        assert_ne!(
            PLUGIN_FUSED_DOMAIN, "",
            "the default ONNX domain belongs to the spec, not to us"
        );
        assert_ne!(PLUGIN_FUSED_DOMAIN, "ai.onnx");
    }

    #[test]
    fn cost_model_declines_tiny_runtime_invariant_claims_by_default() {
        let mut graph = Graph::new();
        let output = graph.create_value(DataType::Float32, static_shape([1]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "AnyRuntimeInvariantOp",
            vec![],
            vec![output],
        ));
        let claim = claim(vec![node], vec![], vec![output]);

        let estimate = PluginFusionCostModel {
            plugin_device: DeviceType::Mlx,
        }
        .estimate(
            &graph,
            &claim.node_ids,
            &claim.input_values,
            &claim.output_values,
        );

        assert!(estimate.constant_foldable);
        assert!(
            estimate.net_score < 0,
            "a one-node runtime-invariant claim should not beat the fixed plugin ABI overhead"
        );
    }

    #[test]
    fn cost_model_accepts_runtime_dependent_single_node_claims_by_default() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1]));
        graph.add_input(input);
        let output = graph.create_value(DataType::Float32, static_shape([1]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "AnyRuntimeDependentOp",
            vec![Some(input)],
            vec![output],
        ));
        let claim = claim(vec![node], vec![input], vec![output]);

        let estimate = PluginFusionCostModel {
            plugin_device: DeviceType::Mlx,
        }
        .estimate(
            &graph,
            &claim.node_ids,
            &claim.input_values,
            &claim.output_values,
        );

        assert!(!estimate.constant_foldable);
        assert!(
            estimate.net_score >= 0,
            "runtime-dependent work carries enough metadata-estimated benefit to fuse by default"
        );
    }

    #[test]
    fn cost_model_excludes_constant_initializers_from_boundary_transfer_penalty() {
        let mut graph = Graph::new();
        let input = graph.create_value(DataType::Float32, static_shape([1, 8]));
        graph.add_input(input);
        // Large constant weight initializer (4 MiB) that stays resident on the
        // plugin device once compiled, not transferred per invocation.
        let weight = graph.create_value(DataType::Float32, static_shape([1024, 1024]));
        graph.set_initializer(
            weight,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1024, 1024],
                vec![0u8; 4 * 1024 * 1024],
            ))),
        );
        let output = graph.create_value(DataType::Float32, static_shape([1, 8]));
        let node = graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(input), Some(weight)],
            vec![output],
        ));
        let claim = claim(vec![node], vec![input, weight], vec![output]);

        let estimate = PluginFusionCostModel {
            plugin_device: DeviceType::Mlx,
        }
        .estimate(
            &graph,
            &claim.node_ids,
            &claim.input_values,
            &claim.output_values,
        );

        assert_eq!(
            estimate.boundary_bytes,
            Some(64),
            "constant initializers must not inflate per-run boundary_bytes"
        );
        assert!(
            estimate.net_score >= 0,
            "weight-bearing static-shape partition must not be rejected by initializer size, got net_score={}",
            estimate.net_score
        );
    }

    fn claim(
        node_ids: Vec<NodeId>,
        input_values: Vec<ValueId>,
        output_values: Vec<ValueId>,
    ) -> SubgraphClaim {
        SubgraphClaim {
            ep_id: EpId(0),
            node_ids,
            input_values,
            output_values,
            meta_def: None,
        }
    }
}

#[cfg(test)]
#[path = "plugin_provider/fallback_tests.rs"]
mod fallback_tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "plugin_provider/configured_matcher_tests.rs"]
mod configured_matcher_tests;
