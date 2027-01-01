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

mod offers;
mod regions;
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

mod provider;
use provider::*;

mod fusion;
use fusion::*;

#[cfg(test)]
pub(crate) mod domain_tests;

#[cfg(test)]
#[path = "plugin_provider/fallback_tests.rs"]
mod fallback_tests;

#[cfg(all(test, target_os = "linux"))]
#[path = "plugin_provider/configured_matcher_tests.rs"]
mod configured_matcher_tests;
