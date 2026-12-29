//! General graph kernels reuse the native executor and its control-flow engine.
//! No provider-local interpreter or foreign pointer owner is introduced here.
use super::*;
use crate::host_graph::SourceHostShapes;
use crate::{NativeGraphKernel, ScopedHostGraph};
use nxrt_ep_api::{
    GraphKernelCompiler, GraphKernelRequest, GraphKernelScope, HostRootOffer, NativeHostRegion,
    SourceRegionClaim, TensorBodyOutputStorage, TensorBodyRequest, abi::OrtGraphView,
    capability::is_optional_op, resources::ExecutionResources,
};
use nxrt_ir::graph_rewrite::PassContext;

/// Compile tensor-boundary native control flow over an explicit immutable source.
/// The source is retained verbatim; unavailable body-local storage is declined,
/// never read through a retained ORT callback pointer or a newly opened mapping.
pub struct NativeGraphCompiler {
    load_limits: nxrt_loader::OnnxLoadLimits,
    weights: Arc<WeightStore>,
    prepared_root_resources: Option<Arc<ExecutionResources>>,
    root_weights: Option<(
        nxrt_ep_api::EpArtifactNamespace,
        Arc<nxrt_ep_api::SharedWeightSessionGuard>,
    )>,
}

enum PreparedGraph {
    Ready {
        graph: Box<Graph>,
        check_owned_shapes: bool,
    },
    Declined(String),
}

#[derive(Clone, Copy)]
struct BodyOutputContract {
    storage: TensorBodyOutputStorage,
    selected_host_region: bool,
    owns_random: bool,
    whole_caller_bound_region: bool,
}

// Only the source may contain calls pending private legalization. Only a
// compiled program may have replaced an output with an initializer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HostBodyStage {
    Source,
    Lowered,
    Folded,
}

struct HostProgramBuild<'a> {
    output: BodyOutputContract,
    label: &'a str,
    resources: Option<&'a Arc<ExecutionResources>>,
    pass_context: Option<&'a PassContext>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TensorProgramPolicy {
    StraightLine,
    PrivateContainers,
    ControlFlow,
    OwnedRandom,
    Root,
}

impl BodyOutputContract {
    const GRAPH_KERNEL: Self = Self {
        storage: TensorBodyOutputStorage::KernelOwned,
        selected_host_region: false,
        owns_random: false,
        whole_caller_bound_region: false,
    };

    fn for_request(request: &TensorBodyRequest<'_>, selected_host_region: bool) -> Self {
        let owns_random = selected_host_region
            && request.output_storage == TensorBodyOutputStorage::KernelOwned
            && matches!(request.scope, GraphKernelScope::Executor { .. })
            && request.nodes.iter().any(|&id| {
                request.graph.try_node(id).is_some_and(|node| {
                    nxrt_ep_api::random::is_native_only(&node.op_type, node.domain())
                })
            });
        Self {
            storage: request.output_storage,
            selected_host_region,
            owns_random,
            whole_caller_bound_region: selected_host_region
                && request.output_storage == TensorBodyOutputStorage::CallerProvided
                && request.scope == GraphKernelScope::Unscoped
                && request.nodes.len() == request.graph.num_nodes(),
        }
    }

    fn requires_scoped_host_proof(self) -> bool {
        self.selected_host_region || self.storage == TensorBodyOutputStorage::CallerProvided
    }

    fn is_selected_owned(self) -> bool {
        self.selected_host_region && self.storage == TensorBodyOutputStorage::KernelOwned
    }

    fn allows_private_bodies(self) -> bool {
        self.is_selected_owned() || self.whole_caller_bound_region
    }
}
impl Default for NativeGraphCompiler {
    fn default() -> Self {
        Self::new(Arc::new(WeightStore::new()), Default::default())
    }
}
impl NativeGraphCompiler {
    pub fn new(weights: Arc<WeightStore>, load_limits: nxrt_loader::OnnxLoadLimits) -> Self {
        Self {
            weights,
            load_limits,
            prepared_root_resources: None,
            root_weights: None,
        }
    }

    /// Pin the session's prepared envelope for a whole Host program. A
    /// shared root must prepare constants in the selected owner's namespace.
    pub fn with_prepared_root_resources(
        mut self,
        resources: Option<Arc<ExecutionResources>>,
        owner: &dyn ExecutionProvider,
        shared_weights: Option<&Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    ) -> Self {
        self.prepared_root_resources = resources;
        self.root_weights =
            shared_weights.map(|guard| (owner.shared_weight_namespace(), guard.clone()));
        self
    }

    fn boundary(graph: &Graph, node: &Node) -> Vec<ValueId> {
        let captures = graph.captured_inputs_by_node();
        let mut values: Vec<_> = node
            .inputs_with_captures(captures.get(&node.id()).into_iter().flatten().copied())
            .into_iter()
            .flatten()
            .collect();
        let mut seen = HashSet::new();
        values.retain(|value| seen.insert(*value));
        values
    }

    fn prepare(
        &self,
        graph: &Graph,
        node: &Node,
        provider: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<PreparedGraph> {
        if !is_control_flow_op(&node.op_type, node.domain()) {
            return Ok(PreparedGraph::Declined(format!(
                "{}::{} is not native control flow",
                node.domain(),
                node.op_type
            )));
        }
        let mut inputs = Self::boundary(graph, node);
        for &value in &inputs {
            if graph.is_constant_initializer(value)
                && graph
                    .initializers()
                    .get(&value)
                    .is_some_and(|weight| self.weights.bytes(weight).is_none())
            {
                return Ok(PreparedGraph::Declined(format!(
                    "immutable initializer {:?} has no retained storage owner; supply the original WeightStore before compiling its control-flow scope",
                    graph.value(value).name
                )));
            }
        }
        // Immutable captures stay with their retained source owner. The
        // tensor-body extractor removes initializer defaults on runtime ports.
        inputs.retain(|&value| !graph.is_constant_initializer(value));
        let outputs: Vec<_> = node.output_values().collect();
        if inputs.iter().chain(&outputs).any(|&value| {
            graph
                .try_value(value)
                .is_some_and(|v| v.tensor_dtype().is_none_or(|dtype| dtype.bit_size() == 0))
        }) {
            return Ok(PreparedGraph::Declined("native graph boundaries require fixed-width tensor metadata; provide known tensor dtypes instead of string or container boundaries".into()));
        }
        let request = TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage: BodyOutputContract::GRAPH_KERNEL.storage,
            scope: GraphKernelScope::Unscoped,
            graph,
            nodes: &[node.id()],
            inputs: &inputs,
            outputs: &outputs,
        };
        self.prepare_tensor_body(&request, provider, BodyOutputContract::GRAPH_KERNEL)
    }

    fn unsupported_reason(
        &self,
        graph: &Graph,
        provider: &dyn ExecutionProvider,
        inherited: &HashMap<String, u64>,
    ) -> Option<String> {
        let mut imports = inherited.clone();
        imports.extend(
            graph
                .opset_imports()
                .iter()
                .map(|(domain, &version)| (domain.clone(), version)),
        );
        if !graph.sparse_initializers().is_empty() {
            return Some("native graph compilation requires a dense initializer source; provide a supported sparse execution path".into());
        }
        for (&value, weight) in graph.initializers() {
            if self.weights.bytes(weight).is_none() {
                return Some(format!(
                    "initializer {:?} ({:?} {:?}) has no bound storage; supply its original WeightStore or a real inline owner",
                    graph.value(value).name,
                    weight.dtype(),
                    weight.dims()
                ));
            }
        }
        for (_, node) in graph.nodes().iter() {
            let opset = graph
                .effective_opset(node)
                .or_else(|| {
                    imports
                        .get(nxrt_ir::normalize_domain(node.domain()))
                        .copied()
                })
                .unwrap_or(0);
            if opset == 0 {
                return Some(format!(
                    "node #{} {}::{} has no effective opset; retain inherited model imports",
                    node.id().0,
                    node.domain(),
                    node.op_type
                ));
            }
            if is_control_flow_op(&node.op_type, node.domain()) {
                if node.op_type == "Scan" && opset < 9 {
                    return Some("Scan-8 uses sequence_lens and batch-axis semantics; use Scan-9 or newer for this native graph compiler".into());
                }
                if node.outputs().iter().any(Option::is_none)
                    || node.output_values().any(|id| {
                        graph
                            .value(id)
                            .tensor_dtype()
                            .is_none_or(|dtype| dtype.bit_size() == 0)
                    })
                {
                    return Some(format!(
                        "{} node #{} requires present fixed-width tensor outputs; preserve its declared output slots and dtypes",
                        node.op_type,
                        node.id().0
                    ));
                }
                let bodies: Vec<_> = graph
                    .subgraphs()
                    .iter()
                    .filter(|((owner, _), _)| *owner == node.id())
                    .collect();
                if bodies.is_empty() {
                    return Some(format!(
                        "{} node #{} has no registered bodies; send its complete owning graph",
                        node.op_type,
                        node.id().0
                    ));
                }
                for ((_, attribute), body) in bodies {
                    if let Some(reason) = self.unsupported_reason(body, provider, &imports) {
                        return Some(format!(
                            "{} node #{} body {attribute}: {reason}",
                            node.op_type,
                            node.id().0
                        ));
                    }
                }
            } else if !is_container_op(&node.op_type, node.domain())
                && let Some(reason) =
                    nxrt_ep_api::capability::node_capability_at_opset(graph, node, opset, provider)
                        .reason()
            {
                return Some(format!(
                    "node #{} {}::{} opset {opset}: {reason}",
                    node.id().0,
                    node.domain(),
                    node.op_type
                ));
            }
        }
        None
    }
}

impl GraphKernelCompiler for NativeGraphCompiler {
    fn claim_graph(
        &self,
        graph: &Graph,
        leaf_provider: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<Vec<NodeId>> {
        if !leaf_provider.device_id().is_host_accessible() {
            return Ok(Vec::new());
        }
        let mut claims = Vec::new();
        for (id, node) in graph.nodes().iter() {
            match self.prepare(graph, node, leaf_provider)? {
                PreparedGraph::Ready { .. } => {
                    claims.push(id);
                }
                PreparedGraph::Declined(_) => {}
            }
        }
        Ok(claims)
    }

    fn offer_host_root(
        &self,
        graph: &Graph,
        leaf: Arc<dyn ExecutionProvider>,
    ) -> nxrt_ep_api::Result<Option<HostRootOffer>> {
        if let Some((namespace, _)) = &self.root_weights
            && *namespace != leaf.shared_weight_namespace()
        {
            tracing::trace!(%namespace, provider = leaf.name(), "declining Host root with a different weight namespace");
            return Ok(None);
        }
        if let Err(errors) = graph.validate() {
            tracing::trace!(
                provider = leaf.name(),
                ?errors,
                "leaving malformed Host source to ordinary preparation"
            );
            return Ok(None);
        }
        // Keep the claim in source coordinates. A function inside an
        // existing control-flow tree is private to the whole program.
        let candidate = if !graph.subgraphs().is_empty()
            && crate::contains_model_function_calls(graph)
        {
            if let Err(reason) = Self::validate_tensor_structure(graph, TensorProgramPolicy::Root) {
                tracing::trace!(provider = leaf.name(), %reason, "declining root Host offer");
                return Ok(None);
            }
            match self.expand_host_calls(graph, leaf.as_ref()) {
                Ok(expanded) => std::borrow::Cow::Owned(expanded),
                Err(reason) => {
                    tracing::trace!(provider = leaf.name(), %reason, "leaving function expansion to ordinary preparation");
                    return Ok(None);
                }
            }
        } else {
            std::borrow::Cow::Borrowed(graph)
        };
        if let Err(reason) = Self::validate_root_host_program(&candidate, leaf.as_ref()) {
            tracing::trace!(provider = leaf.name(), %reason, "declining root Host offer");
            return Ok(None);
        }
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let nodes: Vec<_> = view.nodes().collect();
        let claim = SourceRegionClaim::from_membership(&view, &nodes, |_| true);
        if claim.output_values.is_empty() {
            return Ok(None);
        }
        let Some(private) = self.prepare_host_root(candidate, leaf.as_ref())? else {
            return Ok(None);
        };
        let offer = HostRootOffer {
            claim,
            region: NativeHostRegion {
                graph: Box::new(private),
                leaf,
            },
        };
        if let Some(id) = offer.changed_tensor_port(graph) {
            tracing::trace!(
                provider = offer.region.leaf.name(),
                ?id,
                "declining Host lowering with a changed tensor port"
            );
            return Ok(None);
        }
        Ok(Some(offer))
    }

    fn claim_host_regions(
        &self,
        graph: &Graph,
        leaf_provider: &dyn ExecutionProvider,
        retained: &[&[NodeId]],
        output_storage: TensorBodyOutputStorage,
        scope: GraphKernelScope,
    ) -> nxrt_ep_api::Result<Vec<SourceRegionClaim>> {
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let partition = OrtGraphView::new(&view);
        let allow_random = output_storage == TensorBodyOutputStorage::KernelOwned
            && matches!(scope, GraphKernelScope::Executor { .. });
        let candidates = partition.partition_remaining_nodes(retained, |index| {
            let node = view.node(index);
            allow_random || !nxrt_ep_api::random::is_native_only(&node.op_type, node.domain())
        })?;
        let mut offers = Vec::new();
        let mut fallback = Vec::new();
        let mut mixed_regimes = HashSet::new();
        let is_nested = |id| {
            let node = graph.node(id);
            is_control_flow_op(&node.op_type, node.domain())
        };
        for candidate in candidates {
            let claim = SourceRegionClaim::from(candidate);
            if self.admits_host_region(graph, leaf_provider, &claim, output_storage, scope)? {
                offers.push(claim);
            } else if claim.node_ids.len() > 1 {
                if output_storage == TensorBodyOutputStorage::KernelOwned
                    && claim.node_ids.iter().copied().any(is_nested)
                    && claim.node_ids.iter().copied().any(|id| !is_nested(id))
                {
                    mixed_regimes.extend(claim.node_ids.iter().copied());
                }
                fallback.extend(claim.node_ids);
            }
        }

        let mut retried = HashSet::new();
        if !mixed_regimes.is_empty() {
            // A rejected nested region can contain a valid flat body with
            // private containers. Retry the compatible scopes as whole
            // groups before exposing any of their edges as singleton ports.
            for nested in [false, true] {
                let fixed: Vec<_> = retained
                    .iter()
                    .copied()
                    .chain(offers.iter().map(|offer| offer.node_ids.as_slice()))
                    .collect();
                let candidates = partition.partition_remaining_nodes(&fixed, |index| {
                    let id = view.node_id(index);
                    mixed_regimes.contains(&id) && is_nested(id) == nested
                })?;
                for candidate in candidates {
                    let claim = SourceRegionClaim::from(candidate);
                    let admitted = self.admits_host_region(
                        graph,
                        leaf_provider,
                        &claim,
                        output_storage,
                        scope,
                    )?;
                    if admitted || claim.node_ids.len() == 1 {
                        retried.extend(claim.node_ids.iter().copied());
                    }
                    if admitted {
                        offers.push(claim);
                    }
                }
            }
        }
        for id in fallback.into_iter().filter(|id| !retried.contains(id)) {
            let index = view.node_index(id).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "native Host region grouped an absent source node #{}; supply a valid source graph",
                    id.0
                ))
            })?;
            let singleton =
                SourceRegionClaim::from_membership(&view, &[index], |node| node == index);
            if self.admits_host_region(graph, leaf_provider, &singleton, output_storage, scope)? {
                offers.push(singleton);
            }
        }
        Ok(offers)
    }
    fn compile(
        &self,
        request: GraphKernelRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        shapes: &[Vec<usize>],
        _: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if !leaf_provider.device_id().is_host_accessible() {
            return Err(EpError::KernelFailed("native host graph compilation requires a host-accessible provider; select a host execution context or implement device graph outputs".into()));
        }
        if shapes.len() != request.inputs.len() {
            return Err(EpError::KernelFailed(format!(
                "native graph node #{} has {} input slots but {} shape entries; preserve positional and lexical capture slots",
                request.node.id().0,
                request.inputs.len(),
                shapes.len()
            )));
        }
        let prepared = self.prepare(request.graph, request.node, leaf_provider.as_ref())?;
        self.compile_program(
            prepared,
            request.graph,
            request.inputs,
            leaf_provider,
            HostProgramBuild {
                output: BodyOutputContract::GRAPH_KERNEL,
                label: &format!("native graph node #{}", request.node.id().0),
                resources: request.execution_resources,
                pass_context: None,
            },
        )
    }

    fn compile_tensor_body(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.compile_body(request, leaf_provider, None)
    }

    fn retained_host_initializers(
        &self,
        request: &TensorBodyRequest<'_>,
        leaf_provider: &dyn ExecutionProvider,
        candidates: &[ValueId],
    ) -> nxrt_ep_api::Result<Vec<ValueId>> {
        if candidates.is_empty() || !leaf_provider.device_id().is_host_accessible() {
            return Ok(Vec::new());
        }
        let Some(resolver) = request.initializer_resolver else {
            return Ok(Vec::new());
        };
        let candidates: HashSet<_> = candidates.iter().copied().collect();
        let (retained, runtime): (Vec<_>, Vec<_>) =
            request.inputs.iter().copied().partition(|&id| {
                let Some(weight) = request.graph.initializers().get(&id) else {
                    return false;
                };
                if !candidates.contains(&id)
                    || !request.graph.is_constant_initializer(id)
                    || request.graph.value(id).producer().is_some()
                {
                    return false;
                }
                self.weights
                    .bytes(weight)
                    .zip(resolver.bytes(weight))
                    .is_some_and(|(local, source)| {
                        // Match the fixed Host executor's read-only binding requirements.
                        !local.is_empty()
                            && std::ptr::eq(local, source)
                            && (local.as_ptr() as usize)
                                .is_multiple_of(host_dtype_alignment(weight.dtype()))
                            && nxrt_ir::checked_expected_bytes(weight.dtype(), weight.dims())
                                == Some(local.len())
                    })
            });
        if retained.is_empty() {
            return Ok(retained);
        }
        let private = TensorBodyRequest {
            inputs: &runtime,
            ..*request
        };
        let output = BodyOutputContract::for_request(&private, true);
        match self.prepare_tensor_body(&private, leaf_provider, output)? {
            PreparedGraph::Ready { .. } => Ok(retained),
            PreparedGraph::Declined(reason) => {
                tracing::trace!(provider = leaf_provider.name(), %reason, "keeping source initializers in the Host runtime boundary");
                Ok(Vec::new())
            }
        }
    }

    fn compile_host_region(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        pass_context: &PassContext,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.compile_body(request, leaf_provider, Some(pass_context))
    }

    fn prepare_routed_host_region(
        &self,
        request: TensorBodyRequest<'_>,
        leaf: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<Option<Graph>> {
        if request.scope != GraphKernelScope::Unscoped
            || request.output_storage != TensorBodyOutputStorage::CallerProvided
            || !leaf.can_share_prepared_host_graph()
        {
            return Ok(None);
        }
        let output = BodyOutputContract::for_request(&request, true);
        let PreparedGraph::Ready { graph, .. } =
            self.prepare_tensor_body(&request, leaf, output)?
        else {
            return Ok(None);
        };
        if !super::build::fixed_host_boundary(&graph, leaf)
            || (!graph.subgraphs().is_empty()
                && (!output.whole_caller_bound_region || request.graph.subgraphs().is_empty()))
            || graph
                .nodes()
                .values()
                .any(|node| node.has_runtime_artifact())
        {
            return Ok(None);
        }
        Ok(Some(*graph))
    }

    fn prepare_required_host_work(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<Option<Graph>> {
        if request.scope != GraphKernelScope::Unscoped
            || request.output_storage != TensorBodyOutputStorage::CallerProvided
            || request.execution_resources.is_some()
        {
            return Ok(None);
        }
        let output = BodyOutputContract::for_request(&request, true);
        Ok(
            match self.prepare_tensor_body(&request, leaf_provider, output)? {
                PreparedGraph::Ready { graph, .. } => Some(*graph),
                PreparedGraph::Declined(_) => None,
            },
        )
    }
}

impl NativeGraphCompiler {
    /// Build the selected Host region directly with the session's original
    /// interface. The claim describes node dependencies. Forwarded outputs
    /// and overridable defaults still belong to the model's public ports.
    pub fn compile_host_root(
        &self,
        graph: &Graph,
        offer: HostRootOffer,
        pass_context: &PassContext,
    ) -> Result<Executor> {
        let changed_port = offer.changed_tensor_port(graph);
        let HostRootOffer { claim, region } = offer;
        let NativeHostRegion {
            graph: private,
            leaf,
        } = region;
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        if nxrt_ep_api::source_region::SourceRegionView::new(&view).classify_boundary(&claim)
            != nxrt_ep_api::source_region::SourceBoundary::ExactWhole
        {
            return Err(EpError::KernelFailed(format!(
                "whole Host offer from '{}' does not cover the original graph and its exact source ports. Select one closed region over the full source",
                leaf.name()
            )).into());
        }
        if let Some(resources) = &self.prepared_root_resources {
            resources.validate_provider(leaf.as_ref())?;
        }
        if let Some((namespace, _)) = &self.root_weights
            && *namespace != leaf.shared_weight_namespace()
        {
            return Err(EpError::KernelFailed(format!(
                "selected Host leaf '{}' changed weight namespace {namespace}. Keep the registration that owns the admitted weights", leaf.name()
            )).into());
        }
        if let Some(id) = changed_port {
            return Err(RuntimeError::UnsupportedModel {
                reason: format!(
                    "Host root on '{}' changed tensor port {id:?}. Preserve source IDs, dtype, shape and layout during private lowering",
                    leaf.name()
                ),
            });
        }
        Self::validate_root_ports(graph, &private)?;
        Self::validate_root_host_program(&private, leaf.as_ref())
            .map_err(|reason| RuntimeError::UnsupportedModel { reason })?;
        let mut executor = Executor::build_fixed_host_graph(
            *private,
            self.weights.clone(),
            leaf,
            self.prepared_root_resources.clone(),
            None,
            &self.load_limits,
            FixedHostGraphPolicy {
                pass_context: Some(pass_context),
                shared_weights: self.root_weights.as_ref().map(|(_, guard)| guard.clone()),
                ..Default::default()
            },
        )?;
        Self::root_private_managed_values(&executor.graph).map_err(|reason| {
            EpError::KernelFailed(format!("compiled root Host program: {reason}"))
        })?;
        Self::validate_root_ports(graph, &executor.graph)?;
        executor.adopted_host_program = true;
        Ok(executor)
    }

    pub(super) fn validate_root_ports(source: &Graph, root: &Graph) -> Result<()> {
        for (kind, original, prepared) in [
            ("input", source.inputs(), root.inputs()),
            ("output", source.outputs(), root.outputs()),
        ] {
            let expected = original.iter().map(|&id| source.value(id).name.as_deref());
            let actual = prepared.iter().map(|&id| root.value(id).name.as_deref());
            if original != prepared || !expected.clone().eq(actual.clone()) {
                return Err(RuntimeError::Internal(format!(
                    "compiled Host root changed ordered {kind} ports (expected {original:?} {:?}, got {prepared:?} {:?}). Preserve the model's original named boundary",
                    expected.collect::<Vec<_>>(),
                    actual.collect::<Vec<_>>(),
                )));
            }
        }
        // An overridable default is part of the call interface. Keep the
        // same backing without reading any inline payload or mapped bytes.
        for &id in source.inputs() {
            let unchanged = match (source.initializer(id), root.initializer(id)) {
                (Some(nxrt_ir::WeightRef::Inline(a)), Some(nxrt_ir::WeightRef::Inline(b))) => {
                    Arc::ptr_eq(a, b)
                }
                (a, b) => a == b,
            };
            if !unchanged {
                return Err(RuntimeError::UnsupportedModel {
                    reason: format!(
                        "Host root changed the initializer default for input {:?} ({id:?}). Keep the original backing and allow runtime overrides",
                        source.value(id).name
                    ),
                });
            }
        }
        if !root.preserves_varying_boundary_extents(source) {
            return Err(RuntimeError::Internal(
                "compiled Host root lost declared varying boundary extents. Preserve source port and axis declarations during compilation".into(),
            ));
        }
        Ok(())
    }

    fn compile_body(
        &self,
        request: TensorBodyRequest<'_>,
        leaf_provider: Arc<dyn ExecutionProvider>,
        pass_context: Option<&PassContext>,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if !leaf_provider.device_id().is_host_accessible() {
            return Err(EpError::KernelFailed("native tensor-body compilation requires a host-accessible provider; use a device tensor-body compiler for device execution".into()));
        }
        let output = BodyOutputContract::for_request(&request, pass_context.is_some());
        let prepared = self.prepare_tensor_body(&request, leaf_provider.as_ref(), output)?;
        let boundary: Vec<_> = request.inputs.iter().copied().map(Some).collect();
        self.compile_program(
            prepared,
            request.graph,
            &boundary,
            leaf_provider,
            HostProgramBuild {
                output,
                label: "native tensor body",
                resources: request.execution_resources,
                pass_context,
            },
        )
    }
    fn admits_host_region(
        &self,
        graph: &Graph,
        leaf: &dyn ExecutionProvider,
        claim: &SourceRegionClaim,
        output_storage: TensorBodyOutputStorage,
        scope: GraphKernelScope,
    ) -> nxrt_ep_api::Result<bool> {
        if claim.output_values.is_empty()
            || claim
                .input_values
                .iter()
                .chain(&claim.output_values)
                .any(|&id| {
                    graph
                        .value(id)
                        .tensor_dtype()
                        .is_none_or(|dtype| dtype.bit_size() == 0)
                })
        {
            return Ok(false);
        }
        let request = TensorBodyRequest {
            initializer_resolver: None,
            execution_resources: None,
            output_storage,
            scope,
            graph,
            nodes: &claim.node_ids,
            inputs: &claim.input_values,
            outputs: &claim.output_values,
        };
        let output = BodyOutputContract::for_request(&request, true);
        Ok(matches!(
            self.prepare_tensor_body(&request, leaf, output)?,
            PreparedGraph::Ready { .. }
        ))
    }

    fn validate_root_host_program(
        graph: &Graph,
        leaf: &dyn ExecutionProvider,
    ) -> std::result::Result<(), String> {
        if leaf.synchronous_host_workspace().is_none() {
            return Err(format!(
                "provider '{}' does not certify synchronous Host execution",
                leaf.name()
            ));
        }
        if graph.nodes().is_empty() || graph.outputs().is_empty() {
            return Err("a whole Host program needs source nodes and a public output".into());
        }
        let mut has_computed_output = false;
        for &id in graph.outputs() {
            let value = graph.value(id);
            if value.producer().is_some() {
                has_computed_output = true;
            } else if !value.is_graph_input() && !graph.is_initializer(id) {
                return Err(format!(
                    "root Host output {:?} ({id:?}) has no producer; return a computed value, graph input, or initializer",
                    value.name,
                ));
            }
        }
        if !has_computed_output {
            return Err("a whole Host region needs at least one node-produced output".into());
        }
        let flat_root = graph.subgraphs().is_empty();
        if !flat_root
            && let Some(&id) = graph
                .inputs()
                .iter()
                .chain(graph.outputs())
                .find(|&&id| graph.value(id).tensor_shape().is_none())
        {
            return Err(format!(
                "root Host port {:?} ({id:?}) has no known tensor rank; declare its rank before compiling a whole Host program with nested bodies",
                graph.value(id).name,
            ));
        }
        Self::validate_tensor_program(graph, TensorProgramPolicy::Root)?;
        let managed = Self::root_private_managed_values(graph)?;
        let mut scopes = vec![graph];
        while let Some(scope) = scopes.pop() {
            if let Some((id, value)) = scope.values().iter().find(|(id, value)| {
                !managed.contains(id) && !Self::host_tensor_storage(value, flat_root)
            }) {
                return Err(format!(
                    "root Host value {:?} ({id:?}) has no supported tensor storage ({:?}); give the program typed, byte-addressable values or use ordinary execution",
                    value.name,
                    value.tensor_dtype(),
                ));
            }
            scopes.extend(scope.subgraphs().values());
        }
        Ok(())
    }

    fn prepare_host_root(
        &self,
        graph: std::borrow::Cow<'_, Graph>,
        leaf: &dyn ExecutionProvider,
    ) -> nxrt_ep_api::Result<Option<Graph>> {
        let mut lowered = match leaf.lower_closed_region(&graph) {
            Ok(lowered) => lowered,
            Err(
                error @ (nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                | nxrt_ir::graph_rewrite::OptimizerError::RequiredRewrite { .. }),
            ) => {
                tracing::trace!(provider = leaf.name(), %error, "declining root Host offer");
                return Ok(None);
            }
            Err(error) => {
                return Err(EpError::KernelFailed(format!(
                    "prepare root Host source on '{}': {error}",
                    leaf.name(),
                )));
            }
        };
        if let Some(lowered) = &mut lowered {
            // Conversion can infer a fresh symbol or a branch-local constant.
            // Keep the caller's symbolic axes on computed model outputs before
            // querying capabilities. Never repair a rank or static conflict.
            for &id in graph.outputs() {
                let source = graph.value(id);
                if source.producer().is_some()
                    && let Some(declared) = source.tensor_shape()
                    && let Some(local) = lowered.try_value(id).and_then(|v| v.tensor_shape())
                    && declared.len() == local.len()
                    && declared != local
                    && declared
                        .iter()
                        .zip(local)
                        .all(|(a, b)| !a.is_static() || a == b)
                {
                    lowered.value_mut(id).set_shape(declared.clone());
                }
            }
            let validated = Self::validate_tensor_program(lowered, TensorProgramPolicy::Root)
                .and_then(|()| Self::root_private_managed_values(lowered));
            if let Err(reason) = validated {
                tracing::trace!(provider = leaf.name(), %reason, "declining root Host offer");
                return Ok(None);
            }
        }
        let candidate = lowered.as_ref().unwrap_or(&graph);
        if let Some(reason) = self.unsupported_reason(candidate, leaf, candidate.opset_imports()) {
            tracing::trace!(provider = leaf.name(), %reason, "declining root Host offer");
            return Ok(None);
        }
        Ok(Some(lowered.unwrap_or_else(|| graph.into_owned())))
    }

    fn host_tensor_storage(value: &nxrt_ir::Value, allow_strings: bool) -> bool {
        value.tensor_dtype().is_some_and(|dtype| {
            dtype.byte_size() != 0 || (allow_strings && dtype == DataType::String)
        })
    }

    // The outer program can own If/Loop/Scan. Only straight-line function
    // bodies may expand inside it, under one budget across lexical scopes.
    fn expand_host_calls(
        &self,
        graph: &Graph,
        leaf: &dyn ExecutionProvider,
    ) -> crate::Result<Graph> {
        let mut expanded = graph.clone();
        crate::functions::legalize_straight_line_host_functions(
            &mut expanded,
            leaf,
            &self.load_limits,
            super::executor_owns_node,
        )?;
        Ok(expanded)
    }

    fn prepare_tensor_body(
        &self,
        request: &TensorBodyRequest<'_>,
        leaf: &dyn ExecutionProvider,
        output: BodyOutputContract,
    ) -> nxrt_ep_api::Result<PreparedGraph> {
        if output.is_selected_owned()
            && let Err(reason) = Self::check_managed_ports(
                request.graph,
                request.inputs.iter().chain(request.outputs).copied(),
                false,
            )
        {
            return Ok(PreparedGraph::Declined(reason));
        }
        let mut graph = request.isolate()?;
        if output.requires_scoped_host_proof() {
            if let Err(reason) = Self::validate_scoped_host_body(
                &graph,
                leaf,
                output,
                HostBodyStage::Source,
                "native tensor body",
            ) {
                return Ok(PreparedGraph::Declined(reason.to_string()));
            }
            if crate::contains_model_function_calls(&graph) {
                let expanded = match self.expand_host_calls(&graph, leaf) {
                    Ok(expanded) => expanded,
                    Err(crate::PreparationError::Optimize(
                        nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. },
                    )) => return Ok(PreparedGraph::Declined(reason)),
                    Err(source) => {
                        return Err(EpError::Backend {
                            operation: "expand model-local functions in a private Host region",
                            source: Box::new(source),
                        });
                    }
                };
                if !Self::preserves_source_ports(&graph, &expanded, output) {
                    return Ok(PreparedGraph::Declined(
                        "private function expansion changed the source port order, dtype, shape, or layout"
                            .into(),
                    ));
                }
                if !expanded.subgraphs().is_empty()
                    && let Err(reason) =
                        Self::validate_tensor_program(&expanded, TensorProgramPolicy::ControlFlow)
                {
                    return Ok(PreparedGraph::Declined(reason));
                }
                graph = expanded;
            }
        }
        // Every closed body, including a lone control-flow owner, uses the
        // same private conversion. Discovery stays metadata-only. Folding
        // and packing still require the execution context at compile time.
        let lowered = match leaf.lower_closed_region(&graph) {
            Ok(lowered) => lowered,
            Err(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }) => {
                return Ok(PreparedGraph::Declined(reason));
            }
            Err(error @ nxrt_ir::graph_rewrite::OptimizerError::RequiredRewrite { .. })
                if !output.requires_scoped_host_proof() =>
            {
                return Ok(PreparedGraph::Declined(error.to_string()));
            }
            Err(error) => {
                return Err(EpError::KernelFailed(format!(
                    "prepare native tensor body on '{}': {error}",
                    leaf.name(),
                )));
            }
        };
        if let Some(lowered) = lowered {
            if !Self::preserves_source_ports(&graph, &lowered, output) {
                return Ok(PreparedGraph::Declined(
                    "private lowering changed the source port order, dtype, shape, or layout"
                        .into(),
                ));
            }
            graph = lowered;
        }
        let check_owned_shapes = if output.storage == TensorBodyOutputStorage::KernelOwned {
            match Self::needs_owned_shape_validation(request, &graph) {
                Ok(needed) => needed,
                Err(reason) => return Ok(PreparedGraph::Declined(reason.into())),
            }
        } else {
            false
        };
        if output.requires_scoped_host_proof()
            && let Err(reason) = Self::validate_scoped_host_body(
                &graph,
                leaf,
                output,
                HostBodyStage::Lowered,
                "lowered native tensor body",
            )
        {
            return Ok(PreparedGraph::Declined(reason.to_string()));
        }
        if let Some(reason) = self.unsupported_reason(&graph, leaf, graph.opset_imports()) {
            return Ok(PreparedGraph::Declined(reason));
        }
        Ok(PreparedGraph::Ready {
            graph: Box::new(graph),
            check_owned_shapes,
        })
    }

    fn preserves_source_ports(source: &Graph, lowered: &Graph, output: BodyOutputContract) -> bool {
        let same_port = |id, check_actual_shape| {
            let before = source.value(id);
            lowered.try_value(id).is_some_and(|after| {
                if before.declared_type != after.declared_type
                    || before.tensor_dtype() != after.tensor_dtype()
                    || before.layout != after.layout
                {
                    return false;
                }
                let declared = before.tensor_shape();
                let inferred = after.tensor_shape();
                declared == inferred
                    || (check_actual_shape
                        && declared.zip(inferred).is_some_and(|(declared, inferred)| {
                            declared.len() == inferred.len()
                                && declared
                                    .iter()
                                    .zip(inferred)
                                    .all(|(a, b)| a == b || (!a.is_static() && !b.is_static()))
                        }))
            })
        };
        source.inputs() == lowered.inputs()
            && source.outputs() == lowered.outputs()
            && source.inputs().iter().all(|&id| same_port(id, false))
            && source
                .outputs()
                .iter()
                .all(|&id| same_port(id, output.storage == TensorBodyOutputStorage::KernelOwned))
    }

    fn needs_owned_shape_validation(
        request: &TensorBodyRequest<'_>,
        lowered: &Graph,
    ) -> std::result::Result<bool, &'static str> {
        let needs_actual_shapes = !lowered.subgraphs().is_empty()
            || lowered.nodes().values().any(|node| {
                is_container_op(&node.op_type, node.domain())
                    || nxrt_ep_api::random::is_native_only(&node.op_type, node.domain())
            });
        let input_symbols: HashSet<_> = if needs_actual_shapes {
            request
                .inputs
                .iter()
                .filter_map(|&id| request.graph.value(id).tensor_shape())
                .flatten()
                .filter_map(|dim| match dim {
                    Dim::Symbolic(symbol) => Some(*symbol),
                    Dim::Static(_) => None,
                })
                .collect()
        } else {
            HashSet::new()
        };
        let needs_local_proof: HashSet<_> = request
            .outputs
            .iter()
            .filter_map(|&id| {
                request
                    .graph
                    .value(id)
                    .tensor_shape()
                    .zip(lowered.value(id).tensor_shape())
            })
            .flat_map(|(before, after)| before.iter().zip(after))
            .filter_map(|(&before, &after)| match before {
                Dim::Symbolic(symbol)
                    if before != after
                        || (needs_actual_shapes && !input_symbols.contains(&symbol)) =>
                {
                    Some(symbol)
                }
                _ => None,
            })
            .collect();
        if needs_local_proof.is_empty() {
            return Ok(needs_actual_shapes);
        }
        let ports: HashSet<_> = request
            .inputs
            .iter()
            .chain(request.outputs)
            .copied()
            .collect();
        let shared_outside_ports = request.graph.values().iter().any(|(id, value)| {
            !ports.contains(&id)
                && value.tensor_shape().is_some_and(|shape| {
                    shape
                        .iter()
                        .any(|dim| matches!(dim, Dim::Symbolic(symbol) if needs_local_proof.contains(symbol)))
                })
        });
        let has_unchecked_unification = request.graph.symbol_unifications.iter().any(|(a, b)| {
            a != b && (needs_local_proof.contains(a) || needs_local_proof.contains(b))
        });
        if shared_outside_ports || has_unchecked_unification {
            return Err(
                "kernel-owned output symbols have a source dimension equality outside the checked Host ports; select a region that can validate the original equality",
            );
        }
        Ok(true)
    }

    fn validate_scoped_host_body(
        graph: &Graph,
        provider: &dyn ExecutionProvider,
        output: BodyOutputContract,
        stage: HostBodyStage,
        context: &str,
    ) -> nxrt_ep_api::Result<()> {
        let storage = output.storage;
        let decline = |reason| {
            EpError::KernelFailed(format!(
                "{context} cannot use {storage:?} scoped Host execution: {reason}"
            ))
        };
        if provider.synchronous_host_workspace().is_none() {
            return Err(decline(format!(
                "provider '{}' does not certify synchronous Host execution",
                provider.name()
            )));
        }
        if !output.allows_private_bodies()
            && (!graph.subgraphs().is_empty()
                || graph
                    .nodes()
                    .values()
                    .any(|node| is_control_flow_op(&node.op_type, node.domain())))
        {
            return Err(decline(
                "the compiled body is not a straight-line tensor program".into(),
            ));
        }
        let policy = if output.owns_random {
            if !graph.subgraphs().is_empty() {
                return Err(decline(
                    "executor-local random streams require a straight-line tensor region; separate nested control flow at tensor ports".into(),
                ));
            }
            TensorProgramPolicy::OwnedRandom
        } else if !graph.subgraphs().is_empty() {
            TensorProgramPolicy::ControlFlow
        } else if output.is_selected_owned() {
            TensorProgramPolicy::PrivateContainers
        } else {
            TensorProgramPolicy::StraightLine
        };
        if stage == HostBodyStage::Source {
            Self::validate_tensor_structure(graph, policy)
        } else {
            Self::validate_tensor_program(graph, policy)
        }
        .map_err(&decline)?;
        if output.whole_caller_bound_region
            && policy == TensorProgramPolicy::ControlFlow
            && graph.inputs().iter().any(|&id| {
                graph
                    .value(id)
                    .tensor_shape()
                    .is_none_or(|shape| shape.iter().any(|dim| !dim.is_static()))
            })
        {
            return Err(decline(
                "whole caller-bound Host control flow requires fixed input shapes; specialize the boundary or use kernel-owned Host outputs".into(),
            ));
        }
        if policy == TensorProgramPolicy::PrivateContainers {
            Self::check_managed_ports(
                graph,
                graph.inputs().iter().chain(graph.outputs()).copied(),
                true,
            )
            .map_err(&decline)?;
        }
        if storage == TensorBodyOutputStorage::KernelOwned {
            if graph.outputs().iter().any(|&id| {
                graph
                    .value(id)
                    .tensor_dtype()
                    .is_none_or(|dtype| dtype.byte_size() == 0)
            }) {
                return Err(decline(
                    "kernel-owned Host outputs must be byte-addressable".into(),
                ));
            }
            return Ok(());
        }
        for &id in graph.outputs() {
            let value = graph.value(id);
            if value.producer().is_none()
                && !(stage == HostBodyStage::Folded && graph.is_constant_initializer(id))
            {
                return Err(decline(format!(
                    "output value#{} has no producing node in the compiled body",
                    id.0,
                )));
            }
            let Some(shape) = value
                .tensor_shape()
                .and_then(|shape| nxrt_ir::as_static_shape(shape))
            else {
                return Err(decline(format!(
                    "output value#{} has no fixed Host shape",
                    id.0
                )));
            };
            if value
                .tensor_dtype()
                .and_then(|dtype| nxrt_ir::checked_expected_bytes(dtype, &shape))
                .is_none_or(|bytes| bytes == 0 || bytes > isize::MAX as usize)
            {
                return Err(decline(format!(
                    "output value#{} needs nonempty, addressable fixed-width storage",
                    id.0,
                )));
            }
        }
        Ok(())
    }

    pub(super) fn validate_tensor_program(
        graph: &Graph,
        policy: TensorProgramPolicy,
    ) -> std::result::Result<(), String> {
        if matches!(
            policy,
            TensorProgramPolicy::ControlFlow | TensorProgramPolicy::Root
        ) && crate::contains_model_function_calls(graph)
        {
            return Err(
                "nested Host regions require visible tensor operators; expand model-local calls before selecting the region".into(),
            );
        }
        Self::validate_tensor_structure(graph, policy)
    }

    fn validate_tensor_structure(
        graph: &Graph,
        policy: TensorProgramPolicy,
    ) -> std::result::Result<(), String> {
        let nested_contract = matches!(
            policy,
            TensorProgramPolicy::ControlFlow | TensorProgramPolicy::Root
        );
        let flat_string_root = policy == TensorProgramPolicy::Root && graph.subgraphs().is_empty();
        let private_containers =
            policy == TensorProgramPolicy::PrivateContainers || flat_string_root;
        let has_private_containers = private_containers
            && graph
                .nodes()
                .values()
                .any(|node| is_container_op(&node.op_type, node.domain()));
        let mut scopes = vec![graph];
        while let Some(scope) = scopes.pop() {
            if nested_contract
                && scope
                    .inputs()
                    .iter()
                    .chain(scope.outputs())
                    .any(|&id| !Self::host_tensor_storage(scope.value(id), flat_string_root))
            {
                return Err(
                    "nested Host regions require byte-addressable tensor ports in every body"
                        .into(),
                );
            }
            if nested_contract {
                for (owner, captures) in scope.captured_inputs_by_node() {
                    for id in captures {
                        let value = scope.value(id);
                        if value
                            .tensor_dtype()
                            .is_none_or(|dtype| dtype.byte_size() == 0)
                        {
                            return Err(format!(
                                "node #{} captures {:?} ({id:?}) with dtype {:?}; bind a byte-addressable tensor for the child input",
                                owner.0,
                                value.name,
                                value.tensor_dtype(),
                            ));
                        }
                    }
                }
            }
            for node in scope.nodes().values() {
                let private_tensor_container = private_containers
                    && node.is_default_domain()
                    && (is_sequence_op(&node.op_type, node.domain())
                        || is_optional_op(&node.op_type, node.domain()));
                if node.has_runtime_artifact()
                    || (is_container_op(&node.op_type, node.domain()) && !private_tensor_container)
                    || (((nested_contract && !flat_string_root) || has_private_containers)
                        && nxrt_ep_api::capability::uses_managed_strings(scope, node))
                {
                    return Err(format!(
                        "node #{} '{}::{}' is not a plain tensor operation",
                        node.id().0,
                        node.domain(),
                        node.op_type,
                    ));
                }
                if private_tensor_container {
                    sequence_ops::validate_sequence_signature(node)
                        .map_err(|error| error.to_string())?;
                    if Self::uses_string_containers(scope, node) {
                        return Err(format!(
                            "node #{} '{}' has string tensor elements; use fixed-width tensor containers inside the Host region",
                            node.id().0,
                            node.op_type,
                        ));
                    }
                }
                if !matches!(
                    policy,
                    TensorProgramPolicy::OwnedRandom | TensorProgramPolicy::Root
                ) && nxrt_ep_api::random::is_native_only(&node.op_type, node.domain())
                {
                    return Err(format!(
                        "node #{} '{}' has a stateful random stream; use a session path that owns its run state",
                        node.id().0,
                        node.op_type,
                    ));
                }
            }
            for ((owner, attribute), body) in scope.subgraphs() {
                let node = scope.node(*owner);
                if !is_control_flow_op(&node.op_type, node.domain()) {
                    return Err(format!(
                        "node #{} '{}::{}' owns graph attribute {attribute} outside the native control-flow contract",
                        owner.0,
                        node.domain(),
                        node.op_type,
                    ));
                }
                scopes.push(body);
            }
        }
        Ok(())
    }

    fn uses_string_containers(graph: &Graph, node: &Node) -> bool {
        use nxrt_ir::onnx::{TypeProto, type_proto::Value};

        fn has_string_type(mut ty: &TypeProto) -> bool {
            loop {
                let element = match &ty.value {
                    Some(Value::TensorType(t)) => return t.elem_type == DataType::String.to_onnx(),
                    Some(Value::OptionalType(t)) => t.elem_type.as_deref(),
                    Some(Value::SequenceType(t)) => t.elem_type.as_deref(),
                    _ => return false,
                };
                let Some(element) = element else {
                    return false;
                };
                ty = element;
            }
        }

        (node.op_type == "SequenceEmpty"
            && node.attr("dtype").and_then(Attribute::as_int)
                == Some(i64::from(DataType::String.to_onnx())))
            || matches!(node.attr("type"), Some(Attribute::TypeProto(ty)) if has_string_type(ty))
            || node.input_values().chain(node.output_values()).any(|id| {
                graph
                    .value(id)
                    .declared_type
                    .as_ref()
                    .is_some_and(has_string_type)
            })
    }

    fn check_managed_ports(
        graph: &Graph,
        ports: impl Iterator<Item = ValueId> + Clone,
        validate_internal_optionals: bool,
    ) -> std::result::Result<(), String> {
        let possible_managed_port = ports.clone().any(|id| {
            graph
                .try_value(id)
                .and_then(|value| value.producer())
                .and_then(|producer| graph.try_node(producer))
                .is_some_and(|node| is_container_op(&node.op_type, node.domain()))
        });
        if !possible_managed_port
            && !(validate_internal_optionals
                && graph
                    .nodes()
                    .values()
                    .any(|node| is_optional_op(&node.op_type, node.domain())))
        {
            return Ok(());
        }
        let managed = Self::classify_host_managed_values(graph)?;
        Self::validate_host_tensor_ports(graph, ports, &managed)
    }

    fn root_private_managed_values(graph: &Graph) -> std::result::Result<HashSet<ValueId>, String> {
        if !graph.subgraphs().is_empty()
            || !graph
                .nodes()
                .values()
                .any(|node| is_container_op(&node.op_type, node.domain()))
        {
            return Ok(HashSet::new());
        }
        let managed = Self::classify_host_managed_values(graph)?;
        Self::validate_host_tensor_ports(
            graph,
            graph.inputs().iter().chain(graph.outputs()).copied(),
            &managed,
        )?;
        Ok(managed)
    }

    fn classify_host_managed_values(
        graph: &Graph,
    ) -> std::result::Result<HashSet<ValueId>, String> {
        let order = graph
            .topological_order()
            .map_err(|error| error.to_string())?;
        let mut sequences = Executor::classify_special_values(graph, &order)
            .map_err(|error| error.to_string())?
            .sequences;
        let optionals = optional_ops::classify_optional_values(graph, &order, &mut sequences)
            .map_err(|error| error.to_string())?;
        sequences.extend(optionals.into_keys());
        Ok(sequences)
    }

    fn validate_host_tensor_ports(
        graph: &Graph,
        ports: impl Iterator<Item = ValueId>,
        managed: &HashSet<ValueId>,
    ) -> std::result::Result<(), String> {
        for id in ports {
            if managed.contains(&id) {
                return Err(format!(
                    "managed value {id:?} ({:?}) crosses the Host tensor boundary; keep its producer and consumers inside one region",
                    graph.value(id).name,
                ));
            }
        }
        Ok(())
    }

    fn compile_program(
        &self,
        prepared: PreparedGraph,
        source: &Graph,
        input_boundary: &[Option<ValueId>],
        leaf_provider: Arc<dyn ExecutionProvider>,
        build: HostProgramBuild<'_>,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        let HostProgramBuild {
            output,
            label: context,
            resources: execution_resources,
            pass_context,
        } = build;
        let (mut graph, check_owned_shapes) = match prepared {
            PreparedGraph::Ready {
                graph,
                check_owned_shapes,
            } => (*graph, check_owned_shapes),
            PreparedGraph::Declined(reason) => {
                return Err(EpError::KernelFailed(format!(
                    "compile {context}: {reason}"
                )));
            }
        };
        let source_shapes = check_owned_shapes
            .then(|| SourceHostShapes::new(source, graph.inputs(), graph.outputs()));
        if output.requires_scoped_host_proof()
            && let Some(expected) = execution_resources
            && !Arc::ptr_eq(
                &expected.bind_initializer_sources(self.weights.retained_external_mappings())?,
                expected,
            )
        {
            return Err(EpError::KernelFailed(format!(
                "{context} needs additional initializer sources outside its caller's resource envelope; bind the source mappings before compiling scoped Host regions",
            )));
        }
        let admitted_control_flow = !graph.subgraphs().is_empty();
        let input_ids = graph.inputs().to_vec();
        let output_ids = graph.outputs().to_vec();
        let mut inputs = Vec::with_capacity(input_ids.len());
        for &value in &input_ids {
            let slot = input_boundary.iter().position(|&input| input == Some(value)).ok_or_else(|| EpError::KernelFailed(format!("{context} has no ABI slot for capture {:?} (value#{}); send the complete graph and lexical input boundary", graph.value(value).name, value.0)))?;
            let name = if let Some(name) = graph
                .value(value)
                .name
                .clone()
                .filter(|name| !name.is_empty())
            {
                name
            } else {
                let mut name = format!("__nxrt_input_{}", value.0);
                while graph
                    .values()
                    .iter()
                    .any(|(_, value)| value.name.as_deref() == Some(&name))
                {
                    name.push('_');
                }
                graph.value_mut(value).set_name(Some(name.clone()));
                name
            };
            inputs.push((name, slot));
        }
        let executor = Executor::build_fixed_host_graph(
            graph,
            self.weights.clone(),
            leaf_provider,
            execution_resources.cloned(),
            None,
            &self.load_limits,
            FixedHostGraphPolicy {
                pass_context,
                tensor_only_children: output.allows_private_bodies(),
                shared_weights: None,
            },
        )
        .map_err(|error| EpError::KernelFailed(format!("compile {context}: {error}")))?;
        if executor.execution_provider_fallback_report().is_some() {
            return Err(EpError::KernelFailed("native graph compilation changed execution providers; decline this claim instead of switching resource contexts".into()));
        }
        if input_ids != executor.graph.inputs() || output_ids != executor.graph.outputs() {
            return Err(EpError::KernelFailed(format!(
                "{context} optimization changed the ordered ports; keep the original region boundary"
            )));
        }
        if output.allows_private_bodies()
            && !admitted_control_flow
            && !executor.graph.subgraphs().is_empty()
        {
            return Err(EpError::KernelFailed(format!(
                "{context} optimization introduced control flow outside the admitted tensor scope; select a source region with explicit tensor bodies"
            )));
        }
        if output.requires_scoped_host_proof() {
            Self::validate_scoped_host_body(
                &executor.graph,
                executor.ep.as_ref(),
                output,
                if pass_context.is_some_and(|context| !context.required_only()) {
                    HostBodyStage::Folded
                } else {
                    HostBodyStage::Lowered
                },
                context,
            )?;
        }
        // The child's initializer catalog is derived without changing the
        // caller's prepared envelope, which remains the invocation contract.
        let kernel = NativeGraphKernel::new(
            executor,
            execution_resources.cloned(),
            inputs,
            input_boundary.len(),
            output_ids.len(),
            output.storage,
        )?;
        Ok(Box::new(match source_shapes {
            Some(shapes) => kernel.with_source_shapes(shapes)?,
            None => kernel,
        }))
    }
}

impl ScopedHostGraph for Executor {
    fn execute_host_graph(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> nxrt_ep_api::Result<Vec<Tensor>> {
        self.run_scoped_host_inputs(inputs)
            .map_err(|error| EpError::KernelFailed(format!("execute native graph: {error}")))
    }

    fn execute_host_graph_into(
        &mut self,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        outputs: &mut [TensorMut<'_>],
    ) -> nxrt_ep_api::Result<()> {
        self.run_scoped_host_into(inputs, outputs)
            .map_err(|error| EpError::KernelFailed(format!("execute native graph: {error}")))
    }
}

impl Executor {
    /// Validate the actual leaf after optimization and static materialization.
    /// The parent owns the envelope and the buffers at every boundary.
    #[doc(hidden)]
    pub fn validate_routed_host_program(
        &self,
        resources: Option<&Arc<ExecutionResources>>,
    ) -> nxrt_ep_api::Result<()> {
        if !match (self.execution_resources.as_ref(), resources) {
            (None, None) => true,
            (Some(actual), Some(expected)) => Arc::ptr_eq(actual, expected),
            _ => false,
        } {
            return Err(EpError::KernelFailed(
                "compiled Native region changed the prepared resources. Preserve the original envelope for the entire Host program".into(),
            ));
        }
        NativeGraphCompiler::validate_scoped_host_body(
            &self.graph,
            self.ep.as_ref(),
            BodyOutputContract {
                storage: TensorBodyOutputStorage::CallerProvided,
                selected_host_region: true,
                owns_random: false,
                whole_caller_bound_region: !self.graph.subgraphs().is_empty(),
            },
            HostBodyStage::Folded,
            "routed Host region",
        )
    }

    #[doc(hidden)]
    pub fn adopted_native_host_program(&self) -> bool {
        self.adopted_host_program
    }
}
