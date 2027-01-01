use super::*;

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

pub(super) struct PluginFusionPass {
    pub(super) cpu: Arc<dyn ExecutionProvider>,
    pub(super) identity: Arc<PluginIdentity>,
    pub(super) function_matcher: Option<PluginFunctionMatcher>,
    pub(super) min_net_score: i64,
    pub(super) ep_context_override: Option<EpContextOverride>,
}

#[derive(Clone, Debug)]
pub(super) struct ClaimCostEstimate {
    pub(super) node_count: usize,
    pub(super) op_arity: usize,
    pub(super) runtime_input_count: usize,
    pub(super) boundary_bytes: Option<u64>,
    pub(super) constant_foldable: bool,
    pub(super) all_boundary_inputs_on_plugin: bool,
    pub(super) fixed_overhead_score: i64,
    pub(super) transfer_penalty_score: i64,
    pub(super) benefit_score: i64,
    pub(super) net_score: i64,
}

impl ClaimCostEstimate {
    pub(super) fn empty() -> Self {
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
pub(super) struct ClaimDecisionAudit {
    pub(super) estimate: ClaimCostEstimate,
    pub(super) reason: String,
}

pub(super) struct PluginFusionCostModel {
    pub(super) plugin_device: DeviceType,
}

impl PluginFusionCostModel {
    pub(super) const NODE_SCORE: i64 = 1_000;
    pub(super) const ARITY_SCORE: i64 = 125;
    pub(super) const RUNTIME_INPUT_SCORE: i64 = 500;
    pub(super) const UNKNOWN_BOUNDARY_SCORE: i64 = 1_500;
    pub(super) const BOUNDARY_KIB_SCORE: i64 = 1;
    pub(super) const FIXED_ABI_OVERHEAD_SCORE: i64 = 1_500;
    pub(super) const NON_HOST_TRANSFER_PENALTY_PER_KIB: i64 = 4;

    pub(super) fn estimate(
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

pub(super) fn model_function_catalog<'a>(graph: &'a Graph, inherited: &'a Graph) -> &'a Graph {
    if graph.model_functions.is_empty() {
        inherited
    } else {
        graph
    }
}

/// Zero means an ordinary node. A local function needs a matching classification
/// for both its original protobuf and the actual executable body.
pub(super) fn verified_model_function(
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

pub(super) fn verify_function_definition(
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

pub(super) fn verified_model_functions(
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

pub(super) fn verified_host_source_members(
    graph: &Graph,
    members: &[NodeId],
    matcher: Option<&PluginFunctionMatcher>,
) -> bool {
    members
        .iter()
        .all(|&id| verified_model_functions(graph, graph, id, matcher))
}

pub(super) fn uncovered_exclusive_nodes<'a>(
    graph: &'a Graph,
    covered: &'a HashSet<NodeId>,
) -> impl Iterator<Item = (NodeId, &'a Node)> + 'a {
    graph.nodes().iter().filter(|(id, node)| {
        !is_plugin_fused(node)
            && !crate::executor::is_container_op(&node.op_type, node.domain())
            && !covered.contains(id)
    })
}

pub(super) fn has_model_function_catalog(graph: &Graph) -> bool {
    !graph.model_functions.is_empty() || graph.subgraphs().values().any(has_model_function_catalog)
}

pub(super) fn changed_plugin_verification(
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

pub(super) fn verified_plugin_projection<'graph>(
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

pub(super) struct PluginFunctionProofs<'a> {
    pub(super) catalog: &'a Graph,
    pub(super) matcher: Option<&'a PluginFunctionMatcher>,
    pub(super) verified:
        std::collections::HashMap<(&'a nxrt_ir::ModelFunctionKey, u64), Option<u8>>,
}

impl<'a> PluginFunctionProofs<'a> {
    pub(super) fn new(catalog: &'a Graph, matcher: Option<&'a PluginFunctionMatcher>) -> Self {
        Self {
            catalog,
            matcher,
            verified: Default::default(),
        }
    }

    pub(super) fn tag_changes(
        &mut self,
        graph: &Graph,
    ) -> Vec<(NodeId, Option<std::num::NonZeroU8>)> {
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

pub(super) fn attach_model_function_specializations(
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
