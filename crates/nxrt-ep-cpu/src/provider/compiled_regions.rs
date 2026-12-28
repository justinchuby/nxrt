//! Compile-only facade for explicitly selected, in-process CPU Host regions.

use super::{CpuExecutionContext, CpuExecutionProvider};
use nxrt_ep_api::{
    EpError, ExecutionProvider, GraphKernelScope, GraphPreparationScope, HostRegionCompiler,
    HostRegionSearch, Kernel, KernelSizedOutput, Result, SourceRegionClaim,
    TensorBodyOutputStorage, TensorBodyRequest, TensorMut, TensorView,
    resources::{ExecutionResources, KernelExecutionContext},
    source_region::SourceRegionView,
};
use nxrt_ir::{
    Graph, Node, NodeId, RUNTIME_DOMAIN, ValueId,
    graph_rewrite::{OptimizerError, PassContext},
};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, Weak};

const COMPILED_REGION: &str = "CompiledCpuRegion";
const WRONG_OWNER: &str = "compiled CPU region no longer uses its original provider context; select that provider or recompile the source region";

#[derive(Clone)]
pub(super) struct CompiledRegion {
    owner: Weak<CpuExecutionContext>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    retained_initializer_names: Vec<String>,
    body: Arc<Mutex<Box<dyn Kernel>>>,
    execution_resources: Option<Arc<ExecutionResources>>,
    output_storage: TensorBodyOutputStorage,
    state_scope: Option<GraphKernelScope>,
}

impl CompiledRegion {
    pub(super) fn has_local_state(&self) -> bool {
        self.state_scope.is_some()
    }

    pub(super) fn check_scope(&self, scope: GraphKernelScope) -> Result<()> {
        if self.state_scope.is_some_and(|expected| expected != scope) {
            return Err(EpError::KernelFailed(
                "compiled CPU region owns mutable state for a different executor scope; build the new session from the original source graph".into(),
            ));
        }
        Ok(())
    }

    fn check_resources(&self, resources: Option<&ExecutionResources>) -> Result<()> {
        match (self.execution_resources.as_deref(), resources) {
            (None, None) => Ok(()),
            (Some(expected), Some(actual)) if std::ptr::eq(expected, actual) => Ok(()),
            _ => Err(EpError::KernelFailed(
                "compiled CPU region no longer uses its original prepared resource envelope; rebuild from the source graph with the current resources".into(),
            )),
        }
    }

    fn body(&self) -> Result<std::sync::MutexGuard<'_, Box<dyn Kernel>>> {
        self.body.lock().map_err(|_| EpError::KernelFailed(
            "compiled CPU region was poisoned by an earlier panic; rebuild the selected region before running it again".into(),
        ))
    }
    fn is_node(node: &Node) -> bool {
        node.domain() == RUNTIME_DOMAIN && node.op_type == COMPILED_REGION
    }

    fn from_node(node: &Node) -> Result<Option<&Self>> {
        if !Self::is_node(node) {
            return Ok(None);
        }
        let artifact = node.runtime_artifact::<CompiledRegion>().ok_or_else(|| {
            EpError::KernelFailed("compiled CPU region has no in-process artifact; select and compile an original source region".into())
        })?;
        if !node
            .inputs()
            .iter()
            .copied()
            .eq(artifact.inputs.iter().copied().map(Some))
            || !node
                .outputs()
                .iter()
                .copied()
                .eq(artifact.outputs.iter().copied().map(Some))
        {
            return Err(EpError::KernelFailed(
                "compiled CPU region no longer uses its original ordered ports; recompile the selected source region".into(),
            ));
        }
        Ok(Some(artifact))
    }

    fn belongs_to(&self, context: &Arc<CpuExecutionContext>) -> bool {
        self.owner.ptr_eq(&Arc::downgrade(context))
    }
}

impl CpuExecutionProvider {
    /// Compile one complete source region as a root Host program. A caller
    /// adopting that program can keep ordinary session bindings and graph
    /// APIs rather than wrapping it as an opaque node in another executor.
    pub fn compile_whole_host_program(
        &self,
        graph: &Graph,
        compiler: &dyn nxrt_ep_api::GraphKernelCompiler,
        context: &PassContext,
        execution_resources: Option<&Arc<ExecutionResources>>,
    ) -> nxrt_ep_api::HostRootBuildResult {
        compiler.compile_complete_host_root(
            graph,
            self.fork_for_native_execution()?,
            context,
            execution_resources,
        )
    }

    pub(super) fn compiled_region<'a>(&self, node: &'a Node) -> Result<Option<&'a CompiledRegion>> {
        let artifact = CompiledRegion::from_node(node)?;
        if artifact.is_some_and(|region| !region.belongs_to(&self.context)) {
            return Err(EpError::KernelFailed(WRONG_OWNER.into()));
        }
        Ok(artifact)
    }

    pub(super) fn discover_compiled_regions(
        &self,
        graph: &Graph,
        retained: &[&[NodeId]],
        output_storage: TensorBodyOutputStorage,
        scope: GraphKernelScope,
    ) -> Result<Vec<SourceRegionClaim>> {
        self.region_compiler()?.claim_host_regions(
            graph,
            self.compiler_leaf()?.as_ref(),
            retained,
            output_storage,
            scope,
            HostRegionSearch::Cover,
        )
    }

    fn region_compiler(&self) -> Result<&dyn nxrt_ep_api::GraphKernelCompiler> {
        if self.expert_target.is_some() {
            return Err(EpError::KernelFailed(
                "compile-only CPU Host regions do not admit routed expert providers; keep explicit expert placement on the ordinary CPU executor".into(),
            ));
        }
        self.graph_compiler
            .as_deref()
            .filter(|_| self.compile_host_regions)
            .ok_or_else(|| EpError::KernelFailed(
                "CPU Host region compilation is not configured; install an in-process graph compiler on the compile-only CPU facade".into(),
            ))
    }

    pub(super) fn prepare_compiled_host_graph(
        &self,
        graph: &mut Graph,
        context: &PassContext,
        execution_resources: Option<&Arc<ExecutionResources>>,
        preparation: GraphPreparationScope,
    ) -> nxrt_ir::graph_rewrite::Result<()> {
        let decline = |reason| OptimizerError::ProviderDeclined {
            provider: self.name().into(),
            reason,
        };
        let failure = |operation, error| OptimizerError::ProviderOperationFailed {
            provider: self.name().into(),
            operation,
            source: Box::new(error),
        };
        if context.requires_serializable_graph() {
            return Err(decline(
                "in-process CPU region artifacts are not serializable; export with a leaf CPU provider"
                    .into(),
            ));
        }
        let scope = preparation.artifacts;
        graph.validate()?;
        let inherited_state = "compiled CPU random regions cannot replace streams in an inherited logical state inventory; use ordinary Native CPU for this child scope";
        if graph
            .nodes()
            .values()
            .any(|node| CompiledRegion::is_node(node) || node.has_runtime_artifact())
        {
            let mut artifacts = Vec::new();
            for node in graph.nodes().values() {
                if let Some(artifact) = CompiledRegion::from_node(node).map_err(|error| {
                    failure(
                        format!("checking compiled Host node #{}", node.id().0),
                        error,
                    )
                })? {
                    artifacts.push(artifact);
                }
            }
            if artifacts.len() != graph.num_nodes() {
                return Err(decline(
                    "the graph mixes source nodes with compiled artifacts; prepare one closed CPU cover from the original source"
                        .into(),
                ));
            }
            if preparation.inherits_node_state
                && artifacts.iter().any(|artifact| artifact.has_local_state())
            {
                return Err(decline(inherited_state.into()));
            }
            let names: HashSet<_> = graph
                .values()
                .values()
                .filter_map(|value| value.name.as_deref())
                .collect();
            for artifact in artifacts {
                if !artifact.belongs_to(&self.context) {
                    return Err(decline(WRONG_OWNER.into()));
                }
                artifact
                    .check_resources(execution_resources.map(Arc::as_ref))
                    .map_err(|error| decline(error.to_string()))?;
                artifact
                    .check_scope(scope)
                    .map_err(|error| decline(error.to_string()))?;
                if let Some(name) = artifact
                    .retained_initializer_names
                    .iter()
                    .find(|name| names.contains(name.as_str()))
                {
                    return Err(decline(format!(
                        "compiled CPU region's private initializer '{name}' was reintroduced to the source graph; rebuild from the original source instead of rebinding a compiled weight",
                    )));
                }
            }
            return Ok(());
        }
        if preparation.inherits_node_state
            && graph
                .nodes()
                .values()
                .any(|node| nxrt_ep_api::random::is_native_only(&node.op_type, node.domain()))
        {
            return Err(decline(inherited_state.into()));
        }
        if graph.nodes().is_empty() {
            return Ok(());
        }
        context.initializer_resolver().ok_or_else(|| {
            decline("no initializer resolver was supplied; prepare the CPU candidate with its original model weights".into())
        })?;
        let cache = nxrt_ir::GraphViewCache::build(graph)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cannot prepare compile-only CPU: {error}; provide a valid source graph"
                ))
            })
            .map_err(|error| failure("reading the source Host graph".into(), error))?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let boundary = SourceRegionView::new(&view);
        let mut covered = HashSet::new();
        let mut selected: Vec<(SourceRegionClaim, TensorBodyOutputStorage)> = Vec::new();
        let mut rejected_cycle = false;
        for storage in [
            TensorBodyOutputStorage::CallerProvided,
            TensorBodyOutputStorage::KernelOwned,
        ] {
            let retained: Vec<_> = selected
                .iter()
                .map(|(offer, _)| offer.node_ids.as_slice())
                .collect();
            let offers = self
                .discover_compiled_regions(graph, &retained, storage, scope)
                .map_err(|error| failure(format!("discovering {storage:?} Host offers"), error))?;
            let occupy = |offer: &SourceRegionClaim, covered: &mut HashSet<NodeId>| {
                if offer.node_ids.iter().any(|id| covered.contains(id)) {
                    return Ok(false);
                }
                if !boundary.exact_source_ports(offer) {
                    return Err(decline(
                        "CPU compiler did not offer exactly the escaping source boundary; supply all and only the region's external inputs and escaping outputs".into(),
                    ));
                }
                covered.extend(offer.node_ids.iter().copied());
                Ok(true)
            };
            let mut batch = Vec::new();
            for (index, offer) in offers.iter().enumerate() {
                if occupy(offer, &mut covered)? {
                    batch.push(index);
                }
            }
            let schedulable = |batch: &[usize]| {
                boundary.source_regions_are_schedulable(
                    retained
                        .iter()
                        .copied()
                        .chain(batch.iter().map(|&index| offers[index].node_ids.as_slice())),
                )
            };
            if !batch.is_empty() && !schedulable(&batch) {
                for index in batch.drain(..) {
                    for id in &offers[index].node_ids {
                        covered.remove(id);
                    }
                }
                for (index, offer) in offers.iter().enumerate() {
                    if !occupy(offer, &mut covered)? {
                        continue;
                    }
                    batch.push(index);
                    // Uncovered nodes already act as singleton vertices.
                    if offer.node_ids.len() > 1 && !schedulable(&batch) {
                        rejected_cycle = true;
                        batch.pop();
                        for id in &offer.node_ids {
                            covered.remove(id);
                        }
                    }
                }
            }
            let mut batch = batch.into_iter().peekable();
            selected.extend(
                offers.into_iter().enumerate().filter_map(|(index, offer)| {
                    batch.next_if_eq(&index).map(|_| (offer, storage))
                }),
            );
            if covered.len() == graph.num_nodes() {
                break;
            }
        }
        if let Some((id, node)) = graph.nodes().iter().find(|(id, _)| !covered.contains(id)) {
            let cycle = if rejected_cycle {
                " after rejecting cyclic CPU offers"
            } else {
                ""
            };
            return Err(decline(format!(
                "source node #{} '{}' ({}) is not covered{cycle}; use explicit mixed placement or a provider that compiles the complete graph",
                id.0, node.name, node.op_type,
            )));
        }
        let mut retained_initializers = HashSet::new();
        let replacements = selected
            .into_iter()
            .map(|(offer, storage)| {
                let (node, retained) = self
                    .compile_host_body(
                        graph,
                        &offer,
                        execution_resources,
                        storage,
                        context,
                        Some(scope),
                    )
                    .map_err(|error| {
                        failure(
                            format!("compiling selected Host nodes {:?}", offer.node_ids),
                            error,
                        )
                    })?;
                retained_initializers.extend(retained);
                Ok((offer.node_ids, node))
            })
            .collect::<nxrt_ir::graph_rewrite::Result<Vec<_>>>()?;
        let mut prepared = graph.clone();
        let outputs = prepared.outputs().iter().copied().collect();
        prepared.replace_node_groups(replacements, &outputs);
        if !retained_initializers.is_empty() {
            let captures: HashSet<_> = prepared
                .captured_inputs_by_node()
                .into_values()
                .flatten()
                .collect();
            for id in retained_initializers {
                if prepared.try_value(id).is_some_and(|value| {
                    value.is_graph_input()
                        || value.is_graph_output()
                        || value.producer().is_some()
                        || !value.consumers().is_empty()
                }) || captures.contains(&id)
                {
                    return Err(decline(format!(
                        "initializer {id:?} retained inside a compiled CPU region is still in use by the outer graph; compile a cover that keeps shared weights as runtime inputs",
                    )));
                }
                prepared.remove_initializer(id);
                prepared.gc_value_if_orphan(id);
            }
        }
        if prepared.opset_import(RUNTIME_DOMAIN).is_none() {
            prepared.set_opset_import(RUNTIME_DOMAIN, 1);
        }
        prepared.validate()?;
        *graph = prepared;
        Ok(())
    }

    fn validate_source_claim(graph: &Graph, claim: &SourceRegionClaim) -> Result<()> {
        let cache = nxrt_ir::GraphViewCache::build(graph).map_err(|error| {
            EpError::KernelFailed(format!(
                "cannot compile the selected CPU region: {error}; provide a valid source graph"
            ))
        })?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let boundary = SourceRegionView::new(&view);
        if !boundary.exact_source_ports(claim)
            || !boundary.source_regions_are_schedulable([claim.node_ids.as_slice()])
        {
            return Err(EpError::KernelFailed(format!(
                "selected CPU region for nodes {:?} is not closed or schedulable; replan with the original CPU offers",
                claim.node_ids,
            )));
        }
        Ok(())
    }

    fn compile_host_body(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
        execution_resources: Option<&Arc<ExecutionResources>>,
        output_storage: TensorBodyOutputStorage,
        context: &PassContext,
        selection: Option<GraphKernelScope>,
    ) -> Result<(Node, Vec<ValueId>)> {
        let compiler = self.region_compiler()?;
        let leaf = self.compiler_leaf()?;
        let initializers = context.initializer_resolver().ok_or_else(|| {
            EpError::KernelFailed(
                "selected CPU Host region requires an initializer resolver; supply its original model weights".into(),
            )
        })?;
        let scope = selection.unwrap_or(GraphKernelScope::Unscoped);
        Self::validate_source_claim(graph, claim)?;
        let has_random = claim.node_ids.iter().copied().any(|id| {
            let node = graph.node(id);
            nxrt_ep_api::random::is_native_only(&node.op_type, node.domain())
        });
        if has_random
            && (!matches!(scope, GraphKernelScope::Executor { .. })
                || output_storage != TensorBodyOutputStorage::KernelOwned)
        {
            return Err(EpError::KernelFailed(
                "stateful CPU regions require a selected executor scope and kernel-owned outputs; select an ordinary Native session for unscoped execution".into(),
            ));
        }
        let request = TensorBodyRequest {
            initializer_resolver: Some(initializers),
            execution_resources,
            output_storage,
            scope,
            graph,
            nodes: &claim.node_ids,
            inputs: &claim.input_values,
            outputs: &claim.output_values,
        };
        let candidates = if selection.is_some() {
            Self::private_initializer_candidates(graph, claim)
        } else {
            Vec::new()
        };
        let retained = if candidates.is_empty() {
            Vec::new()
        } else {
            compiler.retained_host_initializers(&request, leaf.as_ref(), &candidates)?
        };
        let mut retained_set = HashSet::with_capacity(retained.len());
        let mut retained_initializer_names = Vec::with_capacity(retained.len());
        if !retained.is_empty() {
            let candidates: HashSet<_> = candidates.into_iter().collect();
            for &id in &retained {
                if !candidates.contains(&id) || !retained_set.insert(id) {
                    return Err(EpError::KernelFailed(format!(
                        "selected CPU region returned invalid retained initializer {id:?}; retain only distinct private immutable inputs from its original offer",
                    )));
                }
                let name = graph.value(id).name.clone().ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "private CPU initializer {id:?} has no source name; keep anonymous values in the runtime boundary",
                    ))
                })?;
                retained_initializer_names.push(name);
            }
        }
        let runtime_inputs: Vec<_> = claim
            .input_values
            .iter()
            .copied()
            .filter(|id| !retained_set.contains(id))
            .collect();
        let body = compiler.compile_host_region(
            TensorBodyRequest {
                inputs: &runtime_inputs,
                ..request
            },
            leaf,
            context,
        )?;
        let kernel_owned = output_storage == TensorBodyOutputStorage::KernelOwned;
        if body.has_kernel_sized_outputs() != kernel_owned
            || (kernel_owned
                && body.kernel_sized_output_policy()
                    != nxrt_ep_api::KernelSizedOutputPolicy::HostOwned)
            || body.uses_workspace()
        {
            return Err(EpError::KernelFailed(format!(
                "compiled CPU region did not preserve its {output_storage:?} output contract or requests parent workspace; compile the selected storage mode with its own executor workspace"
            )));
        }
        let mut node = Node::new(
            NodeId(0),
            COMPILED_REGION,
            runtime_inputs.iter().copied().map(Some).collect(),
            claim.output_values.clone(),
        );
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.device = Some(self.device_id());
        node.set_required_runtime_artifact(Arc::new(CompiledRegion {
            owner: Arc::downgrade(&self.context),
            inputs: runtime_inputs,
            outputs: claim.output_values.clone(),
            retained_initializer_names,
            body: Arc::new(Mutex::new(body)),
            execution_resources: execution_resources.cloned(),
            output_storage,
            state_scope: has_random.then_some(scope),
        }));
        Ok((node, retained))
    }

    fn private_initializer_candidates(graph: &Graph, claim: &SourceRegionClaim) -> Vec<ValueId> {
        let candidates: Vec<_> = claim
            .input_values
            .iter()
            .copied()
            .filter(|&id| {
                let value = graph.value(id);
                graph.initializers().contains_key(&id)
                    && graph.is_constant_initializer(id)
                    && !value.is_graph_input()
                    && !value.is_graph_output()
                    && value.producer().is_none()
            })
            .collect();
        if candidates.is_empty() {
            return candidates;
        }
        let mut seen_names = HashSet::new();
        let duplicate_names: HashSet<_> = graph
            .values()
            .values()
            .filter_map(|value| value.name.as_deref())
            .filter(|&name| !seen_names.insert(name))
            .collect();
        let members: HashSet<_> = claim.node_ids.iter().copied().collect();
        let outside_captures: HashSet<_> = graph
            .captured_inputs_by_node()
            .into_iter()
            .filter(|(node, _)| !members.contains(node))
            .flat_map(|(_, captures)| captures)
            .collect();
        candidates
            .into_iter()
            .filter(|&id| {
                let value = graph.value(id);
                value
                    .name
                    .as_deref()
                    .is_some_and(|name| !name.is_empty() && !duplicate_names.contains(name))
                    && !outside_captures.contains(&id)
                    && value
                        .consumers()
                        .uses()
                        .iter()
                        .all(|(node, _)| members.contains(node))
            })
            .collect()
    }
}

impl HostRegionCompiler for CpuExecutionProvider {
    fn required_host_work(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
    ) -> Result<Option<Arc<[nxrt_ep_api::KernelStructure]>>> {
        let compiler = self.region_compiler()?;
        let leaf = self.compiler_leaf()?;
        let Some(lowered) = compiler.prepare_required_host_work(
            TensorBodyRequest {
                initializer_resolver: None,
                execution_resources: None,
                output_storage: TensorBodyOutputStorage::CallerProvided,
                scope: GraphKernelScope::Unscoped,
                graph,
                nodes: &claim.node_ids,
                inputs: &claim.input_values,
                outputs: &claim.output_values,
            },
            leaf.as_ref(),
        )?
        else {
            return Ok(None);
        };
        // Do not price only the outer nodes of a program with nested work.
        if lowered.num_nodes() == 0 || !lowered.subgraphs().is_empty() {
            return Ok(None);
        }
        let order = lowered.topological_order().map_err(|error| {
            EpError::KernelFailed(format!(
                "cannot report work for the prepared CPU Host region: {error}; select an acyclic region before pricing it"
            ))
        })?;
        Ok(order
            .into_iter()
            .map(|id| {
                let node = lowered.node(id);
                // CPU scoped passes still run under required-only compilation.
                // These standalone arithmetic bodies cannot trigger scoped
                // fusions; other bodies need a report from after those passes.
                if node.has_runtime_artifact()
                    || !node.is_default_domain()
                    || (!lowered.model_functions.is_empty()
                        && lowered
                            .model_functions
                            .contains_key(&nxrt_ir::ModelFunctionKey::from_node(node)))
                    || !matches!(
                        node.op_type.as_str(),
                        "Add" | "Sub" | "Mul" | "Abs" | "Neg" | "Relu" | "Sqrt"
                    )
                {
                    return None;
                }
                let opset = lowered.effective_opset(node)?;
                leaf.context
                    .registry
                    .lookup(&node.op_type, node.domain(), opset)?
                    .lowered_host_work(&lowered, node)
            })
            .collect::<Option<Vec<_>>>()
            .map(Arc::from))
    }

    fn prepare_native_region(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
        context: &PassContext,
        execution_resources: Option<&Arc<ExecutionResources>>,
    ) -> Result<Option<nxrt_ep_api::PreparedHostRegion>> {
        if context.requires_serializable_graph() || context.initializer_resolver().is_none() {
            return Ok(None);
        }
        Self::validate_source_claim(graph, claim)?;
        let compiler = self.region_compiler()?;
        let leaf = self.compiler_leaf()?;
        // The parent owns only runtime bindings. Close immutable inputs
        // over their original backing inside the selected body.
        let inputs = claim
            .input_values
            .iter()
            .copied()
            .filter(|&id| !graph.is_constant_initializer(id))
            .collect::<Vec<_>>();
        let request = TensorBodyRequest {
            initializer_resolver: context.initializer_resolver(),
            execution_resources,
            output_storage: TensorBodyOutputStorage::CallerProvided,
            scope: GraphKernelScope::Unscoped,
            graph,
            nodes: &claim.node_ids,
            inputs: &inputs,
            outputs: &claim.output_values,
        };
        Ok(compiler
            .prepare_routed_host_region(request, leaf.as_ref())?
            .map(|graph| nxrt_ep_api::PreparedHostRegion { graph, leaf }))
    }

    fn compile_selected_host_region(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
        context: &PassContext,
        execution_resources: Option<&Arc<ExecutionResources>>,
    ) -> Result<Node> {
        if context.requires_serializable_graph() {
            return Err(EpError::KernelFailed(
                "compiled CPU Host regions own in-process artifacts; export the portable source graph instead".into(),
            ));
        }
        self.compile_host_body(
            graph,
            claim,
            execution_resources,
            TensorBodyOutputStorage::CallerProvided,
            context,
            None,
        )
        .map(|(node, _)| node)
    }
}

impl Kernel for CompiledRegion {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.check_resources(context.resources())?;
        self.body()?.execute_in_context(inputs, outputs, context)
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        self.output_storage == TensorBodyOutputStorage::KernelOwned
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested: &[bool],
        context: KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        self.check_resources(context.resources())?;
        self.body()?
            .execute_kernel_sized(inputs, requested, context)
    }
}
