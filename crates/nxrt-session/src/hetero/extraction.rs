//! Extract partition graphs and preserve compiled Host boundary identities.

use super::*;

/// Deterministic per-value name used to bind subgraph ports by name.
pub(super) fn subgraph_value_name(value: ValueId) -> String {
    format!("hetero_v{}", value.0)
}

impl Partition {
    /// Extraction inserts nodes into an empty arena in source member order.
    /// Rewrites can recycle slots. Require the original operation and ordered
    /// SSA results as well as the slot before assigning a portable address.
    pub(super) fn state_source(
        &self,
        source: &Graph,
        local: NodeId,
        graph: &Graph,
    ) -> nxrt_executor::RuntimeResult<NodeId> {
        let mapped = || {
            if self.execution != PartitionExecution::Extracted {
                return None;
            }
            let id = *self.nodes.get(local.0 as usize)?;
            let original = source.try_node(id)?;
            let prepared = graph.try_node(local)?;
            (prepared.op_type == original.op_type
                && prepared.domain() == original.domain()
                && prepared.overload == original.overload
                && original.output_values().next().is_some()
                && prepared.outputs().len() == original.outputs().len()
                && prepared
                    .outputs()
                    .iter()
                    .zip(original.outputs())
                    .all(|(result, value)| match (result, value) {
                        (Some(result), Some(value)) => {
                            graph.value(*result).name.as_deref()
                                == Some(subgraph_value_name(*value).as_str())
                        }
                        (None, None) => true,
                        _ => false,
                    }))
            .then_some(id)
        };
        mapped().ok_or_else(|| nxrt_executor::RuntimeError::UnsupportedExecutionState {
            reason: format!("mutable region node #{} has no proven source operation and ordered results; preserve node provenance during lowering or use explicit state ports", local.0)
        })
    }
}

/// Extract one partition as a standalone runnable subgraph.
///
/// The executor uses compact local IDs. The input and output mappings remain
/// in source port order.
pub(super) struct SubgraphExtraction {
    pub(super) graph: Graph,
    pub(super) leaf: Option<Arc<dyn ExecutionProvider>>,
    pub(super) input_feeds: Vec<(ValueId, String)>,
}

pub(super) fn extract_subgraph(parent: &Graph, partition: &Partition) -> SubgraphExtraction {
    let mut sub = Graph::new();
    sub.ir_version = parent.ir_version;
    sub.set_opset_imports(parent.opset_imports().clone());
    // Model-level choices such as packed activation arithmetic apply to every
    // partition.
    sub.model_metadata_props = parent.model_metadata_props.clone();

    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let get_or_create =
        |sub: &mut Graph, remap: &mut HashMap<ValueId, ValueId>, v: ValueId| -> ValueId {
            if let Some(&child) = remap.get(&v) {
                return child;
            }
            let pv = parent.value(v);
            let child =
                sub.create_named_value(subgraph_value_name(v), pv.dtype(), pv.shape().to_vec());
            if geometry::is_map_input(parent, v) {
                sub.value_mut(child)
                    .set_declared_type(pv.declared_type.clone());
            }
            remap.insert(v, child);
            child
        };

    let mut input_feeds = Vec::new();
    for &v in &partition.inputs {
        let child = get_or_create(&mut sub, &mut remap, v);
        if let Some(weight) = parent.initializers().get(&v) {
            sub.set_initializer(child, weight.clone());
        } else {
            sub.add_input(child);
            input_feeds.push((v, subgraph_value_name(v)));
        }
    }

    for &node_id in &partition.nodes {
        let node = parent.node(node_id);
        let inputs = node
            .inputs()
            .iter()
            .map(|slot| slot.map(|v| get_or_create(&mut sub, &mut remap, v)))
            .collect::<Vec<_>>();
        let outputs = node
            .outputs()
            .iter()
            .map(|slot| slot.map(|v| get_or_create(&mut sub, &mut remap, v)))
            .collect::<Vec<_>>();
        let mut new_node =
            Node::new_with_output_slots(NodeId(0), node.op_type.clone(), inputs, outputs);
        new_node.name = node.name.clone();
        new_node.set_domain(node.domain());
        new_node.overload = node.overload.clone();
        new_node.version = node.version;
        new_node.attributes = node.attributes.clone();
        sub.insert_node(new_node);
    }

    for &v in &partition.outputs {
        let child = get_or_create(&mut sub, &mut remap, v);
        sub.add_output(child);
    }

    SubgraphExtraction {
        graph: sub,
        leaf: None,
        input_feeds,
    }
}

fn host_artifact_graph(
    source: &Graph,
    partition: &Partition,
    claim: &SourceRegionClaim,
    provider: &dyn ExecutionProvider,
    node: Node,
) -> Result<Graph> {
    let mut graph = source
        .isolate_region(&claim.node_ids, &claim.input_values, &claim.output_values)
        .map_err(|error| {
            SessionError::Internal(format!(
                "cannot isolate the selected Host region on '{}': {error}",
                provider.name()
            ))
        })?;
    if !node.has_runtime_artifact()
        || !node
            .inputs()
            .iter()
            .copied()
            .eq(claim.input_values.iter().copied().map(Some))
        || !node
            .outputs()
            .iter()
            .copied()
            .eq(claim.output_values.iter().copied().map(Some))
    {
        return Err(SessionError::Internal(format!(
            "provider '{}' compiled a Host region without its exact ordered ports and runtime artifact; recompile the selected offer unchanged",
            provider.name(),
        )));
    }
    // The Host offer was compiled before there was a child generation.
    // Only leaf factories invoked by the executor can request that scope.
    if provider.executor_kernel_scope(&node) == ExecutorKernelScope::Required {
        return Err(SessionError::Internal(format!(
            "compiled Host region on '{}' requires an executor artifact scope; return an unscoped Host artifact or decline the offer before compilation",
            provider.name(),
        )));
    }
    if graph.opset_import(node.domain()).is_none() {
        let opset = node.local_opset().ok_or_else(|| {
            SessionError::Internal(format!(
                "provider '{}' compiled a Host region in domain '{}' without an opset; set the artifact node's local opset",
                provider.name(), node.domain(),
            ))
        })?;
        graph.set_opset_import(node.domain(), opset);
    }
    let boundary: HashSet<_> = partition.outputs.iter().copied().collect();
    graph.replace_node_groups(vec![(partition.nodes.clone(), node)], &boundary);
    Ok(graph)
}

pub(super) fn preserves_host_ports(
    source: &Graph,
    claim: &SourceRegionClaim,
    graph: &Graph,
) -> bool {
    graph.inputs().iter().copied().eq(claim
        .input_values
        .iter()
        .copied()
        .filter(|&id| !source.is_initializer(id)))
        && graph.outputs() == claim.output_values
        && nxrt_ep_api::NativeHostRegion::changed_tensor_port(source, graph).is_none()
}

pub(super) fn extract_compiled_host_region(
    source: &Graph,
    partition: &Partition,
    claim: &SourceRegionClaim,
    provider: &dyn ExecutionProvider,
    context: &nxrt_ir::graph_rewrite::PassContext,
    execution_resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
) -> Result<SubgraphExtraction> {
    let compiler = provider.host_region_compiler().ok_or_else(|| {
        SessionError::Internal(format!(
            "selected Host region on '{}' lost its compiler; replan with the offering provider",
            provider.name()
        ))
    })?;
    let prepared =
        compiler.compile_selected_host_region(source, claim, context, execution_resources)?;
    let (mut graph, leaf) = match prepared {
        nxrt_ep_api::PreparedHostRegion::Native(nxrt_ep_api::NativeHostRegion { graph, leaf }) => {
            if leaf.device_id() != provider.device_id()
                || !leaf.device_id().is_host_accessible()
                || leaf.synchronous_host_workspace().is_none()
                || leaf.shared_weight_namespace() != provider.shared_weight_namespace()
                || !preserves_host_ports(source, claim, &graph)
            {
                return Err(SessionError::Internal(format!(
                    "provider '{}' changed the selected Host device, weight namespace or ordered boundary. Return a compatible execution leaf and preserve the source ports",
                    provider.name()
                )));
            }
            if !graph.subgraphs().is_empty()
                && (source.subgraphs().is_empty() || claim.node_ids.len() != source.num_nodes())
            {
                return Err(SessionError::Internal(format!(
                    "provider '{}' returned child bodies outside a whole Host offer. Select all original control-flow owners together",
                    provider.name()
                )));
            }
            (*graph, Some(leaf))
        }
        nxrt_ep_api::PreparedHostRegion::Artifact(node) => {
            let mut graph = host_artifact_graph(source, partition, claim, provider, *node)?;
            graph.set_inputs(
                partition
                    .inputs
                    .iter()
                    .copied()
                    .filter(|&id| !source.is_initializer(id))
                    .collect(),
            );
            (graph, None)
        }
    };
    // Children resolve lexical captures by name, including ancestors that
    // are neither inputs nor outputs of the selected graph. Only flat bodies
    // may replace names with generated IDs to avoid lowering collisions.
    if graph.subgraphs().is_empty() {
        for (id, mut value) in graph.values_iter_mut() {
            value.set_name(Some(subgraph_value_name(id)));
        }
    }
    let mut input_feeds = Vec::with_capacity(graph.inputs().len());
    for &id in graph.inputs() {
        let Some(name) = graph
            .value(id)
            .name
            .as_ref()
            .filter(|name| !name.is_empty())
        else {
            return Err(SessionError::Internal(format!(
                "Host region input value#{} has no lexical name. Preserve the source names when lowering control flow",
                id.0
            )));
        };
        input_feeds.push((id, name.clone()));
    }
    Ok(SubgraphExtraction {
        graph,
        leaf,
        input_feeds,
    })
}
