use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use nxrt_ep_api::{EpId, ExecutionProvider, KernelMatch};
use nxrt_ir::{Graph, ModelFunction, ModelFunctionKey, Node, NodeId, ValueId, WeightRef};
use nxrt_loader::{OnnxLoadLimits, function_inline::IrFunctionExpansionBudget};

use crate::{PreparationError, Result, UnsupportedOperator};

/// One caller-supplied provider participating in node coverage and legalization.
///
/// The order of a `&[ProviderPlacement]` is the priority order: the first entry
/// that supports a node wins that node.
#[derive(Clone)]
pub struct ProviderPlacement {
    /// Runtime-local identity, used to key partitions and the execution map.
    pub ep: EpId,
    /// Provider used both as the capability oracle (planning) and to execute
    /// the partitions assigned to it.
    pub provider: Arc<dyn ExecutionProvider>,
}

pub use nxrt_ep_api::capability::{
    MANAGED_STRING_DEVICE_DECLINE, node_capability, node_capability_at_opset, uses_managed_strings,
};

/// Assign every node to the highest-priority provider that supports it.
///
/// Returns an error naming the first node no provider can run, so placement
/// fails before any execution.
pub fn assign_nodes(
    graph: &Graph,
    providers: &[ProviderPlacement],
    executor_owns_node: fn(&Node) -> bool,
) -> Result<HashMap<NodeId, EpId>> {
    let mut placement = HashMap::new();
    for (node_id, node) in graph.nodes().iter() {
        if let [provider] = providers
            && executor_owns_node(node)
        {
            placement.insert(node_id, provider.ep);
            continue;
        }
        let mut declines = Vec::new();
        let chosen = providers.iter().find(|slot| {
            match node_capability(graph, node, slot.provider.as_ref()) {
                KernelMatch::Supported { .. } => true,
                KernelMatch::Unsupported { reason } => {
                    declines.push((slot.provider.name(), reason));
                    false
                }
            }
        });
        match chosen {
            Some(slot) => {
                placement.insert(node_id, slot.ep);
            }
            None => {
                let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
                let providers = declines
                    .iter()
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>()
                    .join(", ");
                let reason = declines
                    .iter()
                    .map(|(name, reason)| format!("{name}: {reason}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(
                    UnsupportedOperator::new(node, node_id, opset, providers, reason).into(),
                );
            }
        }
    }
    Ok(placement)
}

fn model_function_key(node: &Node) -> ModelFunctionKey {
    ModelFunctionKey::from_node(node)
}

fn lexical_function_catalog<'a>(graph: &'a Graph, inherited: &'a Graph) -> &'a Graph {
    if graph.model_functions.is_empty() {
        inherited
    } else {
        graph
    }
}

fn function_legalization_bound(graph: &Graph) -> usize {
    fn bound(graph: &Graph, inherited: &Graph) -> usize {
        let catalog_graph = lexical_function_catalog(graph, inherited);
        let catalog = &catalog_graph.model_functions;
        // Count declarations once at their owner, and calls against the
        // catalog visible to the lexical body, including nested graphs.
        let calls = if catalog.is_empty() {
            0
        } else {
            graph
                .nodes()
                .values()
                .filter(|node| catalog.contains_key(&model_function_key(node)))
                .count()
        };
        calls
            + graph.model_functions.len()
            + graph
                .subgraphs()
                .values()
                .chain(
                    graph
                        .model_functions
                        .values()
                        .map(|function| &function.body),
                )
                .map(|body| bound(body, catalog_graph))
                .sum::<usize>()
    }
    bound(graph, graph)
}

/// Runtime markers still need their provider's missing-artifact diagnostics
/// even when the source carries no in-process artifact.
pub fn uses_runtime_leaf_compatibility(node: &Node) -> bool {
    node.has_runtime_artifact()
        || node.domain() == nxrt_ir::RUNTIME_DOMAIN
        || nxrt_loader::is_ep_context_op(&node.op_type, node.domain())
}

fn declined_function_calls(
    graph: &Graph,
    providers: &[&dyn ExecutionProvider],
    executor_owns_node: fn(&Node) -> bool,
    for_placement: bool,
) -> Vec<NodeId> {
    if graph.model_functions.is_empty() {
        return Vec::new();
    }
    graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            if (providers.len() == 1 && executor_owns_node(node))
                || !graph
                    .model_functions
                    .contains_key(&model_function_key(node))
            {
                return None;
            }
            (!providers.iter().any(|&provider| {
                (!for_placement
                    || !provider.requires_closed_source_regions()
                    || uses_runtime_leaf_compatibility(node))
                    && node_capability(graph, node, provider).is_supported()
            }))
            .then_some(id)
        })
        .collect()
}

fn value_by_name(graph: &Graph, name: &str) -> Option<ValueId> {
    graph
        .values()
        .iter()
        .find_map(|(vid, value)| (value.name.as_deref() == Some(name)).then_some(vid))
}

fn create_remapped_value(
    parent: &mut Graph,
    body: &Graph,
    value: ValueId,
    name: String,
) -> ValueId {
    let metadata = body.value(value);
    let new_value = parent.create_named_value(name, metadata.dtype(), metadata.shape().to_vec());
    if !body.value_type_is_known(value) {
        parent.mark_value_type_unknown(new_value);
    }
    if !body.value_shape_is_known(value) {
        parent.mark_value_shape_unknown(new_value);
    }
    if let Some(weight) = body.initializers().get(&value) {
        parent.set_initializer(new_value, weight.clone());
    }
    new_value
}

fn rename_function_captures(graph: &mut Graph, names: &HashMap<String, String>) {
    let local_inputs: HashSet<_> = graph.inputs().iter().copied().collect();
    let initializer_values: HashSet<_> = graph.initializers().keys().copied().collect();
    let value_ids: Vec<_> = graph.values().keys().collect();
    for value_id in value_ids {
        let mut value = graph.value_mut(value_id);
        if value.producer().is_none()
            && !local_inputs.contains(&value_id)
            && !initializer_values.contains(&value_id)
            && let Some(name) = value.name_mut().as_mut()
            && let Some(replacement) = names.get(name)
        {
            *name = replacement.clone();
        }
    }
    let node_ids: Vec<_> = graph.nodes().keys().collect();
    for node_id in node_ids {
        for attribute in graph.node_mut(node_id).attributes_mut().values_mut() {
            match attribute {
                nxrt_ir::Attribute::Graph(nested) => {
                    rename_function_captures(nested.as_mut(), names);
                }
                nxrt_ir::Attribute::Graphs(nested) => {
                    for graph in nested.iter_mut() {
                        rename_function_captures(graph, names);
                    }
                }
                _ => {}
            }
        }
    }
}

fn register_node_subgraphs(graph: &mut Graph, node_id: NodeId) {
    let attributes: Vec<_> = graph
        .node(node_id)
        .attributes
        .iter()
        .map(|(name, attribute)| (name.clone(), attribute.clone()))
        .collect();
    for (name, attribute) in attributes {
        match attribute {
            nxrt_ir::Attribute::Graph(nested) => {
                graph.set_subgraph(node_id, name, *nested);
            }
            nxrt_ir::Attribute::Graphs(nested) => {
                for (index, graph_body) in nested.into_iter().enumerate() {
                    graph.set_subgraph(
                        node_id,
                        nxrt_ir::GraphAttribute::element(name.clone(), index),
                        graph_body,
                    );
                }
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
enum FunctionBodyScope<'a> {
    WithSubgraphs,
    Placement,
    StraightLineHost(&'a str),
    BudgetOnly(&'a HashSet<NodeId>),
}

fn inline_model_function_node(
    graph: &mut Graph,
    node_id: NodeId,
    budget: &mut IrFunctionExpansionBudget<'_>,
    depth: usize,
    expansion_depths: &mut HashMap<NodeId, usize>,
    scope: FunctionBodyScope<'_>,
) -> Result<()> {
    budget.node(graph.node(node_id), depth)?;
    let call = graph.node(node_id).clone();
    let key = model_function_key(&call);
    let function: &ModelFunction = graph.model_functions.get(&key).ok_or_else(|| {
        PreparationError::Internal(format!(
            "node {}::{} overload {:?} (node #{}) is not a model-local function",
            call.domain(),
            call.op_type,
            call.overload,
            node_id.0
        ))
    })?;
    nxrt_loader::function_inline::validate_function_call_arity(
        &function.declaration,
        call.inputs().len(),
        call.outputs().len(),
        || format!("{}::{} (node #{})", call.domain(), call.op_type, node_id.0),
    )?;
    if let FunctionBodyScope::StraightLineHost(provider) = scope
        && (!function.body.subgraphs().is_empty()
            || function.body.nodes().values().any(|node| {
                nxrt_ep_api::capability::is_control_flow_op(&node.op_type, node.domain())
            })
            || nxrt_loader::function_inline::ir_function_has_graph_attributes(&call, function)?)
    {
        return Err(nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
            provider: provider.into(),
            reason: format!(
                "model-local call {}::{} (node #{}) has a graph body; keep control flow outside the straight-line Host region",
                call.domain(),
                call.op_type,
                node_id.0,
            ),
        }
        .into());
    }
    budget.function(function, depth + 1)?;
    let function = function.clone();
    budget.graph(&function.body, depth + 1)?;
    let mut body = function.body.clone();
    nxrt_loader::function_inline::bind_ir_function_attributes_with_budget(
        &call,
        &function,
        &mut body,
        budget,
        depth + 1,
    )?;

    let mut remap: HashMap<ValueId, Option<ValueId>> = HashMap::new();
    for (index, formal) in function.declaration.input.iter().enumerate() {
        if let Some(body_value) = value_by_name(&body, formal) {
            remap.insert(body_value, call.inputs().get(index).copied().flatten());
        }
    }

    let mut aliases: Vec<(ValueId, ValueId)> = Vec::new();
    for (index, formal) in function.declaration.output.iter().enumerate() {
        let Some(actual) = call.outputs().get(index).copied().flatten() else {
            continue;
        };
        let Some(body_value) = value_by_name(&body, formal) else {
            continue;
        };
        if body.value(body_value).producer().is_some() {
            remap.insert(body_value, Some(actual));
        } else if let Some(Some(src)) = remap.get(&body_value).copied() {
            if src != actual {
                aliases.push((src, actual));
            }
        } else {
            remap.insert(body_value, Some(actual));
        }
    }

    let mut fresh_index = 0usize;
    let mut get_or_create = |parent: &mut Graph,
                             remap: &mut HashMap<ValueId, Option<ValueId>>,
                             value: ValueId|
     -> Option<ValueId> {
        if let Some(mapped) = remap.get(&value) {
            return *mapped;
        }
        let base = body
            .value(value)
            .name
            .clone()
            .unwrap_or_else(|| format!("v{}", value.0));
        let name = format!("__fn{}_{}_{}", node_id.0, fresh_index, base);
        fresh_index += 1;
        let new_value = create_remapped_value(parent, &body, value, name);
        remap.insert(value, Some(new_value));
        Some(new_value)
    };

    let order = body.topological_order().map_err(|error| {
        PreparationError::Internal(format!(
            "cannot legalize model-local function node {}::{} (node #{}): function body is invalid: {error}",
            call.domain(), call.op_type, node_id.0
        ))
    })?;
    let mut new_nodes = Vec::new();
    for body_node_id in order {
        let body_node = body.node(body_node_id);
        budget.node(body_node, depth + 1)?;
        let inputs = body_node
            .inputs()
            .iter()
            .map(|slot| slot.and_then(|value| get_or_create(graph, &mut remap, value)))
            .collect::<Vec<_>>();
        let outputs = body_node
            .outputs()
            .iter()
            .map(|slot| slot.and_then(|value| get_or_create(graph, &mut remap, value)))
            .collect::<Vec<_>>();
        // FunctionProto stores literal tensors as Constant nodes. Bind interior
        // literals before placement so providers can consume the tensor as an
        // initializer even when they do not execute Constant kernels.
        if body_node.is_default_domain()
            && body_node.op_type == "Constant"
            && body_node.overload.is_empty()
            && body_node.inputs().is_empty()
            && body_node.attributes.len() == 1
            && let [Some(output)] = outputs.as_slice()
            && !call.outputs().contains(&Some(*output))
            && let Some(nxrt_ir::Attribute::Tensor(tensor)) = body_node.attr("value")
        {
            let shape = tensor
                .dims
                .iter()
                .copied()
                .map(nxrt_ir::Dim::Static)
                .collect();
            graph
                .value_mut(*output)
                .set_tensor_facts(tensor.dtype, shape);
            graph.set_initializer(*output, WeightRef::Inline(Arc::new(tensor.clone())));
            continue;
        }
        let mut node =
            Node::new_with_output_slots(NodeId(0), body_node.op_type.clone(), inputs, outputs);
        node.name = if body_node.name.is_empty() {
            format!("__fn{}_n{}", node_id.0, body_node_id.0)
        } else {
            format!("__fn{}_{}", node_id.0, body_node.name)
        };
        node.set_domain(body_node.domain());
        node.overload = body_node.overload.clone();
        node.version = body
            .effective_opset(body_node)
            .and_then(|version| i64::try_from(version).ok());
        node.attributes = body_node.attributes.clone();
        let capture_names: HashMap<String, String> = remap
            .iter()
            .filter_map(|(source, target)| {
                let source = body.value(*source).name.as_ref()?;
                let target = target.and_then(|value| graph.value(value).name.as_ref())?;
                Some((source.clone(), target.clone()))
            })
            .collect();
        for attribute in node.attributes.values_mut() {
            match attribute {
                nxrt_ir::Attribute::Graph(nested) => {
                    rename_function_captures(nested, &capture_names);
                }
                nxrt_ir::Attribute::Graphs(nested) => {
                    for graph in nested {
                        rename_function_captures(graph, &capture_names);
                    }
                }
                _ => {}
            }
        }
        node.doc_string = body_node.doc_string.clone();
        new_nodes.push(node);
    }
    for (index, (src, dst)) in aliases.into_iter().enumerate() {
        let mut alias = Node::new(NodeId(0), "Identity", vec![Some(src)], vec![dst]);
        alias.name = format!("__fn{}_alias{}", node_id.0, index);
        budget.node(&alias, depth)?;
        new_nodes.push(alias);
    }

    graph.remove_node(node_id);
    for node in new_nodes {
        let inserted = graph.insert_node(node);
        expansion_depths.insert(inserted, depth + 1);
        for attr in graph.node(inserted).attributes.values() {
            budget.attribute(attr, depth)?;
        }
        register_node_subgraphs(graph, inserted);
    }
    Ok(())
}

fn refresh_shapes(graph: &mut Graph) -> Result<()> {
    let registry = nxrt_shape_inference::InferenceRegistry::native_runtime_registry();
    let opset_imports = graph.opset_imports().clone();
    registry.infer_graph(
        graph,
        &opset_imports,
        nxrt_shape_inference::MergePolicy::Permissive,
    )?;
    Ok(())
}

fn legalize_function_fallbacks(
    graph: &mut Graph,
    providers: &[&dyn ExecutionProvider],
    max_iterations: usize,
    budget: &mut IrFunctionExpansionBudget<'_>,
    depth: usize,
    executor_owns_node: fn(&Node) -> bool,
    scope: FunctionBodyScope<'_>,
) -> Result<bool> {
    let mut changed = false;
    let mut expansion_depths = HashMap::new();
    for iteration in 0..=max_iterations {
        let mut declined = declined_function_calls(
            graph,
            providers,
            executor_owns_node,
            matches!(scope, FunctionBodyScope::Placement),
        );
        if depth == 0
            && let FunctionBodyScope::BudgetOnly(retained) = scope
        {
            declined.retain(|node| !retained.contains(node));
        }
        if declined.is_empty() {
            let mut inheritors = graph
                .subgraphs()
                .values()
                .filter(|child| child.model_functions.is_empty())
                .count();
            let child_catalog_depth = depth + 2;
            let mut inherited = if inheritors == 0 {
                Default::default()
            } else {
                for function in graph.model_functions.values() {
                    budget.function(function, child_catalog_depth)?;
                }
                graph.model_functions.clone()
            };
            for subgraph in graph.subgraph_values_mut() {
                if subgraph.model_functions.is_empty() {
                    inheritors -= 1;
                    subgraph.model_functions = if inheritors == 0 {
                        // The final inheriting child takes the snapshot itself.
                        std::mem::take(&mut inherited)
                    } else {
                        for function in inherited.values() {
                            budget.function(function, child_catalog_depth)?;
                        }
                        inherited.clone()
                    };
                }
                changed |= legalize_function_fallbacks(
                    subgraph,
                    providers,
                    max_iterations,
                    budget,
                    depth + 1,
                    executor_owns_node,
                    scope,
                )?;
            }
            return Ok(changed);
        }
        if iteration == max_iterations {
            return Err(PreparationError::Internal(format!(
                "unstable/recursive function legalization after {max_iterations} iterations"
            )));
        }
        for node in declined {
            let node_depth = expansion_depths.remove(&node).unwrap_or(depth);
            inline_model_function_node(
                graph,
                node,
                budget,
                node_depth,
                &mut expansion_depths,
                scope,
            )?;
        }
        if !matches!(scope, FunctionBodyScope::BudgetOnly(_)) {
            refresh_shapes(graph)?;
        }
        changed = true;
    }
    Err(PreparationError::Internal(
        "unstable/recursive function legalization exceeded iteration bound".into(),
    ))
}

pub fn contains_model_function_calls(graph: &Graph) -> bool {
    fn contains(graph: &Graph, inherited_catalog: &Graph) -> bool {
        let catalog = lexical_function_catalog(graph, inherited_catalog);
        (!catalog.model_functions.is_empty()
            && graph.nodes().values().any(|node| {
                catalog
                    .model_functions
                    .contains_key(&model_function_key(node))
            }))
            || graph
                .subgraphs()
                .values()
                .any(|subgraph| contains(subgraph, catalog))
    }
    contains(graph, graph)
}

/// Expand specific top-level model-local function calls that an exclusive
/// plugin declined at call-site (for example, a `pkg.gguf` op whose activation
/// dtype is unsupported by the plugin's fused kernel) so a subsequent plugin
/// compilation pass can claim the portable standard ONNX lowering on-device.
pub fn expand_model_function_nodes(
    graph: &mut Graph,
    nodes: &[NodeId],
    limits: &OnnxLoadLimits,
) -> Result<bool> {
    if nodes.is_empty() || graph.model_functions.is_empty() {
        return Ok(false);
    }
    let mut budget = IrFunctionExpansionBudget::new(limits);
    budget.graph(graph, 0)?;
    let mut expansion_depths = HashMap::new();
    let mut changed = false;
    for &node_id in nodes {
        let Some(node) = graph.nodes().get(node_id) else {
            continue;
        };
        if !graph
            .model_functions
            .contains_key(&model_function_key(node))
        {
            continue;
        }
        inline_model_function_node(
            graph,
            node_id,
            &mut budget,
            0,
            &mut expansion_depths,
            FunctionBodyScope::WithSubgraphs,
        )?;
        changed = true;
    }
    if changed {
        refresh_shapes(graph)?;
    }
    Ok(changed)
}

/// Expand model-local calls that did not acquire a kernel in the primary
/// provider's graph pass. The single-provider path shares the same bounded ONNX
/// IR legalization used by heterogeneous placement.
pub fn legalize_declined_model_functions(
    graph: &mut Graph,
    provider: &Arc<dyn ExecutionProvider>,
    limits: &OnnxLoadLimits,
    executor_owns_node: fn(&Node) -> bool,
) -> Result<bool> {
    legalize_functions_for_provider(
        graph,
        provider.as_ref(),
        limits,
        executor_owns_node,
        FunctionBodyScope::WithSubgraphs,
    )
}

pub(crate) fn legalize_straight_line_host_functions(
    graph: &mut Graph,
    provider: &dyn ExecutionProvider,
    limits: &OnnxLoadLimits,
    executor_owns_node: fn(&Node) -> bool,
) -> Result<bool> {
    legalize_functions_for_provider(
        graph,
        provider,
        limits,
        executor_owns_node,
        FunctionBodyScope::StraightLineHost(provider.name()),
    )
}

fn legalize_functions_for_provider(
    graph: &mut Graph,
    provider: &dyn ExecutionProvider,
    limits: &OnnxLoadLimits,
    executor_owns_node: fn(&Node) -> bool,
    scope: FunctionBodyScope<'_>,
) -> Result<bool> {
    if !contains_model_function_calls(graph) {
        return Ok(false);
    }
    let mut budget = IrFunctionExpansionBudget::new(limits);
    budget.graph(graph, 0)?;
    let bound = function_legalization_bound(graph);
    legalize_function_fallbacks(
        graph,
        &[provider],
        bound,
        &mut budget,
        0,
        executor_owns_node,
        scope,
    )
}

pub fn legalize_for_placement(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
    executor_owns_node: fn(&Node) -> bool,
) -> Result<(Graph, bool)> {
    if providers.is_empty() {
        return Err(PreparationError::Internal(
            "heterogeneous placement requires at least one provider".into(),
        ));
    }
    let mut budget = IrFunctionExpansionBudget::new(limits);
    budget.graph(graph, 0)?;
    let mut planned_graph = graph.clone();
    let legalized = if contains_model_function_calls(&planned_graph) {
        let bound = function_legalization_bound(&planned_graph);
        let providers: Vec<_> = providers
            .iter()
            .map(|slot| slot.provider.as_ref())
            .collect();
        legalize_function_fallbacks(
            &mut planned_graph,
            &providers,
            bound,
            &mut budget,
            0,
            executor_owns_node,
            FunctionBodyScope::Placement,
        )?
    } else {
        false
    };
    Ok((planned_graph, legalized))
}

/// Bound the cumulative cost of portable function expansion before trying
/// private region compilers. This conservatively charges every live call on a
/// disposable graph, without shape inference, provider queries, or a rewrite
/// of the source that will be offered to providers.
pub fn validate_portable_function_expansion(graph: &Graph, limits: &OnnxLoadLimits) -> Result<()> {
    validate_portable_function_expansion_with_retained(graph, limits, &HashSet::new())
}

/// Bound portable expansion while retaining caller-verified native calls in
/// the root scope. The original source, including its catalog, is still
/// charged in full. Retained IDs do not apply to child graphs.
pub fn validate_portable_function_expansion_with_retained(
    graph: &Graph,
    limits: &OnnxLoadLimits,
    retained: &HashSet<NodeId>,
) -> Result<()> {
    if let Some(id) = retained.iter().find(|&&id| {
        !graph.try_node(id).is_some_and(|node| {
            graph
                .model_functions
                .contains_key(&model_function_key(node))
        })
    }) {
        return Err(PreparationError::Internal(format!(
            "retained root node #{} is not a live model-function call; verify retained calls on the original source graph",
            id.0,
        )));
    }
    let mut budget = IrFunctionExpansionBudget::new(limits);
    budget.graph(graph, 0)?;
    let mut scratch = graph.clone();
    legalize_function_fallbacks(
        &mut scratch,
        &[],
        function_legalization_bound(graph),
        &mut budget,
        0,
        |_| false,
        FunctionBodyScope::BudgetOnly(retained),
    )?;
    Ok(())
}
