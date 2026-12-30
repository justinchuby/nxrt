//! Private ONNX pipeline for an already claimed MLX partition. The host
//! retains its original placement, slot order and shape-replay graph.

use super::{GraphSidecars, collect_attributes};
use crate::engine::{InitData, NodeDesc};
use crate::ort_graph::{OrtGraphSnapshot, ValueTypeKind};
use crate::registry::{CompileShapeSafety, NodeView, claim_decision, node_uses_float64};
use crate::sys::ort;
use nxrt_ep_api::abi::with_ort_graph;
use nxrt_ir::{
    Attribute, DataType, Graph, TensorData, ValueId, WeightRef, graph_rewrite::PassContext,
};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub(super) fn partition(
    #[cfg(feature = "fusion-ablation")] policy: &nxrt_optimizer::ablation::Ablation,
    api: &ort::OrtApi,
    source: &OrtGraphSnapshot,
    bindings: &GraphSidecars,
    lower: impl FnOnce(&ort::OrtApi, &OrtGraphSnapshot, &GraphSidecars) -> Result<Vec<NodeDesc>, String>,
) -> Option<Vec<NodeDesc>> {
    let _phase = crate::trace::tracer().phase("optimize");
    let graph = candidate(api, source, bindings)?;
    let inputs = graph.inputs().to_vec();
    nxrt_ep_ops::optimize::standard_for_partition_with_rules(
        graph,
        &PassContext::new(),
        |rules| {
            #[cfg(feature = "fusion-ablation")]
            let rules = rules.with_ablation(policy.clone());
            rules
        },
        |graph| {
            graph.validate().ok()?;
            if graph
                .outputs()
                .iter()
                .any(|&id| graph.value(id).producer().is_none())
            {
                // The final output copy must still have an MLX producer.
                return None;
            }
            with_ort_graph(graph, |local, raw| {
                // Never mix this projection with the host's callback table.
                // SAFETY: with_ort_graph owns the live graph and matching API here.
                let rewritten = unsafe { OrtGraphSnapshot::from_ort(local, raw) }?;
                if !same_boundary(source, &inputs, &rewritten) {
                    return Err("rewrite changed partition input or output metadata".to_owned());
                }
                // SAFETY: the only initializers in this projection are compiler
                // literals. The normal owned-initializer path copies them on lowering.
                let mut sidecars =
                    unsafe { GraphSidecars::capture(local, raw, &rewritten, &HashMap::new()) }?;
                for &raw_node in sidecars.nodes.values() {
                    let view = NodeView::new(local, raw_node);
                    claim_decision(&view)
                        .map_err(|reason| format!("{}: {reason}", view.op_type()))?;
                    if node_uses_float64(&view) {
                        return Err(format!(
                            "{} requires a different execution stream",
                            view.op_type()
                        ));
                    }
                }
                for (&id, data) in &bindings.initializers {
                    let name = &source.values[&id].name;
                    // same_boundary checked the lifted weight inputs as well.
                    let slot = rewritten.value_by_name[name];
                    if sidecars.initializers.insert(slot, data.clone()).is_some() {
                        return Err(format!("rewrite shadowed weight {name}"));
                    }
                }
                lower(local, &rewritten, &sidecars)
            })
            .flatten()
            .inspect_err(|reason| log::debug!("MLX retained the source partition: {reason}"))
            .ok()
        },
    )
    .inspect_err(|reason| log::debug!("MLX skipped ONNX rewrites: {reason}"))
    .ok()?
}

fn candidate(
    api: &ort::OrtApi,
    source: &OrtGraphSnapshot,
    bindings: &GraphSidecars,
) -> Option<Graph> {
    // Preserve lexical scopes, custom state/weight contracts and random
    // effects on the existing specialized MLX lowering path.
    if !source.subgraphs.is_empty()
        || source
            .values
            .values()
            .any(|v| v.type_kind != ValueTypeKind::Tensor)
        || source.nodes.values().any(|node| {
            !node.domain.is_empty()
                || node.since_version != nxrt_ir::TARGET_ONNX_OPSET as i32
                || matches!(
                    node.op_type.as_str(),
                    "RandomNormal"
                        | "RandomUniform"
                        | "RandomNormalLike"
                        | "RandomUniformLike"
                        | "Multinomial"
                        | "Bernoulli"
                        | "Dropout"
                )
        })
    {
        return None;
    }
    if source.nodes.keys().any(|id| {
        bindings
            .nodes
            .get(id)
            .is_none_or(|&raw| node_uses_float64(&NodeView::new(api, raw)))
    }) {
        return None;
    }
    attributed(api, source, bindings, false)
}

/// Copy `source` into an nxrt graph with its node attributes. Weights become
/// graph inputs so no rewrite can freeze an override, read a mapped expert
/// bank or copy a model-sized initializer. `embed_literals` keeps short
/// literals as inline initializers so claim checks can still read them.
fn attributed(
    api: &ort::OrtApi,
    source: &OrtGraphSnapshot,
    bindings: &GraphSidecars,
    embed_literals: bool,
) -> Option<Graph> {
    let mut graph = source.ir.clone();
    if embed_literals {
        // The host passes an ABI-certified constant as a fused input at
        // compile time. Conversion adapters must still read it as a literal.
        let constants = graph
            .inputs()
            .iter()
            .filter_map(|&id| Some((id, literal(bindings.initializers.get(&id)?)?)))
            .collect::<HashMap<_, _>>();
        graph.retain_inputs(|id| !constants.contains_key(&id));
        for (id, tensor) in constants {
            graph.set_initializer(id, WeightRef::Inline(Arc::new(tensor)));
        }
    }
    let inputs = graph.inputs().iter().copied().collect::<HashSet<_>>();
    let mut weights = source
        .initializers
        .keys()
        .copied()
        .filter(|id| !inputs.contains(id) && !graph.is_initializer(*id))
        .collect::<Vec<_>>();
    weights.sort_unstable();
    for id in weights {
        let data = bindings.initializers.get(&id)?;
        match literal(data).filter(|_| embed_literals) {
            Some(tensor) => graph.set_initializer(id, WeightRef::Inline(Arc::new(tensor))),
            None => graph.add_input(id),
        }
    }
    copy_nodes(api, source, bindings, &mut graph)?;
    if embed_literals {
        copy_bodies(api, source, bindings, &mut graph)?;
    }
    Some(graph)
}

/// Copy each body's attributes and versions into `graph`. Bodies cannot take
/// lifted weights, so a body initializer must be a short literal.
fn copy_bodies(
    api: &ort::OrtApi,
    source: &OrtGraphSnapshot,
    bindings: &GraphSidecars,
    graph: &mut Graph,
) -> Option<()> {
    for ((owner, name), child) in &source.subgraphs {
        let child_bindings = bindings.subgraphs.get(&(*owner, name.clone()))?;
        let body = graph.subgraph_mut(*owner, &nxrt_ir::GraphAttribute::from(name.clone()))?;
        for id in child.initializers.keys() {
            let tensor = literal(child_bindings.initializers.get(id)?)?;
            body.set_initializer(*id, WeightRef::Inline(Arc::new(tensor)));
        }
        copy_nodes(api, child, child_bindings, body)?;
        copy_bodies(api, child, child_bindings, body)?;
    }
    Some(())
}

/// Copy node attributes, and each node-local version the host reported, into
/// the matching nodes of `graph`.
fn copy_nodes(
    api: &ort::OrtApi,
    source: &OrtGraphSnapshot,
    bindings: &GraphSidecars,
    graph: &mut Graph,
) -> Option<()> {
    for (&id, metadata) in &source.nodes {
        let raw = *bindings.nodes.get(&id)?;
        let view = NodeView::new(api, raw);
        let imported = graph.opset_import(&metadata.domain);
        let mut node = graph.node_mut(id);
        if imported != Some(metadata.since_version as u64) {
            node.set_version(Some(metadata.since_version.into()));
        }
        let count = view.num_attributes()?;
        // Bodies are indexed separately and copied by `copy_bodies`.
        let bodies = source
            .subgraphs
            .keys()
            .filter(|(owner, _)| *owner == id)
            .count();
        if count != 0 {
            let mut desc = NodeDesc::new(
                metadata.op_type.clone(),
                metadata.domain.clone(),
                metadata.since_version,
                CompileShapeSafety::Shapeless,
            );
            // SAFETY: Compile keeps the source nodes alive with this API.
            unsafe { collect_attributes(api, raw, &mut desc) };
            let attrs = node.attributes_mut();
            copy_attributes(desc, attrs)?;
            if attrs.len() + bodies != count {
                return None;
            }
        }
    }
    Some(())
}

/// A short fixed-width literal copied out of the borrowed source bytes.
fn literal(data: &InitData) -> Option<TensorData> {
    const MAX_ELEMENTS: usize = 64;
    let dtype = DataType::from_onnx(data.dtype as i32)?;
    let width = dtype.byte_size();
    if width == 0 || data.count > MAX_ELEMENTS || (data.data.is_null() && data.count != 0) {
        return None;
    }
    let dims = data
        .shape
        .iter()
        .map(|&dim| usize::try_from(dim).ok())
        .collect::<Option<Vec<_>>>()?;
    if dims.iter().product::<usize>() != data.count {
        return None;
    }
    let bytes = if data.count == 0 {
        Vec::new()
    } else {
        // SAFETY: capture bounds `data` to `count` elements of `dtype`, and the
        // sidecars keep it alive for this call.
        unsafe { std::slice::from_raw_parts(data.data.cast::<u8>(), data.count * width) }.to_vec()
    };
    Some(TensorData::from_raw(dtype, dims, bytes))
}

/// Pre-conversion inference can replace a data-dependent output axis with a
/// fresh anonymous symbol. Restore its name only if it carries no equality
/// or range obligation. Copying a shared symbol would falsely certify equal
/// extents across independently compiled regions.
fn projected_ports<'a>(source: &Graph, converted: &'a Graph) -> Cow<'a, Graph> {
    let mut graph = Cow::Borrowed(converted);
    if source
        .outputs()
        .iter()
        .all(|&id| source.value(id).shape() == converted.value(id).shape())
    {
        return graph;
    }
    use nxrt_ir::{Dim, SymbolConstraints};
    let mut seen = HashSet::new();
    let mut shared = HashSet::new();
    for value in source.values().values() {
        for &dim in value.shape() {
            if let Dim::Symbolic(id) = dim
                && !seen.insert(id)
            {
                shared.insert(id);
            }
        }
    }
    for &id in source.outputs() {
        for (axis, &dim) in source.value(id).shape().iter().enumerate() {
            if let Dim::Symbolic(original) = dim
                && let Some(&Dim::Symbolic(inferred)) = graph.value(id).shape().get(axis)
                && !seen.contains(&inferred)
                && !shared.contains(&original)
                && matches!(
                    source.symbol_constraints.get(&original),
                    Some(SymbolConstraints {
                        name: Some(_),
                        min: None,
                        max: None,
                        divisible_by: None,
                        ..
                    })
                )
                && graph.symbol_constraints.get(&inferred)
                    == Some(&SymbolConstraints::new(inferred, None))
            {
                graph.to_mut().value_mut(id).set_dim(axis, dim);
            }
        }
    }
    graph
}

/// Run `lower` on a private copy of `source`, including its control-flow
/// bodies, at the current standard ONNX revision, which is the only one MLX
/// lowers. The converted partition still takes the optional fusion path.
pub(super) fn current<T>(
    api: &ort::OrtApi,
    source: &OrtGraphSnapshot,
    bindings: &GraphSidecars,
    lower: impl FnOnce(
        &ort::OrtApi,
        &OrtGraphSnapshot,
        &GraphSidecars,
        &nxrt_ep_ops::optimize::CurrentOpset<'_>,
    ) -> Result<T, String>,
) -> Result<T, String> {
    let target = nxrt_ir::TARGET_ONNX_OPSET;
    let graph = attributed(api, source, bindings, true).ok_or_else(|| {
        format!("MLX could not read the attributes or weights of this partition to convert it to opset {target}; control-flow bodies may hold only short literal initializers")
    })?;
    let inputs = graph.inputs().to_vec();
    let current =
        nxrt_ep_ops::optimize::current_opset(&graph, "mlx").map_err(|error| error.to_string())?;
    let projection = projected_ports(&graph, current.graph());
    with_ort_graph(&projection, |local, raw| {
        // SAFETY: with_ort_graph owns the live graph and matching API here.
        let rewritten = unsafe { OrtGraphSnapshot::from_ort(local, raw) }?;
        if !same_boundary(source, &inputs, &rewritten) {
            return Err(format!(
                "opset {target} conversion changed partition input or output metadata"
            ));
        }
        // SAFETY: the only initializers in this projection are short literals.
        let mut sidecars =
            unsafe { GraphSidecars::capture(local, raw, &rewritten, &HashMap::new()) }?;
        for (&id, data) in &bindings.initializers {
            // Embedded compile-time constants keep the original owned bytes;
            // other embedded literals live in the projection like adapters.
            let embedded = graph.is_initializer(id);
            if embedded && !source.ir.inputs().contains(&id) {
                continue;
            }
            let name = &source.values[&id].name;
            let Some(&slot) = rewritten.value_by_name.get(name) else {
                continue;
            };
            if sidecars.initializers.insert(slot, data.clone()).is_some() != embedded {
                return Err(format!("opset {target} conversion shadowed weight {name}"));
            }
        }
        lower(local, &rewritten, &sidecars, &current)
    })
    .flatten()
}

fn copy_attributes(desc: NodeDesc, attrs: &mut HashMap<String, Attribute>) -> Option<()> {
    attrs.extend(desc.ints.into_iter().map(|(k, v)| (k, Attribute::Int(v))));
    attrs.extend(
        desc.floats
            .into_iter()
            .map(|(k, v)| (k, Attribute::Float(v))),
    );
    attrs.extend(
        desc.int_arrays
            .into_iter()
            .map(|(k, v)| (k, Attribute::Ints(v))),
    );
    attrs.extend(
        desc.float_arrays
            .into_iter()
            .map(|(k, v)| (k, Attribute::Floats(v))),
    );
    attrs.extend(
        desc.strings
            .into_iter()
            .map(|(k, v)| (k, Attribute::String(v.into_bytes()))),
    );
    attrs.extend(desc.string_arrays.into_iter().map(|(k, v)| {
        (
            k,
            Attribute::Strings(v.into_iter().map(String::into_bytes).collect()),
        )
    }));
    for (name, tensor) in desc.tensors {
        let dtype = DataType::from_onnx(tensor.dtype as i32)?;
        let dims = tensor
            .shape
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<_, _>>()
            .ok()?;
        attrs.insert(
            name,
            Attribute::Tensor(TensorData::from_raw(dtype, dims, tensor.data)),
        );
    }
    Some(())
}

// IDs are local to each projection. Resolve by the original slot names and
// check symbolic dimensions as well as dtype before rebinding any data.
fn same_boundary(
    source: &OrtGraphSnapshot,
    inputs: &[ValueId],
    rewritten: &OrtGraphSnapshot,
) -> bool {
    let same = |before: &[ValueId], after: &[ValueId]| {
        before.len() == after.len()
            && before
                .iter()
                .zip(after)
                .all(|(a, b)| source.values[a] == rewritten.values[b])
    };
    same(inputs, rewritten.ir.inputs()) && same(source.ir.outputs(), rewritten.ir.outputs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Node, NodeId, static_shape};

    fn fixture() -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import("", 11);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
        graph.add_input(x);
        graph.add_output(y);
        let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![y]);
        expand
            .attributes
            .insert("axes".into(), Attribute::Ints(vec![0]));
        graph.insert_node(expand);
        graph
    }

    #[test]
    fn declined_fusion_keeps_converted_slots_and_never_lowers_old_axes() {
        let mut graph = fixture();
        with_ort_graph(&graph, |api, raw| {
            // SAFETY: both captures stay within the projection lifetime.
            let source = unsafe { OrtGraphSnapshot::from_ort(api, raw) }.unwrap();
            let bindings =
                unsafe { GraphSidecars::capture(api, raw, &source, &HashMap::new()) }.unwrap();
            assert!(candidate(api, &source, &bindings).is_none());
        })
        .unwrap();
        nxrt_ep_ops::optimize::require_current_opset(&mut graph, "mlx").unwrap();
        with_ort_graph(&graph, |api, raw| {
            // SAFETY: both reads are scoped to the local projection.
            let source = unsafe { OrtGraphSnapshot::from_ort(api, raw) }.unwrap();
            let bindings =
                unsafe { GraphSidecars::capture(api, raw, &source, &HashMap::new()) }.unwrap();
            let mut attempted = false;
            let result = partition(
                #[cfg(feature = "fusion-ablation")]
                &Default::default(),
                api,
                &source,
                &bindings,
                |_, rewritten, bindings| {
                    attempted = true;
                    let expand = rewritten.nodes.values().next().unwrap();
                    assert_eq!(expand.since_version, 29);
                    assert!(
                        bindings
                            .initializers
                            .contains_key(&expand.input_slots[1].unwrap())
                    );
                    Err("declined at lowering".into())
                },
            );
            assert!(attempted && result.is_none());
            let original = candidate(api, &source, &bindings).unwrap();
            let expand = original.nodes().values().next().unwrap();
            assert_eq!(original.effective_opset(expand), Some(29));
            assert!(expand.attr("axes").is_none());
            assert_eq!(source.nodes.values().next().unwrap().input_slots.len(), 2);
            assert_eq!(bindings.initializers.len(), 1);
        })
        .unwrap();
    }

    #[test]
    fn private_conversion_keeps_node_local_versions() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 3, 4]));
        graph.add_input(x);
        graph.add_output(y);
        let mut softmax = Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]);
        softmax.version = Some(11);
        let id = graph.insert_node(softmax);
        with_ort_graph(&graph, |api, raw| {
            // SAFETY: both captures stay within the projection lifetime.
            let source = unsafe { OrtGraphSnapshot::from_ort(api, raw) }.unwrap();
            let bindings =
                unsafe { GraphSidecars::capture(api, raw, &source, &HashMap::new()) }.unwrap();
            let copy = attributed(api, &source, &bindings, true).unwrap();
            let node = copy.nodes().values().next().unwrap();
            assert_eq!(copy.effective_opset(node), Some(11));
            let lowered = current(api, &source, &bindings, |_, rewritten, _, current| {
                assert!(
                    rewritten.nodes.len() > 1,
                    "Softmax-11 flattens around axis 1"
                );
                assert!(
                    rewritten
                        .nodes
                        .values()
                        .all(|node| node.since_version == 29)
                );
                Ok(current.source_claims(current.graph().nodes().keys()))
            })
            .unwrap();
            assert_eq!(lowered.len(), 1);
        })
        .unwrap();
        assert!(graph.try_node(id).is_some());
    }

    #[test]
    fn current_opset_preserves_named_dynamic_output_axes() {
        let mut source = Graph::new();
        source.set_opset_import("", 20);
        let length = source.intern_symbol("length");
        let h = source.intern_symbol("h");
        let w = source.intern_symbol("w");
        let input = source.create_named_value("encoded", DataType::Uint8, vec![length.into()]);
        let output =
            source.create_named_value("image", DataType::Uint8, vec![h.into(), w.into(), 3.into()]);
        source.add_input(input);
        source.add_output(output);
        source.insert_node(Node::new(
            NodeId(0),
            "ImageDecoder",
            vec![Some(input)],
            vec![output],
        ));
        let current = nxrt_ep_ops::optimize::current_opset(&source, "mlx").unwrap();
        let projection = projected_ports(&source, current.graph());
        assert_eq!(projection.opset_import(""), Some(29));
        assert_eq!(
            projection.value(output).shape(),
            source.value(output).shape()
        );

        // A repeated source symbol would assert height == width for arbitrary
        // encoded images. Never convert that assertion into an inferred fact.
        source.value_mut(output).set_dim(1, h.into());
        let current = nxrt_ep_ops::optimize::current_opset(&source, "mlx").unwrap();
        let projection = projected_ports(&source, current.graph());
        assert_ne!(
            projection.value(output).shape(),
            source.value(output).shape()
        );
    }

    #[test]
    fn boundary_refuses_changed_tensor_metadata_or_names() {
        with_ort_graph(&fixture(), |api, raw| {
            // SAFETY: the API and graph share the callback lifetime.
            let source = unsafe { OrtGraphSnapshot::from_ort(api, raw) }.unwrap();
            let inputs = source.ir.inputs();
            let mut rewritten = source.clone();
            let output = source.ir.outputs()[0];
            rewritten
                .values
                .get_mut(&output)
                .unwrap()
                .tensor
                .as_mut()
                .unwrap()
                .dtype = Some(DataType::Float16);
            assert!(!same_boundary(&source, inputs, &rewritten));
            let mut rewritten = source.clone();
            rewritten.values.get_mut(&inputs[0]).unwrap().name = "renamed".into();
            assert!(!same_boundary(&source, inputs, &rewritten));
        })
        .unwrap();
    }
}
