//! Storage boundaries on disposable execution graphs. Providers may fuse the
//! standard casts into typed attention, or decline the resulting partition.
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId};
use std::collections::{HashMap, HashSet};

/// Draft writers and readers may belong to separate sessions.
pub struct CachePort<'a> {
    pub input: Option<&'a str>,
    pub output: Option<&'a str>,
    pub dtype: DataType,
}

/// Apply once before placement. Discard the private candidate on error.
/// E4M3FN uses ONNX saturating Cast with fixed unit scale.
pub fn specialize<'a>(
    graph: &mut Graph,
    ports: impl IntoIterator<Item = CachePort<'a>>,
) -> Result<(), String> {
    let names = |ids: &[ValueId]| {
        ids.iter()
            .filter_map(|&id| Some((graph.value(id).name.clone()?, id)))
            .collect::<HashMap<_, _>>()
    };
    let inputs = names(graph.inputs());
    let outputs = names(graph.outputs());
    let mut seen = HashSet::new();
    for port in ports {
        let dtype = port.dtype;
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
        ) || port.input.is_none() && port.output.is_none()
        {
            return Err(format!(
                "Invalid KV port {:?}/{:?} with {dtype:?}. Bind a reader or writer and select F32, F16, BF16 or E4M3FN",
                port.input, port.output
            ));
        }
        let mut lookup = |map: &HashMap<String, ValueId>, name: &str| {
            let id = *map
                .get(name)
                .ok_or_else(|| format!("KV port '{name}' is absent. Check decoder bindings"))?;
            if !seen.insert(id)
                || graph.value(id).tensor_dtype() != Some(DataType::Float32)
                || graph.is_initializer(id)
            {
                return Err(format!(
                    "KV port '{name}' requires a unique logical Float32 tensor without an embedded initializer. Check decoder bindings"
                ));
            }
            Ok(id)
        };
        let past = port.input.map(|n| lookup(&inputs, n)).transpose()?;
        let present = port.output.map(|n| lookup(&outputs, n)).transpose()?;
        if dtype == DataType::Float32 {
            continue;
        }
        // Keep storage updates narrow. Only new rows need a conversion.
        let update = present
            .and_then(|v| graph.value(v).producer())
            .and_then(|id| {
                let node = graph.node(id);
                if !node.domain().is_empty()
                    || past.is_none()
                    || node.inputs().first().copied() != Some(past)
                {
                    return None;
                }
                let index = match node.op_type.as_str() {
                    "TensorScatter" => 1,
                    "ScatterElements" => 2,
                    "Concat" if node.inputs().len() == 2 => 1,
                    _ => return None,
                };
                Some((id, index, node.inputs().get(index).copied().flatten()?))
            });
        if let Some((node, index, current)) = update {
            let stored = cast(graph, current, dtype);
            graph.replace_input(node, index, Some(stored));
        }
        for id in [past, present.filter(|_| update.is_some())]
            .into_iter()
            .flatten()
        {
            graph.value_mut(id).set_dtype(dtype);
            let mut widened = None;
            for (node, slot) in graph.uses(id) {
                if update.is_some_and(|(n, _, _)| node == n && slot == 0) {
                    continue;
                }
                let op = graph.node(node);
                if op.domain().is_empty()
                    && slot == 0
                    && matches!(op.op_type.as_str(), "Shape" | "Size")
                {
                    continue;
                }
                // Round current rows exactly as committed rows for chunk equivalence.
                if op.domain().is_empty() && op.op_type == "Attention" && matches!(slot, 4 | 5) {
                    let index = slot as usize - 3;
                    let current = op.inputs()[index].ok_or_else(|| {
                        format!(
                            "Attention missing operand {index} for KV port {:?}",
                            port.input
                        )
                    })?;
                    let stored = cast(graph, current, dtype);
                    let compute = cast(graph, stored, DataType::Float32);
                    graph.replace_input(node, index, Some(compute));
                }
                let compute = *widened.get_or_insert_with(|| cast(graph, id, DataType::Float32));
                graph.replace_input(node, slot as usize, Some(compute));
            }
        }
        if let Some(output) = present.filter(|_| update.is_none()) {
            let producer = graph.value(output).producer().ok_or_else(|| {
                format!(
                    "KV output {:?} requires a producer before conversion",
                    port.output
                )
            })?;
            let slot = graph
                .node(producer)
                .outputs()
                .iter()
                .position(|v| *v == Some(output))
                .ok_or_else(|| format!("invalid KV producer for {:?}", port.output))?;
            let logical =
                graph.create_value(DataType::Float32, graph.value(output).shape().to_vec());
            graph.value_mut(output).set_dtype(dtype);
            graph.replace_output(producer, slot, Some(logical));
            for (consumer, slot) in graph.uses(output) {
                graph.replace_input(consumer, slot as usize, Some(logical));
            }
            cast_to(graph, logical, output, dtype);
        }
    }
    Ok(())
}
fn cast(graph: &mut Graph, input: ValueId, dtype: DataType) -> ValueId {
    let output = graph.create_value(dtype, graph.value(input).shape().to_vec());
    cast_to(graph, input, output, dtype);
    output
}
fn cast_to(graph: &mut Graph, input: ValueId, output: ValueId, dtype: DataType) {
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
    node.attributes
        .insert("to".into(), Attribute::Int(dtype as i64));
    graph.insert_node(node);
}

#[test]
fn invalid_storage_and_missing_bindings_are_rejected_before_placement() {
    for (input, dtype, reason) in [
        (Some("past"), DataType::Int8, "Int8"),
        (Some("past"), DataType::Float64, "Float64"),
        (None, DataType::Float16, "Bind a reader"),
        (Some("unknown"), DataType::Float16, "absent"),
    ] {
        let error = specialize(
            &mut Graph::new(),
            [CachePort {
                input,
                output: None,
                dtype,
            }],
        )
        .unwrap_err();
        assert!(error.contains(reason), "{error}");
    }
}
