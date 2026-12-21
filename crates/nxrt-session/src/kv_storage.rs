//! Storage boundaries on disposable execution graphs. Providers may fuse the
//! standard casts into typed attention, or decline the resulting partition.
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, ai_ggml::packed_rows::PackedRows,
    dequantize_packed::Format,
};
use std::collections::{HashMap, HashSet};

/// Physical representation of one logical Float32 K/V state port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheStorage {
    /// One element per logical element: F32, F16, BF16 or E4M3FN.
    Scalar(DataType),
    /// Self-contained GGML blocks along the head axis. The port becomes
    /// `uint8 [B, H, S, width / 32 * 20]`; only appended rows are encoded.
    Packed(Format),
}

impl CacheStorage {
    /// The `uint8` row width of a packed port, or `None` for scalar storage.
    pub fn packed_row_bytes(self, width: usize) -> Result<Option<usize>, String> {
        match self {
            Self::Scalar(_) => Ok(None),
            Self::Packed(format) => {
                PackedRows::new(format, width).map(|rows| Some(rows.row_bytes()))
            }
        }
    }
}

/// Draft writers and readers may belong to separate sessions.
pub struct CachePort<'a> {
    pub input: Option<&'a str>,
    pub output: Option<&'a str>,
    pub storage: CacheStorage,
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
        let dtype = match port.storage {
            CacheStorage::Scalar(dtype) => dtype,
            CacheStorage::Packed(_) => DataType::Uint8,
        };
        if !matches!(
            port.storage,
            CacheStorage::Scalar(
                DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
            ) | CacheStorage::Packed(_)
        ) || port.input.is_none() && port.output.is_none()
        {
            return Err(format!(
                "Invalid KV port {:?}/{:?} with {:?}. Bind a reader or writer and select F32, F16, BF16, E4M3FN or Q4_1",
                port.input, port.output, port.storage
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
        if let CacheStorage::Packed(format) = port.storage {
            packed(graph, format, &port, past, present)?;
            continue;
        }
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

/// Bind one read-write port to packed rows. The step reads the decoded
/// history and stores the committed history followed by the new encoded rows,
/// so old rows are never re-encoded and chunked prefill matches one-shot.
fn packed(
    graph: &mut Graph,
    format: Format,
    port: &CachePort<'_>,
    past: Option<ValueId>,
    present: Option<ValueId>,
) -> Result<(), String> {
    let label = || format!("{:?}/{:?}", port.input, port.output);
    let (Some(past), Some(present)) = (past, present) else {
        return Err(format!(
            "{} KV port {} needs both its past input and present output to append encoded rows; bind the read-write pair or select a floating-point storage type",
            format.name(),
            label()
        ));
    };
    let unsupported = || {
        format!(
            "{} KV port {} must be read and produced by one standard ONNX Attention as past/present key or value with rank-4 [B,H,S,D] state and a static head width; select a floating-point storage type for this graph",
            format.name(),
            label()
        )
    };
    let shape = graph.value(past).shape().to_vec();
    let [_, Dim::Static(heads), _, Dim::Static(width)] = shape.as_slice() else {
        return Err(unsupported());
    };
    let (heads, width) = (*heads, *width);
    let attention = graph.value(present).producer().ok_or_else(unsupported)?;
    let node = graph.node(attention);
    let slot = node
        .outputs()
        .iter()
        .position(|value| *value == Some(present))
        .ok_or_else(unsupported)?;
    if !node.domain().is_empty()
        || node.op_type != "Attention"
        || !matches!(slot, 1 | 2)
        || node.inputs().get(slot + 3).copied().flatten() != Some(past)
        || graph.value(present).shape().len() != 4
    {
        return Err(unsupported());
    }
    let current = node.inputs()[slot].ok_or_else(unsupported)?;
    let current_shape = graph.value(current).shape().to_vec();
    let rows =
        PackedRows::new(format, width).map_err(|error| format!("KV port {}: {error}", label()))?;
    let bytes = rows.row_bytes();

    // Committed history: physical rows in, logical Float32 to every reader.
    let readers = graph.uses(past);
    graph.value_mut(past).set_dtype(DataType::Uint8);
    graph.value_mut(past).set_dim(3, Dim::Static(bytes));
    let history = rows.decode(graph, past);
    for (consumer, input) in readers {
        graph.replace_input(consumer, input as usize, Some(history));
    }

    // New rows: encode once in their projected layout, store head-major, and
    // attend over their decoded values exactly as later steps will.
    let (encoded, stored) = match current_shape.as_slice() {
        [_, _, _, Dim::Static(w)] if *w == width => {
            let encoded = rows.encode(graph, current);
            (encoded, encoded)
        }
        [_, _, Dim::Static(merged)] if *merged == heads * width => {
            let split = reshape(graph, current, &[0, 0, heads as i64, width as i64]);
            let encoded = rows.encode(graph, split);
            let stored = graph.create_value(DataType::Uint8, Vec::new());
            graph.mark_value_shape_unknown(stored);
            let mut transpose =
                Node::new(NodeId(0), "Transpose", vec![Some(encoded)], vec![stored]);
            transpose
                .attributes
                .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
            graph.insert_node(transpose);
            (encoded, stored)
        }
        _ => return Err(unsupported()),
    };
    let mut rounded = rows.decode(graph, encoded);
    if current_shape.len() == 3 {
        rounded = reshape(graph, rounded, &[0, 0, (heads * width) as i64]);
    }
    graph.replace_input(attention, slot, Some(rounded));

    let logical = graph.create_value(DataType::Float32, graph.value(present).shape().to_vec());
    graph.replace_output(attention, slot, Some(logical));
    for (consumer, input) in graph.uses(present) {
        graph.replace_input(consumer, input as usize, Some(logical));
    }
    graph.value_mut(present).set_dtype(DataType::Uint8);
    graph.value_mut(present).set_dim(3, Dim::Static(bytes));
    let mut append = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(past), Some(stored)],
        vec![present],
    );
    append.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(append);
    Ok(())
}

fn reshape(graph: &mut Graph, input: ValueId, dims: &[i64]) -> ValueId {
    let shape = graph.create_value(DataType::Int64, nxrt_ir::static_shape([dims.len()]));
    graph.set_initializer(
        shape,
        nxrt_ir::WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![dims.len()],
                dims.iter().flat_map(|d| d.to_le_bytes()).collect(),
            )
            .into(),
        ),
    );
    let output = graph.create_value(graph.value(input).dtype(), Vec::new());
    graph.mark_value_shape_unknown(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(input), Some(shape)],
        vec![output],
    ));
    output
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
                storage: CacheStorage::Scalar(dtype),
            }],
        )
        .unwrap_err();
        assert!(error.contains(reason), "{error}");
    }
}
