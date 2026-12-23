//! Opt-in slicing of fixed causal attention reads, preserving full scatter outputs.

use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef};

fn input(node: &Node, index: usize) -> Result<ValueId, String> {
    node.inputs().get(index).copied().flatten().ok_or_else(|| {
        format!(
            "logical attention prefix requires input {index} of {}",
            node.op_type
        )
    })
}

fn producer<'a>(graph: &'a Graph, value: ValueId, op_type: &str) -> Result<&'a Node, String> {
    graph
        .value(value)
        .producer()
        .and_then(|id| graph.try_node(id))
        .filter(|node| node.domain().is_empty() && node.op_type == op_type)
        .ok_or_else(|| format!("logical attention prefix expected {value:?} from {op_type}"))
}

pub(super) fn i64_vector(graph: &mut Graph, values: &[i64]) -> ValueId {
    let value = graph.create_value(DataType::Int64, vec![Dim::Static(values.len())]);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        value,
        WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![values.len()], bytes).into()),
    );
    value
}

fn append(graph: &mut Graph, op_type: &str, inputs: &[ValueId], output: ValueId) {
    graph.insert_node(Node::new(
        NodeId(0),
        op_type,
        inputs.iter().copied().map(Some).collect(),
        vec![output],
    ));
}

fn scalar(graph: &Graph, id: ValueId, expected: i64) -> bool {
    matches!(graph.initializer(id), Some(WeightRef::Inline(t))
        if graph.is_constant_initializer(id) && t.dtype == DataType::Int64
        && t.dims.is_empty() && t.data.as_slice() == expected.to_le_bytes())
}

fn canonical_slots(graph: &Graph, slots: ValueId, capacity: usize) -> bool {
    if let Some(WeightRef::Inline(t)) = graph.initializer(slots) {
        return graph.is_constant_initializer(slots)
            && t.dtype == DataType::Int64
            && t.dims == [capacity]
            && t.data.len() == capacity.saturating_mul(8)
            && t.data
                .chunks_exact(8)
                .enumerate()
                .all(|(i, bytes)| bytes == (i as i64).to_le_bytes());
    }
    producer(graph, slots, "Range").is_ok_and(|range| {
        range.inputs().len() == 3
            && [0, capacity as i64, 1]
                .into_iter()
                .enumerate()
                .all(|(i, x)| input(range, i).is_ok_and(|id| scalar(graph, id, x)))
    })
}

pub(super) fn position_rows(graph: &Graph, view: ValueId) -> Result<ValueId, String> {
    let expand = producer(graph, view, "Unsqueeze")?;
    if !super::standard_output(expand, view)
        || expand.inputs().len() != 2
        || !expand.attributes.is_empty()
    {
        return Err(format!(
            "expected a standard two-input Unsqueeze at {view:?} for row positions"
        ));
    }
    let axes = input(expand, 1)?;
    if !matches!(graph.initializer(axes), Some(WeightRef::Inline(t))
        if graph.is_constant_initializer(axes) && t.dtype == DataType::Int64
        && t.dims == [2] && t.data.len() == 16 && t.data[..8] == 1i64.to_le_bytes() && t.data[8..] == 3i64.to_le_bytes())
    {
        return Err(format!(
            "logical prefix expects position axes [1, 3] at {view:?}. Use the full mask for other broadcasts"
        ));
    }
    input(expand, 0)
}

fn writes_positions(graph: &Graph, scatter: &Node, positions: ValueId) -> Result<bool, String> {
    if !scatter.domain().is_empty()
        || !matches!(scatter.attributes.get("axis"), Some(Attribute::Int(2)))
    {
        return Ok(false);
    }
    match scatter.op_type.as_str() {
        "ScatterElements" => {
            let indices = producer(graph, input(scatter, 1)?, "Expand")?;
            let rows = position_rows(graph, input(indices, 0)?)?;
            Ok(rows == positions
                && scatter
                    .attr("reduction")
                    .is_none_or(|attr| matches!(attr, Attribute::String(mode) if mode == b"none")))
        }
        "TensorScatter" => {
            let start = producer(graph, input(scatter, 2)?, "Gather")?;
            Ok(
                matches!(scatter.attributes.get("mode"), Some(Attribute::String(mode)) if mode == b"linear")
                    && matches!(start.attributes.get("axis"), Some(Attribute::Int(1)))
                    && input(start, 0)? == positions
                    && scalar(graph, input(start, 1)?, 0),
            )
        }
        _ => Ok(false),
    }
}

/// Restrict all fixed K/V reads and their causal mask to the last written
/// position. The caller supplies a producer graph with one unpadded sequence
/// and contiguous absolute positions. Storage and observable presents retain
/// their full capacity. Validate every reader before mutating any of them.
pub fn lower_fixed_attention_prefix(graph: &mut Graph, capacity: usize) -> Result<(), String> {
    if capacity == 0 || i64::try_from(capacity).is_err() {
        return Err(format!(
            "invalid attention capacity {capacity}. Supply a positive INT64 slot count"
        ));
    }
    let attention = graph
        .nodes()
        .values()
        .filter(|node| node.domain().is_empty() && node.op_type == "Attention")
        .map(|node| node.id())
        .collect::<Vec<_>>();
    if attention.is_empty() {
        return Err("logical prefix requires fixed all-visible Attention".into());
    }
    let mut verified = Vec::new();
    let mut shared = None;
    for id in attention {
        let node = graph.node(id);
        if node.inputs().len() != 4
            || node.outputs().len() != 1
            || !matches!(node.attr("is_causal"), None | Some(Attribute::Int(0)))
        {
            return Err(format!(
                "logical prefix requires the fixed Attention ABI at {id:?}"
            ));
        }
        let mask = input(node, 3)?;
        let positions = match shared {
            Some((previous, positions)) if previous == mask => positions,
            Some(_) => return Err("fixed Attention layers disagree on their causal mask. Use one shared position tensor for fixed prefix reads".into()),
            None => {
                let causal = producer(graph, mask, "LessOrEqual")?;
                if !canonical_slots(graph, input(causal, 0)?, capacity) {
                    return Err(format!(
                        "logical prefix requires causal slots [0, {capacity}) at {id:?}. Use the full mask for other slot orders"
                    ));
                }
                let positions = position_rows(graph, input(causal, 1)?)?;
                shared = Some((mask, positions));
                positions
            }
        };
        let verify_read = |slot| {
            let output = input(node, slot)?;
            let cast = producer(graph, output, "Cast").ok();
            let present = match cast {
                Some(cast) => input(cast, 0)?,
                None => output,
            };
            let scatter = graph
                .value(present)
                .producer()
                .and_then(|id| graph.try_node(id))
                .ok_or_else(|| {
                    format!("fixed attention {id:?} input {slot} requires a scatter producer")
                })?;
            if !writes_positions(graph, scatter, positions)?
                || !matches!(graph.value(present).tensor_shape().map(Vec::as_slice), Some([Dim::Static(1), _, Dim::Static(n), _]) if *n == capacity)
                || graph.value(output).tensor_dtype() != Some(DataType::Float32)
                || graph.value(output).tensor_shape() != graph.value(present).tensor_shape()
                || (cast.is_some()
                    && (graph.value(output).is_graph_output() || graph.num_uses(output) != 1))
            {
                return Err(format!(
                    "logical prefix requires fixed BNSH K/V, exclusive casts and shared linear write positions at {id:?} input {slot}"
                ));
            }
            Ok((cast.map(Node::id), present, output))
        };
        verified.push((id, verify_read(1)?, verify_read(2)?));
    }
    let (mask, positions) = shared.ok_or("logical prefix has no shared causal mask")?;
    if graph.value(mask).tensor_dtype() != Some(DataType::Bool)
        || graph
            .value(mask)
            .tensor_shape()
            .is_none_or(|shape| shape.len() != 4)
        || graph.value(positions).tensor_dtype() != Some(DataType::Int64)
        || !matches!(
            graph.value(positions).tensor_shape().map(Vec::as_slice),
            Some([Dim::Static(1), _])
        )
    {
        return Err(
            "logical prefix requires rank-four boolean masks and rank-two INT64 positions".into(),
        );
    }

    let shape_param = i64_vector(graph, &[-1]);
    let zero = i64_vector(graph, &[0]);
    let sentinel = i64_vector(graph, &[-1]);
    let one = i64_vector(graph, &[1]);
    let kv_axis = i64_vector(graph, &[2]);
    let mask_axis = i64_vector(graph, &[3]);
    let flat_len = Dim::Symbolic(graph.create_symbol(None));
    let flat = graph.create_value(DataType::Int64, vec![flat_len]);
    append(graph, "Reshape", &[positions, shape_param], flat);
    // The sentinel gives empty position tensors an exclusive end of zero.
    let sentinel_len = Dim::Symbolic(graph.create_symbol(None));
    let with_sentinel = graph.create_value(DataType::Int64, vec![sentinel_len]);
    let mut concat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(flat), Some(sentinel)],
        vec![with_sentinel],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(0));
    graph.insert_node(concat);
    let max = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
    append(graph, "ReduceMax", &[with_sentinel, zero], max);
    let end = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
    append(graph, "Add", &[max, one], end);
    let active = Dim::Symbolic(graph.create_symbol(None));
    let slice = |graph: &mut Graph, value, axis_value, axis: usize| {
        let input = graph.value(value);
        let mut shape = input.shape().to_vec();
        shape[axis] = active;
        let output = graph.create_value(input.dtype(), shape);
        append(graph, "Slice", &[value, zero, end, axis_value], output);
        output
    };
    let mask = slice(graph, mask, mask_axis, 3);
    for (id, key, value) in verified {
        let mut node = graph.node(id).clone();
        for (slot, (cast, present, output)) in [(1, key), (2, value)] {
            let sliced = slice(graph, present, kv_axis, 2);
            let Some(cast) = cast else {
                node.set_input(slot, Some(sliced));
                continue;
            };
            let mut cast_node = graph.node(cast).clone();
            cast_node.set_input(0, Some(sliced));
            let shape = graph.value(sliced).shape().to_vec();
            graph
                .value_mut(output)
                .set_tensor_facts(DataType::Float32, shape);
            graph.replace_node(cast, cast_node);
        }
        node.set_input(3, Some(mask));
        graph.replace_node(id, node);
    }
    Ok(())
}
