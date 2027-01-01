//! Constant folding: replace a node whose inputs are *all* constant
//! (initializers) with a precomputed initializer.
//!
//! ## Boundary (deliberately conservative)
//!
//! Fully general constant folding needs a kernel executor — the optimizer has
//! none — so this pass folds only what the IR can compute *directly and
//! exactly*, reusing the lessons of the loader's "const-fold-lite"
//! (`crates/nxrt-loader/src/shape_inference.rs`):
//!
//! * **`Constant`** nodes are materialized into initializers (always safe).
//! * **`Shape`** on a fully-static input becomes an `int64` initializer.
//! * **Integer `Add`/`Sub`/`Mul`/`Neg`/`Abs`**, integer comparisons, and
//!   **`Where`** evaluate small `int32`/`int64` tensors with multidirectional
//!   broadcasting where the schema supports it. Arithmetic uses checked operations.
//! * **`CumSum`** folds integers and exact integer-valued FP32 scans.
//! * **Integer `ReduceMin`/`ReduceMax`** fold nonempty constant tensors over all axes.
//! * **`ConstantOfShape`** fills a bounded shape with exact bytes from a single
//!   integer or FP32 value.
//! * **`Concat`** of constant tensors along a static axis (used to assemble a
//!   `Reshape` shape from a literal prefix plus a folded `Shape` suffix).
//! * **`Gather`**, **`Unsqueeze`**, and **`Range`** on small constant integer
//!   tensors evaluate shape vectors, preserving signed indices, output-axis
//!   semantics, and checked arithmetic.
//! * **Integer `Expand`/`Slice`** and boolean `And` and **boolean or integer `Cast` to FP32/INT64** evaluate
//!   bounded index and mask operands. **FP32 `Trilu`** retains the selected
//!   triangular payload and writes positive zero outside it.
//! * **`ScatterND`** with verified full row-major overwrite reduces to
//!   its updates tensor.
//! * **`Reshape`/`Transpose`** of a constant tensor are pure data relayouts —
//!   no arithmetic, no precision loss, output size never exceeds input size —
//!   so they are folded **regardless of tensor size** (see
//!   [`MAX_WEIGHT_FOLD_ELEMS`]). Model builders emit these around quantized
//!   MoE expert weights to reorder HF's `gate_up_proj` layout into the
//!   interleaved layout `QMoE`'s CPU/CUDA kernels require (e.g. mobius's
//!   `_interleave_gate_up_rows`), relying on the runtime to fold them into a
//!   literal initializer at load time — exactly what stock ORT's own
//!   constant-folding does. Without this, downstream weight-placement
//!   analysis (which requires `QMoE`'s expert-weight inputs to be literal
//!   initializers) fails on a semantically-valid graph.
//!
//! Small shape computations are bounded to [`MAX_FOLD_ELEMS`] elements.
//! `Reshape`/`Transpose` use the much larger
//! [`MAX_WEIGHT_FOLD_ELEMS`] instead, since folding them is just a bounded
//! memcpy/permute with no combinatorial cost. Dispatch is purely on op type —
//! no model-specific names. The invariant is: **never produce a wrong
//! constant.** When in doubt, do not fold.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use nxrt_ir::{
    Attribute, DataType, Graph, NodeId, TensorData, ValueId, WeightRef, as_static_shape,
    broadcast_shapes, checked_numel, is_fully_static, read_vec_le, static_shape,
};

use nxrt_ir::graph_rewrite::Result;
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};

/// Upper bound on the number of elements this pass will materialize for
/// `Shape`/`Add`/`Sub`/`Mul`/`Concat`. Keeps folding limited to
/// shape-computation-sized tensors.
pub(crate) const MAX_FOLD_ELEMS: usize = 1024;

/// Bound coordinate comparisons across scatter proofs without materializing Concat.
const MAX_SCATTER_COLUMN_CHECKS: usize = 512 * 1024;
/// Cap rank to bound per-element coordinate work in dense folds.
const MAX_DENSE_FOLD_RANK: usize = 16;
/// At most 4 MiB from folds larger than `MAX_FOLD_ELEMS`; the widest supported
/// element takes eight bytes. Shared-storage views do not materialize new bytes.
const DENSE_FOLD_PASS_ELEMS: usize = 512 * 1024;

/// Upper bound on the number of elements `Reshape`/`Transpose` will
/// materialize. These ops never grow data (output size == input size) and
/// perform no arithmetic, so they are safe to fold at weight scale; this is
/// only a sanity ceiling against a corrupt/adversarial shape, not a
/// performance-motivated limit like [`MAX_FOLD_ELEMS`].
///
/// Correctness-wise this bound is deliberately generous. It has no *load-time
/// cost* budget attached: `"basic"` optimization (this pass plus dead-node
/// elimination) now runs unconditionally on the production native-decode load
/// path (`nxrt-engine::native_decode::{load,proposer}`), so a real
/// (non-tiny) model with a long `Reshape`/`Transpose` weight-relayout chain
/// over large expert tensors folds every time that model loads, not just
/// once. That is a legitimate follow-up (a byte/time budget, or scoping the
/// unconditional `"basic"` opt-in more narrowly) tracked separately — it does
/// not change the folds' correctness, which this pass still guarantees.
const MAX_WEIGHT_FOLD_ELEMS: usize = 1 << 30;

/// Folds constant-input nodes into initializers (bounded, integer/shape only).
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstantFolding;

impl ConstantFolding {
    /// Finish static coordinate arithmetic after private shape inference.
    /// Ordinary constant folding deliberately does not evaluate FP32 math.
    pub fn fold_static_indices(graph: &mut Graph) {
        let mut needed = graph
            .nodes()
            .values()
            .filter(|n| {
                n.is_default_domain()
                    && matches!(n.op_type.as_str(), "Gather" | "GatherND" | "GatherElements")
            })
            .filter_map(|n| n.inputs().get(1).copied().flatten())
            .filter(|&v| graph.value(v).producer().is_some())
            .collect::<HashSet<_>>();
        if needed.is_empty() {
            return;
        }
        let Ok(order) = graph.topological_order() else {
            return;
        };
        for &id in order.iter().rev() {
            let node = graph.node(id);
            if node.output_values().any(|v| needed.contains(&v))
                && node.is_default_domain()
                && matches!(
                    node.op_type.as_str(),
                    "Cast"
                        | "Add"
                        | "Mul"
                        | "Sub"
                        | "Div"
                        | "Max"
                        | "Min"
                        | "Greater"
                        | "Less"
                        | "Where"
                        | "Abs"
                        | "Neg"
                        | "Log"
                        | "Floor"
                )
            {
                needed.extend(node.input_values());
            }
        }
        let mut budget = DENSE_FOLD_PASS_ELEMS;
        for id in order {
            let n = graph.node(id);
            let [Some(out)] = *n.outputs() else { continue };
            if !needed.contains(&out)
                || graph.value(out).is_graph_output()
                || !n.is_default_domain()
                || n.has_runtime_artifact()
                || !n.overload.is_empty()
                || !graph
                    .effective_opset(n)
                    .is_some_and(|v| (13..=29).contains(&v))
            {
                continue;
            }
            let dtype = graph.value(out).dtype();
            if budget == 0 {
                break;
            }
            let t = match n.op_type.as_str() {
                "Cast" if dtype == DataType::Int64 => static_indices(graph, n, &mut budget),
                "Cast" if dtype == DataType::Float32 => fold_integer_cast(graph, n, budget),
                "Where" => fold_where(graph, n, budget),
                "Gather" => fold_index_table(graph, n, budget),
                "Neg" | "Abs" if n.attributes.is_empty() => fold_signed_unary(graph, n, budget),
                "Add" | "Mul" | "Sub" | "Div" | "Max" | "Min" | "Greater" | "Less"
                    if n.attributes.is_empty() && dtype != DataType::Float32 =>
                {
                    fold_binary_with_limits(graph, n, budget, budget)
                }
                _ => None,
            };
            if let Some(t) = t
                && t.dtype == dtype
                && t.dims.len() == graph.value(out).shape().len()
                && graph
                    .value(out)
                    .shape()
                    .iter()
                    .zip(&t.dims)
                    .all(|(d, &size)| !matches!(d, nxrt_ir::Dim::Static(k) if *k != size))
            {
                budget = budget.saturating_sub(t.data.len() / dtype.byte_size());
                replace_with_initializer(graph, id, out, t);
            }
        }
    }

    /// Materialize only selected static `Shape` expressions. This lets a
    /// region compiler establish a metadata operand without enabling other
    /// constant folds or changing the authored graph.
    pub fn fold_static_shapes(graph: &mut Graph, nodes: impl IntoIterator<Item = NodeId>) {
        for id in nodes {
            let Some(node) = graph.try_node(id) else {
                continue;
            };
            if !node.is_default_domain() || node.op_type != "Shape" || node.has_runtime_artifact() {
                continue;
            }
            let [Some(output)] = node.outputs() else {
                continue;
            };
            let output = *output;
            // A compiled region still needs a producing kernel at its boundary.
            if graph.value(output).is_graph_output() || !graph.has_uses(output) {
                continue;
            }
            if let Some(tensor) = fold_shape(graph, node) {
                replace_with_initializer(graph, id, output, tensor);
            }
        }
    }
}

impl OptimizationPass for ConstantFolding {
    fn name(&self) -> &str {
        "ConstantFolding"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(nid, node)| is_candidate(node).then_some(nid))
            .collect();
        let mut unresolved = HashMap::with_capacity(candidates.len());
        let mut dependents: HashMap<ValueId, Vec<NodeId>> =
            HashMap::with_capacity(candidates.len());
        // Match ascending fixpoint passes: higher IDs made ready during a wave
        // join it, while lower/equal IDs wait for the next wave.
        let mut current_wave = BinaryHeap::new();
        let mut next_wave = BinaryHeap::new();

        for nid in candidates {
            let node = graph.node(nid);
            let Some(inputs) = unresolved_inputs(graph, node) else {
                continue;
            };
            let count = inputs.len();
            unresolved.insert(nid, count);
            if count == 0 {
                current_wave.push(Reverse(nid.0));
            } else {
                for input in inputs {
                    dependents.entry(input).or_default().push(nid);
                }
            }
        }

        let mut dense_elements_left = DENSE_FOLD_PASS_ELEMS;
        while !current_wave.is_empty() {
            while let Some(Reverse(raw_nid)) = current_wave.pop() {
                let nid = NodeId(raw_nid);
                if unresolved.remove(&nid).is_none() || !graph.nodes().contains(nid) {
                    continue;
                }
                let node = graph.node(nid);
                let Some(out) = node.outputs()[0] else {
                    continue;
                };
                // Leave unused outputs for DCE without spending fold budget on them.
                if !graph
                    .try_value(out)
                    .is_some_and(|value| value.is_graph_output() || graph.has_uses(out))
                {
                    continue;
                }
                let Some(tensor) = fold_node(graph, node, &mut dense_elements_left) else {
                    continue;
                };

                if !replace_with_initializer(graph, nid, out, tensor) {
                    continue;
                }

                for consumer in dependents.remove(&out).unwrap_or_default() {
                    let Some(count) = unresolved.get_mut(&consumer) else {
                        continue;
                    };
                    *count -= 1;
                    if *count == 0 {
                        let wave = if consumer.0 > nid.0 {
                            &mut current_wave
                        } else {
                            &mut next_wave
                        };
                        wave.push(Reverse(consumer.0));
                    }
                }
            }
            std::mem::swap(&mut current_wave, &mut next_wave);
        }
        fold_scatter_overwrites(graph);
        Ok(())
    }
}

fn replace_with_initializer(
    graph: &mut Graph,
    node: NodeId,
    output: ValueId,
    tensor: TensorData,
) -> bool {
    graph.remove_node(node);
    if graph.try_value(output).is_none() {
        return false;
    }
    let mut value = graph.value_mut(output);
    value.set_dtype(tensor.dtype);
    value.set_shape(static_shape(tensor.dims.iter().copied()));
    graph.set_initializer(output, WeightRef::Inline(tensor.into()));
    true
}

fn is_candidate(node: &nxrt_ir::Node) -> bool {
    matches!(node.domain(), "" | "ai.onnx")
        && node.outputs().len() == 1
        && matches!(
            node.op_type.as_str(),
            "Constant"
                | "Shape"
                | "Size"
                | "Identity"
                | "Div"
                | "Mod"
                | "Neg"
                | "Abs"
                | "Min"
                | "Max"
                | "Squeeze"
                | "Add"
                | "Sub"
                | "Mul"
                | "Concat"
                | "Reshape"
                | "Transpose"
                | "Gather"
                | "Unsqueeze"
                | "Range"
                | "ReduceMin"
                | "ReduceMax"
                | "Equal"
                | "Greater"
                | "GreaterOrEqual"
                | "Less"
                | "LessOrEqual"
                | "And"
                | "CumSum"
                | "GatherElements"
                | "ScatterElements"
                | "Where"
                | "ConstantOfShape"
                | "Expand"
                | "Slice"
                | "Cast"
                | "Trilu"
        )
}

fn unresolved_inputs(graph: &Graph, node: &nxrt_ir::Node) -> Option<Vec<ValueId>> {
    match node.op_type.as_str() {
        "Constant" => Some(Vec::new()),
        "Gather" if selected_shape(graph, node).is_some() => Some(Vec::new()),
        "Shape" | "Size" => {
            let input = node.inputs().first().copied().flatten()?;
            let Some(shape) = graph.try_value(input)?.tensor_shape() else {
                return Some(vec![input]);
            };
            let span = if node.op_type == "Shape" {
                crate::expression::span(graph, node)?
            } else {
                shape
            };
            if span.len() <= MAX_FOLD_ELEMS && is_fully_static(span) {
                Some(Vec::new())
            } else {
                Some(vec![input])
            }
        }
        "Add" | "Sub" | "Mul" | "Div" | "Mod" | "Min" | "Max" | "Equal" | "Greater"
        | "GreaterOrEqual" | "Less" | "LessOrEqual" | "And" => {
            if node.inputs().len() != 2 {
                return None;
            }
            let inputs = [node.inputs()[0]?, node.inputs()[1]?];
            Some(
                inputs
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        "Concat" | "Gather" | "Unsqueeze" | "Squeeze" | "Range" | "Where" | "ConstantOfShape"
        | "Expand" | "Cast" | "CumSum" | "GatherElements" | "ScatterElements" => {
            if node.inputs().is_empty() {
                return None;
            }
            let inputs: Vec<ValueId> = node.inputs().iter().copied().collect::<Option<_>>()?;
            Some(
                inputs
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        "Slice" | "Trilu" | "Neg" | "Abs" | "Identity" | "ReduceMin" | "ReduceMax" => Some(
            node.input_values()
                .filter(|&input| inline_const(graph, input).is_none())
                .collect(),
        ),
        "Reshape" => {
            if node.attr("allowzero").and_then(Attribute::as_int) == Some(1) {
                return None; // rare `allowzero=1` semantics: bail conservatively
            }
            let data = node.inputs().first().copied().flatten()?;
            let shape = node.inputs().get(1).copied().flatten()?;
            Some(
                [data, shape]
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        "Transpose" => {
            let data = node.inputs().first().copied().flatten()?;
            Some(
                [data]
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        _ => None,
    }
}

fn fold_node(
    graph: &Graph,
    node: &nxrt_ir::Node,
    dense_elements_left: &mut usize,
) -> Option<TensorData> {
    let mut fold_dense = |fold: fn(&Graph, &nxrt_ir::Node, usize) -> Option<TensorData>| {
        let limit = (*dense_elements_left).max(MAX_FOLD_ELEMS);
        let tensor = fold(graph, node, limit)?;
        let elements = tensor.data.len() / tensor.dtype.byte_size();
        if elements > MAX_FOLD_ELEMS {
            *dense_elements_left -= elements;
        }
        Some(tensor)
    };
    match node.op_type.as_str() {
        "Constant" => eval_constant(node),
        "Neg" | "Abs" if graph.effective_opset(node)? >= 6 && node.attributes.is_empty() => {
            fold_signed_unary(graph, node, MAX_FOLD_ELEMS)
        }
        "Shape" => fold_shape(graph, node),
        "Size"
            if crate::expression::plain(node)
                && node.attributes.is_empty()
                && node.inputs().len() == 1 =>
        {
            let shape = graph.value(node.inputs()[0]?).tensor_shape()?;
            let size = i64::try_from(checked_numel(&as_static_shape(shape)?)?).ok()?;
            Some(TensorData::from_raw(
                DataType::Int64,
                vec![],
                size.to_le_bytes().to_vec(),
            ))
        }
        "Identity" => {
            let [Some(input)] = node.inputs() else {
                return None;
            };
            if graph.effective_opset(node)? < 1 || !node.attributes.is_empty() {
                return None;
            }
            let tensor = inline_const(graph, *input)?;
            bounded_int_numel(tensor)?;
            Some(tensor.clone())
        }
        "Add" | "Sub" | "Mul" | "Div" | "Mod" | "Min" | "Max" | "Equal" => {
            fold_binary_int(graph, node, MAX_FOLD_ELEMS)
        }
        "Greater" | "GreaterOrEqual" | "Less" | "LessOrEqual" => fold_dense(fold_binary_int),
        "And" => fold_dense(fold_and),
        "CumSum" => fold_dense(fold_cumsum),
        "GatherElements" | "ScatterElements" => fold_dense(fold_indexed_elements),
        "Where" => fold_where(graph, node, MAX_FOLD_ELEMS),
        "ConstantOfShape" => fold_dense(fold_constant_of_shape),
        "Expand" => fold_dense(fold_expand),
        "Slice" => fold_slice(graph, node),
        "Cast" => fold_dense(fold_integer_cast),
        "Trilu" => fold_dense(fold_trilu),
        "Concat" => fold_concat(graph, node),
        "Reshape" => fold_reshape(graph, node),
        "Transpose" => fold_transpose(graph, node),
        "Gather" => selected_shape(graph, node).or_else(|| fold_gather(graph, node)),
        "Unsqueeze" => fold_unsqueeze(graph, node, DENSE_FOLD_PASS_ELEMS),
        "Squeeze" => fold_squeeze(graph, node),
        "Range" => fold_range(graph, node),
        "ReduceMin" | "ReduceMax" => fold_full_integer_extremum(graph, node),
        _ => None,
    }
}

/// Perform the proof after the constant worklist has materialized index cones.
fn fold_scatter_overwrites(graph: &mut Graph) {
    let candidates: Vec<_> = graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            (node.op_type == "ScatterND"
                && matches!(node.domain(), "" | "ai.onnx")
                && node.overload.is_empty()
                && !node.has_runtime_artifact())
            .then_some(id)
        })
        .collect();
    if candidates.is_empty() {
        return;
    }
    let captures: HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let mut column_budget = MAX_SCATTER_COLUMN_CHECKS;
    for id in candidates {
        let node = graph.node(id);
        let Some((output, updates)) = full_scatter_overwrite(graph, node, &mut column_budget)
        else {
            continue;
        };
        if graph.value(output).is_graph_output() || captures.contains(&output) {
            // Keep public or lexically captured value names and their metadata.
            let mut identity =
                nxrt_ir::Node::new(id, "Identity", vec![Some(updates)], vec![output]);
            identity.name.clone_from(&node.name);
            identity.domain().clone_from(&node.domain());
            identity.version = node.version;
            identity.doc_string.clone_from(&node.doc_string);
            graph.replace_node(id, identity);
        } else {
            graph.replace_all_uses(output, updates);
            graph.remove_node(id);
        }
    }
}

fn full_scatter_overwrite(
    graph: &Graph,
    node: &nxrt_ir::Node,
    column_budget: &mut usize,
) -> Option<(ValueId, ValueId)> {
    let opset = graph.effective_opset(node)?;
    if opset < 11 {
        return None;
    }
    if !node.attributes.is_empty()
        && (opset < 16
            || node.attributes.len() != 1
            || node.attr("reduction").and_then(Attribute::as_str) != Some("none"))
    {
        return None;
    }
    let [Some(data), Some(indices), Some(updates)] = node.inputs() else {
        return None;
    };
    let [Some(output)] = node.outputs() else {
        return None;
    };
    let (data, updates_value, output_value) = (
        graph.try_value(*data)?,
        graph.try_value(*updates)?,
        graph.try_value(*output)?,
    );
    if data.dtype().byte_size() == 0
        || data.dtype() != updates_value.dtype()
        || data.dtype() != output_value.dtype()
        || updates_value.layout != output_value.layout
        || data.tensor_shape()? != updates_value.tensor_shape()?
        || data.tensor_shape()? != output_value.tensor_shape()?
    {
        return None;
    }
    let shape = as_static_shape(data.tensor_shape()?)?;
    let rank = shape.len();
    let indices_value = graph.try_value(*indices)?;
    if rank == 0 || indices_value.dtype() != DataType::Int64 || indices_value.is_graph_input() {
        return None;
    }
    let indices_shape = as_static_shape(indices_value.tensor_shape()?)?;
    let [index_grid @ .., index_depth] = indices_shape.as_slice() else {
        return None;
    };
    if *index_depth != rank || index_grid != shape {
        return None;
    }
    if let Some(indices) = inline_const(graph, *indices) {
        if indices.dtype != DataType::Int64 || indices.dims != indices_shape {
            return None;
        }
        let values = read_bounded_int(indices)?;
        for (mut row, actual) in values.chunks_exact(rank).enumerate() {
            for (&extent, &coordinate) in shape.iter().rev().zip(actual.iter().rev()) {
                if coordinate != (row % extent) as i64 {
                    return None;
                }
                row /= extent;
            }
        }
    } else {
        prove_scatter_concat_columns(graph, indices_value.producer()?, &shape, column_budget)?;
    }
    Some((*output, *updates))
}

/// Each singleton column supplies one axis of every coordinate. Test those
/// columns directly so a wide index tuple cannot force Concat materialization.
fn prove_scatter_concat_columns(
    graph: &Graph,
    concat: NodeId,
    shape: &[usize],
    budget: &mut usize,
) -> Option<()> {
    let rank = shape.len();
    if rank == 0 {
        return None;
    }
    let rows = bounded_dense_numel(shape, *budget / rank)?;
    let concat = graph.try_node(concat)?;
    if concat.op_type != "Concat"
        || !matches!(concat.domain(), "" | "ai.onnx")
        || !concat.overload.is_empty()
        || concat.has_runtime_artifact()
        || graph.effective_opset(concat)? < 4
        || concat.attributes.len() != 1
        || normalize_axis(concat.attr("axis")?.as_int()?, rank + 1)? != rank
        || concat.inputs().len() != rank
        || concat.inputs().iter().any(Option::is_none)
        || concat.outputs().len() != 1
    {
        return None;
    }

    // Charge attempted proofs too. For an empty grid, each input still needs
    // its metadata and initializer checked.
    *budget = budget.checked_sub(rows.max(1).checked_mul(rank)?)?;
    let column_shape: Vec<_> = shape.iter().copied().chain([1]).collect();
    for (axis, input) in concat.input_values().enumerate() {
        let value = graph.try_value(input)?;
        let column = inline_const(graph, input)?;
        if value.dtype() != DataType::Int64
            || as_static_shape(value.tensor_shape()?)? != column_shape
            || column.dtype != DataType::Int64
            || column.dims != column_shape
        {
            return None;
        }
        bounded_dense_int_numel(column, rows)?;
        if rows != 0 {
            let stride = checked_numel(&shape[axis + 1..])?;
            let extent = shape[axis];
            for (row, bytes) in column.data.chunks_exact(8).enumerate() {
                let actual = i64::from_le_bytes(bytes.try_into().ok()?);
                let expected = i64::try_from((row / stride) % extent).ok()?;
                if actual != expected {
                    return None;
                }
            }
        }
    }
    Some(())
}

/// The inline constant tensor backing `value`, if any (external weights, which
/// are large, are never folded).
fn inline_const(graph: &Graph, value: ValueId) -> Option<&TensorData> {
    if !graph.is_constant_initializer(value) {
        return None;
    }
    match graph.initializers().get(&value)? {
        WeightRef::Inline(t) => Some(t),
        WeightRef::External { .. } | WeightRef::Unresolved { .. } => None,
    }
}

/// Materialize a `Constant` node's value into a concrete [`TensorData`].
fn eval_constant(node: &nxrt_ir::Node) -> Option<TensorData> {
    if let Some(Attribute::Float(value)) = node.attr("value_float") {
        return Some(TensorData::from_raw(
            DataType::Float32,
            vec![],
            value.to_le_bytes().to_vec(),
        ));
    }
    if let Some(Attribute::Tensor(t)) = node.attr("value") {
        return Some(t.clone());
    }
    if let Some(ints) = node.attr("value_ints").and_then(Attribute::as_ints) {
        let mut data = Vec::with_capacity(ints.len() * 8);
        for &i in ints {
            data.extend_from_slice(&i.to_le_bytes());
        }
        return Some(TensorData::from_raw(
            DataType::Int64,
            vec![ints.len()],
            data,
        ));
    }
    if let Some(i) = node.attr("value_int").and_then(Attribute::as_int) {
        return Some(TensorData::from_raw(
            DataType::Int64,
            Vec::new(),
            i.to_le_bytes().to_vec(),
        ));
    }
    None
}

/// Fold `Shape(x)` when `x` has a fully-static shape into an `int64` vector,
/// honoring the optional `start`/`end` slice attributes (Python-style
/// slicing semantics: negative indices count from the end, out-of-range
/// values clamp).
// Resolve statically selected axes without requiring the entire input to
// be static. A scalar index yields a scalar, even for a single selected axis.
fn selected_shape(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let shape = graph
        .value(node.inputs().first().copied().flatten()?)
        .producer()?;
    if graph.node(shape).op_type != "Shape" {
        return None;
    }
    let idx = inline_const(graph, node.inputs().get(1).copied().flatten()?)?;
    if idx.data.len() > MAX_FOLD_ELEMS * 8 {
        return None;
    }
    let (values, rank) = crate::expression::selected_dimensions(graph, node)?;
    let dims = if rank == 0 {
        vec![]
    } else {
        vec![values.len()]
    };
    Some(TensorData::from_raw(
        DataType::Int64,
        dims,
        values.into_iter().flat_map(i64::to_le_bytes).collect(),
    ))
}

fn fold_shape(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let span = crate::expression::span(graph, node)?;
    if span.len() > MAX_FOLD_ELEMS {
        return None;
    }
    let dims = as_static_shape(span)?;
    let sliced = &dims;
    let mut data = Vec::with_capacity(sliced.len() * 8);
    for &d in sliced {
        data.extend_from_slice(&i64::try_from(d).ok()?.to_le_bytes());
    }
    Some(TensorData::from_raw(
        DataType::Int64,
        vec![sliced.len()],
        data,
    ))
}

/// Convert a row-major index into an operand index after valid broadcasting.
/// Nonempty operands and the result have already passed the small tensor bound.
fn broadcast_offset(shape: &[usize], output: &[usize], mut index: usize) -> usize {
    let mut offset = 0;
    let mut stride = 1;
    for (&dim, &out_dim) in shape.iter().rev().zip(output.iter().rev()) {
        if dim != 1 {
            offset += (index % out_dim) * stride;
        }
        stride *= dim;
        index /= out_dim;
    }
    offset
}

type IntegerBinary = fn(i64, i64) -> Option<i64>;

fn fold_signed_unary(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    let [Some(id)] = node.inputs() else {
        return None;
    };
    let x = inline_const(graph, *id)?;
    let unary = if node.op_type == "Abs" {
        i64::checked_abs
    } else {
        i64::checked_neg
    };
    let values = read_dense_int(x, limit)?
        .into_iter()
        .map(unary)
        .collect::<Option<Vec<_>>>()?;
    encode_int(x.dtype, x.dims.clone(), values)
}

/// Fold checked integer arithmetic and comparisons in a bounded shape cone.
fn fold_binary_int(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    fold_binary_with_limits(graph, node, MAX_FOLD_ELEMS, limit)
}

fn fold_binary_with_limits(
    graph: &Graph,
    node: &nxrt_ir::Node,
    input_limit: usize,
    limit: usize,
) -> Option<TensorData> {
    let [Some(a), Some(b)] = node.inputs() else {
        return None;
    };
    let (a, b) = (inline_const(graph, *a)?, inline_const(graph, *b)?);
    if a.dtype != b.dtype {
        return None;
    }
    let opset = graph.effective_opset(node);
    if a.dims != b.dims && (opset? < 7 || (node.op_type != "Mod" && !node.attributes.is_empty())) {
        return None;
    }
    let (dtype, evaluate): (DataType, IntegerBinary) = match node.op_type.as_str() {
        "Add" => (a.dtype, i64::checked_add),
        "Sub" => (a.dtype, i64::checked_sub),
        "Mul" => (a.dtype, i64::checked_mul),
        "Mod" if opset? >= 10 && node.attributes.keys().all(|k| k == "fmod") => {
            match node.attr("fmod").map(|a| a.as_int()) {
                None | Some(Some(0)) => (a.dtype, |x, y| {
                    // ONNX default remainder follows the divisor, including negative steps.
                    let r = x.checked_rem(y)?;
                    if r != 0 && (r < 0) != (y < 0) {
                        r.checked_add(y)
                    } else {
                        Some(r)
                    }
                }),
                Some(Some(1)) => (a.dtype, i64::checked_rem),
                _ => return None,
            }
        }
        "Div" if opset? >= 7 && node.attributes.is_empty() => (a.dtype, i64::checked_div),
        "Min" if opset? >= 12 && node.attributes.is_empty() => (a.dtype, |a, b| Some(a.min(b))),
        "Max" if opset? >= 12 && node.attributes.is_empty() => (a.dtype, |a, b| Some(a.max(b))),
        "Equal" if opset.is_some() && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs == rhs)))
        }
        "Greater" if opset? >= 9 && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs > rhs)))
        }
        "GreaterOrEqual" if opset? >= 12 && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs >= rhs)))
        }
        "LessOrEqual" if opset? >= 12 && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs <= rhs)))
        }
        "Less" if opset? >= 9 && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs < rhs)))
        }
        _ => return None,
    };
    let output = broadcast_shapes(&a.dims, &b.dims).ok()?;
    let count = bounded_dense_numel(&output, limit)?;
    let (left, right) = (
        read_dense_int(a, input_limit)?,
        read_dense_int(b, input_limit)?,
    );
    let mut bytes = Vec::with_capacity(count * dtype.byte_size());
    for i in 0..count {
        let lhs = left[broadcast_offset(&a.dims, &output, i)];
        let rhs = right[broadcast_offset(&b.dims, &output, i)];
        let value = evaluate(lhs, rhs)?;
        match dtype {
            DataType::Int32 => bytes.extend_from_slice(&i32::try_from(value).ok()?.to_le_bytes()),
            DataType::Int64 => bytes.extend_from_slice(&value.to_le_bytes()),
            DataType::Bool => bytes.push(value as u8),
            _ => return None,
        }
    }
    Some(TensorData::from_raw(dtype, output, bytes))
}

/// Select integer values with a constant boolean condition and ONNX broadcast.
fn fold_where(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 9 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(condition), Some(left), Some(right)] = node.inputs() else {
        return None;
    };
    let condition = inline_const(graph, *condition)?;
    let left = inline_const(graph, *left)?;
    let right = inline_const(graph, *right)?;
    if condition.dtype != DataType::Bool || left.dtype != right.dtype {
        return None;
    }
    if bounded_dense_numel(&condition.dims, limit)? != condition.data.len()
        || condition.data.iter().any(|&value| value > 1)
    {
        return None;
    }
    bounded_dense_int_numel(left, limit)?;
    bounded_dense_int_numel(right, limit)?;
    let output = broadcast_shapes(&left.dims, &right.dims).ok()?;
    let output = broadcast_shapes(&condition.dims, &output).ok()?;
    let count = bounded_dense_numel(&output, limit)?;
    let width = left.dtype.byte_size();
    let mut bytes = Vec::with_capacity(count * width);
    for i in 0..count {
        let condition_index = broadcast_offset(&condition.dims, &output, i);
        let selected = if condition.data[condition_index] == 1 {
            left
        } else {
            right
        };
        let offset = broadcast_offset(&selected.dims, &output, i) * width;
        bytes.extend_from_slice(&selected.data[offset..offset + width]);
    }
    Some(TensorData::from_raw(left.dtype, output, bytes))
}

fn fold_expand(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 8 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(data), Some(shape)] = node.inputs() else {
        return None;
    };
    let data = inline_const(graph, *data)?;
    bounded_int_numel(data)?;
    let shape = inline_const(graph, *shape)?;
    if shape.dtype != DataType::Int64 || shape.dims.len() != 1 {
        return None;
    }
    let requested = read_bounded_int(shape)?
        .into_iter()
        .map(|dim| usize::try_from(dim).ok())
        .collect::<Option<Vec<_>>>()?;
    let output = broadcast_shapes(&data.dims, &requested).ok()?;
    let count = bounded_dense_numel(&output, limit)?;
    let width = data.dtype.byte_size();
    let mut bytes = Vec::with_capacity(count * width);
    for i in 0..count {
        let offset = broadcast_offset(&data.dims, &output, i) * width;
        bytes.extend_from_slice(&data.data[offset..offset + width]);
    }
    Some(TensorData::from_raw(data.dtype, output, bytes))
}

/// Fold a single-axis Slice on a bounded integer tensor.
fn fold_slice(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    if graph.effective_opset(node)? < 10 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(data), Some(starts), Some(ends), rest @ ..] = node.inputs() else {
        return None;
    };
    if rest.len() > 2 {
        return None;
    }
    let data = inline_const(graph, *data)?;
    let count = bounded_int_numel(data)?;
    let starts = inline_const(graph, *starts)?;
    let index = |tensor: &TensorData| {
        if tensor.dtype != starts.dtype || tensor.dims != [1] {
            return None;
        }
        read_bounded_int(tensor)?.first().copied().map(i128::from)
    };
    let start = index(starts)?;
    let end = index(inline_const(graph, *ends)?)?;
    let optional = |slot: usize, default| match rest.get(slot).copied().flatten() {
        Some(id) => index(inline_const(graph, id)?),
        None => Some(default),
    };
    let raw_axis = i64::try_from(optional(0, 0)?).ok()?;
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], data.dims.len()).ok()?[0];
    let step = optional(1, 1)?;
    if step == 0 {
        return None;
    }
    let size = data.dims[axis] as i128;
    let width = data.dtype.byte_size();
    let resolve = |value| if value < 0 { value + size } else { value };
    let (start, span) = if size == 0 {
        (0, 0)
    } else if step > 0 {
        let start = resolve(start).clamp(0, size);
        (start, resolve(end).clamp(0, size) - start)
    } else {
        let start = resolve(start).clamp(0, size - 1);
        (start, start - resolve(end).clamp(-1, size - 1))
    };
    let sliced = if span <= 0 {
        0
    } else {
        ((span - 1) / step.abs() + 1) as usize
    };
    let mut dims = data.dims.clone();
    dims[axis] = sliced;
    let mut bytes = Vec::new();
    if count != 0 && sliced != 0 {
        let outer = checked_numel(&data.dims[..axis])?;
        let inner_bytes = checked_numel(&data.dims[axis + 1..])?.checked_mul(width)?;
        let extent = data.dims[axis];
        bytes.reserve(outer * sliced * inner_bytes);
        for row in 0..outer {
            for index in 0..sliced {
                let source = (start + index as i128 * step) as usize;
                let offset = (row * extent + source) * inner_bytes;
                bytes.extend_from_slice(&data.data[offset..offset + inner_bytes]);
            }
        }
    }
    Some(TensorData::from_raw(data.dtype, dims, bytes))
}

fn bool_data(data: &TensorData, limit: usize) -> Option<&[u8]> {
    (data.dtype == DataType::Bool
        && bounded_dense_numel(&data.dims, limit)? == data.data.len()
        && data.data.iter().all(|&value| value <= 1))
    .then_some(&data.data)
}

fn fold_and(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 7 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(left), Some(right)] = node.inputs() else {
        return None;
    };
    let left = inline_const(graph, *left)?;
    let right = inline_const(graph, *right)?;
    let shape = broadcast_shapes(&left.dims, &right.dims).ok()?;
    let elements = bounded_dense_numel(&shape, limit)?;
    let a = bool_data(left, limit)?;
    let b = bool_data(right, limit)?;
    let bytes = (0..elements)
        .map(|i| {
            a[broadcast_offset(&left.dims, &shape, i)] & b[broadcast_offset(&right.dims, &shape, i)]
        })
        .collect();
    Some(TensorData::from_raw(DataType::Bool, shape, bytes))
}

/// Evaluate a bounded FP32 coordinate expression only at an integer boundary.
/// Keep every intermediate in its declared precision. Log carries adjacent
/// results until rounding so an unstable bucket boundary declines the fold.
fn static_indices(graph: &Graph, cast: &nxrt_ir::Node, budget: &mut usize) -> Option<TensorData> {
    if cast.attributes.len() != 1
        || cast.attr("to")?.as_int()? != i64::from(DataType::Int64.to_onnx())
    {
        return None;
    }
    let [Some(mut id)] = *cast.inputs() else {
        return None;
    };
    let mut steps = Vec::new();
    let base = loop {
        if graph.value(id).dtype() != DataType::Float32 {
            return None;
        }
        if let Some(t) = inline_const(graph, id) {
            break t;
        }
        if steps.len() >= 16 {
            return None;
        }
        let n = graph.node(graph.value(id).producer()?);
        if !n.is_default_domain()
            || n.has_runtime_artifact()
            || !n.overload.is_empty()
            || !n.attributes.is_empty()
            || !(7..=29).contains(&graph.effective_opset(n)?)
            || n.outputs() != [Some(id)]
        {
            return None;
        }
        let (src, k) = match (n.op_type.as_str(), n.inputs()) {
            ("Log" | "Floor", [Some(x)]) => (*x, 0.),
            ("Add" | "Mul" | "Div" | "Sub", [Some(x), Some(c)]) => {
                let t = inline_const(graph, *c)?;
                if t.dtype != DataType::Float32 || !t.dims.is_empty() {
                    return None;
                }
                let k = f32::from_le_bytes(t.data.as_ref().try_into().ok()?);
                if !k.is_finite() {
                    return None;
                }
                (*x, k)
            }
            _ => return None,
        };
        steps.push((n.op_type.as_str(), k));
        id = src;
    };
    if steps.is_empty()
        || base.dtype != DataType::Float32
        || base.checked_expected_bytes()? != base.data.len()
    {
        return None;
    }
    let count = bounded_dense_numel(&base.dims, *budget)?;
    // Reserve room for the final Cast, charged by the caller on success.
    let work = count.checked_mul(steps.len())?;
    if work.checked_add(count)? > *budget {
        return None;
    }
    *budget -= work;
    let mut data = Vec::with_capacity(count * 8);
    for bytes in base.data.chunks_exact(4) {
        let x = f32::from_le_bytes(bytes.try_into().ok()?);
        if !x.is_finite() {
            return None;
        }
        let mut bounds = [x, x];
        for &(op, k) in steps.iter().rev() {
            let eval = |x: f32| match op {
                "Add" => x + k,
                "Sub" => x - k,
                "Mul" => x * k,
                "Div" => x / k,
                "Log" => x.ln(),
                "Floor" => x.floor(),
                _ => unreachable!(),
            };
            let [a, b] = bounds.map(eval);
            if !a.is_finite() || !b.is_finite() {
                return None;
            }
            bounds = [a.min(b), a.max(b)];
            if op == "Log" && bounds != [0., 0.] {
                bounds = [bounds[0].next_down(), bounds[1].next_up()];
            }
        }
        let [lo, hi] = bounds.map(f32::trunc);
        if lo != hi || lo < i64::MIN as f32 || lo >= -(i64::MIN as f32) {
            return None;
        }
        data.extend_from_slice(&(lo as i64).to_le_bytes());
    }
    Some(TensorData::from_raw(
        DataType::Int64,
        base.dims.clone(),
        data,
    ))
}

fn fold_integer_cast(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 6 || node.attributes.len() != 1 {
        return None;
    }
    let to = node.attr("to").and_then(Attribute::as_int)?;
    let [Some(data)] = node.inputs() else {
        return None;
    };
    let data = inline_const(graph, *data)?;
    // Stream each element directly into the folded result. Shape and mask
    // inputs can share their backing storage with other graph consumers.
    let width = match data.dtype {
        DataType::Bool => {
            bool_data(data, limit)?;
            1
        }
        DataType::Int32 | DataType::Int64 => {
            bounded_dense_int_numel(data, limit)?;
            data.dtype.byte_size()
        }
        _ => return None,
    };
    let values = data.data.chunks_exact(width).map(|bytes| match width {
        1 => i64::from(bytes[0]),
        4 => i64::from(i32::from_le_bytes(
            bytes.try_into().expect("four-byte chunk"),
        )),
        _ => i64::from_le_bytes(bytes.try_into().expect("eight-byte chunk")),
    });
    let (dtype, bytes) = match to {
        to if to == i64::from(DataType::Float32.to_onnx()) => (
            DataType::Float32,
            values
                .flat_map(|value| (value as f32).to_le_bytes())
                .collect(),
        ),
        to if to == i64::from(DataType::Int64.to_onnx()) => {
            (DataType::Int64, values.flat_map(i64::to_le_bytes).collect())
        }
        _ => return None,
    };
    Some(TensorData::from_raw(dtype, data.dims.clone(), bytes))
}

fn read_dense_int(tensor: &TensorData, limit: usize) -> Option<Vec<i64>> {
    bounded_dense_int_numel(tensor, limit)?;
    match tensor.dtype {
        DataType::Int32 => Some(read_i32(tensor)?.into_iter().map(i64::from).collect()),
        DataType::Int64 => read_i64(tensor),
        _ => None,
    }
}

fn encode_int(dtype: DataType, shape: Vec<usize>, values: Vec<i64>) -> Option<TensorData> {
    let mut bytes = Vec::with_capacity(values.len() * dtype.byte_size());
    for value in values {
        match dtype {
            DataType::Int32 => bytes.extend_from_slice(&i32::try_from(value).ok()?.to_le_bytes()),
            DataType::Int64 => bytes.extend_from_slice(&value.to_le_bytes()),
            _ => return None,
        }
    }
    Some(TensorData::from_raw(dtype, shape, bytes))
}

fn fold_cumsum(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 11
        || !node.attributes.iter().all(|(name, value)| {
            matches!(name.as_str(), "exclusive" | "reverse")
                && matches!(value.as_int(), Some(0 | 1))
        })
    {
        return None;
    }
    let [Some(input), Some(axis)] = node.inputs() else {
        return None;
    };
    let input = inline_const(graph, *input)?;
    let axis = inline_const(graph, *axis)?;
    if !axis.dims.is_empty() {
        return None;
    }
    let axis = normalize_axis(*read_bounded_int(axis)?.first()?, input.dims.len())?;
    // FP32 exactly represents all integers through 2^24. Bound the sum
    // of magnitudes so every reduction order is exact, including partial sums.
    let mut values = if input.dtype == DataType::Float32 {
        bounded_dense_numel(&input.dims, limit)?;
        if input.checked_expected_bytes()? != input.data.len() {
            return None;
        }
        let mut remaining = 1 << 24;
        input
            .data
            .chunks_exact(4)
            .map(|bytes| {
                let x = f32::from_le_bytes(bytes.try_into().ok()?);
                if x.fract() != 0.
                    || x.abs() > remaining as f32
                    || x.to_bits() == (-0.0f32).to_bits()
                {
                    return None;
                }
                remaining -= x.abs() as i32;
                Some(x as i64)
            })
            .collect::<Option<Vec<_>>>()?
    } else {
        read_dense_int(input, limit)?
    };
    if values.is_empty() {
        return Some(input.clone());
    }
    let axis_len = input.dims[axis];
    let stride: usize = input.dims[axis + 1..].iter().product();
    let exclusive = node.attr("exclusive").and_then(Attribute::as_int) == Some(1);
    let reverse = node.attr("reverse").and_then(Attribute::as_int) == Some(1);
    for block in values.chunks_exact_mut(axis_len * stride) {
        for lane in 0..stride {
            let mut sum = 0_i64;
            for i in 0..axis_len {
                let step = if reverse { axis_len - 1 - i } else { i };
                let element = &mut block[step * stride + lane];
                let next = sum.checked_add(*element)?;
                *element = if exclusive { sum } else { next };
                sum = next;
            }
        }
    }
    if input.dtype == DataType::Float32 {
        let bytes = values
            .into_iter()
            .flat_map(|v| (v as f32).to_le_bytes())
            .collect();
        return Some(TensorData::from_raw(input.dtype, input.dims.clone(), bytes));
    }
    encode_int(input.dtype, input.dims.clone(), values)
}

fn fold_indexed_elements(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    let version = graph.effective_opset(node)?;
    let (data, indices, updates) = match (node.op_type.as_str(), node.inputs()) {
        ("GatherElements", [Some(data), Some(indices)])
            if version >= 11 && node.attributes.keys().all(|key| key == "axis") =>
        {
            (*data, *indices, None)
        }
        ("ScatterElements", [Some(data), Some(indices), Some(updates)])
            if version >= 16
                && node
                    .attributes
                    .keys()
                    .all(|key| matches!(key.as_str(), "axis" | "reduction"))
                && matches!(node.attr("reduction"), Some(Attribute::String(value)) if value == b"add") =>
        {
            (*data, *indices, Some(*updates))
        }
        _ => return None,
    };
    let data = inline_const(graph, data)?;
    let indices = inline_const(graph, indices)?;
    let rank = data.dims.len();
    let axis_attr = match node.attr("axis") {
        Some(value) => value.as_int()?,
        None => 0,
    };
    let axis = normalize_axis(axis_attr, rank)?;
    if indices.dims.len() != rank
        || indices.dims.iter().zip(&data.dims).enumerate().any(
            |(dimension, (&index_extent, &data_extent))| {
                dimension != axis && index_extent > data_extent
            },
        )
    {
        return None;
    }
    let mut values = read_dense_int(data, limit)?;
    let index_values = read_dense_int(indices, limit)?;
    let offsets = index_values
        .into_iter()
        .enumerate()
        .map(|(mut position, index)| {
            let selected = normalize_axis(index, data.dims[axis])?;
            let mut offset = 0;
            let mut stride = 1;
            for dimension in (0..rank).rev() {
                let extent = indices.dims[dimension];
                let coordinate = if dimension == axis {
                    selected
                } else {
                    position % extent
                };
                offset += coordinate * stride;
                stride *= data.dims[dimension];
                position /= extent;
            }
            Some(offset)
        });
    if let Some(updates) = updates {
        let updates = inline_const(graph, updates)?;
        if updates.dtype != data.dtype || updates.dims != indices.dims {
            return None;
        }
        for (offset, update) in offsets.zip(read_dense_int(updates, limit)?) {
            let value = values.get_mut(offset?)?;
            *value = value.checked_add(update)?;
            if data.dtype == DataType::Int32 {
                i32::try_from(*value).ok()?;
            }
        }
        encode_int(data.dtype, data.dims.clone(), values)
    } else {
        let output = offsets
            .map(|offset| values.get(offset?).copied())
            .collect::<Option<Vec<_>>>()?;
        encode_int(data.dtype, indices.dims.clone(), output)
    }
}

fn fold_trilu(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 14 || node.attributes.keys().any(|name| name != "upper") {
        return None;
    }
    let upper = match node.attr("upper") {
        Some(value) => match value.as_int()? {
            0 => false,
            1 => true,
            _ => return None,
        },
        None => true,
    };
    let [Some(input), rest @ ..] = node.inputs() else {
        return None;
    };
    let k = match rest {
        [] | [None] => 0,
        [Some(k)] => {
            let k = inline_const(graph, *k)?;
            if !k.dims.is_empty() || k.dtype != DataType::Int64 {
                return None;
            }
            *read_bounded_int(k)?.first()?
        }
        _ => return None,
    };
    let data = inline_const(graph, *input)?;
    let [.., rows, columns] = data.dims.as_slice() else {
        return None;
    };
    let count = bounded_dense_numel(&data.dims, limit)?;
    let width = size_of::<f32>();
    if data.dtype != DataType::Float32 || data.data.len() != count * width {
        return None;
    }
    let mut bytes = Vec::with_capacity(data.data.len());
    for (index, payload) in data.data.chunks_exact(width).enumerate() {
        let row = (index / columns) % rows;
        let column = index % columns;
        let diagonal = column as i128 - row as i128;
        let retain = if upper {
            diagonal >= i128::from(k)
        } else {
            diagonal <= i128::from(k)
        };
        bytes.extend_from_slice(if retain {
            payload
        } else {
            &[0_u8; size_of::<f32>()]
        });
    }
    Some(TensorData::from_raw(data.dtype, data.dims.clone(), bytes))
}

/// Materialize a small constant shape using the exact scalar fill bytes.
fn fold_constant_of_shape(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 9 || node.attributes.keys().any(|key| key != "value") {
        return None;
    }
    let [Some(shape)] = node.inputs() else {
        return None;
    };
    let shape = inline_const(graph, *shape)?;
    if shape.dtype != DataType::Int64 || shape.dims.len() != 1 {
        return None;
    }
    let dims = read_bounded_int(shape)?
        .into_iter()
        .map(|dim| usize::try_from(dim).ok())
        .collect::<Option<Vec<_>>>()?;
    let count = bounded_dense_numel(&dims, limit)?;
    let (dtype, fill) = match node.attr("value") {
        Some(Attribute::Tensor(value))
            if value.dims == [1]
                && matches!(
                    value.dtype,
                    DataType::Int32 | DataType::Int64 | DataType::Float32
                )
                && value.dtype.byte_size() == value.data.len() =>
        {
            (value.dtype, value.data.as_ref())
        }
        None => (DataType::Float32, &[0_u8; size_of::<f32>()][..]),
        _ => return None,
    };
    Some(TensorData::from_raw(dtype, dims, fill.repeat(count)))
}

/// Fold `Concat` of same-dtype constant tensors along a static axis.
///
/// Bounded to [`MAX_FOLD_ELEMS`] like the other shape-value folds above —
/// `Concat` here exists only to assemble a `Reshape` shape from a literal
/// prefix plus a folded `Shape` suffix, never to concatenate model weights.
fn fold_concat(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let axis_attr = node.attr("axis").and_then(Attribute::as_int)?;
    let inputs: Vec<&TensorData> = node
        .inputs()
        .iter()
        .map(|slot| inline_const(graph, (*slot)?))
        .collect::<Option<_>>()?;
    let first = *inputs.first()?;
    if first.dtype == DataType::String || !first.strings.is_empty() {
        return None;
    }
    let elem_size = first.dtype.byte_size();
    if elem_size == 0 {
        return None; // sub-byte packed types unsupported here
    }
    let rank = first.dims.len();
    if rank == 0 {
        return None;
    }
    let axis = normalize_axis(axis_attr, rank)?;
    let mut axis_sum = 0usize;
    for t in &inputs {
        if t.dtype != first.dtype || t.dims.len() != rank {
            return None;
        }
        for (i, (&a, &b)) in t.dims.iter().zip(first.dims.iter()).enumerate() {
            if i != axis && a != b {
                return None;
            }
        }
        axis_sum = axis_sum.checked_add(t.dims[axis])?;
    }
    let mut out_dims = first.dims.clone();
    out_dims[axis] = axis_sum;
    let numel = checked_numel(&out_dims)?;
    if numel > MAX_FOLD_ELEMS {
        return None;
    }
    let outer: usize = out_dims[..axis].iter().product();
    let inner: usize = out_dims[axis + 1..].iter().product();
    let mut out_bytes = vec![0u8; numel.checked_mul(elem_size)?];
    let mut dst = 0usize;
    for o in 0..outer {
        for t in &inputs {
            let slab_len = t.dims[axis].checked_mul(inner)?.checked_mul(elem_size)?;
            let src_off = o.checked_mul(slab_len)?;
            let src = t.data.get(src_off..src_off + slab_len)?;
            out_bytes[dst..dst + slab_len].copy_from_slice(src);
            dst += slab_len;
        }
    }
    Some(TensorData::from_raw(first.dtype, out_dims, out_bytes))
}

fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    (0..r).contains(&a).then_some(a as usize)
}

fn bounded_dense_numel(shape: &[usize], limit: usize) -> Option<usize> {
    if shape.len() > MAX_FOLD_ELEMS {
        return None;
    }
    let count = checked_numel(shape)?;
    (count <= limit && (count <= MAX_FOLD_ELEMS || shape.len() <= MAX_DENSE_FOLD_RANK))
        .then_some(count)
}

/// Bound work before reading bytes, including zero-element and scalar cases.
fn bounded_int_numel(tensor: &TensorData) -> Option<usize> {
    bounded_dense_int_numel(tensor, MAX_FOLD_ELEMS)
}

fn bounded_dense_int_numel(tensor: &TensorData, limit: usize) -> Option<usize> {
    if !matches!(tensor.dtype, DataType::Int32 | DataType::Int64) {
        return None;
    }
    let count = bounded_dense_numel(&tensor.dims, limit)?;
    (tensor.checked_expected_bytes()? == tensor.data.len()).then_some(count)
}

fn read_bounded_int(tensor: &TensorData) -> Option<Vec<i64>> {
    read_dense_int(tensor, MAX_FOLD_ELEMS)
}

/// Gather from an integer shape vector. With one data axis, the index shape
/// is also the output shape, including scalar or empty index tensors.
fn fold_gather(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    fold_index_table(graph, node, MAX_FOLD_ELEMS)
}

fn fold_index_table(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    let opset = graph.effective_opset(node)?;
    let [Some(data), Some(indices)] = node.inputs() else {
        return None;
    };
    let data = inline_const(graph, *data)?;
    let indices = inline_const(graph, *indices)?;
    let [extent] = data.dims.as_slice() else {
        return None;
    };
    if node.attributes.keys().any(|name| name != "axis") {
        return None;
    }
    let axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => 0,
    };
    normalize_axis(axis, 1)?;
    bounded_int_numel(data)?;
    let indices_values = read_dense_int(indices, limit)?;
    let element_bytes = data.dtype.byte_size();
    let mut bytes = Vec::with_capacity(indices_values.len() * element_bytes);
    for index in indices_values {
        if opset < 11 && index < 0 {
            return None;
        }
        let offset = normalize_axis(index, *extent)? * element_bytes;
        bytes.extend_from_slice(&data.data[offset..offset + element_bytes]);
    }
    Some(TensorData::from_raw(
        data.dtype,
        indices.dims.clone(),
        bytes,
    ))
}

/// Insert dimensions using ONNX's output-rank axes and preserve the bytes.
fn fold_squeeze(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    if graph.effective_opset(node)? < 13 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(data), Some(axes)] = node.inputs() else {
        return None;
    };
    let tensor = inline_const(graph, *data)?;
    bounded_int_numel(tensor)?;
    let axes = inline_const(graph, *axes)?;
    if axes.dtype != DataType::Int64 || axes.dims.len() != 1 {
        return None;
    }
    let axes =
        nxrt_ir::squeeze::normalize_axes(&read_bounded_int(axes)?, tensor.dims.len()).ok()?;
    if axes.iter().any(|&axis| tensor.dims[axis] != 1) {
        return None;
    }
    let mut result = tensor.clone();
    result.dims = tensor
        .dims
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| (!axes.contains(&axis)).then_some(extent))
        .collect();
    Some(result)
}

fn fold_unsqueeze(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    let opset = graph.effective_opset(node)?;
    let data = inline_const(graph, node.inputs().first().copied().flatten()?)?;
    let count = bounded_dense_int_numel(data, limit)?;
    let axes = match node.inputs() {
        [Some(_)] if opset < 13 && node.attributes.len() == 1 => {
            let axes = node.attr("axes")?.as_ints()?;
            if axes.len() > MAX_FOLD_ELEMS || (opset < 11 && axes.iter().any(|&axis| axis < 0)) {
                return None;
            }
            axes.to_vec()
        }
        [Some(_), Some(axes)] if opset >= 13 && node.attributes.is_empty() => {
            let axes = inline_const(graph, *axes)?;
            if axes.dtype != DataType::Int64 || axes.dims.len() != 1 {
                return None;
            }
            read_bounded_int(axes)?
        }
        _ => return None,
    };
    let rank = data.dims.len().checked_add(axes.len())?;
    if rank > MAX_FOLD_ELEMS || (count > MAX_FOLD_ELEMS && rank > MAX_DENSE_FOLD_RANK) {
        return None;
    }
    let axes = nxrt_ir::squeeze::normalize_axes(&axes, rank).ok()?;
    let mut remaining = data.dims.iter().copied();
    let dims = (0..rank)
        .map(|index| {
            if axes.contains(&index) {
                Some(1)
            } else {
                remaining.next()
            }
        })
        .collect::<Option<Vec<_>>>()?;
    let mut result = data.clone();
    result.name = None;
    result.dims = dims;
    Some(result)
}

/// Emit a bounded integer Range, computing lengths and values without signed
/// overflow at either boundary of the input dtype.
fn fold_full_integer_extremum(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let version = graph.effective_opset(node)?;
    if version < 12
        || !matches!(node.inputs(), [Some(_)] | [Some(_), None])
        || !node
            .attributes
            .iter()
            .all(|(name, value)| match name.as_str() {
                "keepdims" => matches!(value.as_int(), Some(0 | 1)),
                "noop_with_empty_axes" => version >= 18 && value.as_int() == Some(0),
                _ => false,
            })
    {
        return None;
    }
    let input = inline_const(graph, node.inputs()[0]?)?;
    let values = read_bounded_int(input)?;
    let extremum = if node.op_type == "ReduceMin" {
        values.into_iter().min()?
    } else {
        values.into_iter().max()?
    };
    let dims = if node.attr("keepdims").and_then(Attribute::as_int) == Some(0) {
        Vec::new()
    } else {
        vec![1; input.dims.len()]
    };
    let bytes = match input.dtype {
        DataType::Int64 => extremum.to_le_bytes().to_vec(),
        DataType::Int32 => i32::try_from(extremum).ok()?.to_le_bytes().to_vec(),
        _ => return None,
    };
    Some(TensorData::from_raw(input.dtype, dims, bytes))
}

fn fold_range(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    if graph.effective_opset(node)? < 11 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(start), Some(limit), Some(delta)] = node.inputs() else {
        return None;
    };
    let start = inline_const(graph, *start)?;
    let limit = inline_const(graph, *limit)?;
    let delta = inline_const(graph, *delta)?;
    let dtype = start.dtype;
    let scalar = |tensor: &TensorData| {
        if tensor.dtype != dtype || !tensor.dims.is_empty() {
            return None;
        }
        read_bounded_int(tensor)?.first().copied().map(i128::from)
    };
    let (start, limit, delta) = (scalar(start)?, scalar(limit)?, scalar(delta)?);
    if delta == 0 {
        return None;
    }
    let distance = (limit - start) * delta.signum();
    let count = if distance <= 0 {
        0
    } else {
        1 + (distance - 1) / delta.abs()
    };
    if count > MAX_FOLD_ELEMS as i128 {
        return None;
    }
    let count = count as usize;
    let mut bytes = Vec::with_capacity(count * dtype.byte_size());
    for i in 0..count {
        let value = start + i as i128 * delta;
        match dtype {
            DataType::Int32 => bytes.extend_from_slice(&i32::try_from(value).ok()?.to_le_bytes()),
            DataType::Int64 => bytes.extend_from_slice(&i64::try_from(value).ok()?.to_le_bytes()),
            _ => return None,
        }
    }
    Some(TensorData::from_raw(dtype, vec![count], bytes))
}

/// Fold `Reshape` of a constant tensor. A pure metadata change: the raw
/// bytes are shared without element reordering, so this is safe
/// for any dtype (including sub-byte packed ones) and any size up to
/// [`MAX_WEIGHT_FOLD_ELEMS`].
fn fold_reshape(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let data_id = node.inputs().first().copied().flatten()?;
    let shape_id = node.inputs().get(1).copied().flatten()?;
    let data = inline_const(graph, data_id)?;
    let shape_tensor = inline_const(graph, shape_id)?;
    if shape_tensor.dtype != DataType::Int64 {
        return None;
    }
    if data.dtype == DataType::String || !data.strings.is_empty() {
        return None;
    }
    let numel = data.checked_numel()?;
    if numel > MAX_WEIGHT_FOLD_ELEMS {
        return None;
    }
    let shape_vals = read_i64(shape_tensor)?;
    let resolved = resolve_reshape_dims(&data.dims, &shape_vals)?;
    if checked_numel(&resolved)? != numel {
        return None;
    }
    // Reshape changes metadata only; retain the same immutable physical bytes.
    let mut reshaped = data.clone();
    reshaped.name = None;
    reshaped.dims = resolved;
    Some(reshaped)
}

/// Resolve ONNX `Reshape` target dims: `0` copies the input dim at that
/// position, at most one `-1` is inferred from the remaining element count,
/// anything else is taken literally.
pub(crate) fn resolve_reshape_dims(input_dims: &[usize], shape_vals: &[i64]) -> Option<Vec<usize>> {
    let mut resolved = Vec::with_capacity(shape_vals.len());
    let mut infer_at: Option<usize> = None;
    for (i, &v) in shape_vals.iter().enumerate() {
        if v == -1 {
            if infer_at.is_some() {
                return None; // at most one -1
            }
            infer_at = Some(i);
            resolved.push(0); // placeholder, filled in below
        } else if v == 0 {
            resolved.push(*input_dims.get(i)?);
        } else {
            resolved.push(usize::try_from(v).ok()?);
        }
    }
    if let Some(i) = infer_at {
        let known = resolved
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != i)
            .try_fold(1usize, |acc, (_, &d)| acc.checked_mul(d))?;
        if known == 0 {
            return None; // ambiguous / would divide by zero
        }
        let total = checked_numel(input_dims)?;
        if total % known != 0 {
            return None;
        }
        resolved[i] = total / known;
    }
    Some(resolved)
}

/// Providers that require contiguous convolution filters can prepare an
/// immutable mapped filter once. Keep general external tensors mapped.
pub struct ConvFilterFolding;

impl OptimizationPass for ConvFilterFolding {
    fn name(&self) -> &str {
        "ConvFilterFolding"
    }

    fn run(&self, graph: &mut Graph, ctx: &PassContext) -> Result<()> {
        let filters: Vec<_> = graph
            .nodes()
            .values()
            .filter_map(|conv| nxrt_ir::conv::channels_last_filter(graph, conv))
            .collect();
        for (transpose, raw) in filters {
            if !graph.is_constant_initializer(raw) {
                continue;
            }
            let Some(weight @ WeightRef::External { dtype, dims, .. }) = graph.initializer(raw)
            else {
                continue;
            };
            let node = graph.node(transpose);
            let Some(out) = node.outputs()[0] else {
                continue;
            };
            if !nxrt_ir::conv::DTYPES.contains(dtype)
                || graph.value(raw).tensor_dtype() != Some(*dtype)
                || graph
                    .value(raw)
                    .tensor_shape()
                    .and_then(|shape| nxrt_ir::as_static_shape(shape))
                    .as_ref()
                    != Some(dims)
            {
                continue;
            }
            let Some(bytes) = ctx.initializer_bytes(weight) else {
                continue;
            };
            let Some(tensor) = transpose_data(node, *dtype, dims, bytes) else {
                continue;
            };
            graph.remove_node(transpose);
            graph.set_initializer(out, WeightRef::Inline(tensor.into()));
        }
        Ok(())
    }
}

/// Fold `Transpose` of a constant tensor by physically permuting its raw
/// bytes according to `perm` (or the default reversed-axis order). Bounded
/// to [`MAX_WEIGHT_FOLD_ELEMS`]; sub-byte packed dtypes are rejected since
/// permuting axes could split a packed byte across output elements.
fn fold_transpose(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let input = node.inputs().first().copied().flatten()?;
    let data = inline_const(graph, input)?;
    if data.dtype == DataType::String || !data.strings.is_empty() {
        return None;
    }
    transpose_data(node, data.dtype, &data.dims, &data.data)
}

fn transpose_data(
    node: &nxrt_ir::Node,
    dtype: DataType,
    dims: &[usize],
    bytes: &[u8],
) -> Option<TensorData> {
    let elem_size = dtype.byte_size();
    if elem_size == 0 {
        return None;
    }
    let rank = dims.len();
    let perm: Vec<usize> = match node.attr("perm").and_then(Attribute::as_ints) {
        Some(ints) => {
            if ints.len() != rank {
                return None;
            }
            let mut p = Vec::with_capacity(rank);
            for &v in ints {
                let v = usize::try_from(v).ok()?;
                if v >= rank {
                    return None;
                }
                p.push(v);
            }
            p
        }
        None => (0..rank).rev().collect(),
    };
    let mut seen = vec![false; rank];
    for &p in &perm {
        if std::mem::replace(&mut seen[p], true) {
            return None; // not a permutation
        }
    }
    let numel = nxrt_ir::checked_numel(dims)?;
    if numel > MAX_WEIGHT_FOLD_ELEMS {
        return None;
    }
    if bytes.len() != numel.checked_mul(elem_size)? {
        return None; // malformed tensor; be conservative
    }
    let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1].checked_mul(dims[i + 1])?;
    }
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        out_strides[i] = out_strides[i + 1].checked_mul(out_dims[i + 1])?;
    }
    let mut out_bytes = vec![0u8; numel.checked_mul(elem_size)?];
    let mut idx = vec![0usize; rank];
    for o in 0..numel {
        let mut rem = o;
        for (k, stride) in out_strides.iter().enumerate() {
            idx[k] = rem / stride;
            rem %= stride;
        }
        let mut in_flat = 0usize;
        for (k, &p) in perm.iter().enumerate() {
            in_flat += idx[k] * in_strides[p];
        }
        let src = in_flat * elem_size;
        let dst = o * elem_size;
        out_bytes[dst..dst + elem_size].copy_from_slice(&bytes[src..src + elem_size]);
    }
    Some(TensorData::from_raw(dtype, out_dims, out_bytes))
}

fn read_i64(t: &TensorData) -> Option<Vec<i64>> {
    if t.data.len() != t.numel() * 8 {
        return None;
    }
    read_vec_le(&t.data).ok()
}

fn read_i32(t: &TensorData) -> Option<Vec<i32>> {
    if t.data.len() != t.numel() * 4 {
        return None;
    }
    read_vec_le(&t.data).ok()
}

#[cfg(test)]
mod tests;
