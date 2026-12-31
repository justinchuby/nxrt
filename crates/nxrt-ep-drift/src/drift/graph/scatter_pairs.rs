//! Discover compatible cache writers without changing liveness or bindings.
//! Layout, index origin, update precision and alias policy must all agree.
use super::*;
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Elements,
    Tensor,
}

pub(super) struct Pair {
    pub kind: Kind,
    pub first: NodeId,
    pub anchor: NodeId,
}

pub(super) fn discover(
    graph: &Graph,
    order: &[NodeId],
    skipped_views: &HashSet<NodeId>,
    packed_update_casts: &HashMap<ValueId, ValueId>,
    in_place_scatter_outputs: &HashSet<ValueId>,
) -> Vec<Pair> {
    // Pair single-token KV `ScatterElements` and `TensorScatter` nodes sharing
    // identical index, axis, cache shape, update shape, dtype, and narrow_updates
    // into one 2-output shader, anchoring on the later node in topological order
    // so both updates are ready.
    #[allow(clippy::type_complexity)]
    let mut by_key: HashMap<
        (ValueId, usize, Vec<usize>, Vec<usize>, DataType, bool, bool),
        Vec<NodeId>,
    > = HashMap::new();
    #[allow(clippy::type_complexity)]
    let mut ts_by_key: HashMap<
        (
            Option<ValueId>,
            usize,
            bool,
            Vec<usize>,
            Vec<usize>,
            DataType,
            bool,
            bool,
        ),
        Vec<NodeId>,
    > = HashMap::new();
    for &nid in order {
        if skipped_views.contains(&nid) {
            continue;
        }
        let node = graph.node(nid);
        let version = graph.effective_opset(node).unwrap_or(0);
        if !node.is_default_domain() || !node.overload.is_empty() || node.has_runtime_artifact() {
            continue;
        }
        if crate::scatter::is_tensor_scatter(node, version) {
            let (data, updates, indices_opt) = match node.inputs() {
                [Some(data), Some(updates)] => (*data, *updates, None),
                [Some(data), Some(updates), opt_idx] => (*data, *updates, *opt_idx),
                _ => continue,
            };
            let [Some(output)] = node.outputs() else {
                continue;
            };
            let dtype = graph.value(data).dtype();
            let narrow = packed_update_casts.contains_key(&updates);
            if !matches!(
                (dtype, narrow),
                (DataType::Float16 | DataType::Float8E4M3FN, _)
                    | (DataType::Float32 | DataType::BFloat16, false)
            ) {
                continue;
            }
            let (Ok(shape), Ok(upd_shape)) =
                (logical_shape(graph, data), logical_shape(graph, updates))
            else {
                continue;
            };
            let Some((axis, circular)) =
                crate::scatter::tensor_scatter_axis_mode(node, shape.len())
            else {
                continue;
            };
            let align = match dtype {
                DataType::Float8E4M3FN => 16,
                DataType::Float16 => 8,
                _ => 4,
            };
            let inner_elems = nxrt_ir::checked_numel(&shape[axis + 1..]).unwrap_or(0);
            let upd_rows = upd_shape.get(axis).copied().unwrap_or(0);
            if axis + 1 >= shape.len()
                || !inner_elems.is_multiple_of(align)
                || upd_rows == 0
                || upd_rows > shape[axis]
                || shape != logical_shape(graph, *output).unwrap_or_default()
                || indices_opt.is_some_and(|idx| {
                    graph.value(idx).dtype() != DataType::Int64
                        || logical_shape(graph, idx).ok().as_deref() != Some(&[shape[0]][..])
                })
            {
                continue;
            }
            let in_place = in_place_scatter_outputs.contains(output);
            ts_by_key
                .entry((
                    indices_opt,
                    axis,
                    circular,
                    shape,
                    upd_shape,
                    dtype,
                    narrow,
                    in_place,
                ))
                .or_default()
                .push(nid);
            continue;
        }
        if node.op_type != "ScatterElements" || version < 11 {
            continue;
        }
        let ([Some(data), Some(indices), Some(updates)], [Some(output)]) =
            (node.inputs(), node.outputs())
        else {
            continue;
        };
        let dtype = graph.value(*data).dtype();
        let narrow = packed_update_casts.contains_key(updates);
        if !matches!(
            (dtype, narrow),
            (DataType::Float16 | DataType::Float8E4M3FN, true) | (DataType::Float32, false)
        ) {
            continue;
        }
        if node
            .attr("reduction")
            .and_then(|v| v.as_str())
            .is_some_and(|r| r != "none")
        {
            continue;
        }
        let (Ok(shape), Ok(upd_shape)) =
            (logical_shape(graph, *data), logical_shape(graph, *updates))
        else {
            continue;
        };
        let Some(axis) = crate::scatter::elements_axis(node, shape.len()) else {
            continue;
        };
        // Resolve broadcast Expand on `indices` (which `broadcast_indices` records during lowering).
        let idx_src = graph
            .value(*indices)
            .producer()
            .and_then(|pid| {
                let pn = graph.node(pid);
                scatter_index_expand(graph, pn, graph.effective_opset(pn).unwrap_or(0))
                    .map(|(src, _, _)| src)
            })
            .unwrap_or(*indices);
        let Ok(idx_shape) = logical_shape(graph, idx_src) else {
            continue;
        };
        let in_place = in_place_scatter_outputs.contains(output);
        let upd_rows = upd_shape.get(axis).copied().unwrap_or(0);
        if upd_rows == 0
            || !shared_scatter_rows(&idx_shape, &upd_shape, axis)
            || (!in_place && upd_rows != 1)
            || shape != logical_shape(graph, *output).unwrap_or_default()
        {
            continue;
        }
        by_key
            .entry((idx_src, axis, shape, upd_shape, dtype, narrow, in_place))
            .or_default()
            .push(nid);
    }

    let mut pairs = Vec::new();
    // Only pair adjacent compatible writers. Each list follows graph order.
    // Unpaired writers retain their normal single-output lowering.
    for (kind, ids) in by_key
        .into_values()
        .map(|v| (Kind::Elements, v))
        .chain(ts_by_key.into_values().map(|v| (Kind::Tensor, v)))
    {
        for nodes in ids.chunks_exact(2) {
            pairs.push(Pair {
                kind,
                first: nodes[0],
                anchor: nodes[1],
            });
        }
    }
    // Eliminate hash iteration order from competing choices.
    pairs.sort_unstable_by_key(|p| p.anchor);
    pairs
}
