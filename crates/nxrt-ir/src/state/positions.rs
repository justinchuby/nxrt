//! Proof and tensor expansion for whole-row ScatterElements assignments.
use super::*;

/// An index grid must be a broadcast of one [B,T] map over H and D.
/// Shape may come from the other lane only when its width is also proven
/// equal. Binding separately checks B, H and T on both updates.
pub(super) fn paired(g: &Graph, pair: Pair) -> Option<([NodeId; 2], Pair, Pair, KvWrite)> {
    let lane = |output| {
        let id = producer(g, output, "ScatterElements").ok()?;
        let n = g.node(id);
        let [Some(past), Some(indices), Some(step)] = n.inputs() else {
            return None;
        };
        if !matches!(n.attr("axis"), Some(Attribute::Int(2 | -2)))
            || !n
                .attributes
                .keys()
                .all(|k| matches!(k.as_str(), "axis" | "reduction"))
            || n.attr("reduction")
                .is_some_and(|v| v.as_str() != Some("none"))
        {
            return None;
        }
        let expand = g.node(producer(g, *indices, "Expand").ok()?);
        let [Some(view), Some(shape)] = expand.inputs() else {
            return None;
        };
        let rows = fixed_prefix::position_rows(g, *view).ok()?;
        let shape = g.node(producer(g, *shape, "Shape").ok()?);
        let [Some(source)] = shape.inputs() else {
            return None;
        };
        if !expand.attributes.is_empty() || !shape.attributes.is_empty() {
            return None;
        }
        Some((id, *past, *step, rows, *source))
    };
    let (a, pk, k, positions, ks) = lane(pair[0])?;
    let (b, pv, v, other, vs) = lane(pair[1])?;
    if a == b || positions != other || ![k, v].contains(&ks) || ![k, v].contains(&vs) {
        return None;
    }
    if (ks != k || vs != v) && !same_width(g, [k, v]) {
        return None;
    }
    Some(([a, b], [pk, pv], [k, v], KvWrite::Positions { positions }))
}

fn same_width(g: &Graph, [k, v]: Pair) -> bool {
    let width = |id| g.value(id).tensor_shape()?.get(3).copied();
    width(k).is_some_and(|d| Some(d) == width(v))
}

/// Only visit the proven Expand/Shape/Unsqueeze chain. Public projections
/// and any helpers with other readers must survive the rewrite.
pub(super) fn retire_grids(g: &mut Graph, grids: Pair) {
    let unused = |g: &Graph, v| {
        let value = g.try_value(v)?;
        (!value.is_graph_output() && !g.has_uses(v))
            .then(|| value.producer())
            .flatten()
    };
    for grid in grids {
        let Some(expand) = unused(g, grid) else {
            continue;
        };
        let [Some(view), Some(shape)] = *g.node(expand).inputs() else {
            continue;
        };
        g.remove_node(expand);
        if let Some(id) = unused(g, shape) {
            g.remove_node(id);
        }
        if let Some(id) = unused(g, view) {
            let axes = g.node(id).inputs()[1];
            g.remove_node(id);
            if let Some(axes) = axes
                && !g.value(axes).is_graph_input()
                && !g.value(axes).is_graph_output()
                && !g.has_uses(axes)
            {
                g.remove_initializer(axes);
                g.gc_value_if_orphan(axes);
            }
        }
    }
}

pub(super) fn expand_grids(g: &mut Graph, positions: ValueId, step: Pair) -> Pair {
    fn emit(g: &mut Graph, kind: &str, inputs: &[ValueId], shape: Vec<Dim>) -> ValueId {
        let out = g.create_value(DataType::Int64, shape);
        g.insert_node(Node::new(
            NodeId(0),
            kind,
            inputs.iter().copied().map(Some).collect(),
            vec![out],
        ));
        out
    }
    let dims = g.value(positions).shape();
    let shape = vec![dims[0], Dim::Static(1), dims[1], Dim::Static(1)];
    let axes = fixed_prefix::i64_vector(g, &[1, 3]);
    let view = emit(g, "Unsqueeze", &[positions, axes], shape);
    let grid = |g: &mut Graph, id| {
        let shape = emit(g, "Shape", &[id], vec![Dim::Static(4)]);
        emit(g, "Expand", &[view, shape], g.value(id).shape().to_vec())
    };
    let keys = grid(g, step[0]);
    let values = if same_width(g, step) {
        keys
    } else {
        grid(g, step[1])
    };
    [keys, values]
}
