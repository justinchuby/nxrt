//! Recognize valid token prefixes and simplify terminal state updates.
use super::*;
fn is_zero_f32_constant(graph: &Graph, id: ValueId) -> bool {
    let Some(WeightRef::Inline(data)) = graph.initializers().get(&id) else {
        return false;
    };
    data.dtype == DataType::Float32
        && data.dims.iter().product::<usize>() == 1
        && nxrt_ir::read_vec_le::<f32>(&data.data).ok().as_deref() == Some(&[0.0])
}

fn inline_i64_values(graph: &Graph, id: ValueId) -> Option<Vec<i64>> {
    let WeightRef::Inline(data) = graph.initializers().get(&id)? else {
        return None;
    };
    if data.dtype != DataType::Int64 {
        return None;
    }
    nxrt_ir::read_vec_le::<i64>(&data.data).ok()
}

/// Match `Unsqueeze(Less(indices, valid_tokens), [0, 2])` where `valid_tokens`
/// is a `[1]` INT64 graph input and `indices` is `0..sequence`.
fn match_valid_tokens_mask(
    graph: &Graph,
    mask_id: ValueId,
    sequence: usize,
) -> Option<(ValueId, Vec<NodeId>)> {
    let unsqueeze = graph.node(graph.value(mask_id).producer()?);
    if !unsqueeze.is_default_domain()
        || unsqueeze.op_type != "Unsqueeze"
        || !unsqueeze.overload.is_empty()
        || unsqueeze.has_runtime_artifact()
    {
        return None;
    }
    let less_out = unsqueeze.inputs().first().copied().flatten()?;
    let axes = match unsqueeze.inputs().get(1).copied().flatten() {
        Some(axes_id) => inline_i64_values(graph, axes_id)?,
        None => unsqueeze.attr("axes")?.as_ints()?.to_vec(),
    };
    if axes != [0, 2] {
        return None;
    }
    let less = graph.node(graph.value(less_out).producer()?);
    if !less.is_default_domain()
        || less.op_type != "Less"
        || !less.overload.is_empty()
        || less.has_runtime_artifact()
    {
        return None;
    }
    let [Some(indices_id), Some(vt_id)] = less.inputs() else {
        return None;
    };
    if !graph.inputs().contains(vt_id)
        || graph.value(*vt_id).dtype() != DataType::Int64
        || logical_shape(graph, *vt_id).ok().as_deref() != Some(&[1])
    {
        return None;
    }
    let mut nodes = vec![unsqueeze.id(), less.id()];
    if let Some(vals) = inline_i64_values(graph, *indices_id) {
        if vals.len() != sequence || !vals.iter().enumerate().all(|(i, &v)| v == i as i64) {
            return None;
        }
    } else {
        let range = graph.node(graph.value(*indices_id).producer()?);
        if !range.is_default_domain()
            || range.op_type != "Range"
            || !range.overload.is_empty()
            || range.has_runtime_artifact()
        {
            return None;
        }
        let [Some(start), Some(limit), Some(delta)] = range.inputs() else {
            return None;
        };
        if inline_i64_values(graph, *start).as_deref() != Some(&[0])
            || inline_i64_values(graph, *limit).as_deref() != Some(&[sequence as i64])
            || inline_i64_values(graph, *delta).as_deref() != Some(&[1])
        {
            return None;
        }
        nodes.push(range.id());
    }
    Some((*vt_id, nodes))
}

/// Match `Add(valid_tokens, [0, 1, ..., history - 1])` for convolution history gather.
fn match_conv_valid_indices(
    graph: &Graph,
    indices_id: ValueId,
    history: usize,
) -> Option<(ValueId, NodeId)> {
    let add = graph.node(graph.value(indices_id).producer()?);
    if !add.is_default_domain()
        || add.op_type != "Add"
        || !add.overload.is_empty()
        || add.has_runtime_artifact()
    {
        return None;
    }
    let [Some(lhs), Some(rhs)] = add.inputs() else {
        return None;
    };
    let check_pair = |vt: ValueId, offs: ValueId| -> Option<ValueId> {
        if !graph.inputs().contains(&vt)
            || graph.value(vt).dtype() != DataType::Int64
            || logical_shape(graph, vt).ok().as_deref() != Some(&[1])
        {
            return None;
        }
        let vals = inline_i64_values(graph, offs)?;
        (vals.len() == history && vals.iter().enumerate().all(|(i, &v)| v == i as i64))
            .then_some(vt)
    };
    check_pair(*lhs, *rhs)
        .or_else(|| check_pair(*rhs, *lhs))
        .map(|vt| (vt, add.id()))
}

/// Match `Gather(Concat(past, x, axis=2), Add(valid_tokens, 0..history), axis=2)`
/// paired with a `CausalConvWithState(x, _, _, past)` node.
pub(super) fn match_conv_valid_gather(
    graph: &Graph,
    conv_node: &Node,
    x_id: ValueId,
    past_id: ValueId,
    history: usize,
) -> Option<(ValueId, ValueId, NodeId, NodeId, NodeId)> {
    let conv_present = conv_node.outputs().get(1).copied().flatten()?;
    if graph.outputs().contains(&conv_present) || !graph.uses(conv_present).is_empty() {
        return None;
    }
    let x_uses = graph.uses(x_id);
    if x_uses.len() != 2 {
        return None;
    }
    let concat_id = x_uses
        .iter()
        .find_map(|&(nid, slot)| (nid != conv_node.id() && slot == 1).then_some(nid))?;
    let concat = graph.node(concat_id);
    if !concat.is_default_domain()
        || concat.op_type != "Concat"
        || !concat.overload.is_empty()
        || concat.has_runtime_artifact()
        || concat.attr("axis").and_then(|a| a.as_int()) != Some(2)
        || concat.inputs() != [Some(past_id), Some(x_id)]
    {
        return None;
    }
    let concat_out = concat.outputs().first().copied().flatten()?;
    if graph.outputs().contains(&concat_out) {
        return None;
    }
    let &[(gather_id, 0)] = graph.uses(concat_out).as_slice() else {
        return None;
    };
    let gather = graph.node(gather_id);
    if !gather.is_default_domain()
        || gather.op_type != "Gather"
        || !gather.overload.is_empty()
        || gather.has_runtime_artifact()
        || gather.attr("axis").and_then(|a| a.as_int()).unwrap_or(0) != 2
    {
        return None;
    }
    let [Some(data), Some(indices_id)] = gather.inputs() else {
        return None;
    };
    if *data != concat_out {
        return None;
    }
    let (vt_id, add_id) = match_conv_valid_indices(graph, *indices_id, history)?;
    let gather_out = gather.outputs().first().copied().flatten()?;
    Some((vt_id, gather_out, concat_id, gather_id, add_id))
}

pub(super) struct LaValidWherePair {
    pub(super) vt_id: ValueId,
    pub(super) mask_id: ValueId,
    pub(super) mask_nodes: Vec<NodeId>,
    pub(super) decay_where: NodeId,
    pub(super) decay_inner: ValueId,
    pub(super) beta_where: NodeId,
    pub(super) beta_inner: ValueId,
}

/// Shared matcher ensuring `recurrent_gate_transposes` and `la_valid_tokens`
/// only look through `Where(valid_mask, gate, 0.0)` when BOTH decay and beta
/// share the same valid-tokens mask and the recurrence has no trajectory or
/// window state outputs.
pub(super) fn match_la_valid_where_pair(
    graph: &Graph,
    node: &Node,
    skipped: Option<&std::collections::HashSet<NodeId>>,
) -> Option<LaValidWherePair> {
    let opset = graph.effective_opset(node)?;
    if skipped.is_some_and(|s| s.contains(&node.id()))
        || !crate::linear_attention::matches(node, opset)
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
    {
        return None;
    }
    let spec = crate::linear_attention::Spec::parse(node, opset).ok()?;
    if !spec.supports_valid_tokens_fusion() {
        return None;
    }
    let (Some(Some(q_id)), Some(Some(d_id)), Some(Some(b_id))) = (
        node.inputs().first(),
        node.inputs().get(4),
        node.inputs().get(5),
    ) else {
        return None;
    };
    let q_shape = logical_shape(graph, *q_id).ok()?;
    let [1, seq, _] = q_shape.as_slice() else {
        return None;
    };
    if *seq <= 1 {
        return None;
    }
    let unwrap_where =
        |val: ValueId, slot: u32| -> Option<(NodeId, ValueId, ValueId, ValueId, Vec<NodeId>)> {
            if graph.outputs().contains(&val) || graph.uses(val).as_slice() != [(node.id(), slot)] {
                return None;
            }
            let wid = graph.value(val).producer()?;
            if skipped.is_some_and(|s| s.contains(&wid)) {
                return None;
            }
            let wn = graph.node(wid);
            if !wn.is_default_domain()
                || wn.op_type != "Where"
                || !wn.overload.is_empty()
                || wn.has_runtime_artifact()
            {
                return None;
            }
            let [Some(mask), Some(inner), Some(zero)] = wn.inputs() else {
                return None;
            };
            if !is_zero_f32_constant(graph, *zero)
                || logical_shape(graph, *inner).ok() != logical_shape(graph, val).ok()
            {
                return None;
            }
            let (vt_id, mask_nodes) = match_valid_tokens_mask(graph, *mask, *seq)?;
            Some((wid, *mask, *inner, vt_id, mask_nodes))
        };
    let (decay_where, d_mask, decay_inner, vt_id, mask_nodes) = unwrap_where(*d_id, 4)?;
    let (beta_where, b_mask, beta_inner, _, _) = unwrap_where(*b_id, 5)?;
    if d_mask != b_mask {
        return None;
    }
    Some(LaValidWherePair {
        vt_id,
        mask_id: d_mask,
        mask_nodes,
        decay_where,
        decay_inner,
        beta_where,
        beta_inner,
    })
}

/// Under the declared `valid_tokens` port contract (`1 <= valid_tokens <= sequence`),
/// a single-token (`single_query_past(graph).is_some()`) specialization always has
/// `valid_tokens == 1`, so prefix masks on `LinearAttention`, tail gathers on
/// `CausalConvWithState`/PLE, and `Min([0, 1], valid_tokens)` are exact identities.
/// Requires both a proved single-query specialization and the named `valid_tokens`
/// graph input so ordinary ONNX graphs with arbitrary rank-1 INT64 inputs are never
/// rewritten.
/// Simplifies constant-predicate `Where` guards (used by standard-ONNX bounded
/// verify-trajectory outputs) so that when `S == 1` or `S > 12` (`active = false`)
/// every trajectory `Slice` becomes dead and `LinearAttention` drops its unused
/// `trajectory` output slot (`spec.trajectory = false`), keeping `present`
/// consumer-free and zero-copy. When `2 <= S <= 12` (`active = true`), bypasses
/// full-extent identity `Slice` nodes to avoid copying trajectory tensors.
pub(super) fn elide_terminal_trajectory_slices(graph: &mut Graph) {
    let rewire_value = |g: &mut Graph, old: ValueId, new: ValueId| {
        let consumers: Vec<(NodeId, u32)> = g.uses(old).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < g.node(cid).inputs().len() {
                g.replace_input(cid, slot as usize, Some(new));
            }
        }
        let mut changed = false;
        let mut new_outputs = g.outputs().to_vec();
        for out in &mut new_outputs {
            if *out == old {
                *out = new;
                changed = true;
            }
        }
        if changed {
            g.set_outputs(new_outputs);
            if let Some(name) = g.value(old).name.clone()
                && g.value(new).name.is_none()
            {
                g.value_mut(new).set_name(Some(name));
                g.value_mut(old).set_name(None);
            }
        }
    };

    // 1. Simplify `Where(const_scalar_bool, x, y)`.
    let mut where_true = Vec::new();
    let mut where_false = Vec::new();
    for node in graph.nodes().values() {
        if !node.is_default_domain()
            || node.op_type != "Where"
            || !node.overload.is_empty()
            || !node.attributes.is_empty()
            || node.has_runtime_artifact()
        {
            continue;
        }
        let [Some(cond), Some(x), Some(y)] = node.inputs() else {
            continue;
        };
        let Some(out) = node.outputs().first().copied().flatten() else {
            continue;
        };
        // Scope to terminal graph-output trajectory guards so chained internal
        // `Where` nodes cannot alias or delete another queued replacement.
        if !graph.outputs().contains(&out) {
            continue;
        }
        let Some(WeightRef::Inline(cond_init)) = graph.initializers().get(cond) else {
            continue;
        };
        if cond_init.dtype != DataType::Bool || cond_init.data.len() != 1 {
            continue;
        }
        let Ok(out_shape) = logical_shape(graph, out) else {
            continue;
        };
        if cond_init.data[0] != 0 {
            if logical_shape(graph, *x).ok().as_deref() == Some(out_shape.as_slice())
                && !graph.outputs().contains(x)
            {
                where_true.push((node.id(), out, *x));
            }
        } else if let Some(WeightRef::Inline(y_init)) = graph.initializers().get(y)
            && y_init.dtype == DataType::Float32
            && y_init.data.len() == 4
            && out_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)) == Some(1)
        {
            where_false.push((node.id(), out, out_shape, y_init.data.clone()));
        }
    }
    for (wid, out, x) in where_true {
        rewire_value(graph, out, x);
        graph.remove_node(wid);
    }
    for (wid, out, shape, elem_bytes) in where_false {
        let name = graph.value(out).name.clone();
        let dims: Vec<nxrt_ir::Dim> = shape.iter().copied().map(nxrt_ir::Dim::Static).collect();
        let replacement = graph.create_value(DataType::Float32, dims);
        if let Some(n) = name {
            graph.value_mut(out).set_name(None);
            graph.value_mut(replacement).set_name(Some(n));
        }
        graph.set_initializer(
            replacement,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Float32, shape, elem_bytes.to_vec()).into(),
            ),
        );
        rewire_value(graph, out, replacement);
        graph.remove_node(wid);
    }

    // 2. Remove dead `Slice` nodes left behind by false `Where` guards so
    //    `LinearAttention` trajectory outputs and conv inputs become single-use/dead.
    let dead_slices: Vec<NodeId> = graph
        .nodes()
        .values()
        .filter(|node| {
            node.is_default_domain()
                && node.op_type == "Slice"
                && node.overload.is_empty()
                && !node.has_runtime_artifact()
                && node
                    .output_values()
                    .all(|vid| !graph.outputs().contains(&vid) && graph.uses(vid).is_empty())
        })
        .map(|node| node.id())
        .collect();
    for sid in dead_slices {
        graph.remove_node(sid);
    }

    // 3. Drop unused `trajectory` (output slot 2) from `LinearAttention` nodes.
    let dead_trajs: Vec<NodeId> = graph
        .nodes()
        .values()
        .filter(|node| {
            let opset = graph.effective_opset(node).unwrap_or(0);
            crate::linear_attention::matches(node, opset)
                && node.overload.is_empty()
                && !node.has_runtime_artifact()
                && node
                    .outputs()
                    .get(2)
                    .copied()
                    .flatten()
                    .is_some_and(|traj| {
                        !graph.outputs().contains(&traj) && graph.uses(traj).is_empty()
                    })
        })
        .map(|node| node.id())
        .collect();
    for la_id in dead_trajs {
        if graph.node(la_id).outputs().len() > 2 {
            graph.replace_output(la_id, 2, None);
        }
        let mut new_len = graph.node(la_id).outputs().len();
        while new_len > 0 && graph.node(la_id).outputs()[new_len - 1].is_none() {
            new_len -= 1;
        }
        graph.truncate_outputs(la_id, new_len);
    }

    // 4. Bypass full-extent identity `Slice` nodes on non-output sources (active verify).
    let mut identity_slices = Vec::new();
    for node in graph.nodes().values() {
        if !node.is_default_domain()
            || node.op_type != "Slice"
            || !node.overload.is_empty()
            || !node.attributes.is_empty()
            || node.has_runtime_artifact()
        {
            continue;
        }
        let Some(data) = node.inputs().first().copied().flatten() else {
            continue;
        };
        let Some(out) = node.outputs().first().copied().flatten() else {
            continue;
        };
        if graph.outputs().contains(&data) || graph.inputs().contains(&data) {
            continue;
        }
        let (Ok(data_shape), Ok(out_shape)) =
            (logical_shape(graph, data), logical_shape(graph, out))
        else {
            continue;
        };
        if data_shape != out_shape {
            continue;
        }
        let Some(starts) = node
            .inputs()
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| inline_i64_values(graph, id))
        else {
            continue;
        };
        let Some(ends) = node
            .inputs()
            .get(2)
            .copied()
            .flatten()
            .and_then(|id| inline_i64_values(graph, id))
        else {
            continue;
        };
        let axes = match node.inputs().get(3).copied().flatten() {
            Some(axes_id) => match inline_i64_values(graph, axes_id) {
                Some(v) => v,
                None => continue,
            },
            None => (0..starts.len() as i64).collect(),
        };
        if starts.len() != ends.len() || starts.len() != axes.len() {
            continue;
        }
        if let Some(steps_id) = node.inputs().get(4).copied().flatten() {
            let Some(steps) = inline_i64_values(graph, steps_id) else {
                continue;
            };
            if steps.len() != starts.len() || steps.iter().any(|&s| s != 1) {
                continue;
            }
        }
        let rank = data_shape.len() as i64;
        let full = starts.iter().zip(&ends).zip(&axes).all(|((&s, &e), &a)| {
            let axis = if a < 0 { a + rank } else { a };
            axis >= 0 && axis < rank && s == 0 && e >= data_shape[axis as usize] as i64
        });
        if full {
            identity_slices.push((out, data));
        }
    }
    for (out, data) in identity_slices {
        rewire_value(graph, out, data);
    }
}

pub(super) fn simplify_single_token_valid_prefix(graph: &mut Graph) {
    if single_query_past(graph).is_none() {
        return;
    }
    let is_named_valid_tokens = |g: &Graph, id: ValueId| -> bool {
        g.inputs().contains(&id)
            && g.value(id).name.as_deref() == Some("valid_tokens")
            && g.value(id).dtype() == DataType::Int64
            && logical_shape(g, id).ok().as_deref() == Some(&[1])
    };
    let mut la_rewires: Vec<(NodeId, usize, ValueId)> = Vec::new();
    let mut conv_rewires: Vec<(ValueId, ValueId)> = Vec::new();
    let mut min_rewires: Vec<(ValueId, ValueId)> = Vec::new();
    for node in graph.nodes().values() {
        let opset = graph.effective_opset(node).unwrap_or(0);
        if node.is_default_domain()
            && node.op_type == "Min"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(lhs), Some(rhs)] = node.inputs()
            && let Some(out_id) = node.outputs().first().copied().flatten()
            && !graph.outputs().contains(&out_id)
        {
            if is_named_valid_tokens(graph, *rhs)
                && inline_i64_values(graph, *lhs).as_deref() == Some(&[0, 1])
            {
                min_rewires.push((out_id, *lhs));
            } else if is_named_valid_tokens(graph, *lhs)
                && inline_i64_values(graph, *rhs).as_deref() == Some(&[0, 1])
            {
                min_rewires.push((out_id, *rhs));
            }
        } else if crate::linear_attention::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let Some(q_id) = node.inputs().first().copied().flatten()
            && logical_shape(graph, q_id)
                .ok()
                .is_some_and(|shape| matches!(shape.as_slice(), [1, 1, _]))
        {
            for slot in [4usize, 5usize] {
                let Some(gate_id) = node.inputs().get(slot).copied().flatten() else {
                    continue;
                };
                let Some(where_id) = graph.value(gate_id).producer() else {
                    continue;
                };
                let where_node = graph.node(where_id);
                if where_node.is_default_domain()
                    && where_node.op_type == "Where"
                    && where_node.overload.is_empty()
                    && !where_node.has_runtime_artifact()
                    && let [Some(mask), Some(inner), Some(zero)] = where_node.inputs()
                    && is_zero_f32_constant(graph, *zero)
                    && let Some((vt_id, _)) = match_valid_tokens_mask(graph, *mask, 1)
                    && is_named_valid_tokens(graph, vt_id)
                {
                    la_rewires.push((node.id(), slot, *inner));
                }
            }
        } else if crate::causal_conv::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(x_id), _, _, Some(past_id)] = node.inputs()
            && let Some(conv_present) = node.outputs().get(1).copied().flatten()
            && let (Ok(x_shape), Ok(past_shape)) =
                (logical_shape(graph, *x_id), logical_shape(graph, *past_id))
            && let ([1, _, 1], [1, _, history]) = (x_shape.as_slice(), past_shape.as_slice())
            && let Some((vt_id, gather_out, _, _, _)) =
                match_conv_valid_gather(graph, node, *x_id, *past_id, *history)
            && is_named_valid_tokens(graph, vt_id)
        {
            conv_rewires.push((gather_out, conv_present));
        }
    }
    for (nid, slot, inner) in la_rewires {
        let mut node = graph.node(nid).clone();
        node.set_input(slot, Some(inner));
        graph.replace_node(nid, node);
    }
    for (min_out, const_01) in min_rewires {
        let consumers: Vec<(NodeId, u32)> = graph.uses(min_out).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < graph.node(cid).inputs().len() {
                graph.replace_input(cid, slot as usize, Some(const_01));
            }
        }
    }
    let mut outputs_changed = false;
    let mut new_outputs = graph.outputs().to_vec();
    for (gather_out, conv_present) in conv_rewires {
        let consumers: Vec<(NodeId, u32)> = graph.uses(gather_out).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < graph.node(cid).inputs().len() {
                graph.replace_input(cid, slot as usize, Some(conv_present));
            }
        }
        let gather_name = graph.value(gather_out).name.clone();
        for output in &mut new_outputs {
            if *output == gather_out {
                *output = conv_present;
                outputs_changed = true;
            }
        }
        if let Some(name) = gather_name {
            graph.value_mut(conv_present).set_name(Some(name));
            graph.value_mut(gather_out).set_name(None);
        }
    }
    // For PLE token history on S == 1, `GatherElements(Concat(past [1,H], tok [1,1], axis=1), Unsqueeze(Add(vt, [0..H]), [0]), axis=1)`
    // equals `Reshape(Slice(hist, -H, i64::MAX, axis=1), [1,H])` on NGramLookup's `Concat(past, tok, axis=1)`.
    // Rewriting it into that canonical form keeps `prologue_fusion::match_ngram_hash` active on S == 1 decode
    // and drops the last S == 1 use of `valid_tokens`.
    let mut ple_tok_rewires: Vec<(ValueId, ValueId, usize)> = Vec::new();
    for node in graph.nodes().values() {
        if !node.is_default_domain()
            || !matches!(node.op_type.as_str(), "Gather" | "GatherElements")
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0) != 1
        {
            continue;
        }
        let [Some(data), Some(indices)] = node.inputs() else {
            continue;
        };
        let Some(gather_out) = node.outputs().first().copied().flatten() else {
            continue;
        };
        let Some(concat_id) = graph.value(*data).producer() else {
            continue;
        };
        let concat = graph.node(concat_id);
        if !concat.is_default_domain()
            || concat.op_type != "Concat"
            || concat.attr("axis").and_then(|a| a.as_int()) != Some(1)
        {
            continue;
        }
        let [Some(past), Some(tok)] = concat.inputs() else {
            continue;
        };
        let (Ok(past_shape), Ok(tok_shape)) =
            (logical_shape(graph, *past), logical_shape(graph, *tok))
        else {
            continue;
        };
        let ([1, history], [1, 1]) = (past_shape.as_slice(), tok_shape.as_slice()) else {
            continue;
        };
        let raw_indices = if node.op_type == "GatherElements" {
            let Some(unsq) = graph.value(*indices).producer().map(|id| graph.node(id)) else {
                continue;
            };
            if !unsq.is_default_domain() || unsq.op_type != "Unsqueeze" {
                continue;
            }
            let Some(inner) = unsq.inputs().first().copied().flatten() else {
                continue;
            };
            inner
        } else {
            *indices
        };
        let Some((vt_id, _)) = match_conv_valid_indices(graph, raw_indices, *history) else {
            continue;
        };
        if !is_named_valid_tokens(graph, vt_id) {
            continue;
        }
        // Prefer NGramLookup's sibling `Concat(past, tok, axis=1)` (which has Slice consumers)
        // so `match_ngram_hash` sees `present_tokens` directly on the same `history` value.
        let history_val = graph
            .nodes()
            .values()
            .find_map(|cand| {
                if cand.id() != concat_id
                    && cand.is_default_domain()
                    && cand.op_type == "Concat"
                    && cand.attr("axis").and_then(|a| a.as_int()) == Some(1)
                    && cand.inputs() == [Some(*past), Some(*tok)]
                {
                    cand.outputs().first().copied().flatten()
                } else {
                    None
                }
            })
            .unwrap_or(*data);
        ple_tok_rewires.push((gather_out, history_val, *history));
    }
    for (gather_out, history_val, history) in ple_tok_rewires {
        let make_i64_const = |g: &mut Graph, vals: &[i64]| -> ValueId {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let data = nxrt_ir::TensorData::from_raw(DataType::Int64, vec![vals.len()], bytes);
            let id = g.create_value(DataType::Int64, nxrt_ir::static_shape([vals.len()]));
            g.set_initializer(id, WeightRef::Inline(data.into()));
            id
        };
        let next_id = |g: &Graph| -> NodeId {
            NodeId(g.nodes().keys().map(|id| id.0).max().unwrap_or(0) + 1)
        };
        let starts = make_i64_const(graph, &[-(history as i64)]);
        let ends = make_i64_const(graph, &[i64::MAX]);
        let axes = make_i64_const(graph, &[1]);
        let shape_const = make_i64_const(graph, &[1, history as i64]);
        let sl_out = graph.create_value(DataType::Int64, nxrt_ir::static_shape([1, history]));
        let sl_id = next_id(graph);
        graph.insert_node(Node::new(
            sl_id,
            "Slice",
            vec![Some(history_val), Some(starts), Some(ends), Some(axes)],
            vec![sl_out],
        ));
        let target = graph.create_value(DataType::Int64, nxrt_ir::static_shape([1, history]));
        let rs_id = next_id(graph);
        graph.insert_node(Node::new(
            rs_id,
            "Reshape",
            vec![Some(sl_out), Some(shape_const)],
            vec![target],
        ));
        let consumers: Vec<(NodeId, u32)> = graph.uses(gather_out).to_vec();
        for (cid, slot) in consumers {
            if (slot as usize) < graph.node(cid).inputs().len() {
                graph.replace_input(cid, slot as usize, Some(target));
            }
        }
        let gather_name = graph.value(gather_out).name.clone();
        for output in &mut new_outputs {
            if *output == gather_out {
                *output = target;
                outputs_changed = true;
            }
        }
        if let Some(name) = gather_name {
            graph.value_mut(target).set_name(Some(name));
            graph.value_mut(gather_out).set_name(None);
        }
    }
    if outputs_changed {
        graph.set_outputs(new_outputs);
    }
}

// A static indexed-attention mask can have no Shape or Constant nodes:
// its width is an initializer, but Sub(width, 1) and Concat(prefix, width)
// still need folding before IndexVisibility can prove the bounds and zero base.
pub(in crate::drift) fn needs_shape_folding(graph: &Graph) -> bool {
    graph.nodes().values().any(|node| {
        if !node.is_default_domain() {
            return false;
        }
        match node.op_type.as_str() {
            "Shape" | "Constant" => true,
            "ScatterElements"
                if matches!(node.attr("reduction"),
                Some(nxrt_ir::Attribute::String(mode)) if mode == b"add") =>
            {
                node.outputs().iter().flatten().any(|&out| {
                    graph.uses(out).iter().any(|&(id, slot)| {
                        let user = graph.node(id);
                        slot == 0 && user.is_default_domain() && user.op_type == "Greater"
                    })
                })
            }
            _ => false,
        }
    })
}

// Region compilation sees original ONNX nodes, so pass-list filtering

pub(super) fn rewrite(
    _api: &Api,
    pass: &dyn OptimizationPass,
    graph: &mut Graph,
    ctx: &PassContext,
) -> nxrt_ir::graph_rewrite::Result<()> {
    #[cfg(feature = "fusion-ablation")]
    {
        _api.ablation.run(pass, graph, ctx)
    }
    #[cfg(not(feature = "fusion-ablation"))]
    {
        pass.run(graph, ctx)
    }
}

pub(in crate::drift) fn rewrite_packed(
    _api: &Api,
    candidate: &mut Graph,
    context: &PassContext,
) -> Result<()> {
    // Direct graph compilation can bypass partition-level row selection.
    rewrite(
        _api,
        &nxrt_optimizer::dequantize_packed_gather::DequantizePackedGatherFusion,
        candidate,
        context,
    )
    .map_err(|error| invalid(format!("rewriting packed Drift gathers: {error}")))?;

    rewrite(
        _api,
        &PackedMatMulFusion::selecting(crate::packed_matmul::accepts_graph),
        candidate,
        context,
    )
    .map_err(|error| invalid(format!("rewriting packed Drift projections: {error}")))?;

    rewrite(
        _api,
        &QuantizedGroupedFusion::selecting(crate::packed_grouped::accepts),
        candidate,
        context,
    )
    .map_err(|error| {
        invalid(format!(
            "rewriting packed Drift expert projections: {error}"
        ))
    })?;

    Ok(())
}
