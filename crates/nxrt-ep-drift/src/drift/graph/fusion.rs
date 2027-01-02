//! Closed projection, router and recurrent patterns.
use super::*;
pub(in crate::drift) struct FlatStreamRms {
    pub(in crate::drift) input: ValueId,
    pub(in crate::drift) scale: ValueId,
    pub(in crate::drift) output: ValueId,
    pub(in crate::drift) norm: NodeId,
    pub(in crate::drift) epsilon: f32,
    pub(in crate::drift) private_input_view: Option<NodeId>,
    pub(in crate::drift) tokens: i32,
    pub(in crate::drift) streams: i32,
    pub(in crate::drift) width: i32,
}

pub(super) fn match_flat_stream_rms(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    flatten: &Node,
) -> Option<FlatStreamRms> {
    let matched = matcher
        .match_at(&FLAT_STREAM_RMS_PATTERN, flatten.id(), structural_options())
        .ok()??;
    if !no_artifacts_or_overload(graph, &matched) {
        return None;
    }
    let reshape = graph.node(capture_node(&matched, "expanded").ok()?);
    let norm = graph.node(capture_node(&matched, "normalized").ok()?);
    let input = capture_value(&matched, "input").ok()?;
    let expanded = capture_value(&matched, "expanded").ok()?;
    let scale = capture_value(&matched, "scale").ok()?;
    let normalized = capture_value(&matched, "normalized").ok()?;
    let output = capture_value(&matched, "out").ok()?;
    if graph.outputs().contains(&normalized)
        || graph.uses(normalized).as_slice() != [(flatten.id(), 0)]
        || !norm
            .attributes
            .keys()
            .all(|name| matches!(name.as_str(), "axis" | "epsilon" | "stash_type"))
        || [input, expanded, scale, normalized, output]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let [1, tokens, streams, width] = tensor(graph, expanded).ok()?.shape() else {
        return None;
    };
    if tokens < 1
        || streams < 2
        || !(4..=2048).contains(&width)
        || width % 4 != 0
        || tensor(graph, normalized).ok()?.shape() != [1, tokens, streams, width]
        || tensor(graph, scale).ok()?.shape() != [1, 1, streams, width]
        || tensor(graph, input).ok()?.shape() != [1, 1, tokens, streams.checked_mul(width)?]
        || tensor(graph, output).ok()?.shape() != tensor(graph, input).ok()?.shape()
    {
        return None;
    }
    let rank = logical_shape(graph, expanded).ok()?.len();
    plan::replay_standard(graph, reshape)?;
    plan::replay_standard(graph, flatten)?;
    let epsilon = crate::layer_normalization::Spec::last_axis_rms_epsilon(
        norm,
        graph.effective_opset(norm)?,
        rank,
    )?;
    let m = FlatStreamRms {
        epsilon,
        input,
        scale,
        output,
        norm: norm.id(),
        tokens,
        streams,
        width,
        private_input_view: (!graph.outputs().contains(&expanded)
            && graph.uses(expanded).as_slice() == [(norm.id(), 0)])
        .then_some(reshape.id()),
    };
    fixed::Flat::from_match(graph, &m)?;
    Some(m)
}

pub(super) struct GatedRms {
    pub(super) norm: NodeId,
    pub(super) sigmoid: NodeId,
    pub(super) input: ValueId,
    pub(super) scale: ValueId,
    pub(super) gate: ValueId,
    pub(super) output: ValueId,
    pub(super) permuted: Option<[i32; 3]>,
    pub(super) gate_slice_offset: i32,
}

/// If `val` is produced by a private contiguous channel `Slice` (optionally
/// followed by private `Reshape` views) over the last axis of a `[1, 1, full]`
/// FP32 tensor with a 4-aligned start offset, return `(nodes_to_skip,
/// source_value_id, start_slices)` so the consumer shader can read directly at
/// `start_slices` without emitting a GPU `strided_slice`.
pub(super) fn unwrap_private_channel_slice(
    graph: &Graph,
    mut val: ValueId,
    expected_len: usize,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<(Vec<NodeId>, ValueId, i32)> {
    let mut to_skip = Vec::new();
    for _ in 0..4 {
        if graph.outputs().contains(&val) || graph.value(val).is_graph_input() {
            return None;
        }
        if graph.uses(val).len() != 1 {
            return None;
        }
        let node = graph.try_node(graph.value(val).producer()?)?;
        if skipped.contains(&node.id())
            || !node.is_default_domain()
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
        {
            return None;
        }
        if node.op_type == "Reshape" && node.attributes.is_empty() {
            let [Some(inner), Some(shape_val)] = node.inputs() else {
                return None;
            };
            let dims = constant_i64(graph, node, 1).ok()?;
            if !graph.is_constant_initializer(*shape_val)
                || graph.value(*inner).dtype() != DataType::Float32
                || nxrt_ir::shape_transform::reshape(
                    &logical_shape(graph, *inner).ok()?,
                    &dims,
                    false,
                )
                .ok()?
                    != logical_shape(graph, val).ok()?
            {
                return None;
            }
            to_skip.push(node.id());
            val = *inner;
            continue;
        }
        if node.op_type != "Slice"
            || !node.attributes.is_empty()
            || !(4..=5).contains(&node.inputs().len())
            || graph.effective_opset(node)? < 10
        {
            return None;
        }
        let src = node.inputs().first().copied().flatten()?;
        let starts = constant_i64(graph, node, 1).ok()?;
        let ends = constant_i64(graph, node, 2).ok()?;
        let axes = constant_i64(graph, node, 3).ok()?;
        if node.inputs().get(4).is_some_and(Option::is_some)
            && constant_i64(graph, node, 4).ok().as_deref() != Some(&[1])
        {
            return None;
        }
        let ([start], [end], [axis]) = (starts.as_slice(), ends.as_slice(), axes.as_slice()) else {
            return None;
        };
        let src_shape = logical_shape(graph, src).ok()?;
        let rank = src_shape.len();
        if rank < 2
            || src_shape[..rank - 1].iter().any(|&d| d != 1)
            || graph.value(src).dtype() != DataType::Float32
            || (*axis != -1 && *axis != (rank - 1) as i64)
            || *start < 0
            || *start % 4 != 0
            || *end <= *start
            || (*end - *start) as usize != expected_len
            || (*end as usize) > src_shape[rank - 1]
        {
            return None;
        }
        let mut expected = src_shape;
        expected[rank - 1] = expected_len;
        if logical_shape(graph, val).ok()? != expected {
            return None;
        }
        to_skip.push(node.id());
        return Some((to_skip, src, i32::try_from(*start / 4).ok()?));
    }
    None
}

pub(super) fn match_gated_rms(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    node: &Node,
) -> Option<GatedRms> {
    if !node.is_default_domain() || node.op_type != "Mul" || !node.attributes.is_empty() {
        return None;
    }
    let matched = matcher
        .match_at(&GATED_RMS_PATTERN, node.id(), closed_options())
        .ok()??;
    if !no_artifacts_or_overload(graph, &matched) {
        return None;
    }
    let norm = graph.node(capture_node(&matched, "norm").ok()?);
    let sigmoid = graph.node(capture_node(&matched, "sig").ok()?);
    let input = capture_value(&matched, "input").ok()?;
    let scale = capture_value(&matched, "scale").ok()?;
    let gate = capture_value(&matched, "gate").ok()?;
    let output = capture_value(&matched, "out").ok()?;
    let shape = logical_shape(graph, input).ok()?;
    let &[channels] = logical_shape(graph, scale).ok()?.as_slice() else {
        return None;
    };
    let rank = i64::try_from(shape.len()).ok()?;
    if !graph
        .effective_opset(node)
        .is_some_and(|version| version >= 7)
        || !graph
            .effective_opset(sigmoid)
            .is_some_and(|version| version >= 6)
        || !(4..=2048).contains(&channels)
        || channels % 4 != 0
    {
        return None;
    }
    let axis = norm
        .attr("axis")
        .and_then(|axis| axis.as_int())
        .unwrap_or(-1);
    if !sigmoid.attributes.is_empty()
        || norm
            .attr("stash_type")
            .is_some_and(|stash| stash.as_int() != Some(1))
        || (axis != -1 && axis != rank - 1)
        || shape.last() != Some(&channels)
        || [input, scale, gate, output]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Float32)
        || logical_shape(graph, gate).ok()? != shape
        || logical_shape(graph, output).ok()? != shape
    {
        return None;
    }
    crate::layer_normalization::Spec::rms(norm, graph.effective_opset(norm)?, shape.len())?;
    Some(GatedRms {
        norm: norm.id(),
        sigmoid: sigmoid.id(),
        input,
        scale,
        gate,
        output,
        permuted: None,
        gate_slice_offset: 0,
    })
}

pub(super) fn fp32_bank(graph: &Graph, n: &Node) -> Option<nxrt_ir::dequantize_packed::Metadata> {
    use nxrt_ir::packed_arithmetic::{ActivationArithmetic, is_attribute};
    if !n.overload.is_empty()
        || n.has_runtime_artifact()
        || graph.effective_opset(n) != Some(1)
        || n.attributes.keys().any(|name| {
            !matches!(name.as_str(), "format" | "shape" | "output_dtype") && !is_attribute(name)
        })
        || ActivationArithmetic::from_node(n).ok()? != ActivationArithmetic::Float32
    {
        return None;
    }
    nxrt_ir::dequantize_packed::Metadata::from_node(n).ok()
}

/// Private gate and up projections sharing an activation and packed layout.
pub(super) struct PackedSwiGluPair {
    pub(super) format: nxrt_ir::dequantize_packed::Format,
    pub(super) activation: ValueId,
    pub(super) gate_weights: ValueId,
    pub(super) up_weights: ValueId,
    pub(super) output: ValueId,
    pub(super) gate_proj: NodeId,
    pub(super) up_proj: NodeId,
    pub(super) swish: Option<NodeId>,
}

pub(super) fn match_packed_swiglu_pair(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    mul: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<PackedSwiGluPair> {
    let native = nxrt_ir::standard_math::is_unit_swiglu(graph, mul);
    let pattern = if native {
        &PACKED_NATIVE_SWIGLU_PAIR_PATTERN
    } else if mul.is_default_domain() && mul.op_type == "Mul" && mul.attributes.is_empty() {
        &PACKED_SWIGLU_PAIR_PATTERN
    } else {
        return None;
    };
    use nxrt_ir::dequantize_packed::Format;
    let projection = |n: &Node| -> Option<(usize, usize, Format)> {
        if skipped.contains(&n.id()) {
            return None;
        }
        let meta = fp32_bank(graph, n)?;
        let &[columns, depth] = meta.shape() else {
            return None;
        };
        if !matches!(meta.format(), Format::Q8_0 | Format::Q4_0)
            || meta.dtype() != DataType::Float32
            || depth / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        {
            return None;
        }
        Some((columns, depth, meta.format()))
    };
    let mut found = None;
    let _ = matcher.visit_at(pattern, mul.id(), closed_options(), |matched| {
        if !no_artifacts_or_overload(graph, &matched)
            || matched.nodes().iter().any(|id| skipped.contains(id))
        {
            return Ok(true);
        }
        let gate_proj_id = capture_node(&matched, "gate_proj")?;
        let up_proj_id = capture_node(&matched, "up_proj")?;
        let swish_id = if native {
            None
        } else {
            Some(capture_node(&matched, "swish")?)
        };
        if gate_proj_id == up_proj_id {
            return Ok(true);
        }
        if let Some(id) = swish_id {
            let swish = graph.node(id);
            if crate::elementwise::swish_alpha(swish, graph.effective_opset(swish).unwrap_or(0))
                != Some(1.0)
            {
                return Ok(true);
            }
        }
        let (Some((gn, gk, format)), Some((un, uk, up_format))) = (
            projection(graph.node(gate_proj_id)),
            projection(graph.node(up_proj_id)),
        ) else {
            return Ok(true);
        };
        let gx = capture_value(&matched, "x")?;
        let gw = capture_value(&matched, "gw")?;
        let uw = capture_value(&matched, "uw")?;
        let output = capture_value(&matched, "out")?;
        if format != up_format
            || gn != un
            || gk != uk
            || graph.value(gw).dtype() != DataType::Uint8
            || graph.value(uw).dtype() != DataType::Uint8
        {
            return Ok(true);
        }
        let (Ok(in_shape), Ok(out_shape)) =
            (logical_shape(graph, gx), logical_shape(graph, output))
        else {
            return Ok(true);
        };
        let (Some((&depth, prefix)), Some((&cols, out_prefix))) =
            (in_shape.split_last(), out_shape.split_last())
        else {
            return Ok(true);
        };
        let Some(rows) = nxrt_ir::checked_numel(prefix) else {
            return Ok(true);
        };
        if depth != gk || cols != gn || prefix != out_prefix || rows == 0 || rows > 8 {
            return Ok(true);
        }
        found = Some(PackedSwiGluPair {
            format,
            activation: gx,
            gate_weights: gw,
            up_weights: uw,
            output,
            gate_proj: gate_proj_id,
            up_proj: up_proj_id,
            swish: swish_id,
        });
        Ok(false)
    });
    found
}

pub(super) struct FusedRecurrentGatePlan {
    pub(super) decay_source: Option<ValueId>,
    pub(super) decay_offset: i32,
    pub(super) decay_transpose: Option<[i32; 2]>,
    pub(super) decay_params: Option<(ValueId, ValueId)>,
    pub(super) beta_source: Option<ValueId>,
    pub(super) beta_offset: i32,
    pub(super) beta_transpose: Option<[i32; 2]>,
    pub(super) beta_sigmoid: bool,
    pub(super) skipped: Vec<NodeId>,
}

type RecurrentGateOverride = ((ValueId, NodeId, u32), (ValueId, NodeId, u32));

pub(super) fn match_recurrent_gates(
    graph: &Graph,
    recurrence: &Node,
    already_skipped: &std::collections::HashSet<NodeId>,
    override_gates: Option<RecurrentGateOverride>,
) -> Option<FusedRecurrentGatePlan> {
    let opset = graph.effective_opset(recurrence).unwrap_or(0);
    let spec = crate::linear_attention::Spec::parse(recurrence, opset).ok()?;
    let q = recurrence.inputs().first().copied().flatten()?;
    let [1, seq, _] = *logical_shape(graph, q).ok()?.as_slice() else {
        return None;
    };
    if seq == 0 {
        return None;
    }
    if seq > 1 {
        // Multi-token fused gate lowering uses the `prefill_simd_sum` path;
        // share its exact eligibility predicate with `graph_state_wire`.
        let past_id = recurrence.inputs().get(3).copied().flatten()?;
        let past_shape = logical_shape(graph, past_id).ok()?;
        if !spec.supports_prefill_simd_sum(&past_shape) {
            return None;
        }
    }
    let heads = spec.scalar_gate_heads(4)?;
    if spec.scalar_gate_heads(5) != Some(heads) || heads % 4 != 0 {
        return None;
    }
    let producer = |id| {
        graph
            .value(id)
            .producer()
            .and_then(|nid| graph.try_node(nid))
    };
    let private_to = |id: ValueId, consumer: NodeId, slot: u32| {
        !graph.outputs().contains(&id)
            && !graph.value(id).is_graph_input()
            && graph.uses(id).as_slice() == [(consumer, slot)]
    };
    let plain = |n: &Node, op: &str| {
        !already_skipped.contains(&n.id())
            && n.is_default_domain()
            && n.op_type == op
            && n.overload.is_empty()
            && !n.has_runtime_artifact()
    };
    // Strip optional head-order Reshape -> Transpose -> Reshape wrapping a [1, seq, heads] gate.
    let strip_order = |mut val: ValueId,
                       consumer: NodeId,
                       slot: u32,
                       skipped: &mut Vec<NodeId>|
     -> (ValueId, Option<[i32; 2]>, NodeId, u32) {
        if !private_to(val, consumer, slot) {
            return (val, None, consumer, slot);
        }
        let Some(r2) = producer(val) else {
            return (val, None, consumer, slot);
        };
        if plain(r2, "Reshape")
            && let [Some(t_out), Some(_)] = r2.inputs()
            && private_to(*t_out, r2.id(), 0)
            && let Some(tr) = producer(*t_out)
            && plain(tr, "Transpose")
            && let [Some(r1_out)] = tr.inputs()
            && private_to(*r1_out, tr.id(), 0)
            && let Some(r1) = producer(*r1_out)
            && plain(r1, "Reshape")
            && let [Some(src), Some(_)] = r1.inputs()
            && logical_shape(graph, *src).ok().as_deref() == Some(&[1, seq, heads])
        {
            let perm = tr.attr("perm").and_then(|a| a.as_ints());
            let gc = match (logical_shape(graph, *r1_out).ok().as_deref(), perm) {
                (Some(&[1, r, groups, channels, 1]), Some(&[0, 1, 3, 2, 4])) if r == seq => {
                    Some((groups, channels))
                }
                (Some(&[1, r, groups, channels]), Some(&[0, 1, 3, 2])) if r == seq => {
                    Some((groups, channels))
                }
                _ => None,
            };
            if let Some((groups, channels)) = gc
                && groups > 1
                && channels > 1
                && groups * channels == heads
            {
                skipped.extend([r2.id(), tr.id(), r1.id()]);
                val = *src;
                return (val, Some([groups as i32, channels as i32]), r1.id(), 0);
            }
        }
        (val, None, consumer, slot)
    };
    // Optionally unwrap Slice(src, start, end, axis=-1) returning (src, start_offset).
    let unwrap_slice =
        |val: ValueId, consumer: NodeId, slot: u32, skipped: &mut Vec<NodeId>| -> (ValueId, i32) {
            if !private_to(val, consumer, slot) {
                return (val, 0);
            }
            let Some(sl) = producer(val) else {
                return (val, 0);
            };
            if !plain(sl, "Slice") {
                return (val, 0);
            }
            let Some(src) = sl.inputs().first().copied().flatten() else {
                return (val, 0);
            };
            let (Ok(starts), Ok(ends), Ok(axes)) = (
                constant_i64(graph, sl, 1),
                constant_i64(graph, sl, 2),
                constant_i64(graph, sl, 3),
            ) else {
                return (val, 0);
            };
            if sl.inputs().get(4).is_some_and(Option::is_some)
                && constant_i64(graph, sl, 4).ok().as_deref() != Some(&[1])
            {
                return (val, 0);
            }
            if let ([start], [end], [axis]) = (starts.as_slice(), ends.as_slice(), axes.as_slice())
                && (*axis == -1 || *axis == 2)
                && *start >= 0
                && *end - *start == heads as i64
                && let Ok(src_shape) = logical_shape(graph, src)
                && src_shape.len() == 3
                && src_shape[0] == 1
                && src_shape[1] == seq
                && src_shape[2] >= *end as usize
                && graph.value(src).dtype() == DataType::Float32
            {
                skipped.push(sl.id());
                return (src, *start as i32);
            }
            (val, 0)
        };

    let mut skipped = Vec::new();
    let mut decay_source = None;
    let mut decay_offset = 0;
    let mut decay_transpose = None;
    let mut decay_params = None;
    let decay_entry = override_gates.map(|(d, _)| d).or_else(|| {
        recurrence
            .inputs()
            .get(4)
            .copied()
            .flatten()
            .map(|v| (v, recurrence.id(), 4u32))
    });
    if let Some((decay_val, decay_consumer, decay_slot)) = decay_entry {
        let mut d_skipped = Vec::new();
        let (d_val, d_tr, d_cons, d_slot) =
            strip_order(decay_val, decay_consumer, decay_slot, &mut d_skipped);
        if private_to(d_val, d_cons, d_slot)
            && let Some(mul) = producer(d_val)
            && plain(mul, "Mul")
            && mul.attributes.is_empty()
            && let [Some(ma), Some(mb)] = mul.inputs()
        {
            for (sp_slot, sp_val, mult_val) in [(0u32, *ma, *mb), (1u32, *mb, *ma)] {
                if !private_to(sp_val, mul.id(), sp_slot)
                    || logical_shape(graph, mult_val).ok().as_deref() != Some(&[heads])
                    || graph.value(mult_val).dtype() != DataType::Float32
                {
                    continue;
                }
                let Some(sp) = producer(sp_val) else {
                    continue;
                };
                if !plain(sp, "Softplus") || !sp.attributes.is_empty() {
                    continue;
                }
                let [Some(add_val)] = sp.inputs() else {
                    continue;
                };
                if !private_to(*add_val, sp.id(), 0) {
                    continue;
                }
                let Some(add) = producer(*add_val) else {
                    continue;
                };
                if !plain(add, "Add") || !add.attributes.is_empty() {
                    continue;
                }
                let [Some(aa), Some(ab)] = add.inputs() else {
                    continue;
                };
                for (a_slot, a_val, dt_val) in [(0u32, *aa, *ab), (1u32, *ab, *aa)] {
                    if logical_shape(graph, dt_val).ok().as_deref() != Some(&[heads])
                        || logical_shape(graph, a_val).ok().as_deref() != Some(&[1, seq, heads])
                        || graph.value(dt_val).dtype() != DataType::Float32
                        || graph.value(a_val).dtype() != DataType::Float32
                    {
                        continue;
                    }
                    d_skipped.extend([mul.id(), sp.id(), add.id()]);
                    let (src, off) = unwrap_slice(a_val, add.id(), a_slot, &mut d_skipped);
                    decay_source = Some(src);
                    decay_offset = off;
                    decay_transpose = d_tr;
                    decay_params = Some((dt_val, mult_val));
                    skipped.extend(d_skipped.iter().copied());
                    break;
                }
                if decay_source.is_some() {
                    break;
                }
            }
        }
    }

    let mut beta_source = None;
    let mut beta_offset = 0;
    let mut beta_transpose = None;
    let mut beta_sigmoid = false;
    let beta_entry = override_gates.map(|(_, b)| b).or_else(|| {
        recurrence
            .inputs()
            .get(5)
            .copied()
            .flatten()
            .map(|v| (v, recurrence.id(), 5u32))
    });
    if let Some((beta_val, beta_consumer, beta_slot)) = beta_entry {
        let mut b_skipped = Vec::new();
        let (b_val, b_tr, b_cons, b_slot) =
            strip_order(beta_val, beta_consumer, beta_slot, &mut b_skipped);
        if private_to(b_val, b_cons, b_slot)
            && let Some(sig) = producer(b_val)
            && plain(sig, "Sigmoid")
            && sig.attributes.is_empty()
            && let [Some(raw_b)] = sig.inputs()
            && logical_shape(graph, *raw_b).ok().as_deref() == Some(&[1, seq, heads])
            && graph.value(*raw_b).dtype() == DataType::Float32
        {
            b_skipped.push(sig.id());
            let (src, off) = unwrap_slice(*raw_b, sig.id(), 0, &mut b_skipped);
            beta_source = Some(src);
            beta_offset = off;
            beta_transpose = b_tr;
            beta_sigmoid = true;
            skipped.extend(b_skipped);
        }
    }

    if decay_source.is_none() && !beta_sigmoid {
        return None;
    }
    Some(FusedRecurrentGatePlan {
        decay_source,
        decay_offset,
        decay_transpose,
        decay_params,
        beta_source,
        beta_offset,
        beta_transpose,
        beta_sigmoid,
        skipped,
    })
}

pub(super) fn match_q8_split_gate(
    graph: &Graph,
    proj: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<(fixed::Split, Vec<NodeId>)> {
    if skipped.contains(&proj.id())
        || proj.domain() != nxrt_ir::RUNTIME_DOMAIN
        || proj.op_type != nxrt_ir::packed_matmul::OP
    {
        return None;
    }
    let meta = fp32_bank(graph, proj)?;
    let &[n, k] = meta.shape() else {
        return None;
    };
    if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
        || meta.dtype() != DataType::Float32
        || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        || !n.is_multiple_of(8)
    {
        return None;
    }
    let ([Some(x), Some(w)], [Some(proj_out)]) = (proj.inputs(), proj.outputs()) else {
        return None;
    };
    if graph.value(*w).dtype() != DataType::Uint8 || graph.outputs().contains(proj_out) {
        return None;
    }
    let in_shape = logical_shape(graph, *x).ok()?;
    let (&depth, in_prefix) = in_shape.split_last()?;
    if graph.value(*proj_out).dtype() != DataType::Float32
        || logical_shape(graph, *proj_out).ok()?.strip_suffix(&[n]) != Some(in_prefix)
        || depth != k
        || nxrt_ir::checked_numel(in_prefix) != Some(1)
    {
        return None;
    }
    let uses = graph.uses(*proj_out);
    let [(reshape_id, 0)] = uses.as_slice() else {
        return None;
    };
    let reshape = graph.node(*reshape_id);
    if skipped.contains(&reshape.id())
        || !reshape.is_default_domain()
        || reshape.op_type != "Reshape"
        || !reshape.overload.is_empty()
        || reshape.has_runtime_artifact()
    {
        return None;
    }
    let [Some(_), Some(shape_init)] = reshape.inputs() else {
        return None;
    };
    let [Some(grouped)] = reshape.outputs() else {
        return None;
    };
    if plan::replay_standard(graph, reshape).is_none()
        || !graph.is_constant_initializer(*shape_init)
        || graph.outputs().contains(grouped)
    {
        return None;
    }
    let grouped_shape = logical_shape(graph, *grouped).ok()?;
    let [prefix @ .., groups, per_group] = grouped_shape.as_slice() else {
        return None;
    };
    if nxrt_ir::checked_numel(prefix) != Some(1)
        || *groups < 2
        || *per_group < 8
        || !per_group.is_multiple_of(8)
        || groups.checked_mul(*per_group) != Some(n)
    {
        return None;
    }
    let half_w = *per_group / 2;
    let grouped_uses = graph.uses(*grouped);
    if grouped_uses.len() != 2 || grouped_uses.iter().any(|&(_, slot)| slot != 0) {
        return None;
    }
    let mut part0: Option<(NodeId, ValueId)> = None;
    let mut part1: Option<(NodeId, ValueId)> = None;
    let grouped_rank = grouped_shape.len() as i64;
    for &(sl_id, _) in &grouped_uses {
        let sl = graph.node(sl_id);
        if skipped.contains(&sl.id())
            || !sl.is_default_domain()
            || sl.op_type != "Slice"
            || !sl.overload.is_empty()
            || sl.has_runtime_artifact()
            || !sl.attributes.is_empty()
            || !(4..=5).contains(&sl.inputs().len())
            || graph.effective_opset(sl)? < 10
            || sl.inputs()[1..].iter().flatten().any(|&v| {
                !(graph.is_constant_initializer(v)
                    || graph
                        .value(v)
                        .producer()
                        .is_some_and(|id| plan::constant_parameter(graph, graph.node(id))))
                    || graph.value(v).dtype() != DataType::Int64
                    || graph.value(v).shape() != [nxrt_ir::Dim::Static(1)]
            })
        {
            return None;
        }
        let starts = constant_i64(graph, sl, 1).ok()?;
        let ends = constant_i64(graph, sl, 2).ok()?;
        let axes = constant_i64(graph, sl, 3).ok()?;
        if sl.inputs().get(4).is_some_and(Option::is_some)
            && constant_i64(graph, sl, 4).ok().as_deref() != Some(&[1])
        {
            return None;
        }
        let ([start], [end], [axis]) = (starts.as_slice(), ends.as_slice(), axes.as_slice()) else {
            return None;
        };
        if *axis != -1 && *axis != grouped_rank - 1 {
            return None;
        }
        let [Some(sl_out)] = sl.outputs() else {
            return None;
        };
        let mut sliced = grouped_shape.clone();
        *sliced.last_mut()? = half_w;
        if graph.value(*sl_out).dtype() != DataType::Float32
            || logical_shape(graph, *sl_out).ok()? != sliced
        {
            return None;
        }
        if *start == 0 && *end == half_w as i64 {
            part0 = Some((sl.id(), *sl_out));
        } else if *start == half_w as i64 && *end == *per_group as i64 {
            part1 = Some((sl.id(), *sl_out));
        } else {
            return None;
        }
    }
    let (sl0_id, mut out0) = part0?;
    let (sl1_id, mut out1) = part1?;
    let mut to_skip = vec![reshape.id(), sl0_id, sl1_id];

    // Optionally absorb a private trailing Reshape on out0 (e.g. [1,1,16,256] -> [1,1,4096] -> [1,1,16,256])
    // only if it keeps the exact [1,1,groups,half_w] wire or flat wire.
    let absorb_private_reshape = |val: &mut ValueId, skip: &mut Vec<NodeId>| {
        if graph.outputs().contains(val) {
            return;
        }
        let uses = graph.uses(*val);
        if let [(rid, 0)] = uses.as_slice() {
            let r = graph.node(*rid);
            if !skipped.contains(&r.id())
                && r.is_default_domain()
                && r.op_type == "Reshape"
                && r.overload.is_empty()
                && !r.has_runtime_artifact()
                && let [Some(_), Some(sh)] = r.inputs()
                && graph.is_constant_initializer(*sh)
                && plan::replay_standard(graph, r).is_some()
                && let [Some(next)] = r.outputs()
            {
                skip.push(r.id());
                *val = *next;
            }
        }
    };
    absorb_private_reshape(&mut out0, &mut to_skip);
    absorb_private_reshape(&mut out1, &mut to_skip);

    // Optionally absorb a private Sigmoid on out1 (the QSA attention gate!).
    let mut apply_sigmoid = false;
    if !graph.outputs().contains(&out1)
        && let [(sig_id, 0)] = graph.uses(out1).as_slice()
    {
        let sig = graph.node(*sig_id);
        if !skipped.contains(&sig.id())
            && sig.is_default_domain()
            && sig.op_type == "Sigmoid"
            && sig.overload.is_empty()
            && !sig.has_runtime_artifact()
            && sig.attributes.is_empty()
            && sig.inputs() == [Some(out1)]
            && let [Some(sig_out)] = sig.outputs()
            && graph.value(*sig_out).shape() == graph.value(out1).shape()
        {
            to_skip.push(sig.id());
            out1 = *sig_out;
            apply_sigmoid = true;
        }
    }
    if [out0, out1]
        .into_iter()
        .any(|v| !graph.outputs().contains(&v) && graph.consumers(v).is_empty())
    {
        return None;
    }
    let op = fixed::Split {
        activation: *x,
        weights: *w,
        groups: i64::try_from(*groups).ok()?,
        out0,
        out1,
        sigmoid: i64::from(apply_sigmoid),
    };
    op.geometry(graph)?;
    Some((op, to_skip))
}

pub(super) struct Q8VectorInputGate {
    pub(super) activation: ValueId,
    pub(super) gate: ValueId,
    pub(super) weights: ValueId,
    pub(super) output: ValueId,
    pub(super) skipped: Vec<NodeId>,
}

/// Match single-row Q8_0 `PackedMatMul(Mul(x, gate), W)` (e.g. QSA
/// `o_proj(Reshape(Transpose(attn_out)) * sigmoid(gate))`) so the elementwise
/// vector gate and optional layout-only reshape/transpose fuse directly into
/// the Q8_0 GEMV input read.
pub(super) fn match_q8_vector_input_gate(
    graph: &Graph,
    proj: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<Q8VectorInputGate> {
    if skipped.contains(&proj.id())
        || proj.domain() != nxrt_ir::RUNTIME_DOMAIN
        || proj.op_type != nxrt_ir::packed_matmul::OP
    {
        return None;
    }
    let meta = fp32_bank(graph, proj)?;
    let &[n, k] = meta.shape() else {
        return None;
    };
    if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
        || meta.dtype() != DataType::Float32
        || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
        || !n.is_multiple_of(4)
    {
        return None;
    }
    let ([Some(mul_out), Some(weights)], [Some(output)]) = (proj.inputs(), proj.outputs()) else {
        return None;
    };
    if graph.value(*weights).dtype() != DataType::Uint8
        || graph.value(*mul_out).dtype() != DataType::Float32
        || graph.value(*output).dtype() != DataType::Float32
        || graph.outputs().contains(mul_out)
        || graph.value(*mul_out).is_graph_input()
        || graph.uses(*mul_out).as_slice() != [(proj.id(), 0)]
    {
        return None;
    }
    let mul_shape = logical_shape(graph, *mul_out).ok()?;
    let (&depth, prefix) = mul_shape.split_last()?;
    if depth != k || nxrt_ir::checked_numel(prefix) != Some(1) {
        return None;
    }
    let mul_id = graph.value(*mul_out).producer()?;
    if skipped.contains(&mul_id) {
        return None;
    }
    let mul = graph.node(mul_id);
    if !mul.is_default_domain()
        || mul.op_type != "Mul"
        || !mul.overload.is_empty()
        || mul.has_runtime_artifact()
        || !mul.attributes.is_empty()
    {
        return None;
    }
    let ([Some(a), Some(b)], [Some(mo)]) = (mul.inputs(), mul.outputs()) else {
        return None;
    };
    if *mo != *mul_out
        || graph.value(*a).dtype() != DataType::Float32
        || graph.value(*b).dtype() != DataType::Float32
        || logical_shape(graph, *a).ok().as_deref() != Some(mul_shape.as_slice())
        || logical_shape(graph, *b).ok().as_deref() != Some(mul_shape.as_slice())
    {
        return None;
    }
    let try_unwrap_view =
        |val: ValueId, consumer: NodeId, slot: u32| -> Option<(ValueId, Vec<NodeId>)> {
            if graph.outputs().contains(&val)
                || graph.value(val).is_graph_input()
                || graph.uses(val).as_slice() != [(consumer, slot)]
            {
                return None;
            }
            let nid = graph.value(val).producer()?;
            if skipped.contains(&nid) {
                return None;
            }
            let n = graph.node(nid);
            if !n.is_default_domain()
                || n.op_type != "Reshape"
                || !n.overload.is_empty()
                || n.has_runtime_artifact()
            {
                return None;
            }
            let [Some(src), Some(shape_init)] = n.inputs() else {
                return None;
            };
            if !graph.is_constant_initializer(*shape_init)
                || plan::replay_standard(graph, n).is_none()
            {
                return None;
            }
            let mut extra = vec![nid];
            let mut cur = *src;
            // Also unwrap a private no-op Transpose([0, 2, 1, 3]) on [1, H, 1, D] <-> [1, 1, H, D].
            if !graph.outputs().contains(&cur)
                && !graph.value(cur).is_graph_input()
                && graph.uses(cur).as_slice() == [(nid, 0)]
                && let Some(tid) = graph.value(cur).producer()
                && !skipped.contains(&tid)
            {
                let tn = graph.node(tid);
                if tn.is_default_domain()
                    && tn.op_type == "Transpose"
                    && tn.overload.is_empty()
                    && !tn.has_runtime_artifact()
                    && tn.attributes.len() == 1
                    && tn.attr("perm").and_then(|v| v.as_ints()) == Some(&[0, 2, 1, 3])
                    && let [Some(tsrc)] = tn.inputs()
                    && let Ok(ts) = logical_shape(graph, *tsrc)
                    && matches!(ts.as_slice(), [1, _, 1, _] | [1, 1, _, _])
                    && logical_shape(graph, cur).is_ok_and(|v| v == [1, ts[2], ts[1], ts[3]])
                {
                    extra.push(tid);
                    cur = *tsrc;
                }
            }
            Some((cur, extra))
        };
    let mut to_skip = vec![mul_id];
    let (activation, gate) = if let Some((inner, extra)) = try_unwrap_view(*a, mul_id, 0) {
        to_skip.extend(extra);
        (inner, *b)
    } else if let Some((inner, extra)) = try_unwrap_view(*b, mul_id, 1) {
        to_skip.extend(extra);
        (inner, *a)
    } else {
        (*a, *b)
    };
    let m = Q8VectorInputGate {
        activation,
        gate,
        weights: *weights,
        output: *output,
        skipped: to_skip,
    };
    fixed::GatedProjection::vector(&m).geometry(graph)?;
    Some(m)
}

pub(super) struct Q8ScalarGate {
    pub(super) activation: ValueId,
    pub(super) weights: ValueId,
    pub(super) gate_scalar: ValueId,
    pub(super) output: ValueId,
    pub(super) proj: NodeId,
}

pub(super) fn match_q8_scalar_gate(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    mul: &Node,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<Q8ScalarGate> {
    if !mul.is_default_domain() || mul.op_type != "Mul" || !mul.attributes.is_empty() {
        return None;
    }
    let [Some(output)] = mul.outputs() else {
        return None;
    };
    let out_shape = logical_shape(graph, *output).ok()?;
    let (&cols, out_prefix) = out_shape.split_last()?;
    let rows = nxrt_ir::checked_numel(out_prefix)?;
    if rows == 0 || rows > 8 {
        return None;
    }
    let mut found = None;
    let _ = matcher.visit_at(
        &Q8_SCALAR_GATE_PATTERN,
        mul.id(),
        closed_options(),
        |matched| {
            if !no_artifacts_or_overload(graph, &matched)
                || matched.nodes().iter().any(|id| skipped.contains(id))
            {
                return Ok(true);
            }
            let proj_id = capture_node(&matched, "proj")?;
            let proj = graph.node(proj_id);
            let Some(meta) = fp32_bank(graph, proj) else {
                return Ok(true);
            };
            let &[n, k] = meta.shape() else {
                return Ok(true);
            };
            if meta.format() != nxrt_ir::dequantize_packed::Format::Q8_0
                || meta.dtype() != DataType::Float32
                || k / 32 <= crate::packed_matmul::BLOCKS_PER_PARTIAL
                || n != cols
            {
                return Ok(true);
            }
            let x = capture_value(&matched, "x")?;
            let w = capture_value(&matched, "w")?;
            let gate_val = capture_value(&matched, "gate_scalar")?;
            if graph.value(w).dtype() != DataType::Uint8
                || graph.value(gate_val).dtype() != DataType::Float32
            {
                return Ok(true);
            }
            let (Ok(in_shape), Ok(gate_shape)) =
                (logical_shape(graph, x), logical_shape(graph, gate_val))
            else {
                return Ok(true);
            };
            let (Some((&depth, in_prefix)), Some((&1, gate_prefix))) =
                (in_shape.split_last(), gate_shape.split_last())
            else {
                return Ok(true);
            };
            if depth != k || in_prefix != out_prefix || gate_prefix != out_prefix {
                return Ok(true);
            }
            let m = Q8ScalarGate {
                activation: x,
                weights: w,
                gate_scalar: gate_val,
                output: *output,
                proj: proj_id,
            };
            if fixed::GatedProjection::scalar(&m).geometry(graph).is_none() {
                return Ok(true);
            }
            found = Some(m);
            Ok(false)
        },
    );
    found
}

#[allow(clippy::type_complexity)]
pub(super) fn permuted_sigmoid_gate(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    mul: &Node,
) -> Option<(fixed::PermutedGate, Vec<NodeId>)> {
    if !mul.is_default_domain() || mul.op_type != "Mul" || !mul.attributes.is_empty() {
        return None;
    }
    for (pattern, layout) in [
        (&*DIRECT_SIGMOID_GATE_PATTERN, HeadView::Grouped),
        (&*PERMUTED_SIGMOID_GATE_PATTERN, HeadView::Flat),
    ] {
        let mut found = None;
        let _ = matcher.visit_at(pattern, mul.id(), closed_options(), |matched| {
            if !no_artifacts_or_overload(graph, &matched) {
                return Ok(true);
            }
            let transpose_id = capture_node(&matched, "permuted")?;
            let reshape_id = capture_node(&matched, "view")?;
            let sigmoid_id = capture_node(&matched, "gate")?;
            let reshape = graph.node(reshape_id);
            let sigmoid = graph.node(sigmoid_id);
            let view = capture_value(&matched, "view")?;
            let gate = capture_value(&matched, "gate")?;
            let data = capture_value(&matched, "data")?;
            let output = capture_value(&matched, "out")?;
            let r2_shape = capture_value(&matched, "r2_shape")?;
            let input = match layout {
                HeadView::Flat => capture_value(&matched, "flat")?,
                HeadView::Grouped => view,
            };
            let Some((source, [groups, channels, width])) = head_view(graph, input, layout, 1)
            else {
                return Ok(true);
            };
            let Some(elements) = groups
                .checked_mul(channels)
                .and_then(|n| n.checked_mul(width))
                .and_then(|n| usize::try_from(n).ok())
            else {
                return Ok(true);
            };
            if !sigmoid.attributes.is_empty()
                || !reshape.attributes.is_empty()
                || !graph.is_constant_initializer(r2_shape)
                || [data, output, gate, view].into_iter().any(|value| {
                    graph.value(value).dtype() != DataType::Float32
                        || logical_shape(graph, value)
                            .ok()
                            .and_then(|shape| nxrt_ir::checked_numel(&shape))
                            != Some(elements)
                })
                || logical_shape(graph, data).ok() != logical_shape(graph, output).ok()
                || logical_shape(graph, gate).ok() != logical_shape(graph, output).ok()
            {
                return Ok(true);
            }
            let mut skipped = vec![transpose_id, reshape_id, sigmoid_id];
            if matches!(layout, HeadView::Flat) {
                skipped.push(capture_node(&matched, "flat")?);
            }
            let op = fixed::PermutedGate {
                source,
                data,
                output,
                target: r2_shape,
                flat: match layout {
                    HeadView::Flat => Some(capture_value(&matched, "r1_shape")?),
                    HeadView::Grouped => None,
                },
            };
            if op.geometry(graph).is_none() {
                return Ok(true);
            }
            found = Some((op, skipped));
            Ok(false)
        });
        if found.is_some() {
            return found;
        }
    }
    None
}

pub(super) struct RouterProjection {
    pub(super) scores: ValueId,
    pub(super) weights: ValueId,
    pub(super) indices: ValueId,
    pub(super) channels: usize,
    pub(super) k: usize,
    pub(super) floor: f32,
    pub(super) skipped: [NodeId; 4],
}

pub(super) fn router_projection(
    graph: &Graph,
    matched: &nxrt_ir::pattern::Match<'_>,
) -> Option<(NodeId, RouterProjection)> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let opset_ok = |node: &Node, version| {
        node.is_default_domain() && graph.effective_opset(node).is_some_and(|v| v >= version)
    };
    let softmax = graph.node(capture_node(matched, "soft").ok()?);
    let top = graph.node(capture_node(matched, "selected").ok()?);
    let reduction = graph.node(capture_node(matched, "sum").ok()?);
    let clip = graph.node(capture_node(matched, "clamped").ok()?);
    let divide = graph.node(capture_node(matched, "weights").ok()?);
    let scores = capture_value(matched, "scores").ok()?;
    let soft = capture_value(matched, "soft").ok()?;
    let selected = capture_value(matched, "selected").ok()?;
    let indices = capture_value(matched, "indices").ok()?;
    let sum = capture_value(matched, "sum").ok()?;
    let clamped = capture_value(matched, "clamped").ok()?;
    let minimum = capture_value(matched, "minimum").ok()?;
    let weights = capture_value(matched, "weights").ok()?;

    let [rows, channels] = *logical_shape(graph, scores).ok()?.as_slice() else {
        return None;
    };
    let [k] = *constant_i64(graph, top, 1).ok()?.as_slice() else {
        return None;
    };
    let k = usize::try_from(k).ok()?;
    if !opset_ok(top, 11)
        || !opset_ok(softmax, 13)
        || !opset_ok(reduction, 13)
        || !opset_ok(clip, 11)
        || !opset_ok(divide, 7)
        || rows == 0
        || !(128..=1024).contains(&channels)
        || !channels.is_multiple_of(128)
        || !(4..=16).contains(&k)
        || !k.is_multiple_of(4)
        || !top
            .attributes
            .iter()
            .all(|(key, value)| match key.as_str() {
                "axis" => matches!(value.as_int(), Some(-1 | 1)),
                "largest" | "sorted" => value.as_int() == Some(1),
                _ => false,
            })
        || !softmax
            .attributes
            .iter()
            .all(|(key, value)| key == "axis" && matches!(value.as_int(), Some(-1 | 1)))
        || !reduction
            .attributes
            .iter()
            .all(|(key, val)| key == "keepdims" && val.as_int() == Some(1))
        || !matches!(
            constant_i64(graph, reduction, 1).ok()?.as_slice(),
            [-1] | [1]
        )
        || !clip.attributes.is_empty()
        || !divide.attributes.is_empty()
        || graph.value(indices).dtype() != DataType::Int64
        || !graph.is_constant_initializer(minimum)
    {
        return None;
    }
    let WeightRef::Inline(floor) = graph.initializers().get(&minimum)? else {
        return None;
    };
    if floor.dtype != DataType::Float32 {
        return None;
    }
    let [floor] = *nxrt_ir::read_vec_le::<f32>(&floor.data).ok()?.as_slice() else {
        return None;
    };
    if !floor.is_finite()
        || floor <= 0.0
        || [scores, soft, selected, sum, clamped, weights]
            .into_iter()
            .any(|v| graph.value(v).dtype() != DataType::Float32)
        || logical_shape(graph, soft).ok()? != [rows, channels]
        || logical_shape(graph, selected).ok()? != [rows, k]
        || logical_shape(graph, sum).ok()? != [rows, 1]
        || logical_shape(graph, clamped).ok()? != [rows, 1]
        || logical_shape(graph, indices).ok()? != [rows, k]
        || logical_shape(graph, weights).ok()? != [rows, k]
    {
        return None;
    }
    Some((
        top.id(),
        RouterProjection {
            scores,
            weights,
            indices,
            channels,
            k,
            floor,
            skipped: [softmax.id(), reduction.id(), clip.id(), divide.id()],
        },
    ))
}

#[derive(Clone, Copy)]
enum HeadView {
    Flat,
    Grouped,
}

pub(super) fn packed_head_view(graph: &Graph, input: ValueId) -> Option<(ValueId, [i32; 3])> {
    head_view(graph, input, HeadView::Flat, 1)
}

/// A grouped gate keeps each token's head permutation independent.
pub(super) fn grouped_gate_view(
    graph: &Graph,
    gate: ValueId,
) -> Option<(ValueId, [i32; 3], [NodeId; 2])> {
    let [1, rows, _, _] = *logical_shape(graph, gate).ok()?.as_slice() else {
        return None;
    };
    if rows <= 1 {
        return None;
    }
    let (source, geometry) = head_view(graph, gate, HeadView::Grouped, rows)?;
    let reshape = graph.value(gate).producer()?;
    let transposed = graph.node(reshape).inputs()[0]?;
    let transpose = graph.value(transposed).producer()?;
    if [gate, transposed]
        .iter()
        .any(|id| graph.outputs().contains(id) || graph.uses(*id).len() != 1)
    {
        return None;
    }
    Some((source, geometry, [transpose, reshape]))
}

pub(super) fn row_head_view(
    graph: &Graph,
    input: ValueId,
    rows: usize,
) -> Option<(ValueId, [i32; 3])> {
    head_view(graph, input, HeadView::Flat, rows)
}

fn head_view(
    graph: &Graph,
    input: ValueId,
    layout: HeadView,
    rows: usize,
) -> Option<(ValueId, [i32; 3])> {
    let producer = |value| {
        graph
            .value(value)
            .producer()
            .and_then(|id| graph.try_node(id))
    };
    let reshape = producer(input)?;
    let [Some(permuted), Some(_)] = reshape.inputs() else {
        return None;
    };
    if !reshape.is_default_domain()
        || reshape.op_type != "Reshape"
        || !reshape.overload.is_empty()
        || reshape.has_runtime_artifact()
        || !reshape.attributes.is_empty()
    {
        return None;
    }
    let permute = producer(*permuted)?;
    let [Some(source)] = permute.inputs() else {
        return None;
    };
    if !permute.is_default_domain()
        || permute.op_type != "Transpose"
        || !permute.overload.is_empty()
        || permute.has_runtime_artifact()
        || permute.attributes.len() != 1
        || permute.attr("perm").and_then(|attr| attr.as_ints()) != Some(&[0, 1, 3, 2, 4])
        || [input, *permuted, *source]
            .iter()
            .any(|&id| graph.value(id).dtype() != DataType::Float32)
    {
        return None;
    }
    let source_shape = logical_shape(graph, *source).ok()?;
    let [1, tokens, groups, channels, width] = source_shape.as_slice() else {
        return None;
    };
    let heads = groups.checked_mul(*channels)?;
    let permuted_shape = [1, rows, *channels, *groups, *width];
    if *tokens != rows
        || rows == 0
        || *groups < 2
        || *channels < 2
        || !width.is_multiple_of(4)
        || logical_shape(graph, *permuted).ok()? != permuted_shape
    {
        return None;
    }
    let target = constant_i64(graph, reshape, 1).ok()?;
    let actual = logical_shape(graph, input).ok()?;
    let expected = match layout {
        HeadView::Flat => vec![1, rows, heads.checked_mul(*width)?],
        HeadView::Grouped => vec![1, rows, heads, *width],
    };
    if actual != expected
        || nxrt_ir::shape_transform::reshape(&permuted_shape, &target, false).ok()? != expected
    {
        return None;
    }
    Some((
        *source,
        [
            i32::try_from(*groups).ok()?,
            i32::try_from(*channels).ok()?,
            i32::try_from(*width).ok()?,
        ],
    ))
}
