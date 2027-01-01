use super::*;
#[derive(Default)]
pub(super) struct Candidates {
    pub(super) paired_recurrent_l2: HashMap<NodeId, [(ValueId, u32, ValueId); 2]>,
    pub(super) fused_la_gated_rms: HashMap<NodeId, GatedRms>,
    pub(super) fused_conv_la: HashMap<NodeId, FusedConvLa>,
    pub(super) la_valid_tokens: HashMap<NodeId, (ValueId, ValueId, ValueId)>,
    pub(super) fused_recurrent_gates: HashMap<NodeId, FusedRecurrentGatePlan>,
    pub(super) channel_convs: HashMap<NodeId, Node>,
    pub(super) conv_norm_pairs: HashSet<[ValueId; 2]>,
    pub(super) token_major_convs: HashMap<NodeId, TokenMajorConv>,
}

impl Discovery<'_> {
    pub(super) fn linear_attention(
        &mut self,
        device_info: &ffi::NxrtDriftDeviceInfo,
        #[cfg(feature = "fusion-ablation")] api: &Api,
    ) -> Result<()> {
        let graph = self.layout.graph;
        let order_pos = self.layout.selection.schedule();
        // Fuse GDN `LinearAttention` single-step tiled readout with its immediately
        // following `GatedRms` (`RMSNorm(out) * sigmoid(Z)`) into one 512-thread WG
        // (keeping TILED_KEY_PARTS=16, key_tiles=8 = 32 float regs/thread).
        if crate::drift::builder::supports_x(device_info, 512) {
            let mut matched_gn = Vec::new();
            for (&gn_id, fusion) in &self.gate.gated_norms {
                // Unwrap optional private Reshape between LinearAttention output and RMSNorm input.
                let (la_out, private_reshape) = if let Some(pid) =
                    graph.value(fusion.input).producer()
                    && !self.layout.skipped_views.contains(&pid)
                    && !graph.outputs().contains(&fusion.input)
                    && graph.uses(fusion.input).as_slice() == [(fusion.norm, 0)]
                    && graph.node(pid).is_default_domain()
                    && graph.node(pid).op_type == "Reshape"
                    && graph.node(pid).overload.is_empty()
                    && !graph.node(pid).has_runtime_artifact()
                    && let [Some(src), Some(sh)] = graph.node(pid).inputs()
                    && graph.is_constant_initializer(*sh)
                {
                    (*src, Some(pid))
                } else {
                    (fusion.input, None)
                };
                let expected_use = match private_reshape {
                    Some(rid) => (rid, 0u32),
                    None => (fusion.norm, 0u32),
                };
                if graph.outputs().contains(&la_out)
                    || graph.uses(la_out).as_slice() != [expected_use]
                {
                    continue;
                }
                let Some(la_id) = graph.value(la_out).producer() else {
                    continue;
                };
                let Some(&la_pos) = order_pos.get(&la_id) else {
                    continue;
                };
                if self.layout.skipped_views.contains(&la_id)
                    || self.sequence.fused_la_gated_rms.contains_key(&la_id)
                {
                    continue;
                }
                let la = graph.node(la_id);
                let la_opset = graph.effective_opset(la).unwrap_or(0);
                if !crate::linear_attention::matches(la, la_opset) {
                    continue;
                }
                if la.outputs().first().copied().flatten() != Some(la_out) {
                    continue;
                }
                let ready = |vid: ValueId| match graph.value(vid).producer() {
                    None => true,
                    Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < la_pos),
                };
                if !ready(fusion.scale) || !ready(fusion.gate) {
                    continue;
                }
                // Check single-step decode geometry compatible with 256-thread tiled shader.
                let Ok(gn_shape) = logical_shape(graph, fusion.input) else {
                    continue;
                };
                let Some(&value_width) = gn_shape.last() else {
                    continue;
                };
                let Ok(v_shape) = logical_shape(graph, la.inputs()[2].unwrap()) else {
                    continue;
                };
                let Ok(k_shape) = logical_shape(graph, la.inputs()[1].unwrap()) else {
                    continue;
                };
                let Ok(q_shape) = logical_shape(graph, la.inputs()[0].unwrap()) else {
                    continue;
                };
                let ([1, 1, _], [1, 1, _], [1, 1, _]) =
                    (q_shape.as_slice(), k_shape.as_slice(), v_shape.as_slice())
                else {
                    continue;
                };
                let Ok(la_spec) = crate::linear_attention::Spec::parse(la, la_opset) else {
                    continue;
                };
                let _ = la_spec;
                let Ok(in_t) = tensor(graph, fusion.input) else {
                    continue;
                };
                let [1, 1, heads, width] = in_t.shape() else {
                    continue;
                };
                if width as usize != value_width
                    || value_width == 0
                    || !value_width.is_multiple_of(4)
                    || value_width > 128
                    || heads <= 0
                    || la.inputs().get(3).and_then(|s| *s).is_none()
                    || la.outputs().get(1).and_then(|s| *s).is_none()
                    || la.outputs().len() > 2
                {
                    continue;
                }
                let Ok(past_shape) = logical_shape(graph, la.inputs()[3].unwrap()) else {
                    continue;
                };
                let [1, sh, dk, dv] = *past_shape.as_slice() else {
                    continue;
                };
                let q_heads = if dk > 0 && q_shape[2].is_multiple_of(dk) {
                    q_shape[2] / dk
                } else {
                    0
                };
                if sh != heads as usize
                    || dv != value_width
                    || dv < 32
                    || dk < 64
                    || !dk.is_multiple_of(8)
                    || dk / 8 > 16
                    || q_heads == 0
                    || !sh.is_multiple_of(q_heads)
                {
                    continue;
                }
                matched_gn.push((gn_id, la_id, private_reshape));
            }
            for (gn_id, la_id, private_reshape) in matched_gn {
                if !upgrade!(
                    DriftLaGatedRms,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    la_id,
                    private_reshape.into_iter().chain([gn_id]),
                    [self.gate.gated_norms[&gn_id].output]
                ) {
                    continue;
                }
                if let Some(fusion) = self.gate.gated_norms.remove(&gn_id) {
                    self.sequence.fused_la_gated_rms.insert(la_id, fusion);
                }
            }
        }
        // Fuse single-step CausalConvWithState + SiLU + Q/K L2 norm directly into
        // single-step tiled LinearAttention + GatedRms (-30 dispatches on Qwen4).
        if device_info.max_buffer_arguments >= 13 {
            let mut matched_conv_la = Vec::new();
            for &la_id in self.sequence.fused_la_gated_rms.keys() {
                let Some(&la_pos) = order_pos.get(&la_id) else {
                    continue;
                };
                let la = graph.node(la_id);
                let Some(&[(q_in, q_eps, q_out), (k_in, k_eps, k_out)]) =
                    self.sequence.paired_recurrent_l2.get(&la_id)
                else {
                    continue;
                };
                if !self.sequence.conv_norm_pairs.contains(&[q_in, k_in]) {
                    continue;
                }
                if la.inputs().first().copied().flatten() != Some(q_out)
                    || la.inputs().get(1).copied().flatten() != Some(k_out)
                {
                    continue;
                }
                let Some(la_v_in) = la.inputs().get(2).copied().flatten() else {
                    continue;
                };
                // Trace q_in back: q_reshape <- slice0 <- transpose <- conv_out <- conv_id
                let Some(q_reshape_id) = graph.value(q_in).producer() else {
                    continue;
                };
                let q_reshape = graph.node(q_reshape_id);
                let Some(q_slice_out) = q_reshape.inputs().first().copied().flatten() else {
                    continue;
                };
                let Some(q_slice_id) = graph.value(q_slice_out).producer() else {
                    continue;
                };
                let Some(tp_out) = graph.node(q_slice_id).inputs().first().copied().flatten()
                else {
                    continue;
                };
                let Some(tp_id) = graph.value(tp_out).producer() else {
                    continue;
                };
                let Some(conv_out) = graph.node(tp_id).inputs().first().copied().flatten() else {
                    continue;
                };
                let Some(conv_id) = graph.value(conv_out).producer() else {
                    continue;
                };
                if self.layout.skipped_views.contains(&conv_id) {
                    continue;
                }
                let conv_node = graph.node(conv_id);
                let conv_opset = graph.effective_opset(conv_node).unwrap_or(0);
                if !crate::causal_conv::matches(conv_node, conv_opset)
                    || !conv_node.overload.is_empty()
                    || conv_node.has_runtime_artifact()
                    || conv_node
                        .input_values()
                        .chain(conv_node.output_values())
                        .any(|vid| graph.value(vid).dtype() != DataType::Float32)
                {
                    continue;
                }
                let Ok(conv_spec) = crate::causal_conv::Spec::parse(conv_node, conv_opset) else {
                    continue;
                };
                if !conv_spec.silu || !conv_spec.present {
                    continue;
                }
                let [Some(conv_x), Some(conv_w), None, Some(conv_past)] = conv_node.inputs() else {
                    continue;
                };
                let [Some(conv_y), Some(conv_present)] = conv_node.outputs() else {
                    continue;
                };
                if *conv_y != conv_out {
                    continue;
                }
                let (Ok(sx), Ok(sw), Ok(sp)) = (
                    logical_shape(graph, *conv_x),
                    logical_shape(graph, *conv_w),
                    logical_shape(graph, *conv_past),
                ) else {
                    continue;
                };
                let Ok([batch, channels, length, taps, history, dilation]) =
                    conv_spec.geometry(&sx, &sw, None, Some(&sp))
                else {
                    continue;
                };
                if batch != 1 || length != 1 || taps != 4 || history != 3 || dilation != 1 {
                    continue;
                }
                let Some((tp_check, [(s0, v0, w0), (s1, v1, w1), (s2, v2, w2)])) =
                    conv_channel_parts(graph, conv_out)
                else {
                    continue;
                };
                if tp_check != tp_id || s0 != q_slice_id || v0 != q_slice_out {
                    continue;
                }
                let Some((qr_id, qr_out, [qh, qw])) = conv_part_reshape(graph, v0, w0) else {
                    continue;
                };
                let Some((kr_id, kr_out, [kh, kw])) = conv_part_reshape(graph, v1, w1) else {
                    continue;
                };
                let head_dim = crate::causal_conv::NORMALIZATION_HEAD_WIDTH;
                if qr_id != q_reshape_id
                    || qr_out != q_in
                    || kr_out != k_in
                    || qw != head_dim
                    || kw != head_dim
                {
                    continue;
                }
                // Verify LA geometry matches head_dim=128 and total channels.
                let Ok(la_past_shape) = logical_shape(graph, la.inputs()[3].unwrap()) else {
                    continue;
                };
                let [1, sh, dk, dv] = *la_past_shape.as_slice() else {
                    continue;
                };
                if dk != head_dim as usize
                    || dv != head_dim as usize
                    || qh * head_dim != w0
                    || kh * head_dim != w1
                    || (sh as i32) * head_dim != w2
                    || (w0 + w1 + w2) as usize != channels
                {
                    continue;
                }
                // Match V path: either direct `la_v_in == v2` or `packed_head_view`
                // (`v2 -> [optional Reshape] -> Transpose([0,1,3,2,4]) -> Reshape -> la_v_in`).
                let mut extra_skip = vec![conv_id, tp_id, s0, s1, s2, qr_id, kr_id];
                let value_view = if la_v_in == v2 {
                    if graph.outputs().contains(&v2) || graph.uses(v2).as_slice() != [(la_id, 2)] {
                        continue;
                    }
                    None
                } else if let Some((v_src, [vg, vc, vw])) = packed_head_view(graph, la_v_in)
                    && vw == head_dim
                    && vg * vc == sh as i32
                    && !graph.outputs().contains(&la_v_in)
                    && graph.uses(la_v_in).as_slice() == [(la_id, 2)]
                {
                    let la_opset = graph.effective_opset(la).unwrap_or(0);
                    if !crate::linear_attention::Spec::parse(la, la_opset)
                        .is_ok_and(|spec| spec.admits_value_head_view(vg, vc))
                    {
                        continue;
                    }
                    let v_out_reshape = graph.value(la_v_in).producer().unwrap();
                    let v_perm_val = graph.node(v_out_reshape).inputs()[0].unwrap();
                    let v_perm_node = graph.value(v_perm_val).producer().unwrap();
                    if graph.outputs().contains(&v_perm_val)
                        || graph.uses(v_perm_val).as_slice() != [(v_out_reshape, 0)]
                    {
                        continue;
                    }
                    extra_skip.push(v_out_reshape);
                    extra_skip.push(v_perm_node);
                    if v_src == v2 {
                        if graph.outputs().contains(&v2)
                            || graph.uses(v2).as_slice() != [(v_perm_node, 0)]
                        {
                            continue;
                        }
                    } else if let Some(v_in_reshape) = graph.value(v_src).producer()
                        && graph.node(v_in_reshape).is_default_domain()
                        && graph.node(v_in_reshape).op_type == "Reshape"
                        && graph.node(v_in_reshape).inputs().first().copied().flatten() == Some(v2)
                        && !graph.outputs().contains(&v_src)
                        && graph.uses(v_src).as_slice() == [(v_perm_node, 0)]
                        && !graph.outputs().contains(&v2)
                        && graph.uses(v2).as_slice() == [(v_in_reshape, 0)]
                    {
                        extra_skip.push(v_in_reshape);
                    } else {
                        continue;
                    }
                    Some(([vg, vc, vw], true))
                } else {
                    continue;
                };
                // Ensure conv_present is not consumed before la_pos and all conv inputs are ready before la_pos.
                let ready = |vid: ValueId| match graph.value(vid).producer() {
                    None => true,
                    Some(pid) => order_pos.get(&pid).is_some_and(|&p| p < la_pos),
                };
                if !ready(*conv_x) || !ready(*conv_w) || !ready(*conv_past) {
                    continue;
                }
                if graph
                    .uses(*conv_present)
                    .iter()
                    .any(|&(consumer, _)| order_pos.get(&consumer).is_some_and(|&p| p <= la_pos))
                {
                    continue;
                }
                // Single-token [1, C, 1] can come from a private prefix of
                // a wider packed projection. The shader reads only Q/K/V.
                let mut source = *conv_x;
                if let Some(view) = graph.value(source).producer()
                    && let Some(prefix) = graph.node(view).inputs().first().copied().flatten()
                    && let Some(slice) = graph.value(prefix).producer()
                    && let Some((conv, transpose, parent)) =
                        conv_input_prefix(graph, graph.node(slice))
                    && (conv, transpose) == (conv_id, view)
                    && !self.layout.skipped_views.contains(&slice)
                    && !self.layout.skipped_views.contains(&view)
                {
                    extra_skip.extend([slice, view]);
                    source = parent;
                }
                matched_conv_la.push((
                    la_id,
                    FusedConvLa {
                        conv_x: source,
                        conv_w: *conv_w,
                        conv_past: *conv_past,
                        conv_present: *conv_present,
                        channels: channels as i32,
                        q_eps_bits: q_eps,
                        k_eps_bits: k_eps,
                        value_view,
                    },
                    extra_skip,
                ));
            }
            for (la_id, fusion, skips) in matched_conv_la {
                if !upgrade!(
                    DriftConvLa,
                    api,
                    self.layout.selection,
                    self.layout.skipped_views,
                    la_id,
                    skips,
                    [fusion.conv_present]
                ) {
                    continue;
                }

                self.sequence.fused_conv_la.insert(la_id, fusion);
            }
        }

        Ok(())
    }
}
