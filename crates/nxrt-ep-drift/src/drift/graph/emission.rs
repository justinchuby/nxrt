//! Consume the validated schedule in topological order. Keep port-dependent
//! upgrades local to the dispatch that can prove their physical layout.
use super::*;
pub(super) struct Program {
    pub(super) builder: Builder,
    pub(super) outputs: Vec<Value>,
    pub(super) index_status: GraphIndexStatus,
    pub(super) bindings: Vec<InputBinding>,
    pub(super) row_bindings: Vec<RowBinding>,
    pub(super) resident_initializers: usize,
}
use std::collections::HashSet;

/// Transient values exist only while emitting the plan. A handler returns
/// true when it has consumed the current step, including a reserved view.
#[derive(Default)]
struct Scratch<'g> {
    gate_transposes: HashMap<ValueId, [i32; 2]>,
    failed: Vec<Value>,
    broadcast_indices: HashMap<ValueId, ValueId>,
    checked_scatter_indices: HashSet<(ValueId, usize, Vec<usize>, Vec<usize>)>,
    checked_tensor_scatter_indices: BTreeSet<(ValueId, crate::scatter::TensorScatterBounds)>,
    projection_views: HashMap<ValueId, (Value, [i32; 3])>,
    recurrent_value_views: HashMap<ValueId, ([i32; 3], bool)>,
    shared_mask_bounds: HashMap<ValueId, Value>,
    conv_prefixes: HashMap<NodeId, Value>,
    topk_index_limits: HashMap<ValueId, usize>,
    visibility_bounds: HashMap<ValueId, Value>,
    rotary_views: BTreeSet<ValueId>,
    deferred_resizes: HashMap<NodeId, (&'g Node, Value)>,
}
struct Emitter<'g, 'env> {
    plan: plan::LoweringPlan<'g>,
    inputs: bindings::Inputs,
    builder: Builder,
    scratch: Scratch<'g>,
    device_info: &'env ffi::NxrtDriftDeviceInfo,
    chunk_limit: usize,
    #[cfg(feature = "fusion-ablation")]
    api: &'env Api,
}
pub(super) fn lower(
    plan: plan::LoweringPlan<'_>,
    inputs: bindings::Inputs,
    builder: Builder,
    device_info: &ffi::NxrtDriftDeviceInfo,
    chunk_limit: usize,
    #[cfg(feature = "fusion-ablation")] api: &Api,
) -> Result<Program> {
    let mut emitter = Emitter {
        plan,
        inputs,
        builder,
        scratch: Scratch::default(),
        device_info,
        chunk_limit,
        #[cfg(feature = "fusion-ablation")]
        api,
    };
    for id in std::mem::take(&mut emitter.plan.order) {
        if emitter.projections(id)?
            || emitter.packed_and_state(id)?
            || emitter.gates_and_views(id)?
            || emitter.sequence(id)?
            || emitter.attention(id)?
            || emitter.layout(id)?
        {
            continue;
        }
        emitter.operator(id)?;
    }
    emitter.finish()
}
impl Emitter<'_, '_> {
    fn projections(&mut self, id: NodeId) -> Result<bool> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if self.plan.affine.skip.contains(&id) {
            return Ok(true);
        }

        if let Some(&plan) = self.plan.affine.embeddings.get(&id) {
            let (value, status) = affine_projection::emit_embedding(
                graph,
                node,
                plan,
                &mut self.builder,
                &mut self.inputs.values,
            )?;
            self.scratch.failed.push(status);
            self.inputs.values.insert(plan.output, value);
            return Ok(true);
        }
        if let Some(&plan) = self.plan.affine.products.get(&id) {
            let value = affine_projection::emit(
                graph,
                node,
                plan,
                &mut self.builder,
                &mut self.inputs.values,
                self.plan.subgroup,
            )?;
            self.inputs.values.insert(plan.output, value);
            return Ok(true);
        }
        if self.plan.fused_visibility_bound
            && !self.plan.skipped_views.contains(&id)
            && is_drift_op(node, crate::drift::visibility::OP)
            && let ([Some(source)], [Some(output)]) = (node.inputs(), node.outputs())
            && graph.value(*source).dtype() == DataType::Int64
            && graph.value(*output).dtype() == DataType::Bool
            && let [1, 1, width] = logical_shape(graph, *output)?.as_slice()
            && (1025..=1_048_576).contains(width)
            && width.is_multiple_of(4)
            && graph.consumers(*output).into_iter().any(|id| {
                let view = graph.node(id);
                view.is_default_domain()
                    && view.op_type == "Unsqueeze"
                    && view.output_values().any(|mask| {
                        graph.uses(mask).iter().any(|&(consumer, slot)| {
                            slot == 3
                                && crate::attention::AttentionSpec::parse(
                                    graph.node(consumer),
                                    graph.effective_opset(graph.node(consumer)).unwrap_or(0),
                                )
                                .is_some()
                        })
                    })
            })
            && dispatch!(DriftVisibilityBound, api)
        {
            let source = bind_value(graph, &mut self.builder, &mut self.inputs.values, *source)?;
            let (mask, limit) = crate::drift::visibility::emit_mask(
                &mut self.builder,
                &source,
                tensor(graph, *output)?,
                true,
            )?;
            self.inputs.values.insert(*output, mask);
            self.scratch
                .visibility_bounds
                .insert(*output, limit.expect("visibility emits one limit"));
            return Ok(true);
        }
        let wb_gate_fusion = self.plan.fused_writeback_gates.remove(&id);
        let wb_rms_fusion = self.plan.fused_wb_rms.remove(&id);
        let wb_combined = self.plan.wb_combined_block.remove(&id);
        if wb_gate_fusion.is_some() || wb_rms_fusion.is_some() || wb_combined.is_some() {
            let output = node
                .outputs()
                .first()
                .copied()
                .flatten()
                .ok_or_else(|| unsupported(node, "stream writeback missing output"))?;
            let order = node
                .attr("order")
                .and_then(|value| value.as_int())
                .ok_or_else(|| {
                    unsupported(node, "stream writeback requires the original operand order")
                })?;
            let expected = tensor(graph, output)?;
            let original = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                node.inputs()[0].expect("stream writeback original"),
            )?;
            let (block, second_block) = if let Some(combined_id) = wb_combined {
                (
                    bind_value(
                        graph,
                        &mut self.builder,
                        &mut self.inputs.values,
                        combined_id,
                    )?,
                    None,
                )
            } else {
                let block = bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    node.inputs()[1].expect("stream writeback block"),
                )?;
                let second_block = node
                    .inputs()
                    .get(3)
                    .copied()
                    .flatten()
                    .map(|id| bind_value(graph, &mut self.builder, &mut self.inputs.values, id))
                    .transpose()?;
                (block, second_block)
            };
            let (gates, gate_slice_opt) = match wb_gate_fusion {
                Some((gate_src, gate_slice, divisor_bits, multiplier_bits)) => (
                    bind_value(graph, &mut self.builder, &mut self.inputs.values, gate_src)?,
                    Some((gate_slice, divisor_bits, multiplier_bits)),
                ),
                None => (
                    bind_value(
                        graph,
                        &mut self.builder,
                        &mut self.inputs.values,
                        node.inputs()[2].expect("stream writeback gates"),
                    )?,
                    None,
                ),
            };
            if let Some(rms) = wb_rms_fusion {
                let norm_node = graph.node(rms.norm);
                let rank = logical_shape(graph, norm_node.inputs()[0].unwrap())?.len();
                let spec = crate::layer_normalization::Spec::rms(
                    norm_node,
                    graph.effective_opset(norm_node).unwrap_or(0),
                    rank,
                )
                .expect("matched grouped RMSNormalization");
                let scale =
                    bind_value(graph, &mut self.builder, &mut self.inputs.values, rms.scale)?;
                let norm_expected = tensor(graph, rms.output)?;
                let (raw_val, rms_val) = crate::drift::stream_writeback::emit_with_grouped_rms(
                    &mut self.builder,
                    &original,
                    &block,
                    &gates,
                    second_block.as_ref(),
                    &scale,
                    expected,
                    norm_expected,
                    order,
                    gate_slice_opt,
                    rms.streams,
                    rms.width,
                    spec.epsilon_value(),
                )?;
                self.inputs.values.insert(output, raw_val);
                self.inputs.values.insert(rms.output, rms_val);
            } else {
                let result = crate::drift::stream_writeback::emit(
                    &mut self.builder,
                    &original,
                    &block,
                    &gates,
                    second_block.as_ref(),
                    expected,
                    order,
                    gate_slice_opt,
                )?;
                self.inputs.values.insert(output, result);
            }
            return Ok(true);
        }
        if let Some(tail) = self.plan.stream_tails.remove(&id) {
            let x = bind_value(graph, &mut self.builder, &mut self.inputs.values, tail.x)?;
            let weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                tail.weights,
            )?;
            let residual = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                tail.residual,
            )?;
            let output = tensor(graph, tail.output)?;
            let value = tail
                .emit(&mut self.builder, &x, &weights, &residual, output)
                .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(tail.output, value);
            return Ok(true);
        }
        if let Some((la, lb)) = self.plan.rotary_rms_pairs.remove(&id) {
            let in_a = bind_value(graph, &mut self.builder, &mut self.inputs.values, la.input)?;
            let in_b = bind_value(graph, &mut self.builder, &mut self.inputs.values, lb.input)?;
            let sc_a = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                la.rms.as_ref().unwrap().scale,
            )?;
            let sc_b = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                lb.rms.as_ref().unwrap().scale,
            )?;
            let cos = bind_value(graph, &mut self.builder, &mut self.inputs.values, la.cos)?;
            let sin = bind_value(graph, &mut self.builder, &mut self.inputs.values, la.sin)?;
            let out_a = tensor(graph, la.output)?;
            let out_b = tensor(graph, lb.output)?;
            let (va, vb) = crate::drift::rotary_layout::emit_pair(
                &mut self.builder,
                &la,
                &lb,
                &in_a,
                &in_b,
                &sc_a,
                &sc_b,
                &cos,
                &sin,
                out_a,
                out_b,
                self.plan.subgroup,
            )
            .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(la.output, va);
            self.inputs.values.insert(lb.output, vb);
            return Ok(true);
        }
        if let Some((sg, kv, q_proj_id)) = self.plan.q8_qkv_gates.remove(&id) {
            let input_shape = logical_shape(graph, sg.activation)?;
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                sg.activation,
            )?;
            let w_q = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                sg.weights,
            )?;
            let w_k = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                kv.weights_a,
            )?;
            let w_v = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                kv.weights_b,
            )?;
            let out_q_shape = tensor(graph, sg.out0)?.shape();
            let out_g_shape = tensor(graph, sg.out1)?.shape();
            let out_k_shape = tensor(graph, kv.out_a)?.shape();
            let out_v_shape = tensor(graph, kv.out_b)?.shape();
            let ([a, b], biases) = bind_packed_bias(
                |add, result, skipped| {
                    self.plan.selection.upgrade(
                        selection::Candidate::new(id, [add]).publish([result]),
                        skipped,
                        || dispatch!(DriftPackedBias, api),
                    )
                },
                graph,
                &self.plan.matcher,
                &mut self.builder,
                &mut self.plan.skipped_views,
                &mut self.inputs.values,
                [kv.out_a, kv.out_b],
            )?;
            let (vq, vg, vk, vv) = crate::packed_matmul::emit_graph_q8_qkv_gate(
                &mut self.builder,
                graph.node(q_proj_id),
                graph.node(kv.proj_a),
                graph.node(kv.proj_b),
                &activation,
                &w_q,
                &w_k,
                &w_v,
                &input_shape,
                sg.groups,
                sg.half_width,
                out_q_shape,
                out_g_shape,
                out_k_shape,
                out_v_shape,
                sg.out1_flat,
                sg.apply_sigmoid,
                biases.each_ref().map(Option::as_ref),
            )?;
            self.inputs.values.insert(sg.out0, vq);
            self.inputs.values.insert(sg.out1, vg);
            self.inputs.values.insert(a, vk);
            self.inputs.values.insert(b, vv);
            return Ok(true);
        }
        if let Some((pair, [wide, gate])) = self.plan.q8_swiglu_routers.remove(&id) {
            let input_shape = logical_shape(graph, pair.activation)?;
            let swiglu_out_shape = logical_shape(graph, pair.output)?;
            let router_out_shape = tensor(graph, wide.output)?.shape();
            let scalar_out_shape = tensor(graph, gate.output)?.shape();
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pair.activation,
            )?;
            let gate_weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pair.gate_weights,
            )?;
            let up_weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pair.up_weights,
            )?;
            let right_raw = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                wide.weights,
            )?;
            let flat_router_weights = self.plan.ordered_weight_layouts.contains_key(&wide.weights);
            let router_weights = if flat_router_weights {
                right_raw.storage_view()?
            } else {
                self.builder.reshape(&right_raw, wide.layout.shape())?
            };
            let scalar_raw = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                gate.weights,
            )?;
            let scalar_weights = self.builder.reshape(&scalar_raw, gate.layout.shape())?;
            let (v_sw, v_rt, v_sc) = crate::packed_matmul::emit_graph_q8_swiglu_router(
                &mut self.builder,
                graph.node(pair.gate_proj),
                graph.node(pair.up_proj),
                &activation,
                &gate_weights,
                &up_weights,
                &router_weights,
                &scalar_weights,
                flat_router_weights,
                matches!(gate.rhs, ProjectionRhs::Column),
                &input_shape,
                &swiglu_out_shape,
                router_out_shape,
                scalar_out_shape,
            )?;
            self.inputs.values.insert(pair.output, v_sw);
            self.inputs.values.insert(wide.output, v_rt);
            self.inputs.values.insert(gate.output, v_sc);
            return Ok(true);
        }
        if let Some(layout) = self.plan.rotary_layouts.remove(&id) {
            let input = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                layout.input,
            )?;
            let cos = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                layout.cos,
            )?;
            let sin = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                layout.sin,
            )?;
            let rms_scale = layout
                .rms
                .as_ref()
                .map(|r| bind_value(graph, &mut self.builder, &mut self.inputs.values, r.scale))
                .transpose()?;
            let output = tensor(graph, layout.output)?;
            let result = crate::drift::rotary_layout::emit(
                &mut self.builder,
                &layout,
                &input,
                &cos,
                &sin,
                rms_scale.as_ref(),
                output,
                self.plan.subgroup,
            )
            .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(layout.output, result);
            return Ok(true);
        }
        if let Some(router) = self.plan.routers.remove(&id) {
            let scores = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                router.scores,
            )?;
            let pair = crate::top_k::emit_router(
                &mut self.builder,
                &scores,
                router.channels,
                router.k,
                router.floor,
            )?;
            self.inputs.values.insert(router.weights, pair[0].clone());
            self.inputs.values.insert(router.indices, pair[1].clone());
            self.scratch
                .topk_index_limits
                .insert(router.indices, router.channels);
            return Ok(true);
        }
        if let Some(router) = self.plan.fused_router_grouped.remove(&id) {
            let [Some(output)] = node.outputs() else {
                return Err(unsupported(node, "expected one tensor output"));
            };
            let expected = match self.plan.flat_cache_layouts.get(output) {
                Some(wire) => *wire,
                None => tensor(graph, *output)?,
            };
            let ids = node.input_values().collect::<Vec<_>>();
            let shapes = ids
                .iter()
                .map(|&vid| logical_shape(graph, vid))
                .collect::<Result<Vec<_>>>()?;
            let facts = ids
                .iter()
                .zip(&shapes)
                .map(|(&vid, shape)| TensorMetadata::new(graph.value(vid).dtype(), shape, true))
                .collect::<Vec<_>>();
            let scores = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                router.scores,
            )?;
            let mut pg_inputs = Vec::with_capacity(ids.len());
            for (slot_idx, &vid) in ids.iter().enumerate() {
                if slot_idx == 2 || slot_idx == 5 {
                    pg_inputs.push(scores.clone());
                } else {
                    pg_inputs.push(
                        bind_value(graph, &mut self.builder, &mut self.inputs.values, vid)
                            .map_err(|error| unsupported(node, error))?,
                    );
                }
            }
            let shared_down_vals = self
                .plan
                .fused_grouped_shared_downs
                .remove(&id)
                .map(|(sh, sh_k)| {
                    Ok::<_, nxrt_ep_api::EpError>((
                        bind_value(
                            graph,
                            &mut self.builder,
                            &mut self.inputs.values,
                            sh.activation,
                        )?,
                        bind_value(
                            graph,
                            &mut self.builder,
                            &mut self.inputs.values,
                            sh.weights,
                        )?,
                        bind_value(
                            graph,
                            &mut self.builder,
                            &mut self.inputs.values,
                            sh.gate_scalar,
                        )?,
                        sh_k,
                    ))
                })
                .transpose()?;
            let shared_down = shared_down_vals.as_ref().map(|(sx, sw, sg, sh_k)| {
                crate::packed_grouped::FusedSharedDown {
                    x: sx,
                    weights: sw,
                    gate_scalar: sg,
                    k: *sh_k,
                }
            });
            let (value, status) = crate::packed_grouped::emit_graph(
                &mut self.builder,
                node,
                &pg_inputs,
                &facts,
                &logical_shape(graph, *output)?,
                expected,
                self.plan.subgroup,
                None,
                shared_down,
                Some(crate::packed_grouped::FusedRouter {
                    scores: &scores,
                    channels: router.channels,
                    k: router.k,
                    floor: router.floor,
                }),
            )
            .map_err(|error| unsupported(node, error))?;
            self.scratch.failed.extend(status);
            self.inputs.values.insert(*output, value);
            return Ok(true);
        }
        if let Some((source, data, output, [groups, channels, width], _)) =
            self.plan.permuted_gates.remove(&id)
        {
            let data = bind_value(graph, &mut self.builder, &mut self.inputs.values, data)?;
            let gate = bind_value(graph, &mut self.builder, &mut self.inputs.values, source)?
                .storage_view()?;
            let wire = tensor(graph, output)?;
            let heads = groups * channels;
            let internal = Tensor::new([1, 1, heads, width], Scalar::F32)?;
            let data = self.builder.reshape(&data, internal.shape())?;
            let (gate, gate_read) = match gate.shape() {
                [1, 1, 1, words] if heads.checked_mul(width) == Some(words) => (
                    gate,
                    "args.gate.Read(0, 0, source_head * args.output.Slices() + slice)",
                ),
                [1, h, w, c] if [h, w, c] == [groups, channels, width] => (
                    gate,
                    "args.gate.Read(source_head % CHANNELS, source_head / CHANNELS, slice)",
                ),
                _ => (
                    self.builder.reshape(&gate, internal.shape())?,
                    "args.gate.Read(source_head, 0, slice)",
                ),
            };
            let gate_read = gate_read.replace("CHANNELS", &channels.to_string());
            let code = format!(
                r#"
MAIN_FUNCTION($0) {{
  int head = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (head >= args.output.Width() || slice >= args.output.Slices()) return;
  int source_head = (head % {groups}) * {channels} + head / {groups};
  float4 gate = {gate_read};
  float4 activated = 1.0f / (1.0f + exp(-gate));
  float4 result = args.data.Read(head, 0, slice) * activated;
  args.output.Write(result, head, 0, slice);
}}
"#
            );
            // SAFETY: the permutation is a bijection over the validated head axes.
            let result = unsafe {
                self.builder.shader(
                    &code,
                    &[(c"data", &data), (c"gate", &gate)],
                    &[(c"output", internal)],
                    Some([heads as u32, 1, width as u32 / 4]),
                    None,
                )
            }?;
            self.inputs
                .values
                .insert(output, self.builder.reshape(&result[0], wire.shape())?);
            return Ok(true);
        }
        if let Some([wide, gate]) = self.plan.paired_matmuls.remove(&id) {
            let left = node.inputs()[0].expect("validated MatMul left input");
            let left = bind_value(graph, &mut self.builder, &mut self.inputs.values, left)?;
            let right = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                wide.weights,
            )?;
            let scalar = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                gate.weights,
            )?;
            let flat = self.plan.ordered_weight_layouts.contains_key(&wide.weights);
            let right = if flat {
                right.storage_view()?
            } else {
                self.builder.reshape(&right, wide.layout.shape())?
            };
            let scalar = self.builder.reshape(&scalar, gate.layout.shape())?;
            let output_wire = tensor(graph, wide.output)?;
            let gate_wire = tensor(graph, gate.output)?;
            let columns = output_wire.shape()[3] as u32;
            let source = crate::region::matmul_shader::projection_pair(
                columns,
                flat,
                matches!(gate.rhs, ProjectionRhs::Column),
            );
            // SAFETY: one disjoint subgroup writes each wide slice or the gate.
            let result = unsafe {
                self.builder.shader(
                    &source,
                    &[
                        (c"x", &left),
                        (c"router_weights", &right),
                        (c"scalar_weights", &scalar),
                    ],
                    &[(c"out_router", output_wire), (c"out_scalar", gate_wire)],
                    Some([32, output_wire.shape()[2] as u32, columns.div_ceil(4) + 1]),
                    Some([32, 1, 1]),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(wide.output, result[0].clone());
            self.inputs.values.insert(gate.output, result[1].clone());
            return Ok(true);
        }
        if let Some((pattern, sum, masked)) = self.plan.packed_rhs_matmuls.remove(&id) {
            let output = masked
                .as_ref()
                .map(|entry| entry.output)
                .or(sum)
                .or(pattern.relu.map(|(_, output)| output))
                .unwrap_or_else(|| {
                    node.output_values()
                        .next()
                        .expect("validated MatMul output")
                });
            let left = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pattern.left,
            )?;
            let right = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pattern.right,
            )?;
            let mask = masked
                .map(|entry| {
                    bind_value(
                        graph,
                        &mut self.builder,
                        &mut self.inputs.values,
                        entry.mask,
                    )
                    .map(|mask| (mask, entry.scale))
                })
                .transpose()?;
            let result = crate::drift::packed_rhs_matmul::emit(
                &mut self.builder,
                &left,
                &right,
                pattern.right_dtype,
                tensor(graph, output)?,
                pattern.relu.is_some(),
                sum.is_some(),
                mask.as_ref().map(|(mask, scale)| (mask, *scale)),
            )
            .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(output, result);
            return Ok(true);
        }
        if let Some(right) = self.plan.direct_matmuls.remove(&id) {
            let left = node.inputs()[0].expect("validated MatMul left input");
            let output = node.outputs()[0].expect("validated MatMul output");
            let left = bind_value(graph, &mut self.builder, &mut self.inputs.values, left)?;
            let right = bind_value(graph, &mut self.builder, &mut self.inputs.values, right)?;
            let target = tensor(graph, output)?;
            let columns = target.shape()[3] as u32;
            // SAFETY: each 32-lane group writes one disjoint output slice and
            // the shader bounds both inputs by their matching inner extent.
            let result = unsafe {
                self.builder.shader(
                    crate::region::matmul_shader::TRANSPOSED_RHS_ORDERED_TILES,
                    &[(c"left", &left), (c"right", &right)],
                    &[(c"output", target)],
                    Some([32, 1, columns.div_ceil(4)]),
                    Some([32, 1, 1]),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(output, result[0].clone());
            return Ok(true);
        }
        Ok(self.plan.skipped_views.contains(&id)
            || matches!(
                node.outputs(),
                [Some(output)]
                    if self.plan.packed_cache_casts.contains_key(output)
                        || self.plan.packed_update_casts.contains_key(output)
                        || self.plan.half_conv_casts.contains_key(output)
            ))
    }
    fn packed_and_state(&mut self, id: NodeId) -> Result<bool> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if let Some(plan) = self.plan.biased_projections.get(&id) {
            let value = plan.emit(graph, &mut self.builder, &mut self.inputs.values)?;
            self.inputs.values.insert(plan.output, value);
            return Ok(true);
        }
        if let Some(gate) = self.plan.split_gates.remove(&id) {
            let value = gate.emit(graph, &mut self.builder, &mut self.inputs.values)?;
            self.inputs.values.insert(gate.output, value);
            return Ok(true);
        }
        if let Some(pair) = self.plan.flat_pairs.remove(&id) {
            let x = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pair.activation,
            )?;
            let gate = bind_value(graph, &mut self.builder, &mut self.inputs.values, pair.gate)?
                .storage_view()?;
            let up = bind_value(graph, &mut self.builder, &mut self.inputs.values, pair.up)?
                .storage_view()?;
            let out = flat_swiglu::emit(
                &mut self.builder,
                &x,
                &gate,
                &up,
                tensor(graph, pair.output)?,
            )
            .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(pair.output, out);
            return Ok(true);
        }
        if crate::sample_logits::matches(node) {
            let [Some(logits_id), Some(params_id)] = node.inputs() else {
                return Err(unsupported(
                    node,
                    "SampleLogits expects logits and params inputs",
                ));
            };
            let [Some(out_id)] = node.outputs() else {
                return Err(unsupported(node, "SampleLogits expects one output"));
            };
            let logits_shape = logical_shape(graph, *logits_id)?;
            let vocab = nxrt_ir::sample_logits::single_row_vocab(&logits_shape)
                .ok_or_else(|| unsupported(node, "SampleLogits requires single-row logits"))?;
            let logits_v = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                *logits_id,
            )?;
            let params_v = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                *params_id,
            )?;
            let out_v = crate::sample_logits::emit_graph(
                &mut self.builder,
                &logits_v,
                &params_v,
                vocab,
                self.plan.subgroup,
            )?;
            self.inputs.values.insert(*out_id, out_v);
            return Ok(true);
        }
        if is_drift_op(node, crate::drift::stream_writeback::PROJECTION_SLICES_OP) {
            let [Some(input)] = node.inputs() else {
                return Err(unsupported(
                    node,
                    "paired stream projection expects one input",
                ));
            };
            let [Some(normalized), Some(gate)] = node.outputs() else {
                return Err(unsupported(
                    node,
                    "paired stream projection expects two outputs",
                ));
            };
            let input = bind_value(graph, &mut self.builder, &mut self.inputs.values, *input)?;
            let result = crate::drift::stream_writeback::emit_projection_slices(
                &mut self.builder,
                node,
                &input,
                tensor(graph, *normalized)?,
                tensor(graph, *gate)?,
            )?;
            self.inputs.values.insert(*normalized, result[0].clone());
            self.inputs.values.insert(*gate, result[1].clone());
            return Ok(true);
        }
        if let Some(spec) = self.plan.fused_ngram_gates.remove(&id) {
            let keys_raw = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.keys_raw,
            )?;
            let scale_k = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.scale_k,
            )?;
            let query_src = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.query_src,
            )?;
            let scale_q = match spec.query_norm {
                Some((sq, _)) => Some(bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    sq,
                )?),
                None => None,
            };
            let values_in = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.values,
            )?;
            let scale_c = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.scale_c,
            )?;
            let raw_t = tensor(graph, spec.raw_out)?;
            let norm_t = tensor(graph, spec.norm_out)?;
            let (raw_v, norm_v) = crate::drift::prologue_fusion::emit_conditioned_ngram_gate(
                &mut self.builder,
                &spec,
                &keys_raw,
                &scale_k,
                &query_src,
                scale_q.as_ref(),
                &values_in,
                &scale_c,
                raw_t,
                norm_t,
            )?;
            self.inputs.values.insert(spec.raw_out, raw_v);
            self.inputs.values.insert(spec.norm_out, norm_v);
            return Ok(true);
        }
        if let Some(spec) = self.plan.fused_residual_add_rms.remove(&id) {
            let inner_a = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.inner_a,
            )?;
            let inner_b = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.inner_b,
            )?;
            let outer_other = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.outer_other,
            )?;
            let scale = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.scale,
            )?;
            let sum_t = tensor(graph, spec.sum_out)?;
            let norm_t = tensor(graph, spec.norm_out)?;
            let (sum_v, norm_v) = crate::drift::prologue_fusion::emit_residual_add_rms(
                &mut self.builder,
                &spec,
                &inner_a,
                &inner_b,
                &outer_other,
                &scale,
                sum_t,
                norm_t,
            )?;
            self.inputs.values.insert(spec.sum_out, sum_v);
            self.inputs.values.insert(spec.norm_out, norm_v);
            return Ok(true);
        }
        if let Some(spec) = self.plan.fused_ngram_hashes.remove(&id) {
            let past = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.past_tokens,
            )?;
            let toks = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                spec.token_ids,
            )?;
            let pres_t = tensor(graph, spec.present_tokens)?;
            let idx_t = tensor(graph, spec.indices)?;
            let (pres_v, idx_v) = crate::drift::prologue_fusion::emit_ngram_hash(
                &mut self.builder,
                &spec,
                &past,
                &toks,
                pres_t,
                idx_t,
            )?;
            self.inputs.values.insert(spec.present_tokens, pres_v);
            self.inputs.values.insert(spec.indices, idx_v);
            return Ok(true);
        }
        if let Some(fusion) = self.plan.flat_norms.remove(&id) {
            let node = graph.node(fusion.norm);
            let rank = logical_shape(graph, node.inputs()[0].unwrap())?.len();
            let spec = crate::layer_normalization::Spec::rms(
                node,
                graph.effective_opset(node).unwrap_or(0),
                rank,
            )
            .expect("matched grouped RMSNormalization");
            let input = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                fusion.input,
            )?;
            let scale = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                fusion.scale,
            )?;
            let result = spec.emit_flat_grouped_rms(
                &mut self.builder,
                &input,
                &scale,
                fusion.tokens,
                fusion.streams,
                fusion.width,
                self.plan.subgroup,
            )?;
            self.inputs.values.insert(fusion.output, result);
            return Ok(true);
        }
        if let Some(sg) = self.plan.q8_split_gates.remove(&id) {
            let input_shape = logical_shape(graph, sg.activation)?;
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                sg.activation,
            )?;
            let weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                sg.weights,
            )?;
            let out0_shape = tensor(graph, sg.out0)?.shape();
            let out1_shape = tensor(graph, sg.out1)?.shape();
            let (v0, v1) = crate::packed_matmul::emit_graph_q8_split_gate(
                &mut self.builder,
                node,
                &activation,
                &weights,
                &input_shape,
                sg.groups,
                sg.half_width,
                out0_shape,
                out1_shape,
                sg.out1_flat,
                sg.apply_sigmoid,
            )?;
            self.inputs.values.insert(sg.out0, v0);
            self.inputs.values.insert(sg.out1, v1);
            return Ok(true);
        }
        if let Some(kv) = self.plan.q8_kv_pairs.remove(&id) {
            let input_shape = logical_shape(graph, kv.activation)?;
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                kv.activation,
            )?;
            let weights_a = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                kv.weights_a,
            )?;
            let weights_b = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                kv.weights_b,
            )?;
            let out_a_shape = tensor(graph, kv.out_a)?.shape();
            let out_b_shape = tensor(graph, kv.out_b)?.shape();
            let ([a, b], biases) = bind_packed_bias(
                |add, result, skipped| {
                    self.plan.selection.upgrade(
                        selection::Candidate::new(id, [add]).publish([result]),
                        skipped,
                        || dispatch!(DriftPackedBias, api),
                    )
                },
                graph,
                &self.plan.matcher,
                &mut self.builder,
                &mut self.plan.skipped_views,
                &mut self.inputs.values,
                [kv.out_a, kv.out_b],
            )?;
            let (va, vb) = crate::packed_matmul::emit_graph_q8_kv_pair(
                &mut self.builder,
                graph.node(kv.proj_a),
                graph.node(kv.proj_b),
                &activation,
                &weights_a,
                &weights_b,
                &input_shape,
                out_a_shape,
                out_b_shape,
                biases.each_ref().map(Option::as_ref),
            )?;
            self.inputs.values.insert(a, va);
            self.inputs.values.insert(b, vb);
            return Ok(true);
        }
        if let Some(qh) = self.plan.q8_half_pairs.remove(&id) {
            let input_shape = logical_shape(graph, qh.activation)?;
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                qh.activation,
            )?;
            let q8_weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                qh.q8_weights,
            )?;
            let half_weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                qh.half_weights,
            )?;
            let out_q8_shape = tensor(graph, qh.out_q8)?.shape();
            let out_half_shape = tensor(graph, qh.out_half)?.shape();
            let ([a, b], biases) = bind_packed_bias(
                |add, result, skipped| {
                    self.plan.selection.upgrade(
                        selection::Candidate::new(id, [add]).publish([result]),
                        skipped,
                        || dispatch!(DriftPackedBias, api),
                    )
                },
                graph,
                &self.plan.matcher,
                &mut self.builder,
                &mut self.plan.skipped_views,
                &mut self.inputs.values,
                [qh.out_q8, qh.out_half],
            )?;
            let (vq, vh) = crate::packed_matmul::emit_graph_q8_half_pair(
                &mut self.builder,
                graph.node(qh.q8_proj),
                graph.node(qh.half_proj),
                &activation,
                &q8_weights,
                &half_weights,
                &input_shape,
                out_q8_shape,
                out_half_shape,
                biases.each_ref().map(Option::as_ref),
            )?;
            self.inputs.values.insert(a, vq);
            self.inputs.values.insert(b, vh);
            return Ok(true);
        }
        if let Some((sa_id, sb_id)) = self.plan.scatter_pairs.remove(&id) {
            let na = graph.node(sa_id);
            let nb = graph.node(sb_id);
            let [Some(da), Some(ia), Some(ua)] = na.inputs() else {
                return Err(unsupported(na, "paired ScatterElements missing inputs"));
            };
            let [Some(db), Some(_ib), Some(ub)] = nb.inputs() else {
                return Err(unsupported(nb, "paired ScatterElements missing inputs"));
            };
            let out_a = na.outputs()[0].expect("paired scatter output a");
            let out_b = nb.outputs()[0].expect("paired scatter output b");
            let idx_src = self
                .scratch
                .broadcast_indices
                .get(ia)
                .copied()
                .unwrap_or(*ia);
            let ua_src = self
                .plan
                .packed_update_casts
                .get(ua)
                .copied()
                .unwrap_or(*ua);
            let ub_src = self
                .plan
                .packed_update_casts
                .get(ub)
                .copied()
                .unwrap_or(*ub);
            let in_place = self.plan.in_place_scatter_outputs.contains(&out_a)
                && self.plan.in_place_scatter_outputs.contains(&out_b);
            let data_a = if in_place {
                None
            } else {
                Some(bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    *da,
                )?)
            };
            let data_b = if in_place {
                None
            } else {
                Some(bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    *db,
                )?)
            };
            let idx_val = bind_value(graph, &mut self.builder, &mut self.inputs.values, idx_src)?;
            let upd_a = bind_value(graph, &mut self.builder, &mut self.inputs.values, ua_src)?;
            let upd_b = bind_value(graph, &mut self.builder, &mut self.inputs.values, ub_src)?;
            let shape = logical_shape(graph, *da)?;
            let idx_shape = logical_shape(graph, idx_src)?;
            let upd_shape = logical_shape(graph, *ua)?;
            let axis = crate::scatter::elements_axis(na, shape.len())
                .ok_or_else(|| unsupported(na, "invalid ScatterElements axis"))?;
            let report_invalid = self.scratch.checked_scatter_indices.insert((
                idx_src,
                axis,
                shape.clone(),
                upd_shape.clone(),
            ));
            let exp_a = match self.plan.flat_cache_layouts.get(&out_a) {
                Some(wire) => *wire,
                None => tensor(graph, out_a)?,
            };
            let exp_b = match self.plan.flat_cache_layouts.get(&out_b) {
                Some(wire) => *wire,
                None => tensor(graph, out_b)?,
            };
            let (va, vb, status) = crate::scatter::emit_checked_pair(
                &mut self.builder,
                na,
                graph.effective_opset(na).unwrap_or(0),
                data_a.as_ref(),
                data_b.as_ref(),
                &idx_val,
                &upd_a,
                &upd_b,
                &[shape, idx_shape, upd_shape],
                graph.value(*da).dtype(),
                exp_a,
                exp_b,
                report_invalid,
                self.plan.packed_update_casts.contains_key(ua),
            )
            .map_err(|error| unsupported(nb, error))?;
            if let Some(status) = status {
                self.scratch.failed.push(status);
            }
            self.inputs.values.insert(out_a, va);
            self.inputs.values.insert(out_b, vb);
            return Ok(true);
        }
        if let Some((sa_id, sb_id)) = self.plan.tensor_scatter_pairs.remove(&id) {
            let na = graph.node(sa_id);
            let nb = graph.node(sb_id);
            let (da, ua, idx_opt) = match na.inputs() {
                [Some(d), Some(u)] => (*d, *u, None),
                [Some(d), Some(u), opt] => (*d, *u, *opt),
                _ => return Err(unsupported(na, "paired TensorScatter missing inputs")),
            };
            let (db, ub) = match nb.inputs() {
                [Some(d), Some(u)] | [Some(d), Some(u), _] => (*d, *u),
                _ => return Err(unsupported(nb, "paired TensorScatter missing inputs")),
            };
            let out_a = na.outputs()[0].expect("paired tensor_scatter output a");
            let out_b = nb.outputs()[0].expect("paired tensor_scatter output b");
            let ua_src = self
                .plan
                .packed_update_casts
                .get(&ua)
                .copied()
                .unwrap_or(ua);
            let ub_src = self
                .plan
                .packed_update_casts
                .get(&ub)
                .copied()
                .unwrap_or(ub);
            let in_place = self.plan.in_place_scatter_outputs.contains(&out_a)
                && self.plan.in_place_scatter_outputs.contains(&out_b);
            let data_a = if in_place {
                None
            } else {
                Some(bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    da,
                )?)
            };
            let data_b = if in_place {
                None
            } else {
                Some(bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    db,
                )?)
            };
            let idx_val = idx_opt
                .map(|i| bind_value(graph, &mut self.builder, &mut self.inputs.values, i))
                .transpose()?;
            let upd_a = bind_value(graph, &mut self.builder, &mut self.inputs.values, ua_src)?;
            let upd_b = bind_value(graph, &mut self.builder, &mut self.inputs.values, ub_src)?;
            let shape = logical_shape(graph, da)?;
            let idx_shape = idx_opt.map(|i| logical_shape(graph, i)).transpose()?;
            let upd_shape = logical_shape(graph, ua)?;
            let (axis, circular) = crate::scatter::tensor_scatter_axis_mode(na, shape.len())
                .ok_or_else(|| unsupported(na, "invalid TensorScatter axis or mode"))?;
            let report_invalid = idx_opt.is_some_and(|idx_id| {
                self.scratch.checked_tensor_scatter_indices.insert((
                    idx_id,
                    TensorScatterBounds {
                        capacity: shape[axis],
                        sequence: upd_shape[axis],
                        circular,
                    },
                ))
            });
            let exp_a = match self.plan.flat_cache_layouts.get(&out_a) {
                Some(wire) => *wire,
                None => tensor(graph, out_a)?,
            };
            let exp_b = match self.plan.flat_cache_layouts.get(&out_b) {
                Some(wire) => *wire,
                None => tensor(graph, out_b)?,
            };
            let (va, vb, status) = crate::scatter::emit_tensor_scatter_checked_pair(
                &mut self.builder,
                na,
                data_a.as_ref(),
                data_b.as_ref(),
                idx_val.as_ref(),
                &upd_a,
                &upd_b,
                &shape,
                &upd_shape,
                idx_shape.as_deref(),
                graph.value(da).dtype(),
                exp_a,
                exp_b,
                report_invalid,
                self.plan.packed_update_casts.contains_key(&ua),
            )
            .map_err(|error| unsupported(nb, error))?;
            if let Some(status) = status {
                self.scratch.failed.push(status);
            }
            self.inputs.values.insert(out_a, va);
            self.inputs.values.insert(out_b, vb);
            return Ok(true);
        }

        Ok(false)
    }
    fn gates_and_views(&mut self, id: NodeId) -> Result<bool> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if let Some(pair) = self.plan.packed_swiglu_pairs.remove(&id) {
            let input_shape = logical_shape(graph, pair.activation)?;
            let output_shape = logical_shape(graph, pair.output)?;
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pair.activation,
            )?;
            let gate_weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pair.gate_weights,
            )?;
            let up_weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                pair.up_weights,
            )?;
            let result = crate::packed_matmul::emit_graph_packed_swiglu(
                &mut self.builder,
                graph.node(pair.gate_proj),
                graph.node(pair.up_proj),
                &activation,
                &gate_weights,
                &up_weights,
                &input_shape,
                &output_shape,
            )?;
            self.inputs.values.insert(pair.output, result);
            return Ok(true);
        }
        if let Some(gated) = self.plan.q8_gated_projs.remove(&id) {
            let input_shape = logical_shape(graph, gated.activation)?;
            let weight_shape = logical_shape(graph, gated.weights)?;
            let output_shape = logical_shape(graph, gated.output)?;
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                gated.activation,
            )?;
            let weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                gated.weights,
            )?;
            let gate_scalar = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                gated.gate_scalar,
            )?;
            let result = crate::packed_matmul::emit_graph_with_gate(
                &mut self.builder,
                graph.node(gated.proj),
                &activation,
                &weights,
                &input_shape,
                (DataType::Uint8, &weight_shape),
                &output_shape,
                self.plan.subgroup,
                false,
                None,
                Some(&gate_scalar),
                None,
            )?;
            self.inputs.values.insert(gated.output, result);
            return Ok(true);
        }
        if let Some(ig) = self.plan.q8_input_gated_projs.remove(&id) {
            let input_shape = logical_shape(graph, ig.mul_output)?;
            let weight_shape = logical_shape(graph, ig.weights)?;
            let output_shape = logical_shape(graph, ig.output)?;
            let activation = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                ig.activation,
            )?;
            let gate = bind_value(graph, &mut self.builder, &mut self.inputs.values, ig.gate)?;
            let weights = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                ig.weights,
            )?;
            let result = crate::packed_matmul::emit_graph_with_gate(
                &mut self.builder,
                node,
                &activation,
                &weights,
                &input_shape,
                (DataType::Uint8, &weight_shape),
                &output_shape,
                self.plan.subgroup,
                false,
                None,
                None,
                Some(&gate),
            )?;
            self.inputs.values.insert(ig.output, result);
            return Ok(true);
        }
        if let Some(fusion) = self.plan.gated_norms.remove(&id) {
            let norm = graph.node(fusion.norm);
            let shape = logical_shape(graph, fusion.input)?;
            let scale_shape = logical_shape(graph, fusion.scale)?;
            let spec = crate::layer_normalization::Spec::rms(
                norm,
                graph.effective_opset(norm).unwrap_or(0),
                shape.len(),
            )
            .expect("matched RMSNormalization");
            let wire = aligned_wire(&scale_shape, &shape)
                .ok_or_else(|| unsupported(node, "gated RMS scale exceeds BHWC limits"))?;
            let input = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                fusion.input,
            )?;
            let scale = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                fusion.scale,
            )?;
            let scale = self.builder.reshape(&scale, wire)?;
            let gate = bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                fusion.gate,
            )?;
            let (gate, gate_read) = if let Some([groups, channels, width]) = fusion.permuted {
                let heads = groups * channels;
                let layout = [1, 1, heads, width];
                if input.shape() != layout {
                    return Err(unsupported(
                        node,
                        "permuted gated RMS requires a single row of heads",
                    ));
                }
                let gate = gate.storage_view()?;
                let slice_off = fusion.gate_slice_offset;
                let (gate, read) = match gate.shape() {
                    [1, 1, 1, words]
                        if heads
                            .checked_mul(width)
                            .and_then(|n| slice_off.checked_mul(4)?.checked_add(n))
                            .is_some_and(|end| end <= words) =>
                    {
                        let expr = if slice_off == 0 {
                            "args.gate.Read(0, 0, source_head * args.output.Slices() + slice)"
                                .to_owned()
                        } else {
                            format!(
                                "args.gate.Read(0, 0, {slice_off} + source_head * args.output.Slices() + slice)"
                            )
                        };
                        (gate, expr)
                    }
                    [1, h, w, c] if slice_off == 0 && [h, w, c] == [groups, channels, width] => (
                        gate,
                        "args.gate.Read(source_head % CHANNELS, source_head / CHANNELS, slice)"
                            .to_owned(),
                    ),
                    _ if slice_off == 0 => (
                        self.builder.reshape(&gate, layout)?,
                        "args.gate.Read(source_head, 0, slice)".to_owned(),
                    ),
                    _ => {
                        return Err(unsupported(
                            node,
                            "sliced gated RMS requires flat channel storage",
                        ));
                    }
                };
                let read = read.replace("CHANNELS", &channels.to_string());
                (
                    gate,
                    Some(format!(
                        "int source_head = (x % {groups}) * {channels} + x / {groups}; float4 gate = {read};"
                    )),
                )
            } else {
                (gate, None)
            };
            let result = spec.emit_graph_gated_rms(
                &mut self.builder,
                &input,
                &scale,
                Some((&gate, gate_read.as_deref())),
                &retained_axes(&shape),
                self.plan.subgroup,
            )?;
            self.inputs.values.insert(fusion.output, result);
            return Ok(true);
        }
        if let Some((conv, view, source, full)) = conv_input_prefix(graph, node) {
            let backing = bind_value(graph, &mut self.builder, &mut self.inputs.values, source)?
                .storage_view()?;
            if backing.shape() == [1, 1, 1, full]
                && upgrade!(
                    DriftConvInputPrefix,
                    api,
                    self.plan.selection,
                    self.plan.skipped_views,
                    conv,
                    [id, view]
                )
            {
                self.scratch.conv_prefixes.insert(conv, backing);

                return Ok(true);
            }
        }
        if let Some(fusion) = self.plan.snakes.remove(&id) {
            let [x, a, b] = fusion
                .inputs
                .map(|v| bind_value(graph, &mut self.builder, &mut self.inputs.values, v));
            let result = snake::emit(
                &mut self.builder,
                [x?, a?, b?],
                tensor(graph, fusion.output)?,
            )?;
            self.inputs.values.insert(fusion.output, result);
            return Ok(true);
        }
        if let Some(x) = self.plan.l2_normalizations.remove(&id) {
            let x = bind_value(graph, &mut self.builder, &mut self.inputs.values, x)?;
            let output = node.output_values().next().expect("normalized output");
            let target = tensor(graph, output)?;
            let heads = target.shape()[2] as u32;
            // SAFETY: one group computes a complete head of 32 aligned vectors.
            let result = unsafe {
                self.builder.shader(
                    L2_SUM_OF_SQUARES,
                    &[(c"x", &x)],
                    &[(c"output", target)],
                    Some([heads * 32, 1, 1]),
                    Some([32, 1, 1]),
                )
            }?;
            self.inputs.values.insert(
                output,
                result.into_iter().next().expect("one normalized output"),
            );
            return Ok(true);
        }
        if self.plan.subgroup
            && node.is_default_domain()
            && node.op_type == "Transpose"
            && let [Some(permuted)] = node.outputs()
            && !graph.outputs().contains(permuted)
            && let [(reshape, 0)] = graph.uses(*permuted).as_slice()
            && let [Some(flattened)] = graph.node(*reshape).outputs()
            && !graph.outputs().contains(flattened)
            && let Some((source, [groups, channels, width])) = packed_head_view(graph, *flattened)
            && let consumers = graph.uses(*flattened)
            && !consumers.is_empty()
        {
            let recurrent_value = consumers.iter().all(|&(consumer, slot)| {
                let node = graph.node(consumer);
                slot == 2
                    && node.is_default_domain()
                    && node.op_type == "LinearAttention"
                    && node.overload.is_empty()
                    && !node.has_runtime_artifact()
                    && crate::linear_attention::Spec::parse(
                        node,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    .is_ok_and(|spec| spec.admits_value_head_view(groups, channels))
            });
            let packed_projection = consumers.iter().all(|&(consumer, slot)| {
                let projection = graph.node(consumer);
                slot == 0
                    && crate::packed_matmul::accepts_graph(projection)
                    && matches!(projection.inputs(), [Some(_), Some(weights)]
                        if graph.value(*weights).dtype() == DataType::Uint8)
                    && nxrt_ir::dequantize_packed::Metadata::from_node(projection)
                        .is_ok_and(|meta| meta.format() == nxrt_ir::dequantize_packed::Format::Q8_0)
            });
            if recurrent_value || packed_projection {
                let backing =
                    bind_value(graph, &mut self.builder, &mut self.inputs.values, source)?
                        .storage_view()?;
                let heads = groups
                    .checked_mul(channels)
                    .ok_or_else(|| invalid("recurrent value head count exceeds Drift limits"))?;
                let flat = heads
                    .checked_mul(width)
                    .is_some_and(|words| backing.shape() == [1, 1, 1, words]);
                if recurrent_value
                    && (flat || backing.shape() == [1, 1, heads, width])
                    && admit!(
                        DriftRecurrentView,
                        api,
                        self.plan.selection,
                        self.plan.skipped_views,
                        id,
                        [*reshape],
                        [*flattened]
                    )
                {
                    self.scratch
                        .recurrent_value_views
                        .insert(*flattened, ([groups, channels, width], flat));
                    self.inputs.values.insert(
                        *flattened,
                        self.builder
                            .reshape(&backing, tensor(graph, *flattened)?.shape())?,
                    );

                    return Ok(true);
                }
                if packed_projection
                    && backing.shape() == [1, 1, heads, width]
                    && admit!(
                        DriftProjectionView,
                        api,
                        self.plan.selection,
                        self.plan.skipped_views,
                        id,
                        [*reshape],
                        [*flattened]
                    )
                {
                    self.scratch
                        .projection_views
                        .insert(*flattened, (backing, [groups, channels, width]));

                    return Ok(true);
                }
            }
        }
        let opset = graph.effective_opset(node).unwrap_or(0);
        if let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs())
            && let Some(&(gate, [groups, channels])) = self.plan.gate_views.get(output)
        {
            let value = bind_value(graph, &mut self.builder, &mut self.inputs.values, *input)?;
            let rows = i32::try_from(logical_shape(graph, gate)?[1])
                .map_err(|_| invalid("scalar gate rows exceed Drift limits"))?;
            let heads = groups
                .checked_mul(channels)
                .ok_or_else(|| invalid("scalar gate heads exceed Drift limits"))?;
            let [batch, height, width, depth] = value.storage_view()?.shape();
            if ([batch, height, width, depth] == [1, 1, rows, heads]
                || (batch == 1
                    && height == rows
                    && depth > 1
                    && width.checked_mul(depth) == Some(heads)))
                && dispatch!(DriftGateTranspose, api)
            {
                self.inputs.values.insert(
                    *output,
                    self.builder
                        .reshape(&value, tensor(graph, *output)?.shape())?,
                );
                self.scratch
                    .gate_transposes
                    .insert(gate, [groups, channels]);
                return Ok(true);
            }
        }
        if let Some((input, expanded, elide)) = scatter_index_expand(graph, node, opset)
            && dispatch!(DriftScatterExpand, api)
        {
            self.scratch.broadcast_indices.insert(expanded, input);
            if elide {
                return Ok(true);
            }
        }

        Ok(false)
    }
    fn sequence(&mut self, id: NodeId) -> Result<bool> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let opset = graph.effective_opset(node).unwrap_or(0);
        if crate::causal_conv::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
        {
            let spec = crate::causal_conv::Spec::parse(node, opset)
                .map_err(|error| unsupported(node, error))?;
            if half_causal::matches(graph, node) {
                half_causal::emit(
                    graph,
                    node,
                    &spec,
                    &mut self.builder,
                    &mut self.inputs.values,
                )?;
                return Ok(true);
            }
            if node
                .input_values()
                .chain(node.output_values())
                .any(|id| graph.value(id).dtype() != DataType::Float32)
            {
                return Err(unsupported(
                    node,
                    "whole-graph convolution requires FP32 ports",
                ));
            }
            if let Some(plan::TokenMajorConv {
                src: src_val,
                out: out_val,
                valid_present: valid_pair,
            }) = self.plan.token_major_convs.remove(&id)
            {
                let src = bind_value(graph, &mut self.builder, &mut self.inputs.values, src_val)?;
                let weight = bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    node.inputs()[1].expect("conv weight"),
                )?;
                let bias = node
                    .inputs()
                    .get(2)
                    .copied()
                    .flatten()
                    .map(|vid| bind_value(graph, &mut self.builder, &mut self.inputs.values, vid))
                    .transpose()?;
                let past = node
                    .inputs()
                    .get(3)
                    .copied()
                    .flatten()
                    .map(|vid| bind_value(graph, &mut self.builder, &mut self.inputs.values, vid))
                    .transpose()?;
                let valid_tokens_val = valid_pair
                    .map(|(vt_id, _)| {
                        bind_value(graph, &mut self.builder, &mut self.inputs.values, vt_id)
                    })
                    .transpose()?;
                let shapes = node
                    .inputs()
                    .iter()
                    .map(|slot| {
                        slot.map(|vid| logical_shape(graph, vid))
                            .transpose()
                            .map(Option::unwrap_or_default)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut results = spec
                    .emit_graph_token_major(
                        &mut self.builder,
                        &src,
                        &weight,
                        bias.as_ref(),
                        past.as_ref(),
                        valid_tokens_val.as_ref(),
                        &shapes,
                    )
                    .map_err(|error| unsupported(node, error))?
                    .into_iter();
                self.inputs
                    .values
                    .insert(out_val, results.next().expect("token-major conv output"));
                if let Some(present_val) = results.next() {
                    if let Some((_, present_target)) = valid_pair {
                        let target_shape = if let Some(layout) =
                            self.plan.recurrent_layouts.get(&present_target)
                        {
                            layout.shape()
                        } else {
                            tensor(graph, present_target)?.shape()
                        };
                        self.inputs.values.insert(
                            present_target,
                            self.builder.reshape(&present_val, target_shape)?,
                        );
                    } else if let Some(Some(present_id)) = node.outputs().get(1) {
                        self.inputs.values.insert(*present_id, present_val);
                    }
                }
                return Ok(true);
            }
            let prefix = self.scratch.conv_prefixes.remove(&id);
            let inputs = node
                .inputs()
                .iter()
                .enumerate()
                .map(|(index, slot)| {
                    if index == 0
                        && let Some(backing) = &prefix
                    {
                        return Ok(Some(backing.clone()));
                    }
                    slot.map(|id| bind_value(graph, &mut self.builder, &mut self.inputs.values, id))
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let shapes = node
                .inputs()
                .iter()
                .map(|slot| {
                    slot.map(|id| logical_shape(graph, id))
                        .transpose()
                        .map(Option::unwrap_or_default)
                })
                .collect::<Result<Vec<_>>>()?;
            let parts = if self.device_info.max_buffer_arguments >= 8 {
                node.outputs()
                    .first()
                    .copied()
                    .flatten()
                    .and_then(|output| conv_channel_parts(graph, output))
            } else {
                None
            };
            let part_views = parts.map(|(_, slots)| {
                slots.map(|(_, part, width)| {
                    conv_part_reshape(graph, part, width).filter(|&(_, output, _)| {
                        self.plan
                            .l2_normalizations
                            .values()
                            .any(|&input| input == output)
                    })
                })
            });
            let parts = parts.filter(|(transpose, slots)| {
                let views = part_views.expect("each channel partition has a view plan");
                let members = std::iter::once(*transpose)
                    .chain(slots.iter().map(|s| s.0))
                    .chain(views.iter().flatten().map(|v| v.0));
                let outputs = slots.iter().zip(views).map(|(s, v)| v.map_or(s.1, |x| x.1));
                upgrade!(
                    DriftConvChannelParts,
                    api,
                    self.plan.selection,
                    self.plan.skipped_views,
                    id,
                    members,
                    outputs
                )
            });
            let part_layouts = parts.zip(part_views).map(|((_, slots), views)| {
                std::array::from_fn(|i| views[i].map_or([1, slots[i].2], |(_, _, layout)| layout))
            });
            let part_norm = part_views.and_then(|[q, k, _]| {
                let (_, q, [_, q_width]) = q?;
                let (_, k, [_, k_width]) = k?;
                let width = crate::causal_conv::NORMALIZATION_HEAD_WIDTH;
                if q_width == width && k_width == width {
                    self.plan.conv_norm_pairs.get(&[q, k]).copied()
                } else {
                    None
                }
            });
            let mut results = spec
                .emit_graph(
                    &mut self.builder,
                    &inputs,
                    &shapes,
                    part_layouts,
                    prefix.is_some(),
                    part_norm.map(|(epsilon, _)| epsilon),
                )
                .map_err(|error| unsupported(node, error))?
                .into_iter();
            let mut outputs = node.output_values();
            if let Some(((_, parts), views)) = parts.zip(part_views) {
                outputs.next();
                for (index, ((_, mut value, _), view)) in parts.into_iter().zip(views).enumerate() {
                    if let Some((_, output, _)) = view {
                        value = output;
                    }
                    let mut result = results.next().expect("three convolution channel outputs");
                    if let Some(output) =
                        part_norm.and_then(|(_, outputs)| outputs.get(index).copied())
                    {
                        value = output;
                        result = self
                            .builder
                            .reshape(&result, tensor(graph, output)?.shape())?;
                    }
                    self.inputs.values.insert(value, result);
                }
            }
            for (id, value) in outputs.zip(results) {
                if value.shape() != tensor(graph, id)?.shape() {
                    return Err(unsupported(
                        node,
                        "convolution output shape differs from its declaration",
                    ));
                }
                let value = if let Some(layout) = self.plan.recurrent_layouts.get(&id) {
                    self.builder.reshape(&value, layout.shape())?
                } else {
                    value
                };
                self.inputs.values.insert(id, value);
            }
            return Ok(true);
        }
        if crate::linear_attention::matches(node, opset)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
        {
            let spec = crate::linear_attention::Spec::parse(node, opset)
                .map_err(|error| unsupported(node, error))?;
            if !recurrence_ports_have_dtype(graph, node, |dtype| dtype == DataType::Float32) {
                return Err(unsupported(
                    node,
                    "whole-graph recurrence requires FP32 ports",
                ));
            }
            let conv_la_fusion = self.plan.fused_conv_la.remove(&id);
            if conv_la_fusion.is_none()
                && let Some(&[(q, q_epsilon, q_out), (k, k_epsilon, k_out)]) =
                    self.plan.paired_recurrent_l2.get(&node.id())
                && !self.inputs.values.contains_key(&q_out)
                && !self.inputs.values.contains_key(&k_out)
            {
                let target = tensor(graph, q)?;
                let q = bind_value(graph, &mut self.builder, &mut self.inputs.values, q)?;
                let k = bind_value(graph, &mut self.builder, &mut self.inputs.values, k)?;
                let heads = target.shape()[2] as u32;
                let shader = paired_l2_normalize(q_epsilon, k_epsilon);
                // SAFETY: each 32-thread group reads one complete head and
                // writes to disjoint channel slices of exactly one port.
                let outputs = unsafe {
                    self.builder.shader(
                        &shader,
                        &[(c"q", &q), (c"k", &k)],
                        &[(c"q_out", target), (c"k_out", target)],
                        Some([heads * 32, 1, 2]),
                        Some([32, 1, 1]),
                    )
                }?;
                for (output, normalized) in [q_out, k_out].into_iter().zip(outputs) {
                    let logical = tensor(graph, output)?.shape();
                    self.inputs
                        .values
                        .insert(output, self.builder.reshape(&normalized, logical)?);
                }
            }
            let fused_plan = self.plan.fused_recurrent_gates.remove(&id);
            let valid_plan = self.plan.la_valid_tokens.remove(&id);
            let resolved_slot = |slot: usize, slot_id: Option<ValueId>| -> Option<ValueId> {
                match (slot, &fused_plan, valid_plan) {
                    (4, Some(plan), _) if plan.decay_source.is_some() => plan.decay_source,
                    (5, Some(plan), _) if plan.beta_source.is_some() => plan.beta_source,
                    (4, _, Some((_, d_inner, _))) => Some(d_inner),
                    (5, _, Some((_, _, b_inner))) => Some(b_inner),
                    _ => slot_id,
                }
            };
            let inputs = node
                .inputs()
                .iter()
                .enumerate()
                .map(|(slot, slot_id)| {
                    if conv_la_fusion.is_some() && slot < 3 {
                        return Ok(None);
                    }
                    resolved_slot(slot, *slot_id)
                        .map(|id| bind_value(graph, &mut self.builder, &mut self.inputs.values, id))
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let valid_tokens_val = valid_plan
                .map(|(vt_id, _, _)| {
                    bind_value(graph, &mut self.builder, &mut self.inputs.values, vt_id)
                })
                .transpose()?;
            let shapes = node
                .inputs()
                .iter()
                .map(|slot| {
                    slot.map(|id| logical_shape(graph, id))
                        .transpose()
                        .map(Option::unwrap_or_default)
                })
                .collect::<Result<Vec<_>>>()?;
            let (spec, output_ids) = spec.graph_outputs(graph, node);
            let outputs = output_ids
                .iter()
                .copied()
                .map(|id| {
                    let wire = match self.plan.recurrent_layouts.get(&id) {
                        Some(wire) => *wire,
                        None => tensor(graph, id)?,
                    };
                    Ok((logical_shape(graph, id)?, wire))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut transposes = [4, 5].map(|slot| {
                resolved_slot(slot, node.inputs().get(slot).copied().flatten())
                    .and_then(|id| self.scratch.gate_transposes.get(&id))
                    .copied()
            });
            let fused_gates = if let Some(plan) = fused_plan {
                if let Some(t) = plan.decay_transpose {
                    transposes[0] = Some(t);
                }
                if let Some(t) = plan.beta_transpose {
                    transposes[1] = Some(t);
                }
                let decay_softplus = plan
                    .decay_params
                    .map(|(dt, mult)| {
                        Ok::<_, nxrt_ep_api::EpError>((
                            bind_value(graph, &mut self.builder, &mut self.inputs.values, dt)?,
                            bind_value(graph, &mut self.builder, &mut self.inputs.values, mult)?,
                        ))
                    })
                    .transpose()?;
                Some(crate::linear_attention::FusedRecurrentGates {
                    decay_softplus,
                    beta_sigmoid: plan.beta_sigmoid,
                    gate_offsets: [plan.decay_offset, plan.beta_offset],
                })
            } else {
                None
            };
            let la_rms_fusion = self.plan.fused_la_gated_rms.remove(&id);
            let fused_gated_rms = if let Some(ref fusion) = la_rms_fusion {
                let norm = graph.node(fusion.norm);
                let gn_shape = logical_shape(graph, fusion.input)?;
                let rms_spec = crate::layer_normalization::Spec::rms(
                    norm,
                    graph.effective_opset(norm).unwrap_or(0),
                    gn_shape.len(),
                )
                .expect("matched RMSNormalization");
                let scale_val = bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    fusion.scale,
                )?;
                let width = *gn_shape.last().unwrap() as i32;
                let slices = width / 4;
                let scale_wire = self.builder.reshape(&scale_val, [1, 1, 1, width])?;
                let gate_val = bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    fusion.gate,
                )?;
                let (gate_port, gate_read) = if let Some([groups, channels, w]) = fusion.permuted {
                    let heads = groups * channels;
                    let layout = [1, 1, heads, w];
                    let gate_sv = gate_val.storage_view()?;
                    let slice_off = fusion.gate_slice_offset;
                    let (gp, read) = match gate_sv.shape() {
                        [1, 1, 1, words]
                            if heads
                                .checked_mul(w)
                                .and_then(|n| slice_off.checked_mul(4)?.checked_add(n))
                                .is_some_and(|end| end <= words) =>
                        {
                            let expr = if slice_off == 0 {
                                format!("args.rms_gate.Read(0, 0, source_head * {slices} + slice)")
                            } else {
                                format!(
                                    "args.rms_gate.Read(0, 0, {slice_off} + source_head * {slices} + slice)"
                                )
                            };
                            (gate_sv, expr)
                        }
                        [1, h, ww, c] if slice_off == 0 && [h, ww, c] == [groups, channels, w] => (
                            gate_sv,
                            format!(
                                "args.rms_gate.Read(source_head % {channels}, source_head / {channels}, slice)"
                            ),
                        ),
                        _ => (
                            self.builder.reshape(&gate_sv, layout)?,
                            "args.rms_gate.Read(source_head, 0, slice)".to_owned(),
                        ),
                    };
                    (
                        gp,
                        format!(
                            "int source_head = (head % {groups}) * {channels} + head / {groups}; float4 gate = {read};"
                        ),
                    )
                } else {
                    let gn_t = tensor(graph, fusion.input)?;
                    let gp = self.builder.reshape(&gate_val, gn_t.shape())?;
                    (
                        gp,
                        "float4 gate = args.rms_gate.Read(head, token_row, slice);".to_owned(),
                    )
                };
                Some(crate::linear_attention::FusedGatedRms {
                    scale: scale_wire,
                    gate: gate_port,
                    gate_read,
                    epsilon: rms_spec.epsilon_value(),
                })
            } else {
                None
            };
            let fused_conv = if let Some(ref cf) = conv_la_fusion {
                let conv_x = if let Some(backing) = self.scratch.conv_prefixes.remove(&cf.conv_id) {
                    backing
                } else {
                    let raw =
                        bind_value(graph, &mut self.builder, &mut self.inputs.values, cf.conv_x)?;
                    self.builder.reshape(&raw, [1, 1, 1, cf.channels])?
                };
                let raw_w =
                    bind_value(graph, &mut self.builder, &mut self.inputs.values, cf.conv_w)?;
                let stored_w = raw_w.storage_view()?;
                let channel_weights = stored_w.shape() == [1, 1, cf.channels, 4];
                let conv_w = if channel_weights {
                    stored_w
                } else {
                    self.builder.reshape(&raw_w, [1, 1, 1, cf.channels * 4])?
                };
                let raw_past = bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    cf.conv_past,
                )?;
                let conv_past = self
                    .builder
                    .reshape(&raw_past, [1, 1, 1, cf.channels * 3])?;
                Some(crate::linear_attention::FusedConv {
                    x: conv_x,
                    w: conv_w,
                    past: conv_past,
                    channel_weights,
                    q_eps_bits: cf.q_eps_bits,
                    k_eps_bits: cf.k_eps_bits,
                })
            } else {
                None
            };
            let value_view = if let Some(ref cf) = conv_la_fusion {
                cf.value_view
            } else {
                node.inputs()
                    .get(2)
                    .copied()
                    .flatten()
                    .and_then(|id| self.scratch.recurrent_value_views.get(&id))
                    .copied()
            };
            let mut results = spec
                .emit_graph(
                    &mut self.builder,
                    &inputs,
                    &shapes,
                    &outputs,
                    transposes,
                    value_view,
                    fused_gates,
                    fused_gated_rms,
                    fused_conv,
                    valid_tokens_val.as_ref(),
                    self.plan.subgroup,
                )
                .map_err(|error| unsupported(node, error))?;
            if let Some(cf) = conv_la_fusion {
                let conv_present_val = results.pop().expect("fused conv present output");
                let target_shape =
                    if let Some(layout) = self.plan.recurrent_layouts.get(&cf.conv_present) {
                        layout.shape()
                    } else {
                        tensor(graph, cf.conv_present)?.shape()
                    };
                let reshaped = self.builder.reshape(&conv_present_val, target_shape)?;
                self.inputs.values.insert(cf.conv_present, reshaped);
            }
            if let Some(fusion) = la_rms_fusion {
                let mut iter = output_ids.into_iter().zip(results);
                if let Some((out0_id, out0_val)) = iter.next() {
                    let target_shape = tensor(graph, fusion.output)?.shape();
                    let reshaped = self.builder.reshape(&out0_val, target_shape)?;
                    self.inputs.values.insert(fusion.output, reshaped);
                    self.inputs.values.insert(out0_id, out0_val);
                }
                self.inputs.values.extend(iter);
            } else {
                self.inputs
                    .values
                    .extend(output_ids.into_iter().zip(results));
            }
            return Ok(true);
        }

        Ok(false)
    }
    fn attention(&mut self, id: NodeId) -> Result<bool> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        if let Some(attention) =
            crate::attention::AttentionSpec::parse(node, graph.effective_opset(node).unwrap_or(0))
        {
            let shapes = node
                .inputs()
                .iter()
                .map(|slot| {
                    slot.map(|id| logical_shape(graph, id))
                        .transpose()
                        .map(|shape| shape.unwrap_or_default())
                })
                .collect::<Result<Vec<_>>>()?;
            if half_attention::is_half(graph, node) {
                let inputs = node
                    .inputs()
                    .iter()
                    .zip(&shapes)
                    .filter_map(|(slot, shape)| slot.filter(|_| !shape.contains(&0)))
                    .map(|arg| bind_value(graph, &mut self.builder, &mut self.inputs.values, arg))
                    .collect::<Result<Vec<_>>>()?;
                let result = half_attention::emit(
                    graph,
                    node,
                    &attention,
                    &shapes,
                    &inputs,
                    &mut self.builder,
                    self.plan.subgroup,
                )?;
                self.inputs.values.extend(node.output_values().zip(result));
                return Ok(true);
            }
            let sparse_source = self.plan.sparse_attention_indices.remove(&id);
            let inputs = node
                .inputs()
                .iter()
                .zip(&shapes)
                .enumerate()
                .map(|(idx, (slot, shape))| {
                    if idx == 3 && sparse_source.is_some() {
                        return Ok(None);
                    }
                    let empty_cache = shape.contains(&0);
                    slot.filter(|_| !empty_cache)
                        .map(|id| {
                            let input =
                                self.plan.packed_cache_casts.get(&id).copied().unwrap_or(id);
                            bind_value(graph, &mut self.builder, &mut self.inputs.values, input)
                        })
                        .transpose()
                })
                .collect::<Result<Vec<_>>>()?;
            let bool_mask = node
                .inputs()
                .get(3)
                .copied()
                .flatten()
                .is_some_and(|id| graph.value(id).dtype() == DataType::Bool);
            if node.inputs().iter().enumerate().any(|(slot, id)| {
                id.is_some_and(|id| {
                    graph.value(id).dtype() != DataType::Float32
                        && !(slot == 3 && bool_mask)
                        && !(slot == 6 && graph.value(id).dtype() == DataType::Int64)
                })
            }) || node
                .output_values()
                .any(|id| graph.value(id).dtype() != DataType::Float32)
            {
                return Err(unsupported(
                    node,
                    "whole-graph Attention requires FP32 input and cache, optional FP32 bias or BOOL mask, and INT64 nonpad_kv_seqlen",
                ));
            }
            let flat_caches = [1, 2].map(|slot| {
                let id = node.inputs().get(slot).copied().flatten()?;
                if let Some(&src) = self.plan.packed_cache_casts.get(&id) {
                    match graph.value(src).dtype() {
                        DataType::Float8E4M3FN => Some(crate::attention::FlatCache::PackedF8E4M3),
                        _ => Some(crate::attention::FlatCache::PackedF16),
                    }
                } else {
                    self.plan
                        .flat_cache_layouts
                        .contains_key(&id)
                        .then_some(crate::attention::FlatCache::Float32)
                }
            });
            let results = if let Some((src_indices_id, width)) = sparse_source {
                let src_indices = bind_value(
                    graph,
                    &mut self.builder,
                    &mut self.inputs.values,
                    src_indices_id,
                )?;
                let (unique_keys, counts) = crate::drift::visibility::emit_compact_indices(
                    &mut self.builder,
                    &src_indices,
                    width,
                )?;
                attention
                    .emit_graph_sparse_indexed(
                        &mut self.builder,
                        &inputs,
                        &shapes,
                        flat_caches,
                        unique_keys,
                        counts,
                    )
                    .map_err(|error| unsupported(node, error))?
            } else {
                // Small masks are cheaper to scan without a separate shared pass.
                let limit = if bool_mask
                    && let Some(mask) = node.inputs().get(3).copied().flatten()
                    && let [1, 1, 1, keys] = *shapes[3].as_slice()
                    && (1024..=1_048_576).contains(&keys)
                    && (graph.uses(mask).len() > 1
                        || (self.plan.parallel_mask_bounds
                            && keys.is_multiple_of(4)
                            && (1025..=1_048_576).contains(&keys)))
                    && matches!(shapes[0].as_slice(), [1, _, 1, _])
                    && matches!(shapes[1].as_slice(), [1, _, width, _] if *width == keys)
                    && node.inputs().get(4).is_none_or(Option::is_none)
                {
                    let limit = match self.scratch.shared_mask_bounds.entry(mask) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let fused_limit = graph
                                .value(mask)
                                .producer()
                                .map(|id| graph.node(id))
                                .filter(|node| {
                                    node.is_default_domain() && node.op_type == "Unsqueeze"
                                })
                                .and_then(|view| view.inputs().first().copied().flatten())
                                .and_then(|source| self.scratch.visibility_bounds.get(&source))
                                .cloned();
                            let limit = if let Some(limit) = fused_limit {
                                limit
                            } else {
                                let mask = inputs[3].as_ref().expect("boolean mask input");
                                crate::attention::mask_bound(
                                    &mut self.builder,
                                    mask,
                                    self.plan.parallel_mask_bounds
                                        && (1025..=self.plan.bounded_decode_keys).contains(&keys),
                                )?
                            };
                            entry.insert(limit)
                        }
                    };
                    Some(limit.clone())
                } else {
                    None
                };
                attention
                    .emit_graph(
                        &mut self.builder,
                        &inputs,
                        &shapes,
                        bool_mask,
                        flat_caches,
                        limit,
                        self.plan.bounded_decode_keys as i32,
                        self.plan.subgroup,
                    )
                    .map_err(|error| unsupported(node, error))?
            };
            for (output, result) in node.output_values().zip(results) {
                if result.shape() != tensor(graph, output)?.shape() {
                    return Err(unsupported(
                        node,
                        "Attention output shape differs from its declaration",
                    ));
                }
                self.inputs.values.insert(output, result);
            }
            return Ok(true);
        }

        Ok(false)
    }
    fn layout(&mut self, id: NodeId) -> Result<bool> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let opset = graph.effective_opset(node).unwrap_or(0);
        if node.is_default_domain()
            && node.op_type == "Range"
            && opset >= 11
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && node.attributes.is_empty()
            && let ([Some(start), Some(limit), Some(delta)], [Some(output)]) =
                (node.inputs(), node.outputs())
            && [*start, *limit, *delta, *output]
                .into_iter()
                .all(|value| graph.value(value).dtype() == DataType::Int64)
            && [*start, *limit, *delta]
                .into_iter()
                .all(|value| logical_shape(graph, value).is_ok_and(|shape| shape.is_empty()))
            && let Ok(step) = constant_i64_tensor(graph, node, 2, 0)
            && let [delta] = step.as_slice()
            && let [count] = logical_shape(graph, *output)?.as_slice()
            && let Ok(count) = i32::try_from(*count)
            && (1..=(i32::MAX - 3) / 2).contains(&count)
        {
            // Fold short immutable index sequences without a GPU dispatch.
            // Never allocate a table proportional to an unbounded Range.
            if count <= 4096
                && let Ok(a) = constant_i64_tensor(graph, node, 0, 0)
                && let Ok(b) = constant_i64_tensor(graph, node, 1, 0)
                && let ([a], [b]) = (a.as_slice(), b.as_slice())
            {
                let terms = nxrt_ep_ops::range::integer_values(*a, *b, *delta)
                    .map_err(|error| unsupported(node, error))?;
                if terms.len() != count as usize {
                    return Err(unsupported(node, "Range length disagrees with output"));
                }
                let bytes = terms.flat_map(i64::to_le_bytes).collect::<Vec<_>>();
                self.inputs.values.insert(
                    *output,
                    self.builder.constant(tensor(graph, *output)?, &bytes)?,
                );
                return Ok(true);
            }
            if !matches!(*delta, 1 | -1) {
                return Err(unsupported(node, "dynamic Range requires a unit step"));
            }
            let start = bind_value(graph, &mut self.builder, &mut self.inputs.values, *start)?;
            let limit = bind_value(graph, &mut self.builder, &mut self.inputs.values, *limit)?;
            let target = tensor(graph, *output)?;
            let (value, status) = crate::range::emit_unit_i64_graph(
                &mut self.builder,
                &start,
                &limit,
                target,
                count,
                step == [-1],
            )
            .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(*output, value);
            self.scratch.failed.push(status);
            return Ok(true);
        }
        if node.is_default_domain()
            && matches!(node.op_type.as_str(), "ArgMax" | "ArgMin")
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
        {
            let ([Some(x)], [Some(y)]) = (node.inputs(), node.outputs()) else {
                return Err(unsupported(node, "expected one input and one index output"));
            };
            let shape = logical_shape(graph, *x)?;
            let spec = crate::arg_reduce::ArgReduction::parse(node, opset, &[shape])
                .filter(|_| {
                    cfg!(target_endian = "little") && graph.value(*y).dtype() == DataType::Int64
                })
                .ok_or_else(|| {
                    unsupported(
                        node,
                        "expected a valid reduction axis, positive rank 1–4 input and INT64 output",
                    )
                })?;
            let input = bind_value(graph, &mut self.builder, &mut self.inputs.values, *x)?;
            let indices = spec
                .emit_graph(
                    &mut self.builder,
                    &input,
                    graph.value(*x).dtype(),
                    &logical_shape(graph, *y)?,
                )
                .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(*y, indices);
            return Ok(true);
        }
        if node.is_default_domain()
            && node.op_type == "TopK"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
        {
            let [Some(scores), ..] = node.inputs() else {
                return Err(unsupported(node, "TopK requires scores"));
            };
            let [Some(selected), Some(indices)] = node.outputs() else {
                return Err(unsupported(
                    node,
                    "TopK requires values and indices outputs",
                ));
            };
            let shape = logical_shape(graph, *scores)?;
            let spec = crate::top_k::TopK::parse(
                node,
                graph.effective_opset(node).unwrap_or(0),
                shape.len(),
            )
            .ok_or_else(|| unsupported(node, "invalid TopK signature"))?;
            let expected = logical_shape(graph, *selected)?;
            if logical_shape(graph, *indices)? != expected
                || graph.value(*scores).dtype() != DataType::Float32
                || graph.value(*selected).dtype() != DataType::Float32
                || graph.value(*indices).dtype() != DataType::Int64
            {
                return Err(unsupported(
                    node,
                    "whole-graph TopK requires FP32 scores, FP32 values and matched INT64 indices",
                ));
            }
            let k = if node.inputs().len() == 2 {
                let [k] = constant_i64(graph, node, 1)?
                    .as_slice()
                    .try_into()
                    .map_err(|_| unsupported(node, "TopK K must contain one element"))?;
                Some(k)
            } else {
                None
            };
            let constant_tail_start = constant_pad_tail(graph, *scores, &shape);
            let scores = bind_value(graph, &mut self.builder, &mut self.inputs.values, *scores)?;
            let (selected_value, index_value) = spec
                .emit_graph(
                    &mut self.builder,
                    &scores,
                    &shape,
                    k,
                    &expected,
                    constant_tail_start,
                    self.plan.subgroup,
                )
                .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(*selected, selected_value);
            self.inputs.values.insert(*indices, index_value);
            // Record the actual compiled domain of locally produced indices.
            if constant_tail_start.is_none() {
                self.scratch
                    .topk_index_limits
                    .insert(*indices, scores.shape()[3] as usize);
            }
            return Ok(true);
        }
        if node.is_default_domain()
            && node.op_type == "Split"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && !node.outputs().is_empty()
        {
            emit_graph_split(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                node,
                opset,
            )?;
            return Ok(true);
        }
        if node.is_default_domain()
            && node.op_type == "Pad"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let (Some(Some(input)), [Some(output)]) = (node.inputs().first(), node.outputs())
        {
            let shape = logical_shape(graph, *input)?;
            if shape.contains(&0) {
                if graph.value(*input).dtype() != DataType::Float32 {
                    return Err(unsupported(node, "empty Pad requires FP32 input"));
                }
                let result =
                    emit_pad(graph, &mut self.builder, node, None, &shape, *output, opset)?;
                self.inputs.values.insert(*output, result);
                return Ok(true);
            }
        }
        if node.is_default_domain()
            && node.op_type == "ConstantOfShape"
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(output)] = node.outputs()
        {
            let value = emit_static_fill(graph, &mut self.builder, node, *output)?;
            self.inputs.values.insert(*output, value);
            return Ok(true);
        }
        if let Some(&tail) = self.plan.tail_layouts.concats.get(&id) {
            let suffix = node.inputs()[1].expect("matched tail concat suffix");
            let output = node.outputs()[0].expect("matched tail concat output");
            let first = bind_value(graph, &mut self.builder, &mut self.inputs.values, tail)?;
            let second = bind_value(graph, &mut self.builder, &mut self.inputs.values, suffix)?;
            let result = crate::drift::tail_state::concat(
                &mut self.builder,
                &first,
                &second,
                tensor(graph, tail)?,
                tensor(graph, output)?,
            )?;
            self.inputs.values.insert(output, result);
            return Ok(true);
        }
        if let Some((src, view)) = half_layout::rotary_view(graph, node) {
            let value = bind_value(graph, &mut self.builder, &mut self.inputs.values, src)?;
            self.inputs.values.insert(view, value);
            self.scratch.rotary_views.insert(view);
            return Ok(true);
        }

        Ok(false)
    }
    fn operator(&mut self, id: NodeId) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let version = graph.effective_opset(node).unwrap_or(0);
        let runtime_gather = graph_batched_rows(graph, node, version)
            || node.is_default_domain()
                && node.op_type == "Gather"
                && node.overload.is_empty()
                && !node.has_runtime_artifact()
                && matches!(node.inputs(), [Some(data), Some(indices)]
                if matches!(
                    graph.value(*data).dtype(),
                    DataType::Float32
                        | DataType::Float16
                        | DataType::BFloat16
                        | DataType::Int64
                )
                    && graph.value(*indices).dtype() == DataType::Int64
                    && (matches!(
                        graph.value(*data).dtype(),
                        DataType::Float16 | DataType::BFloat16
                    ) || !graph.is_constant_initializer(*indices)
                        || !logical_shape(graph, *indices).is_ok_and(|shape| shape.is_empty())));
        let projection_view = node
            .inputs()
            .first()
            .copied()
            .flatten()
            .and_then(|id| self.scratch.projection_views.get(&id));
        let resize = self.scratch.deferred_resizes.remove(&id);
        let mut inputs = Vec::with_capacity(node.inputs().len());
        let operands = if (is_static_view(node) && !runtime_gather)
            || graph_dft(graph, node).is_some()
            || graph_reduction(graph, node).is_some()
            || is_graph_resize(graph, node)
        {
            // Slice, Reshape, Reduction, and Resize parameters are compiler facts, not GPU ports.
            &node.inputs()[..node.inputs().len().min(1)]
        } else {
            node.inputs()
        };
        let skip_in_place_data = matches!(
            node.outputs(),
            [Some(out_id)] if self.plan.in_place_scatter_outputs.contains(out_id)
        );
        for (index, slot) in operands.iter().enumerate() {
            if index == 0
                && let Some((_, source)) = &resize
            {
                inputs.push(source.clone());
                continue;
            }
            if index == 0 && skip_in_place_data {
                continue;
            }
            if index == 0
                && let Some((source, _)) = &projection_view
            {
                inputs.push(source.clone());
                continue;
            }
            if slot.is_none()
                && node.is_default_domain()
                && (node.op_type == "Clip"
                    || (node.op_type == "Gemm" && index == 2)
                    || (node.op_type == "RotaryEmbedding" && index == 3)
                    || (matches!(
                        node.op_type.as_str(),
                        "TensorScatter" | "Conv" | "ConvTranspose"
                    ) && index == 2))
            {
                continue;
            }
            let id = slot.ok_or_else(|| unsupported(node, "missing input slot"))?;
            if index == 1
                && node.is_default_domain()
                && node.op_type == "TensorScatter"
                && logical_shape(graph, id).is_ok_and(|shape| shape.contains(&0))
            {
                // Zero-length TensorScatter updates leave `past_cache` unchanged
                // and have no GPU tensor backing to bind.
                continue;
            }
            let index_source = (index == 1 && reads_scatter_index(graph, node, id))
                .then(|| self.scratch.broadcast_indices.get(&id))
                .flatten();
            let id = index_source
                .or_else(|| {
                    (index == 1)
                        .then(|| self.plan.direct_filters.get(&node.id()))
                        .flatten()
                })
                .or_else(|| self.plan.packed_update_casts.get(&id))
                .or_else(|| {
                    (node.is_default_domain() && node.op_type == "Conv" && matches!(index, 1 | 2))
                        .then(|| self.plan.half_conv_casts.get(&id))
                        .flatten()
                })
                .copied()
                .unwrap_or(id);
            if !self.inputs.chunked.contains_key(&id) {
                let mut value = bind_value(graph, &mut self.builder, &mut self.inputs.values, id)
                    .map_err(|error| unsupported(node, error))?;
                if node.op_type == "Transpose" && self.plan.flat_cache_layouts.contains_key(&id) {
                    // The transpose can read the contiguous row storage directly.
                    value = self.builder.reshape(&value, tensor(graph, id)?.shape())?;
                }
                inputs.push(value);
            }
        }
        let [Some(output)] = node.outputs() else {
            return Err(unsupported(node, "expected one tensor output"));
        };
        let expected = match self.plan.flat_cache_layouts.get(output) {
            Some(wire) => *wire,
            None => tensor(graph, *output)?,
        };
        let checked = if half_layout::indexed_rotary(graph, node) {
            let ids = node.input_values().collect::<Vec<_>>();
            let shapes = ids
                .iter()
                .map(|&id| logical_shape(graph, id))
                .collect::<Result<Vec<_>>>()?;
            if shapes[0] != logical_shape(graph, *output)? {
                return Err(unsupported(
                    node,
                    "RotaryEmbedding output shape must match the activation",
                ));
            }
            Some(
                crate::rotary::emit_packed_indexed(
                    &mut self.builder,
                    node,
                    version,
                    &inputs,
                    &shapes,
                    graph.value(*output).dtype(),
                    self.scratch.rotary_views.contains(&ids[0]),
                )
                .map_err(|e| unsupported(node, e))?,
            )
        } else if crate::packed_codecs::is_dequantize_gather(node, version) {
            let [Some(bank), Some(indices)] = node.inputs() else {
                return Err(unsupported(
                    node,
                    "expected compressed rows and signed indices",
                ));
            };
            let bank_shape = logical_shape(graph, *bank)?;
            let index_shape = logical_shape(graph, *indices)?;
            let facts = [
                TensorMetadata::new(graph.value(*bank).dtype(), &bank_shape, true),
                TensorMetadata::new(graph.value(*indices).dtype(), &index_shape, true),
            ];
            let (packed, indices, first_row) =
                match (self.inputs.chunked.get(bank), inputs.as_slice()) {
                    (Some((parts, first_row)), [indices]) => {
                        (parts.as_slice(), indices, *first_row)
                    }
                    (None, [packed, indices]) => (std::slice::from_ref(packed), indices, None),
                    _ => {
                        return Err(unsupported(
                            node,
                            "expected compressed row inputs and indices",
                        ));
                    }
                };
            Some(
                crate::packed_codecs::emit_graph_gather(
                    &mut self.builder,
                    node,
                    packed,
                    indices,
                    self.chunk_limit,
                    first_row,
                    self.inputs.compact.get(bank),
                    &facts,
                    graph.value(*output).dtype(),
                    &logical_shape(graph, *output)?,
                    expected,
                )
                .map_err(|error| unsupported(node, error))?,
            )
        } else if crate::packed_grouped::accepts_graph(node) {
            if graph.value(*output).dtype() != DataType::Float32 {
                return Err(unsupported(node, "packed projection requires FLOAT output"));
            }
            let ids = node.input_values().collect::<Vec<_>>();
            let shapes = ids
                .iter()
                .map(|&id| logical_shape(graph, id))
                .collect::<Result<Vec<_>>>()?;
            let facts = ids
                .iter()
                .zip(&shapes)
                .map(|(&id, shape)| TensorMetadata::new(graph.value(id).dtype(), shape, true))
                .collect::<Vec<_>>();
            let shared_down_vals = self
                .plan
                .fused_grouped_shared_downs
                .remove(&id)
                .map(|(sh, sh_k)| {
                    Ok::<_, nxrt_ep_api::EpError>((
                        bind_value(
                            graph,
                            &mut self.builder,
                            &mut self.inputs.values,
                            sh.activation,
                        )?,
                        bind_value(
                            graph,
                            &mut self.builder,
                            &mut self.inputs.values,
                            sh.weights,
                        )?,
                        bind_value(
                            graph,
                            &mut self.builder,
                            &mut self.inputs.values,
                            sh.gate_scalar,
                        )?,
                        sh_k,
                    ))
                })
                .transpose()?;
            let shared_down = shared_down_vals.as_ref().map(|(sx, sw, sg, sh_k)| {
                crate::packed_grouped::FusedSharedDown {
                    x: sx,
                    weights: sw,
                    gate_scalar: sg,
                    k: *sh_k,
                }
            });
            let (value, status) = crate::packed_grouped::emit_graph(
                &mut self.builder,
                node,
                &inputs,
                &facts,
                &logical_shape(graph, *output)?,
                expected,
                self.plan.subgroup,
                ids.get(2)
                    .and_then(|id| self.scratch.topk_index_limits.get(id))
                    .copied(),
                shared_down,
                None,
            )
            .map_err(|error| unsupported(node, error))?;
            self.scratch.failed.extend(status);
            self.inputs.values.insert(*output, value);
            return Ok(());
        } else if runtime_gather
            && let [Some(data), Some(indices)] = node.inputs()
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            Some(
                crate::gather::emit_checked(
                    &mut self.builder,
                    node,
                    version,
                    &inputs,
                    &[
                        logical_shape(graph, *data)?,
                        logical_shape(graph, *indices)?,
                    ],
                    graph.value(*data).dtype(),
                    &logical_shape(graph, *output)?,
                    expected,
                )
                .map_err(|error| unsupported(node, error))?,
            )
        } else if crate::gather_elements::is_gather_elements(node, version)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(data), Some(indices)] = node.inputs()
            && matches!(
                graph.value(*data).dtype(),
                DataType::Float32 | DataType::Int64
            )
            && graph.value(*indices).dtype() == DataType::Int64
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            let shape = logical_shape(graph, *indices)?;
            if shape != logical_shape(graph, *output)? {
                return Err(unsupported(
                    node,
                    "GatherElements output shape differs from indices",
                ));
            }
            Some(
                crate::gather_elements::emit_checked(
                    &mut self.builder,
                    node,
                    &inputs,
                    &logical_shape(graph, *data)?,
                    &shape,
                    graph.value(*data).dtype(),
                    expected,
                )
                .map_err(|error| unsupported(node, error))?,
            )
        } else if graph_indexed_scatter(graph, node, version)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(data), Some(indices), Some(updates)] = node.inputs()
            && matches!(
                graph.value(*data).dtype(),
                DataType::Float32
                    | DataType::Float16
                    | DataType::BFloat16
                    | DataType::Float8E4M3FN
                    | DataType::Int64
            )
            && graph.value(*indices).dtype() == DataType::Int64
            && graph.value(*updates).dtype() == graph.value(*data).dtype()
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            let shape = logical_shape(graph, *data)?;
            if shape != logical_shape(graph, *output)? {
                return Err(unsupported(
                    node,
                    "ScatterElements output shape differs from data",
                ));
            }
            let update_shape = logical_shape(graph, *updates)?;
            let (index_source, index_shape) = if node.op_type == "ScatterND" {
                let indices_shape = logical_shape(graph, *indices)?;
                if indices_shape != [update_shape[0], 1] || update_shape[1..] != shape[1..] {
                    return Err(unsupported(
                        node,
                        "ScatterND row updates must match the data suffix",
                    ));
                }
                // INT64 indices are flat pairs of words. Only the shader's
                // logical strides change, including for a rank-one destination.
                let mut view = vec![1; shape.len()];
                view[0] = update_shape[0];
                (*indices, view)
            } else {
                if logical_shape(graph, *indices)? != update_shape {
                    return Err(unsupported(
                        node,
                        "ScatterElements indices must match updates",
                    ));
                }
                let source = self
                    .scratch
                    .broadcast_indices
                    .get(indices)
                    .copied()
                    .unwrap_or(*indices);
                (source, logical_shape(graph, source)?)
            };
            let axis = crate::scatter::elements_axis(node, shape.len())
                .ok_or_else(|| unsupported(node, "invalid ScatterElements axis"))?;
            // Equal index sources, geometry and axes encounter the same
            // invalid indices even when the updates and data values differ.
            let report_invalid = self.scratch.checked_scatter_indices.insert((
                index_source,
                axis,
                shape.clone(),
                update_shape.clone(),
            ));
            let (value, status) = if self.plan.in_place_scatter_outputs.contains(output) {
                crate::scatter::emit_checked_in_place(
                    &mut self.builder,
                    node,
                    version,
                    &inputs[0],
                    &inputs[1],
                    &[shape, index_shape, update_shape],
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    self.plan.packed_update_casts.contains_key(updates),
                )
            } else {
                crate::scatter::emit_checked(
                    &mut self.builder,
                    node,
                    version,
                    &inputs,
                    &[shape, index_shape, update_shape],
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    self.plan.packed_update_casts.contains_key(updates),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            if let Some(status) = status {
                Some((value, status))
            } else {
                self.inputs.values.insert(*output, value);
                return Ok(());
            }
        } else if crate::scatter::is_tensor_scatter(node, version)
            && node.overload.is_empty()
            && !node.has_runtime_artifact()
            && let [Some(data), Some(updates)] | [Some(data), Some(updates), _] = node.inputs()
            && matches!(
                graph.value(*data).dtype(),
                DataType::Float32
                    | DataType::Float16
                    | DataType::BFloat16
                    | DataType::Float8E4M3FN
                    | DataType::Int64
            )
            && graph.value(*updates).dtype() == graph.value(*data).dtype()
            && graph.value(*output).dtype() == graph.value(*data).dtype()
        {
            let write_indices_id = node.inputs().get(2).copied().flatten();
            if write_indices_id.is_some_and(|idx| graph.value(idx).dtype() != DataType::Int64) {
                return Err(unsupported(
                    node,
                    "TensorScatter write_indices must be INT64",
                ));
            }
            let shape = logical_shape(graph, *data)?;
            if shape != logical_shape(graph, *output)? {
                return Err(unsupported(
                    node,
                    "TensorScatter output shape differs from past_cache",
                ));
            }
            let update_shape = logical_shape(graph, *updates)?;
            if update_shape.len() != shape.len() {
                return Err(unsupported(
                    node,
                    "TensorScatter update rank must match past_cache rank",
                ));
            }
            let index_shape = write_indices_id
                .map(|idx| logical_shape(graph, idx))
                .transpose()?;
            let (axis, circular) = crate::scatter::tensor_scatter_axis_mode(node, shape.len())
                .ok_or_else(|| unsupported(node, "invalid TensorScatter axis or mode"))?;
            if update_shape[axis] == 0 {
                if shape
                    .iter()
                    .zip(&update_shape)
                    .enumerate()
                    .any(|(d, (a, b))| d != axis && a != b)
                    || index_shape.as_deref().is_some_and(|idx| idx != [shape[0]])
                {
                    return Err(unsupported(
                        node,
                        "TensorScatter zero-length update shape or write_indices mismatch",
                    ));
                }
                self.inputs.values.insert(*output, inputs[0].clone());
                return Ok(());
            }
            let report_invalid = write_indices_id.is_some_and(|idx| {
                self.scratch.checked_tensor_scatter_indices.insert((
                    idx,
                    TensorScatterBounds {
                        capacity: shape[axis],
                        sequence: update_shape[axis],
                        circular,
                    },
                ))
            });
            let (value, status) = if self.plan.in_place_scatter_outputs.contains(output) {
                let upd_val = &inputs[0];
                let idx_val = write_indices_id.map(|_| &inputs[1]);
                crate::scatter::emit_tensor_scatter_checked_in_place(
                    &mut self.builder,
                    node,
                    upd_val,
                    idx_val,
                    &shape,
                    &update_shape,
                    index_shape.as_deref(),
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    self.plan.packed_update_casts.contains_key(updates),
                )
            } else {
                let data_val = &inputs[0];
                let upd_val = &inputs[1];
                let idx_val = write_indices_id.map(|_| &inputs[2]);
                crate::scatter::emit_tensor_scatter_checked(
                    &mut self.builder,
                    node,
                    data_val,
                    upd_val,
                    idx_val,
                    &shape,
                    &update_shape,
                    index_shape.as_deref(),
                    graph.value(*data).dtype(),
                    expected,
                    report_invalid,
                    self.plan.packed_update_casts.contains_key(updates),
                )
            }
            .map_err(|error| unsupported(node, error))?;
            if let Some(status) = status {
                Some((value, status))
            } else {
                self.inputs.values.insert(*output, value);
                return Ok(());
            }
        } else {
            None
        };
        let mut destination = *output;
        let result = if self.plan.subgroup
            && node.op_type == "Resize"
            && let [x] = inputs.as_slice()
            && let Some(consumer) = doubled_conv(graph, node, *output)
            && self.plan.selection.upgrade(
                selection::Candidate::new(consumer, [id]),
                &mut self.plan.skipped_views,
                || enabled!(DriftResizeConv, api),
            ) {
            self.scratch
                .deferred_resizes
                .insert(consumer, (node, x.clone()));
            return Ok(());
        } else if let Some((resize, _)) = resize {
            let mut fused = false;
            let value = emit_spatial_conv(
                graph,
                &mut self.builder,
                node,
                &inputs,
                *output,
                self.plan.subgroup,
                Some((resize, &mut fused)),
            )?;
            if fused {
                committed!(DriftResizeConv, api);
            }
            value
        } else if let Some((value, status)) = checked {
            self.scratch.failed.push(status);
            value
        } else if let [x, scale, bias] = inputs.as_slice()
            && node.is_default_domain()
            && let Some(eps) = graph_channel_norm(graph, node, version)
        {
            let (result, fused) = group::lower(
                graph,
                node,
                &mut self.builder,
                [x, scale, bias],
                eps,
                self.plan.subgroup,
                |activation| {
                    upgrade!(
                        DriftGroupSwish,
                        api,
                        self.plan.selection,
                        self.plan.skipped_views,
                        id,
                        [activation.id],
                        [activation.output]
                    )
                },
            )?;
            if let Some(activation) = fused {
                destination = activation.output;
            }
            result
        } else {
            emit(
                graph,
                &mut self.builder,
                node,
                &inputs,
                *output,
                self.plan.subgroup,
                projection_view.map(|(_, layout)| *layout),
            )?
        };
        if result.shape() != expected.shape() {
            return Err(unsupported(
                node,
                format!(
                    "Drift inferred {:?}, graph declares {:?}",
                    result.shape(),
                    expected.shape()
                ),
            ));
        }
        self.inputs.values.insert(destination, result);

        Ok(())
    }
    fn finish(self) -> Result<Program> {
        let Self {
            plan,
            inputs,
            mut builder,
            scratch,
            device_info,
            ..
        } = self;
        let plan::LoweringPlan {
            graph,
            tail_layouts,
            ..
        } = plan;
        let bindings::Inputs {
            mut values,
            bindings,
            row_bindings,
            ..
        } = inputs;
        let Scratch {
            failed,
            checked_tensor_scatter_indices,
            ..
        } = scratch;
        let mut outputs = graph
            .outputs()
            .iter()
            .map(|&id| {
                let value = bind_value(graph, &mut builder, &mut values, id)?;
                if let Some(wire) = tail_layouts.outputs.get(&id) {
                    return builder.reshape(&value, wire.shape());
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>>>()?;
        let index_status = GraphIndexStatus {
            checked: !failed.is_empty(),
            tensor_scatter_inputs: checked_tensor_scatter_indices
                .into_iter()
                .filter_map(|(value, bounds)| {
                    graph
                        .inputs()
                        .iter()
                        .position(|&input| input == value)
                        .map(|slot| (slot, bounds))
                })
                .collect(),
        };
        outputs.extend(combine_index_status(
            &mut builder,
            failed,
            device_info.max_buffer_arguments,
        )?);
        let resident_initializers = graph
            .initializers()
            .iter()
            .filter(|(id, weight)| {
                matches!(weight, WeightRef::Inline(_))
                    && !graph.inputs().contains(id)
                    && values.contains_key(id)
            })
            .count();
        Ok(Program {
            builder,
            outputs,
            index_status,
            bindings,
            row_bindings,
            resident_initializers,
        })
    }
}
