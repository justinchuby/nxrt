use super::*;
impl Emitter<'_, '_> {
    pub(super) fn causal_conv(&mut self, id: NodeId, spec: crate::causal_conv::Spec) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        if half_causal::matches(graph, node) {
            half_causal::emit(
                graph,
                node,
                &spec,
                &mut self.builder,
                &mut self.inputs.values,
            )?;
            return Ok(());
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
        let inputs = node
            .inputs()
            .iter()
            .map(|slot| {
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
        let results = spec
            .emit_graph(&mut self.builder, &inputs, &shapes, None, false, None)
            .map_err(|error| unsupported(node, error))?;
        for (id, value) in node.output_values().zip(results) {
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
        Ok(())
    }

    pub(super) fn state_conv(&mut self, id: NodeId, op: fixed::sequence::Conv) -> Result<()> {
        let g = self.revision.graph();
        let n = g.node(id);
        let mut bind = |v| bind_value(g, &mut self.builder, &mut self.inputs.values, v);
        let mut inputs = op
            .parent
            .inputs()
            .iter()
            .map(|v| v.map(&mut bind).transpose())
            .collect::<Result<Vec<_>>>()?;
        let valid = op.valid.map(bind).transpose()?;
        // Producers can expose a pending reshape. Request the declared
        // full row, keeping the original allocation when it already fits.
        if op.prefix {
            let full = tensor(g, n.inputs()[0].unwrap())?.shape();
            inputs[0] = Some(self.builder.reshape(inputs[0].as_ref().unwrap(), full)?);
        }
        if op.token_parts.is_some()
            && n.input_values().count() + n.output_values().count()
                > self.device_info.max_buffer_arguments as usize
        {
            return Err(unsupported(
                n,
                "partitioned token-major convolution exceeds the device buffer argument limit. Recompile the source graph for this device",
            ));
        }
        if op.parts.is_some() && self.device_info.max_buffer_arguments < 8 {
            return Err(unsupported(
                n,
                "ConvChannelParts needs eight buffer arguments. Recompile the source graph for this device",
            ));
        }
        let norms = op.paired_norms(g, n, self.plan.subgroup, self.device_info);
        let mut results = if op.token {
            op.spec.emit_graph_token_major(
                &mut self.builder,
                inputs[0].as_ref().unwrap(),
                inputs[1].as_ref().unwrap(),
                inputs.get(2).and_then(Option::as_ref),
                inputs.get(3).and_then(Option::as_ref),
                valid.as_ref(),
                &op.shapes,
                op.token_parts,
            )
        } else {
            op.spec.emit_graph(
                &mut self.builder,
                &inputs,
                &op.shapes,
                op.parts,
                op.prefix,
                norms,
            )
        }
        .map_err(|e| unsupported(n, e))?
        .into_iter();
        for (index, v) in n.output_values().enumerate() {
            let result = results
                .next()
                .ok_or_else(|| unsupported(n, "missing convolution result"))?;
            if norms.is_some() && index < 2 {
                // Only the adjacent typed attention reads these private heads.
                self.scratch.normalized.insert(v, result);
                continue;
            }
            let layout = self
                .plan
                .recurrent_layouts
                .get(&v)
                .copied()
                .unwrap_or(tensor(g, v)?);
            let result = if result.shape() == layout.shape() {
                result
            } else {
                self.builder.reshape(&result, layout.shape())?
            };
            self.inputs.values.insert(v, result);
        }
        Ok(())
    }
    pub(super) fn recurrence(
        &mut self,
        id: NodeId,
        spec: crate::linear_attention::Spec,
        state: Option<fixed::sequence::State>,
    ) -> Result<()> {
        let graph = if state.is_some() {
            self.revision.graph()
        } else {
            self.plan.graph
        };
        let node = state
            .as_ref()
            .map_or_else(|| graph.node(id), |op| &op.parent);
        if !recurrence_ports_have_dtype(graph, node, |dtype| dtype == DataType::Float32) {
            return Err(unsupported(
                node,
                "whole-graph recurrence requires FP32 ports",
            ));
        }
        let conv_la_fusion = state.as_ref().and_then(|op| op.convolution.as_ref());
        let mut normalized = None;
        if conv_la_fusion.is_none()
            && let Some([q_epsilon, k_epsilon]) = state.as_ref().and_then(|op| op.pair)
        {
            let q = node.inputs()[0].unwrap();
            let k = node.inputs()[1].unwrap();
            if let (Some(a), Some(b)) = (
                self.scratch.normalized.remove(&q),
                self.scratch.normalized.remove(&k),
            ) {
                normalized = Some([a, b]);
            } else {
                let target = tensor(graph, q)?;
                let q = bind_value(graph, &mut self.builder, &mut self.inputs.values, q)?;
                let k = bind_value(graph, &mut self.builder, &mut self.inputs.values, k)?;
                let heads = target.shape()[2] as u32;
                let rows = target.shape()[1] as u32;
                // A pending split into 128-channel heads can be addressed
                // directly in token-major storage, independently per port.
                let flat = target.shape()[2]
                    .checked_mul(128)
                    .map(|width| [1, 1, target.shape()[1], width]);
                let q_storage = q.storage_view()?;
                let k_storage = k.storage_view()?;
                let q_flat = Some(q_storage.shape()) == flat;
                let k_flat = Some(k_storage.shape()) == flat;
                let q = if q_flat { q_storage } else { q };
                let k = if k_flat { k_storage } else { k };
                let shader = paired_l2_normalize(q_epsilon, k_epsilon, q_flat, k_flat);
                // SAFETY: each 32-thread group reads one complete head and
                // writes to disjoint channel slices of exactly one port.
                let outputs = unsafe {
                    self.builder.shader(
                        &shader,
                        &[(c"q", &q), (c"k", &k)],
                        &[(c"q_out", target), (c"k_out", target)],
                        Some([heads * 32, rows, 2]),
                        Some([32, 1, 1]),
                    )
                }?;
                normalized = Some(
                    outputs
                        .try_into()
                        .map_err(|_| unsupported(node, "expected two normalized heads"))?,
                );
            }
        }
        let fused_plan = state.as_ref().and_then(|op| op.gates.as_ref());
        let valid_plan = state.as_ref().and_then(|op| op.valid);
        let shapes = if let Some(op) = &state {
            op.shapes.clone()
        } else {
            node.inputs()
                .iter()
                .map(|slot| {
                    slot.map(|id| logical_shape(graph, id))
                        .transpose()
                        .map(Option::unwrap_or_default)
                })
                .collect::<Result<Vec<_>>>()?
        };
        let inputs = node
            .inputs()
            .iter()
            .enumerate()
            .map(|(slot, slot_id)| {
                if conv_la_fusion.is_some() && slot < 3 {
                    return Ok(None);
                }
                if slot < 2
                    && let Some(pair) = &normalized
                {
                    let layout = wire_shape(&shapes[slot])
                        .ok_or_else(|| unsupported(node, "bad normalized shape"))?;
                    return self.builder.reshape(&pair[slot], layout).map(Some);
                }
                (*slot_id)
                    .map(|id| bind_value(graph, &mut self.builder, &mut self.inputs.values, id))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let valid_tokens_val = valid_plan
            .map(|vt_id| bind_value(graph, &mut self.builder, &mut self.inputs.values, vt_id))
            .transpose()?;
        let (spec, output_ids) = spec.graph_outputs(graph, node);
        let outputs = output_ids
            .iter()
            .copied()
            .map(|id| {
                if Some(id) == node.outputs()[0]
                    && let Some(op) = &state
                    && op.rms.is_some()
                {
                    let layout = wire_shape(&op.output)
                        .ok_or_else(|| unsupported(node, "invalid recurrent output shape"))?;
                    return Ok((op.output.clone(), Tensor::new(layout, Scalar::F32)?));
                }
                let wire = match self.plan.recurrent_layouts.get(&id) {
                    Some(wire) => *wire,
                    None => tensor(graph, id)?,
                };
                Ok((logical_shape(graph, id)?, wire))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut transposes = [4, 5].map(|slot| {
            node.inputs()
                .get(slot)
                .copied()
                .flatten()
                .and_then(|id| self.scratch.gate_transposes.get(&id))
                .copied()
        });
        let fused_gates = if let Some(plan) = fused_plan {
            if let Some(t) = plan.transpose[0] {
                transposes[0] = Some(t);
            }
            if let Some(t) = plan.transpose[1] {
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
                gate_offsets: plan.offsets,
            })
        } else {
            None
        };
        let la_rms_fusion = state.as_ref().and_then(|op| op.rms.as_ref());
        let y = node.outputs()[0].unwrap();
        let fused_gated_rms = if let Some(fusion) = la_rms_fusion {
            let gn_shape = logical_shape(graph, y)?;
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
                let gn_t = tensor(graph, y)?;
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
                epsilon: fusion.epsilon,
            })
        } else {
            None
        };
        let fused_conv = if let Some(cf) = conv_la_fusion {
            let raw = bind_value(graph, &mut self.builder, &mut self.inputs.values, cf.conv_x)?;
            let words = raw
                .shape()
                .into_iter()
                .try_fold(1i32, i32::checked_mul)
                .ok_or_else(|| unsupported(node, "convolution input too large"))?;
            let conv_x = self.builder.reshape(&raw, [1, 1, 1, words])?;
            let raw_w = bind_value(graph, &mut self.builder, &mut self.inputs.values, cf.conv_w)?;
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
        let value_view = if let Some(cf) = conv_la_fusion {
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
        if la_rms_fusion.is_some() {
            let mut iter = output_ids.into_iter().zip(results);
            if let Some((out0_id, out0_val)) = iter.next() {
                let target_shape = tensor(graph, y)?.shape();
                let reshaped = self.builder.reshape(&out0_val, target_shape)?;
                self.inputs.values.insert(out0_id, reshaped);
            }
            self.inputs.values.extend(iter);
        } else {
            self.inputs
                .values
                .extend(output_ids.into_iter().zip(results));
        }
        Ok(())
    }
}
