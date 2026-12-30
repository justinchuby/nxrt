use super::*;
impl Emitter<'_, '_> {
    pub(super) fn causal_conv(
        &mut self,
        id: NodeId,
        token: Option<plan::TokenMajorConv>,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let opset = graph.effective_opset(node).unwrap_or(0);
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
        if let Some(plan::TokenMajorConv {
            src: src_val,
            out: out_val,
            valid_present: valid_pair,
        }) = token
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
                    let target_shape =
                        if let Some(layout) = self.plan.recurrent_layouts.get(&present_target) {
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
            return Ok(());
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
                conv_part_reshape(graph, part, width)
                    .filter(|&(_, output, _)| self.plan.l2_sources.contains(&output))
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
        if parts.is_some() {
            self.revision
                .upgrade(&self.plan.selection, id, private::Kind::ConvChannelParts)?;
        }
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
                if let Some(output) = part_norm.and_then(|(_, outputs)| outputs.get(index).copied())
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
        Ok(())
    }

    pub(super) fn recurrence(&mut self, id: NodeId, payload: plan::Recurrence) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let opset = graph.effective_opset(node).unwrap_or(0);
        let spec = crate::linear_attention::Spec::parse(node, opset)
            .map_err(|error| unsupported(node, error))?;
        if !recurrence_ports_have_dtype(graph, node, |dtype| dtype == DataType::Float32) {
            return Err(unsupported(
                node,
                "whole-graph recurrence requires FP32 ports",
            ));
        }
        let conv_la_fusion = payload.fused_conv_la;
        if conv_la_fusion.is_none()
            && let Some(&[(q, q_epsilon, q_out), (k, k_epsilon, k_out)]) =
                payload.paired_recurrent_l2.as_ref()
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
        let fused_plan = payload.fused_recurrent_gates;
        let valid_plan = payload.la_valid_tokens;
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
        let la_rms_fusion = payload.fused_la_gated_rms;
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
                let raw = bind_value(graph, &mut self.builder, &mut self.inputs.values, cf.conv_x)?;
                self.builder.reshape(&raw, [1, 1, 1, cf.channels])?
            };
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
        Ok(())
    }
}
