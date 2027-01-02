use super::*;
impl Emitter<'_, '_> {
    pub(super) fn rotary(
        &mut self,
        id: NodeId,
        layout: crate::drift::rotary_layout::RotaryLayout,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let node = graph.node(id);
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
        let available = layout.rms.is_none()
            || (self.plan.subgroup && crate::drift::builder::supports_x(self.device_info, 32));
        let result = if available && (selected || enabled!(DriftRotaryLayout, api)) {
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
            committed!(DriftRotaryLayout, api);
            result
        } else {
            fixed::rotary::separate(
                &mut self.builder,
                &layout,
                &input,
                &cos,
                &sin,
                rms_scale.as_ref(),
                output,
            )
            .map_err(|e| unsupported(node, e))?
        };
        self.inputs.values.insert(layout.output, result);
        Ok(())
    }

    pub(super) fn padded_topk(
        &mut self,
        id: NodeId,
        op: fixed::banks::PaddedTopK,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let Some(threads) = op
            .threads(self.device_info)
            .filter(|_| self.plan.subgroup && (selected || dispatch!(DriftPaddedTopK, api)))
        else {
            return Err(unsupported(
                graph.node(id),
                "PaddedTopK needs the enabled 32-lane kernel, at least 128 threads and shared sort storage. Recompile the original Pad and TopK graph on this device",
            ));
        };
        let scores = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.scores)?;
        let (values, indices) = crate::top_k::emit_padded(
            &mut self.builder,
            &scores,
            op.width as i32,
            op.k as i32,
            op.largest != 0,
            op.fill_bits as u32,
            threads,
        )?;
        self.inputs.values.insert(op.values, values);
        self.inputs.values.insert(op.indices, indices);
        Ok(())
    }

    pub(super) fn router(
        &mut self,
        id: NodeId,
        router: fixed::banks::Router,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let node = graph.node(id);
        let (channels, k) = router.geometry(graph).ok_or_else(|| {
            unsupported(
                node,
                "invalid normalized TopK geometry or denominator floor",
            )
        })?;
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, 32)
            || !(selected || enabled!(DriftRouter, api))
        {
            return Err(unsupported(
                node,
                "NormalizedRouter requires the enabled 32-lane router kernel. Recompile the standard routing graph on this device",
            ));
        }
        let scores = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            router.scores,
        )?;
        let pair =
            crate::top_k::emit_router(&mut self.builder, &scores, channels, k, router.floor)?;
        committed!(DriftRouter, api);
        self.inputs.values.insert(router.weights, pair[0].clone());
        self.inputs.values.insert(router.indices, pair[1].clone());
        self.scratch
            .topk_index_limits
            .insert(router.indices, channels);
        Ok(())
    }

    pub(super) fn routed_expert(&mut self, op: fixed::compound::Expert) -> Result<()> {
        let graph = self.revision.graph();
        let node = &op.bank;
        if (op.shared.is_some()
            && (!self.plan.subgroup
                || !crate::packed_grouped::supports_shared(
                    self.device_info,
                    node.attr("mixture_selections")
                        .and_then(|v| v.as_int())
                        .unwrap_or_default(),
                )))
            || op.route.as_ref().is_some_and(|r| {
                !self.plan.subgroup
                    || !crate::packed_grouped::supports_router(self.device_info, r.tokens)
            })
        {
            return Err(unsupported(
                node,
                format!(
                    "fused expert needs subgroup execution and sufficient threadgroup storage (subgroup={}, X limit={}, bytes={}). Recompile the source graph for this device to select separate projections",
                    self.plan.subgroup,
                    self.device_info.max_group_size[0].min(self.device_info.max_threads_per_group),
                    self.device_info.max_workgroup_bytes,
                ),
            ));
        }
        let [Some(output)] = node.outputs() else {
            return Err(unsupported(node, "expected one tensor output"));
        };
        let expected = match self.plan.flat_cache_layouts.get(output) {
            Some(wire) => *wire,
            None => tensor(graph, *output)?,
        };
        let ids = node.input_values().collect::<Vec<_>>();
        let mut shapes = ids
            .iter()
            .map(|&vid| logical_shape(graph, vid))
            .collect::<Result<Vec<_>>>()?;
        if let Some(r) = &op.route {
            let tokens = r.tokens;
            shapes[2] = vec![tokens, r.k];
            shapes[5] = vec![tokens, r.k];
        }
        let facts = ids
            .iter()
            .zip(&shapes)
            .enumerate()
            .map(|(i, (&v, s))| {
                TensorMetadata::new(
                    if i == 2 && op.route.is_some() {
                        DataType::Int64
                    } else {
                        graph.value(v).dtype()
                    },
                    s,
                    true,
                )
            })
            .collect::<Vec<_>>();
        let scores = op
            .route
            .as_ref()
            .map(|r| bind_value(graph, &mut self.builder, &mut self.inputs.values, r.scores))
            .transpose()?;
        let mut pg_inputs = Vec::with_capacity(ids.len());
        for (slot_idx, &vid) in ids.iter().enumerate() {
            if let Some(s) = &scores
                && matches!(slot_idx, 2 | 5)
            {
                pg_inputs.push(s.clone());
            } else {
                pg_inputs.push(
                    bind_value(graph, &mut self.builder, &mut self.inputs.values, vid)
                        .map_err(|error| unsupported(node, error))?,
                );
            }
        }
        let shared_down_vals = op
            .shared
            .map(|sh| {
                let sh_k = sh.k;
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
            self.device_info,
            None,
            shared_down,
            op.route
                .as_ref()
                .zip(scores.as_ref())
                .map(|(router, scores)| crate::packed_grouped::FusedRouter {
                    scores,
                    channels: router.channels,
                    k: router.k,
                    floor: router.floor,
                }),
        )
        .map_err(|error| unsupported(node, error))?;
        self.scratch.check_routes(graph, ids[2], status);
        self.inputs.values.insert(*output, value);
        Ok(())
    }

    pub(super) fn permuted_gate(&mut self, op: fixed::PermutedGate, selected: bool) -> Result<()> {
        let graph = self.revision.graph();
        let fixed::PermutedGate {
            source,
            data,
            output,
            ..
        } = op;
        let [groups, channels, width] = op
            .geometry(graph)
            .ok_or_else(|| invalid("invalid permuted gate geometry"))?;
        let data = bind_value(graph, &mut self.builder, &mut self.inputs.values, data)?;
        let gate = bind_value(graph, &mut self.builder, &mut self.inputs.values, source)?
            .storage_view()?;
        let wire = tensor(graph, output)?;
        let heads = groups * channels;
        let internal = Tensor::new([1, 1, heads, width], Scalar::F32)?;
        let data = self.builder.reshape(&data, internal.shape())?;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if !selected && !enabled!(DriftPermutedGate, api) {
            let grouped = self.builder.reshape(&gate, [1, groups, channels, width])?;
            let swapped = self.builder.transpose(&grouped, [0, 2, 1, 3])?;
            let view = self.builder.reshape(&swapped, internal.shape())?;
            let activated = self.builder.unary(Unary::Sigmoid, &view)?;
            let result = self.builder.binary(Binary::Mul, &data, &activated)?;
            self.inputs
                .values
                .insert(output, self.builder.reshape(&result, wire.shape())?);
            return Ok(());
        }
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
        committed!(DriftPermutedGate, api);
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
        Ok(())
    }
}
