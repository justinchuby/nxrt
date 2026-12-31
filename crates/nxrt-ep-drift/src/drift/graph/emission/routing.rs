use super::*;
impl Emitter<'_, '_> {
    pub(super) fn rotary(
        &mut self,
        id: NodeId,
        layout: crate::drift::rotary_layout::RotaryLayout,
    ) -> Result<()> {
        let graph = self.plan.graph;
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
        Ok(())
    }

    pub(super) fn router(&mut self, router: RouterProjection) -> Result<()> {
        let graph = self.plan.graph;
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
        Ok(())
    }

    pub(super) fn routed_expert(
        &mut self,
        id: NodeId,
        router: RouterProjection,
        down: Option<(Q8ScalarGate, usize)>,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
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
        let shared_down_vals = down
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
