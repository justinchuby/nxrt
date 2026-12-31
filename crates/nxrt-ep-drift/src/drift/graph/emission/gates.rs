use super::*;
impl Emitter<'_, '_> {
    pub(super) fn packed_swi_glu(&mut self, pair: fixed::Packed, selected: bool) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let matrix = pair
            .matrix(graph)
            .ok_or_else(|| invalid("packed SwiGLU requires two matching Q4_0 or Q8_0 banks"))?;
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
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, 32)
            || !(selected || enabled!(DriftPackedSwiGlu, api))
        {
            let mut project = |id, weights: &Value| {
                crate::packed_matmul::emit_matrix(
                    &mut self.builder,
                    &matrix,
                    &activation,
                    weights,
                    &input_shape,
                    (DataType::Uint8, &logical_shape(graph, id)?),
                    &output_shape,
                    self.plan.subgroup,
                    false,
                    None,
                    None,
                    None,
                )
            };
            let gate = project(pair.gate_weights, &gate_weights)?;
            let up = project(pair.up_weights, &up_weights)?;
            let sigmoid = self.builder.unary(Unary::Sigmoid, &gate)?;
            let swish = self.builder.binary(Binary::Mul, &gate, &sigmoid)?;
            let result = self.builder.binary(Binary::Mul, &swish, &up)?;
            self.inputs.values.insert(pair.output, result);
            return Ok(());
        }
        committed!(DriftPackedSwiGlu, api);
        let result = crate::packed_matmul::emit_graph_packed_swiglu(
            &mut self.builder,
            &matrix,
            &activation,
            &gate_weights,
            &up_weights,
            &input_shape,
            &output_shape,
        )?;
        self.inputs.values.insert(pair.output, result);
        Ok(())
    }

    pub(super) fn gated_projection(&mut self, gated: Q8ScalarGate) -> Result<()> {
        let graph = self.plan.graph;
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
        Ok(())
    }

    pub(super) fn input_gate(&mut self, id: NodeId, ig: Q8VectorInputGate) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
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
        Ok(())
    }

    pub(super) fn gated_norm(
        &mut self,
        id: NodeId,
        fusion: fixed::GatedNorm,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let node = graph.node(id);
        let shape = logical_shape(graph, fusion.input)?;
        let scale_shape = logical_shape(graph, fusion.scale)?;
        let layout = fusion
            .layout(graph)
            .ok_or_else(|| unsupported(node, "invalid gated RMS layout"))?;
        let spec =
            crate::layer_normalization::Spec::last_axis_fp32_rms(shape.len(), fusion.epsilon)
                .ok_or_else(|| unsupported(node, "invalid gated RMS attributes"))?;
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
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, 32)
            || !(selected || enabled!(DriftGatedRms, api))
        {
            let gate = match layout {
                fixed::GateLayout::Direct => gate,
                fixed::GateLayout::Permuted {
                    groups,
                    channels,
                    width,
                    offset,
                } => {
                    let gate = if matches!(gate.shape(), [1, 1, 1, _]) {
                        self.builder.slice(
                            &gate,
                            [0, 0, 0, offset],
                            [1, 1, 1, offset + groups * channels * width],
                            [1; 4],
                        )?
                    } else {
                        gate
                    };
                    let grouped = self.builder.reshape(&gate, [1, groups, channels, width])?;
                    let swapped = self.builder.transpose(&grouped, [0, 2, 1, 3])?;
                    self.builder.reshape(&swapped, input.shape())?
                }
            };
            let norm = spec.emit_graph_rms(
                &mut self.builder,
                &input,
                &scale,
                &retained_axes(&shape),
                self.plan.subgroup,
            )?;
            let sigmoid = self.builder.unary(Unary::Sigmoid, &gate)?;
            let out = self.builder.binary(Binary::Mul, &norm, &sigmoid)?;
            self.inputs.values.insert(fusion.output, out);
            return Ok(());
        }
        committed!(DriftGatedRms, api);
        let (gate, gate_read) = if let fixed::GateLayout::Permuted {
            groups,
            channels,
            width,
            offset,
        } = layout
        {
            let heads = groups * channels;
            let layout = [1, 1, heads, width];
            if input.shape() != layout {
                return Err(unsupported(
                    node,
                    "permuted gated RMS requires a single row of heads",
                ));
            }
            let gate = gate.storage_view()?;
            let slice_off = offset / 4;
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
        Ok(())
    }

    pub(super) fn snake(&mut self, op: snake::Snake, selected: bool) -> Result<()> {
        let graph = self.revision.graph();
        let [x, a, b] = [op.x, op.alpha, op.gain]
            .map(|v| bind_value(graph, &mut self.builder, &mut self.inputs.values, v));
        let (x, a, b) = (x?, a?, b?);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let result = if selected || dispatch!(DriftSnake, api) {
            snake::emit(&mut self.builder, [x, a, b], tensor(graph, op.output)?)?
        } else {
            let phase = self.builder.binary(Binary::Mul, &x, &a)?;
            let wave = self.builder.unary(Unary::Sin, &phase)?;
            let square = self.builder.binary(Binary::Mul, &wave, &wave)?;
            let scaled = self.builder.binary(Binary::Mul, &square, &b)?;
            self.builder.binary(Binary::Add, &x, &scaled)?
        };
        self.inputs.values.insert(op.output, result);
        Ok(())
    }

    pub(super) fn sum_squares(&mut self, op: fixed::SumSquares, selected: bool) -> Result<()> {
        let graph = self.revision.graph();
        let x = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.x)?;
        let output = op.sum;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, 32)
            || !(selected || dispatch!(DriftL2Square, api))
        {
            let square = self.builder.binary(Binary::Mul, &x, &x)?;
            let result =
                self.builder
                    .reduce(crate::drift::builder::Reduction::Sum, &square, 1 << 3)?;
            self.inputs.values.insert(output, result);
            return Ok(());
        }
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
        Ok(())
    }
}
