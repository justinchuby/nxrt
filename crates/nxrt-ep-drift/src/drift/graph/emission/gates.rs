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

    pub(super) fn gated_projection(
        &mut self,
        op: fixed::GatedProjection,
        _selected: bool,
    ) -> Result<()> {
        let graph = self.revision.graph();
        let (matrix, input_shape) = op.geometry(graph).ok_or_else(|| {
            invalid("Q8GatedProjection needs a matching Q8_0 weight bank and FP32 gate")
        })?;
        let weight_shape = logical_shape(graph, op.weights)?;
        let output_shape = logical_shape(graph, op.output)?;
        let mut activation = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            op.activation,
        )?;
        let weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            op.weights,
        )?;
        let gate = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.gate)?;
        let vector = op.input_gate == 1;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let fuse = self.plan.subgroup && crate::drift::builder::supports_x(self.device_info, 32);
        #[cfg(feature = "fusion-ablation")]
        let fuse = fuse
            && (_selected
                || if vector {
                    enabled!(DriftQ8VectorGate, api)
                } else {
                    enabled!(DriftQ8ScalarGate, api)
                });
        if !fuse && vector {
            let flat = self.builder.reshape(&activation, gate.shape())?;
            activation = self.builder.binary(Binary::Mul, &flat, &gate)?;
        }
        let mut result = crate::packed_matmul::emit_matrix(
            &mut self.builder,
            &matrix,
            &activation,
            &weights,
            &input_shape,
            (DataType::Uint8, &weight_shape),
            &output_shape,
            self.plan.subgroup,
            false,
            None,
            (fuse && !vector).then_some(&gate),
            (fuse && vector).then_some(&gate),
        )?;
        if fuse {
            if vector {
                committed!(DriftQ8VectorGate, api);
            } else {
                committed!(DriftQ8ScalarGate, api);
            }
        } else if !vector {
            result = self.builder.binary(Binary::Mul, &result, &gate)?;
        }
        self.inputs.values.insert(op.output, result);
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
                    let grouped = self
                        .builder
                        .reshape(&gate, [input.shape()[1], groups, channels, width])?;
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
            let rows = input.shape()[1];
            let layout = [1, rows, heads, width];
            let gate = gate.storage_view()?;
            let slice_off = offset / 4;
            let (gate, read) = match gate.shape() {
                // Projection storage packs all heads into each token's channels.
                [1, 1, r, words]
                    if r == rows
                        && heads
                            .checked_mul(width)
                            .and_then(|n| slice_off.checked_mul(4)?.checked_add(n))
                            .is_some_and(|end| end <= words) =>
                {
                    let expr = if slice_off == 0 {
                        "args.gate.Read(y, 0, source_head * args.output.Slices() + slice)"
                            .to_owned()
                    } else {
                        format!(
                            "args.gate.Read(y, 0, {slice_off} + source_head * args.output.Slices() + slice)"
                        )
                    };
                    (gate, expr)
                }
                [r, h, w, c]
                    if slice_off == 0 && [r, h, w, c] == [rows, groups, channels, width] =>
                {
                    (
                        gate,
                        "args.gate.Read(source_head % CHANNELS, source_head / CHANNELS, slice, y)"
                            .to_owned(),
                    )
                }
                _ if slice_off == 0 => (
                    self.builder.reshape(&gate, layout)?,
                    "args.gate.Read(source_head, y, slice)".to_owned(),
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

    pub(super) fn checked_max(&mut self, op: finite::CheckedMax, selected: bool) -> Result<()> {
        let graph = self.revision.graph();
        let x = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.x)?;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let combined = finite::supports_pair(self.device_info, self.plan.subgroup)
            && (selected || dispatch!(DriftArgMaxWithNonFinite, api));
        let flag = tensor(graph, op.output)?;
        let (flags, indices) = crate::arg_reduce::checked_row_max(
            &mut self.builder,
            &x,
            flag,
            tensor(graph, op.index)?,
            combined,
        )?;
        let flags = match flags {
            Some(v) => v,
            None => finite::emit(&mut self.builder, &x, flag, false)?,
        };
        self.inputs.values.insert(op.output, flags);
        self.inputs.values.insert(op.index, indices);
        Ok(())
    }

    pub(super) fn non_finite(&mut self, op: finite::AnyNonFinite, selected: bool) -> Result<()> {
        let graph = self.revision.graph();
        let x = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.x)?;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let parallel = self.plan.subgroup
            && crate::drift::builder::supports_x(self.device_info, 32)
            && (selected || dispatch!(DriftAnyNonFinite, api));
        let result = finite::emit(&mut self.builder, &x, tensor(graph, op.output)?, parallel)?;
        self.inputs.values.insert(op.output, result);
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
        let rows = target.shape()[1] as u32;
        // SAFETY: one group computes a complete head of 32 aligned vectors.
        let result = unsafe {
            self.builder.shader(
                L2_SUM_OF_SQUARES,
                &[(c"x", &x)],
                &[(c"output", target)],
                Some([heads * 32, rows, 1]),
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
