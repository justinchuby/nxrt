use super::*;
impl Emitter<'_, '_> {
    pub(super) fn operator(&mut self, id: NodeId) -> Result<()> {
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
                    || (matches!(node.op_type.as_str(), "Gemm" | "LayerNormalization")
                        && index == 2)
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
        let checked = if crate::packed_codecs::is_dequantize_gather(node, version) {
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
        } else if crate::packed_grouped::accepts_graph_at(
            node,
            graph.effective_opset(node).unwrap_or_default(),
        ) {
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
                None,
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
                self.revision.upgrade(
                    &self.plan.selection,
                    id,
                    fixed::spatial::Spatial::conv(graph, node, None, resize.inputs()[0]),
                )?;
                committed!(DriftResizeConv, api);
            }
            value
        } else if half_layout::packed_rotary(graph, node) {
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
            let (value, status) = crate::rotary::emit_packed(
                &mut self.builder,
                node,
                version,
                &inputs,
                &shapes,
                graph.value(*output).dtype(),
                self.scratch.rotary_views.contains(&ids[0]),
            )
            .map_err(|e| unsupported(node, e))?;
            self.scratch.failed.extend(status);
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
                (eps, None),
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
                self.revision.upgrade(
                    &self.plan.selection,
                    id,
                    fixed::spatial::Spatial::group(graph, node, &activation),
                )?;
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
}

impl Emitter<'_, '_> {
    pub(super) fn spatial(&mut self, op: fixed::spatial::Spatial) -> Result<()> {
        use fixed::spatial::Spatial;
        let graph = self.revision.graph();
        let node = match &op {
            Spatial::Group { node, .. } | Spatial::Conv { node, .. } => node,
        };
        let output = node.outputs()[0].unwrap();
        let inputs = node
            .input_values()
            .map(|v| {
                let v = self.plan.half_conv_casts.get(&v).copied().unwrap_or(v);
                bind_value(graph, &mut self.builder, &mut self.inputs.values, v)
            })
            .collect::<Result<Vec<_>>>()?;
        let value = match &op {
            Spatial::Group { alpha, epsilon, .. } => {
                group::lower(
                    graph,
                    node,
                    &mut self.builder,
                    [&inputs[0], &inputs[1], &inputs[2]],
                    (*epsilon, Some(*alpha)),
                    self.plan.subgroup,
                    |_| false,
                )?
                .0
            }
            Spatial::Conv { ohwi, doubled, .. } => {
                if node.op_type == "ConvTranspose" {
                    spatial::emit_transpose_patches(
                        graph,
                        &mut self.builder,
                        node,
                        &inputs,
                        output,
                        *ohwi,
                        i32::MAX,
                    )?
                } else {
                    let result = if graph.value(output).dtype() == DataType::Float32 {
                        spatial::try_emit_float_conv(
                            graph,
                            &mut self.builder,
                            node,
                            &inputs,
                            output,
                            self.plan.subgroup,
                            (*doubled, Some(*ohwi)),
                        )?
                    } else {
                        let mut shapes = node
                            .input_values()
                            .map(|v| logical_shape(graph, v))
                            .collect::<Result<Vec<_>>>()?;
                        shapes[0][2] *= 2;
                        shapes[0][3] *= 2;
                        crate::region::spatial::try_emit_packed_conv(
                            &mut self.builder,
                            self.plan.subgroup,
                            node,
                            graph.effective_opset(node).unwrap_or(0),
                            &inputs,
                            &shapes,
                            graph.value(output).dtype(),
                            &logical_shape(graph, output)?,
                            true,
                        )?
                    };
                    result.ok_or_else(|| {
                        unsupported(node, "no compatible spatial convolution implementation")
                    })?
                }
            }
        };
        self.inputs.values.insert(output, value);
        Ok(())
    }
}
