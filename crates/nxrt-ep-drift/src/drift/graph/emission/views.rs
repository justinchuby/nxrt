use super::*;
impl Emitter<'_, '_> {
    pub(super) fn view(&mut self, id: NodeId) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let opset = graph.effective_opset(node).unwrap_or(0);
        if self.plan.subgroup
            && node.is_default_domain()
            && node.op_type == "Transpose"
            && let [Some(permuted)] = node.outputs()
            && !graph.outputs().contains(permuted)
            && let [(reshape, 0)] = graph.uses(*permuted).as_slice()
            && let [Some(flattened)] = graph.node(*reshape).outputs()
            && !graph.outputs().contains(flattened)
            && let Ok(shape) = logical_shape(graph, *flattened)
            && let [1, rows, _] = shape.as_slice()
            && let Some((source, [groups, channels, width])) =
                row_head_view(graph, *flattened, *rows)
            && let Ok(rows) = i32::try_from(*rows)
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
            let packed_projection = crate::packed_matmul::supports_projection_view(rows as usize)
                && consumers.iter().all(|&(consumer, slot)| {
                    let projection = graph.node(consumer);
                    slot == 0
                        && crate::packed_matmul::accepts_graph_at(
                            projection,
                            graph.effective_opset(projection).unwrap_or_default(),
                        )
                        && matches!(projection.inputs(), [Some(_), Some(weights)]
                        if graph.value(*weights).dtype() == DataType::Uint8)
                        && nxrt_ir::dequantize_packed::Metadata::from_node(projection).is_ok_and(
                            |meta| meta.format() == nxrt_ir::dequantize_packed::Format::Q8_0,
                        )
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
                    .is_some_and(|words| backing.shape() == [1, 1, rows, words]);
                if recurrent_value
                    && (flat || backing.shape() == [1, rows, heads, width])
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

                    return Ok(());
                }
                if packed_projection
                    && backing.shape() == [1, rows, heads, width]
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

                    return Ok(());
                }
            }
        }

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
                return Ok(());
            }
        }
        if let Some((input, expanded, elide)) = scatter_index_expand(graph, node, opset)
            && dispatch!(DriftScatterExpand, api)
        {
            self.scratch.broadcast_indices.insert(expanded, input);
            if elide {
                return Ok(());
            }
        }
        self.layout(id)
    }

    pub(super) fn layout(&mut self, id: NodeId) -> Result<()> {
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
                return Ok(());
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
            return Ok(());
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
                    self.plan.subgroup,
                )
                .map_err(|error| unsupported(node, error))?;
            self.inputs.values.insert(*y, indices);
            return Ok(());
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
            // Only indices from an already emitted selection carry a proven
            // bound. All integer keys below 2^24 round-trip through FP32.
            let dtype = graph.value(*scores).dtype();
            let index_keys = dtype == DataType::Int64
                && self
                    .scratch
                    .topk_index_limits
                    .get(scores)
                    .is_some_and(|&limit| limit <= 1 << 24);
            if logical_shape(graph, *indices)? != expected
                || !(dtype == DataType::Float32 || index_keys)
                || graph.value(*selected).dtype() != dtype
                || graph.value(*indices).dtype() != DataType::Int64
            {
                return Err(unsupported(
                    node,
                    "whole-graph TopK needs FP32 scores or bounded local index keys and matched INT64 indices",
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
            // A single subgroup can rank bounded indices in their native
            // two-word layout without casting both sides of the sort.
            if index_keys
                && self.plan.subgroup
                && spec.last_axis()
                && let Some(k @ 1..=32) = k
                && let Some((&channels, prefix)) = shape.split_last()
                && prefix.iter().all(|&d| d == 1)
                && (k as usize..=32).contains(&channels)
                && expected.split_last() == Some((&(k as usize), prefix))
                && scores.shape() == [1, 1, 1, 2 * channels as i32]
                && self.builder.supports_x_workgroup(32)?
            {
                let (values, positions) =
                    spec.emit_index_row(&mut self.builder, &scores, channels as i32, k as i32)?;
                self.inputs.values.insert(*selected, values);
                self.inputs.values.insert(*indices, positions);
                self.scratch.topk_index_limits.insert(*indices, channels);
                return Ok(());
            }
            let scores = if index_keys {
                let wire = wire_shape(&shape)
                    .ok_or_else(|| unsupported(node, "TopK key shape exceeds BHWC limits"))?;
                crate::cast::emit_graph_word_cast(
                    &mut self.builder,
                    dtype,
                    DataType::Float32,
                    &scores,
                    Tensor::new(wire, Scalar::F32)?,
                    nxrt_ir::checked_numel(&shape)
                        .ok_or_else(|| unsupported(node, "TopK key count overflow"))?,
                )?
            } else {
                scores
            };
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
            let selected_value = if index_keys {
                crate::cast::emit_graph_word_cast(
                    &mut self.builder,
                    DataType::Float32,
                    dtype,
                    &selected_value,
                    tensor(graph, *selected)?,
                    nxrt_ir::checked_numel(&expected)
                        .ok_or_else(|| unsupported(node, "TopK result count overflow"))?,
                )?
            } else {
                selected_value
            };
            self.inputs.values.insert(*selected, selected_value);
            self.inputs.values.insert(*indices, index_value);
            // Record the actual compiled domain of locally produced indices.
            if constant_tail_start.is_none() {
                self.scratch
                    .topk_index_limits
                    .insert(*indices, scores.shape()[3] as usize);
            }
            return Ok(());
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
            return Ok(());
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
                return Ok(());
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
            return Ok(());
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
            return Ok(());
        }
        if let Some((src, view)) = half_layout::rotary_view(graph, node) {
            let value = bind_value(graph, &mut self.builder, &mut self.inputs.values, src)?;
            self.inputs.values.insert(view, value);
            self.scratch.rotary_views.insert(view);
            return Ok(());
        }

        self.operator(id)
    }
}
