use super::*;
impl Emitter<'_, '_> {
    pub(super) fn attention(
        &mut self,
        id: NodeId,
        attention: crate::attention::AttentionSpec,
        sparse: Option<fixed::compound::SparseSource>,
    ) -> Result<()> {
        let graph = if sparse.is_some() {
            self.revision.graph()
        } else {
            self.plan.graph
        };
        let node = graph.node(id);
        let mut shapes = node
            .inputs()
            .iter()
            .map(|slot| {
                slot.map(|id| logical_shape(graph, id))
                    .transpose()
                    .map(|shape| shape.unwrap_or_default())
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(source) = sparse {
            let width = source.width;
            shapes.truncate(4);
            if !self.plan.subgroup || !crate::drift::builder::supports_x(self.device_info, 128) {
                return Err(unsupported(
                    node,
                    "sparse attention requires a 128-thread subgroup kernel",
                ));
            }
            shapes[3] = vec![1, 1, shapes[3][1], width];
        }
        if sparse.is_none() && half_attention::is_half(graph, node) {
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
            return Ok(());
        }
        let mut attention = attention;
        let fixed_lengths = uniform_attention_length(graph, node)
            .is_some_and(|length| attention.fold_full_lengths(&shapes, length));
        let sparse_source = sparse;
        let inputs = node
            .inputs()
            .iter()
            .zip(&shapes)
            .enumerate()
            .map(|(idx, (slot, shape))| {
                if (idx == 3 && sparse_source.is_some()) || (idx == 6 && fixed_lengths) {
                    return Ok(None);
                }
                let empty_cache = shape.contains(&0);
                slot.filter(|_| !empty_cache)
                    .map(|id| {
                        let input = self.plan.packed_cache_casts.get(&id).copied().unwrap_or(id);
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
                    && !(slot == 3 && bool_mask || slot >= 3 && sparse.is_some())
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
        let results = if let Some(source) = sparse_source {
            let src_indices_id = source.indices;
            let width = source.width;
            let tail = source
                .grouped
                .map(|(id, size)| {
                    bind_value(graph, &mut self.builder, &mut self.inputs.values, id)
                        .map(|v| (v, size))
                })
                .transpose()?;
            let scores = source
                .scores
                .map(|id| bind_value(graph, &mut self.builder, &mut self.inputs.values, id))
                .transpose()?;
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
                tail.as_ref().map(|(v, size)| (v, *size)),
                scores.as_ref(),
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
                            .filter(|node| node.is_default_domain() && node.op_type == "Unsqueeze")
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
        Ok(())
    }

    pub(super) fn visibility(&mut self, op: fixed::streams::Visibility) -> Result<()> {
        let graph = self.revision.graph();
        let output = &op.mask;
        let source = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            op.indices,
        )?;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if self.plan.fused_visibility_bound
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
            return Ok(());
        }
        let mask =
            crate::drift::visibility::emit(&mut self.builder, &source, tensor(graph, *output)?)?;
        self.inputs.values.insert(*output, mask);
        Ok(())
    }
}
