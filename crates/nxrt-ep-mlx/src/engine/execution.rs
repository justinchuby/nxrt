use super::*;

impl<'a> TranslationContext<'a> {
    pub fn execute(&mut self) -> Result<(), MlxError> {
        let result = self.execute_once(true);
        if result.is_err()
            && self.used_fast_topk
            && !self.plan.fast_topk_disabled
            && !self.outputs_mutated
            && !self
                .shadow
                .is_some_and(crate::shadow::ShadowPipeline::is_quarantined)
        {
            self.plan.fast_topk_disabled = true;
            self.plan.regional = None;
            let mut retry = TranslationContext::new(
                self.plan,
                self.ort_api,
                self.kctx,
                self.stream,
                self.resources,
            );
            if let Some(shadow) = self.shadow {
                retry = retry.with_shadow(shadow);
            }
            return retry.execute_once(false);
        }
        result
    }

    pub(super) fn execute_once(&mut self, allow_regional: bool) -> Result<(), MlxError> {
        #[cfg(feature = "fusion-ablation")]
        if let Some(proof) = &mut self.plan.proof {
            proof.route("eager");
        }
        let nodes = std::mem::take(&mut self.plan.nodes);
        // Detach the schedule while its independent templates may trace. No
        // callback reaches this ParentPlan or borrows this TranslationContext.
        let mut schedule = if allow_regional {
            self.plan.regional.take()
        } else {
            None
        };
        let tr = crate::trace::tracer();
        let mut result = {
            let _phase = tr.phase("translate");
            if let Some(schedule) = &mut schedule {
                schedule.execute(self, &nodes)
            } else {
                self.translate_nodes(&nodes)
            }
        };
        if allow_regional {
            self.plan.regional = schedule;
        }
        if result.is_ok() {
            result = self.finish_boundary(&nodes);
        }
        // Restore the plan's node list (we only borrowed it).
        self.plan.nodes = nodes;
        result
    }

    pub(super) fn finish_boundary(&mut self, nodes: &[NodeDesc]) -> Result<(), MlxError> {
        // Collect boundary outputs, cast each to its ORT output dtype BEFORE eval so copy-out is a
        // straight typed memcpy, then eval the whole graph in one shot.
        let mut outs = VectorArray::new();
        let mut ext: Vec<OutRef> = Vec::new();
        for node in nodes {
            for o in &node.outputs {
                if o.external
                    && !self.patched_alias_outputs.contains(&o.name)
                    && let Some(&a) = self.env.get(&o.name)
                {
                    let casted = if self.direct_written_outputs.contains_key(&o.name) {
                        a
                    } else {
                        let casted = self.boundary_array(o, a)?;
                        // Materialise to row-major contiguous HERE (once, at the boundary) so the
                        // flat copy_out memcpy is valid. Intermediate view ops (transpose/slice/
                        // expand/split) therefore stay zero-copy strided views that MLX folds into
                        // consuming kernels; only actual subgraph outputs pay a contiguous copy.
                        self.contiguous(casted)?
                    };
                    outs.append(casted);
                    ext.push(o.clone());
                }
            }
        }
        let mut writebacks = Vec::with_capacity(self.input_writebacks.len());
        for writeback in self.input_writebacks.drain(..) {
            let index = outs.size();
            outs.append(writeback.array);
            writebacks.push((writeback.destination, index, writeback.copies));
        }
        let mut scatter_outs = VectorArray::new();
        for root in self.gpu_scatter_roots.drain(..) {
            scatter_outs.append(root);
        }
        // VectorArray owns references to every boundary root, whose lazy graphs keep their
        // dependencies alive. Per-node handles must not pin every intermediate allocation
        // after its final consumer has executed (notably large unpacked lookup matrices).
        self.env.clear();
        self.astype_cache.clear();
        self.temporary_arrays.clear();
        self.frozen_views.clear();
        self.input_writebacks.clear();
        self.arena.clear();
        let mut device_outputs = !ext.is_empty()
            && writebacks.is_empty()
            && scatter_outs.size() == 0
            && self.direct_written_outputs.is_empty()
            && !self.borrowed_runtime_inputs;
        if device_outputs {
            for (index, output) in ext.iter().enumerate() {
                let array = outs.get(index);
                let published = publish_device_output(self.ort_api, self.kctx, output, &array)?;
                if published {
                    self.outputs_mutated = true;
                }
                device_outputs &= published;
            }
        }
        let tr = crate::trace::tracer();
        // A captured boundary must finish before its guard stops Metal capture.
        let capture = tr.begin_gpu_capture();
        if device_outputs {
            if let Some(shadow) = self.shadow {
                shadow.release_all_consumed_inputs(
                    self.ort_api,
                    self.kctx,
                    self.plan,
                    &self.consumed_shadow_ctx_indices,
                    &mut self.consumed_shadow_tokens,
                );
            }
            if capture.is_some() {
                let _eval = tr.eval_region();
                if let Err(err) = mlx::eval(&outs) {
                    self.handle_failed_eval(self.stream, outs, "captured device evaluation");
                    return Err(err);
                }
                return Ok(());
            }
            let result = unsafe { mlxsys::mlx_async_eval(outs.as_raw()) };
            if result != 0 {
                self.handle_failed_eval(self.stream, outs, "asynchronous device evaluation");
                return Err(
                    "MLX: asynchronous device output evaluation failed; inspect GPU availability"
                        .into(),
                );
            }
            return Ok(());
        }
        // Async cross-subgraph shadow pipeline fast path: pure inter-subgraph float intermediates
        // execute asynchronously on GPU while root graph outputs and non-shadowable intermediates
        // are copied to their ORT host buffers before Compute returns.
        let has_kv_prefix_delta = ext.iter().enumerate().any(|(index, o)| {
            self.kv_deltas.get(&o.name).is_some_and(|d| {
                let shape = outs.get(index).shape();
                d.axis < shape.len() && d.full_len > shape[d.axis]
            })
        });
        let all_patched_gpu_scattered = self
            .patched_alias_outputs
            .iter()
            .all(|name| self.gpu_scattered_outputs.contains(name));
        if let Some(shadow) = self.shadow
            && self.can_shadow_emit_inputs()
            && self.unowned_input_arena.is_empty()
            && capture.is_none()
            && writebacks.is_empty()
            && self.patched_alias_outputs.is_empty()
            && self.direct_written_outputs.is_empty()
            && scatter_outs.size() == 0
            && !ext.is_empty()
            && !has_kv_prefix_delta
            && !self.used_fast_topk
        {
            self.outputs_mutated = true;
            let ext_outputs: Vec<OutRef> = ext.iter().map(|o| (*o).clone()).collect();
            let deltas: Vec<Option<DeltaWrite>> = ext
                .iter()
                .map(|o| self.kv_deltas.get(&o.name).copied())
                .collect();
            let pinned = std::mem::take(&mut self.input_arena);
            let consumed = std::mem::take(&mut self.consumed_shadow_tokens);
            shadow.emit_outputs(
                self.ort_api,
                self.kctx,
                self.plan,
                self.stream,
                &ext_outputs,
                &outs,
                &deltas,
                pinned,
                Vec::new(),
                consumed,
                &self.consumed_shadow_ctx_indices,
            )?;
            return Ok(());
        }
        let mut eval_outs = VectorArray::new();
        for i in 0..outs.size() {
            eval_outs.append(outs.get(i).as_raw());
        }
        for i in 0..scatter_outs.size() {
            eval_outs.append(scatter_outs.get(i).as_raw());
        }
        // Invalidate/materialize any overlapping shadow entries BEFORE launching GPU kernels that
        // write directly into ORT output buffers; doing so after `mlx::eval` would allow a
        // partial-overlap materialization or pending async batch to overwrite fresh GPU bytes.
        if let Some(shadow) = self.shadow {
            for &(dst_ptr, dst_bytes) in self.direct_written_outputs.values() {
                if dst_ptr != 0 && dst_bytes > 0 {
                    shadow.invalidate_overlap(dst_ptr, dst_bytes)?;
                }
            }
        }
        // The single synchronous `mlx_eval` boundary: with tracing on this is wrapped
        // in the `mlx.eval` (cat "gpu") span, whose CPU wall time is the GPU-inclusive
        // time of the whole fused subgraph (MLX blocks here until the GPU work lands).
        // Sample GPU-memory counters just before and after so the curve shows the eval.
        tr.sample_gpu_counters();
        let eval_t0 = if tr.active() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        if scatter_outs.size() > 0 {
            self.outputs_mutated = true;
        }
        {
            let _eval = tr.eval_region();
            if let Err(err) = mlx::eval(&eval_outs) {
                self.handle_failed_eval(self.stream, eval_outs, "synchronous evaluation");
                return Err(err);
            }
        }
        if let Some(t0) = eval_t0 {
            // Timing attribution: the synchronous GPU-inclusive eval phase (summary).
            tr.record_phase("eval", t0.elapsed());
        }
        tr.sample_gpu_counters();
        if !ext.is_empty() || !writebacks.is_empty() {
            self.outputs_mutated = true;
        }
        // For `PagedAttention` plans, KV caches stay zero-copy outside `ShadowPipeline` during
        // `mlx::eval`. Once evaluation and any in-place GPU KV scatter have completed, publish
        // MLX-owned outputs (e.g. `attn_out`) into `ShadowPipeline` so the next partition avoids
        // a GPU->host->GPU round-trip without ever placing unowned borrows into `ShadowPipeline`.
        let outs_disjoint_from_unowned = outputs_disjoint_from_unowned(
            &outs,
            ext.len(),
            &self.unowned_borrowed_ranges,
            self.unowned_borrow_unknown_len,
        );
        if let Some(shadow) = self.shadow
            && shadow.is_run_active()
            && self.plan.uses_synchronous_zero_copy_inputs()
            && !self.plan.requires_cpu_stream
            && !self.plan.narrow_shared_kv
            && capture.is_none()
            && writebacks.is_empty()
            && all_patched_gpu_scattered
            && !ext.is_empty()
            && !has_kv_prefix_delta
            && outs_disjoint_from_unowned
        {
            // All published outputs are verified disjoint from borrowed inputs; release synchronous
            // input wrappers before emitting outputs to `ShadowPipeline`.
            self.unowned_input_arena.clear();
            self.input_arena.clear();
            let mut filtered_ext: Vec<OutRef> = Vec::with_capacity(ext.len());
            let mut filtered_outs = VectorArray::new();
            let mut filtered_deltas: Vec<Option<DeltaWrite>> = Vec::with_capacity(ext.len());
            for (index, o) in ext.iter().enumerate() {
                if self.direct_written_outputs.contains_key(&o.name) {
                    continue;
                }
                filtered_ext.push(o.clone());
                filtered_outs.append(outs.get(index).as_raw());
                filtered_deltas.push(self.kv_deltas.get(&o.name).copied());
            }
            let mut consumed = std::mem::take(&mut self.consumed_shadow_tokens);
            if !filtered_ext.is_empty() {
                shadow.emit_outputs(
                    self.ort_api,
                    self.kctx,
                    self.plan,
                    self.stream,
                    &filtered_ext,
                    &filtered_outs,
                    &filtered_deltas,
                    Vec::new(),
                    Vec::new(),
                    consumed,
                    &self.consumed_shadow_ctx_indices,
                )?;
            } else {
                shadow.release_all_consumed_inputs(
                    self.ort_api,
                    self.kctx,
                    self.plan,
                    &self.consumed_shadow_ctx_indices,
                    &mut consumed,
                );
            }
            return Ok(());
        }
        let mut copy_batch = PendingCopyBatch::new();
        for (index, o) in ext.iter().enumerate() {
            if self.direct_written_outputs.contains_key(&o.name) {
                continue;
            }
            let a = outs.get(index);
            let delta = self.kv_deltas.get(&o.name).copied();
            let retain_src =
                self.must_own_unregistered_inputs() && self.unowned_input_arena.is_empty();
            copy_batch.push_or_copy(
                self.ort_api,
                self.kctx,
                o,
                a.as_raw(),
                delta,
                self.stream,
                self.shadow,
                retain_src,
            )?;
        }
        copy_batch.finish();
        for (dst, index, copies) in writebacks {
            let raw_arr = outs.get(index);
            let contig = crate::shadow::ensure_row_contiguous_array(
                &raw_arr,
                Some(self.stream),
                self.shadow,
                self.must_own_unregistered_inputs() && self.unowned_input_arena.is_empty(),
            )?;
            let arr = contig.as_ref().unwrap_or(&raw_arr);
            let started = tr.active().then(std::time::Instant::now);
            let mut bytes = 0;
            for (range, offset) in copies {
                if let Some(shadow) = self.shadow {
                    shadow.invalidate_overlap((dst as usize).wrapping_add(offset), range.len())?;
                }
                bytes += range.len();
                unsafe {
                    std::ptr::copy(
                        arr.data_bytes().add(range.start),
                        (dst as *mut u8).add(offset),
                        range.len(),
                    );
                }
            }
            if let Some(started) = started {
                tr.record_copyout(true, bytes as u64, started.elapsed());
            }
        }
        // Release consumed input shadow tokens AFTER copy_out and writebacks so any delta/prefix
        // materialization of a single-consumer shadowed `past` buffer still sees the entry live.
        if let Some(shadow) = self.shadow {
            shadow.release_all_consumed_inputs(
                self.ort_api,
                self.kctx,
                self.plan,
                &self.consumed_shadow_ctx_indices,
                &mut self.consumed_shadow_tokens,
            );
        }
        Ok(())
    }
}
