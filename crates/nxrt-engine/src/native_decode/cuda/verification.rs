use super::*;

impl DecodeCudaState {
    pub(super) fn rewind_dense_state_only(&mut self, target_len: usize) -> anyhow::Result<()> {
        if let Some(mask_index) = self.mask_binding {
            if target_len < self.logical_len {
                let bytes_per_word = std::mem::size_of::<i64>();
                let tail_bytes = self
                    .logical_len
                    .checked_sub(target_len)
                    .and_then(|words| words.checked_mul(bytes_per_word))
                    .context("CUDA rewind mask tail byte count overflow")?;
                let mut zeros = Vec::new();
                zeros
                    .try_reserve_exact(tail_bytes)
                    .context("allocate CUDA rewind mask tail")?;
                zeros.resize(tail_bytes, 0);
                let row_stride = self
                    .max_len
                    .checked_mul(bytes_per_word)
                    .context("CUDA rewind mask row stride overflow")?;
                for sequence in 0..self.batch {
                    let offset = sequence
                        .checked_mul(row_stride)
                        .and_then(|offset| {
                            target_len
                                .checked_mul(bytes_per_word)
                                .and_then(|tail| offset.checked_add(tail))
                        })
                        .context("CUDA rewind mask offset overflow")?;
                    self.bindings[mask_index].write_bytes(offset, &zeros)?;
                }
            }
            self.bindings[mask_index].set_logical_shape(vec![self.batch, target_len])?;
        }
        self.row_lens.fill(target_len);
        self.set_logical_len(target_len)
    }

    pub(super) fn write_decode_inputs(
        &mut self,
        token_id: TokenId,
        position: usize,
    ) -> anyhow::Result<()> {
        // Single-token decode replicates the token/position across all `batch`
        // rows so the persistent batch grid stays coherent when a single-sequence
        // caller drives a batch-N binding (stage 2b-impl-4, #750). At `batch == 1`
        // this is a single i64 write at offset 0 — byte-identical to before.
        self.write_decode_inputs_batch(&vec![token_id; self.batch], &vec![position; self.batch])
    }

    /// Write N selected token ids into the N `input_ids` slots and N positions
    /// into the `position_ids` binding, one per sequence (stage 2b-impl-4, #750).
    /// The `input_ids` binding is physically `[batch, 1]`, so sequence `s`'s
    /// token is one i64 at offset `s × 8`; positions fan out per
    /// [`Self::write_position_binding_batch`]. `tokens.len()` and
    /// `positions.len()` must both equal the pinned `batch`.
    pub(super) fn write_decode_inputs_batch(
        &mut self,
        tokens: &[TokenId],
        positions: &[usize],
    ) -> anyhow::Result<()> {
        if tokens.len() != self.batch || positions.len() != self.batch {
            bail!(
                "native CUDA batch decode expects {} tokens and {} positions, got {} / {}",
                self.batch,
                self.batch,
                tokens.len(),
                positions.len()
            );
        }
        let word = std::mem::size_of::<i64>();
        for (sequence, token) in tokens.iter().enumerate() {
            self.bindings[self.input_ids_binding]
                .write_bytes(sequence * word, &i64::from(*token).to_le_bytes())?;
        }
        self.write_position_binding_batch(positions)
    }

    /// Write the current position into the persistent `position_ids` device
    /// binding, replicated across every declared coordinate axis (`position_rank`
    /// copies). For a rank-1 decoder this is a single `i64` at offset 0, identical
    /// to before; a rank-N mrope decoder gets `[position; N]` — the one-token
    /// `linear_increment` coordinate for all axes.
    pub(super) fn write_position_binding(&mut self, position: usize) -> anyhow::Result<()> {
        self.write_position_binding_batch(&vec![position; self.batch])
    }

    /// Write N per-sequence positions into the persistent `position_ids` binding
    /// (stage 2b-impl-4, #750). A rank-1 decoder binds `position_ids [batch, 1]`,
    /// so sequence `s`'s position is one i64 at offset `s × 8`. A rank-R mrope
    /// decoder binds `[R, batch, 1]`; element `(r, s)` sits at `(r × batch + s) × 8`
    /// and every coordinate axis gets the same per-sequence position (the
    /// one-token `linear_increment`). At `batch == 1, rank == 1` this is a single
    /// i64 at offset 0 — byte-identical to before.
    pub(super) fn write_position_binding_batch(
        &mut self,
        positions: &[usize],
    ) -> anyhow::Result<()> {
        if positions.len() != self.batch {
            bail!(
                "native CUDA batch decode expects {} positions, got {}",
                self.batch,
                positions.len()
            );
        }
        if let Some(index) = self.position_ids_binding {
            let axis_bytes = std::mem::size_of::<i64>();
            for axis in 0..self.position_rank {
                for (sequence, position) in positions.iter().enumerate() {
                    let position =
                        i64::try_from(*position).context("position id exceeds i64 range")?;
                    let offset = (axis * self.batch + sequence) * axis_bytes;
                    self.bindings[index].write_bytes(offset, &position.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    /// Inc3c: write the one-token `inputs_embeds`/routed bytes into their
    /// persistent device bindings (and the generated position id), so the
    /// captured decode graph can be replayed. Each supplied tensor must map by
    /// exact port name to a declared persistent binding and match its byte
    /// capacity; any unmapped supplied tensor or unfilled port is an error — the
    /// same strict contract the eager owned build applies.
    pub(super) fn write_captured_step_inputs(
        &mut self,
        supplied: &[(String, Tensor)],
        position: usize,
    ) -> anyhow::Result<()> {
        let mut supplied_map = HashMap::with_capacity(supplied.len());
        for (name, tensor) in supplied {
            if supplied_map.insert(name.as_str(), tensor).is_some() {
                bail!("native CUDA decode received duplicate routed step input '{name}'");
            }
        }
        for captured in &self.captured_step_inputs {
            let tensor = supplied_map.remove(captured.name.as_str()).with_context(|| {
                format!(
                    "declared per-step input '{}' was not supplied to the captured native CUDA decode step; route the producing component output to this exact decoder port",
                    captured.name
                )
            })?;
            let bytes = tensor.as_bytes();
            if bytes.len() != captured.byte_len {
                bail!(
                    "captured native CUDA decode step input '{}' has {} bytes but its persistent device binding holds {} — the per-step port geometry is not fixed to one token",
                    captured.name,
                    bytes.len(),
                    captured.byte_len
                );
            }
            self.bindings[captured.binding_index].write_bytes(0, bytes)?;
        }
        if !supplied_map.is_empty() {
            let mut unknown = supplied_map.keys().copied().collect::<Vec<_>>();
            unknown.sort_unstable();
            bail!(
                "captured native CUDA decode received routed step inputs that are not declared graph ports: {unknown:?}"
            );
        }
        self.write_position_binding(position)
    }

    // Inline decode shares the persistent KV bindings with the main plan.
    // Each target advances only its own recording and warmup history.
    pub(super) fn run_bound_step(
        &mut self,
        session: &mut InferenceSession,
        trace: &TraceContext,
        target: ProgramTarget,
        rows: usize,
    ) -> anyhow::Result<()> {
        // Verify's padded ports are installed before this call.
        self.prepare_decode_workspace(session, target)?;
        let verify = target == ProgramTarget::Verify;
        let phase = match target {
            ProgramTarget::Main => &mut self.graph_phase,
            ProgramTarget::DecodeInline => &mut self.inline_graph_phase,
            ProgramTarget::Verify => &mut self.verify_graph_phase,
        };
        let (captures, replays, fallbacks) = if verify {
            (
                &mut self.verify_graph_captures,
                &mut self.verify_graph_replays,
                &mut self.verify_graph_fallbacks,
            )
        } else {
            debug_assert!(self.auxiliary_binding_range.end <= self.base_binding_count);
            (
                &mut self.graph_captures,
                &mut self.graph_replays,
                &mut self.graph_fallbacks,
            )
        };
        // An explicitly disabled step leaves the installed phase untouched.
        let mut disabled = GraphPhase::Unsupported;
        let phase = if self.graph_enabled {
            phase
        } else {
            &mut disabled
        };
        let submission = phase.run(target, session, &mut self.bindings, None, |report| {
            *fallbacks += 1;
            trace_capture_declines(trace, &report);
            let reason = report.to_string();
            tracing::warn!(
                ?target,
                "native CUDA graph capture disabled for this generation: {reason}"
            );
            if !verify {
                self.graph_fallback_reason = Some(reason.clone());
                self.graph_fallback_report = Some(report);
            }
            self.graph_decline_reason = Some(reason);
        })?;
        match submission {
            Submission::Captured => {
                *captures += 1;
                tracing::debug!(
                    ?target,
                    rows,
                    capacity = self.max_len,
                    captures = *captures,
                    segments = session
                        .bound_program(target)
                        .map(|program| program.captured_segment_count())
                        .ok(),
                    "native CUDA graph captured"
                );
            }
            Submission::Replayed | Submission::ExecutedAndRetired => *replays += 1,
            Submission::Rewarmed => *fallbacks += 1,
            Submission::Eager => {}
        }
        if verify {
            if matches!(
                submission,
                Submission::ExecutedAndRetired | Submission::Rewarmed
            ) {
                self.verify_graph_invalidations += 1;
                *phase = NativeDecodeSession::verify_phase_after_invalidation(
                    self.verify_graph_invalidations,
                    *phase,
                );
            }
        } else {
            self.cuda_decode_submissions = self.cuda_decode_submissions.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn read_logits(&mut self) -> anyhow::Result<Vec<Vec<f32>>> {
        let bytes = self.bindings[self.logits_binding].read_bytes()?;
        let logits = Tensor::from_raw(self.logits_dtype, self.logits_shape.clone(), &bytes)?;
        extract_logits(&logits)
    }

    /// The configured device-token-loop chain depth (`0` when disabled or the
    /// topology is not device-loopable).
    pub(crate) fn device_token_loop_k(&self) -> usize {
        self.device_token_loop_k
    }

    /// Launch the device argmax over the current logits into `greedy_result`
    /// **without** the host read-back, so a chained replay can proceed on-stream
    /// with no host sync (the device token-writer consumes `greedy_result[0]`).
    pub(super) fn run_device_argmax(&mut self) -> anyhow::Result<()> {
        let vocab = *self
            .logits_shape
            .last()
            .context("CUDA logits shape has no vocabulary dimension")?;
        self.bindings[self.logits_binding].device_argmax(
            vocab,
            self.batch,
            &mut self.greedy_result,
        )?;
        Ok(())
    }

    /// Clear the device-token-loop capture-error accumulator (the u32 word at
    /// index `k` of the scratch binding) before enqueuing a fresh chain.
    pub(super) fn reset_device_token_loop_error(&mut self) -> anyhow::Result<()> {
        let k = self.device_token_loop_k;
        let scratch = self
            .device_token_loop_scratch
            .as_mut()
            .context("device token loop scratch is not allocated")?;
        scratch.write_bytes(k * std::mem::size_of::<u32>(), &0u32.to_ne_bytes())?;
        Ok(())
    }

    /// Clear the single trailing attention-mask `1` the device token-writer set
    /// one position beyond the chain's last consumed token. The writer sets
    /// `mask[next_position]` on *every* step (so the following in-chain replay
    /// attends the new token); on the final step there is no following replay, so
    /// that bit is one past `current_len` and must be undone to leave the mask in
    /// exactly the state the per-token path leaves — otherwise, with the mask
    /// frozen to physical width (`mask_exposes_logical == false`), that stray `1`
    /// inflates the derived sequence length for a later prefill after `reset()`.
    /// No-op when the position is at/over physical capacity (the writer guarded
    /// it, so nothing was written).
    pub(super) fn clear_trailing_mask_bit(&mut self, position: usize) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        if position >= self.max_len {
            return Ok(());
        }
        let word = std::mem::size_of::<i64>();
        let row_stride = self.max_len * word;
        for sequence in 0..self.batch {
            let offset = sequence * row_stride + position * word;
            self.bindings[mask_index].write_bytes(offset, &0i64.to_le_bytes())?;
        }
        Ok(())
    }

    /// Stitch the just-selected token (in `greedy_result`) into the persistent
    /// decode bindings for the next replay: token id → `input_ids`,
    /// `next_position` → `position_ids`, mask `1` at `next_position`, token →
    /// `scratch[step]`, capture-error OR-ed into `scratch[k]`. Device-to-device,
    /// no host sync.
    pub(super) fn device_token_writer_step(
        &self,
        next_position: i64,
        step: u32,
    ) -> anyhow::Result<()> {
        let scratch = self
            .device_token_loop_scratch
            .as_ref()
            .context("device token loop scratch is not allocated")?;
        let mask_index = self
            .mask_binding
            .context("device token loop requires an attention_mask binding")?;
        let position_binding = if self.device_token_loop_write_position {
            let position_index = self
                .position_ids_binding
                .context("device token loop requires a position_ids binding")?;
            Some(&self.bindings[position_index])
        } else {
            None
        };
        self.greedy_result.device_token_writer(
            &self.bindings[self.input_ids_binding],
            position_binding,
            &self.bindings[mask_index],
            scratch,
            self.device_token_loop_k,
            next_position,
            self.max_len,
            step,
        )?;
        Ok(())
    }

    /// Drain the enqueued chain in one D2H read: the first `produced` token-log
    /// slots as token ids, plus the OR-ed capture-error accumulator word.
    pub(super) fn drain_device_token_loop(
        &mut self,
        produced: usize,
    ) -> anyhow::Result<(Vec<TokenId>, u32)> {
        let k = self.device_token_loop_k;
        let scratch = self
            .device_token_loop_scratch
            .as_mut()
            .context("device token loop scratch is not allocated")?;
        let word = std::mem::size_of::<u32>();
        let mut bytes = vec![0_u8; (k + 1) * word];
        self.bindings[self.logits_binding].read_derived_bytes_into(scratch, &mut bytes)?;
        let mut tokens = Vec::with_capacity(produced);
        for slot in 0..produced {
            let base = slot * word;
            tokens.push(u32::from_ne_bytes(
                bytes[base..base + word]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("four token-id bytes"))?,
            ));
        }
        let error = u32::from_ne_bytes(
            bytes[k * word..k * word + word]
                .try_into()
                .map_err(|_| anyhow::anyhow!("four capture-error bytes"))?,
        );
        Ok((tokens, error))
    }

    pub(crate) fn greedy_fastpath_supported(&self) -> bool {
        self.bindings[self.logits_binding].device_argmax_supported()
    }

    /// The pinned persistent-decode batch extent (stage 2b-impl-4, #750).
    pub(crate) fn batch(&self) -> usize {
        self.batch
    }

    /// The hard physical KV capacity (`max_len`) ceiling this decode state can
    /// grow to. Used by the continuous-batch manager to clamp per-request context
    /// limits to what the persistent bindings can actually hold.
    pub(crate) fn hard_max_len(&self) -> usize {
        self.capacity.max_len
    }

    /// Run the batched device argmax over the `[batch, 1, vocab]` logits binding
    /// and read back the `batch` selected token ids paired with the shared
    /// device capture-error word (stage 2b-impl-3, #750). Row `i` of the returned
    /// vector is the greedy token of sequence `i`; every row carries the same
    /// latched capture-error bitmask (the kernel copies the one shared word into
    /// each slot). At `batch == 1` the argmax launch geometry and the 8-byte
    /// read-back are byte-identical to the previous single-sequence path.
    pub(super) fn read_greedy_result_batch(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<Vec<(TokenId, u32)>> {
        let vocab = *self
            .logits_shape
            .last()
            .context("CUDA logits shape has no vocabulary dimension")?;
        self.bindings[self.logits_binding].device_argmax(
            vocab,
            self.batch,
            &mut self.greedy_result,
        )?;
        let word = std::mem::size_of::<u32>();
        let mut bytes = vec![0_u8; self.batch * 2 * word];
        if let Err(error) = self.bindings[self.logits_binding]
            .read_derived_bytes_into(&mut self.greedy_result, &mut bytes)
        {
            // Clear any failed device validation boundary immediately so caller
            // rollback (`invalidate_graph` + KV length restore) does not trip
            // the same stale receipt and poison an otherwise recoverable session.
            let _ = self.invalidate_graph(session);
            return Err(error.into());
        }
        let mut rows = Vec::with_capacity(self.batch);
        for sequence in 0..self.batch {
            let base = sequence * 2 * word;
            let token = u32::from_ne_bytes(
                bytes[base..base + word]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("four token-id bytes"))?,
            );
            let capture_error = u32::from_ne_bytes(
                bytes[base + word..base + 2 * word]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("four capture-error bytes"))?,
            );
            rows.push((token, capture_error));
        }
        Ok(rows)
    }

    pub(super) fn read_greedy_result(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<(TokenId, u32)> {
        let rows = self.read_greedy_result_batch(session)?;
        rows.into_iter()
            .next()
            .context("device argmax returned no rows")
    }

    pub(crate) fn invalidate_graph(
        &mut self,
        session: &mut InferenceSession,
    ) -> anyhow::Result<()> {
        session.reset_device_graph()?;
        // Both recordings can refer to the changing decode bindings.
        // Their recording owners and validation receipts are independent.
        session.reset_program_graph(nxrt_session::ProgramTarget::DecodeInline)?;
        // NOTE: the verify-dedicated sibling is deliberately NOT reset here. Its
        // captured M=K graph binds only the (fixed-capacity, non-moving) external
        // KV/state buffers plus its own private interior arena, so the per-step
        // Primary teardowns on this path (the M=1 decode / spec-rewind churn)
        // leave it valid — resetting it every step would pin the verify at
        // replays=0. It is reset out-of-band ONLY at the generation-reset
        // boundary (`rewind` to len 0), where the recurrent/conv states are
        // re-zeroed, via `reset_verify_graph` — see `rewind`.
        self.graph_phase = GraphPhase::NeedsWarmup;
        self.inline_graph_phase = GraphPhase::NeedsWarmup;
        self.graph_invalidations += 1;
        Ok(())
    }

    /// Re-arm the verify-dedicated sibling's capture phase to `NeedsWarmup`.
    /// Called at the generation-reset boundary (`rewind` to len 0) so a verify
    /// graph captured in the previous generation is re-warmed + recaptured next
    /// generation rather than replayed against reset recurrent/conv state. The
    /// caller separately resets the sibling executor's device graph via
    /// [`InferenceSession::reset_program_graph`].
    pub(crate) fn reset_verify_graph_phase(&mut self) {
        self.verify_graph_phase = GraphPhase::NeedsWarmup;
    }

    /// Swap the persistent padded verify bindings (`[1, M]` token / position,
    /// `[1, M, vocab]` logits, `[1, M, ...]` aux) into the device binding vector
    /// in place of the M=1 decode bindings, or swap them back out. `std::mem::swap`
    /// is its own inverse, so calling this twice around a verify forward restores
    /// the decode bindings exactly. Inert (no fields set) until
    /// [`NativeDecodeSession::configure_verify_capture`] has run.
    pub(super) fn swap_verify_bindings(&mut self) {
        let token_index = self.input_ids_binding;
        let position_index = self.position_ids_binding;
        let logits_index = self.logits_binding;
        let aux_start = self.auxiliary_binding_range.start;
        if let Some(token) = self.verify_token_binding.as_mut() {
            std::mem::swap(&mut self.bindings[token_index], token);
        }
        if let (Some(index), Some(position)) =
            (position_index, self.verify_position_binding.as_mut())
        {
            std::mem::swap(&mut self.bindings[index], position);
        }
        if let Some(logits) = self.verify_logits_binding.as_mut() {
            std::mem::swap(&mut self.bindings[logits_index], logits);
        }
        for (offset, aux) in self.verify_aux_bindings.iter_mut().enumerate() {
            std::mem::swap(&mut self.bindings[aux_start + offset], aux);
        }
    }

    /// Dormant option (c) switch (kept off until WP4). Arm the padded single
    /// M=maxK captured verify graph: fix the query-row capacity at `max_query_rows`
    /// and retain the captured graph across `rewind` (contents-only mutation)
    /// instead of invalidating it. Not reachable from the plain M=1 hot path nor
    /// the eager (option (b)) verify path; only a future WP4 driver flips it on.
    #[cfg(test)]
    pub(crate) fn configure_padded_verify_capture(&mut self, max_query_rows: usize) {
        self.padded_query_capacity = Some(max_query_rows);
        self.retain_graph_on_rewind = true;
    }

    /// Toggle whether `rewind` retains the captured decode graph (option (c),
    /// contents-only mutation) or invalidates it (option (b), the eager default).
    /// Dormant: only exercised by option-(c) correctness tests until WP4.
    #[cfg(test)]
    pub(crate) fn set_retain_graph_on_rewind(&mut self, retain: bool) {
        self.retain_graph_on_rewind = retain;
    }

    /// Fixed query-row capacity (M=maxK) of the dormant padded verify capture, or
    /// `None` while the eager (option (b)) verify path is in force.
    #[cfg(test)]
    pub(crate) fn padded_query_capacity(&self) -> Option<usize> {
        self.padded_query_capacity
    }

    pub(crate) fn debug_stats(&self, session: &InferenceSession) -> CudaKvDebugStats {
        let mut transfers = DeviceBindingTransferStats::default();
        let mut kv_committed_bytes = 0usize;
        let mut kv_physical_bytes_by_binding = Vec::new();
        let device_ptrs = self.bindings[self.kv_binding_range.clone()]
            .iter()
            .map(|binding| {
                let stats = binding.transfer_stats();
                transfers.host_upload_calls += stats.host_upload_calls;
                transfers.host_upload_bytes += stats.host_upload_bytes;
                transfers.host_download_calls += stats.host_download_calls;
                transfers.host_download_bytes += stats.host_download_bytes;
                kv_committed_bytes += binding.committed_bytes();
                kv_physical_bytes_by_binding.push(
                    checked_shape_bytes(binding.physical_shape(), binding.dtype).unwrap_or(0),
                );
                binding.device_ptr() as usize
            })
            .collect();
        CudaKvDebugStats {
            logical_len: self.logical_len,
            max_len: self.max_len,
            kv_committed_len: self.kv_committed_len,
            hard_max_len: self.capacity.max_len,
            max_len_source: self.capacity.source.clone(),
            device_ptrs,
            kv_committed_bytes,
            kv_physical_bytes_by_binding,
            kv_transfers: transfers,
            kv_growth_events: self.kv_growth_events,
            kv_growth_d2d_copy_bytes: self.kv_growth_d2d_copy_bytes,
            cuda_decode_submissions: self.cuda_decode_submissions,
            csa_record_device_ptrs: self.bindings[self.csa_record_binding_range.clone()]
                .iter()
                .map(|binding| binding.device_ptr() as usize)
                .collect(),
            csa_record_logical_shapes: self.bindings[self.csa_record_binding_range.clone()]
                .iter()
                .map(|binding| binding.logical_shape().to_vec())
                .collect(),
            csa_record_physical_shapes: self.bindings[self.csa_record_binding_range.clone()]
                .iter()
                .map(|binding| binding.physical_shape().to_vec())
                .collect(),
            csa_record_growth_events: self.csa_record_growth_events,
            kv_layout_seq_major: self.kv_layout.is_seq_major(),
            graph: CudaGraphDebugStats {
                enabled: self.graph_enabled,
                captures: self.graph_captures,
                replays: self.graph_replays,
                fallbacks: self.graph_fallbacks,
                invalidations: self.graph_invalidations,
                growth_keeps: self.graph_growth_keeps,
                allocation_counts: session.device_allocation_counts().unwrap_or_default(),
                raw_allocation_sites: session.raw_device_allocation_site_stats(),
                decline_reason: self.graph_decline_reason.clone(),
                growth_decision: self.graph_growth_decision.clone(),
                fallback_report: self.graph_fallback_report.clone(),
                device_token_loop_k: self.device_token_loop_k,
                device_token_loop_steps: self.device_token_loop_steps,
                verify_captures: self.verify_graph_captures,
                verify_replays: self.verify_graph_replays,
                verify_fallbacks: self.verify_graph_fallbacks,
                verify_invalidations: self.verify_graph_invalidations,
            },
        }
    }
}
