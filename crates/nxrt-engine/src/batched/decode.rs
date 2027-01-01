use super::*;

impl<'a> ContinuousBatchManager<'a> {
    pub(super) fn advance_row(
        &mut self,
        row: &mut ContinuousBatchRow,
    ) -> anyhow::Result<(TokenId, bool)> {
        let rate = row.pending_rate.take();
        let _binding = rate.as_ref().map(|rate| rate.enter());
        let token_id = match row
            .pending
            .take()
            .context("active continuous row has no pending token")?
        {
            // The row was sampled entirely on the device; its token id is
            // already selected and no host logits were ever materialized. The
            // request RNG was advanced when the token was drawn (`take_row_pending`),
            // so the seeded stream matches the host path.
            RowPending::DeviceToken(token_id) => token_id,
            RowPending::HostLogits(mut logits) => {
                let context = ProcessorContext {
                    prompt_tokens: &row.context_tokens,
                    generated_tokens: &row.state.generated_tokens,
                    generated_text: &row.state.generated_text,
                    step: row.state.step,
                };
                let probabilities = ProbabilitySnapshot::capture(
                    &row.options,
                    &logits,
                    row.chain.allocation_scope(),
                    row.chain.defined_token_ids(),
                )?;
                let token_id = select_next_token_with_rng(
                    logits.try_mut()?,
                    &context,
                    &row.options,
                    &row.chain,
                    &mut row.state.rng,
                )?;
                if let (Some(probabilities), Some(logprobs)) =
                    (probabilities, row.state.logprobs.as_mut())
                {
                    logprobs.push(probabilities.for_token(&logits, token_id)?);
                }
                token_id
            }
        };

        row.context_tokens.push(token_id);

        let mut emitted_token = None;
        let mut callback = |token| {
            emitted_token = Some(token);
            Ok(())
        };
        let finish_reason = commit_selected_token(
            crate::decode_loop::SelectionObservation::Immediate,
            &mut row.state,
            &row.context_tokens,
            token_id,
            &row.options,
            &row.chain,
            self.tokenizer,
            Some(&mut callback),
            None,
        )?;
        if let Some(token) = emitted_token {
            row.turn.stage_token(row.handle, token);
        }

        let finish_reason = match finish_reason {
            Some(reason) => Some(reason),
            None if row.state.generated_tokens.len() >= row.options.max_new_tokens => {
                Some(FinishReason::MaxTokens)
            }
            None if reached_context_limit(row.context_tokens.len(), row.max_context) => {
                Some(FinishReason::Length)
            }
            None => None,
        };

        if let Some(reason) = finish_reason {
            let result = finish_result(
                self.tokenizer,
                &row.state.generated_tokens,
                reason,
                row.state.prefix_cache_hit_len,
                row.state.logprobs.as_deref(),
                &row.options,
                crate::publication_decoder::PublicationContext::from_chain(&row.chain),
            )?;
            row.turn.stage_finished(row.handle, result);
            Ok((token_id, true))
        } else {
            Ok((token_id, false))
        }
    }

    /// Note that a decode step produced device-resident logits so the manager's
    /// D2H accounting (not the backend's) is authoritative for `logits_d2h_stats`.
    pub(super) fn account_device_step(&mut self, logits: &nxrt_decode::batch::BatchStepLogits) {
        if matches!(logits, nxrt_decode::batch::BatchStepLogits::Device(_)) {
            self.used_device_routing = true;
            self.routed_stats.steps += 1;
        }
    }

    /// Route one row's step logits: sample device-portable rows entirely on the
    /// device (only a 4-byte token id crosses the bus) and copy the full
    /// `[vocab]` row to the host only for rows that need it (history-dependent
    /// processors, logprobs). `buf_index` indexes the step's logits buffer
    /// (active-row order after `step_active`, physical row after `step_select`);
    /// `row_index` indexes `self.rows`.
    ///
    /// For a host-only backend (`Ort`/`HostRows`) every row is `Host`, so this
    /// is exactly the previous demux with no behavior change. The per-row win is
    /// realized only when the backend hands back a `Device` buffer.
    pub(super) fn take_row_pending(
        &mut self,
        logits: &mut nxrt_decode::batch::BatchStepLogits,
        row_index: usize,
        buf_index: usize,
    ) -> anyhow::Result<()> {
        let device_available = matches!(logits, nxrt_decode::batch::BatchStepLogits::Device(_));
        let row = self.rows[row_index]
            .as_mut()
            .context("continuous row is not assigned")?;
        let plan = crate::processors::device_sampling_plan(
            &row.chain,
            &row.options,
            row.state.custom_sampler.is_some(),
            device_available,
            device_available,
        );
        match plan {
            crate::processors::DeviceSamplingPlan::Greedy
            | crate::processors::DeviceSamplingPlan::Sampled => {
                let mut preview_rng = row.state.rng.clone();
                let params = nxrt_ir::sample_logits::DeviceSampleParams {
                    temperature: row.options.temperature,
                    top_k: row.options.top_k,
                    top_p: row.options.top_p,
                    min_p: row.options.min_p,
                    greedy: matches!(plan, crate::processors::DeviceSamplingPlan::Greedy),
                    // Draw from the same request RNG as the host categorical path
                    // so the seeded token stream is identical whether the row is
                    // routed to the device or the host.
                    rng_value: preview_rng.value_for(&row.options),
                    temperature_last: crate::processors::device_portable_temperature_last(
                        &row.chain,
                    )
                    .unwrap_or(false),
                };
                let token = device_sample_row(logits, buf_index, &params)?;
                row.state.rng = preview_rng;
                row.pending = Some(RowPending::DeviceToken(token));
                self.routed_stats.rows_device_sampled += 1;
                self.routed_stats.token_id_bytes += u128::from(TOKEN_ID_BYTES);
            }
            crate::processors::DeviceSamplingPlan::Host => {
                let host = take_row_logits(logits, buf_index, 0)?;
                if device_available {
                    self.routed_stats.bytes += host.len() as u128 * u128::from(LOGIT_BYTES);
                    self.routed_stats.rows_host_copied += 1;
                }
                row.pending = Some(RowPending::HostLogits(LogitsRow::from_host_row(host)));
            }
        }
        Ok(())
    }

    /// Record one batched forward and log the rows it carried.
    ///
    /// `seam` names which backend entry point issued it, because the two seams
    /// index their logits buffers differently and a wrong-seam row count would
    /// otherwise be invisible.
    pub(super) fn record_forward(&mut self, rows: usize, seam: &'static str) {
        self.occupancy.record_step(rows);
        tracing::debug!(
            seam,
            rows,
            max_batch = self.occupancy.max_batch,
            queued = self.queue.iter().len(),
            step = self.occupancy.steps,
            "continuous batch forward"
        );
    }

    pub(super) fn observe_forward(
        &self,
        rows: &[usize],
        positions: &[i64],
    ) -> crate::execution_metrics::BatchForwardObservation {
        let prompt = rows
            .iter()
            .filter(|&&index| {
                self.rows[index]
                    .as_ref()
                    .is_some_and(|row| row.state.generated_tokens.is_empty())
            })
            .count();
        let context = positions
            .iter()
            .filter_map(|&position| usize::try_from(position).ok())
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        crate::execution_metrics::BatchForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(prompt),
            crate::execution_metrics::ForwardRows(rows.len() - prompt),
            crate::execution_metrics::SequenceLength(context),
            crate::execution_metrics::BusyRequests(self.rows.iter().flatten().count()),
        )
    }

    pub(super) fn decode_next_pending_rows(
        &mut self,
        advancing_rows: &[usize],
    ) -> anyhow::Result<Vec<(usize, String)>> {
        if advancing_rows.is_empty() {
            return Ok(Vec::new());
        }
        if self.decode.supports_chunked_prefill() {
            return self.decode_next_pending_rows_chunked(advancing_rows);
        }
        self.decode_fused_rows(advancing_rows)?;
        Ok(Vec::new())
    }

    pub(super) fn decode_fused_rows(&mut self, advancing_rows: &[usize]) -> anyhow::Result<()> {
        // One physical batch owns one rate observation. Each pending row keeps
        // a share across scheduler yields; only the last selection/abort flushes
        // its duration and all selected rows into a scrape window together.
        let rate = crate::execution_metrics::rate_step();
        let _rate_binding = rate.enter();
        for &index in advancing_rows {
            if let Some(row) = &mut self.rows[index] {
                row.pending_rate = Some(rate.clone());
            }
        }
        let active_rows = self.decode.active_rows();
        if advancing_rows.len() == active_rows.len() {
            self.record_forward(active_rows.len(), "step_active");
            let mut input_ids = vec![0_i64; active_rows.len()];
            let mut position_ids = vec![0_i64; active_rows.len()];
            let mut completes_context = vec![false; active_rows.len()];
            for (active_index, &logical_row) in active_rows.iter().enumerate() {
                let row = self.rows[logical_row]
                    .as_ref()
                    .context("active continuous row is not assigned")?;
                let row_len = self
                    .decode
                    .row_len(logical_row)
                    .map_err(|e| anyhow::anyhow!("Failed to read continuous row length: {e}"))?;
                let token = *row.context_tokens.get(row_len).with_context(|| {
                    format!(
                        "continuous row {logical_row} has no token to advance at offset {row_len}"
                    )
                })?;
                input_ids[active_index] = i64::from(token);
                position_ids[active_index] = row_len as i64;
                completes_context[active_index] = row_len + 1 == row.context_tokens.len();
            }
            let execution = self.observe_forward(&active_rows, &position_ids);
            let _batch_owner = crate::execution_metrics::phase(
                crate::execution_metrics::ExecutionClass::NestedBatch,
            );
            let mut logits = self
                .decode
                .step_active(&input_ids, &position_ids)
                .map_err(|e| {
                    crate::execution_metrics::uncovered_operation();
                    anyhow::anyhow!("Continuous active static-cache step failed: {e}")
                })?;
            execution.completed();
            drop(_batch_owner);
            self.account_device_step(&logits);
            for (active_index, logical_row) in active_rows.into_iter().enumerate() {
                if completes_context[active_index] {
                    self.take_row_pending(&mut logits, logical_row, active_index)?;
                }
            }
            return Ok(());
        }

        let mut input_ids = vec![0_i64; self.max_batch()];
        let mut position_ids = vec![0_i64; self.max_batch()];
        let mut advance_rows = vec![false; self.max_batch()];
        let mut completes_context = vec![false; self.max_batch()];
        self.record_forward(advancing_rows.len(), "step_select");
        for (row_index, row) in self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| row.as_ref().map(|row| (row_index, row)))
        {
            if row.pending.is_none() {
                let row_len = self
                    .decode
                    .row_len(row_index)
                    .map_err(|e| anyhow::anyhow!("Failed to read continuous row length: {e}"))?;
                let token = *row.context_tokens.get(row_len).with_context(|| {
                    format!(
                        "continuous row {row_index} has no token to advance at offset {row_len}"
                    )
                })?;
                input_ids[row_index] = i64::from(token);
                position_ids[row_index] = row_len as i64;
                advance_rows[row_index] = true;
                completes_context[row_index] = row_len + 1 == row.context_tokens.len();
            }
        }
        let execution = self.observe_forward(advancing_rows, &position_ids);
        let _batch_owner =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let mut logits = self
            .decode
            .step_select(&input_ids, &position_ids, &advance_rows)
            .map_err(|e| {
                crate::execution_metrics::uncovered_operation();
                anyhow::anyhow!("Continuous static-cache decode step failed: {e}")
            })?;
        execution.completed();
        drop(_batch_owner);
        self.account_device_step(&logits);
        let extract_rows = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| {
                row.as_ref()
                    .is_some_and(|_| advance_rows[row_index] && completes_context[row_index])
                    .then_some(row_index)
            })
            .collect::<Vec<_>>();
        for physical_row in extract_rows {
            self.take_row_pending(&mut logits, physical_row, physical_row)?;
        }
        Ok(())
    }

    /// Chunked-prefill + decode-repay interleaved step for backends that
    /// support multi-token per-row prefill (`supports_chunked_prefill() == true`).
    ///
    /// Partitioning advancing rows into prefill candidates (>= 2 prompt tokens left)
    /// and `decode_rows` (1 token left to produce logits) lets active decoders
    /// emit tokens every step while new arrivals prefill in bounded chunks
    /// governed by [`DecodeRepayPacer`].
    pub(super) fn decode_next_pending_rows_chunked(
        &mut self,
        advancing_rows: &[usize],
    ) -> anyhow::Result<Vec<(usize, String)>> {
        let independent = self.decode.interleaves_independent_rows();
        let mut failures = Vec::new();
        let mut prefill = self.prefill_pacer.round();
        let mut decode_rows = Vec::new();
        for &row_index in advancing_rows {
            let row = self.rows[row_index]
                .as_mut()
                .context("advancing continuous row is not assigned")?;
            let context_len = row.context_tokens.len();
            let row_len = match row.resume_position(self.decode.as_mut(), row_index) {
                Ok(position) => position,
                Err(error) if independent => {
                    failures.push((row_index, format!("{error:#}")));
                    continue;
                }
                Err(error) => return Err(error),
            };
            if row_len + 1 < context_len {
                prefill.offer(
                    row_index,
                    row_len..context_len,
                    row.state.prefix_cache_hit_len,
                    self.decode.prefill_boundary(row_index),
                );
            } else {
                decode_rows.push((row_index, row_len));
            }
        }

        if let Some(chunk) = prefill.admit(decode_rows.len()) {
            let index = chunk.row;
            if let Err(error) = self.run_prefill_chunk(chunk) {
                if !independent {
                    return Err(error);
                }
                failures.push((index, format!("{error:#}")));
            }
        }
        if independent {
            for (index, position) in decode_rows {
                if let Err(error) = self.decode_interleaved_row(index, position) {
                    failures.push((
                        index,
                        format!("continuous decode row {index} failed: {error:#}"),
                    ));
                }
            }
        } else if !decode_rows.is_empty() {
            self.decode_coupled_rows(decode_rows)?;
        }
        Ok(failures)
    }

    pub(super) fn run_prefill_chunk(&mut self, chunk: PrefillChunk) -> anyhow::Result<()> {
        let PrefillChunk {
            row: row_index,
            tokens,
            want_logits,
        } = chunk;
        let row_len = tokens.start;
        let end = tokens.end;
        let token_ids: Vec<i64> = {
            let row = self.rows[row_index]
                .as_ref()
                .context("prefill continuous row is not assigned")?;
            row.context_tokens[tokens]
                .iter()
                .map(|&t| i64::from(t))
                .collect()
        };
        let rate = if want_logits {
            let rate = crate::execution_metrics::rate_step();
            if let Some(row) = &mut self.rows[row_index] {
                row.pending_rate = Some(rate.clone());
            }
            Some(rate)
        } else {
            None
        };
        let _rate_binding = rate.as_ref().map(|r| r.enter());
        self.record_forward(1, "prefill_row_chunk");
        let execution = crate::execution_metrics::BatchForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(token_ids.len()),
            crate::execution_metrics::ForwardRows(0),
            crate::execution_metrics::SequenceLength(end),
            crate::execution_metrics::BusyRequests(self.rows.iter().flatten().count()),
        );
        let _batch_owner =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let started = std::time::Instant::now();
        let maybe_logits = self
            .decode
            .prefill_row_chunk(row_index, &token_ids, row_len, want_logits)
            .map_err(|e| {
                crate::execution_metrics::uncovered_operation();
                anyhow::anyhow!("Continuous chunked prefill failed for row {row_index}: {e}")
            })?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        execution.completed();
        drop(_batch_owner);
        self.prefill_pacer.charge_prefill(elapsed_ms);
        if want_logits {
            let row_logits = maybe_logits.with_context(|| {
                format!(
                    "chunked prefill for row {row_index} completed prompt without returning logits"
                )
            })?;
            let mut wrapped = nxrt_decode::batch::BatchStepLogits::HostRows(vec![Some(row_logits)]);
            self.take_row_pending(&mut wrapped, row_index, 0)?;
        }
        Ok(())
    }

    pub(super) fn decode_interleaved_row(
        &mut self,
        index: usize,
        position: usize,
    ) -> anyhow::Result<()> {
        let rate = crate::execution_metrics::rate_step();
        let _binding = rate.enter();
        let row = self.rows[index]
            .as_mut()
            .context("missing interleaved row")?;
        let token = *row
            .context_tokens
            .get(position)
            .context("missing interleaved token")?;
        row.pending_rate = Some(rate.clone());
        self.record_forward(1, "interleaved_row");
        let observation = self.observe_forward(&[index], &[position as i64]);
        let phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let start = std::time::Instant::now();
        let logits = self
            .decode
            .prefill_row_chunk(index, &[i64::from(token)], position, true)
            .inspect_err(|_| crate::execution_metrics::uncovered_operation())?
            .context("interleaved single-row forward returned no logits")?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        observation.completed();
        drop(phase);
        self.prefill_pacer.repay_decode(elapsed);
        let mut wrapped = nxrt_decode::batch::BatchStepLogits::HostRows(vec![Some(logits)]);
        self.take_row_pending(&mut wrapped, index, 0)
    }

    pub(super) fn decode_coupled_rows(
        &mut self,
        decode_rows: Vec<(usize, usize)>,
    ) -> anyhow::Result<()> {
        let rate = crate::execution_metrics::rate_step();
        let _rate_binding = rate.enter();
        for &(row_index, _) in &decode_rows {
            if let Some(row) = &mut self.rows[row_index] {
                row.pending_rate = Some(rate.clone());
            }
        }

        let mut input_ids = vec![0_i64; self.max_batch()];
        let mut position_ids = vec![0_i64; self.max_batch()];
        let mut advance_rows = vec![false; self.max_batch()];
        let mut decode_indices = Vec::with_capacity(decode_rows.len());
        self.record_forward(decode_rows.len(), "step_select_decode");
        for (row_index, row_len) in decode_rows {
            let row = self.rows[row_index]
                .as_ref()
                .context("decode continuous row is not assigned")?;
            let token = *row.context_tokens.get(row_len).with_context(|| {
                format!("continuous row {row_index} has no token to advance at offset {row_len}")
            })?;
            input_ids[row_index] = i64::from(token);
            position_ids[row_index] = row_len as i64;
            advance_rows[row_index] = true;
            decode_indices.push(row_index);
        }
        let execution = self.observe_forward(&decode_indices, &position_ids);
        let _batch_owner =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let started = std::time::Instant::now();
        let mut logits = self
            .decode
            .step_select(&input_ids, &position_ids, &advance_rows)
            .map_err(|e| {
                crate::execution_metrics::uncovered_operation();
                anyhow::anyhow!("Continuous interleaved decode step failed: {e}")
            })?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        execution.completed();
        drop(_batch_owner);
        self.prefill_pacer.repay_decode(elapsed_ms);
        self.account_device_step(&logits);
        for physical_row in decode_indices {
            self.take_row_pending(&mut logits, physical_row, physical_row)?;
        }
        Ok(())
    }
}
