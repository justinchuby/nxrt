use super::*;

impl NativeDecodeSession {
    /// Run one target step with arbitrary named tensors supplied by pipeline
    /// routing. Generated roles (token ids, attention mask, and position ids)
    /// come from `DecoderAbi`; every other non-KV graph input is resolved by its
    /// exact graph port name from `step_inputs`.
    pub(crate) fn decode_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<LogitsBatch> {
        self.decode_with_cpu_purpose(
            token_ids,
            past_len,
            step_inputs,
            cpu::NativeCpuForwardPurpose::Generation,
        )
    }

    pub(crate) fn decode_next_logits_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<LogitsBatch> {
        self.decode_with_cpu_purpose(
            token_ids,
            past_len,
            step_inputs,
            cpu::NativeCpuForwardPurpose::NextToken,
        )
    }

    pub(crate) fn validate_historical_host_arena(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !(self.cpu_kv.is_some()
                && route_decode_inline_decision(
                    self.decode_inline,
                    self.session.decode_inline_ready(),
                    1,
                    self.has_eager_step_inputs()
                )),
            "historical storage isolation for the loaded decode-inline sibling family is not implemented yet; preserve the original target owner"
        );
        let funding = self.semantic_payload_scope()?.host_resource_funding()?;
        self.session.validate_temporary_host_arena(&funding).context("validate actual target Host arena and allocation authority before Model publication")
    }

    /// Prepare only storage: no model input or seed executes here. The complete
    /// anchor continues to own CPU/KV/node/RNG/cursor/conditioning semantics.
    pub(crate) fn begin_historical_host_arena(
        &mut self,
        maximum_runs: usize,
    ) -> anyhow::Result<nxrt_session::HostArenaTicket> {
        anyhow::ensure!(
            !(self.cpu_kv.is_some()
                && route_decode_inline_decision(
                    self.decode_inline,
                    self.session.decode_inline_ready(),
                    1,
                    self.has_eager_step_inputs()
                )),
            "historical storage isolation for the loaded decode-inline sibling family is not implemented yet; keep this target's original owner and do not advertise complete replay support"
        );
        let funding = self.semantic_payload_scope()?.host_resource_funding().context("obtain the original target Host books/process authority before historical arena admission")?;
        self.session.begin_temporary_host_arena(&funding, maximum_runs).context("admit and move-preserve original target Host activation storage before historical replay")
    }

    pub(crate) fn finish_historical_host_arena(
        &mut self,
        ticket: nxrt_session::HostArenaTicket,
    ) -> anyhow::Result<()> {
        self.session.finish_temporary_host_arena(ticket).context("retire only temporary historical target storage and return the original arena; failure invalidates this generation")
    }

    /// Execute an actual historical input. Fresh invocation-only inputs and
    /// conditioning keep their original provider's retirement authority; old
    /// committed state is never assigned a candidate's retirement intent.
    pub(crate) fn decode_historical_replay_input(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        arena: &nxrt_session::HostArenaTicket,
    ) -> anyhow::Result<LogitsBatch> {
        anyhow::ensure!(
            self.supports_past_snapshots(),
            "historical Native replay requires complete Host-owned decoder state; use the admitted original target"
        );
        self.decode_with_cpu_purpose(
            token_ids,
            past_len,
            &[],
            cpu::NativeCpuForwardPurpose::HistoricalReplay(arena),
        )
    }

    pub(super) fn decode_with_cpu_purpose(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        purpose: cpu::NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<LogitsBatch> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_state_restore_healthy()?;
        }
        if token_ids.is_empty()
            && self
                .step_input_name(NativeStepInputSource::InputsEmbeds)
                .is_none()
        {
            bail!("native decode requires at least one token");
        }
        if past_len != self.current_len {
            bail!(
                "native decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        if self.fixed_attention_context.is_some() {
            self.check_fixed_attention_context(
                past_len,
                self.invocation_sequence_rows(token_ids, step_inputs)?,
            )?;
        }
        if step_inputs.is_empty()
            && !matches!(purpose, cpu::NativeCpuForwardPurpose::HistoricalReplay(_))
            && self.route_prefill(token_ids.len())
        {
            let mode = if matches!(purpose, cpu::NativeCpuForwardPurpose::NextToken) {
                split_prefill::Output::LastLogits
            } else {
                split_prefill::Output::AllLogits
            };
            return self.run_prefill(token_ids.len(), mode, |worker| {
                worker.decode_with_cpu_purpose(token_ids, 0, &[], purpose)
            });
        }
        // A step input belongs to specific token positions, so it can only be
        // chunked when its leading sequence axis matches this step's tokens
        // (an `inputs_embeds` prefill is exactly that: one row per token). A
        // step input shaped any other way is not sliceable, so that forward
        // stays whole rather than being fed a mismatched slice.
        let chunkable_step_inputs = step_inputs
            .iter()
            .all(|(_, tensor)| sequence_aligned_rows(tensor) == Some(token_ids.len()));
        // Small `Generation` verify batches (`S <= 12`) must stay unchunked on
        // the automatic plugin prefill ladder so single-forward verify traces
        // and multi-row hidden taps cover the full verify window; explicit
        // `prefill_chunk_size` overrides are still honored.
        let suppress_auto_ladder_for_verify = self.prefill_chunk_size.is_none()
            && matches!(purpose, cpu::NativeCpuForwardPurpose::Generation)
            && token_ids.len() <= 12;
        let chunks = if step_inputs.is_empty()
            && matches!(purpose, cpu::NativeCpuForwardPurpose::NextToken)
        {
            self.next_token_chunks(token_ids, past_len)
        } else if chunkable_step_inputs && !suppress_auto_ladder_for_verify {
            prefill_chunk_plan_with_interactive_cap(
                self.prefill_chunk_size,
                self.interactive_prefill_chunk_cap,
                self.has_plugin_fused,
                self.has_sparse_indexed_attention,
                false,
                matches!(purpose, cpu::NativeCpuForwardPurpose::HistoricalReplay(_)),
                self.fixed_attention_context,
                past_len,
                token_ids.len(),
            )
        } else {
            None
        };
        let Some(chunks) = chunks else {
            return self.decode_forward(token_ids, past_len, step_inputs, purpose);
        };
        // `Generation` callers (including `decode_verify`) consume every row
        // of the returned `LogitsBatch`, so keep `Generation` on every chunk
        // and concatenate all chunk rows. `NextToken`/`HistoricalReplay` only
        // consume the final chunk's logits, so earlier chunks use `NextToken`
        // (single-row `logits_indices` when declared) to skip discarded heads.
        let keep_all_rows = matches!(purpose, cpu::NativeCpuForwardPurpose::Generation);
        let mut collected_rows = Vec::new();
        let mut collected_mtp_rows: usize = 0;
        let mut collected_mtp_hidden: Vec<f32> = Vec::new();
        let mut collected_tap_rows: usize = 0;
        let mut collected_tap_features: Vec<f32> = Vec::new();
        let mut logits = LogitsBatch::empty();
        let mut offset = 0usize;
        for chunk_len in chunks {
            let slice = &token_ids[offset..offset + chunk_len];
            let past_len = self.current_len;
            let sliced = slice_step_inputs(
                step_inputs,
                offset,
                slice.len(),
                &tensor::host_tensors_for_session(&self.session)?,
            )?;
            let is_last_chunk = offset + slice.len() >= token_ids.len();
            let chunk_purpose = if keep_all_rows
                || is_last_chunk
                || matches!(purpose, cpu::NativeCpuForwardPurpose::HistoricalReplay(_))
            {
                purpose
            } else {
                cpu::NativeCpuForwardPurpose::NextToken
            };
            let chunk_logits = self.decode_forward(slice, past_len, &sliced, chunk_purpose)?;
            if let Some((rows, data)) = &self.last_mtp_hidden_rows {
                collected_mtp_rows += *rows;
                collected_mtp_hidden.extend_from_slice(data);
            }
            if let Some((rows, data)) = &self.last_tap_features {
                collected_tap_rows += *rows;
                collected_tap_features.extend_from_slice(data);
            }
            if keep_all_rows {
                collected_rows.extend(chunk_logits);
            } else {
                logits = chunk_logits;
            }
            offset += slice.len();
            if offset < token_ids.len()
                && let Some(scope) = self.prefill_progress.as_ref()
            {
                scope
                    .control
                    .check(crate::GenerationBoundary::AfterDecoderForward)?;
                scope
                    .control
                    .report_prompt_progress(crate::pipeline::PromptProgress {
                        total: scope.total,
                        cache: scope.cache,
                        processed: (scope.base_processed + offset).min(scope.total),
                        elapsed: scope.base_elapsed + scope.started.elapsed(),
                    })?;
            }
        }
        if collected_mtp_rows > 0 {
            self.last_mtp_hidden_rows = Some((collected_mtp_rows, collected_mtp_hidden));
        }
        if collected_tap_rows > 0 {
            self.last_tap_features = Some((collected_tap_rows, collected_tap_features));
        }
        Ok(if keep_all_rows {
            LogitsBatch::from_rows(collected_rows)
        } else {
            logits
        })
    }

    pub(super) fn check_fixed_attention_context(
        &self,
        past_len: usize,
        rows: usize,
    ) -> anyhow::Result<()> {
        if let Some(limit) = self.fixed_attention_context {
            anyhow::ensure!(
                rows <= limit.saturating_sub(past_len) && past_len <= limit,
                "Native Host decoder cannot append {rows} positions to {past_len} committed positions: \
                 its prepared context limit is {limit} and the graph declares invariant replacement \
                 attention state, not a migratable prefix. Shorten the input or prepare a new \
                 decoder at a larger supported context and replay the history; live migration is unsupported."
            );
        }
        Ok(())
    }

    /// One forward over `token_ids`, with no chunking.
    pub(super) fn decode_forward(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        purpose: cpu::NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<LogitsBatch> {
        anyhow::ensure!(
            !self.has_resident_plan(),
            "trusted Device decoder requires the named Engine resident turn; use append-only conversation generation"
        );
        self.maybe_enable_decode_inline(token_ids);
        if self.cuda.is_some() {
            let last_logits_only = !matches!(purpose, cpu::NativeCpuForwardPurpose::Generation);
            return self
                .decode_cuda(token_ids, past_len, step_inputs, last_logits_only)
                .map(LogitsBatch::from_host_rows);
        }
        if self.cpu_kv.is_some() {
            return match self.decode_cpu_inplace(
                token_ids,
                past_len,
                false,
                step_inputs,
                purpose,
            )? {
                NativeCpuDecodeResult::Logits(logits) => Ok(logits),
                NativeCpuDecodeResult::Token(_) | NativeCpuDecodeResult::Verified(..) => {
                    unreachable!("logits decode requested")
                }
            };
        }
        match self.decode_cpu(token_ids, past_len, false, step_inputs, purpose)? {
            NativeCpuDecodeResult::Logits(logits) => Ok(logits),
            NativeCpuDecodeResult::Token(_) | NativeCpuDecodeResult::Verified(..) => {
                unreachable!("logits decode requested")
            }
        }
    }

    /// Inc-1b PR-2: lazily probe and, if the model is eligible, build the
    /// decode-specialized inlined-body sibling executor at the **first decode
    /// step** (not at load — only models that actually take the hybrid decode
    /// path pay the transform+compile, once). Graph-property gated: the sibling
    /// is built iff the decode graph has a single-trip-eligible recurrent
    /// `Scan`. A probe that finds no such `Scan` latches `Disabled`, so a dense
    /// decoder never builds a sibling, never retries, and stays byte-identical
    /// on the main path.
    ///
    /// "Byte-identical" here is the *inline-sibling-vs-main-executor* property,
    /// verified by the Scan-equivalence tests
    /// (`decode_inline_sibling_is_byte_exact_with_scan_and_preserves_state` and
    /// its persistent-state sibling): when a single-trip `Scan` IS lowered, the
    /// sibling reproduces the main executor's result exactly, including a
    /// non-zero loop-carried recurrent state. It is NOT a claim that the main
    /// executor mishandles recurrent state — it does not (confirmed on the real
    /// Qwen3 GDN hybrid, whose recurrence is expressed as ordinary custom ops
    /// with top-level `past/present` state I/O and therefore has NO `Scan` at
    /// all: it latches `Disabled` and runs entirely on the main executor, eager
    /// multi-token verify forwards included, bit-matching an m=1 greedy step).
    ///
    /// A build failure is non-fatal: it latches `Disabled` and decode proceeds
    /// on the main executor.
    pub(super) fn maybe_enable_decode_inline(&mut self, token_ids: &[TokenId]) {
        if self.decode_inline != DecodeInlineState::Untried {
            return;
        }
        // Probe at the first genuine decode step (a single new token); a
        // multi-token prefill step is not a decode step and keeps the main plan.
        if token_ids.len() != 1 {
            return;
        }
        self.decode_inline = match self.session.enable_decode_inline() {
            Ok(true) => {
                tracing::debug!("Inc-1b: decode-inline plan enabled (single-trip Scan lowered)");
                DecodeInlineState::Enabled
            }
            Ok(false) => DecodeInlineState::Disabled,
            Err(error) => {
                tracing::warn!(
                    "Inc-1b: decode-inline plan build failed, staying on the Scan child-session \
                     path: {error}"
                );
                DecodeInlineState::Disabled
            }
        };
    }

    /// Only a single token without per-step uploads may use the
    /// single-trip Scan specialization. Keep prefill on the main plan.
    pub(super) fn decode_program(&self, token_ids: &[TokenId]) -> nxrt_session::ProgramTarget {
        if route_decode_inline_decision(
            self.decode_inline,
            self.session.decode_inline_ready(),
            token_ids.len(),
            self.has_eager_step_inputs(),
        ) {
            nxrt_session::ProgramTarget::DecodeInline
        } else {
            nxrt_session::ProgramTarget::Main
        }
    }
}
