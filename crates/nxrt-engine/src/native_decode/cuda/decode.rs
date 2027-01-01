use super::*;

impl NativeDecodeSession {
    /// True when the decoder declares any `inputs_embeds` or generic `Routed`
    /// step input — the ports that must be uploaded per step and therefore force
    /// the eager (uncaptured) CUDA device path in [`Self::decode_cuda`], and are
    /// excluded from the decode-inline fast path by `decode_program`.
    pub(in super::super) fn has_eager_step_inputs(&self) -> bool {
        self.step_input_name(NativeStepInputSource::InputsEmbeds)
            .is_some()
            || self
                .step_input_name(NativeStepInputSource::Routed)
                .is_some()
    }

    /// Inc3c captured single-token decode for decoders with `inputs_embeds`
    /// and/or routed ports. Instead of re-binding fresh owned inputs (the eager
    /// path), it writes the one-token embedding + routed bytes into their
    /// **persistent** device bindings — mirroring how the token path writes the
    /// token id via [`DecodeCudaState::write_decode_inputs`] — then drives the
    /// CUDA-graph warmup/capture/replay state machine (`run_bound_step`). The mask
    /// is frozen to the physical bucket (capture-eligible) and the KV cache stays
    /// device-resident and is advanced inside the captured graph, exactly like
    /// the token-id captured path. This is the Inc3c perf lever: it recovers the
    /// graph-capture fast path the eager per-step uploads forfeited.
    pub(super) fn decode_cuda_captured_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &[(String, Tensor)],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        debug_assert_eq!(
            token_ids.len(),
            1,
            "captured step-input path is single-token"
        );
        super::super::NATIVE_DECODER_CAPTURED_STEP_INPUT_DECODES
            .fetch_add(1, super::super::AtomicOrdering::Relaxed);
        let position = past_len;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        // Freeze the mask to the physical bucket so the step stays capture
        // eligible (identical to the token-id captured path); bucket growth
        // re-captures against the new buffers.
        let mask_expose = state.decode_mask_expose_len(total_len);
        state.extend_mask(if grew { 0 } else { past_len }, total_len, mask_expose)?;
        state.write_captured_step_inputs(supplied, position)?;

        let step_profile = CudaStepProfile::begin(past_len, total_len);
        let mut step_wall = CudaStepWallBreakdown::default();
        let run_start = std::time::Instant::now();
        if let Err(error) =
            state.run_bound_step(&mut self.session, &self.trace, ProgramTarget::Main, 1)
        {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA decoder forward pass failed{diagnosis}"
            )));
        }
        step_wall.run_ms = run_start.elapsed().as_secs_f64() * 1_000.0;
        let logits_start = std::time::Instant::now();
        let logits = state.read_logits()?;
        step_wall.logits_read_ms = logits_start.elapsed().as_secs_f64() * 1_000.0;
        // Detection-before-consumption: piggyback on the single logits sync to
        // poll the shared capture-error word (mirrors the token captured path).
        let capture_check_start = std::time::Instant::now();
        let capture_error = self.session.check_device_capture_error()?;
        step_wall.capture_check_ms = capture_check_start.elapsed().as_secs_f64() * 1_000.0;
        if capture_error != 0 {
            let _ = self
                .cuda
                .as_mut()
                .context("CUDA decode state is not initialized")?
                .invalidate_graph(&mut self.session);
            bail!(
                "native CUDA decoder aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay of a per-step-input decode; the produced token was rejected before consumption and the decode graph was invalidated"
            );
        }
        let finite_check_start = std::time::Instant::now();
        if logits.iter().flatten().any(|value| !value.is_finite()) {
            bail!("native decoder produced non-finite logits");
        }
        step_wall.finite_check_ms = finite_check_start.elapsed().as_secs_f64() * 1_000.0;
        if let Some(profile) = step_profile {
            profile.finish("captured_step_inputs", step_wall);
        }
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        Ok(logits)
    }

    /// [`Self::decode_cuda_captured_step_inputs`], but selecting the greedy token
    /// with the device argmax instead of returning host logits.
    ///
    /// The forward pass is the identical captured replay; only the epilogue
    /// differs, and that epilogue is where the cost was. Reading logits moves the
    /// whole vocabulary to the host every token — 404 KB for this repo's 202048
    /// -entry vocabulary — drains the stream to do it, and then walks all 202048
    /// values on the CPU for the finiteness check. Reading the greedy result
    /// moves eight bytes.
    ///
    /// Tie-breaking is `device_argmax`'s lowest-index rule, which is the same
    /// rule the host `sample_greedy` uses, so the token stream is unchanged.
    /// The device argmax also returns the shared capture-error word, so the
    /// detection-before-consumption check is preserved without a second sync
    /// (this is why there is no separate `check_device_capture_error` call).
    ///
    /// The dropped non-finite check is not a loss of safety here: a NaN logit
    /// cannot win an argmax whose comparison is a strict `>` seeded from
    /// negative infinity, and the capture-error word still catches a device-side
    /// violation. The host path keeps its check, since it is the path that hands
    /// raw logits to processors.
    pub(crate) fn decode_cuda_captured_step_inputs_greedy(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &[(String, Tensor)],
    ) -> anyhow::Result<TokenId> {
        crate::execution_metrics::uncovered_operation();
        debug_assert_eq!(
            token_ids.len(),
            1,
            "captured step-input path is single-token"
        );
        super::super::NATIVE_DECODER_CAPTURED_STEP_INPUT_DECODES
            .fetch_add(1, super::super::AtomicOrdering::Relaxed);
        let position = past_len;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        let mask_expose = state.decode_mask_expose_len(total_len);
        state.extend_mask(if grew { 0 } else { past_len }, total_len, mask_expose)?;
        state.write_captured_step_inputs(supplied, position)?;

        if let Err(error) =
            state.run_bound_step(&mut self.session, &self.trace, ProgramTarget::Main, 1)
        {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA decoder forward pass failed{diagnosis}"
            )));
        }
        let (token_id, capture_error) = state.read_greedy_result(&mut self.session)?;
        if capture_error != 0 {
            let _ = state.invalidate_graph(&mut self.session);
            bail!(
                "native CUDA decoder aborted: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay of a per-step-input greedy decode; the produced token was rejected before consumption and the decode graph was invalidated"
            );
        }
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        Ok(token_id)
    }

    /// Whether a single-token step carrying routed per-step ports can take the
    /// captured device-argmax epilogue above.
    pub(crate) fn captured_step_input_greedy_supported(&self) -> bool {
        self.has_eager_step_inputs()
            && self
                .cuda
                .as_ref()
                .is_some_and(|state| state.capture_step_inputs && state.greedy_fastpath_supported())
    }

    /// Generic eager CUDA decode step for decoders with `inputs_embeds` and/or
    /// arbitrary `Routed` ports (Inc3a embeds, generalized in Inc3b). Builds the
    /// owned per-step upload set from **every** declared non-KV step input the
    /// same way the CPU path does (`prepare_cpu_step_inputs`) — generating token
    /// ids / position ids, pulling `inputs_embeds`/routed tensors from `supplied`
    /// by exact graph-port name — with the single CUDA-specific exclusion that
    /// `attention_mask` is a **persistent device binding** (filled by
    /// `extend_mask`), never an owned input. So only the small per-step tensors
    /// (embedding + any routed hidden/state, one token's worth) cross host→
    /// device; the attention mask and KV cache stay device-resident on the GPU.
    pub(super) fn decode_cuda_eager_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &[(String, Tensor)],
        logits_row: Option<usize>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let owned = self
            .prepare_cuda_owned_step_inputs(token_ids, past_len, total_len, supplied, logits_row)?;

        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        // These uploads are fresh device inputs every step, so this path is not
        // CUDA-graph captured; expose the growing logical mask width (matching the
        // eager token forward) rather than freezing to physical capacity.
        state.extend_mask(if grew { 0 } else { past_len }, total_len, total_len)?;

        self.run_cuda_eager_rows_owned(owned, total_len, total_len - past_len, "decoder")
    }

    /// Build the owned per-step upload set for the eager CUDA path from every
    /// declared non-KV step input, mirroring the CPU `prepare_cpu_step_inputs`
    /// contract but skipping `attention_mask` (a persistent CUDA device binding).
    /// Errors on any routed port that was not supplied, or any supplied tensor
    /// that maps to no declared port — the same validation the CPU path applies.
    pub(super) fn prepare_cuda_owned_step_inputs<'a>(
        &self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        supplied: &'a [(String, Tensor)],
        logits_row: Option<usize>,
    ) -> anyhow::Result<Vec<(String, std::borrow::Cow<'a, Tensor>)>> {
        use std::borrow::Cow;
        let mut supplied_map = cuda_supplied_step_inputs(supplied)?;
        let rows = total_len - past_len;

        let mut owned = Vec::with_capacity(self.step_inputs.len());
        for binding in &self.step_inputs {
            let tensor = match binding.source {
                // The attention mask is a persistent device binding on CUDA
                // (filled by `extend_mask`), never an owned per-step upload.
                NativeStepInputSource::AttentionMask => continue,
                NativeStepInputSource::TokenIds => {
                    let ids = token_ids.iter().map(|&id| i64::from(id)).collect::<Vec<_>>();
                    Cow::Owned(Tensor::from_i64(&[1, token_ids.len()], &ids)?)
                }
                NativeStepInputSource::PositionIds => {
                    self.cuda_step_position(
                        supplied_map.remove(binding.name.as_str()), past_len, total_len,
                    )?
                }
                NativeStepInputSource::InputsEmbeds => supplied_map
                    .remove(binding.name.as_str())
                    .map(Cow::Borrowed)
                    .with_context(|| {
                        format!(
                            "declared inputs_embeds input '{}' was not supplied to the native CUDA decode step; route the current embedding component output to this exact decoder port",
                            binding.name
                        )
                    })?,
                NativeStepInputSource::LogitsIndices => {
                    Cow::Owned(if let Some(row) = logits_row {
                        Tensor::from_i64(&[1], &[row as i64])?
                    } else {
                        let all: Vec<i64> = (0..rows as i64).collect();
                        Tensor::from_i64(&[rows], &all)?
                    })
                }
                NativeStepInputSource::CacheWriteStart|NativeStepInputSource::CacheValidLength=>bail!("fixed TensorScatter decoder ports require Native CPU"),
                NativeStepInputSource::ValidTokens => {
                    bail!("Native CUDA does not admit the host-bound valid-tokens role");
                }
                NativeStepInputSource::Routed => supplied_map
                    .remove(binding.name.as_str())
                    .map(Cow::Borrowed)
                    .with_context(|| {
                        format!(
                            "native CUDA decode graph input '{}' has no generated role and no routed step tensor; declare a pipeline dataflow edge to this exact decoder port",
                            binding.name
                        )
                    })?,
            };
            owned.push((binding.name.clone(), tensor));
        }

        if !supplied_map.is_empty() {
            let mut unknown = supplied_map.keys().copied().collect::<Vec<_>>();
            unknown.sort_unstable();
            bail!(
                "native CUDA decode received routed step inputs that are not declared graph ports: {unknown:?}"
            );
        }
        Ok(owned)
    }

    /// Speculative **verify** primitive (option (b): the safe eager M=K path).
    ///
    /// Runs the `draft` candidate tokens (K = `draft.len()`) through the target
    /// in a single eager forward and returns `[K, vocab]` host logits — one
    /// predicted-distribution row per draft position. This is the primitive
    /// WP2/WP3 build on: the driver compares each row's argmax against `draft`
    /// to find the accepted prefix (plus the free bonus token) and then rewinds
    /// the device KV to the committed length.
    ///
    /// It never enters the M=1 captured-graph greedy hot path — it always takes
    /// the eager multi-token forward (`decode_cuda_eager`) so the 762 tok/s plain
    /// path stays byte-identical. Greedy is the target regime, but returning raw
    /// logits also lets a driver fall back to host sampling for non-greedy
    /// requests. `past` must equal the committed length (`current_len`).
    pub fn decode_verify(&mut self, draft: &[TokenId], past: usize) -> anyhow::Result<LogitsBatch> {
        if draft.is_empty() {
            bail!("native decode_verify requires at least one draft token");
        }
        if past != self.current_len {
            bail!(
                "native decode_verify past length mismatch: caller supplied {past}, adapter holds {}",
                self.current_len
            );
        }
        if self.cuda.is_some() {
            return self
                .decode_cuda_eager(draft, past)
                .map(LogitsBatch::from_host_rows);
        }
        // CPU/Plugin sessions run any M>1 forward eagerly through the shared
        // decode path, which preserves all preflight guards and explicit
        // chunking while keeping small speculative verify batches (`S <= 12`)
        // unchunked for single-forward trajectory capture.
        <Self as DecodeBackend>::decode(self, draft, past)
    }

    /// Eager multi-token (M=K) CUDA forward used by the verify primitive.
    ///
    /// Self-contained on purpose: it mirrors `decode_cuda`'s eager branch but is
    /// a *separate* method so the M=1 captured-graph hot path in `decode_cuda`
    /// stays byte-identical and out of verify's blast radius. It invalidates any
    /// captured graph (option (b) captures nothing), rebuilds host `[1,K]`
    /// input/position tensors, runs against the device KV/mask bindings, and
    /// advances the KV logical length to `past_len + K`.
    ///
    /// The whole pass is wrapped in its own trace span so Deckard's per-op
    /// timings under it remain attributable to the verify forward.
    pub(super) fn decode_cuda_eager(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let _verify_span = self
            .trace
            .span("native_decode_verify", "spec")
            .with_args(Args::new().with("rows", token_ids.len() as u64));
        let total_len = past_len
            .checked_add(token_ids.len())
            .context("native decode context length overflow")?;
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native CUDA decoder has no token input binding")?
            .to_owned();
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(if grew { 0 } else { past_len }, total_len, total_len)?;
        // Option-c: when verify capture is configured and this verify hits the
        // fixed width M, run it through the captured Verify graph slot (replayable
        // across steps) instead of the eager per-op-launch path. A tail verify at
        // width != M falls through to the eager path, which leaves the captured
        // verify graph installed for the next full-width step.
        if self.verify_capture_width() == Some(token_ids.len()) {
            return self.run_verify_captured(token_ids, past_len, total_len);
        }
        self.run_cuda_eager_rows(
            token_ids,
            past_len,
            total_len,
            &token_input,
            position_input.as_deref(),
            None,
            "verify",
        )
    }

    pub(crate) fn decode_cuda_greedy(
        &mut self,
        token_id: TokenId,
        past_len: usize,
    ) -> anyhow::Result<TokenId> {
        crate::execution_metrics::uncovered_operation();
        let target = self.decode_program(std::slice::from_ref(&token_id));
        let total_len = past_len
            .checked_add(1)
            .context("native decode context length overflow")?;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(
            if grew { 0 } else { past_len },
            total_len,
            state.decode_mask_expose_len(total_len),
        )?;
        state.write_decode_inputs(token_id, past_len)?;
        if let Err(error) = state.run_bound_step(&mut self.session, &self.trace, target, 1) {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA decoder forward pass failed for {target:?}{diagnosis}"
            )));
        }
        let (token_id, capture_error) = state.read_greedy_result(&mut self.session)?;
        if capture_error != 0 {
            let _ = state.invalidate_graph(&mut self.session);
            bail!(
                "native CUDA decoder aborted for {target:?}: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay; the produced token was rejected before consumption and the decode graph was invalidated"
            );
        }
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        Ok(token_id)
    }

    /// The configured device-token-loop chain depth for this session (`0` when
    /// the loop is disabled or the topology is not device-loopable).
    pub(crate) fn device_token_loop_k(&self) -> usize {
        self.cuda
            .as_ref()
            .map_or(0, DecodeCudaState::device_token_loop_k)
    }

    /// Device-resident token-feedback loop (opt-in via
    /// `NXRT_DEVICE_TOKEN_LOOP`): enqueue up to `k_request` captured decode
    /// replays back-to-back with a device token-writer stitched between them, so
    /// the host leaves the per-step critical path (no argmax read-back sync, no
    /// next-token H2D between replays), and drain the accumulated token ids in
    /// **one** D2H read.
    ///
    /// Byte-identical to the per-token [`Self::decode_cuda_greedy`] path: the
    /// device token-writer folds the *same* device-argmax token (`greedy_result[0]`)
    /// into the *same* persistent `input_ids`/`position_ids`/mask bindings the
    /// host writes would, so the greedy token sequence is unchanged. Capture-error
    /// latching is preserved (the per-step words are OR-ed on-device and rejected
    /// at drain).
    ///
    /// Any structural reason to decline — the loop is off, the graph is not yet
    /// in the replay-ready phase, an inline-routed step, or a capacity boundary —
    /// falls back to a single captured [`Self::decode_cuda_greedy`] step, which
    /// owns the warmup/capture/growth state machine. Returns the `1..=k` selected
    /// token ids in order.
    pub(crate) fn decode_cuda_greedy_loop(
        &mut self,
        seed_token: TokenId,
        past_len: usize,
        k_request: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        crate::execution_metrics::uncovered_operation();
        // Keep inline-routing state coherent with the per-token entry point,
        // then decide whether the device loop applies to this step.
        self.maybe_enable_decode_inline(std::slice::from_ref(&seed_token));
        let target = self.decode_program(std::slice::from_ref(&seed_token));
        let applies = {
            let state = self
                .cuda
                .as_ref()
                .context("CUDA decode state is not initialized")?;
            state.device_token_loop_ready
                && state.device_token_loop_k >= 2
                && k_request >= 2
                && state.graph_phase == GraphPhase::Ready
        };
        if target == ProgramTarget::DecodeInline || !applies {
            return Ok(vec![self.decode_cuda_greedy(seed_token, past_len)?]);
        }

        // Clamp the chain depth to the configured cap and keep the whole chain
        // inside the current KV bucket so no reallocation (which retires the
        // captured graph) happens mid-chain.
        let (cap_k, max_len, hard_max_len) = {
            let state = self.cuda.as_ref().unwrap();
            (
                state.device_token_loop_k,
                state.max_len,
                state.hard_max_len(),
            )
        };
        let mut k = k_request.min(cap_k);
        k = k.min(max_len.saturating_sub(past_len));
        if k < 2 || past_len + k > hard_max_len {
            return Ok(vec![self.decode_cuda_greedy(seed_token, past_len)?]);
        }
        let total_len = past_len + k;

        // Ensure capacity for the full chain up-front; a growth here retires the
        // captured graph, so route this step through the single captured path.
        let grew = {
            let state = self.cuda.as_mut().unwrap();
            state.ensure_capacity(&mut self.session, total_len)?
        };
        if grew || self.cuda.as_ref().unwrap().graph_phase != GraphPhase::Ready {
            return Ok(vec![self.decode_cuda_greedy(seed_token, past_len)?]);
        }

        // Prime the first step on the host (one async H2D, no sync) so the chain
        // is byte-identical to the per-token path regardless of prior device
        // state, and clear the capture-error accumulator.
        {
            let state = self.cuda.as_mut().unwrap();
            state.write_decode_inputs(seed_token, past_len)?;
            let expose = state.decode_mask_expose_len(past_len + 1);
            state.extend_mask(past_len, past_len + 1, expose)?;
            state.reset_device_token_loop_error()?;
        }

        // Enqueue k replays back-to-back with the device token-writer stitched
        // between them — no host sync inside the loop.
        let mut produced = 0_usize;
        for step in 0..k {
            let state = self.cuda.as_mut().unwrap();
            if let Err(error) =
                state.run_bound_step(&mut self.session, &self.trace, ProgramTarget::Main, 1)
            {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(error.context(format!(
                    "native CUDA device-token-loop forward pass failed{diagnosis}"
                )));
            }
            let still_ready = state.graph_phase == GraphPhase::Ready;
            state.run_device_argmax()?;
            let next_position = i64::try_from(past_len + 1 + step)
                .context("device token loop position exceeds i64 range")?;
            state.device_token_writer_step(next_position, step as u32)?;
            state.device_token_loop_steps += 1;
            produced += 1;
            if !still_ready {
                // A control-flow branch flip retired the captured graph after
                // this step (its token was produced eagerly and is valid); stop
                // chaining and let the next call re-warm on the single-step path.
                break;
            }
        }

        // One D2H drain for the whole chain: the accumulated token ids plus the
        // OR-ed capture-error word (detection-before-consumption).
        let (tokens, capture_error) = {
            let state = self.cuda.as_mut().unwrap();
            state.drain_device_token_loop(produced)?
        };
        if capture_error != 0 {
            let state = self.cuda.as_mut().unwrap();
            let _ = state.invalidate_graph(&mut self.session);
            bail!(
                "native CUDA device-token-loop aborted: device capture validation violation (flags=0x{capture_error:x}) detected during a chained captured graph replay; the produced tokens were rejected before consumption and the decode graph was invalidated"
            );
        }

        let new_len = past_len + produced;
        {
            let state = self.cuda.as_mut().unwrap();
            // Undo the device token-writer's trailing mask bit one position past
            // the last consumed token so the persistent mask matches the
            // per-token path exactly (byte-identical, and no stale `1` leaks into
            // a later prefill after reset).
            state.clear_trailing_mask_bit(new_len)?;
            state.set_logical_len(new_len)?;
        }
        self.current_len = new_len;
        Ok(tokens)
    }

    /// sequences together, one token each, and return the `batch` selected token
    /// ids (row `i` = the greedy token of sequence `i`). Every sequence shares
    /// the uniform decode length `past_len → past_len + 1`, so a single mask
    /// window and one `run_bound_step` forward drive all rows; the batched device
    /// argmax reads N rows back.
    ///
    /// This is the reachable batch-N entry point: `tokens.len()` must equal the
    /// pinned session batch. It is NOT wired into the single-sequence generation
    /// driver — presenting N real sequences with N independently seeded KV states
    /// is the stage 2c caller — so this is exercised directly by the batch
    /// measurement harness (`profile_native --native-decode-batch-sweep`) and by
    /// row-identity assertions there. The greedy device argmax already returns N
    /// rows (2b-impl-3), so no logits round-trip is needed.
    ///
    /// Uniform batches are the special case of the ragged path (stage 3a, #750):
    /// every row shares `past_len` and advances, so this forwards to
    /// [`Self::decode_cuda_greedy_batch_ragged`] with a uniform per-row length
    /// and an all-`true` advance mask. The delegation is byte-identical to the
    /// former single-shared-window implementation (identical mask windows,
    /// identical positions).
    pub(crate) fn decode_cuda_greedy_batch(
        &mut self,
        tokens: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        crate::execution_metrics::uncovered_operation();
        let batch = self
            .cuda
            .as_ref()
            .context("CUDA decode state is not initialized")?
            .batch;
        let past_lens = vec![past_len; batch];
        let advances = vec![true; batch];
        self.decode_cuda_greedy_batch_ragged(tokens, &past_lens, &advances)
    }

    /// Ragged batch-N greedy decode step (stage 3a, #750): step `batch`
    /// sequences together, one token each, where row `r` sits at its own logical
    /// length `past_lens[r]` and advances only if `advances[r]`. Returns the
    /// `batch` selected token ids (row `i` = the greedy token of sequence `i`).
    ///
    /// Per-row geometry:
    /// - **Length.** Each row's attention-mask window is `past_lens[r] + 1` (its
    ///   own prefix plus the new token); the model reduces that to the row's
    ///   `seqlens_k = past_lens[r]` and writes present KV at that per-row offset.
    /// - **Position.** `position_ids[r] = past_lens[r]`, so each row's rotary
    ///   position and causal frame match what it would see run alone.
    /// - **Physical extent.** The shared KV logical length is advanced to
    ///   `max(past_lens) + 1`; shorter rows ignore the padded suffix via their
    ///   own (shorter) mask window.
    ///
    /// The mask width is frozen to the physical bucket, so only mask *values*
    /// vary per step and CUDA-graph capture survives per-row lengths. A held row
    /// (`advances[r] == false`) re-attends its own prefix and reprocesses at its
    /// current position; its present KV write lands at its unchanged offset
    /// (overwritten harmlessly next step) and its logical length does not grow —
    /// the mechanism a continuous batcher uses to stall a row while its peers
    /// advance.
    pub(crate) fn decode_cuda_greedy_batch_ragged(
        &mut self,
        tokens: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<Vec<TokenId>> {
        crate::execution_metrics::uncovered_operation();
        let profile_past = past_lens.iter().copied().max().unwrap_or(0);
        let profile_total = profile_past.saturating_add(1);
        let step_profile = CudaStepProfile::begin(profile_past, profile_total);
        let mut step_wall = CudaStepWallBreakdown::default();

        let run_start = std::time::Instant::now();
        let valid_lens = self.run_ragged_forward(tokens, past_lens, advances)?;
        step_wall.run_ms = run_start.elapsed().as_secs_f64() * 1_000.0;

        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        let read_start = std::time::Instant::now();
        let rows = state.read_greedy_result_batch(&mut self.session)?;
        step_wall.logits_read_ms = read_start.elapsed().as_secs_f64() * 1_000.0;
        for (sequence, (_, capture_error)) in rows.iter().enumerate() {
            if *capture_error != 0 {
                let _ = state.invalidate_graph(&mut self.session);
                bail!(
                    "native CUDA batch decoder aborted: device capture validation violation \
                     (flags=0x{capture_error:x}) on sequence {sequence} during captured graph \
                     replay; the produced tokens were rejected before consumption and the decode \
                     graph was invalidated"
                );
            }
        }
        self.commit_ragged_advance(&valid_lens, advances)?;
        if let Some(profile) = step_profile {
            profile.finish("decode_batch", step_wall);
        }
        Ok(rows.into_iter().map(|(token, _)| token).collect())
    }

    /// Host-logits ragged batch-N step (stage 3b, #750): identical geometry to
    /// [`Self::decode_cuda_greedy_batch_ragged`], but instead of the device-argmax
    /// fast path it reads the full `[batch, 1, vocab]` logits back to the host —
    /// one `[vocab]` row per batch slot — so a real host sampler (top-k/top-p,
    /// temperature, penalties) can drive selection. The device-argmax path is
    /// **not** removed: it stays the default for greedy decode because it never
    /// pays the D2H of the full logits. This is the seam the
    /// `ContinuousBatchManager` sampler consumes.
    ///
    /// The device capture-error latch is still checked *before* the host logits
    /// are consumed (detection-before-consumption): the cheap 8-byte-per-row
    /// argmax read-back doubles as the capture-validation read, and a latched
    /// violation invalidates the graph and rejects the step. The full-logits D2H
    /// cost is returned so the caller can report it honestly rather than bury it.
    pub(crate) fn decode_cuda_greedy_batch_ragged_logits(
        &mut self,
        tokens: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<RaggedLogitsStep> {
        crate::execution_metrics::uncovered_operation();
        let valid_lens = self.run_ragged_forward(tokens, past_lens, advances)?;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        // Detection-before-consumption: read the shared capture-error latch (the
        // argmax read-back carries it) and reject before touching the logits.
        let guard = state.read_greedy_result_batch(&mut self.session)?;
        for (sequence, (_, capture_error)) in guard.iter().enumerate() {
            if *capture_error != 0 {
                let _ = state.invalidate_graph(&mut self.session);
                bail!(
                    "native CUDA batch decoder aborted: device capture validation violation \
                     (flags=0x{capture_error:x}) on sequence {sequence} during captured graph \
                     replay; the produced logits were rejected before consumption and the decode \
                     graph was invalidated"
                );
            }
        }
        let (logits, d2h_bytes, d2h_time) = state.read_batch_row_logits()?;
        self.commit_ragged_advance(&valid_lens, advances)?;
        Ok(RaggedLogitsStep {
            logits,
            d2h_bytes,
            d2h_time,
        })
    }

    /// Shared ragged-step preamble: validate the per-row inputs, size the mask
    /// window and physical extent, ensure KV capacity, write the ragged mask and
    /// the per-row token/position inputs, and run the fused forward. Returns the
    /// per-row valid mask widths (`past_lens[r] + 1`) so the caller can advance
    /// the stepped rows after it has validated/consumed the forward's output.
    /// Does **not** read results or advance `row_lens` — those differ between the
    /// device-argmax and host-logits consumers.
    pub(super) fn run_ragged_forward(
        &mut self,
        tokens: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<Vec<usize>> {
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if tokens.len() != state.batch {
            bail!(
                "native CUDA batch greedy decode expects {} tokens (pinned batch), got {}",
                state.batch,
                tokens.len()
            );
        }
        if past_lens.len() != state.batch || advances.len() != state.batch {
            bail!(
                "native CUDA ragged batch greedy decode expects {} per-row lengths and advances, \
                 got {} / {}",
                state.batch,
                past_lens.len(),
                advances.len()
            );
        }
        if !state.greedy_fastpath_supported() {
            bail!(
                "native CUDA batch greedy decode requires the device-argmax fast path; this \
                 decoder's logits binding does not support it"
            );
        }
        // Per-row valid mask width (prefix + the new token) and the shared
        // physical extent this step must cover.
        let mut valid_lens = Vec::with_capacity(state.batch);
        for &past_len in past_lens {
            valid_lens.push(
                past_len
                    .checked_add(1)
                    .context("native decode context length overflow")?,
            );
        }
        let max_total = valid_lens
            .iter()
            .copied()
            .max()
            .context("native CUDA ragged batch requires at least one row")?;
        if state.mask_binding.is_none()
            && state.batch > 1
            && (valid_lens.iter().any(|&len| len != max_total)
                || advances.windows(2).any(|w| w[0] != w[1]))
        {
            bail!(
                "native CUDA ragged batch decode requires an attention_mask binding to isolate \
                 per-row KV lengths; maskless models only support uniform-length batches with \
                 matching advances (got past_lens={past_lens:?}, advances={advances:?})"
            );
        }
        if max_total > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(max_total));
        }
        state.ensure_capacity(&mut self.session, max_total)?;
        state.extend_mask_ragged(&valid_lens, state.decode_mask_expose_len(max_total))?;
        state.write_decode_inputs_batch(tokens, past_lens)?;
        if let Err(error) =
            state.run_bound_step(&mut self.session, &self.trace, ProgramTarget::Main, 1)
        {
            let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
            return Err(error.context(format!(
                "native CUDA batch decoder forward pass failed{diagnosis}"
            )));
        }
        Ok(valid_lens)
    }

    /// Advance the stepped rows' logical lengths after a ragged forward and
    /// re-derive the shared physical extent. A held row (`advances[r] == false`)
    /// keeps its length.
    pub(super) fn commit_ragged_advance(
        &mut self,
        valid_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<()> {
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        for (row, &advance) in advances.iter().enumerate() {
            if advance {
                state.row_lens[row] = valid_lens[row];
            }
        }
        let new_max = state.row_lens.iter().copied().max().unwrap_or(0);
        state.set_logical_len(new_max)?;
        self.current_len = new_max;
        Ok(())
    }
}
