use super::*;

impl NativeDecodeSession {
    pub(crate) fn prepare_cuda_prefill_workspace(
        &mut self,
        token_ids: &[TokenId],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        self.prepare_cuda_prefill_workspace_with_step_inputs(token_ids, 0, &[])
    }

    pub(crate) fn prepare_cuda_prefill_workspace_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        // A generation runs *two* forward shapes against the same session with
        // distinct governed-workspace lifetimes: the multi-token prefill/verify
        // shape here, and the steady-state single-token decode step. The
        // prepare-only planner reserves one workspace slot per *lifetime class*
        // from the shapes it is handed, and default-domain `Attention` classifies
        // its composite workspace by route — multi-row query (`q_seq > 1`) is the
        // per-call StepScoped route, single-row query (`batch == 1, q_seq == 1`)
        // is the capture-eligible SessionPersistent route. Preparing only the
        // multi-row prefill shape therefore reserves the StepScoped slot and
        // leaves the SessionPersistent slot empty, so the first single-token
        // decode reaches the `Attention` node with an unprepared
        // SessionPersistent workspace and fails (#1179). GQA/MoE sidestep this by
        // charging SessionPersistent for both routes, but MHA does not.
        //
        // Reserve the decode route's SessionPersistent slot up front by driving
        // one additional single-query-row pass. Workspace planning now binds the
        // growing KV cache at its physical capacity (see
        // `prepare_external_bindings_mode`), so this single-token pass reserves a
        // SessionPersistent workspace sized for the full-capacity attended
        // length — a valid upper bound for every single-token decode step until
        // the KV cache rebuckets. `reserve_prepared_workspace` only ever grows a
        // slot, so a model that already reserved a larger SessionPersistent slot
        // for the prefill shape (GQA/MoE) sees this as a no-op; MHA needs the
        // top-up. The subsequent prefill forward re-establishes the KV/mask
        // device state before it executes, so the decode pass's residual
        // single-token mask is not observed.
        // Plan at the width the forward will actually run at: a padded prefill
        // reserves workspace for its padded query rows, not its real ones.
        let padded = self.padded_prefill_inputs(token_ids, step_inputs);
        let (token_ids, step_inputs) = match &padded {
            Some(padded) => (padded.tokens.as_slice(), padded.step_inputs.as_slice()),
            None => (token_ids, step_inputs),
        };
        let rows = if step_inputs.is_empty() {
            token_ids.len()
        } else {
            self.invocation_sequence_rows(token_ids, step_inputs)?
        };
        let mut prefill =
            self.run_cuda_workspace_prepare_pass(token_ids, rows, past_len, step_inputs)?;
        if rows > 1 {
            let last_token = token_ids
                .last()
                .map(std::slice::from_ref)
                .unwrap_or_default();
            let decode = self
                .run_cuda_workspace_prepare_pass(last_token, 1, 0, &[])
                .context("prepare native CUDA single-token decode workspace")?;
            prefill = prefill.merge(decode);
        }
        Ok(prefill)
    }

    /// Resolve concrete metadata for one forward shape (`token_ids` at
    /// `past_len`, plus any routed `step_inputs`) and reserve the governed
    /// kernel workspace slots for it without executing any graph node. Shared by
    /// the multi-token prefill/verify reservation and the single-token decode
    /// top-up so both bind symbols and size workspaces through the identical
    /// path.
    pub(super) fn run_cuda_workspace_prepare_pass(
        &mut self,
        token_ids: &[TokenId],
        input_len: usize,
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        if self.has_eager_step_inputs() {
            let workspace_nodes = self.session.workspace_node_locations();
            if workspace_nodes.is_empty() {
                return Ok(nxrt_session::WorkspacePreparationReport::NONE);
            }
        }
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);
        use std::borrow::Cow;
        let total_len = past_len
            .checked_add(input_len)
            .context("native CUDA workspace preparation length overflow")?;
        let mut supplied = cuda_supplied_step_inputs(step_inputs)?;
        let mut owned =
            if let Some(name) = self.step_input_name(NativeStepInputSource::InputsEmbeds) {
                if let Some(tensor) = supplied.remove(name) {
                    vec![(name.to_owned(), Cow::Borrowed(tensor))]
                } else {
                    let meta = self
                        .session
                        .inputs()
                        .iter()
                        .find(|meta| meta.name == name)
                        .with_context(|| {
                            format!("missing native CUDA inputs_embeds metadata for '{name}'")
                        })?;
                    let hidden = match meta.shape.last() {
                        Some(Dim::Static(hidden)) => *hidden,
                        _ => bail!(
                            "prepare-only QMoE workspace planning cannot conservatively bind \
                             inputs_embeds '{name}': expected a static hidden width, got {:?}",
                            meta.shape
                        ),
                    };
                    vec![(
                        name.to_owned(),
                        Cow::Owned(Tensor::zeros(meta.dtype, vec![1, input_len, hidden])?),
                    )]
                }
            } else {
                let token_input = self
                    .step_input_name(NativeStepInputSource::TokenIds)
                    .context("native CUDA decoder has no token or inputs_embeds input binding")?
                    .to_owned();
                let ids = token_ids
                    .iter()
                    .map(|&id| i64::from(id))
                    .collect::<Vec<_>>();
                vec![(
                    token_input,
                    Cow::Owned(Tensor::from_i64(&[1, input_len], &ids)?),
                )]
            };
        if let Some(position_input) = position_input {
            let positions = self.cuda_step_position(
                supplied.remove(position_input.as_str()),
                past_len,
                total_len,
            )?;
            owned.push((position_input, positions));
        }
        owned.extend(
            supplied
                .into_iter()
                .map(|(name, tensor)| (name.to_owned(), Cow::Borrowed(tensor))),
        );
        if let Some(logits_indices_name) =
            self.step_input_name(NativeStepInputSource::LogitsIndices)
        {
            let row = input_len.saturating_sub(1) as i64;
            owned.push((
                logits_indices_name.to_owned(),
                Cow::Owned(Tensor::from_i64(&[1], &[row])?),
            ));
        }
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(past_len, total_len, total_len)?;
        let inputs = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_ref()))
            .collect::<Vec<_>>();
        self.session
            .prepare_with_device_bindings(&inputs, &mut state.bindings[..state.base_binding_count])
            .context("prepare native CUDA prefill workspace")
    }

    /// Run one eager (uncaptured) `[1, K]` device forward pass and return host
    /// `[K, vocab]` logits.
    ///
    /// This is the shared body of `decode_cuda`'s multi-token branch and the
    /// `decode_cuda_eager` verify path: invalidate any captured graph, rebuild
    /// the host token/position input tensors, run against the device KV/mask
    /// bindings, collect and validate the logits output, and advance the KV
    /// logical length. `error_context` (`"decoder"` or `"verify"`) only selects
    /// the wording of the two diagnostic messages so the extraction stays
    /// byte-identical to the two original inlined bodies.
    ///
    /// The caller resolves the token/position input names and computes
    /// `total_len`, and is responsible for the preceding `extend_mask` call
    /// (whose exposed length differs between the two paths).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_cuda_eager_rows(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
        token_input: &str,
        position_input: Option<&str>,
        logits_row: Option<usize>,
        error_context: &str,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let ids = token_ids
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        let input_ids = Tensor::from_i64(&[1, token_ids.len()], &ids)?;
        let mut owned = Vec::with_capacity(3);
        owned.push((token_input.to_owned(), input_ids));
        if let Some(position_ids_name) = position_input {
            owned.push((
                position_ids_name.to_owned(),
                self.build_step_positions(past_len, total_len)?,
            ));
        }
        if let Some(logits_indices_name) =
            self.step_input_name(NativeStepInputSource::LogitsIndices)
        {
            let indices = if let Some(row) = logits_row {
                Tensor::from_i64(&[1], &[row as i64])?
            } else {
                let all: Vec<i64> = (0..token_ids.len() as i64).collect();
                Tensor::from_i64(&[token_ids.len()], &all)?
            };
            owned.push((logits_indices_name.to_owned(), indices));
        }
        self.run_cuda_eager_rows_owned(
            owned
                .into_iter()
                .map(|(name, tensor)| (name, std::borrow::Cow::Owned(tensor)))
                .collect(),
            total_len,
            token_ids.len(),
            error_context,
        )
    }

    /// Shared eager (uncaptured) device forward body: bind the caller-provided
    /// non-KV inputs (`owned` — a token or `inputs_embeds` sequence tensor plus
    /// optional position ids) against the persistent device KV/mask bindings,
    /// run, collect host `[K, vocab]` logits, and advance the KV logical length.
    ///
    /// Both the token path (via [`Self::run_cuda_eager_rows`]) and the
    /// `inputs_embeds` path (Inc3a) share this body; only the construction of
    /// `owned` differs, so the KV device-residency guarantee is identical.
    pub(super) fn run_cuda_eager_rows_owned(
        &mut self,
        owned: Vec<(String, std::borrow::Cow<'_, Tensor>)>,
        total_len: usize,
        query_rows: usize,
        error_context: &str,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        // A multi-row forward is keyed in the kernel cache by its concrete input
        // shapes, so a query width nobody has run before recompiles every node in
        // the graph. Report the width and the compile count it cost, since that
        // is the only place the cost of a novel prefill shape is observable.
        let compiles_before = self.session.cache_stats().misses;
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        // An eager M>1 verify/prefill forward tears down the captured M=1 decode
        // graph here so the plain M=1 hot path re-warms cleanly — EXCEPT once
        // option-c verify capture is active, where each graph lives in its own
        // per-slot host capture state and must not be disturbed by the other.
        if state.verify_width.is_some() {
            // Option-c verify capture is active. The fixed-M verify forward runs
            // on a DEDICATED sibling executor (its own `Verify` slot + private
            // interior arena), so this eager path — the base decode / prefill on
            // the MAIN executor's `Primary` slot — must NOT invalidate: tearing
            // down the M=1 decode graph every verify step is exactly what pinned
            // MTP at replays=0 before option-c, and the sibling's captured verify
            // graph is independent of anything that happens here. This eager
            // forward is either the one-time prefill or a tail verify at width
            // != M; a plain eager run leaves both installed graphs (the main
            // Primary M=1 and the sibling Verify M=K) intact so the next step
            // still replays the matching one.
        } else if !state.retain_decode_graph_across_spec {
            state.invalidate_graph(&mut self.session)?;
        }
        state.prepare_decode_workspace(&mut self.session, ProgramTarget::Main)?;
        // Auxiliary graph outputs (e.g. the MTP hidden-state seed
        // `hidden_states.63`) get a persistent device binding whose symbolic
        // query-seq axis is collapsed to `1` for the captured decode step
        // (`persistent_output_shape`). A multi-row eager forward (`m > 1`
        // prefill/verify) produces `[1, m, hidden]`, which cannot fit that
        // `[1, 1, hidden]` binding, so we EXCLUDE the auxiliary tail from the
        // device-binding slice here and let those outputs materialize to host
        // this step — mirroring how `logits` (bound past `base_binding_count`)
        // already materializes. The captured single-token path keeps the
        // persistent binding (it produces `m == 1`), preserving capture-safety.
        // For pure-attention models with no auxiliary outputs this range is
        // empty and the slice is byte-identical to `..base_binding_count`.
        let aux_start = state.auxiliary_binding_range.start;
        let aux_names = state.bindings[state.auxiliary_binding_range.clone()]
            .iter()
            .filter_map(|binding| binding.output_name().map(str::to_owned))
            .collect::<HashSet<_>>();
        let bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_ref()))
            .collect::<Vec<_>>();
        let outputs = match self
            .session
            .run_with_device_bindings(&bindings, &mut state.bindings[..aux_start])
        {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(anyhow::Error::new(error).context(format!(
                    "native CUDA {error_context} forward pass failed{diagnosis}"
                )));
            }
        };
        let names = self
            .session
            .outputs()
            .iter()
            .map(|meta| meta.name.clone())
            .collect::<Vec<_>>();
        let mut named = names
            .into_iter()
            .zip(outputs)
            .filter_map(|(name, tensor)| tensor.map(|tensor| (name, tensor)))
            .collect::<HashMap<_, _>>();
        let logits = named
            .remove(&self.logits)
            .with_context(|| format!("native decoder omitted logits output '{}'", self.logits))?;
        // The declared hidden seed (if any) materialized to host because it is an
        // auxiliary output; record its last row so the MTP proposer can read it
        // via `last_conditioning()`. Inert when no hidden output is declared.
        let hidden = self
            .hidden_output
            .as_ref()
            .and_then(|name| named.remove(name.as_str()));
        // Every remaining materialized output must be an auxiliary output we
        // deliberately excluded from the device slice; a non-auxiliary
        // materialization signals a real binding bug and must still fail.
        if let Some(unexpected) = named.keys().find(|name| !aux_names.contains(name.as_str())) {
            bail!(
                "native CUDA {error_context} unexpectedly materialized bound output '{unexpected}'"
            );
        }
        self.last_conditioning = match (&self.hidden_output, hidden) {
            (Some(name), Some(tensor)) => Some(
                NativeConditioningOutputs::from_host_single(
                    self.conditioning_outputs.clone(),
                    extract_last_row(&tensor)?,
                )
                .with_context(|| format!("read native decoder hidden output '{name}'"))?,
            ),
            (Some(name), None) => {
                bail!("native decoder omitted declared hidden output '{name}'")
            }
            (None, _) => None,
        };
        let logits = extract_logits(&logits)?;
        if logits.iter().flatten().any(|value| !value.is_finite()) {
            bail!("native decoder produced non-finite logits");
        }
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        let stats = self.session.cache_stats();
        tracing::debug!(
            query_rows,
            total_len,
            kernels_compiled = stats.misses - compiles_before,
            kernel_cache_entries = stats.entries,
            kernel_cache_evictions = stats.evictions,
            "native CUDA multi-row forward"
        );
        Ok(logits)
    }

    /// Run one forward over `token_ids`, padding the query axis to a shape the
    /// kernel cache is likely to hold already.
    ///
    /// The padded rows are pure waste arithmetically, but they are also
    /// harmless: the causal mask keeps every real row from reading a padded
    /// one, the padded rows' logits are dropped, and the KV they write lands
    /// past the sequence's logical length, so the rewind below both hides it
    /// from the next forward and lets that forward overwrite it.
    pub(crate) fn decode_cuda(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        last_logits_only: bool,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let rows = self.invocation_sequence_rows(token_ids, step_inputs)?;
        let Some(padded) = self.padded_prefill_inputs(token_ids, step_inputs) else {
            let logits_row = last_logits_only.then(|| rows.saturating_sub(1));
            return self.decode_cuda_exact(token_ids, rows, past_len, step_inputs, logits_row);
        };
        let padded_rows = padded.tokens.len();
        let has_logits_indices = self
            .step_input_name(NativeStepInputSource::LogitsIndices)
            .is_some();
        let padded_logits_row =
            (last_logits_only && has_logits_indices).then(|| rows.saturating_sub(1));
        let mut logits = self.decode_cuda_exact(
            &padded.tokens,
            padded_rows,
            past_len,
            &padded.step_inputs,
            padded_logits_row,
        )?;
        if padded_logits_row.is_none() {
            if logits.len() < padded_rows {
                // This decoder does not answer one logits row per query row, so
                // there is no way to tell a real row's logits from a padded row's.
                // Give up on padding for good and redo the forward as asked.
                self.prefill_query_padding = false;
                self.rewind_inner(past_len)
                    .context("discard a padded native CUDA prefill this decoder cannot map back")?;
                let logits_row = last_logits_only.then(|| rows.saturating_sub(1));
                return self.decode_cuda_exact(token_ids, rows, past_len, step_inputs, logits_row);
            }
            logits.truncate(rows);
        }
        let real_len = past_len
            .checked_add(rows)
            .context("native decode context length overflow")?;
        self.rewind_inner(real_len)
            .context("roll a padded native CUDA prefill back to its real length")?;
        Ok(logits)
    }

    pub(super) fn decode_cuda_exact(
        &mut self,
        token_ids: &[TokenId],
        rows: usize,
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        logits_row: Option<usize>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        crate::execution_metrics::uncovered_operation();
        let total_len = past_len
            .checked_add(rows)
            .context("native decode context length overflow")?;
        // Any declared `inputs_embeds` or generic `Routed` port forces the eager
        // device path: those ports arrive as per-step host tensors and are bound
        // as owned uploads, while the KV + attention-mask stay device-resident in
        // the persistent bindings (never round-tripping). The captured single-
        // token fast path below writes only the fixed token/mask/KV bindings, so
        // it cannot carry routed ports — a pure token-id decode (no routed ports)
        // keeps that byte-identical path. Inc3a introduced this for embeds; Inc3b
        // generalizes it to arbitrary routed ports via one shared owned build.
        let routed_positions = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .is_some_and(|position| step_inputs.iter().any(|(name, _)| name == position));
        if self.has_eager_step_inputs() || routed_positions {
            // Inc3c: for a single-token decode step, drive the per-step ports
            // through their persistent device bindings + the captured
            // `run_bound_step` state machine (recovering the graph-capture fast
            // path lost to the eager owned uploads). This is default-on for
            // capture-eligible decoders (`state.capture_step_inputs`); multi-token
            // prefill, an ineligible decoder, or the `…CAPTURE_STEP_INPUTS=0`
            // opt-out use the eager owned path.
            let capture =
                token_ids.len() == 1 && self.cuda_routed_step_capture_eligible(rows, step_inputs);
            if capture {
                return self.decode_cuda_captured_step_inputs(
                    token_ids,
                    past_len,
                    total_len,
                    step_inputs,
                );
            }
            return self.decode_cuda_eager_step_inputs(
                token_ids,
                past_len,
                total_len,
                step_inputs,
                logits_row,
            );
        }
        if let Some((name, _)) = step_inputs.first() {
            bail!(
                "native CUDA target decode received routed host step input '{name}' but the decoder declares no matching inputs_embeds/routed port; declare a pipeline dataflow edge to this exact decoder port"
            );
        }
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native CUDA decoder has no token input binding")?
            .to_owned();
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);
        // Inc-1b PR-2: decide decode-inline routing before borrowing `cuda`
        // mutably below (the decision reads `self.session`/`self.decode_inline`).
        let target = self.decode_program(token_ids);
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        // Single-token decode freezes the mask to the current physical bucket so
        // the step is CUDA-graph-capture eligible. This is not a fixed-capacity
        // constraint: when `ensure_capacity` grows the bucket, it invalidates the
        // old capture and the existing state machine re-captures against the new
        // buffers, matching ORT shared-buffer growth. Multi-token prefill keeps
        // the growing logical length (prefix-sensitive causal island). A mask
        // whose logical valid length feeds a non-capacity-aware consumer (see
        // `decode_mask_expose_len`) cannot be frozen and uses `total_len`.
        let mask_expose = if token_ids.len() == 1 {
            state.decode_mask_expose_len(total_len)
        } else {
            total_len
        };
        state.extend_mask(if grew { 0 } else { past_len }, total_len, mask_expose)?;

        if token_ids.len() == 1 {
            state.write_decode_inputs(token_ids[0], past_len)?;
            let step_profile = CudaStepProfile::begin(past_len, total_len);
            let mut step_wall = CudaStepWallBreakdown::default();
            let run_start = std::time::Instant::now();
            if let Err(error) = state.run_bound_step(&mut self.session, &self.trace, target, 1) {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(error.context(format!(
                    "native CUDA decoder forward pass failed for {target:?}{diagnosis}"
                )));
            }
            step_wall.run_ms = run_start.elapsed().as_secs_f64() * 1_000.0;
            let logits_start = std::time::Instant::now();
            let logits = state.read_logits()?;
            step_wall.logits_read_ms = logits_start.elapsed().as_secs_f64() * 1_000.0;
            // Detection-before-consumption: the logits read above is the single
            // per-step device→host sync. Piggyback on it to poll the shared
            // capture-error word (no extra synchronize). If a captured replay
            // violates a device-side bound, kernels latch the flag and avoid the
            // unsafe access, so fail hard before consuming the produced token.
            let capture_check_start = std::time::Instant::now();
            let capture_error = self
                .session
                .bound_program(target)?
                .check_device_capture_error()?;
            step_wall.capture_check_ms = capture_check_start.elapsed().as_secs_f64() * 1_000.0;
            if capture_error != 0 {
                let _ = state.invalidate_graph(&mut self.session);
                bail!(
                    "native CUDA decoder aborted for {target:?}: device capture validation violation (flags=0x{capture_error:x}) detected during captured graph replay; the produced token was rejected before consumption and the decode graph was invalidated"
                );
            }
            let finite_check_start = std::time::Instant::now();
            if logits.iter().flatten().any(|value| !value.is_finite()) {
                bail!("native decoder produced non-finite logits");
            }
            step_wall.finite_check_ms = finite_check_start.elapsed().as_secs_f64() * 1_000.0;
            if let Some(profile) = step_profile {
                profile.finish(
                    if target == ProgramTarget::DecodeInline {
                        "decode_inline"
                    } else {
                        "decode"
                    },
                    step_wall,
                );
            }
            if let Some(hidden_output) = self.hidden_output.as_deref() {
                self.last_conditioning = Some(NativeConditioningOutputs::from_host_single(
                    self.conditioning_outputs.clone(),
                    read_aux_hidden_last_row(state, hidden_output)?,
                )?);
            }
            state.set_logical_len(total_len)?;
            self.current_len = total_len;
            return Ok(logits);
        }

        self.run_cuda_eager_rows(
            token_ids,
            past_len,
            total_len,
            &token_input,
            position_input.as_deref(),
            logits_row,
            "decoder",
        )
    }
}
