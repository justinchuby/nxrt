use super::*;

impl NativeDecodeSession {
    /// Zero-replay partial-accept commit using bounded step-state traces captured
    /// by the preceding `2 <= S <= 12` verify forward. Writes every sliced state
    /// directly in place into `self.past`'s already-mapped, exclusively owned
    /// UMA buffers (zero Metal buffer reallocation, zero page-fault churn).
    pub(super) fn try_commit_verify_traces(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        base_len: usize,
        accepted_tokens: &[TokenId],
    ) -> anyhow::Result<bool> {
        let accepted = accepted_tokens.len();
        let Some(traces) = self.last_verify_traces.as_ref() else {
            tracing::warn!("try_commit_verify_traces declined: no last_verify_traces");
            return Ok(false);
        };
        if accepted == 0
            || accepted >= traces.rows
            || traces.base_len != base_len
            || !self.past.has_exclusive_entries()
        {
            tracing::warn!(
                accepted,
                trace_rows = traces.rows,
                trace_base = traces.base_len,
                base_len,
                exclusive = self.past.has_exclusive_entries(),
                "try_commit_verify_traces declined: boundary/exclusivity check"
            );
            return Ok(false);
        }
        let Some(host) = snapshot.host.as_ref() else {
            return Ok(false);
        };
        // Decline zero-replay if `self.past` carries any growable Append KV
        // binding outside `host` and `in_place_kv` (growable KV requires
        // prefix-slicing rather than in-place dirty-row zeroing).
        if self.past.len() != host.len() + snapshot.in_place_kv.len() {
            tracing::warn!(
                past_len = self.past.len(),
                host_len = host.len(),
                in_place_kv_len = snapshot.in_place_kv.len(),
                "try_commit_verify_traces declined: uncovered append KV bindings"
            );
            return Ok(false);
        }
        // Pre-validate every retained non-KV state has an exact trace rule AND
        // its live `self.past` slot is exclusively writable before mutating.
        for name in host.keys() {
            let Some((layer_idx, suffix)) = verify_traces::parse_hybrid_past_state(name) else {
                return Ok(false);
            };
            let has_trace = match suffix {
                "gdn_recurrent" => traces.gdn_trajectories.contains_key(&layer_idx),
                "gdn_conv" => traces.gdn_conv_ins.contains_key(&layer_idx),
                "ple_tokens" => true,
                "ple_conv" => traces.ple_conv_ins.contains_key(&layer_idx),
                "tail" => traces.qsa_tail_ins.contains_key(&layer_idx),
                "pooled" => host
                    .get(&format!("past_state.{layer_idx}.tail"))
                    .is_some_and(|t| matches!(t.shape.as_slice(), &[1, g, _] if g > 0)),
                _ => false,
            };
            if !has_trace {
                return Ok(false);
            }
            let Some(live) = self.past.get(name) else {
                return Ok(false);
            };
            if Arc::strong_count(live) != 1 || Arc::weak_count(live) != 0 {
                return Ok(false);
            }
        }

        // All fallback checks passed. Hold the trace leases until the writes
        // finish and prepare the convolution sources before mutating state.
        let traces = self.last_verify_traces.take().expect("checked");
        let mut small_bytes: Vec<(String, Vec<u8>)> = Vec::new();
        let mut histories = Vec::new();
        let mut pooled_layers: Vec<(String, usize)> = Vec::new();
        for (name, base_owner) in host {
            let (layer_idx, suffix) =
                verify_traces::parse_hybrid_past_state(name).expect("pre-validated");
            match suffix {
                "gdn_recurrent" => {}
                "pooled" => {
                    let tail_name = format!("past_state.{layer_idx}.tail");
                    let group_size = host[&tail_name].shape[1];
                    pooled_layers.push((name.clone(), group_size));
                }
                "gdn_conv" | "ple_conv" => {
                    let inputs = if suffix == "gdn_conv" {
                        &traces.gdn_conv_ins
                    } else {
                        &traces.ple_conv_ins
                    };
                    let write = verify_traces::conv_history_writer(
                        base_owner,
                        &inputs[&layer_idx],
                        accepted,
                    )?;
                    histories.push((name, write));
                }
                "ple_tokens" => {
                    let t = verify_traces::shift_ple_token_history(base_owner, accepted_tokens)?;
                    small_bytes.push((name.clone(), t.try_as_host_bytes()?.to_vec()));
                }
                "tail" => {
                    let t = verify_traces::slice_qsa_tail(
                        base_owner,
                        &traces.qsa_tail_ins[&layer_idx],
                        base_len,
                        accepted,
                    )?;
                    small_bytes.push((name.clone(), t.try_as_host_bytes()?.to_vec()));
                }
                _ => unreachable!("pre-validated"),
            }
        }

        // Extract conditioning hidden row `accepted - 1` and prefix tap rows `0..accepted`.
        let next_mtp_hidden = traces
            .mtp_hidden
            .as_ref()
            .map(|t| verify_traces::extract_row_f32(t, accepted - 1))
            .transpose()?;
        let next_mtp_hidden_rows = traces
            .mtp_hidden
            .as_ref()
            .map(|t| verify_traces::extract_prefix_rows_f32(t, accepted))
            .transpose()?;
        let next_tap_features = traces
            .tap_features
            .as_ref()
            .map(|t| verify_traces::extract_prefix_rows_f32(t, accepted))
            .transpose()?;

        let verify_rows = traces.rows;
        let dirty_rows = self.kv_dirty_rows;

        let entries = self
            .past
            .exclusive_entries()
            .context("verify trace commit requires exclusive past entries")?;
        if !snapshot.in_place_kv.is_empty() {
            Self::zero_in_place_kv_tail(
                entries,
                &snapshot.in_place_kv,
                base_len + accepted,
                dirty_rows,
                None,
            )?;
        }
        // Copy sliced GDN recurrent planes directly into existing UMA buffers.
        let mut planes = Vec::with_capacity(traces.gdn_trajectories.len());
        for (name, live) in entries.iter_mut() {
            let Some((layer_idx, "gdn_recurrent")) = verify_traces::parse_hybrid_past_state(name)
            else {
                continue;
            };
            if !host.contains_key(name) {
                continue;
            }
            let dst = Arc::get_mut(live)
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("pre-validated exclusive");
            planes.push(verify_traces::gdn_trajectory_plane(
                &traces.gdn_trajectories[&layer_idx],
                accepted - 1,
                dst,
            )?);
        }
        verify_traces::copy_gdn_planes(&mut planes);
        // Zero uncommitted QSA pooled groups directly in place.
        for (name, group_size) in pooled_layers {
            let dst = Arc::get_mut(entries.get_mut(&name).expect("pre-validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("pre-validated exclusive");
            verify_traces::zero_qsa_pooled_tail_in_place(
                dst,
                base_len,
                accepted,
                verify_rows,
                group_size,
            )?;
        }
        for (name, write) in histories {
            let dst = Arc::get_mut(entries.get_mut(name).expect("pre-validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("pre-validated exclusive");
            write(dst.unique_host_bytes_mut()?)
                .with_context(|| format!("commit convolution history for '{name}'"))?;
        }
        // Overwrite small ple/tail UMA buffers directly in place.
        for (name, bytes) in small_bytes {
            let dst = Arc::get_mut(entries.get_mut(&name).expect("pre-validated"))
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("pre-validated exclusive");
            let dst_bytes = dst.unique_host_bytes_mut()?;
            anyhow::ensure!(
                dst_bytes.len() == bytes.len(),
                "in-place verify trace update size mismatch for '{name}': {} != {}",
                dst_bytes.len(),
                bytes.len()
            );
            dst_bytes.copy_from_slice(&bytes);
        }
        self.current_len = base_len + accepted;
        self.kv_dirty_rows = self.current_len;
        if let Some(h) = next_mtp_hidden {
            self.last_mtp_hidden = Some(h);
        }
        if let Some(rows) = next_mtp_hidden_rows {
            self.last_mtp_hidden_rows = Some(rows);
        }
        if let Some(t) = next_tap_features {
            self.last_tap_features = Some(t);
        }
        self.verify_trace_commits = self.verify_trace_commits.saturating_add(1);
        Ok(true)
    }

    pub(crate) fn has_verify_trajectories(&self) -> bool {
        self.session
            .outputs()
            .iter()
            .any(|o| verify_traces::is_verify_trace_output(&o.name))
    }

    pub(crate) fn last_mtp_hidden(&self) -> Option<&[f32]> {
        self.last_mtp_hidden.as_deref()
    }

    /// Transfer the verifier output before rollback can replace it with replayed rows.
    pub(crate) fn take_mtp_hidden_rows(&mut self) -> Option<(usize, Vec<f32>)> {
        self.last_mtp_hidden_rows.take()
    }

    pub(crate) fn last_mtp_hidden_rows(&self) -> Option<(usize, &[f32])> {
        self.last_mtp_hidden_rows
            .as_ref()
            .map(|(rows, data)| (*rows, data.as_slice()))
    }

    #[allow(dead_code)] // Consumed by Phase 4/5 DFlash2 & EAGLE-3 proposers.
    pub(crate) fn last_tap_features(&self) -> Option<(usize, &[f32])> {
        self.last_tap_features
            .as_ref()
            .map(|(rows, data)| (*rows, data.as_slice()))
    }

    /// Rewind a fixed zero-seeded in-place KV session (such as the 1-layer Qwen4
    /// MTP sidecar) to `target_len` by zeroing dirty rows `[target_len .. dirty_rows]`
    /// in place while preserving `Arc::strong_count == 1`. Falls back to ordinary
    /// `rewind(target_len)` if the session does not use in-place fixed KV.
    pub(crate) fn rewind_in_place_fixed_kv(&mut self, target_len: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            target_len <= self.current_len,
            "cannot rewind fixed KV forward from {} to {target_len}",
            self.current_len
        );
        if target_len == self.current_len {
            return Ok(());
        }
        if self.cuda.is_none()
            && self.has_plugin_fused
            && self.past.has_exclusive_entries()
            && self.kv_dirty_rows != usize::MAX
        {
            let in_place_kv: Vec<(String, usize)> = self
                .past
                .iter()
                .filter_map(|(name, owner)| {
                    let is_fixed_zero = self
                        .state_bindings
                        .get(name)
                        .is_some_and(|binding| binding.can_checkpoint_rows(owner));
                    is_fixed_zero.then(|| (name.clone(), Arc::as_ptr(owner) as usize))
                })
                .collect();
            if !in_place_kv.is_empty() && in_place_kv.len() == self.past.len() {
                let dirty_rows = self.kv_dirty_rows;
                let entries = self
                    .past
                    .exclusive_entries()
                    .context("in-place fixed KV rewind requires exclusive past entries")?;
                Self::zero_in_place_kv_tail(entries, &in_place_kv, target_len, dirty_rows, None)?;
                self.current_len = target_len;
                self.kv_dirty_rows = target_len;
                return Ok(());
            }
        }
        self.rewind(target_len)
    }

    /// Always execute a greedy forward with explicit per-step activation inputs
    /// (such as `hidden_states` for GGUF MTP), returning the last-row argmax
    /// token without copying full vocabulary logits on Host/Plugin backends.
    pub(crate) fn decode_greedy_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<TokenId> {
        match self.greedy_step(
            token_ids,
            past_len,
            step_inputs,
            cpu::NativeCpuForwardPurpose::Generation,
        )? {
            cpu::NativeCpuDecodeResult::Verified(..) => unreachable!("greedy selection requested"),
            cpu::NativeCpuDecodeResult::Token(tok) => Ok(tok),
            cpu::NativeCpuDecodeResult::Logits(mut rows) => {
                let last = rows
                    .pop()
                    .context("decode_greedy_with_step_inputs produced no logits row")?;
                Ok(sample_greedy(&last))
            }
        }
    }

    pub(crate) fn prefill_mtp_chunk(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<()> {
        self.greedy_step(
            token_ids,
            past_len,
            step_inputs,
            cpu::NativeCpuForwardPurpose::MtpPrefill,
        )?;
        Ok(())
    }

    fn greedy_step(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
        purpose: cpu::NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<cpu::NativeCpuDecodeResult> {
        if let Some(cuda) = &self.cuda {
            cuda.ensure_state_restore_healthy()?;
        }
        if past_len != self.current_len {
            bail!(
                "native greedy step-input decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        if self.fixed_attention_context.is_some() {
            self.check_fixed_attention_context(
                past_len,
                self.invocation_sequence_rows(token_ids, step_inputs)?,
            )?;
        }
        if self.cuda.is_some() || self.cpu_kv.is_some() {
            let rows = self.decode_with_step_inputs(token_ids, past_len, step_inputs)?;
            return Ok(cpu::NativeCpuDecodeResult::Logits(rows));
        }
        self.decode_cpu(token_ids, past_len, true, step_inputs, purpose)
    }

    pub(crate) fn has_mtp_hidden_output(&self) -> bool {
        self.session
            .outputs()
            .iter()
            .any(|o| o.name == verify_traces::MTP_HIDDEN_OUTPUT)
    }

    pub(crate) fn has_hidden_tap_output(&self) -> bool {
        self.session
            .outputs()
            .iter()
            .any(|o| o.name == verify_traces::HIDDEN_TAP_FEATURES_OUTPUT)
    }

    pub(crate) fn has_verify_trace_outputs(&self) -> bool {
        self.has_verify_trajectories()
    }

    // Only the prepared, prefix-equivalent causal builder guarantees contiguous
    // writes and no reader of the rejected suffix. A replacement ABI alone
    // provides neither guarantee.
    pub(super) fn can_trim_verified_kv(&self) -> bool {
        self.fixed_prefix_identity.is_some()
            && self.target_verification == nxrt_metadata::TargetVerification::PrefixEquivalent
            && self.compressed_state.is_empty()
            && self.cpu_kv.is_none()
            && self.cuda.is_none()
            && self
                .fixed_attention_context
                .is_some_and(|capacity| self.state_bindings.only_fixed_attention(capacity))
    }

    pub(crate) fn supports_dflash2_target(&self) -> bool {
        self.has_hidden_tap_output()
            && self.target_verification == nxrt_metadata::TargetVerification::PrefixEquivalent
            && (self.has_verify_trajectories()
                || ((!self.has_recurrent_state() || self.can_trim_verified_kv())
                    && !self.has_resident_plan()
                    && self.compact_gqa.is_empty()
                    && self.prefix_window.is_none()))
    }

    pub(crate) fn clear_verify_traces(&mut self) {
        self.last_verify_traces = None;
    }

    pub(crate) fn verify_trace_commits(&self) -> u64 {
        self.verify_trace_commits
    }

    /// Called only with the actual prefix of the just-verified token batch.
    /// Public rollback may supply different tokens and must replay them.
    pub(crate) fn commit_verified_prefix(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        base_len: usize,
        accepted_tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        if snapshot.len == base_len
            && base_len <= self.current_len
            && self.can_trim_verified_kv()
            && self.past.has_exclusive_entries()
            && !self.past.is_empty()
            && self
                .past
                .values()
                .all(|owner| Arc::strong_count(owner) == 1 && Arc::weak_count(owner) == 0)
            && accepted_tokens.len() <= self.current_len - base_len
        {
            self.ensure_partial_snapshot_context(snapshot.conditioning_identity)?;
            self.past.require_host_completion()?;
            let keep = base_len + accepted_tokens.len();
            let owners: Vec<_> = self
                .past
                .iter()
                .map(|(name, owner)| (name.clone(), Arc::as_ptr(owner) as usize))
                .collect();
            // Validate every owner before the first write. Never publish a
            // shorter logical length if a required clear fails.
            let entries = self.past.exclusive_entries().context(
                "fixed verification lost exclusive Host state before trimming the rejected suffix",
            )?;
            Self::zero_in_place_kv_tail(entries, &owners, keep, self.current_len, None)?;
            self.current_len = keep;
            self.kv_dirty_rows = keep;
            return Ok(());
        }
        self.commit_recurrent_state_to_accepted(snapshot, base_len, accepted_tokens)
    }

    /// Commit the recurrent/conv state to exactly `accepted_tokens.len()` tokens
    /// past the snapshot boundary, the destructive-cache counterpart of the
    /// attention-KV prefix-slice rewind.
    ///
    /// When the decoder exports bounded verify step-state traces (`2 <= S <= 12`),
    /// partial acceptances slice every recurrent/conv/tail state directly to step
    /// `accepted - 1` with zero target replay forwards. Otherwise, falls back to
    /// snapshot restore + M=1 accepted-token replay.
    pub(crate) fn commit_recurrent_state_to_accepted(
        &mut self,
        snapshot: &RecurrentStateSnapshot,
        base_len: usize,
        accepted_tokens: &[TokenId],
    ) -> anyhow::Result<()> {
        if snapshot.len != base_len {
            bail!(
                "recurrent snapshot length {} does not match commit base length {base_len}",
                snapshot.len
            );
        }
        if base_len > self.current_len {
            bail!(
                "cannot commit recurrent state forward from base {base_len} to current {}",
                self.current_len
            );
        }
        if !accepted_tokens.is_empty()
            && self.has_verify_trace_outputs()
            && self.try_commit_verify_traces(snapshot, base_len, accepted_tokens)?
        {
            return Ok(());
        }
        // Attention KV keeps the ordinary prefix-slice rewind (this skips the
        // recurrent/conv states, which have no sliceable history).
        self.restore_state_snapshot_at(snapshot, base_len)?;
        // Re-advance ONE token at a time (M=1) rather than a single M=num_accepted
        // batch. The recurrent/conv state advance is inherently sequential, so a
        // per-token replay is state-equivalent to a batched forward, but it keeps
        // the shared `Primary` decode executor pinned at the [1,1] shape: a
        // batched M=num_accepted forward would resize the Primary interior arena
        // to [1,num_accepted] and invalidate the captured M=1 decode graph every
        // spec step (Blocker B). Feeding single tokens matches the M=1 base decode
        // shape so the Primary graph stays valid and replays.
        for &token in accepted_tokens {
            let past_len = self.current_len;
            self.decode_argmax(&[token], past_len)?;
        }
        Ok(())
    }
}
