use super::*;

impl NativeDecodeSession {
    /// No committed state changes until the caller accepts a prefix.
    pub(crate) fn stage_cpu_verify_tail<'draft>(
        &mut self,
        draft: &'draft [TokenId],
        base: usize,
    ) -> anyhow::Result<Option<(LogitsBatch, NativeCpuVerifyTail<'draft>)>> {
        let rows = draft.len();
        if rows == 0
            || base != self.current_len
            || self.cuda.is_some()
            || self.cpu_kv.is_some()
            || !self.compressed_state.is_empty()
            || self.has_request_static_inputs()
            || self.has_eager_step_inputs()
            || !self.session.device_id().is_host_accessible()
        {
            return Ok(None);
        }
        let Some(history) = self.past.version() else {
            return Ok(None);
        };
        let Some(position_name) = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned)
        else {
            return Ok(None);
        };
        let total = base.checked_add(rows).context(
            "Native verification exceeds the Host position range; reduce the draft width",
        )?;
        let mut plans = Vec::new();
        let mut output_policy = None;
        for (present, past) in &self.present_to_past {
            let Some(state) = self.state_bindings.get(past) else {
                return Ok(None);
            };
            let Some(tensor) = self.past.get(past) else {
                return Ok(None);
            };
            let (limit, policy) = match state.verify_state {
                state_bindings::VerifyState::CompactKv(limit, policy) => (limit as usize, policy),
                state_bindings::VerifyState::WholeReplacement => continue,
                state_bindings::VerifyState::Unsupported => {
                    tracing::debug!(
                        past,
                        present,
                        "compact Native KV verification declined: state has neither a proven compact contract nor a declared whole-replacement carry"
                    );
                    return Ok(None);
                }
            };
            if output_policy
                .replace(policy)
                .is_some_and(|prior| prior != policy)
            {
                tracing::debug!(
                    "compact Native KV verification declined: bindings mix incompatible compiled output policies"
                );
                return Ok(None);
            }
            let &[1, heads, capacity, width] = tensor.shape.as_slice() else {
                return Ok(None);
            };
            if rows > limit
                || total > capacity
                || rows >= capacity
                || heads == 0
                || width == 0
                || !matches!(
                    tensor.dtype,
                    DataType::Float16
                        | DataType::Float8E4M3FN
                        | DataType::BFloat16
                        | DataType::Float32
                )
                || tensor.device() != self.session.device_id()
            {
                tracing::debug!(
                    past,
                    present,
                    rows,
                    base,
                    capacity,
                    limit,
                    "compact Native KV verification declined: compiled contract or physical bounds do not cover this append"
                );
                return Ok(None);
            }
            let Ok(bytes) = tensor.try_as_host_bytes() else {
                return Ok(None);
            };
            if !(bytes.as_ptr() as usize).is_multiple_of(tensor.dtype.byte_size())
                || nxrt_ir::checked_expected_bytes(tensor.dtype, &tensor.shape) != Some(bytes.len())
            {
                return Ok(None);
            }
            plans.push((
                past.clone(),
                present.clone(),
                heads,
                capacity,
                width,
                tensor.dtype,
            ));
        }
        if plans.is_empty() {
            return Ok(None);
        }
        let owned = self.prepare_cpu_step_inputs(draft, base, total, &[], false)?;
        let Some((owned_position_name, positions)) =
            owned.iter().find(|(name, _)| name == &position_name)
        else {
            tracing::debug!(
                "compact Native KV verification declined: prepared inputs omit position input '{position_name}'"
            );
            return Ok(None);
        };
        if !NativeCpuVerifyTail::verify_positions(positions, base, rows) {
            tracing::debug!(
                "compact Native KV verification declined: position input '{owned_position_name}' does not name a contiguous append at {base}"
            );
            return Ok(None);
        }
        let inputs = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .chain(
                self.past
                    .iter()
                    .map(|(name, owner)| (name.as_str(), &***owner)),
            )
            .map(|(name, tensor)| {
                let retain_original = plans.iter().any(|(past, ..)| past == name);
                scoped_native_host_input(name, tensor, retain_original)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        if output_policy == Some(state_bindings::VerifyOutputPolicy::CallerSizedRetained) {
            for (name, view) in &inputs {
                if plans.iter().any(|(past, ..)| past == name) && !view.has_live_retained_backing()
                {
                    tracing::debug!(
                        past = name,
                        "compact Native KV verification declined: no live original retained Host backing"
                    );
                    return Ok(None);
                }
            }
        }
        let mut outputs = Vec::with_capacity(plans.len());
        for (past, present, heads, capacity, width, dtype) in &plans {
            let output =
                if output_policy == Some(state_bindings::VerifyOutputPolicy::CallerSizedRetained) {
                    self.session.allocate_retained_kv_tail(
                        past,
                        present,
                        owned_position_name,
                        *dtype,
                        [1, *heads, *capacity, *width],
                        rows,
                    )
                } else {
                    let shape = vec![1, *heads, rows, *width];
                    self.session.allocate_device_output_binding(
                        present.clone(),
                        *dtype,
                        shape.clone(),
                        shape,
                    )
                };
            outputs.push(output.context("allocate draft-sized Native KV outputs; reduce speculative width or disable speculation")?);
        }
        let forward = crate::execution_metrics::ForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(rows),
            crate::execution_metrics::SequenceLength(total),
            crate::execution_metrics::ForwardRows(1),
        );
        let pairs = || {
            plans
                .iter()
                .map(|(past, present, ..)| (past.as_str(), present.as_str()))
                .collect::<Vec<_>>()
        };
        let result = match output_policy.expect("nonempty compact plans have a policy") {
            state_bindings::VerifyOutputPolicy::CallerSizedRetained => {
                self.session.run_host_inputs_with_retained_kv_tails(
                    &inputs,
                    &mut outputs,
                    &pairs(),
                    owned_position_name,
                )
            }
            #[cfg(feature = "staged-kv-tail-test-probe")]
            state_bindings::VerifyOutputPolicy::CallerSizedProbe => self
                .session
                .run_host_inputs_with_caller_sized_kv_tails_for_test(
                    &inputs,
                    &mut outputs,
                    &pairs(),
                    owned_position_name,
                ),
            state_bindings::VerifyOutputPolicy::KernelSized => self
                .session
                .run_host_inputs_with_device_bindings(&inputs, &mut outputs),
        };
        let result = result
            .context("run Native compact KV verification; committed history was not lent for writing, recreate the provider if completion failed")?;
        forward.completed();
        let mut tails = Vec::with_capacity(plans.len());
        let mut replacements = Vec::new();
        let mut logits = None;
        let mut hidden = std::collections::BTreeMap::new();
        for (meta, tensor) in self.session.outputs().iter().zip(result) {
            if let Some(index) = plans
                .iter()
                .position(|(_, present, ..)| present == &meta.name)
            {
                anyhow::ensure!(
                    tensor.is_none(),
                    "compact Native KV output '{}' returned a separate tensor; fix the provider's v1 bound output implementation",
                    meta.name
                );
                let (past, _, heads, capacity, width, dtype) = &plans[index];
                let bytes = outputs[index].read_bytes().with_context(|| {
                    format!(
                        "read completed compact Native KV output '{}'; discard this verification",
                        meta.name
                    )
                })?;
                anyhow::ensure!(
                    nxrt_ir::checked_expected_bytes(*dtype, &[1, *heads, rows, *width])
                        == Some(bytes.len()),
                    "compact Native KV output '{}' does not cover exactly {rows} draft rows; fix the provider's v1 output geometry",
                    meta.name
                );
                tails.push(VerifyTailBinding {
                    past: past.clone(),
                    heads: *heads,
                    capacity: *capacity,
                    row_bytes: *width * dtype.byte_size(),
                    bytes,
                });
                continue;
            }

            let Some(tensor) = tensor else {
                bail!(
                    "compact Native verification omitted output '{}'; return every unbound graph output",
                    meta.name
                );
            };
            if meta.name == self.logits {
                logits = Some(tensor);
            } else if self.conditioning_outputs.contains(&meta.name) {
                hidden.insert(meta.name.clone(), tensor);
            } else if let Some(past) = self.present_to_past.get(&meta.name) {
                let state = self
                    .state_bindings
                    .get(past)
                    .expect("all pairs preflighted");
                state.validate_shape(past, tensor.dtype, &tensor.shape, total)?;
                state.validate_transition(past, &self.past[past].shape, &tensor.shape)?;
                replacements.push((past.clone(), tensor));
            }
        }
        anyhow::ensure!(
            tails.len() == plans.len(),
            "compact Native verification omitted a KV binding; return all compiled outputs"
        );
        let (result, conditioning) = self.prepare_cpu_logits_and_hidden(
            logits,
            hidden,
            false,
            NativeCpuForwardPurpose::Generation,
        )?;
        let NativeCpuDecodeResult::Logits(logits) = result else {
            unreachable!("compact verification requests all logits");
        };
        Ok(Some((
            logits,
            NativeCpuVerifyTail {
                origin: self.physical_output_origin.clone(),
                history,
                base,
                draft,
                tails,
                replacements,
                conditioning,
            },
        )))
    }

    #[cfg(feature = "staged-kv-tail-test-probe")]
    #[doc(hidden)]
    pub fn exercise_caller_sized_verify_for_test(
        &mut self,
        draft: &[TokenId],
        accepted: usize,
    ) -> anyhow::Result<(LogitsBatch, usize, usize)> {
        anyhow::ensure!(
            self.present_to_past
                .values()
                .any(
                    |past| self.state_bindings.get(past).is_some_and(|b| matches!(
                        b.verify_state,
                        state_bindings::VerifyState::CompactKv(
                            _,
                            state_bindings::VerifyOutputPolicy::CallerSizedProbe
                        )
                    ))
                ),
            "caller-sized staged verification has no certified Native state bindings; inspect the compiled writer proofs and load a staged probe plugin"
        );
        if let Some((present, past)) = self.present_to_past.iter().find(|(_, past)| {
            self.state_bindings
                .get(past)
                .is_none_or(|b| matches!(b.verify_state, state_bindings::VerifyState::Unsupported))
        }) {
            bail!(
                "caller-sized staged verification cannot prove state '{past}' -> '{present}'; check the decoder state declarations and the compiled writer topology"
            );
        }
        let (logits, staged) = self.stage_cpu_verify_tail(draft, self.current_len)?
            .context("caller-sized staged verification declined the real draft; inspect Native state admission and compiled output limits")?;
        let counts = (staged.tails.len(), staged.replacements.len());
        let verify_unique = std::env::var("NXRT_STAGED_KV_TAIL_REPEAT_TEST").as_deref() == Ok("1");
        let original: Vec<_> = if verify_unique {
            staged
                .tails
                .iter()
                .map(|tail| {
                    let bytes = self.past[&tail.past].as_bytes();
                    (tail.past.clone(), bytes.as_ptr())
                })
                .collect()
        } else {
            Vec::new()
        };
        self.finish_cpu_verify_tail(staged, accepted)?;
        for (binding, before) in original {
            anyhow::ensure!(
                self.past[&binding].as_bytes().as_ptr() == before,
                "repeated compact verification replaced uniquely owned history '{binding}'; inspect the acceptance path for retained owners"
            );
        }
        Ok((logits, counts.0, counts.1))
    }

    pub(crate) fn finish_cpu_verify_tail(
        &mut self,
        stage: NativeCpuVerifyTail<'_>,
        accepted: usize,
    ) -> anyhow::Result<()> {
        self.validate_cpu_verify_tail(&stage, accepted)?;
        if !stage.needs_prefix_replay(accepted) {
            return self.commit_cpu_verify_tail(stage, accepted);
        }
        // Whole replacement state (or a retained feature row) cannot be sliced
        // out of the batched forward. Replay only accepted tokens using the
        // same compact contract, and publish nothing if any replay step fails.
        let base = stage.base;
        let accepted = &stage.draft[..accepted];
        drop(stage);
        // One replay stage can fail before commit but cannot fail after any
        // write. A rollback owner is needed only across multiple commits.
        if accepted.len() == 1 {
            let (_, tail) = self.stage_cpu_verify_tail(accepted, base)?
                .context("compact Native KV verification could not replay the accepted row; check the provider's v1 row capability")?;
            return self.commit_cpu_verify_tail(tail, 1);
        }
        let history = self.past.clone();
        let conditioning = self.last_conditioning.clone();
        let result = (|| {
            for &token in accepted {
                let (_, tail) = self.stage_cpu_verify_tail(std::slice::from_ref(&token), self.current_len)?
                    .context("compact Native KV verification could not replay one accepted row; preserve the original boundary and check the provider's v1 row capability")?;
                self.commit_cpu_verify_tail(tail, 1)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.past = history;
            self.current_len = base;
            self.last_conditioning = conditioning;
        }
        result
    }

    pub(super) fn validate_cpu_verify_tail(
        &self,
        stage: &NativeCpuVerifyTail<'_>,
        accepted: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            stage.history.matches(&self.past)
                && Arc::ptr_eq(&stage.origin, &self.physical_output_origin)
                && stage.base == self.current_len
                && accepted <= stage.draft.len(),
            "compact Native KV commit no longer matches its verified boundary or accepted width {accepted}; replay from the original committed boundary"
        );
        Ok(())
    }

    pub(super) fn commit_cpu_verify_tail(
        &mut self,
        stage: NativeCpuVerifyTail<'_>,
        accepted: usize,
    ) -> anyhow::Result<()> {
        self.validate_cpu_verify_tail(&stage, accepted)?;
        anyhow::ensure!(
            !stage.needs_prefix_replay(accepted),
            "compact Native KV prefix {accepted} requires replay of non-sliceable output state; finish through the accepted-token path"
        );
        let NativeCpuVerifyTail {
            history,
            base,
            draft,
            tails,
            replacements,
            conditioning,
            ..
        } = stage;
        let rows = draft.len();
        drop(history);
        if accepted == 0 {
            #[cfg(feature = "staged-kv-tail-test-probe")]
            trace_verify_commit(&tails, base, rows, accepted, &HashSet::new());
            return Ok(());
        }
        let mut inplace = HashSet::new();
        if let Some(entries) = self.past.exclusive_entries() {
            for tail in &tails {
                if entries
                    .get_mut(&tail.past)
                    .and_then(Arc::get_mut)
                    .and_then(past_state::NativePastTensor::ready_mut)
                    .is_some_and(|tensor| tensor.unique_host_bytes_mut().is_ok())
                {
                    inplace.insert(tail.past.as_str());
                }
            }
        }
        let mut next = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.past.iter().map(|(name, state)| {
                Ok((
                    name.as_str(),
                    state.shape.len(),
                    !inplace.contains(name.as_str()),
                ))
            }),
        )?;
        for tail in &tails {
            let old = &self.past[&tail.past];
            if inplace.contains(tail.past.as_str()) {
                next.insert_shared(&tail.past, Arc::clone(old));
            } else {
                // An independently retained state version must remain immutable.
                let allocator = old.host_tensor_allocator()?;
                #[cfg(target_os = "macos")]
                let mut copy = if self
                    .state_bindings
                    .get(&tail.past)
                    .is_some_and(state_bindings::NativeStateBinding::has_retained_kv_tail)
                {
                    allocator
                        .try_copy_retained_host_cache(old, retained_cache_alignment()?)?
                        .with_context(|| format!(
                            "copy shared KV history '{}' into retained Host storage; use a provider with registered Host allocations",
                            tail.past
                        ))?
                } else {
                    allocator.copy_tensor(old)?
                };
                #[cfg(not(target_os = "macos"))]
                let mut copy = allocator.copy_tensor(old)?;
                tail.publish(copy.unique_host_bytes_mut()?, base, rows, accepted);
                next.insert_owned(&tail.past, copy, old.shape.len())?;
            }
        }
        for (name, tensor) in replacements {
            let rank = self.past[&name].shape.len();
            next.insert_owned(&name, tensor, rank)?;
        }
        let mut next = next.finish()?;
        // No fallible operation or other observer between retiring the previous
        // map and writing verified intervals into its unshared tensor owners.
        self.past = NativePastMap::empty();
        let entries = next.exclusive_entries().expect("private committed map");
        for tail in tails
            .iter()
            .filter(|tail| inplace.contains(tail.past.as_str()))
        {
            let bytes = entries
                .get_mut(&tail.past)
                .and_then(Arc::get_mut)
                .and_then(past_state::NativePastTensor::ready_mut)
                .expect("preflighted exclusive KV owner")
                .unique_host_bytes_mut()
                .expect("preflighted writable KV backing");
            tail.publish(bytes, base, rows, accepted);
        }
        self.past = next;
        self.current_len = base + accepted;
        self.kv_dirty_rows = usize::MAX;
        self.last_conditioning = conditioning;
        #[cfg(feature = "staged-kv-tail-test-probe")]
        trace_verify_commit(&tails, base, rows, accepted, &inplace);
        Ok(())
    }
}
