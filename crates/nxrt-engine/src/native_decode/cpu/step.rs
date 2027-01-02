use super::*;

impl NativeDecodeSession {
    pub(in super::super) fn decode_cpu(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        greedy: bool,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        let selection = if greedy {
            NativeCpuSelection::Greedy
        } else {
            NativeCpuSelection::Logits
        };
        self.decode_cpu_with_selection(token_ids, past_len, selection, supplied_inputs, purpose)
    }

    pub(in super::super) fn decode_cpu_with_selection(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        selection: NativeCpuSelection<'_>,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        self.with_host_past(|decoder, previous, undo| {
            decoder.decode_cpu_step(
                token_ids,
                past_len,
                selection,
                supplied_inputs,
                purpose,
                previous,
                undo,
                None,
            )
        })
    }

    pub(super) fn with_host_past<T>(
        &mut self,
        execute: impl FnOnce(&mut Self, &mut NativePastMap, &mut Vec<FixedKvUndo>) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        self.past.require_host_completion()?;
        let mut previous = std::mem::replace(&mut self.past, NativePastMap::empty());
        let mut undo = Vec::new();
        let result = execute(self, &mut previous, &mut undo);
        if result.is_err() {
            if let Some(entries) = previous.exclusive_entries() {
                for entry in undo {
                    let tensor = entries
                        .get_mut(entry.name.as_ref())
                        .and_then(Arc::get_mut)
                        .and_then(past_state::NativePastTensor::ready_mut)
                        .expect("fixed-slot undo retains exclusive ownership");
                    if tensor.require_host_cache_completion().is_ok() {
                        entry.restore(tensor);
                    }
                }
            }
            self.past = previous;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_cpu_step(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        selection: NativeCpuSelection<'_>,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
        previous: &mut NativePastMap,
        undo: &mut Vec<FixedKvUndo>,
        prepared: Option<nxrt_session::DeviceBindingOutputs>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        let valid_rows = self.invocation_sequence_rows(token_ids, supplied_inputs)?;
        let last_logits = !matches!(
            selection,
            NativeCpuSelection::Logits
                | NativeCpuSelection::Verify(_)
                | NativeCpuSelection::Verified { .. }
        ) || matches!(purpose, NativeCpuForwardPurpose::NextToken);
        let padded_tokens = if valid_rows > 1
            && last_logits
            && self.supports_padded_prefill_buckets()
            && self.has_plugin_fused
            && self.prefill_chunk_size.is_none()
            && supplied_inputs.is_empty()
            && !self.has_request_static_inputs()
            && !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_))
            && super::super::plugin_prefill_ladder_enabled()
        {
            let scratch_cap = super::super::plugin_prefill_scratch_cap(
                self.has_sparse_indexed_attention,
                self.fixed_attention_context,
            );
            let cap = match (
                scratch_cap,
                self.interactive_prefill_chunk_cap.map(NonZeroUsize::get),
            ) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => super::super::DEFAULT_PLUGIN_PREFILL_CHUNK_THRESHOLD,
            };
            super::super::padded_prefill_bucket(
                valid_rows,
                past_len,
                self.fixed_attention_context,
                cap,
            )
            .filter(|&bucket| bucket > valid_rows)
            .map(|bucket| {
                let pad_token = *token_ids.last().expect("nonempty prefill slice");
                let mut padded = Vec::with_capacity(bucket);
                padded.extend_from_slice(token_ids);
                padded.resize(bucket, pad_token);
                padded
            })
        } else {
            None
        };
        let effective_tokens = padded_tokens.as_deref().unwrap_or(token_ids);
        let sequence_rows = padded_tokens.as_ref().map_or(valid_rows, Vec::len);
        if !self.compact_gqa.is_empty() || self.prefix_window.is_some() {
            anyhow::ensure!(
                sequence_rows > 0 && past_len == self.current_len,
                "compact Native CPU GQA requires nonempty forward rows at the current cursor {}; restore the exact checkpoint before continuing",
                self.current_len
            );
            for compact in &self.compact_gqa {
                compact.validate_cut(previous, past_len)?;
            }
            if let Some(prefix) = &self.prefix_window {
                prefix.validate_cut(previous, past_len)?;
            }
        }
        let committed_len = past_len
            .checked_add(valid_rows)
            .context("native decode context length overflow")?;
        let total_len = past_len
            .checked_add(sequence_rows)
            .context("native decode context length overflow")?;
        let prepare_span = nxrt_tracer::prof_span!("native.prepare_inputs");
        // Only the explicit index vector certifies a multi-row output.
        // Other decoders can return just the last row for a long input.
        let logits_rows = if self
            .step_input_name(NativeStepInputSource::LogitsIndices)
            .is_some()
        {
            if last_logits { 1 } else { sequence_rows }
        } else if sequence_rows == 1 {
            1
        } else {
            0
        };
        let use_step_cache = !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_));
        let mut owned = self.prepare_cpu_step_inputs_with_cache(
            effective_tokens,
            valid_rows,
            past_len,
            total_len,
            supplied_inputs,
            last_logits,
            use_step_cache,
        )?;
        owned.reserve(self.kv_inputs.len());
        for name in &self.kv_inputs {
            if !previous.contains_key(name) {
                owned.push((name.clone(), self.make_empty_past(name)?));
            }
        }
        let pending_token = self.pending_historical_token(&mut owned, purpose);
        // Release any previous step's `StepTransient` pooled UMA buffers back
        // into `shared_state_pool` before borrowing `self` for step bindings
        // and acquiring output buffers in `run_with_shared_state`, preventing
        // silent 420 MiB pool-miss reallocations after full-accept steps.
        self.release_step_transient_buffers();
        let mut bindings = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .chain(
                pending_token
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.tensor())),
            )
            .collect::<Vec<_>>();
        if let Some(prefix) = &self.prefix_window {
            let positions = bindings
                .iter()
                .find(|(name, _)| *name == prefix.positions)
                .context("prefix-window forward requires its declared absolute position input")?
                .1;
            prefix.validate_positions(positions, sequence_rows, |row| past_len + row)?;
        }
        if let Some(frame) = &self.request_bindings {
            bindings.extend(
                frame
                    .inputs
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.as_ref())),
            );
        }
        bindings.reserve(previous.len());
        let position_port_name = self.step_input_name(NativeStepInputSource::PositionIds);
        let supplied_touches_state = supplied_inputs
            .iter()
            .any(|(name, _)| self.state_bindings.get(name).is_some());
        let append = (self.state_bindings.has_host_append
            && !self.has_request_static_inputs()
            && !supplied_touches_state
            && past_len == self.current_len
            && !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_)))
        .then_some(position_port_name)
        .flatten()
        .and_then(|name| bindings.iter().find(|(input, _)| *input == name))
        .and_then(|(_, positions)| FixedKvAppend::admit(positions, self.current_len, total_len));
        let contiguous_append = append.is_some();
        let mut bound = Vec::new();
        // Map output slots to this invocation's exclusive loans. The optimizer
        // fixes port order at load time, but ownership can change each step.
        let prior_count = previous.len();
        let mut bound_slots = Vec::new();
        if let Some(append) = append
            && previous.has_exclusive_entries()
        {
            let entries = previous
                .exclusive_entries()
                .expect("exclusivity was checked");
            undo.reserve(entries.len());
            bound.reserve(entries.len());
            for (name, owner) in entries {
                let state = self.state_bindings.get(name).filter(|state| {
                    if append.row_count == 1 {
                        return state.single_slot_alias;
                    }
                    let (Some(producer), Some(positions), Ok(rows)) = (
                        state.multi_slot_alias,
                        position_port_name,
                        u32::try_from(append.row_count),
                    ) else {
                        return false;
                    };
                    producer.permits(&self.session, name, &state.output, positions, rows)
                });
                if let Some(state) = state
                    && let Some(tensor) =
                        Arc::get_mut(owner).and_then(past_state::NativePastTensor::ready_mut)
                    && tensor.device() == self.session.device_id()
                    && tensor.layout.is_contiguous(&tensor.shape)
                    && let Some(entry) = FixedKvUndo::capture(
                        state.input.clone(),
                        append,
                        tensor,
                        self.kv_dirty_rows,
                        state.has_zero_tail(tensor),
                    )
                {
                    undo.push(entry);
                    if bound_slots.is_empty() {
                        bound_slots.resize(self.session.outputs().len(), usize::MAX);
                    }
                    bound_slots[state.output_slot] = bound.len();
                    bound.push((name.as_str(), state.output.as_str(), owner));
                    continue;
                }
                bindings.push((name.as_str(), &***owner));
            }
        } else {
            for name in &self.kv_inputs {
                if let Some(tensor) = previous.get(name) {
                    bindings.push((name.as_str(), &***tensor));
                }
            }
        }
        // A complete set of exclusive aliases preserves every owner and
        // key. No snapshot or weak version can observe the old backing.
        // Defer the move until after all fallible output validation.
        let reuse_past = !bound.is_empty()
            && bound.len() == prior_count
            && bound.len() == self.present_to_past.len();
        let mut next_past = if reuse_past {
            None
        } else {
            let inventory = self.present_to_past.values().map(|name| {
                let rank = match self.state_bindings.get(name) {
                    Some(binding) => binding.input_rank(),
                    None => self.session.inputs().iter()
                        .find(|input| &input.name == name)
                        .with_context(|| format!(
                            "Native present mapping refers to missing input '{name}'; export matching state ports"
                        ))?.shape.len(),
                };
                Ok((name.as_str(), rank, true))
            });
            Some(PendingPastMap::new(
                self.semantic_payload_scope.as_ref(),
                inventory,
            )?)
        };
        if !undo.is_empty() {
            tracing::trace!(
                tensors = undo.len(),
                reuse_past,
                saved_bytes = undo
                    .iter()
                    .filter_map(|u| u.saved.as_ref())
                    .map(Vec::len)
                    .sum::<usize>(),
                "fixed KV append journal"
            );
        }
        drop(prepare_span);

        let execution = crate::execution_metrics::ForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(sequence_rows),
            crate::execution_metrics::SequenceLength(total_len),
            crate::execution_metrics::ForwardRows(1),
        );
        let scoped_inputs = (self.has_request_static_inputs()
            || matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_)))
        .then(|| scoped_native_host_inputs(&bindings))
        .transpose()?;
        // A fixed Host prefill can explicitly borrow the next decoder's
        // shared allocator without also opting into plugin aliasing.
        let shared_outputs = self.uses_shared_outputs();
        let shared_pool = if scoped_inputs.is_none()
            && shared_outputs
            && let Some(scope) = &self.semantic_payload_scope
        {
            if self.shared_state_pool.is_none() {
                self.shared_state_pool = Some(shared_state_pool::Pool::new(scope)?);
            }
            self.shared_state_pool.as_ref()
        } else {
            None
        };
        let mut invocation = self.fixed_pipeline.as_mut().map(|pipeline| {
            pipeline.begin(
                sequence_rows,
                last_logits,
                shared_pool.is_some()
                    && scoped_inputs.is_none()
                    && supplied_inputs.is_empty()
                    && pipeline.accepts_state_counts(bound.len(), self.kv_inputs.len()),
            )
        });
        let mut state_only = false;
        let mut selection = selection;
        let run_result: anyhow::Result<_> = if let Some(mut outputs) = prepared {
            // Preserve checkpoint owners. A staged forward used disjoint
            // storage, so import only the proven append into each journaled
            // slot. The normal undo path covers later validation failures.
            for (slot, &index) in bound_slots.iter().enumerate() {
                let Some((_, _, owner)) = bound.get_mut(index) else {
                    continue;
                };
                let source = outputs
                    .get_mut(slot)
                    .and_then(Option::take)
                    .context("missing staged fixed state")?;
                let dst = Arc::get_mut(owner)
                    .and_then(past_state::NativePastTensor::ready_mut)
                    .context("staged append lost exclusive state")?;
                undo[index].import_rows(dst, &source)?;
            }
            Ok(outputs)
        } else {
            // A guarded pipeline reuses the whole decoder for unmatched prompts,
            // continuations and idle service. Keep the slot until both stages exit.
            let mut _prefix_slot = None;
            if let Some(call) = &mut invocation
                && call.split
                && let Some(peer) = self.prefill_load.as_deref()
                && !peer.decode_guard_rows.is_empty()
            {
                if past_len == 0 {
                    _prefix_slot = peer.guard_slot(sequence_rows);
                }
                call.split = _prefix_slot.is_some();
                tracing::debug!(model=%peer.model, sequence_rows, past_len, split=call.split, "guarded pipeline prefill");
            }
            let _run_span = nxrt_tracer::prof_span!("native.session_run");
            let _active = self.prefill_load.as_deref().map(|group| {
                group
                    .load
                    .enter(sequence_rows, self.placement_run.is_some())
            });
            let mut states = bound
                .iter_mut()
                .map(|(past, present, owner)| {
                    let tensor = Arc::get_mut(owner)
                        .and_then(past_state::NativePastTensor::ready_mut)
                        .expect("selected fixed-slot state is exclusive");
                    (*past, *present, tensor)
                })
                .collect::<Vec<_>>();
            let mut run = || -> anyhow::Result<nxrt_session::DeviceBindingOutputs> {
                let outputs = match (purpose, &scoped_inputs) {
                    (NativeCpuForwardPurpose::HistoricalReplay(ticket), Some(inputs)) => {
                        self.session.run_in_temporary_host_arena(ticket, inputs)?
                    }
                    (NativeCpuForwardPurpose::HistoricalReplay(_), None) => anyhow::bail!(
                        "historical Native target input has no complete Host loan set; abort its owning arena"
                    ),
                    (_, Some(inputs)) => self.session.run_host_inputs(inputs)?,
                    (_, None) => {
                        if let (Some(allocator), Some(scope)) =
                            (&self.shared_state_allocator, &self.semantic_payload_scope)
                            && shared_outputs
                        {
                            let mut profile_inputs;
                            let mut profile = &mut self.session;
                            let extra;
                            let mut feeds = bindings.as_slice();
                            let output_count = profile.outputs().len();
                            let mut projection = None;
                            let projected_slots;
                            let mut bound = bound_slots.as_slice();
                            let admits = |sibling: &nxrt_session::InferenceSession| {
                                self.state_bindings.admits_sibling(
                                    sibling,
                                    self.step_inputs
                                        .iter()
                                        .find(|b| b.source == NativeStepInputSource::PositionIds)
                                        .map(|b| b.name.as_str()),
                                    sequence_rows,
                                )
                            };
                            if self.fixed_pipeline.is_none()
                                && let Some(sampler) = self.device_sampler.as_mut()
                            {
                                if matches!(purpose, NativeCpuForwardPurpose::MtpPrefill) {
                                    if let Some((priming, slots)) = sampler
                                        .priming_profile(profile, |name| {
                                            self.present_to_past.contains_key(name)
                                        })
                                        && admits(priming)
                                    {
                                        projected_slots = slots
                                            .iter()
                                            .map(|&i| {
                                                bound_slots.get(i).copied().unwrap_or(usize::MAX)
                                            })
                                            .collect::<Vec<_>>();
                                        bound = &projected_slots;
                                        profile_inputs = bindings.clone();
                                        profile_inputs.retain(|(name, _)| {
                                            priming.inputs().iter().any(|m| m.name == *name)
                                        });
                                        feeds = &profile_inputs;
                                        profile = priming;
                                        projection = Some(slots);
                                    }
                                } else if logits_rows == sequence_rows
                                    && let Some((joined, result, args)) = sampler.transition(
                                        profile,
                                        &self.logits,
                                        selection,
                                        sequence_rows,
                                        admits,
                                    )?
                                {
                                    profile = joined;
                                    selection = result;
                                    extra = args;
                                    if !extra.is_empty() {
                                        profile_inputs = bindings.clone();
                                        profile_inputs
                                            .extend(extra.iter().map(|(name, t)| (*name, t)));
                                        feeds = &profile_inputs;
                                    }
                                }
                            }
                            let outputs = Self::run_with_shared_state(
                                profile,
                                feeds,
                                allocator,
                                scope,
                                |name| {
                                    self.present_to_past
                                        .get(name)
                                        .and_then(|past| self.state_bindings.get(past))
                                },
                                &self.state_bindings,
                                &self.logits,
                                if matches!(purpose, NativeCpuForwardPurpose::MtpPrefill) {
                                    Some(super::super::verify_traces::MTP_HIDDEN_OUTPUT)
                                } else {
                                    self.fixed_prefix_identity
                                        .as_ref()
                                        .and(self.hidden_output.as_deref())
                                },
                                logits_rows,
                                sequence_rows,
                                total_len,
                                shared_pool,
                                &mut states,
                                bound,
                                self.fixed_pipeline
                                    .as_deref_mut()
                                    .filter(|_| invocation.as_ref().is_some_and(|call| call.split)),
                            )?;
                            let Some(slots) = projection else {
                                return Ok(outputs);
                            };
                            anyhow::ensure!(
                                outputs.len() == slots.len(),
                                "priming output count mismatch"
                            );
                            // Restore source output indices, including omitted slots for aliased writes.
                            let mut full: nxrt_session::DeviceBindingOutputs =
                                (0..output_count).map(|_| None).collect();
                            for (&slot, tensor) in slots.iter().zip(outputs) {
                                full[slot] = tensor;
                            }
                            state_only = true;
                            return Ok(full);
                        }
                        if !states.is_empty() {
                            let mut external: Vec<_> = states
                                .iter_mut()
                                .map(|(past, present, tensor)| {
                                    nxrt_session::ExternalTensorBinding::alias_host(
                                        past, present, tensor,
                                    )
                                })
                                .collect();
                            // SAFETY: all aliased state loans are exclusive and the
                            // plugin executes synchronously on these Host allocations.
                            let (outputs, _) = unsafe {
                                self.session.run_with_external_tensor_bindings(
                                    nxrt_session::RegionInputs::Tensors(&bindings),
                                    &mut external,
                                )
                            }?;
                            return Ok(outputs);
                        }
                        self.session.run(&bindings)?
                    }
                };
                Ok(outputs.into_iter().map(Some).collect())
            };
            if sequence_rows == 1 && !self.has_plugin_fused {
                let uses_decode_pool = self.uses_decode_pool;
                nxrt_ep_cpu::with_decode_pool_scope(uses_decode_pool, &mut run)
            } else {
                run()
            }
        };
        let outputs = match run_result {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                bail!("native decoder forward pass failed{diagnosis}: {error}");
            }
        };
        if let (Some(pipeline), Some(call)) = (&mut self.fixed_pipeline, invocation) {
            pipeline.observe(call);
        }
        execution.completed();
        let fetch_span = nxrt_tracer::prof_span!("native.logits_fetch");
        if outputs.len() != self.session.outputs().len() {
            bail!(
                "native decoder returned {} outputs, but the graph declares {}",
                outputs.len(),
                self.session.outputs().len()
            );
        }
        let mut logits = None;
        let mut hidden = std::collections::BTreeMap::new();
        let capture_verify_traces =
            (2..=12).contains(&sequence_rows) && !last_logits && padded_tokens.is_none();
        let mut verify_gdn_trajectories = HashMap::new();
        let mut verify_gdn_conv_ins = HashMap::new();
        let mut verify_ple_conv_ins = HashMap::new();
        let mut verify_qsa_tail_ins = HashMap::new();
        let mut mtp_hidden_tensor: Option<Tensor> = None;
        let mut tap_features_tensor: Option<Tensor> = None;
        let compressed_state_enabled = !self.compressed_state.is_empty();
        for (slot, (metadata, tensor)) in self.session.outputs().iter().zip(outputs).enumerate() {
            if state_only && !self.present_to_past.contains_key(&metadata.name) {
                continue;
            }
            let Some(tensor) = tensor else {
                let (past, _, owner) = bound_slots
                    .get(slot)
                    .and_then(|&index| bound.get(index))
                    .filter(|(_, present, _)| *present == metadata.name)
                    .with_context(|| {
                        format!("native decoder omitted unbound output '{}'", metadata.name)
                    })?;
                if let Some(next) = &mut next_past {
                    next.insert_shared(past, Arc::clone(owner));
                }
                continue;
            };
            if metadata.name == self.logits {
                logits = Some(tensor);
            } else if metadata.name == super::super::verify_traces::MTP_HIDDEN_OUTPUT {
                if matches!(purpose, NativeCpuForwardPurpose::MtpPrefill) {
                    continue;
                }
                if self.conditioning_outputs.contains(&metadata.name) {
                    hidden.insert(metadata.name.clone(), tensor.try_clone()?);
                }
                mtp_hidden_tensor = Some(tensor);
            } else if metadata.name == super::super::verify_traces::HIDDEN_TAP_FEATURES_OUTPUT {
                if self.conditioning_outputs.contains(&metadata.name) {
                    hidden.insert(metadata.name.clone(), tensor.try_clone()?);
                }
                tap_features_tensor = Some(tensor);
            } else if let Some(layer_idx) = super::super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::super::verify_traces::VERIFY_GDN_TRAJECTORY_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_gdn_trajectories.insert(layer_idx, tensor);
                }
            } else if let Some(layer_idx) = super::super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::super::verify_traces::VERIFY_GDN_CONV_IN_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_gdn_conv_ins.insert(layer_idx, tensor);
                }
            } else if let Some(layer_idx) = super::super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::super::verify_traces::VERIFY_PLE_CONV_IN_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_ple_conv_ins.insert(layer_idx, tensor);
                }
            } else if let Some(layer_idx) = super::super::verify_traces::parse_verify_layer(
                &metadata.name,
                super::super::verify_traces::VERIFY_QSA_TAIL_IN_PREFIX,
            ) {
                if capture_verify_traces && tensor.shape.get(1) == Some(&sequence_rows) {
                    verify_qsa_tail_ins.insert(layer_idx, tensor);
                }
            } else if self.conditioning_outputs.contains(&metadata.name) {
                hidden.insert(metadata.name.clone(), tensor);
            } else if let Some(past) = self.present_to_past.get(&metadata.name) {
                let next_past = next_past.as_mut().with_context(|| format!(
                    "exclusive KV output '{}' returned replacement storage. Check the plugin alias contract before retrying",metadata.name
                ))?;
                if let Some(prefix) = self
                    .prefix_window
                    .as_ref()
                    .filter(|binding| binding.contains(past))
                {
                    let allocator = tensor::host_tensors_for_session(&self.session)?;
                    let retained = prefix.stage(&allocator, past, &tensor, past_len, total_len)?;
                    let rank = retained.shape.len();
                    next_past.insert_owned(past, retained, rank)?;
                    continue;
                }
                if let Some(compact) = self
                    .compact_gqa
                    .iter()
                    .find(|compact| compact.past.contains(past))
                {
                    anyhow::ensure!(
                        tensor.shape.get(2) == Some(&sequence_rows),
                        "compact GQA candidate '{}' does not cover every forward row; check the private output shape",
                        metadata.name
                    );
                    let prior = bindings
                        .iter()
                        .find(|(name, _)| *name == past)
                        .map(|(_, tensor)| *tensor)
                        .with_context(|| {
                            format!("compact GQA lost retained input '{past}' before publication")
                        })?;
                    let allocator = tensor::host_tensors_for_session(&self.session)?;
                    let retained = paged_gqa::stage_compact_host_rows(
                        &allocator,
                        prior,
                        &tensor,
                        compact.max_rows,
                    )?;
                    next_past.insert_owned(past, retained, 4)?;
                    continue;
                }
                // Canonical resolved bindings distinguish whole replacement
                // from append, including low-rank and dynamically bounded state.
                // Typed compressed records retain their separate transition rule.
                let compressed_transition = compressed_state_enabled
                    .then(|| self.compressed_state.transition_for_present(&metadata.name))
                    .flatten();
                match compressed_transition {
                    Some(csa::CompressedStateTransitionSpec::Record(spec)) => {
                        let prior = bindings
                            .iter()
                            .find(|(name, _)| *name == spec.input)
                            .map(|(_, tensor)| *tensor)
                            .with_context(|| {
                                format!(
                                    "compressed-attention transition '{}' => '{}' has no bound \
                                     past tensor",
                                    spec.input, spec.output
                                )
                            })?;
                        csa::validate_record_transition(
                            spec,
                            prior.into(),
                            (&tensor).into(),
                            past_len,
                            total_len,
                            1,
                        )?;
                        self.compressed_state_stats.transitions_validated = self
                            .compressed_state_stats
                            .transitions_validated
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_allocations = self
                            .compressed_state_stats
                            .host_output_allocations
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_bytes = self
                            .compressed_state_stats
                            .host_output_bytes
                            .saturating_add(
                                u64::try_from(tensor.as_bytes().len()).unwrap_or(u64::MAX),
                            );
                        self.compressed_state_stats.telemetry_updates = self
                            .compressed_state_stats
                            .telemetry_updates
                            .saturating_add(1);
                    }
                    Some(csa::CompressedStateTransitionSpec::Carry(spec)) => {
                        let prior = bindings
                            .iter()
                            .find(|(name, _)| *name == spec.input)
                            .map(|(_, tensor)| *tensor)
                            .with_context(|| {
                                format!(
                                    "compressed-attention transition '{}' => '{}' has no bound \
                                     past tensor",
                                    spec.input, spec.output
                                )
                            })?;
                        csa::validate_carry_transition(spec, prior.into(), (&tensor).into(), 1)?;
                        self.compressed_state_stats.transitions_validated = self
                            .compressed_state_stats
                            .transitions_validated
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_allocations = self
                            .compressed_state_stats
                            .host_output_allocations
                            .saturating_add(1);
                        self.compressed_state_stats.host_output_bytes = self
                            .compressed_state_stats
                            .host_output_bytes
                            .saturating_add(
                                u64::try_from(tensor.as_bytes().len()).unwrap_or(u64::MAX),
                            );
                        self.compressed_state_stats.telemetry_updates = self
                            .compressed_state_stats
                            .telemetry_updates
                            .saturating_add(1);
                    }
                    None if self.state_bindings.get(past).is_some() => {
                        self.state_bindings.get(past).unwrap().validate_shape(
                            past,
                            tensor.dtype,
                            &tensor.shape,
                            total_len,
                        )?;
                        if let Some(prior) = bindings
                            .iter()
                            .find(|(name, _)| *name == past)
                            .map(|(_, tensor)| *tensor)
                        {
                            self.state_bindings.get(past).unwrap().validate_transition(
                                past,
                                &prior.shape,
                                &tensor.shape,
                            )?;
                        }
                    }
                    None => {
                        let seq_axis = tensor.shape.len().checked_sub(2).with_context(|| {
                            format!("native present tensor '{}' rank is below 2", metadata.name)
                        })?;
                        if tensor.shape[seq_axis] != total_len {
                            bail!(
                                "native present tensor '{}' sequence length {} does not match \
                                 {total_len}",
                                metadata.name,
                                tensor.shape[seq_axis]
                            );
                        }
                    }
                }
                let rank = self
                    .session
                    .inputs()
                    .iter()
                    .find(|input| &input.name == past)
                    .with_context(|| {
                        format!("Native state input '{past}' disappeared after preflight")
                    })?
                    .shape
                    .len();
                #[cfg(target_os = "macos")]
                let tensor = if let Some(allocator) = &self.retained_host_kv_allocator
                    && self.state_bindings.get(past).is_some_and(|state| {
                        state.wants_retained_host_cache(self.target_verification)
                    }) {
                    allocator.prepare_retained_host_cache(tensor, retained_cache_alignment()?)?
                } else {
                    tensor
                };
                next_past.insert_owned(past, tensor, rank)?;
            }
        }
        if let Some(next) = &next_past {
            for (present, past) in &self.present_to_past {
                if !next.contains_key(past) {
                    bail!("native decoder omitted present output '{present}'");
                }
            }
        }
        let conditioning_row = padded_tokens.is_some().then_some(valid_rows - 1);
        let (result, conditioning) = if state_only {
            (NativeCpuDecodeResult::Logits(LogitsBatch::empty()), None)
        } else {
            self.prepare_cpu_logits_and_hidden_with_selection_at_row(
                logits,
                hidden,
                selection,
                purpose,
                conditioning_row,
            )?
        };
        drop(fetch_span);

        let _kv_span = nxrt_tracer::prof_span!("native.kv_update");
        drop(bindings);
        if use_step_cache {
            self.reclaim_cpu_step_inputs(owned);
        } else {
            drop(owned);
        }
        let auxiliary = ProposerRows::extract(
            mtp_hidden_tensor.as_ref(),
            tap_features_tensor.as_ref(),
            valid_rows,
        )?;
        let next_verify_traces = if capture_verify_traces
            && (!verify_gdn_trajectories.is_empty()
                || !verify_gdn_conv_ins.is_empty()
                || !verify_ple_conv_ins.is_empty()
                || !verify_qsa_tail_ins.is_empty())
        {
            Some(super::super::verify_traces::VerifyStepTraces {
                base_len: past_len,
                rows: sequence_rows,
                gdn_trajectories: verify_gdn_trajectories,
                gdn_conv_ins: verify_gdn_conv_ins,
                ple_conv_ins: verify_ple_conv_ins,
                qsa_tail_ins: verify_qsa_tail_ins,
                mtp_hidden: mtp_hidden_tensor,
                tap_features: tap_features_tensor,
            })
        } else {
            None
        };
        self.past = match next_past {
            Some(next) => next.finish()?,
            None => std::mem::replace(previous, NativePastMap::empty()),
        };
        self.last_conditioning = conditioning;
        self.last_verify_traces = next_verify_traces;
        auxiliary.commit(self);
        self.current_len = committed_len;
        if contiguous_append {
            self.kv_dirty_rows = self.kv_dirty_rows.max(total_len);
        } else {
            self.kv_dirty_rows = usize::MAX;
        }
        Ok(result)
    }
}
