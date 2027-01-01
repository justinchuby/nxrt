use super::*;

impl NativeDecodeSession {
    /// Decode one or more tokens using the persistent in-place CPU KV cache.
    ///
    /// Mirrors [`Self::decode_cpu`] but replaces the growing past-KV host inputs
    /// and the full present-KV host round-trip with present==past device
    /// bindings: `input_ids`, `attention_mask` and `position_ids` are still fed
    /// as fresh host inputs, but the KV caches persist in host buffers that the
    /// GroupQueryAttention kernel appends to in place. Only bound (present) KV
    /// outputs are suppressed; `logits`/`hidden` materialize as usual.
    pub(in super::super) fn decode_cpu_inplace(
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
        self.decode_cpu_inplace_with_selection(
            token_ids,
            past_len,
            selection,
            supplied_inputs,
            purpose,
        )
    }

    pub(in super::super) fn decode_cpu_inplace_with_selection(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        selection: NativeCpuSelection<'_>,
        supplied_inputs: &[(String, Tensor)],
        purpose: NativeCpuForwardPurpose<'_>,
    ) -> anyhow::Result<NativeCpuDecodeResult> {
        let sequence_rows = self.invocation_sequence_rows(token_ids, supplied_inputs)?;
        let total_len = past_len
            .checked_add(sequence_rows)
            .context("native decode context length overflow")?;
        // Outgrowing the current capacity re-binds a larger cache rather than
        // failing the decode: capacity is a buffer-sizing decision, not a model
        // limit, and the old behaviour turned a 4097-token context into a hard
        // error.
        {
            let state = self
                .cpu_kv
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("decode_cpu_inplace requires CPU KV state"))?;
            if total_len > state.max_len {
                state
                    .grow_to(&self.session, total_len, past_len)
                    .with_context(|| {
                        format!("growing the CPU KV cache to hold {total_len} positions")
                    })?;
            }
        }

        let prepare_span = nxrt_tracer::prof_span!("native.prepare_inputs");
        // The KV ports bound in `cpu_kv` are device-bound (present==past), so
        // only generated/routed step inputs plus any non-bound replacement
        // states (hybrid ShortConv / bounded SWA caches) are fed as host inputs.
        let use_step_cache = !matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_));
        let mut owned = self.prepare_cpu_step_inputs_with_cache(
            token_ids,
            token_ids.len(),
            past_len,
            total_len,
            supplied_inputs,
            !matches!(selection, NativeCpuSelection::Logits)
                || matches!(purpose, NativeCpuForwardPurpose::NextToken),
            use_step_cache,
        )?;
        let unbound_kv_inputs: Vec<String> = {
            let state = self.cpu_kv.as_ref().unwrap();
            self.kv_inputs
                .iter()
                .filter(|name| !state.contains_past(name))
                .cloned()
                .collect()
        };
        for name in &unbound_kv_inputs {
            if !self.past.contains_key(name) {
                owned.push((name.clone(), self.make_empty_past(name)?));
            }
        }
        let pending_token = self.pending_historical_token(&mut owned, purpose);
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
        for name in &unbound_kv_inputs {
            if let Some(tensor) = self.past.get(name) {
                bindings.push((name.as_str(), &***tensor));
            }
        }
        if let Some(frame) = &self.request_bindings {
            bindings.extend(
                frame
                    .inputs
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor.as_ref())),
            );
        }
        drop(prepare_span);

        let uses_decode_pool = self.uses_decode_pool;
        // Inc-1b PR-2: decide decode-inline routing before borrowing `cpu_kv`
        // mutably (the decision reads `self.session`/`self.decode_inline`).
        let target = self.decode_program(token_ids);
        let route_inline = target == nxrt_session::ProgramTarget::DecodeInline;
        let scoped_inputs = (self.has_request_static_inputs()
            || matches!(purpose, NativeCpuForwardPurpose::HistoricalReplay(_)))
        .then(|| scoped_native_host_inputs(&bindings))
        .transpose()?;
        let state = self
            .cpu_kv
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("decode_cpu_inplace requires CPU KV state"))?;
        let execution = crate::execution_metrics::ForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(sequence_rows),
            crate::execution_metrics::SequenceLength(total_len),
            crate::execution_metrics::ForwardRows(1),
        );
        let run_result: anyhow::Result<_> = {
            let _run_span = nxrt_tracer::prof_span!("native.session_run");
            if let NativeCpuForwardPurpose::HistoricalReplay(ticket) = purpose {
                let inputs = scoped_inputs.as_ref().context(
                    "historical in-place Native decode needs its complete borrowed Host inputs",
                )?;
                anyhow::ensure!(
                    !route_inline,
                    "private historical arena does not yet cover the decode-inline sibling family; preserve the original target rather than execute another storage owner"
                );
                self.session
                    .run_in_temporary_host_arena_with_device_bindings(
                        ticket,
                        inputs,
                        &mut state.bindings,
                    )
                    .map_err(anyhow::Error::from)
            } else {
                use nxrt_session::RegionInputs;
                let inputs = match &scoped_inputs {
                    Some(inputs) => RegionInputs::ScopedHost(inputs),
                    None => RegionInputs::Tensors(&bindings),
                };
                let mut run = || -> anyhow::Result<_> {
                    Ok(self
                        .session
                        .bound_program(target)?
                        .run(inputs, &mut state.bindings)?)
                };
                if route_inline || (sequence_rows == 1 && !self.has_plugin_fused) {
                    nxrt_ep_cpu::with_decode_pool_scope(uses_decode_pool, run)
                } else {
                    run()
                }
            }
        };
        let outputs = match run_result {
            Ok(outputs) => outputs,
            Err(error) => {
                let diagnosis = diagnose_native_failure(&self.session, &error.to_string());
                return Err(error.context(format!(
                    "native in-place decoder forward pass failed{diagnosis}"
                )));
            }
        };
        execution.completed();
        // Validate the new logical length before committing, but wait to publish
        // it until output validation, hybrid state admission, and logits prep
        // all succeed so a failed step never leaves `cpu_kv` ahead of `self.past`.
        state.validate_logical_len(total_len)?;

        let fetch_span = nxrt_tracer::prof_span!("native.logits_fetch");
        if outputs.len() != self.session.outputs().len() {
            bail!(
                "native in-place decoder returned {} outputs, but the graph declares {}",
                outputs.len(),
                self.session.outputs().len()
            );
        }
        let mut logits = None;
        let mut hidden = std::collections::BTreeMap::new();
        let mut mtp_hidden_tensor: Option<Tensor> = None;
        let mut tap_features_tensor: Option<Tensor> = None;
        let has_unbound_past = !unbound_kv_inputs.is_empty();
        let mut next_past = if has_unbound_past {
            Some(PendingPastMap::new(
                self.semantic_payload_scope.as_ref(),
                unbound_kv_inputs.iter().map(|name| {
                    let input = self
                        .session
                        .inputs()
                        .iter()
                        .find(|input| &input.name == name)
                        .with_context(|| {
                            format!("Native present mapping refers to missing input '{name}'")
                        })?;
                    Ok((name.as_str(), input.shape.len(), true))
                }),
            )?)
        } else {
            None
        };
        for (metadata, tensor) in self.session.outputs().iter().zip(outputs) {
            let Some(tensor) = tensor else {
                // A `None` output is a suppressed present==past KV binding, which
                // is exactly what the in-place cache expects.
                if self
                    .cpu_kv
                    .as_ref()
                    .is_some_and(|state| state.contains_present(&metadata.name))
                {
                    continue;
                }
                bail!(
                    "native in-place decoder suppressed non-KV output '{}'",
                    metadata.name
                );
            };
            if metadata.name == self.logits {
                logits = Some(tensor);
            } else if metadata.name == super::super::verify_traces::MTP_HIDDEN_OUTPUT
                || metadata.name == super::super::verify_traces::HIDDEN_TAP_FEATURES_OUTPUT
            {
                if self.conditioning_outputs.contains(&metadata.name) {
                    hidden.insert(metadata.name.clone(), tensor.try_clone()?);
                }
                if metadata.name == super::super::verify_traces::MTP_HIDDEN_OUTPUT {
                    mtp_hidden_tensor = Some(tensor);
                } else {
                    tap_features_tensor = Some(tensor);
                }
            } else if self.conditioning_outputs.contains(&metadata.name) {
                hidden.insert(metadata.name.clone(), tensor);
            } else if let Some(past) = self.present_to_past.get(&metadata.name) {
                if self
                    .cpu_kv
                    .as_ref()
                    .is_some_and(|state| state.contains_present(&metadata.name))
                {
                    bail!(
                        "native in-place decoder unexpectedly materialized bound present output '{}'",
                        metadata.name
                    );
                }
                if let Some(binding) = self.state_bindings.get(past) {
                    binding.validate_shape(past, tensor.dtype, &tensor.shape, total_len)?;
                    if let Some(prior) = bindings
                        .iter()
                        .find(|(name, _)| *name == past)
                        .map(|(_, tensor)| *tensor)
                    {
                        binding.validate_transition(past, &prior.shape, &tensor.shape)?;
                    }
                }
                let rank = tensor.shape.len();
                if let Some(ref mut map) = next_past {
                    map.insert_owned(past, tensor, rank)?;
                }
            }
        }
        if let Some(ref map) = next_past {
            for past in &unbound_kv_inputs {
                if !map.contains_key(past) {
                    bail!("native in-place decoder omitted hybrid state output for '{past}'");
                }
            }
        }
        let (result, conditioning) =
            self.prepare_cpu_logits_and_hidden_with_selection(logits, hidden, selection, purpose)?;
        let auxiliary = ProposerRows::extract(
            mtp_hidden_tensor.as_ref(),
            tap_features_tensor.as_ref(),
            sequence_rows,
        )?;
        drop(fetch_span);
        drop(scoped_inputs);
        drop(bindings);
        if use_step_cache {
            self.reclaim_cpu_step_inputs(owned);
        } else {
            drop(owned);
        }

        let finished_past = match next_past {
            Some(map) => Some(map.finish()?),
            None => None,
        };
        // Commit `cpu_kv`, `self.past`, `last_conditioning`, and `current_len`
        // together after every fallible operation has succeeded.
        self.cpu_kv
            .as_mut()
            .expect("cpu_kv must remain present after decode_cpu_inplace")
            .set_logical_len(total_len)?;
        if let Some(past) = finished_past {
            self.past = past;
        }
        self.last_conditioning = conditioning;
        auxiliary.commit(self);
        self.current_len = total_len;
        Ok(result)
    }
}
