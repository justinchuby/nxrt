//! Native backend session ownership and generation entrypoints.

use super::*;

pub(super) struct NativePreparedSessionPrompt {
    pub(super) breaks_fork: bool,
    pub(super) prefix: crate::decode_loop::PreparedPrompt,
    pub(super) pending_prefix: Option<PendingNativePrefix>,
}

/// A turn may prepare one reusable boundary. Keep it private through
/// generation, including priority suspension. Dropping the turn discards
/// the candidate without changing cache visibility or queuing disk I/O.
pub(super) enum PendingNativePrefix {
    Recurrent(Vec<TokenId>, Arc<NativePrefixSnapshot>),
    Tiered(Box<StagedPrefixBlock>),
}

pub(super) struct StagedPrefixBlock {
    store: Arc<nxrt_kv::TieredPrefixStore>,
    hash: nxrt_kv::PrefixBlockHash,
    block: nxrt_kv::TieredPrefixBlock,
    // The store's RAM and pending-write budgets take over at publication.
    _lease: nxrt_memory_governor::MemoryLease,
}

impl PendingNativePrefix {
    pub(super) fn publish(self, engine: &mut Engine) {
        match self {
            Self::Recurrent(key, snapshot) => {
                match engine
                    .prefix_cache
                    .insert(engine.governor.memory(), &key, snapshot)
                {
                    Ok(()) => engine.native_recurrent_prefix_stats.stores += 1,
                    Err(error) => {
                        tracing::warn!(%error, "skipping optional recurrent checkpoint publication")
                    }
                }
            }
            Self::Tiered(entry) => {
                tracing::info!(
                    boundary_tokens = entry.block.token_len,
                    block_bytes = entry.block.total_bytes(),
                    has_recurrent_sidecar = entry.block.recurrent_sidecar.is_some(),
                    "publishing committed tiered RAM+SSD prefix checkpoint"
                );
                entry.store.put(entry.hash, entry.block);
            }
        }
    }
}

impl Engine {
    pub(super) fn publish_connector(&mut self, id: SessionId) {
        if !self.connector.is_active()
            || !self.prefix_reuse_permitted()
            || self.native_active_session != Some(id)
        {
            return;
        }
        if let (Some(state), Some(native), Some(model)) = (
            self.native_sessions.get(&id),
            self.native_session.as_mut(),
            self.kv_model.as_ref(),
        ) && native.connector_available()
        {
            self.connector.store_prefix_with(
                crate::connector_bridge::ConnectorSession {
                    id,
                    scope: state.prefix_scope,
                },
                &state.tokens,
                native.current_len(),
                |start, n| native.connector_chunk(model, start, n),
            );
        }
    }

    /// Override the native turn's staged-output bound for a dependent-crate
    /// regression test. The `test-output-staging` feature is never enabled by
    /// production feature sets.
    #[cfg(feature = "test-output-staging")]
    #[doc(hidden)]
    pub fn set_native_output_staging_limit_for_test(&mut self, limit: Option<usize>) {
        TEST_NATIVE_OUTPUT_STAGE_LIMIT.with(|stage_limit| stage_limit.set(limit));
    }

    /// Retain the actual closed physical owner before a cold rollback guard
    /// could detach it. Immutable retained capsules share their original lease.
    pub(crate) fn retain_active_native_owner(&mut self) -> anyhow::Result<()> {
        let Some(previous) = self.native_active_session else {
            return Ok(());
        };
        let identity = self.native_turn_identity(previous)?;
        let native = self
            .native_session
            .as_mut()
            .context("Native owner retention requires its physical decoder; reload the model")?;
        native.ensure_logical_state(identity)?;
        let logical = self
            .native_sessions
            .get_mut(&previous)
            .context("previous Native owner is missing; reset or reload the decoder")?;
        if let Some(retained) = &logical.retained_execution {
            retained.ensure_origin(native.physical_output_origin())?;
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())?;
            return Ok(());
        }
        let version = NativeSessionVersion::capture(self.session_fork_origin, previous, logical);
        if let Some(shared) =
            self.native_active_cut
                .get(version, native, self.native_proposer.as_ref())?
        {
            logical.retained_execution = Some(shared);
            return Ok(());
        }
        let purpose = crate::native_decode::NativeSnapshotPurpose::Retained;
        let bytes = native.snapshot_reservation_for(purpose)?;
        let required = native.has_semantic_node_state()?
            || super::native_proposer_state::NativeProposerState::requires_owner_retention(
                self.native_proposer.as_ref(),
            )?;
        #[cfg(test)]
        if let Some(hook) = TEST_NATIVE_OWNER_ADMISSION.with(|slot| slot.borrow_mut().take()) {
            hook(bytes)?;
        }
        // With a shared past, the first new allocation can be the snapshot
        // header itself. Apply the same admission policy to both grants.
        let capture = (|| -> anyhow::Result<_> {
            let lease = super::native_session_snapshot::reserve(self.governor.memory(), bytes)?;
            let snapshot = native.snapshot_past_with_purpose(purpose)?;
            Ok((snapshot, lease))
        })();
        let host_refused = |error: &anyhow::Error| {
            error.chain().any(|cause| {
                matches!(
                    cause.downcast_ref::<nxrt_memory_api::MemoryError>(),
                    Some(nxrt_memory_api::MemoryError::TierExhausted { tier, .. }) if *tier == nxrt_memory_api::Tier::Host.name()
                )
            })
        };
        let retained = match capture {
            Ok((snapshot, lease)) => {
                let proposer = super::native_proposer_state::NativeProposerState::capture(
                    self.native_proposer.as_ref(),
                )?;
                Some(super::model::NativeRetainedExecution::new(
                    snapshot,
                    proposer,
                    Some(lease),
                    native.physical_output_origin().clone(),
                ))
            }
            // Ordinary replay can reconstruct advisory KV. Never skip an
            // authoritative participant, a codec error or a failed allocation.
            Err(error) if !required && host_refused(&error) => None,
            Err(error) => return Err(error).context("admit dormant Native owner state before switching conversations; release Host headroom or close an inactive conversation"),
        };
        logical.retained_execution = retained;
        Ok(())
    }

    /// Resolve retained physical/logical prompt state once, shared by atomic
    /// and streaming generation. This performs no new-token sampling/publication.
    /// Install the destination after turn admission has retained the outgoing
    /// boundary. Do not retry retention here: workspace preparation may have
    /// already changed the physical request conditioning.
    pub(super) fn prepare_native_semantic_owner(
        &mut self,
        target: NativeSessionTarget,
        identity: crate::native_decode::NativeLogicalStateIdentity,
    ) -> anyhow::Result<Option<bool>> {
        if self.native_active_session == Some(target.id()) {
            return Ok(None);
        }
        if !self
            .native_session
            .as_ref()
            .context("Native owner transfer requires its decoder; reload the model")?
            .supports_past_snapshots()
        {
            return Ok(None);
        }
        let native = self
            .native_session
            .as_mut()
            .context("Native owner transfer requires its decoder; reload the model")?;
        let retained = self
            .native_sessions
            .get(&target.id())
            .context("destination Native owner is missing; create the session before switching")?
            .retained_execution
            .as_ref();
        let initial = if retained.is_none() {
            Some((
                native.capture_initial_node_states()?,
                super::native_proposer_state::NativeProposerState::initial(
                    self.native_proposer.as_ref(),
                )?,
            ))
        } else {
            None
        };
        if let Some((initial, proposer)) = &initial {
            native.validate_node_states(initial)?;
            proposer.validate(self.native_proposer.as_ref())?;
        }
        if let Some(retained) = retained {
            retained.ensure_origin(native.physical_output_origin())?;
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())?;
        }
        native.reset()?;
        native.bind_logical_state(identity)?;
        let reused = if let Some(retained) = retained {
            let reused = native.restore_retained_owner(retained.snapshot())?;
            retained.proposer().restore(self.native_proposer.as_ref())?;
            reused
        } else {
            let (initial, proposer) = initial
                .as_ref()
                .expect("complete initial participant admission precedes writes");
            native.restore_node_states(initial)?;
            proposer.restore(self.native_proposer.as_ref())?;
            false
        };
        self.native_active_session = Some(target.id());
        Ok(Some(reused))
    }

    /// A sidecar can represent the decoder's recurrent tensors. It cannot
    /// authorize sharing for a group or encode a private proposer boundary.
    pub(crate) fn reusable_tiered_prefix_store(
        &self,
    ) -> anyhow::Result<Option<Arc<nxrt_kv::TieredPrefixStore>>> {
        let Some(store) = &self.tiered_prefix_store else {
            return Ok(None);
        };
        if !self.prefix_reuse_permitted()
            || super::native_proposer_state::NativeProposerState::requires_owner_retention(
                self.native_proposer.as_ref(),
            )?
        {
            return Ok(None);
        }
        Ok(Some(Arc::clone(store)))
    }

    pub(super) fn prepare_native_session_prompt(
        &mut self,
        target: NativeSessionTarget,
        turn: &mut NativeDecoderTurnParticipant,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        control: Option<&crate::pipeline::GenerationControl>,
    ) -> anyhow::Result<NativePreparedSessionPrompt> {
        let identity = turn.identity;
        let retained_owner = self.prepare_native_semantic_owner(target, identity)?;
        self.establish_native_request_conditioning()?;
        let session_id = target.id();
        let cached_request = matches!(target, NativeSessionTarget::CachedRequest(_));
        let mut pending_prefix = None;
        let active_matches =
            retained_owner.unwrap_or(self.native_active_session == Some(session_id));
        let semantic_prefix_len = options
            .semantic_prefix_len
            .filter(|&len| len > 0 && len < prompt_tokens.len());
        if !active_matches {
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            if retained_owner.is_none() {
                native.reset()?;
                native.bind_logical_state(identity)?;
            }
            self.native_active_session = Some(session_id);
        } else {
            self.native_session
                .as_ref()
                .context("native decoder session is unavailable")?
                .ensure_logical_state(identity)?;
        }

        // Prefer the live cut only when every state can resume there. The
        // last prompt row must run to supply logits. In particular, an edit
        // behind a recurrent cursor needs a complete boundary or a replay.
        let prefix_reuse_permitted = self.prefix_reuse_permitted();
        let native = self
            .native_session
            .as_mut()
            .context("Native prefix selection requires the loaded decoder")?;
        let state = self
            .native_sessions
            .get(&session_id)
            .with_context(|| format!("session {session_id} not found"))?;
        let scope = state.prefix_scope;
        let mut resume_from =
            if active_matches && !options.cold_start && (!cached_request || prefix_reuse_permitted)
            {
                common_prefix_len(&state.tokens, prompt_tokens)
                    .min(native.current_len())
                    .min(prompt_tokens.len().saturating_sub(1))
            } else {
                0
            };
        if native.has_recurrent_state() && resume_from < native.current_len() {
            resume_from = 0;
        }

        // Only the inherited decoder cut can establish ancestry. A later
        // cache hit under equal tokens cannot recover lost promotion rights.
        // The common-prefix scan covered the physical rows. Check the pending
        // logical suffix as well, even when it is not materialized yet.
        let breaks_fork = state.fork_point.as_ref().is_some_and(|point| {
            let pending = point.materialized..point.position.get();
            !active_matches
                || options.cold_start
                || resume_from < point.materialized
                || native.conditioning_identity() != point.conditioning
                || prompt_tokens.get(pending.clone()) != state.tokens.as_slice().get(pending)
        });

        // A cache key proves input equivalence, never descent from the
        // parent's committed version. Keep extending the inherited state
        // while this branch can still be promoted. An edit that already
        // breaks ancestry can reuse a matching checkpoint normally.
        let preserve_inherited_state = state.fork_point.is_some() && !breaks_fork;

        let mut prepared_boundary = false;
        let mut evaluated_semantic_prefix = None;
        let mut semantic_key = None;
        if let Some(boundary) = semantic_prefix_len
            && resume_from < boundary
            && !options.cold_start
            && prefix_reuse_permitted
            && native.has_recurrent_state()
            && native.supports_past_snapshots()
            // Token and conditioning identity cannot prove hidden kernel
            // progression or a proposer's private state at this cut.
            && !native.has_semantic_node_state()?
            && !super::native_proposer_state::NativeProposerState::requires_owner_retention(
                self.native_proposer.as_ref(),
            )?
        {
            let key = native_semantic_prefix_key(native, scope, &prompt_tokens[..boundary]);
            self.native_recurrent_prefix_stats.lookups += 1;
            let mut saved = 0;
            if let Some((matched, snapshot)) = self.prefix_cache.lookup(&key) {
                // The key begins with framed scope, artifact and conditioning IDs.
                // A partial match must cover that header and exactly one
                // complete checkpoint, never a slice of recurrent state.
                let restored = snapshot.snapshot.len();
                anyhow::ensure!(
                    (1..=boundary).contains(&restored)
                        && matched == key.len() - boundary + restored
                        && snapshot.loaded_identity == native.state_identity
                        && snapshot.snapshot.conditioning_identity()
                            == native.conditioning_identity(),
                    "Native semantic prefix snapshot differs in length, loaded artifact or conditioning source; discard the cache before retrying"
                );
                saved = restored;
                // A longer cut replaces the current map, even when the
                // logical request only appends. Never rewind to a shorter hit.
                if !preserve_inherited_state
                    && restored > resume_from
                    && turn.admit_prefix_restore(self)?
                {
                    let native = self
                        .native_session
                        .as_mut()
                        .context("Native prefix restore lost the decoder, reload the model")?;
                    native.restore_affine_host_snapshot(&snapshot.snapshot, &snapshot.origin)
                        .context("restore an already funded Native semantic prefix; discard the cache if its origin or state is invalid")?;
                    self.native_recurrent_prefix_stats.hits += 1;
                    self.native_recurrent_prefix_stats.restored_tokens += restored as u64;
                    resume_from = restored;
                    prepared_boundary = true;
                }
            }
            if saved < boundary {
                semantic_key = Some((boundary, key));
            }
        }

        if let Some((boundary, key)) = semantic_key {
            let native = self
                .native_session
                .as_mut()
                .context("Native semantic prefill lost the decoder, reload the model")?;
            if let Some(control) = control {
                control.report_prompt_progress(crate::pipeline::PromptProgress {
                    total: prompt_tokens.len(),
                    cache: resume_from,
                    processed: resume_from,
                    elapsed: std::time::Duration::ZERO,
                })?;
            }
            let preparation_started = std::time::Instant::now();
            {
                // An active owner's old suffix can still be installed on a
                // miss. Never append a replacement prefix to those rows.
                if resume_from == 0 && native.current_len() > 0 {
                    native.reset()?;
                    native.bind_logical_state(identity)?;
                }
                let progress_scope =
                    control.map(|control| crate::decode_loop::PrefillProgressScope {
                        total: prompt_tokens.len(),
                        cache: resume_from,
                        base_processed: resume_from,
                        base_elapsed: std::time::Duration::ZERO,
                        started: preparation_started,
                        control: control.clone(),
                    });
                native.with_prefill_progress(progress_scope, |native| {
                    native.prefill_prefix(&prompt_tokens[resume_from..boundary])
                })?;
                // The prefill succeeded even if a cache export is refused.
                evaluated_semantic_prefix = Some(crate::decode_loop::PreparedPrompt::Evaluated {
                    tokens: boundary,
                    cached: resume_from,
                    elapsed: preparation_started.elapsed(),
                });
                resume_from = boundary;
                prepared_boundary = true;
            }
            let capture = NativePrefixSnapshot::capture(native, self.governor.memory(), &key);
            match capture {
                Ok(snapshot) => {
                    pending_prefix = Some(PendingNativePrefix::Recurrent(key, Arc::new(snapshot)))
                }
                Err(error) => {
                    tracing::debug!(error = %error, "skipping optional recurrent prefix capture after prefill")
                }
            }
        }

        self.connector.reset_stats();
        if !preserve_inherited_state
            && resume_from == 0
            && prefix_reuse_permitted
            && !options.cold_start
            && self.connector.is_active()
            && let (Some(native), Some(model)) =
                (self.native_session.as_mut(), self.kv_model.as_ref())
            && native.connector_available()
        {
            // The last prompt row must run to compute the first logits.
            let fetch = self.connector.fetch_extension(
                crate::connector_bridge::ConnectorSession {
                    id: session_id,
                    scope,
                },
                prompt_tokens,
                0,
                prompt_tokens.len() - 1,
                nxrt_kv::Device::Cpu,
            );
            resume_from = native.restore_connector(model, fetch)?;
        }

        if !options.cold_start
            && !prepared_boundary
            && let Some(store) = self.reusable_tiered_prefix_store()?
            && prompt_tokens.len() > store.block_tokens()
            && self
                .native_session
                .as_mut()
                .is_some_and(|n| n.supports_tiered_prefix_blocks())
        {
            let (chain, sidecar_sig) = {
                let native = self
                    .native_session
                    .as_ref()
                    .context("native decoder session is unavailable")?;
                native.tiered_prefix_block_chain(
                    &self.tiered_prefix_model_hint,
                    scope,
                    prompt_tokens,
                    store.block_tokens(),
                )
            };
            // A protected fork can still publish a new cut derived from
            // its own execution. Avoid fetching an unusable SSD block.
            if !preserve_inherited_state
                && let Some((matched, block, tier)) =
                    store.find_longest_prefix(&chain, resume_from, sidecar_sig.as_deref())
            {
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                let append_undo = match &mut turn.baseline {
                    NativeTurnBaseline::PreservedPrefix { host_past, .. } => host_past.as_mut(),
                    _ => None,
                };
                match native.import_tiered_prefix_block(&block, append_undo) {
                    Ok(()) => {
                        native.bind_logical_state(identity)?;
                        resume_from = matched;
                        store.record_restored_tokens(matched);
                        tracing::info!(
                            matched_tokens = matched,
                            prompt_tokens = prompt_tokens.len(),
                            ?tier,
                            "restored tiered RAM/SSD prefix checkpoint"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            matched_tokens = matched,
                            error = %err,
                            "tiered prefix block import failed; falling back to prefill"
                        );
                    }
                }
            }
            if let Some(&(deepest_boundary, deepest_hash)) = chain.last()
                && deepest_boundary > resume_from
                && deepest_boundary < prompt_tokens.len()
            {
                let capture_started = std::time::Instant::now();
                {
                    let native = self
                        .native_session
                        .as_mut()
                        .context("native decoder session is unavailable")?;
                    // Align physical cursor strictly to `resume_from` before
                    // appending so edited dense-KV prompts never preserve stale
                    // rows beyond `resume_from`.
                    if resume_from == 0 && native.current_len() > 0 {
                        native.reset()?;
                        native.bind_logical_state(identity)?;
                    } else if resume_from < native.current_len() {
                        native.rewind(resume_from)?;
                    }
                    let progress_scope =
                        control.map(|control| crate::decode_loop::PrefillProgressScope {
                            total: prompt_tokens.len(),
                            cache: resume_from,
                            base_processed: resume_from,
                            base_elapsed: std::time::Duration::ZERO,
                            started: capture_started,
                            control: control.clone(),
                        });
                    // Propagate real prefill errors so turn rollback stays authoritative.
                    native.with_prefill_progress(progress_scope, |native| {
                        native.prefill_prefix(&prompt_tokens[resume_from..deepest_boundary])
                    })?;
                }
                // Prefill succeeded: advance `resume_from` unconditionally even
                // if exporting the advisory checkpoint subsequently fails.
                evaluated_semantic_prefix = Some(crate::decode_loop::PreparedPrompt::Evaluated {
                    tokens: deepest_boundary,
                    cached: resume_from,
                    elapsed: capture_started.elapsed(),
                });
                resume_from = deepest_boundary;
                let staged = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?
                    .export_tiered_prefix_block(sidecar_sig.as_deref())
                    .and_then(|block| {
                        let lease = nxrt_memory_governor::MemoryGovernor::reserve(
                            self.governor.memory(),
                            nxrt_memory_api::Tier::Host,
                            block.total_bytes(),
                            Holder::RecurrentPrefixSnapshot.role(),
                            Holder::RecurrentPrefixSnapshot.id(),
                        )
                        .context("reserve Host bytes for a provisional tiered checkpoint")?;
                        Ok(StagedPrefixBlock {
                            store,
                            hash: deepest_hash,
                            block,
                            _lease: lease,
                        })
                    });
                match staged {
                    Ok(entry) => {
                        pending_prefix = Some(PendingNativePrefix::Tiered(Box::new(entry)))
                    }
                    Err(err) => tracing::warn!(
                        boundary_tokens = deepest_boundary,
                        error = %err,
                        "tiered prefix staging failed after prefill, continuing without caching"
                    ),
                }
            }
        }

        Ok(NativePreparedSessionPrompt {
            breaks_fork,
            prefix: evaluated_semantic_prefix.unwrap_or(
                crate::decode_loop::PreparedPrompt::Reused {
                    tokens: resume_from,
                },
            ),
            pending_prefix,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_native_in_session_with_callbacks(
        &mut self,
        target: NativeSessionTarget,
        priority: Priority,
        mut request: GenerateRequest,
        custom_sampler: Option<Box<dyn Sampler>>,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            !self.uses_configured_cuda_gguf()
                || (matches!(
                    request.options.speculative_mode,
                    None | Some(SpeculativeMode::None)
                ) && request.options.num_speculative_tokens.is_none()),
            "explicit Native CUDA bare GGUF does not support speculative request modes or widths; remove those options or prepare the source on Native CPU"
        );
        let bindings = self.prepare_native_adapter_bindings(&mut request.options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_in_session_with_callbacks_with_bound_adapters(
                target,
                priority,
                request,
                custom_sampler,
                tool_call_policy,
                control,
                admission_callback,
                callback,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_native_in_session_with_callbacks_with_bound_adapters(
        &mut self,
        target: NativeSessionTarget,
        priority: Priority,
        request: GenerateRequest,
        custom_sampler: Option<Box<dyn Sampler>>,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        mut admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.discard_committed_output_publications();
        let session_id = target.id();
        let disposable = matches!(target, NativeSessionTarget::DisposableResident(_));
        request.options.validate()?;
        anyhow::ensure!(
            self.retained_amd_context_limit().is_none()
                || (matches!(
                    request.options.speculative_mode,
                    None | Some(SpeculativeMode::None)
                ) && request.options.num_speculative_tokens.is_none()),
            "retained AMD buffered generation does not admit speculative requests; remove the mode and width"
        );
        let mut options = request.options;
        if custom_sampler.is_some() {
            // Foreign callbacks can have side effects. Proposals and rejected
            // tokens must never consume a draw or advance caller-owned state.
            anyhow::ensure!(
                matches!(options.speculative_mode, None | Some(SpeculativeMode::None))
                    && options.num_speculative_tokens.is_none(),
                "a custom sampler selects one token per committed step; remove the explicit speculation mode and width to use it"
            );
            options.speculative_mode = Some(SpeculativeMode::None);
        }
        self.resolve_native_speculation_options(&mut options);
        reject_native_request_speculation(&options)?;
        self.apply_eos_defaults(&mut options)?;
        let supplied = self.tokenize_owned_prompt(request.prompt)?;
        let previous_len = match target {
            NativeSessionTarget::Conversation(id) => self
                .native_sessions
                .get(&id)
                .with_context(|| format!("session {id} not found"))?
                .tokens
                .len(),
            _ => 0,
        };
        let prompt_len = sessions::session_prompt_len(
            previous_len,
            supplied.len(),
            options.session_prompt_mode,
        )?;
        if prompt_len == 0 {
            anyhow::bail!("prompt must contain at least one token");
        }
        options.max_context = self.max_context_for_request(&options);
        self.apply_generation_context_limit(prompt_len, &mut options)?;
        let chain = self
            .build_governed_processor_chain(
                &mut options,
                custom_sampler.is_some(),
                crate::text_execution::TextExecutionDemand::IfProjected,
                &tool_call_policy,
            )?
            .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        // Keep the committed logical length unchanged through cancellation
        // and all fallible output preparation, even on the exclusive path.
        let append = if previous_len == 0 || options.session_prompt_mode == SessionPromptMode::Full
        {
            None
        } else {
            let state = self.native_sessions.get_mut(&session_id).context(
                "Native session disappeared before prompt preparation, reopen the conversation",
            )?;
            Some(crate::generation_payload::history::HistoryPrompt::stage(
                &mut state.tokens,
                chain.allocation_scope(),
                &supplied,
                options.max_context,
            )?)
        };
        let prompt = match &append {
            Some(history) => crate::pipeline::DecoderPrompt::History(history),
            None => crate::pipeline::DecoderPrompt::Slice(&supplied),
        };
        let prompt_tokens = prompt.tokens();
        let mut tool_observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;
        let speculation = tool_observer
            .is_none()
            .then(|| native_speculation_plan(&options, &chain))
            .flatten()
            .filter(|_| {
                options.selects_greedily()
                    || self.native_session.as_mut().is_some_and(|native| {
                        native.has_verify_trajectories()
                            && native.batch_verification_is_admitted().unwrap_or(false)
                    })
            });
        let resident_dispatch = self
            .native_session
            .as_ref()
            .is_some_and(|native| native.has_resident_plan());
        anyhow::ensure!(
            !resident_dispatch
                || (speculation.is_none()
                    && options.semantic_prefix_len.is_none()
                    && (disposable || !options.cold_start)),
            "trusted Device decoder does not support speculation, cold starts or semantic prefix snapshots; remove those request options"
        );
        let block_runtime = speculation
            .as_ref()
            .map(|_| {
                self.workflow.iteration_runtime(
                    nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
                )
            })
            .transpose()?;
        let identity = if disposable {
            anyhow::ensure!(
                self.native_session
                    .as_ref()
                    .is_some_and(|native| native.supports_explicit_fixed_resident_turns()),
                "buffered stateless generation requires fixed resident state geometry; use a buffered named session for growing Device state"
            );
            anyhow::ensure!(
                matches!(options.speculative_mode, None | Some(SpeculativeMode::None))
                    && options.num_speculative_tokens.is_none(),
                "buffered stateless Device generation does not support speculative requests; remove the speculation mode and width"
            );
            self.native_turn_identity(session_id)?
        } else {
            self.ensure_native_session_dispatchable(session_id)?
        };
        // Proposer admission is read-only with respect to committed session/KV state.
        // Complete it before admitting any participant that can reset that state.
        let prepared_speculation = match speculation.as_ref().map(|plan| (plan.kind, plan.width)) {
            Some((
                kind @ (NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_)),
                width,
            )) => Some(self.prepare_native_ngram_execution(
                kind,
                width,
                identity,
                prompt_tokens,
                chain.allocation_scope().clone(),
            )?),
            Some((NativeSpeculationKind::GgufMtp, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .mtp()
                    .context("named GGUF MTP request has no loaded MTP sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_mtp(runner, width))
            }
            Some((NativeSpeculationKind::DFlash2, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .dflash2()
                    .context("named DFlash2 request has no loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dflash2(runner, width))
            }
            Some((NativeSpeculationKind::Dmtp, width)) => {
                let pool = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                let mtp = pool.mtp().context("named DMTP request missing loaded MTP sidecar in proposer pool")?;
                let df = pool.dflash2().context("named DMTP request missing loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dmtp(mtp, df, width))
            }
            Some((NativeSpeculationKind::GgufEagle3, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .eagle3()
                    .context("named GGUF EAGLE-3 request has no loaded EAGLE-3 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_eagle3(runner, width))
            }
            Some((NativeSpeculationKind::Eagle,width))=>Some(crate::native_speculative::NativeSpeculativeExecution::eagle(self.native_proposer.as_ref().and_then(NativeProposerModel::as_eagle).context("Native EAGLE request has no independently loaded actual head; configure its EAGLE graph and hidden ports before requesting speculation")?.clone(),width)),
            Some((NativeSpeculationKind::Draft, width)) => Some(crate::native_speculative::NativeSpeculativeExecution::draft(
                self.native_proposer.as_ref().and_then(NativeProposerModel::as_draft).context("Native Draft request has no independently loaded draft_model; configure its actual decoder package before requesting Draft speculation")?.clone(), width,
            )),
            Some((NativeSpeculationKind::Mtp, width)) => Some(self.native_proposer.as_ref().and_then(NativeProposerModel::as_mtp)
                .context("named Native MTP request has no loaded head; enable the package's declared proposer")?
                .native_execution(width)?),
            _ => None,
        };
        if let Some(explicit_mode) = options.speculative_mode.as_ref() {
            let trunk_supports_mtp = self.trunk_supports_gguf_mtp();
            let trunk_supports_dflash2 = self.trunk_supports_dflash2();
            self.proposer_pool
                .lock()
                .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                .validate_mode(explicit_mode, trunk_supports_mtp, trunk_supports_dflash2)?;
        }
        let next_version = (!disposable)
            .then(|| self.next_native_commit_version(session_id))
            .transpose()?;
        let budget_cap =
            self.admit_native_generation(session_id, prompt_tokens.len(), &mut options, priority)?;
        let mut staged_output =
            CommitOnlyTokenStager::new(native_output_stage_limit(options.max_new_tokens));
        let force_fresh_prefill = matches!(
            speculation.as_ref().map(|p| p.kind),
            Some(
                NativeSpeculationKind::GgufMtp
                    | NativeSpeculationKind::DFlash2
                    | NativeSpeculationKind::Dmtp
                    | NativeSpeculationKind::GgufEagle3
            )
        );
        let admit_needs_reset = !disposable
            && (options.cold_start
                || (force_fresh_prefill && matches!(target, NativeSessionTarget::Conversation(_))));
        let admitted_turn = if admit_needs_reset {
            NativeDecoderTurnParticipant::admit_reset(self, target, prompt_tokens)
        } else {
            NativeDecoderTurnParticipant::admit(self, target, prompt_tokens)
        };
        let mut turn = match admitted_turn {
            Ok(turn) => turn,
            Err(error) => {
                self.scheduler.complete(session_id);
                return Err(error);
            }
        };

        if !disposable {
            self.last_speculative_stats = SpeculativeStats::default();
        }
        let workspace = if resident_dispatch {
            Ok(())
        } else {
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            native.prepare_request_conditioning().and_then(|()| {
                native
                    .prepare_generation_workspace_preserving_state(prompt_tokens)
                    .map(crate::native_decode::accept_eager_workspace_preparation)
            })
        };
        if let Err(error) = workspace {
            self.scheduler.complete(session_id);
            return match turn.abort(self, crate::pipeline::TurnAbortReason::ExecutionFailure) {
                Ok(_) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic native decoder turn failed during workspace preparation and its \
                     baseline restoration also failed: {rollback:#}"
                ))),
            };
        }
        if let Some(callback) = admission_callback.as_mut() {
            callback();
        }

        let mut pending_prefix = None;
        let mut breaks_fork = false;
        let result = (|| -> anyhow::Result<NativeBufferedExecution> {
            if !disposable {
                self.connector.reset_stats();
            }
            let mut prepared = if force_fresh_prefill {
                self.prepare_native_semantic_owner(target, identity)?;
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                native.prepare_request_conditioning()?;
                native.reset()?;
                native.bind_logical_state(identity)?;
                self.native_active_session = Some(session_id);
                NativePreparedSessionPrompt {
                    breaks_fork: true,
                    prefix: crate::decode_loop::PreparedPrompt::Reused { tokens: 0 },
                    pending_prefix: None,
                }
            } else if let NativeTurnBaseline::Resident { candidate, .. } = &turn.baseline {
                NativePreparedSessionPrompt {
                    breaks_fork: false,
                    prefix: crate::decode_loop::PreparedPrompt::Exact {
                        tokens: candidate.position(),
                    },
                    pending_prefix: None,
                }
            } else {
                self.prepare_native_session_prompt(
                    target,
                    &mut turn,
                    prompt_tokens,
                    &options,
                    control,
                )?
            };
            if matches!(target, NativeSessionTarget::Conversation(_)) && speculation.is_none() {
                turn.retain_exact_cpu_baseline(self, prompt_tokens, &mut prepared.prefix)?;
            }
            breaks_fork = prepared.breaks_fork;
            pending_prefix = prepared.pending_prefix;

            let mut result = {
                let mut stage_token = |token| {
                    if let Some(control) = control {
                        control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
                    }
                    staged_output.stage(token)
                };
                // Borrowed before the mutable native-session borrow below.
                let tokenizer = self
                    .tokenizer
                    .as_ref()
                    .context("this package declares no tokenizer, so it cannot decode text")?;
                let runtime = &*self.workflow;
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;

                if let Some(plan) = speculation {
                    let driver = match plan.kind {
                        NativeSpeculationKind::NgramSimple(config) => {
                            crate::native_speculative::NativeSpeculativeDriver::new_ngram_simple(
                                native, config, plan.width,
                            )
                        }
                        NativeSpeculationKind::PromptLookup { ngram, max_tokens } => {
                            crate::native_speculative::NativeSpeculativeDriver::new_prompt_lookup(
                                native, ngram, max_tokens, plan.width,
                            )?
                        }
                        NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_) => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation
                                    .context("Native n-gram plan lost its prepared proposer")?,
                            )
                        }
                        NativeSpeculationKind::GgufMtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native GGUF MTP named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::DFlash2 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native DFlash2 named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Dmtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native DMTP named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::GgufEagle3 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native GGUF EAGLE-3 named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Eagle => crate::native_speculative::NativeSpeculativeDriver::from_execution(native,prepared_speculation.context("Native EAGLE named request lost its pre-admitted actual proposer")?),
                        NativeSpeculationKind::Draft => crate::native_speculative::NativeSpeculativeDriver::from_execution(
                            native,
                            prepared_speculation.context("named Native Draft request lost its pre-admitted actual proposer")?,
                        ),
                        NativeSpeculationKind::Mtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "named Native MTP plan lost its pre-admitted proposer",
                                )?,
                            )
                        }
                    };
                    let out = driver
                        .generate_prepared(
                            prompt,
                            prepared.prefix,
                            &options,
                            &chain,
                            tokenizer,
                            block_runtime
                                .as_ref()
                                .context(
                                    "named speculative request lost its authored block runtime",
                                )?
                                .clone(),
                            &self.workflow,
                            &turn.output_authority,
                            &mut self.last_speculative_stats,
                            control,
                            Some(&mut stage_token),
                        )
                        .map(|prepared| NativeBufferedExecution::Speculative(Box::new(prepared)))?;
                    if let Ok(mut pool) = self.proposer_pool.lock() {
                        let strategy = match plan.kind {
                            NativeSpeculationKind::GgufMtp => "mtp",
                            NativeSpeculationKind::DFlash2 => "dflash2",
                            NativeSpeculationKind::Dmtp => "dmtp",
                            NativeSpeculationKind::GgufEagle3 => "eagle3",
                            NativeSpeculationKind::NgramSimple(_) => "ngram-simple",
                            NativeSpeculationKind::PromptLookup { .. } => "prompt-lookup",
                            NativeSpeculationKind::NgramMap(cfg) => cfg.kind().as_str(),
                            NativeSpeculationKind::NgramMod(_) => "ngram-mod",
                            NativeSpeculationKind::Draft => "draft-simple",
                            NativeSpeculationKind::Eagle => "eagle3",
                            NativeSpeculationKind::Mtp => "draft-mtp",
                        };
                        pool.record_request(
                            strategy,
                            self.last_speculative_stats.verification_steps,
                            self.last_speculative_stats.proposed_tokens,
                            self.last_speculative_stats.accepted_tokens,
                        );
                    }
                    out
                } else {
                    native
                        .generate_incremental_with_callback_and_staged_observer(
                            prompt,
                            prepared.prefix,
                            &options,
                            &chain,
                            custom_sampler,
                            tokenizer,
                            runtime,
                            control,
                            tool_observer.as_mut(),
                            Some(&mut stage_token),
                            match &mut turn.baseline {
                                NativeTurnBaseline::Resident { candidate, .. } => Some(candidate),
                                _ => None,
                            },
                        )
                        .map(|result| NativeBufferedExecution::Direct(Box::new(result)))?
                }
            };
            result.budget_cap = budget_cap;
            Ok(result)
        })();
        let result = result.and_then(|result| {
            staged_output.prepare_channels(&result)?;
            if let Some(control) = control {
                control.require_commit()?;
            }
            let history = if disposable {
                crate::TokenIds::default()
            } else if let Some(history) = append {
                let state = self.native_sessions.get_mut(&session_id).context(
                    "Native append lost its session before publication, reopen the conversation",
                )?;
                history.finish(
                    &mut state.tokens,
                    chain.allocation_scope(),
                    &result.token_ids,
                )?
            } else {
                self.admit_native_token_history(
                    chain.allocation_scope().clone(),
                    &supplied,
                    &result.token_ids,
                )?
            };
            result.prepare_history(history)
        });
        super::turn_lifecycle::resolve_turn(
            "native decoder",
            self,
            turn,
            control,
            result,
            |engine, turn, prepared| {
                let retained_position = turn.retained_commit_position();
                let committed = turn.commit()?;
                if disposable {
                    let (result, _, _) = prepared.complete(committed)?;
                    return Ok((result, ()));
                }
                if resident_dispatch {
                    engine.native_active_session = Some(session_id);
                }
                if let Some(position) = retained_position {
                    engine
                        .native_session
                        .as_mut()
                        .expect("exclusive retained turn retains its decoder")
                        .current_len = position;
                }
                engine
                    .native_sessions
                    .get_mut(&session_id)
                    .expect("exclusive Native commit retains its logical owner")
                    .commit_turn(
                        next_version.expect("non-disposable turn admitted its version"),
                        breaks_fork,
                    );
                let (result, history, map) = prepared.complete(committed)?;
                // Staging validation and cancellation must finish before any
                // durable history or retention policy changes. The exclusive
                // engine borrow keeps this admitted session present until here.
                let last_access = engine.touch_native_session();
                let state = engine
                    .native_sessions
                    .get_mut(&session_id)
                    .expect("admitted native session remains until turn resolution");
                state.tokens = history;
                state.retained_execution = None;
                if let Some(map) = map {
                    state.ngram_checkpoint = Some(map);
                }
                state.last_access = last_access;
                if let Some(prefix) = pending_prefix.take() {
                    prefix.publish(engine);
                }
                Ok((result, ()))
            },
            |engine, result| {
                if disposable {
                    result.retained_cache_tokens = 0;
                    return Ok(());
                }
                engine.publish_connector(session_id);
                engine.evict_native_sessions(session_id);
                result.retained_cache_tokens = engine
                    .native_session
                    .as_ref()
                    .context("committed Native cache is absent")?
                    .current_len();
                Ok(())
            },
            |engine, turn, reason| turn.abort(engine, reason).map(|_| ()),
            |engine| {
                engine.scheduler.complete(session_id);
            },
            |(), _| staged_output.flush(callback),
        )
    }
}
