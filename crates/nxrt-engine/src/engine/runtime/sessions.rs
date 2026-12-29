//! Session lifecycle, prefix-cache management, and runtime introspection.

use super::*;

impl Engine {
    /// Record the current boundary without copying state or materializing KV.
    /// Capture this while the caller still owns the engine after generation,
    /// before releasing it to other work. The session may later be evicted.
    pub fn native_session_version(
        &self,
        session: SessionId,
    ) -> anyhow::Result<NativeSessionVersion> {
        anyhow::ensure!(
            self.holds_decode_core() && self.native_default_session != Some(session),
            "Versioned Native turns require a named decoder session. Open a conversation with create_session on a Native decoder"
        );
        let state = self.native_sessions.get(&session).with_context(|| format!(
            "Native session {session} was closed, evicted or never opened. Open a new conversation and provide its complete prompt"
        ))?;
        healthy_native_identity(session, state)?;
        Ok(NativeSessionVersion::capture(
            self.session_fork_origin,
            session,
            state,
        ))
    }

    /// Run a buffered turn only against the observed conversation. The version
    /// selects the owner. A [SessionVersionConflict] precedes tokenization,
    /// admission and model work, including for complete prompt replacements.
    ///
    /// Use [SessionPromptMode::Append] only for token IDs known to extend
    /// the exact committed history under the same rendering, special tokens
    /// and conditioning. Use [SessionPromptMode::Full] with the complete text
    /// or ID sequence after edits or when a boundary might change.
    pub fn generate_native_at_version(
        &mut self,
        expected: NativeSessionVersion,
        request: GenerateRequest,
        control: Option<crate::GenerationControl>,
    ) -> anyhow::Result<GenerateResult> {
        let session = expected.session_id();
        self.native_state_at_version(expected)?;
        Self::validate_native_prompt(&request)?;
        // This exclusive borrow spans validation, admission and publication.
        self.generate_in_session_with_tool_policy_callbacks(
            session,
            request,
            ToolCallPolicy::Disabled,
            control,
            None,
            None,
        )
    }

    /// Check the named owner before binding inputs, admission or delivery.
    /// A workflow keeps its declared input semantics. Native Append requires
    /// exact token IDs. Native tensor inputs must bind directly to the
    /// decoder and condition the entire history. A failed stream may have
    /// committed a prefix.
    pub fn serve_at_version(
        &mut self,
        expected: &SessionVersion,
        turn: crate::ServingRequest,
        callbacks: crate::ServingCallbacks<'_>,
    ) -> anyhow::Result<GenerateResult> {
        let session = turn.session_id.ok_or_else(|| SessionVersionConflict {
            session: expected.session_id(),
        })?;
        self.require_session_version(session, expected)?;
        if matches!(expected, SessionVersion::Native(_)) {
            Self::validate_native_prompt(&turn.request)?;
            anyhow::ensure!(
                matches!(turn.media, None | Some(crate::GenerationMedia::Tensors(_))),
                InvalidNativeSessionPrompt
            );
        }
        self.serve(turn, callbacks)
    }

    /// Serve a complete text or token prompt in a trusted host's reuse domain.
    /// The request has no persistent conversation. Only eligible committed
    /// checkpoints may reach another request in this scope.
    pub fn serve_in_scope(
        &mut self,
        scope: crate::PrefixCacheScope,
        mut turn: crate::ServingRequest,
        callbacks: crate::ServingCallbacks<'_>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            turn.session_id.is_none() && turn.media.is_none(),
            "serve_in_scope requires a standalone prompt without media. Use serve for a named session or a media request"
        );
        anyhow::ensure!(
            self.holds_decode_core() && self.external_kv_request.is_none(),
            "scoped prefix reuse requires an engine-owned Native decoder. Use serve for workflow or external KV execution"
        );
        self.require_nonresident_decoder("scoped standalone generation")?;
        // A registry's limit counts named sessions only. On an LRU engine
        // never let this transient owner displace a persistent conversation.
        if matches!(self.native_retention, NativeSessionRetention::Lru(_)) {
            self.check_native_session_capacity()?;
        }
        let id = self.create_native_session_state(Some(scope))?;
        struct RequestOwner<'a>(&'a mut Engine, SessionId);
        impl Drop for RequestOwner<'_> {
            fn drop(&mut self) {
                self.0.retire_invocation_owner(self.1);
            }
        }
        let owner = RequestOwner(self, id);
        turn.session_id = Some(id);
        turn.request.options.session_prompt_mode = SessionPromptMode::Full;
        let mut result = owner.0.serve(turn, callbacks)?;
        result.retained_cache_tokens = 0;
        Ok(result)
    }

    pub(in crate::engine) fn validate_native_prompt(
        request: &GenerateRequest,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            matches!(
                (&request.prompt, request.options.session_prompt_mode),
                (GeneratePrompt::TokenIds(_), _)
                    | (GeneratePrompt::Text(_), SessionPromptMode::Full)
            ),
            InvalidNativeSessionPrompt
        );
        Ok(())
    }

    // Raw named workflows share the interpreter namespace. A number
    // can already identify a live owner before this mint reaches it.
    pub(in crate::engine) fn fresh_workflow_session_id(&self) -> SessionId {
        loop {
            let id = self.workflow_session_ids.mint();
            if !self.workflow.session_name_bound(&id.to_string()) {
                return id;
            }
        }
    }

    /// Create a new generation session.
    pub fn create_session(&mut self) -> anyhow::Result<SessionId> {
        // A package whose components the interpreter invokes has no paged KV
        // sequence to open, but it does have sessions: its workflow may declare
        // `scope: session` state, and this is the id that state is keyed by.
        // Refusing here would have made "sessions" a property of which executor
        // runs the decode step, which is not what a caller is asking about.
        if !self.holds_decode_core() {
            // What a caller opening a session asks for is that the next turn
            // continue this one. A package that publishes a token stream is one
            // whose turns are a conversation, so a session over it that carries
            // nothing would silently restart every turn — a wrong answer that
            // reads like a forgetful model. Say so instead, and name what the
            // package has to declare. A package that publishes no tokens has no
            // conversation to lose, and its session is an ordinary handle.
            let workflow = self.workflow.workflow_spec();
            let publishes_tokens = workflow
                .outputs
                .values()
                .any(|output| output.role == nxrt_metadata::WorkflowOutputRole::Tokens);
            if publishes_tokens
                && !crate::pipeline::plan_carries_session_state(self.workflow.resolved_state_plan())
            {
                // A typed refusal, not a formatted string: what a front end has
                // to decide is whether the caller asked for something this
                // package cannot do, or whether the server failed. Matching on
                // prose would make that a guess, and it was being reported as a
                // 500 for a package that is simply stateless.
                return Err(PackageExecutionError::NoSessionState.into());
            }
            let id = self.fresh_workflow_session_id();
            self.workflow_sessions.insert(id, 0);
            return Ok(id);
        }
        self.open_native_session(None)
    }

    /// Give a host registry sole authority over named session lifetime.
    /// This one-way change retains the configured Native count limit but
    /// excludes the one private anonymous cache. Workflow sessions already
    /// require explicit close. The registry must retire every session it opens.
    pub fn require_explicit_session_close(&mut self) {
        if let NativeSessionRetention::Lru(maximum) = self.native_retention {
            self.native_retention = NativeSessionRetention::ExplicitClose(maximum);
        }
    }

    /// All non-evicting opens, including fork and restore, use the same
    /// capacity check under exclusive access before minting a destination.
    pub(in crate::engine) fn check_native_session_capacity(
        &self,
    ) -> Result<(), NativeSessionLimit> {
        let count = self.native_sessions.len();
        let (used, maximum) = match self.native_retention {
            NativeSessionRetention::Lru(maximum) => (count, maximum),
            NativeSessionRetention::ExplicitClose(maximum) => {
                let private = self
                    .native_default_session
                    .is_some_and(|id| self.native_sessions.contains_key(&id));
                (count - usize::from(private), maximum)
            }
        };
        if maximum != 0 && used >= maximum {
            return Err(NativeSessionLimit { maximum });
        }
        Ok(())
    }

    /// Reserve a fresh destination without evicting another conversation
    /// if the subsequent file read or placement change fails.
    pub fn create_native_session_for_restore(
        &mut self,
        scope: Option<crate::PrefixCacheScope>,
    ) -> anyhow::Result<SessionId> {
        anyhow::ensure!(
            self.holds_decode_core(),
            "Native restore requires a decoder worker. Use a workflow checkpoint for an interpreted workflow"
        );
        self.check_native_session_capacity()?;
        self.create_native_session_state(scope)
    }

    /// Observe the current named decoder revision after a private restore.
    pub fn observe_native_session_revision(
        &mut self,
        session: SessionId,
    ) -> anyhow::Result<crate::SessionRevision> {
        self.native_session_version(session)?;
        Ok(self
            .native_sessions
            .get_mut(&session)
            .expect("validated named session")
            .observed
            .observe())
    }

    /// Open a Native conversation whose reusable prefixes are confined to
    /// this host-assigned scope. Forks inherit it and reset preserves it.
    /// Existing model, state and connector reuse checks still apply.
    /// Ordinary sessions and anonymous requests cannot hit scoped entries.
    /// With tiered caching enabled, this also permits caching prefixes derived
    /// from matching frozen request inputs, including adapter factors. Use a
    /// private cache directory or disable disk storage for sensitive requests.
    /// The caller must authorize access to session IDs and explicit exports.
    pub fn create_native_session_in_scope(
        &mut self,
        scope: crate::PrefixCacheScope,
    ) -> anyhow::Result<SessionId> {
        anyhow::ensure!(
            self.holds_decode_core(),
            "Scoped prefix reuse requires a Native decoder. Use create_session for workflow state"
        );
        self.open_native_session(Some(scope))
    }

    fn open_native_session(
        &mut self,
        scope: Option<crate::PrefixCacheScope>,
    ) -> anyhow::Result<SessionId> {
        if matches!(
            self.native_retention,
            NativeSessionRetention::ExplicitClose(_)
        ) {
            self.check_native_session_capacity()?;
        }
        let id = self.create_native_session_state(scope)?;
        self.evict_native_sessions(id);
        Ok(id)
    }

    /// Read the current logical token coordinate for a persistent session.
    ///
    /// This counts prompt and generated tokens in the committed decode history
    /// or declared workflow conversation. A workflow without a declared prompt
    /// continuation reports its counted generated tokens, not an invocation
    /// revision. The coordinate neither saves state nor guarantees rewind support.
    pub fn session_position(&self, session_id: SessionId) -> anyhow::Result<SessionPosition> {
        session_state::position(self, session_id)
    }

    /// Rewind a persistent session by `tokens` logical tokens.
    ///
    /// This mutates only the named session. Cached prefixes remain valid because
    /// they own their page-table references independently of session ownership;
    /// pages that are no longer referenced by the session or a prefix cache entry
    /// are released by the underlying paged KV cache.
    pub fn rewind_session_by(
        &mut self,
        session_id: SessionId,
        tokens: RewindTokenCount,
    ) -> anyhow::Result<SessionPosition> {
        if !self.holds_decode_core() {
            return session_state::rewind_by(&mut HostedSessions(self), session_id, tokens);
        }
        session_state::rewind_by(&mut NativeSessions(self), session_id, tokens)
    }

    /// Rewind a persistent session to an absolute logical token position.
    ///
    /// Rewind reuses the same KV truncation path as speculative decoding, after
    /// validating the requested target against the logical length and backend KV
    /// support. Hosted workflows can truncate only when their Native runtime
    /// supports replaying the decoder history with frozen encoder state. A
    /// rewind truncates the current history; it does not restore an earlier one.
    pub fn rewind_session_to(
        &mut self,
        session_id: SessionId,
        position: SessionPosition,
    ) -> anyhow::Result<()> {
        if !self.holds_decode_core() {
            return session_state::rewind_to(&mut HostedSessions(self), session_id, position);
        }
        session_state::rewind_to(&mut NativeSessions(self), session_id, position)
    }

    /// Reset a persistent session, freeing its current state while keeping the id usable.
    pub fn reset_session(&mut self, session_id: SessionId) -> anyhow::Result<()> {
        // Resetting is the same promise for every package: the id stays usable
        // and everything the conversation accumulated is gone. For an
        // interpreted package that is exactly its session-scoped cells, so the
        // lease is dropped and the token count returns to zero.
        if !self.holds_decode_core() {
            return session_state::reset(&mut HostedSessions(self), session_id);
        }
        session_state::reset(&mut NativeSessions(self), session_id)
    }

    /// Close a persistent session and free its associated state.
    pub fn close_session(&mut self, session_id: SessionId) -> anyhow::Result<()> {
        if !self.holds_decode_core() {
            return session_state::close(&mut HostedSessions(self), session_id);
        }
        session_state::close(&mut NativeSessions(self), session_id)
    }

    /// Logical token count, as reported by [`Self::session_position`].
    pub fn session_token_count(&self, session_id: SessionId) -> anyhow::Result<usize> {
        self.session_position(session_id).map(SessionPosition::get)
    }

    /// Whether the loaded package continues a conversation by putting it in
    /// front of the next turn's prompt.
    ///
    /// This answers only whether the authored workflow explicitly prepends a
    /// token conversation. It is **false** for everything else:
    ///
    /// * a **decode core** keeps its conversation in KV, which the request does
    ///   not carry and the prefill does not repeat;
    /// * a **loop-carried** or **group-held** lease is handed back inside the
    ///   graph, so the tokens it stands for live in a cache the package bounds
    ///   itself rather than in front of a prompt;
    /// * a package with no session state has no conversation at all.
    ///
    /// Answered from the shared classifier, never from "does this session hold
    /// state": those are different questions with the same shape.
    pub fn prepends_session_conversation(&self) -> bool {
        if self.holds_decode_core() {
            return false;
        }
        self.workflow.prepends_session_conversation()
    }

    /// What this session contributes ahead of the next prompt.
    ///
    /// Native decode-core sessions replace their cached prefix with the
    /// incoming prompt, so their retained tokens contribute neither value.
    /// Prompt continuation contributes both; graph-carried state contributes
    /// neither because the package bounds that cache itself.
    pub fn session_prefill_carry(
        &self,
        session_id: SessionId,
    ) -> anyhow::Result<SessionPrefillCarry> {
        if self.holds_decode_core() {
            self.session_token_count(session_id)?;
            return Ok(SessionPrefillCarry::default());
        }
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session_id),
            "session {session_id} not found"
        );
        let prepended = self
            .workflow
            .session_prepended_prompt_len(&session_id.to_string());
        Ok(SessionPrefillCarry {
            attended: prepended,
            reprefilled: prepended,
        })
    }

    /// The tokens a session's conversation holds, oldest first.
    ///
    /// `None` when the package carries its conversation somewhere a token list
    /// cannot describe — a decode core's KV sequence, or a workflow whose
    /// session state is not a declared prompt continuation. A caller reads this
    /// to see what a session has heard without keeping a second copy of it,
    /// which is the copy that drifts.
    pub fn session_conversation(
        &self,
        session_id: SessionId,
    ) -> anyhow::Result<Option<Vec<TokenId>>> {
        if self.holds_decode_core() {
            return Ok(None);
        }
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session_id),
            "session {session_id} not found"
        );
        self.workflow
            .session_conversation(&session_id.to_string())
            .map(|conversation| {
                conversation
                    .into_iter()
                    .map(|token| {
                        TokenId::try_from(token)
                            .context("a conversation token id does not fit the token type")
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .transpose()
    }

    /// Initial explicit file registrations and their configured signed scales.
    pub fn startup_adapter_selection(&self) -> Option<&crate::pipeline::AdapterSelection> {
        if let Some(adapters) = &self.native_adapters {
            return adapters.startup_selection();
        }
        None
    }

    /// Adapter service actually admitted by the workflow executor.
    pub fn adapter_service(&self) -> Option<&nxrt_metadata::AdapterServiceContract> {
        if let Some(adapters) = &self.native_adapters {
            return Some(adapters.service());
        }
        if self.holds_decode_core() {
            None
        } else {
            self.workflow.adapter_service()
        }
    }

    /// Adapter service admitted specifically for the declared embedding workflow.
    pub fn embedding_adapter_service(
        &self,
    ) -> anyhow::Result<Option<&nxrt_metadata::AdapterServiceContract>> {
        Ok(
            nxrt_metadata::task_profiles::embedding_contract(self.metadata())?
                .and_then(|_| self.workflow.adapter_service()),
        )
    }

    /// Whether named adapter requests can reconstruct every dependent tensor.
    pub fn supports_adapter_sessions(&self) -> bool {
        if self.native_adapters.is_some() {
            return true;
        }
        self.adapter_service().is_none() || self.workflow.supports_adapter_sessions()
    }

    pub(crate) fn validate_adapter_request(&self, options: &GenerateOptions) -> anyhow::Result<()> {
        if let Some(ticket) = &options.execution_ticket {
            ticket.start()?;
        }
        if let Some(selection) = &options.adapter_selection {
            anyhow::ensure!(
                self.adapter_service().is_some() || selection.rows.iter().all(Vec::is_empty),
                "this executor has no admitted adapter service; select a package with an adapter-aware workflow or omit adapter_selection"
            );
        }
        Ok(())
    }

    /// Get the loaded metadata.
    pub fn metadata(&self) -> &InferenceMetadata {
        &self.metadata
    }

    /// Validated `onnx_runtime.*` hints consumed while loading the model.
    pub fn metadata_hints(&self) -> &MetadataHints {
        &self.metadata_hints
    }

    /// Resolved decoder execution backend.
    pub fn decode_backend(&self) -> EngineDecodeBackend {
        self.decode_backend
    }

    /// Report the loaded workflow execution providers.
    pub fn execution_provider_status(&self) -> String {
        self.workflow.execution_provider_status()
    }
    /// Latest native activation-memory planner measurement, if the current
    /// backend is native and has executed far enough to resolve concrete shapes.
    ///
    /// Returns `None` unless the planner is switched on, which it is not by
    /// default: set `NXRT_ACTIVATION_MEMORY_PLAN=1` first. Being native and having executed is
    /// necessary but not sufficient.
    pub fn activation_memory_plan_stats(&self) -> Option<crate::ActivationMemoryPlanSummary> {
        {
            self.native_session
                .as_ref()
                .and_then(crate::native_decode::NativeDecodeSession::activation_memory_plan_stats)
        }
    }

    /// Process-global CUDA VMM arena counters, when this build has the native
    /// CUDA execution provider.
    ///
    /// `None` means the build cannot have an arena. All-zero means no native
    /// CUDA session has initialized the always-on arena in this process yet,
    /// and is distinguishable from an initialized arena that never committed
    /// anything (`reserved_bytes > 0, commits == 0`), which is the bug #659 hid
    /// behind a log line for an entire release.
    pub fn vmm_arena_stats(&self) -> Option<crate::VmmArenaStats> {
        #[cfg(feature = "native-cuda")]
        {
            let stats = nxrt_cuda_memory::vmm_allocator::global_vmm_stats();
            Some(crate::VmmArenaStats {
                commits: stats.commits,
                releases: stats.releases,
                committed_bytes: stats.committed_bytes,
                reserved_bytes: stats.reserved_bytes,
                peak_committed_bytes: stats.peak_committed_bytes,
                allocations: stats.allocations,
                ref_underflows: stats.ref_underflows,
                byte_underflows: stats.byte_underflows,
                unaccounted_committed_bytes: stats.unaccounted_committed_bytes,
            })
        }
        #[cfg(not(feature = "native-cuda"))]
        {
            None
        }
    }

    /// Auto-detected fill-in-the-middle configuration, if the tokenizer declares one.
    pub fn fim_config(&self) -> Option<&FimConfig> {
        self.fim_config.as_ref()
    }

    pub(super) fn fim_options(
        &self,
        fim_config: &FimConfig,
        mut options: GenerateOptions,
    ) -> anyhow::Result<GenerateOptions> {
        self.apply_eos_defaults(&mut options)?;
        for (role, token) in [
            ("prefix_token", fim_config.prefix_token.as_str()),
            ("middle_token", fim_config.middle_token.as_str()),
            ("suffix_token", fim_config.suffix_token.as_str()),
        ]
        .into_iter()
        .chain(
            fim_config
                .additional_stop_tokens
                .iter()
                .map(|token| ("additional_stop_tokens", token.as_str())),
        ) {
            let token_id = self.tokenizer.as_ref().and_then(|tokenizer| tokenizer.token_id(token)).with_context(|| format!("FimConfig.{role} {token:?} is absent from the active tokenizer; register this exact token or repair the declared FIM configuration"))?;
            push_unique_stop_sequence(
                &mut options.stop_sequences,
                StopSequence::Tokens(vec![token_id]),
            );
        }
        Ok(options)
    }

    pub(super) fn max_context_for_request(&self, options: &GenerateOptions) -> Option<usize> {
        let declared = options.effective_context_limit(
            self.metadata
                .model
                .as_ref()
                .and_then(|model| model.max_sequence_length),
            self.retained_amd_context_limit(),
        );
        match (declared, self.context_limit) {
            (Some(limit), Some(cap)) => Some(limit.min(cap.get())),
            (limit, None) => limit,
            (None, Some(cap)) => Some(cap.get()),
        }
    }

    /// Tokenize `text` with the model's own tokenizer.
    ///
    /// This is the public tokenization seam used by higher-level pipelines to
    /// convert prompt text into token ids (e.g. to compute prompt length or
    /// `max_length`, or to feed [`Engine::embed`] and the generation APIs). It
    /// uses the same tokenizer path as the engine's internal prompt handling.
    pub fn tokenize(&self, text: &str) -> anyhow::Result<Vec<TokenId>> {
        // Whoever owns the package's tokenizer answers. The decode core opens
        // one when it holds the package's graph; a package whose components the
        // interpreter invokes keeps its tokenizer with those components.
        let Some(tokenizer) = self.tokenizer.as_ref() else {
            return self.workflow.tokenize(text);
        };
        tokenizer.encode(text).map_err(|e| {
            anyhow::anyhow!(
                "failed to tokenize input text with the model's tokenizer: {e}; \
                 verify the model directory contains a valid tokenizer.json"
            )
        })
    }

    pub(super) fn tokenize_owned_prompt(
        &self,
        prompt: GeneratePrompt,
    ) -> anyhow::Result<Vec<TokenId>> {
        match prompt {
            GeneratePrompt::TokenIds(tokens) => Ok(tokens),
            other => self.tokenize_prompt(&other),
        }
    }

    pub(super) fn tokenize_prompt(&self, prompt: &GeneratePrompt) -> anyhow::Result<Vec<TokenId>> {
        match prompt {
            GeneratePrompt::TokenIds(tokens) => Ok(tokens.clone()),
            GeneratePrompt::TokenRows(_) => {
                anyhow::bail!("multi-row prompts are supported only by workflow pipelines")
            }
            GeneratePrompt::Text(text) => self
                .require_tokenizer()?
                .encode(text)
                .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}")),
        }
    }

    pub(super) fn prefix_reuse_permitted(&self) -> bool {
        self.metadata.decoder_io().is_none_or(|io| {
            io.state_groups
                .iter()
                .all(|group| group.reuse.prefix_reusable)
        })
    }

    pub(in super::super) fn require_nonresident_decoder(
        &self,
        operation: &str,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self
                .native_session
                .as_ref()
                .is_some_and(|decoder| decoder.has_resident_plan()),
            "trusted Device decoder does not support {operation}; use buffered named-session generation"
        );
        Ok(())
    }
}

pub(super) fn session_prompt_len(
    previous: usize,
    supplied: usize,
    mode: SessionPromptMode,
) -> anyhow::Result<usize> {
    match mode {
        SessionPromptMode::Full => Ok(supplied),
        SessionPromptMode::Append => previous
            .checked_add(supplied)
            .context("Append session prompt token count overflows, shorten the session or prompt"),
    }
}

pub(super) fn stage_stream_prompt(
    previous: &mut crate::TokenIds,
    supplied: Vec<TokenId>,
    mode: SessionPromptMode,
    scope: &crate::ProcessorAllocationScope,
    limit: Option<usize>,
) -> anyhow::Result<crate::native_decode::StreamPrompt> {
    use crate::native_decode::StreamPrompt;
    if mode == SessionPromptMode::Full || previous.is_empty() {
        return Ok(StreamPrompt::Full(supplied));
    }
    Ok(StreamPrompt::Append(
        crate::generation_payload::history::HistoryPrompt::stage(previous, scope, supplied, limit)?,
    ))
}
