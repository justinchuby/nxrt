//! Commit Native response prefixes before releasing their token events.
use super::native_entry::NativePreparedSessionPrompt;
use super::*;
use crate::native_decode::{NativeGenerationCursor, NativeQuantumContinuation};
use crate::pipeline::{GenerationBoundary, GenerationCancelled, StreamingGenerationControl};

use crate::pipeline::program::{DecoderDispatch, decoder};
mod priority;
use priority::PausedNativeResponse;

type BatchCallback<'a> = dyn FnMut(crate::CommittedTokenBatch) -> anyhow::Result<()> + 'a;

enum NativeStreamDelivery<'a, 'callback> {
    Tokens(Option<&'a mut GenerateTokenCallback<'callback>>),
    Direct(DecoderDispatch, &'a mut BatchCallback<'callback>),
    Batches(&'a mut dyn crate::TokenBatchSink),
    Pcm {
        output: crate::pipeline::StreamingPcmOutput,
        sink: &'a mut dyn crate::pipeline::PcmBatchSink,
    },
}

enum PreparedNativeDelivery<'a, 'b, 'callback> {
    Tokens(&'a mut Option<&'b mut GenerateTokenCallback<'callback>>),
    Batch(Box<dyn crate::TokenBatchPermit>),
    Pcm(Box<dyn crate::pipeline::PcmBatchPermit>),
}

impl Engine {
    /// Whether plain token requests are served by the Native decoder participant.
    /// Authored suspension eligibility is checked separately before admission.
    pub fn has_native_decode_session(&self) -> bool {
        self.native_session.is_some()
    }

    /// Deliver whole committed blocks synchronously for an anonymous text request.
    /// The callback may stop generation, but cannot roll back the delivered block.
    pub fn generate_committed_blocks(
        &mut self,
        request: GenerateRequest,
        dispatch: DecoderDispatch,
        callback: &mut BatchCallback<'_>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_committed_native_stream(
            None,
            request,
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            NativeStreamDelivery::Direct(dispatch, callback),
        )
    }

    /// Preserve the package's FIM stopping rules while selecting committed streaming.
    pub fn generate_fim_committed_stream_with_callbacks(
        &mut self,
        mut request: GenerateRequest,
        fim_config: &FimConfig,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.discard_committed_output_publications();
        request.options = self.fim_options(fim_config, request.options)?;
        self.generate_committed_stream_with_tool_policy_callbacks(
            None,
            request,
            ToolCallPolicy::Disabled,
            authority,
            admission_callback,
            callback,
        )
    }

    /// Run an explicitly streaming response. Each published prefix is durable;
    /// a later failure restores only its unpublished quantum. Ordinary generate
    /// APIs retain their whole-response atomic contract.
    pub fn generate_committed_stream_with_tool_policy_callbacks(
        &mut self,
        session_id: Option<SessionId>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_committed_native_stream(
            session_id,
            request,
            tool_call_policy,
            authority,
            admission_callback,
            NativeStreamDelivery::Tokens(callback),
        )
    }

    /// Atomically admit each verified Native block to a pre-reserved bounded
    /// sink. A committed batch remains durable if the receiver later cancels.
    pub fn generate_committed_batches_with_tool_policy_sink(
        &mut self,
        session_id: Option<SessionId>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        sink: &mut dyn crate::TokenBatchSink,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_committed_native_stream(
            session_id,
            request,
            tool_call_policy,
            authority,
            admission_callback,
            NativeStreamDelivery::Batches(sink),
        )
    }

    /// Stream actual committed waveform appends through the original Native owner.
    /// Buffered and token-only callers retain their response-final output semantics.
    pub fn generate_committed_pcm_stream(
        &mut self,
        mut request: GenerateRequest,
        output_name: &str,
        format: crate::pipeline::AudioOutputFormat,
        authority: StreamingGenerationControl,
        mut admission: Option<&mut dyn FnMut(&crate::pipeline::AudioStreamFormat)>,
        sink: &mut dyn crate::pipeline::PcmBatchSink,
    ) -> anyhow::Result<GenerateResult> {
        let output = crate::pipeline::StreamingPcmOutput::resolve(
            self.workflow.workflow_spec(),
            output_name,
            format,
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        crate::pipeline::WorkflowGenerationCursor::validate_selected_pcm(&self.workflow, &output)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        if self.native_session.is_none() || matches!(request.prompt, GeneratePrompt::TokenRows(_)) {
            return Err(crate::ProcessorConfigurationError::classify(
                anyhow::anyhow!(
                    "streaming PCM output '{output_name}' requires an available Native decoder and one TokenIds/Text prompt row; use buffered speech for multi-row guidance"
                ),
            ));
        }
        request
            .options
            .validate()
            .map_err(crate::ProcessorConfigurationError::classify)?;
        self.resolve_native_speculation_options(&mut request.options);
        reject_native_request_speculation(&request.options)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        let info = output.format_info();
        let mut admitted = || {
            if let Some(callback) = admission.as_mut() {
                callback(&info);
            }
        };
        self.generate_committed_native_stream(
            None,
            request,
            ToolCallPolicy::Disabled,
            authority,
            Some(&mut admitted),
            NativeStreamDelivery::Pcm { output, sink },
        )
    }

    fn generate_committed_native_stream(
        &mut self,
        session_id: Option<SessionId>,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        delivery: NativeStreamDelivery<'_, '_>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine
                .generate_committed_native_stream_with_bound_adapters(
                    session_id,
                    request,
                    tool_call_policy,
                    authority,
                    admission_callback,
                    delivery,
                    None,
                )?
                .context("an unscheduled Native stream cannot suspend")
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_native_cursor_step(
        &mut self,
        id: SessionId,
        cursor: NativeGenerationCursor,
        runtime: Option<&crate::pipeline::WorkflowRuntime>,
        quantum: crate::pipeline::StreamingQuantum,
        turn: &mut Option<NativeDecoderTurnParticipant>,
        next_version: super::super::model::NativeSessionCommitVersion,
        breaks_fork: bool,
    ) -> anyhow::Result<(
        crate::CommittedTokenBatch,
        Option<crate::pipeline::CommittedPcmBatch>,
        NativeQuantumContinuation,
    )> {
        let turn_for_advance = turn
            .as_mut()
            .context("Native streaming lost its admitted physical authority before advance")?;
        let pending = cursor.advance_with_resident(
            self.native_session
                .as_mut()
                .context("Native streaming decoder session is unavailable")?,
            runtime.unwrap_or(&self.workflow),
            self.tokenizer
                .as_deref()
                .context("Native streaming requires the package tokenizer")?,
            &quantum,
            &turn_for_advance.output_authority,
            match &mut turn_for_advance.baseline {
                NativeTurnBaseline::Resident { candidate, .. } => Some(candidate),
                _ => None,
            },
        )?;
        self.commit_staged_step(id, pending, quantum, turn, next_version, breaks_fork)
    }

    fn commit_staged_step(
        &mut self,
        id: SessionId,
        pending: crate::native_decode::PendingNativeQuantum,
        quantum: crate::pipeline::StreamingQuantum,
        turn: &mut Option<NativeDecoderTurnParticipant>,
        next_version: super::super::model::NativeSessionCommitVersion,
        breaks_fork: bool,
    ) -> anyhow::Result<(
        crate::CommittedTokenBatch,
        Option<crate::pipeline::CommittedPcmBatch>,
        NativeQuantumContinuation,
    )> {
        let speculative_stats = pending.speculative_stats();
        let owner = self.native_sessions.get_mut(&id).context(
            "Native streaming lost its session before history publication, reopen the session",
        )?;
        let prepared_quantum = pending.stage_history(&mut owner.tokens)?;
        let commit = quantum.begin_commit()?;
        let physical = turn
            .take()
            .context("Native streaming lost its admitted physical quantum")?
            .commit()
            .context("commit Native streaming physical state")?;
        self.native_sessions
            .get_mut(&id)
            .expect("exclusive Native quantum retains its owner")
            .commit_turn(next_version, breaks_fork);
        let committed = prepared_quantum.commit(commit.finish(), physical)?;
        let (history, map, events, pcm, continuation) = committed.into_parts();
        let stamp = self.touch_native_session();
        let state = self
            .native_sessions
            .get_mut(&id)
            .expect("the exclusive streaming response retains its admitted session");
        state.tokens = history;
        state.retained_execution = None;
        if let Some(map) = map {
            state.ngram_checkpoint = Some(map);
        }
        state.last_access = stamp;
        self.native_active_session = Some(id);
        self.last_speculative_stats = speculative_stats;
        Ok((events, pcm, continuation))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_committed_native_stream_with_bound_adapters(
        &mut self,
        session_id: Option<SessionId>,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        authority: StreamingGenerationControl,
        mut admission_callback: Option<&mut dyn FnMut()>,
        mut delivery: NativeStreamDelivery<'_, '_>,
        suspension: Option<&mut Option<PausedNativeResponse>>,
    ) -> anyhow::Result<Option<GenerateResult>> {
        let resident = self
            .native_session
            .as_ref()
            .filter(|native| native.has_resident_plan());
        let resident_stream = resident.is_some();
        if let Some(native) = resident {
            anyhow::ensure!(
                native.supports_explicit_fixed_resident_turns()
                    && session_id.is_some()
                    && matches!(delivery, NativeStreamDelivery::Batches(_))
                    && suspension.is_none(),
                "trusted Device decoder does not support resumable streaming on this route; use named committed token batches with explicitly selected Native CUDA and fixed state, or use buffered generation"
            );
        }
        let _decoded_text_control =
            crate::decoded_text_control::bind(Some(authority.generation_control()));
        self.workflow.discard_committed_output_publications();
        self.require_workflow_execution_admitted()?;
        self.validate_adapter_request(&request.options)?;
        anyhow::ensure!(
            self.native_session.is_some(),
            "committed decoder streaming requires an available Native decoder participant; select the Native backend or use the declared workflow publication API"
        );
        NativeGenerationCursor::validate(&self.workflow)?;
        // Register before prompt preparation so peers can see this request
        // between forwards as well as during the first prefill.
        let _primary_request = self
            .native_session
            .as_ref()
            .and_then(|session| session.prefill_load.as_ref())
            .filter(|p| p.peer_wait_us.is_some() && p.decode_guard_rows.is_empty())
            .map(|p| p.load.primary_request());
        let mut options = request.options;
        let has_auxiliary_components = self.workflow.native_component_run_count().is_some();
        if has_auxiliary_components {
            // The authored auxiliary producers must execute before a decoder
            // forward. A token-only prefix replay cannot supply their outputs.
            options.cold_start = true;
        }
        self.resolve_native_speculation_options(&mut options);
        options.validate()?;
        anyhow::ensure!(
            !resident_stream
                || (!options.cold_start
                    && options.semantic_prefix_len.is_none()
                    && options.num_speculative_tokens.is_none()
                    && matches!(options.speculative_mode, None | Some(SpeculativeMode::None))),
            "named CUDA plugin batch streaming requires append-only generation without cold reset, prefix snapshots or speculation; clear those request options"
        );
        reject_native_request_speculation(&options)?;
        self.apply_eos_defaults(&mut options)?;
        options.max_context = self.max_context_for_request(&options);
        let supplied = self.tokenize_owned_prompt(request.prompt)?;
        let prompt_len = match session_id {
            Some(id) => {
                let history = &self
                    .native_sessions
                    .get(&id)
                    .with_context(|| format!("session {id} not found"))?
                    .tokens;
                anyhow::ensure!(
                    !resident_stream
                        || options.session_prompt_mode == SessionPromptMode::Append
                        || history.is_prefix_of(&supplied),
                    "named CUDA plugin streaming cannot replace committed tokens; append to the published conversation or close this session"
                );
                sessions::session_prompt_len(
                    history.len(),
                    supplied.len(),
                    options.session_prompt_mode,
                )?
            }
            None => supplied.len(),
        };
        anyhow::ensure!(
            prompt_len != 0,
            "Native streaming requires a nonempty prompt; send text or at least one token ID"
        );
        self.apply_generation_context_limit(prompt_len, &mut options)?;
        let chain = self.build_governed_processor_chain(
            &mut options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &tool_call_policy,
        )?;
        let prompt = match session_id {
            Some(id) => {
                let owner = self.native_sessions.get_mut(&id).context(
                    "Native streaming lost its session before prompt preparation, reopen the session",
                )?;
                stage_stream_prompt(
                    &mut owner.tokens,
                    supplied,
                    options.session_prompt_mode,
                    chain.allocation_scope(),
                    options.max_context,
                )?
            }
            None => crate::native_decode::StreamPrompt::Full(supplied),
        };
        let observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;
        let executable_plan = native_speculation_plan(&options, &chain).filter(|_| {
            options.selects_greedily()
                || self.native_session.as_mut().is_some_and(|native| {
                    native.has_verify_trajectories()
                        && native.batch_verification_is_admitted().unwrap_or(false)
                })
        });
        if matches!(delivery, NativeStreamDelivery::Pcm { .. }) && executable_plan.is_some() {
            return Err(crate::ProcessorConfigurationError::classify(
                anyhow::anyhow!(
                    "selected PCM requires the authored per-token waveform path, but the resolved speculative executor {:?} bypasses that loop; disable this speculative mode or use a compatible committed waveform executor",
                    options.speculative_mode
                ),
            ));
        }
        // Legacy per-token callbacks retain their single-token durable boundary.
        let plan = if matches!(
            delivery,
            NativeStreamDelivery::Batches(_) | NativeStreamDelivery::Direct(..)
        ) && observer.is_none()
        {
            executable_plan
        } else {
            None
        };
        let standalone = matches!(delivery, NativeStreamDelivery::Direct(..))
            && observer.is_none()
            && self
                .native_session
                .as_ref()
                .is_some_and(|s| s.standalone_token_decoder);
        let runtime = if plan.is_some() && !standalone {
            Some(self.workflow.iteration_runtime(
                nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
            )?)
        } else {
            None
        };
        if !standalone {
            NativeGenerationCursor::validate(runtime.as_deref().unwrap_or(&self.workflow))?;
        }
        let target = match session_id {
            Some(id) => NativeSessionTarget::Conversation(id),
            None => NativeSessionTarget::CachedRequest(self.default_native_session()?),
        };
        let id = target.id();
        let identity = self.ensure_native_session_dispatchable(id)?;
        // Prepare the isolated proposer before workspace/prompt preparation can
        // mutate a cached or named physical prefix. Failure needs no rollback.
        let speculation = match plan.as_ref().map(|plan| (plan.kind, plan.width)) {
            Some((NativeSpeculationKind::NgramSimple(config), width)) => Some(
                crate::native_speculative::NativeSpeculativeExecution::ngram_simple(config, width),
            ),
            Some((NativeSpeculationKind::PromptLookup { ngram, max_tokens }, width)) => Some(
                crate::native_speculative::NativeSpeculativeExecution::prompt_lookup(
                    ngram, max_tokens, width,
                )?,
            ),
            Some((
                kind @ (NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_)),
                width,
            )) => Some(self.prepare_native_ngram_execution(
                kind,
                width,
                identity,
                &prompt,
                chain.allocation_scope().clone(),
            )?),
            Some((NativeSpeculationKind::GgufMtp, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .mtp()
                    .context("Native GGUF MTP streaming request has no loaded MTP sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_mtp(runner, width))
            }
            Some((NativeSpeculationKind::DFlash2, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .dflash2()
                    .context("Native DFlash2 streaming request has no loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dflash2(runner, width))
            }
            Some((NativeSpeculationKind::Dmtp, width)) => {
                let pool = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                let mtp = pool.mtp().context("Native DMTP streaming request missing loaded MTP sidecar in proposer pool")?;
                let df = pool.dflash2().context("Native DMTP streaming request missing loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dmtp(mtp, df, width))
            }
            Some((NativeSpeculationKind::GgufEagle3, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .eagle3()
                    .context("Native GGUF EAGLE-3 streaming request has no loaded EAGLE-3 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_eagle3(runner, width))
            }
            Some((NativeSpeculationKind::Eagle,width))=>Some(crate::native_speculative::NativeSpeculativeExecution::eagle(self.native_proposer.as_ref().and_then(NativeProposerModel::as_eagle).context("Native EAGLE streaming request has no independently loaded actual head; configure its EAGLE graph and hidden ports before requesting speculation")?.clone(),width)),
            Some((NativeSpeculationKind::Draft, width)) => Some(crate::native_speculative::NativeSpeculativeExecution::draft(
                self.native_proposer.as_ref().and_then(NativeProposerModel::as_draft).context("Native Draft request has no independently loaded draft_model; configure its actual decoder package before requesting Draft speculation")?.clone(), width,
            )),
            Some((NativeSpeculationKind::Mtp, width)) => Some(self.native_proposer.as_ref().and_then(NativeProposerModel::as_mtp)
                .context("Native MTP streaming request has no loaded head; enable the package's declared proposer")?
                .native_execution(width)?),
            None => None,
        };
        if let Some(explicit_mode) = options.speculative_mode.as_ref() {
            let trunk_supports_mtp = self.trunk_supports_gguf_mtp();
            let trunk_supports_dflash2 = self.trunk_supports_dflash2();
            self.proposer_pool
                .lock()
                .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                .validate_mode(explicit_mode, trunk_supports_mtp, trunk_supports_dflash2)?;
        }
        let mut next_version = self.next_native_commit_version(id)?;
        let budget_cap =
            self.admit_native_generation(id, prompt.len(), &mut options, Priority::Normal)?;
        let force_fresh_prefill = options.cold_start
            || matches!(
                plan.as_ref().map(|p| p.kind),
                Some(
                    NativeSpeculationKind::GgufMtp
                        | NativeSpeculationKind::DFlash2
                        | NativeSpeculationKind::Dmtp
                        | NativeSpeculationKind::GgufEagle3
                )
            );
        // A standalone anonymous request may discard its prior cache, as in
        // buffered generation. Conversations and auxiliary state cannot.
        let admit_needs_reset = force_fresh_prefill
            && (has_auxiliary_components || matches!(target, NativeSessionTarget::Conversation(_)));
        let admitted_turn = if admit_needs_reset {
            NativeDecoderTurnParticipant::admit_reset(self, target, &prompt)
        } else {
            NativeDecoderTurnParticipant::admit(self, target, &prompt)
        };
        let mut turn = match admitted_turn {
            Ok(turn) => Some(turn),
            Err(error) => {
                self.scheduler.complete(id);
                return Err(error);
            }
        };
        self.last_speculative_stats = SpeculativeStats::default();
        let mut recorded_stream_request = false;
        let mut prev_recorded_stats = SpeculativeStats::default();
        let result = (|| -> anyhow::Result<Option<GenerateResult>> {
            if force_fresh_prefill {
                self.prepare_native_semantic_owner(target, identity)?;
            }
            if !resident_stream {
                let native = self
                    .native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?;
                // The admitted turn owns rollback before conditioning may reset KV.
                native.prepare_request_conditioning()?;
                native
                    .prepare_generation_workspace_preserving_state(&prompt)
                    .map(crate::native_decode::accept_eager_workspace_preparation)?;
            }
            let mut quantum = authority.begin_quantum()?;
            let prepared = if force_fresh_prefill {
                let native = self
                    .native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?;
                native.prepare_request_conditioning()?;
                native.reset()?;
                native.bind_logical_state(identity)?;
                self.native_active_session = Some(id);
                NativePreparedSessionPrompt {
                    breaks_fork: true,
                    prefix: crate::decode_loop::PreparedPrompt::Reused { tokens: 0 },
                    pending_prefix: None,
                }
            } else if let Some(NativeTurnBaseline::Resident { candidate, .. }) =
                turn.as_ref().map(|turn| &turn.baseline)
            {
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
                    turn.as_mut()
                        .context("streaming prefix selection requires its admitted turn")?,
                    &prompt,
                    &options,
                    Some(authority.generation_control()),
                )?
            };
            let resume = prepared.prefix.tokens();
            if !resident_stream {
                let native = self
                    .native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?;
                if resume == 0 {
                    native.reset()?;
                    native.bind_logical_state(identity)?;
                } else if native.current_len() > resume {
                    native.rewind(resume)?;
                }
            }
            if let Some(admitted) = admission_callback.as_mut() {
                admitted();
            }
            let pending = prompt[resume..].to_vec();
            let limit = options.max_new_tokens;
            let width = speculation.as_ref().map(|s| s.event_bound()).transpose()?;
            let mut cursor = NativeGenerationCursor::start(
                self.native_session
                    .as_mut()
                    .context("Native streaming decoder session is unavailable")?,
                runtime.as_deref().unwrap_or(&self.workflow),
                (!standalone).then_some(&*self.workflow),
                self.tokenizer
                    .as_deref()
                    .context("Native streaming requires the package tokenizer")?,
                prompt,
                pending,
                prepared.prefix,
                options,
                chain,
                observer,
                &authority,
                speculation,
                match &delivery {
                    NativeStreamDelivery::Pcm { output, .. } => Some(output.clone()),
                    _ => None,
                },
            )?;
            let mut record = |engine: &Engine| {
                let speculative_stats = engine.last_speculative_stats;
                if let Some(p) = &plan
                    && let Ok(mut pool) = engine.proposer_pool.lock()
                {
                    let strategy = match p.kind {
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
                    let steps_delta = speculative_stats
                        .verification_steps
                        .saturating_sub(prev_recorded_stats.verification_steps);
                    let proposed_delta = speculative_stats
                        .proposed_tokens
                        .saturating_sub(prev_recorded_stats.proposed_tokens);
                    let accepted_delta = speculative_stats
                        .accepted_tokens
                        .saturating_sub(prev_recorded_stats.accepted_tokens);
                    pool.record_batch_delta(
                        strategy,
                        !recorded_stream_request,
                        steps_delta,
                        proposed_delta,
                        accepted_delta,
                    );
                    recorded_stream_request = true;
                    prev_recorded_stats = speculative_stats;
                }
            };
            let response = if let NativeStreamDelivery::Direct(dispatch, callback) = delivery {
                let allocator = self
                    .native_session
                    .as_ref()
                    .context("missing admitted decoder")?
                    .inference_session()
                    .host_tensor_allocator()?;
                let mut current = Some(cursor);
                let mut active = Some(quantum);
                let mut staged = None;
                let mut terminal = None;
                decoder::run(dispatch, allocator, limit.max(1), width, |action| {
                    match action {
                        decoder::Action::Stage(block) => {
                            let current = current
                                .take()
                                .context("decoder step requires a committed predecessor")?;
                            if active.is_none() {
                                active = Some(authority.begin_quantum()?);
                                let context = self
                                    .native_sessions
                                    .get(&id)
                                    .context("missing committed decoder history")?
                                    .tokens
                                    .clone();
                                next_version = self.next_native_commit_version(id)?;
                                turn = Some(NativeDecoderTurnParticipant::admit(
                                    self,
                                    NativeSessionTarget::Conversation(id),
                                    &context,
                                )?);
                            }
                            let pending = current.advance_with_resident(
                                self.native_session
                                    .as_mut()
                                    .context("missing Native decoder")?,
                                runtime.as_deref().unwrap_or(&self.workflow),
                                self.tokenizer
                                    .as_deref()
                                    .context("missing decoder tokenizer")?,
                                active.as_ref().context("missing active quantum")?,
                                &turn
                                    .as_ref()
                                    .context("missing physical turn")?
                                    .output_authority,
                                None,
                            )?;
                            block.more = !pending.is_terminal();
                            block.tokens.extend(pending.staged_tokens());
                            staged = Some(pending);
                        }
                        decoder::Action::Publish(value) => {
                            let pending = staged
                                .take()
                                .context("decoder emit needs a staged transition")?;
                            decoder::verify(value, pending.staged_tokens())?;
                            let (events, pcm, continuation) = self.commit_staged_step(
                                id,
                                pending,
                                active.take().context("duplicate decoder publication")?,
                                &mut turn,
                                next_version,
                                prepared.breaks_fork,
                            )?;
                            record(self);
                            anyhow::ensure!(
                                pcm.is_none(),
                                "text callback cannot accept committed PCM"
                            );
                            callback(events).context("deliver a committed Native block; the published prefix remains durable")?;
                            match continuation {
                                NativeQuantumContinuation::Terminal(response) => {
                                    terminal = Some(response)
                                }
                                NativeQuantumContinuation::Continue(next) => current = Some(next),
                            }
                        }
                    }
                    Ok(())
                })?;
                terminal.context("V3 decoder exhausted its bound without a terminal result")?
            } else {
                loop {
                    // Own queue capacity before decoder work and physical commit.
                    // The permit's publish operation cannot allocate, wait or fail.
                    let prepared_delivery = match &mut delivery {
                        NativeStreamDelivery::Direct(..) => anyhow::bail!(
                            "synchronous decoder must bind its V3 driver before dispatch"
                        ),
                        NativeStreamDelivery::Batches(sink) => {
                            PreparedNativeDelivery::Batch(sink.reserve()?)
                        }
                        NativeStreamDelivery::Tokens(callback) => {
                            PreparedNativeDelivery::Tokens(callback)
                        }
                        NativeStreamDelivery::Pcm { sink, .. } => {
                            PreparedNativeDelivery::Pcm(sink.reserve()?)
                        }
                    };
                    let (events, pcm, continuation) = self.commit_native_cursor_step(
                        id,
                        cursor,
                        runtime.as_deref(),
                        quantum,
                        &mut turn,
                        next_version,
                        prepared.breaks_fork,
                    )?;
                    record(self);
                    // The whole queue-admitted batch is durable. Per-frame/network
                    // cancellation cannot retroactively split its physical commit.
                    match prepared_delivery {
                        PreparedNativeDelivery::Batch(permit) => {
                            anyhow::ensure!(
                                pcm.is_none(),
                                "token-only batch sink cannot consume a committed PCM participant; use the typed PCM streaming entry"
                            );
                            #[cfg(any(test, feature = "test-output-staging"))]
                            let published_count = events.len();
                            permit.publish(events);
                            #[cfg(any(test, feature = "test-output-staging"))]
                            if let Some(gate) = &self.native_stream_test_gate {
                                gate.after_batch(
                                    published_count,
                                    authority.generation_control().clone(),
                                );
                            }
                        }
                        PreparedNativeDelivery::Tokens(callback) => {
                            anyhow::ensure!(
                                pcm.is_none(),
                                "token callback cannot consume a committed PCM participant; use the typed PCM streaming entry"
                            );
                            for event in events {
                                if authority.generation_control().observe_after_commit(
                                    GenerationBoundary::BeforeOutputPublication,
                                )? {
                                    return Err(GenerationCancelled {
                                        boundary: GenerationBoundary::BeforeOutputPublication,
                                    }
                                    .into());
                                }
                                if let Some(deliver) = callback.as_deref_mut() {
                                    deliver(event).context("deliver a committed Native streaming quantum; the published prefix remains durable")?;
                                }
                            }
                        }
                        PreparedNativeDelivery::Pcm(permit) => {
                            let batch = pcm.context("PCM sink has no matching committed waveform participant; refuse a token-only result")?;
                            #[cfg(any(test, feature = "test-output-staging"))]
                            let published_count = events.len();
                            drop(events);
                            permit.publish(batch);
                            #[cfg(any(test, feature = "test-output-staging"))]
                            if let Some(gate) = &self.native_stream_test_gate {
                                gate.after_batch(
                                    published_count,
                                    authority.generation_control().clone(),
                                );
                            }
                        }
                    }
                    match continuation {
                        NativeQuantumContinuation::Terminal(response) => break response,
                        NativeQuantumContinuation::Continue(next) => {
                            self.last_speculative_stats = next.speculative_stats();
                            if let Some(slot) = suspension {
                                *slot = Some(PausedNativeResponse {
                                    version: NativeSessionVersion::capture(
                                        self.session_fork_origin,
                                        id,
                                        &self.native_sessions[&id],
                                    ),
                                    cursor: next,
                                    pending_prefix: prepared.pending_prefix,
                                    budget_cap,
                                    authority: authority.clone(),
                                });
                                return Ok(None);
                            }
                            cursor = next;
                        }
                    }
                    quantum = authority.begin_quantum()?;
                    let context = self
                        .native_sessions
                        .get(&id)
                        .context("committed Native streaming session disappeared")?
                        .tokens
                        .clone();
                    next_version = self.next_native_commit_version(id)?;
                    turn = Some(NativeDecoderTurnParticipant::admit(
                        self,
                        NativeSessionTarget::Conversation(id),
                        &context,
                    )?);
                }
            };

            let completed = authority.finish_response()?;
            let mut result =
                response.complete(runtime.as_deref().unwrap_or(&self.workflow), completed)?;
            result.budget_cap = budget_cap;
            result.retained_cache_tokens = self
                .native_session
                .as_ref()
                .context("committed Native streaming cache is unavailable")?
                .current_len();
            if let Some(prefix) = prepared.pending_prefix {
                prefix.publish(self);
            }
            self.publish_connector(id);
            self.evict_native_sessions(id);
            Ok(Some(result))
        })();
        let result = match result {
            Ok(result) => Ok(result),
            Err(error) => {
                authority.cancel();
                match turn.take() {
                    None => Err(error), // Post-commit delivery/next-admission failure.
                    Some(turn) => {
                        let reason = super::super::turn_lifecycle::abort_reason_for_error(&error);
                        match turn.abort(self, reason) {
                            Ok(_) => Err(error),
                            Err(rollback) => Err(error.context(format!(
                                "Native streaming quantum failed and restoration of its last committed prefix also failed: {rollback:#}"
                            ))),
                        }
                    }
                }
            }
        };
        if !matches!(result, Ok(None)) {
            self.scheduler.complete(id);
        }
        result
    }
}

#[cfg(test)]
mod tests;
