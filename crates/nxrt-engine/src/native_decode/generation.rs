use super::*;

impl NativeDecodeSession {
    /// Generate through the engine's shared token loop, not a backend-local loop.
    pub(crate) fn generate(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_callback(prompt_tokens, options, chain, tokenizer, runtime, None)
    }

    /// Generate through the shared loop and optionally stream generated tokens.
    pub(crate) fn generate_with_callback(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_callback_and_staged_observer(
            prompt_tokens,
            options,
            chain,
            tokenizer,
            runtime,
            None,
            None,
            callback,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_with_callback_and_staged_observer(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        pipeline_request: Option<crate::pipeline::PipelineGenerateRequest>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_from_zero_with_callback_and_staged_observer(
            prompt_tokens,
            options,
            chain,
            tokenizer,
            runtime,
            control,
            staged_output_observer,
            callback,
            pipeline_request,
            None,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_bound_with_callback_and_staged_observer(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        pipeline_request: Option<crate::pipeline::PipelineGenerateRequest>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_from_zero_with_callback_and_staged_observer(
            prompt_tokens,
            options,
            chain,
            tokenizer,
            runtime,
            control,
            staged_output_observer,
            callback,
            pipeline_request,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_from_zero_with_callback_and_staged_observer(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &ProcessorChain,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        pipeline_request: Option<crate::pipeline::PipelineGenerateRequest>,
        custom_sampler: Option<Box<dyn crate::Sampler>>,
        reset_owner: bool,
    ) -> anyhow::Result<GenerateResult> {
        if prompt_tokens.is_empty()
            && !(pipeline_request.is_some()
                && self
                    .step_input_name(NativeStepInputSource::InputsEmbeds)
                    .is_some())
        {
            bail!("native generation requires at least one prompt token");
        }
        if reset_owner {
            self.reset()?;
        } else {
            self.rewind(0)?;
            self.prefill_progress = None;
            self.last_verify_traces = None;
            self.last_mtp_hidden = None;
            self.last_mtp_hidden_rows = None;
            self.last_tap_features = None;
            if !self.uses_shared_outputs() {
                self.shared_state_pool = None;
            }
            self.cpu_step_cache.clear();
        }
        let device_loop_k = if custom_sampler.is_some() || chain.has_dynamic_passthrough() {
            0
        } else {
            self.device_token_loop_k()
        };
        let mut continuation = NativeLoopState {
            pending_tokens: prompt_tokens.to_vec(),
            device_loop_k,
            lookahead: std::collections::VecDeque::new(),
            staged: None,
        };
        let mut backend = NativeLoopAdapter {
            prompt_tokens,
            session: self,
            state: &mut continuation,
            resident: None,
        };
        let mut state = DecodeLoopState::new(
            0,
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        state.custom_sampler = custom_sampler;
        crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            runtime,
            &mut backend,
            &mut state,
            crate::pipeline::DecoderPrompt::Slice(prompt_tokens),
            GenerationRequest {
                control,
                options,
                chain,
                tokenizer,
                max_context: options.max_context,
            },
            staged_output_observer,
            callback,
            pipeline_request,
        )
    }

    pub(super) fn unprepared_workspace_report(&self) -> nxrt_session::WorkspacePreparationReport {
        let pending = self.session.workspace_node_locations();
        if pending.is_empty() {
            nxrt_session::WorkspacePreparationReport::NONE
        } else {
            nxrt_session::WorkspacePreparationReport::Deferred {
                known: nxrt_session::WorkspaceBounds::NONE,
                pending: pending.to_vec(),
            }
        }
    }

    pub(crate) fn prepare_generation_workspace_for_query_rows(
        &mut self,
        prompt_tokens: &[TokenId],
        query_rows: usize,
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        self.prepare_generation_workspace_inner(prompt_tokens, query_rows, false)
    }

    pub(crate) fn prepare_generation_workspace_preserving_state(
        &mut self,
        prompt_tokens: &[TokenId],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        self.prepare_generation_workspace_inner(prompt_tokens, prompt_tokens.len(), false)
    }

    #[allow(dead_code)]
    pub(crate) fn prepare_generation_workspace_with_step_inputs(
        &mut self,
        tokens: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        if tokens.is_empty()
            && self
                .step_input_name(NativeStepInputSource::InputsEmbeds)
                .is_none()
        {
            bail!("native workspace preparation requires at least one input token");
        }
        if self.cuda.is_some() {
            self.prepare_cuda_prefill_workspace_with_step_inputs(tokens, past_len, step_inputs)
        } else {
            Ok(self.unprepared_workspace_report())
        }
    }

    pub(super) fn prepare_generation_workspace_inner(
        &mut self,
        prompt_tokens: &[TokenId],
        query_rows: usize,
        reset: bool,
    ) -> anyhow::Result<nxrt_session::WorkspacePreparationReport> {
        if prompt_tokens.is_empty() {
            bail!("native workspace preparation requires at least one prompt token");
        }
        if reset {
            self.reset()?;
        }
        if self.cuda.is_some() {
            if query_rows <= prompt_tokens.len() {
                self.prepare_cuda_prefill_workspace(prompt_tokens)
            } else {
                let mut planning_tokens = Vec::with_capacity(query_rows);
                planning_tokens.extend_from_slice(prompt_tokens);
                planning_tokens.resize(query_rows, prompt_tokens[0]);
                self.prepare_cuda_prefill_workspace(&planning_tokens)
            }
        } else {
            Ok(self.unprepared_workspace_report())
        }
    }

    /// Generate from an authoritative physical prefix. Its provenance records
    /// whether those tokens were reused or evaluated earlier in this request,
    /// so input-reuse counters and progress never infer reuse from a cursor.
    /// The caller must prove the prefix matches the currently materialized state.
    ///
    /// If `resume_from > current_len`, behaves like full generation from 0.
    /// If `resume_from < current_len`, rewinds the KV cache to `resume_from`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_incremental_with_callback_and_staged_observer(
        &mut self,
        prompt: crate::pipeline::DecoderPrompt<'_>,
        prefix: PreparedPrompt,
        options: &GenerateOptions,
        chain: &ProcessorChain,
        custom_sampler: Option<Box<dyn crate::Sampler>>,
        tokenizer: &Tokenizer,
        runtime: &crate::pipeline::WorkflowRuntime,
        control: Option<&crate::pipeline::GenerationControl>,
        staged_output_observer: Option<&mut crate::pipeline::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        resident: Option<&mut resident::ResidentCandidate>,
    ) -> anyhow::Result<GenerateResult> {
        let prompt_tokens = prompt.tokens();
        if prompt_tokens.is_empty() {
            bail!("native generation requires at least one prompt token");
        }
        let resume_from = if let Some(candidate) = resident.as_deref() {
            let position = candidate.position();
            anyhow::ensure!(
                prefix.tokens() == position && position < prompt_tokens.len(),
                "trusted Device decoder requires a nonempty append at position {position}; extend the committed prefix"
            );
            position
        } else if let PreparedPrompt::Exact { tokens } = prefix {
            anyhow::ensure!(
                tokens == self.current_len && tokens < prompt_tokens.len(),
                "exact CPU continuation requires a nonempty suffix at materialized position {tokens}, but the decoder is at {} and the prompt has {} tokens; restore the original boundary and extend its logical prefix",
                self.current_len,
                prompt_tokens.len()
            );
            tokens
        } else {
            let resume_from = prefix.tokens().min(prompt_tokens.len());
            if resume_from == 0 || resume_from > self.current_len {
                return self.generate_from_zero_with_callback_and_staged_observer(
                    prompt_tokens,
                    options,
                    chain,
                    tokenizer,
                    runtime,
                    control,
                    staged_output_observer,
                    callback,
                    None,
                    custom_sampler,
                    false,
                );
            }
            if self.current_len > resume_from {
                self.rewind(resume_from)?;
            }
            resume_from
        };
        #[cfg(test)]
        LOCAL_INCREMENTAL_PREFILLS.with(|count| count.set(count.get() + 1));
        NATIVE_SESSION_INCREMENTAL_PREFILL_TEST_HITS.fetch_add(1, AtomicOrdering::Relaxed);

        let new_tokens = &prompt_tokens[resume_from..];
        if new_tokens.is_empty() {
            bail!(
                "incremental generation requires at least one new token beyond the cached prefix"
            );
        }
        let device_loop_k = if custom_sampler.is_some() || chain.has_dynamic_passthrough() {
            0
        } else {
            self.device_token_loop_k()
        };
        let mut continuation = NativeLoopState {
            pending_tokens: new_tokens.to_vec(),
            device_loop_k,
            lookahead: std::collections::VecDeque::new(),
            staged: None,
        };
        let mut backend = NativeLoopAdapter {
            prompt_tokens,
            session: self,
            state: &mut continuation,
            resident,
        };
        let mut state = DecodeLoopState::new(
            prefix.cached_tokens(),
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        state.custom_sampler = custom_sampler;
        state.clock.prepare_prompt(prefix);
        crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            runtime,
            &mut backend,
            &mut state,
            prompt,
            GenerationRequest {
                control,
                options,
                chain,
                tokenizer,
                max_context: options.max_context,
            },
            staged_output_observer,
            callback,
            None,
        )
    }
}
