use super::*;

impl WorkflowRuntime {
    pub fn dflash_diagnostic(&self) -> Option<DFlashDiagnostic> {
        let contract = self.plan.speculative.as_ref()?;
        let SpeculativeProposalExecution::MaskedBlock {
            version,
            conditioning,
            outputs,
            draft_private_state,
            structure,
            ..
        } = &contract.proposal_execution
        else {
            return None;
        };
        Some(DFlashDiagnostic {
            version: version.clone(),
            proposer: contract.proposer.clone(),
            target: contract.target.clone(),
            target_hidden_sources: conditioning
                .sources
                .iter()
                .map(|source| format!("{}::{}", source.component, source.output))
                .collect(),
            max_proposal_width: contract.max_proposal_width,
            proposal_probabilities: outputs.proposal_probabilities.is_some()
                || matches!(
                    structure.as_ref(),
                    MaskedBlockStructure::SelectorConvolutionV1 { selector, .. }
                        if selector.conditional_probabilities_output.is_some()
                ),
            rollback_participants: contract.rollback_state.iter().cloned().collect(),
            draft_private_state: draft_private_state.iter().cloned().collect(),
            structure: match structure.as_ref() {
                MaskedBlockStructure::Base => "base",
                MaskedBlockStructure::SelectorConvolutionV1 { .. } => "selector_convolution_v1",
            },
            shared_batching_supported: false,
        })
    }

    /// Run the v1 DFlash flat-block algorithm as one runtime-owned generation
    /// transaction.
    ///
    /// The caller supplies a normal workflow request, not a target/proposer
    /// choreography.  Every tensor crossing the component boundary is found
    /// through the declaration: the target's semantic prompt-token binding,
    /// hidden-output provenance, state-service aliases, and immutable shared
    /// weights.  This is deliberately separate from chained, MTP, prompt
    /// lookup, and tree speculation; those proposal forms have different
    /// contracts and cannot be treated as a DFlash block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_dflash_generation(
        &self,
        request: super::super::PipelineGenerateRequest,
        tokenizer: Option<&nxrt_model_io::Tokenizer>,
        mut staged_output_observer: Option<&mut super::super::ToolCallStagedOutputObserver>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        allocation_scope: crate::ProcessorAllocationScope,
        prepared_policy: Option<super::super::token_policy::PreparedTokenPolicy>,
        text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<GenerateResult> {
        // These graph-native speculative drivers retain real execution and
        // token-policy semantics, but do not yet own complete llama physical-
        // forward/rate/verification receipts. Never turn them green merely
        // because an ordinary interpreted decoder gained instrumentation.
        crate::execution_metrics::uncovered_operation();

        let options = request.request.options.clone();
        let options = &options;
        self.require_execution_admitted()?;
        anyhow::ensure!(
            options.max_new_tokens > 0,
            "DFlash generation requires max_new_tokens to be positive"
        );
        let contract =
            self.plan.speculative.as_ref().context(
                "DFlash generation was selected but the package declares no speculation",
            )?;
        let plan = DFlashPlan::resolve(contract, &self.plan.workflow)?;
        let mut token_policy = prepared_policy;
        let publication_preparation = prepare_speculative_publication(
            tokenizer,
            options,
            &allocation_scope,
            text_execution.clone(),
            token_policy.as_ref(),
        )?;
        let sampling = !options.selects_greedily();
        if sampling {
            anyhow::ensure!(
                plan.has_sampling_probabilities(),
                "DFlash sampling requires a declared proposal probability distribution; refuse \
                 before proposer execution rather than mutating draft state with an \
                 unverifiable proposal"
            );
            if token_policy.is_none() {
                anyhow::ensure!(
                    options.top_p >= 1.0
                        && options.top_k == 0
                        && options.min_p == 0.0
                        && options.top_a == 0.0
                        && options.typical_p >= 1.0
                        && options.repetition_penalty <= 1.0
                        && options.frequency_penalty == 0.0
                        && options.presence_penalty == 0.0
                        && options.dry.is_none()
                        && options.mirostat.is_none()
                        && options.xtc.is_none()
                        && options.constraint.is_none()
                        && options.reasoning_budget.is_none(),
                    "DFlash sampling currently supports the exact unwarped target distribution \
                 only; processors require matching proposal-side transforms and are refused \
                 before transaction admission"
                );
            }
        }
        let control = request.generation_control.clone().unwrap_or_default();

        // Bind once, before any component executes.  `WorkflowExecutionPlan`
        // owns normal request/default/shape admission; taking the values before
        // its generic execute method is what keeps the DFlash component passes
        // inside this driver's transaction rather than committing an unrelated
        // workflow pass first.
        let (mut values, session_id, bound_version) =
            super::super::WorkflowExecutionPlan::new_dflash_driver(self, request)?
                .into_bound_values();
        // The specialized drive bypasses generic execute, so retain the same
        // named lease and checked version token before reading state or running
        // the first target/proposer forward.
        let _session_lease = session_id
            .as_deref()
            .map(|session| {
                super::super::workflow::SessionLeaseGuard::acquire(
                    &self.worker.session_leases,
                    session,
                )
            })
            .transpose()?;
        let mut version_advance = session_id
            .as_deref()
            .map(|session| self.prepare_session_version_advance(session, bound_version.as_ref().context("named DFlash binding lost its pre-admitted incarnation; rebuild the request before forwarding")?))
            .transpose()?;
        let mut state = plan.initial_state(&self.plan.workflow, &values)?;
        self.restore_dflash_session_state(&plan, session_id.as_deref(), &mut state)?;
        plan.install_state_inputs(&self.plan.workflow, &state, &mut values)?;

        let initial_tokens = values
            .get(
                plan.target_bindings
                    .get(&plan.target_tokens_input)
                    .expect("DFlash plan resolved the target token binding"),
            )
            .with_context(|| {
                format!(
                    "DFlash target '{}' has no bound prompt token input '{}'",
                    contract.target, plan.target_tokens_input
                )
            })?
            .to_vec_i64()?;
        anyhow::ensure!(
            !initial_tokens.is_empty(),
            "DFlash generation requires at least one prompt token"
        );
        let initial_shape = values
            .get(
                plan.target_bindings
                    .get(&plan.target_tokens_input)
                    .expect("DFlash plan resolved the target token binding"),
            )
            .expect("target token value was checked above")
            .shape()
            .to_vec();
        anyhow::ensure!(
            initial_shape.len() == 2 && initial_shape[0] == 1,
            "DFlash executes one request row in isolation; target prompt tokens have shape \
             {initial_shape:?}, expected [1, sequence]"
        );
        if options
            .max_context
            .is_some_and(|limit| initial_tokens.len() >= limit)
        {
            return finish_without_generation(
                staged_output_observer.as_deref_mut(),
                "DFlash initial context-limit boundary",
                FinishReason::Length,
                options,
                &allocation_scope,
                self.worker.next_turn_transaction_id(),
            );
        }
        let mut output_observer = if token_policy.is_some() {
            None
        } else {
            super::super::generation::GenerationOutputObserver::new(
                options,
                tokenizer,
                super::super::generation::OutputObservationMode::AcceptedPrefix,
                allocation_scope.clone(),
                text_execution.clone(),
            )
            .context("admit DFlash generation output controls")?
        };
        let mut turn = super::super::TurnTransaction::admit_runtime_participant(
            self.worker.next_turn_transaction_id(),
        );
        if let Some(observer) = staged_output_observer.as_deref_mut() {
            observer.begin_turn();
        }
        let mut context_start = i64::try_from(initial_tokens.len())
            .context("DFlash prompt length exceeds the absolute position type")?;
        let mut generated = Vec::with_capacity(options.max_new_tokens);
        let mut random = StdRng::seed_from_u64(options.seed.unwrap_or(0));
        let mut finish_reason = FinishReason::MaxTokens;
        let mut staged_block_traces = Vec::new();
        let mut staged_contract_executions = 0_u64;

        // The initial target invocation produces the hidden state that
        // conditions the first flat proposal.  It is real component execution,
        // not a caller-injected replacement for hidden features or logits.
        self.invoke_dflash_target(&plan, &mut values, &state, None)?;

        while generated.len() < options.max_new_tokens {
            if options
                .max_context
                .is_some_and(|limit| initial_tokens.len().saturating_add(generated.len()) >= limit)
            {
                finish_reason = FinishReason::Length;
                break;
            }
            let anchor = self.dflash_anchor_token(
                &plan,
                &values,
                options,
                &mut random,
                token_policy.as_mut().map(|policy| {
                    (
                        policy,
                        tokenizer.expect("prepared policy retains tokenizer"),
                    )
                }),
            )?;
            let remaining = options.max_new_tokens - generated.len();
            let remaining_context = options
                .max_context
                .map(|limit| limit.saturating_sub(initial_tokens.len() + generated.len()))
                .unwrap_or(remaining);
            let width = remaining
                .min(contract.max_proposal_width)
                .min(remaining_context);
            if width == 0 {
                finish_reason = FinishReason::Length;
                break;
            }
            let mode = if sampling {
                DFlashProposalMode::Sampling {
                    seed: random.random(),
                }
            } else {
                DFlashProposalMode::Greedy
            };
            let proposal_options = DFlashProposalOptions {
                anchor_token: anchor,
                width,
                context_start_position: context_start,
                mode,
                eos_token_ids: options
                    .eos_token_ids
                    .iter()
                    .map(|id| i64::from(*id))
                    .collect(),
            };

            // Snapshot every target, draft-private, recurrent, and token
            // context participant *before* the proposer or verifier can
            // advance one.  All error exits below resolve this same
            // transaction back to that complete baseline.
            let transaction = self.observe_dflash_block_checkpoint(
                &control,
                &mut turn,
                super::super::GenerationBoundary::BeforeProposer,
                self.begin_dflash_state_transaction(&state)?,
                &mut state,
            )?;
            let proposal = match self.propose_dflash(&values, proposal_options) {
                Ok(proposal) => proposal,
                Err(error) => {
                    let _ = self.abort_dflash_state_transaction(
                        transaction,
                        &mut state,
                        super::super::TurnAbortReason::ExecutionFailure,
                    );
                    let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                    return Err(error.context("DFlash proposer execution failed before commit"));
                }
            };
            let transaction = self.observe_dflash_block_checkpoint(
                &control,
                &mut turn,
                super::super::GenerationBoundary::AfterProposer,
                transaction,
                &mut state,
            )?;
            let mut block = Vec::with_capacity(proposal.tokens.len() + 1);
            block.push(anchor);
            block.extend_from_slice(&proposal.tokens);
            if let Err(error) = self.invoke_dflash_target(&plan, &mut values, &state, Some(&block))
            {
                let _ = self.abort_dflash_state_transaction(
                    transaction,
                    &mut state,
                    super::super::TurnAbortReason::ExecutionFailure,
                );
                let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                return Err(error.context("DFlash verifier execution failed before commit"));
            }
            let transaction = self.observe_dflash_block_checkpoint(
                &control,
                &mut turn,
                super::super::GenerationBoundary::AfterVerifier,
                transaction,
                &mut state,
            )?;
            // `invoke_dflash_target` updated the driver's SSA map in place.
            // Borrowing it through a separate binding makes the commit's
            // target-output provenance explicit and avoids any caller-provided
            // verifier logits or acceptance decision.
            let verification = if sampling {
                DFlashVerificationMode::Sampling {
                    temperature: options.temperature,
                }
            } else {
                DFlashVerificationMode::Greedy
            };
            let (acceptance, verification_rows) = match (|| {
                let acceptance = self.verify_dflash(
                    &values,
                    &proposal,
                    verification,
                    token_policy.as_mut().map(|policy| {
                        (
                            policy,
                            tokenizer.expect("prepared policy retains tokenizer"),
                        )
                    }),
                )?;
                let rows = actual_verification_rows(
                    values
                        .get(
                            plan.target_outputs
                                .get(&plan.outputs.verifier_logits.output)
                                .context("DFlash target has no actual verifier logits binding")?,
                        )
                        .context("DFlash target omitted its actual verification logits")?,
                )?;
                Ok::<_, anyhow::Error>((acceptance, rows))
            })() {
                Ok(acceptance) => acceptance,
                Err(error) => {
                    let _ = self.abort_dflash_state_transaction(
                        transaction,
                        &mut state,
                        super::super::TurnAbortReason::ExecutionFailure,
                    );
                    let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                    return Err(error.context("DFlash acceptance failed before commit"));
                }
            };
            if let Some(reason) = token_policy
                .as_ref()
                .and_then(|policy| policy.finish_reason())
            {
                finish_reason = reason;
            }
            let mut committed_path = Vec::with_capacity(acceptance.committed.len() + 1);
            committed_path.push(anchor);
            committed_path.extend_from_slice(&acceptance.committed);
            committed_path.truncate(remaining);
            if let Some(eos) = committed_path
                .iter()
                .position(|token| options.terminates(u32::try_from(*token).unwrap_or(u32::MAX)))
            {
                committed_path.truncate(eos + 1);
            }
            if let Some(limit) = output_observer.as_mut() {
                let observed = committed_path
                    .iter()
                    .map(|token| {
                        u32::try_from(*token)
                            .context("DFlash predicted token is outside the u32 domain")
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
                    .and_then(|tokens| limit.observe_prefix(tokenizer, &tokens, options));
                match observed {
                    Ok(accepted) => committed_path.truncate(accepted),
                    Err(error) => {
                        let mut error = error.context(
                            "DFlash generation output observation failed before state commit",
                        );
                        if let Err(rollback) = self.abort_dflash_state_transaction(
                            transaction,
                            &mut state,
                            super::super::TurnAbortReason::ExecutionFailure,
                        ) {
                            error = error.context(format!(
                                "restore DFlash output observer baseline failed: {rollback:#}"
                            ));
                        }
                        if let Err(abort) =
                            turn.abort(super::super::TurnAbortReason::ExecutionFailure)
                        {
                            error = error.context(format!(
                                "abort DFlash output observer turn failed: {abort:#}"
                            ));
                        }
                        return Err(error);
                    }
                }
                if let Some(reason) = limit.stop_reason() {
                    finish_reason = reason.finish_reason();
                }
            }
            let committed_drafts = acceptance
                .accepted
                .min(committed_path.len().saturating_sub(1));
            let committed_acceptance = DFlashAcceptance {
                accepted: committed_drafts,
                rejected_at: acceptance.rejected_at,
                committed: committed_path[1..].to_vec(),
            };

            // The verifier executed the entire candidate suffix. Re-run the
            // target from the admitted baseline on only the path that will
            // commit, including the anchor and correction/bonus. This makes
            // the next proposal consume hidden/state produced by committed
            // tokens, never by a rejected candidate row.
            if let Err(error) = self.invoke_dflash_target(
                &plan,
                &mut values,
                &transaction.baseline,
                Some(&committed_path),
            ) {
                let _ = self.abort_dflash_state_transaction(
                    transaction,
                    &mut state,
                    super::super::TurnAbortReason::ExecutionFailure,
                );
                let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                return Err(error
                    .context("DFlash accepted-path target reconditioning failed before commit"));
            }
            let transaction = self.observe_dflash_block_checkpoint(
                &control,
                &mut turn,
                super::super::GenerationBoundary::BeforeAcceptedPrefixCommit,
                transaction,
                &mut state,
            )?;
            if let Err(error) = self.commit_dflash_state_transaction(
                transaction,
                &mut state,
                &proposal,
                &values,
                &committed_acceptance,
                committed_path.len(),
            ) {
                let _ = turn.abort(super::super::TurnAbortReason::CommitFailure);
                return Err(error.context("DFlash accepted-prefix state commit failed"));
            }
            staged_block_traces.push(DFlashBlockTrace {
                verification_rows,
                conditioning: proposal.conditioning_trace.clone(),
                proposer_candidates: proposal.tokens.clone(),
                accepted: committed_acceptance.accepted,
                committed_tokens: committed_path.clone(),
            });

            for (port, value) in &proposal.proposer_outputs {
                if let Some(value_name) = plan.proposer_outputs.get(port) {
                    values.insert(value_name.clone(), clone_value(value)?);
                }
            }
            plan.install_state_inputs(&self.plan.workflow, &state, &mut values)?;
            context_start = context_start
                .checked_add(i64::try_from(committed_path.len()).context(
                    "DFlash committed path length does not fit the absolute position type",
                )?)
                .context("DFlash absolute position overflow")?;
            let mut observed_tokens = Vec::with_capacity(committed_path.len());
            for token in committed_path {
                let token = u32::try_from(token)
                    .context("DFlash verifier emitted a token outside the u32 token domain")?;
                generated.push(token);
                observed_tokens.push(token);
                if options.terminates(token) {
                    finish_reason = FinishReason::EosToken;
                    break;
                }
                if generated.len() == options.max_new_tokens {
                    break;
                }
            }
            if let Some(observer) = staged_output_observer.as_deref_mut() {
                let tokenizer = tokenizer
                    .context("DFlash tool-call observation requires the package tokenizer")?;
                observer
                    .observe_tokens(tokenizer, &observed_tokens)
                    .map_err(|error| {
                        let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                        anyhow::Error::new(error)
                            .context("DFlash staged tool-call observation failed before commit")
                    })?;
            }
            staged_contract_executions = staged_contract_executions.saturating_add(1);
            if matches!(
                finish_reason,
                FinishReason::EosToken
                    | FinishReason::IndentationLimit
                    | FinishReason::PredictionTimeLimit
                    | FinishReason::StopSequence { .. }
            ) {
                break;
            }
        }

        if let Some(output) = output_observer.as_mut() {
            if let Err(error) = output.finish(tokenizer, options) {
                let mut error =
                    error.context("finalize DFlash output controls before semantic commit");
                if let Err(abort) = turn.abort(super::super::TurnAbortReason::ExecutionFailure) {
                    error = error.context(format!(
                        "abort DFlash output finalization failed: {abort:#}"
                    ));
                }
                return Err(error);
            }
            if let Some(reason) = output.stop_reason() {
                finish_reason = reason.finish_reason();
            }
        }
        let result_tokens = crate::TokenIds::copy_from(
            allocation_scope.clone(),
            &generated,
            crate::ProcessorAllocationRole::Output,
        )?;
        let text = match tokenizer {
            Some(tokenizer) => crate::canonical_decode_bound::generation_text(
                tokenizer,
                &generated,
                options,
                crate::publication_decoder::PublicationContext {
                    scope: &allocation_scope,
                    prepared: publication_preparation.as_ref(),
                },
            )?,
            None => crate::Utf8Text::empty(),
        };
        let fragments = (callback.is_some() || options.response_projection.is_some())
            .then(|| {
                crate::canonical_decode_bound::fragments(
                    tokenizer,
                    result_tokens.clone(),
                    &options.effective_preserved_tokens(),
                    crate::publication_decoder::PublicationContext {
                        scope: &allocation_scope,
                        prepared: publication_preparation.as_ref(),
                    },
                )
            })
            .transpose()?;
        let (channels, channel_fragments) = if options.response_projection.is_some() {
            crate::text_publication::project_result(
                options,
                generated.len(),
                fragments
                    .as_ref()
                    .context("DFlash declared channels require prepared raw fragments")?,
                text.as_str(),
                &allocation_scope,
                &finish_reason,
            )?
        } else {
            (None, crate::ChannelTextFragments::default())
        };
        if let Some(observer) = staged_output_observer.as_deref_mut()
            && matches!(
                observer
                    .finish("DFlash semantic commit", Some(&finish_reason))
                    .map_err(|error| {
                        let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                        anyhow::Error::new(error)
                            .context("validate DFlash tool protocol before semantic commit")
                    })?,
                super::super::StagedOutputObservation::TerminalComplete(_)
            )
            && !finish_reason.permits_incomplete_channel()
        {
            finish_reason = FinishReason::ToolCalls;
        }
        match control.begin_commit() {
            Ok(true) => {}
            Ok(false) => {
                let outcome = turn.abort(super::super::TurnAbortReason::Cancellation)?;
                return Err(anyhow::Error::new(DFlashGenerationCancelled {
                    boundary: super::super::GenerationBoundary::BeforeSemanticCommit,
                    outcome,
                }));
            }
            Err(error) => {
                let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                return Err(
                    error.context("DFlash generation checkpoint failed before semantic commit")
                );
            }
        }
        if let Err(error) = self.commit_dflash_session_state(&plan, session_id.as_deref(), &state) {
            control.abort_commit();
            let _ = turn.abort(super::super::TurnAbortReason::CommitFailure);
            return Err(error.context("DFlash semantic state commit failed"));
        }
        for _ in 0..staged_contract_executions {
            self.record_contract_execution(
                nxrt_metadata::decoder_workflow::SPECULATIVE_BLOCK_CONTRACT,
            );
        }
        *self.worker.last_dflash_block_traces.borrow_mut() = staged_block_traces;
        turn.commit_runtime_participant()?;
        if let Some(version) = version_advance.take() {
            version.commit();
        }
        if let Some(observer) = staged_output_observer.as_deref_mut() {
            observer.commit_turn();
        }
        control.finish_commit();
        let result = GenerateResult {
            channels,
            channel_fragments,
            timings: None,
            retained_cache_tokens: 0,
            text_fragments: fragments.unwrap_or_default(),
            preserved_tokens: options.effective_preserved_tokens(),
            text,
            token_ids: result_tokens,
            finish_reason,
            tool_calls: staged_output_observer
                .as_deref()
                .map(super::super::ToolCallStagedOutputObserver::committed_calls)
                .unwrap_or_default(),
            prefix_cache_hit_len: 0,
            logprobs: None,
            budget_cap: None,
        };
        super::super::generation::deliver_committed(result, callback, Some(&control))
    }

    pub(super) fn observe_dflash_block_checkpoint(
        &self,
        control: &super::super::GenerationControl,
        turn: &mut super::super::TurnTransaction,
        boundary: super::super::GenerationBoundary,
        transaction: DFlashStateTransaction,
        state: &mut PipelineTensors,
    ) -> anyhow::Result<DFlashStateTransaction> {
        match control.observe(boundary) {
            Ok(false) => Ok(transaction),
            Ok(true) => {
                let _ = self.abort_dflash_state_transaction(
                    transaction,
                    state,
                    super::super::TurnAbortReason::Cancellation,
                );
                let outcome = turn.abort(super::super::TurnAbortReason::Cancellation)?;
                Err(anyhow::Error::new(DFlashGenerationCancelled {
                    boundary,
                    outcome,
                }))
            }
            Err(error) => {
                let _ = self.abort_dflash_state_transaction(
                    transaction,
                    state,
                    super::super::TurnAbortReason::ExecutionFailure,
                );
                let _ = turn.abort(super::super::TurnAbortReason::ExecutionFailure);
                Err(error.context(format!("DFlash generation checkpoint failed {boundary}")))
            }
        }
    }

    /// Seed transaction-local DFlash participants from the committed workflow
    /// session.  Invocation-scoped state deliberately keeps its declared
    /// request initializer; a session cell replaces that seed only after a
    /// complete value has been captured under the exact `(session, cell)`
    /// identity.
    pub(super) fn restore_dflash_session_state(
        &self,
        plan: &DFlashPlan<'_>,
        session_id: Option<&str>,
        state: &mut PipelineTensors,
    ) -> anyhow::Result<()> {
        let Some(session_id) = session_id else {
            return Ok(());
        };
        let committed = self.worker.session_state.borrow();
        for cell in &plan.contract.rollback_state {
            if self
                .plan
                .workflow
                .state
                .get(cell)
                .is_some_and(|state| state.scope == nxrt_metadata::WorkflowStateScope::Session)
                && let Some(value) = committed.get_cell(session_id, cell)
            {
                state.insert(cell.clone(), clone_value(value)?);
            }
        }
        Ok(())
    }

    /// Publish every session-scoped DFlash participant as one all-or-nothing
    /// map update after the complete turn has succeeded.  All cloning and map
    /// reservation happens first, leaving the final inserts infallible; an
    /// execution/cancellation error earlier in the drive therefore leaves the
    /// exact S3 baseline untouched.
    pub(super) fn commit_dflash_session_state(
        &self,
        plan: &DFlashPlan<'_>,
        session_id: Option<&str>,
        state: &PipelineTensors,
    ) -> anyhow::Result<()> {
        let Some(session_id) = session_id else {
            return Ok(());
        };
        let scope = &self.worker.session_allocation_scope;
        let mut writes = super::super::session_tables::StagedSessionWrites::new(scope);
        for cell in plan.contract.rollback_state.iter().filter(|cell| {
            self.plan
                .workflow
                .state
                .get(*cell)
                .is_some_and(|state| state.scope == nxrt_metadata::WorkflowStateScope::Session)
        }) {
            let value = state.get(cell).with_context(|| {
                format!("DFlash commit has no transaction-local state '{cell}'")
            })?;
            writes.push(
                super::super::session_tables::PreparedSessionKey::cell(scope, session_id, cell)?,
                super::super::WorkflowStateValue::capture(value, scope)?,
            )?;
        }
        self.worker
            .session_state
            .borrow_mut()
            .prepare(writes)?
            .publish();
        Ok(())
    }

    /// Invoke the declared target graph for the current context or a verifier
    /// block and install every declared output under its workflow SSA binding.
    pub(super) fn invoke_dflash_target(
        &self,
        plan: &DFlashPlan<'_>,
        values: &mut PipelineTensors,
        state: &PipelineTensors,
        block: Option<&[i64]>,
    ) -> anyhow::Result<()> {
        let mut owned = Vec::new();
        for (port, value_name) in &plan.target_bindings {
            let value =
                if port == &plan.target_tokens_input {
                    match block {
                    Some(tokens) => Value::from_slice_i64(
                        tokens,
                        &[1, i64::try_from(tokens.len()).context(
                            "DFlash verifier block length does not fit the target tensor shape",
                        )?],
                    )?,
                    None => clone_value(values.get(value_name).with_context(|| {
                        format!(
                            "DFlash target input '{port}' references unavailable workflow value \
                             '{value_name}'"
                        )
                    })?)?,
                }
                } else if let Some(cell) =
                    plan.state_for_component_input(&self.plan.workflow, &plan.contract.target, port)
                {
                    clone_value(state.get(cell).with_context(|| {
                        format!(
                            "DFlash target input '{port}' reads rollback state '{cell}', which is \
                         unavailable"
                        )
                    })?)?
                } else {
                    clone_value(values.get(value_name).with_context(|| {
                        format!(
                            "DFlash target input '{port}' references unavailable workflow value \
                         '{value_name}'"
                        )
                    })?)?
                };
            owned.push((port.clone(), value));
        }
        let input_refs = owned
            .iter()
            .map(|(port, value)| (port.as_str(), value))
            .collect::<Vec<_>>();
        let produced = self
            .invoke_component_values(
                &plan.contract.target,
                &input_refs,
                &plan.target_outputs,
                &std::collections::HashMap::new(),
                1,
            )
            .with_context(|| format!("invoke DFlash target '{}'", plan.contract.target))?;
        for (port, value) in produced {
            let value_name = plan.target_outputs.get(&port).with_context(|| {
                format!(
                    "DFlash target '{}' produced undeclared output '{port}'",
                    plan.contract.target
                )
            })?;
            values.insert(value_name.clone(), value);
        }
        Ok(())
    }

    pub(super) fn dflash_anchor_token(
        &self,
        plan: &DFlashPlan<'_>,
        values: &PipelineTensors,
        options: &GenerateOptions,
        rng: &mut StdRng,
        policy: Option<(
            &mut super::super::token_policy::PreparedTokenPolicy,
            &nxrt_model_io::Tokenizer,
        )>,
    ) -> anyhow::Result<i64> {
        let value_name = plan
            .target_outputs
            .get(&plan.outputs.verifier_logits.output)
            .with_context(|| {
                format!(
                    "DFlash target logits {}::{} have no workflow binding",
                    plan.outputs.verifier_logits.component, plan.outputs.verifier_logits.output
                )
            })?;
        let logits = values.get(value_name).with_context(|| {
            format!("DFlash target did not produce declared logits value '{value_name}'")
        })?;
        let shape = logits.shape();
        anyhow::ensure!(
            shape.len() == 3 && shape[0] == 1 && shape[1] > 0 && shape[2] > 0,
            "DFlash target logits have shape {shape:?}; expected [1, sequence, vocabulary]"
        );
        let vocabulary =
            usize::try_from(shape[2]).context("DFlash target vocabulary extent is negative")?;
        let data = logits.to_vec_f32_lossy()?;
        let start = data
            .len()
            .checked_sub(vocabulary)
            .context("DFlash target logits omit their final token distribution")?;
        if let Some((policy, tokenizer)) = policy {
            let target = policy.process_target(&data[start..])?;
            let token = if options.selects_greedily() {
                target.greedy_token()
            } else {
                u32::try_from(sample_probability_row(
                    target.probabilities(),
                    rng.random(),
                )?)
                .context("DFlash anchor exceeds TokenId")?
            };
            policy.commit_accepted(target, token, tokenizer)?;
            return Ok(i64::from(token));
        }
        if options.selects_greedily() {
            Ok(crate::sampling::sample_greedy(&data[start..]) as i64)
        } else {
            Ok(
                sample_probability_row(&softmax(&data[start..], options.temperature), rng.random())?
                    as i64,
            )
        }
    }
}
