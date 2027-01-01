use super::*;

pub(super) struct CandidateTreeWorkflowHost<'a> {
    pub(super) runtime: &'a WorkflowRuntime,
    pub(super) plan: CandidateTreeExecutionPlan,
    pub(super) contract: &'a SpeculativeContract,
    pub(super) options: &'a GenerateOptions,
    pub(super) tokenizer: Option<&'a nxrt_model_io::Tokenizer>,
    pub(super) control: super::super::GenerationControl,
    pub(super) rng: StdRng,
    pub(super) token_policy: Option<super::super::token_policy::PreparedTokenPolicy>,
    pub(super) turn_identity: Option<(
        super::super::TurnTransactionId,
        super::super::TurnBaselineId,
    )>,
    pub(super) candidate_state: Option<PipelineTensors>,
    pub(super) pending: Option<PendingCandidateTree>,
    pub(super) generated: Vec<u32>,
    pub(super) authoritative_tokens: Vec<u32>,
    pub(super) traces: Vec<CandidateTreeBlockTrace>,
    pub(super) blocks: u64,
    pub(super) finish_reason: FinishReason,
    pub(super) text: crate::Utf8Text,
    pub(super) channels: Option<crate::ResponseChannels>,
    pub(super) channel_fragments: crate::ChannelTextFragments,
    pub(super) token_text: Option<crate::TokenTextFragments>,
    pub(super) result_tokens: crate::TokenIds,
    pub(super) allocation_scope: crate::ProcessorAllocationScope,
    pub(super) publication_preparation:
        Option<std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
    pub(super) replay_callbacks: bool,
    pub(super) commit_started: bool,
    pub(super) loop_stop: Option<super::super::GenerationStopReason>,
    pub(super) staged_output_observer: Option<&'a mut super::super::ToolCallStagedOutputObserver>,
    pub(super) staged_output_finalized: bool,
    pub(super) output_observer: Option<super::super::generation::GenerationOutputObserver>,
}

impl CandidateTreeWorkflowHost<'_> {
    pub(super) fn transaction_outcome(
        &self,
        reason: super::super::TurnAbortReason,
    ) -> super::super::TurnTransactionOutcome {
        let (transaction, baseline) = self
            .turn_identity
            .expect("candidate-tree host observes boundaries only after turn admission");
        super::super::TurnTransactionOutcome::AbortToBaseline {
            transaction,
            baseline,
            reason,
            streams: Vec::new(),
        }
    }

    pub(super) fn observe(&self, boundary: super::super::GenerationBoundary) -> anyhow::Result<()> {
        match self.control.observe(boundary) {
            Ok(false) => Ok(()),
            Ok(true) => Err(anyhow::Error::new(CandidateTreeGenerationCancelled {
                boundary,
                outcome: self.transaction_outcome(super::super::TurnAbortReason::Cancellation),
            })),
            Err(error) => Err(error.context(format!(
                "candidate-tree generation checkpoint failed {boundary}"
            ))),
        }
    }

    pub(super) fn context_value(context: &[i64]) -> anyhow::Result<Value> {
        Ok(Value::from_slice_i64(
            context,
            &[
                1,
                i64::try_from(context.len())
                    .context("candidate-tree context length exceeds i64")?,
            ],
        )?)
    }

    pub(super) fn ensure_candidate_state(
        &mut self,
        values: &PipelineTensors,
    ) -> anyhow::Result<()> {
        if self.candidate_state.is_none() {
            self.candidate_state = Some(
                self.plan
                    .initial_state(&self.runtime.plan.workflow, values)?,
            );
        }
        Ok(())
    }

    pub(super) fn finalize_staged_output(&mut self, boundary: &'static str) -> anyhow::Result<()> {
        if self.staged_output_finalized {
            return Ok(());
        }
        if let Some(output) = self.output_observer.as_mut() {
            output
                .finish(self.tokenizer, self.options)
                .with_context(|| {
                    format!("finalize candidate-tree output controls at {boundary}")
                })?;
            if let Some(reason) = output.stop_reason() {
                self.finish_reason = reason.finish_reason();
                self.loop_stop = Some(reason.clone());
            }
        }
        if let Some(stop) = finalize_candidate_staged_output(
            self.staged_output_observer.as_deref_mut(),
            boundary,
            &self.finish_reason,
        )? {
            self.finish_reason = stop.finish_reason();
            self.loop_stop = Some(stop);
        }
        self.staged_output_finalized = true;
        Ok(())
    }

    pub(super) fn invoke_proposer(
        &mut self,
        context: Vec<i64>,
        values: &mut PipelineTensors,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.pending.is_none(),
            "candidate-tree proposer at {} was entered twice before target {} completed the \
             admitted verification seam",
            self.plan.proposer_path,
            self.plan.target_path
        );
        anyhow::ensure!(
            self.generated.len() < self.options.max_new_tokens,
            "candidate-tree proposer at {} was entered after the request's max_new_tokens budget \
             was exhausted; make the authored loop condition false before re-entering the seam",
            self.plan.proposer_path
        );
        if self
            .options
            .max_context
            .is_some_and(|limit| context.len() >= limit)
        {
            anyhow::bail!(
                "candidate-tree proposer at {} was entered with context length {}, which already \
                 reaches max_context {}; make the authored loop zero-trip at the context bound",
                self.plan.proposer_path,
                context.len(),
                self.options.max_context.unwrap_or_default()
            );
        }
        self.ensure_candidate_state(values)?;
        self.observe(super::super::GenerationBoundary::BeforeProposer)?;
        let context_value = Self::context_value(&context)?;
        let empty_accepted = Value::from_slice_i64(&[], &[1, 0])?;
        self.runtime.invoke_candidate_tree_component(
            &self.plan,
            &self.contract.proposer,
            &context_value,
            None,
            &empty_accepted,
            self.candidate_state
                .as_ref()
                .expect("candidate-tree state was initialized"),
            values,
        )?;
        self.observe(super::super::GenerationBoundary::AfterProposer)?;
        let tree = self
            .runtime
            .decode_runtime_candidate_tree(&self.plan, values)?;
        self.pending = Some(PendingCandidateTree { context, tree });
        Ok(())
    }

    pub(super) fn clone_values(values: &PipelineTensors) -> anyhow::Result<PipelineTensors> {
        values
            .iter()
            .map(|(name, value)| Ok((name.clone(), crate::decode::clone_value(value)?)))
            .collect()
    }

    pub(super) fn accepted_state_updates(
        &self,
        component: &str,
        values: &PipelineTensors,
    ) -> anyhow::Result<Vec<(String, String, Value)>> {
        let outputs = if component == self.plan.proposer {
            &self.plan.proposer_outputs
        } else {
            &self.plan.target_outputs
        };
        let mut updates = Vec::new();
        for cell in &self.plan.rollback_state {
            let Some(alias) = self
                .plan
                .state_alias(&self.runtime.plan.workflow, component, cell)
            else {
                continue;
            };
            let Some(port) = alias.output.as_deref() else {
                continue;
            };
            let binding = outputs.get(port).with_context(|| {
                format!(
                    "candidate-tree state '{cell}' output port '{component}::{port}' has no \
                     admitted SSA binding"
                )
            })?;
            let value = crate::decode::clone_value(values.get(binding).with_context(|| {
                format!(
                    "candidate-tree accepted-path recomputation did not produce state '{cell}' \
                     binding '{binding}'"
                )
            })?)?;
            updates.push((cell.clone(), binding.clone(), value));
        }
        Ok(updates)
    }

    pub(super) fn recompute_accepted_state(
        &mut self,
        context: &[i64],
        accepted: &[u32],
        tree: &RuntimeCandidateTree,
        values: &mut PipelineTensors,
    ) -> anyhow::Result<()> {
        let context = Self::context_value(context)?;
        let accepted_i64 = accepted.iter().copied().map(i64::from).collect::<Vec<_>>();
        let accepted_value = Value::from_slice_i64(
            &accepted_i64,
            &[
                1,
                i64::try_from(accepted_i64.len())
                    .context("candidate-tree accepted path length exceeds i64")?,
            ],
        )?;
        let state = self
            .candidate_state
            .as_ref()
            .expect("candidate-tree state was initialized");

        let mut target_values = Self::clone_values(values)?;
        self.runtime.invoke_candidate_tree_component(
            &self.plan,
            &self.contract.target,
            &context,
            Some(tree),
            &accepted_value,
            state,
            &mut target_values,
        )?;
        let target_updates = self.accepted_state_updates(&self.contract.target, &target_values)?;

        let mut proposer_values = Self::clone_values(values)?;
        let empty_accepted = Value::from_slice_i64(&[], &[1, 0])?;
        self.runtime.invoke_candidate_tree_component(
            &self.plan,
            &self.contract.proposer,
            &context,
            None,
            &empty_accepted,
            state,
            &mut proposer_values,
        )?;
        let proposer_updates =
            self.accepted_state_updates(&self.contract.proposer, &proposer_values)?;

        let candidate_state = self
            .candidate_state
            .as_mut()
            .expect("candidate-tree state was initialized");
        for (cell, binding, value) in proposer_updates.into_iter().chain(target_updates) {
            candidate_state.insert(cell, crate::decode::clone_value(&value)?);
            values.insert(binding, value);
        }
        values.insert(self.plan.accepted_path_binding.clone(), accepted_value);
        Ok(())
    }

    pub(super) fn complete_target(
        &mut self,
        values: &mut PipelineTensors,
    ) -> anyhow::Result<Vec<i64>> {
        let pending = self.pending.take().with_context(|| {
            format!(
                "candidate-tree target at {} ran without proposer {} at {} on the same authored \
                 control path",
                self.plan.target_path, self.contract.proposer, self.plan.proposer_path
            )
        })?;
        let context_value = Self::context_value(&pending.context)?;
        let empty_accepted = Value::from_slice_i64(&[], &[1, 0])?;
        self.runtime.invoke_candidate_tree_component(
            &self.plan,
            &self.contract.target,
            &context_value,
            Some(&pending.tree),
            &empty_accepted,
            self.candidate_state
                .as_ref()
                .expect("candidate-tree state was initialized"),
            values,
        )?;
        let verification_rows = actual_verification_rows(
            values
                .get(&self.plan.target_logits_value)
                .context("candidate target omitted its declared physical verification logits")?,
        )?;
        self.observe(super::super::GenerationBoundary::AfterVerifier)?;
        let outcome = if let Some(policy) = self.token_policy.as_mut() {
            self.runtime.verify_candidate_tree_processed(
                &self.plan,
                &pending.tree.tree,
                values,
                policy,
                self.tokenizer
                    .context("candidate-tree runtime processors lost their admitted tokenizer")?,
                &mut self.rng,
                self.options.selects_greedily(),
            )?
        } else if self.options.selects_greedily() {
            self.runtime
                .verify_candidate_tree_greedy(&self.plan, &pending.tree.tree, values)?
        } else {
            self.runtime.verify_candidate_tree_sampling(
                &self.plan,
                &pending.tree.tree,
                values,
                &mut self.rng,
            )?
        };
        if let Some(reason) = self
            .token_policy
            .as_ref()
            .and_then(|policy| policy.finish_reason())
        {
            self.finish_reason = reason;
        }
        let remaining = self
            .options
            .max_new_tokens
            .saturating_sub(self.generated.len());
        let remaining_context = self
            .options
            .max_context
            .map(|limit| limit.saturating_sub(pending.context.len()))
            .unwrap_or(remaining);
        let mut committed = outcome
            .tokens
            .into_iter()
            .take(remaining.min(remaining_context))
            .collect::<Vec<_>>();
        if let Some(eos) = committed
            .iter()
            .position(|token| self.options.terminates(*token))
        {
            committed.truncate(eos + 1);
            self.finish_reason = FinishReason::EosToken;
        }
        anyhow::ensure!(
            !committed.is_empty(),
            "candidate-tree target at {} produced no token within the request budget/context; \
             the authored control path must not enter the seam after it becomes zero-trip",
            self.plan.target_path
        );
        if let Some(limit) = self.output_observer.as_mut() {
            let accepted = limit.observe_prefix(self.tokenizer, &committed, self.options)?;
            committed.truncate(accepted);
            if let Some(reason) = limit.stop_reason() {
                self.finish_reason = reason.finish_reason();
            }
        }
        let mut accepted_context = pending.context.clone();
        accepted_context.extend(committed.iter().copied().map(i64::from));
        self.recompute_accepted_state(&accepted_context, &committed, &pending.tree, values)?;
        self.traces.push(CandidateTreeBlockTrace {
            verification_rows,
            candidates: pending
                .tree
                .tree
                .nodes()
                .iter()
                .map(|node| node.token)
                .collect(),
            parents: pending
                .tree
                .tree
                .nodes()
                .iter()
                .map(|node| node.parent)
                .collect(),
            accepted_nodes: outcome.nodes,
            committed_tokens: committed.clone(),
        });
        self.generated.extend_from_slice(&committed);
        self.blocks = self.blocks.saturating_add(1);
        if let Some(observer) = self.staged_output_observer.as_deref_mut() {
            let tokenizer = self.tokenizer.context(
                "candidate-tree tool-call observation requires the package tokenizer before commit",
            )?;
            observer
                .observe_tokens(tokenizer, &committed)
                .map_err(|error| {
                    anyhow::Error::new(error).context(
                        "candidate-tree staged tool-call observation failed before semantic commit",
                    )
                })?;
        }
        let loop_stop = if let Some(reason) = self
            .token_policy
            .as_ref()
            .and_then(|policy| policy.stop_reason())
        {
            Some(reason)
        } else if let Some(reason) = self
            .output_observer
            .as_ref()
            .and_then(|observer| observer.stop_reason())
        {
            Some(reason.clone())
        } else if self.finish_reason == FinishReason::EosToken {
            Some(super::super::GenerationStopReason::EosCommitted)
        } else if self.generated.len() >= self.options.max_new_tokens {
            Some(super::super::GenerationStopReason::BudgetExhausted)
        } else if self
            .options
            .max_context
            .is_some_and(|limit| accepted_context.len() >= limit)
        {
            self.finish_reason = FinishReason::Length;
            Some(super::super::GenerationStopReason::ContextExhausted)
        } else {
            None
        };
        self.loop_stop = loop_stop;
        if self.loop_stop.is_some() {
            self.finalize_staged_output("candidate-tree terminal generation boundary")?;
        }
        Ok(accepted_context)
    }

    pub(super) fn execute_target(&mut self, values: &mut PipelineTensors) -> anyhow::Result<()> {
        let mut context = self.complete_target(values)?;
        if self.plan.execution_mode == CandidateTreeExecutionMode::DrainAtSeam {
            while self.generated.len() < self.options.max_new_tokens
                && self.loop_stop.is_none()
                && !self
                    .options
                    .max_context
                    .is_some_and(|limit| context.len() >= limit)
            {
                self.invoke_proposer(context, values)?;
                context = self.complete_target(values)?;
            }
            if self.loop_stop.is_none()
                && self
                    .options
                    .max_context
                    .is_some_and(|limit| context.len() >= limit)
                && self.generated.len() < self.options.max_new_tokens
            {
                self.finish_reason = FinishReason::Length;
            }
            let all_tokens = self
                .generated
                .iter()
                .copied()
                .map(i64::from)
                .collect::<Vec<_>>();
            values.insert(
                self.plan.accepted_path_binding.clone(),
                Value::from_slice_i64(
                    &all_tokens,
                    &[
                        1,
                        i64::try_from(all_tokens.len())
                            .context("candidate-tree accepted path length exceeds i64")?,
                    ],
                )?,
            );
        }
        Ok(())
    }
}

impl super::super::workflow::WorkflowNodeHost for CandidateTreeWorkflowHost<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        &[]
    }

    fn hosts_invocation(
        &self,
        component: &str,
        inputs: &std::collections::BTreeMap<String, String>,
        outputs: &std::collections::BTreeMap<String, String>,
    ) -> bool {
        (component == self.plan.proposer
            && inputs == &self.plan.proposer_bindings
            && outputs == &self.plan.proposer_outputs)
            || (component == self.plan.target
                && inputs == &self.plan.target_bindings
                && outputs == &self.plan.target_outputs)
    }

    fn begin_turn(&mut self, turn: &super::super::TurnTransaction) -> anyhow::Result<()> {
        self.turn_identity = Some((turn.id(), turn.baseline_id()));
        if let Some(observer) = self.staged_output_observer.as_deref_mut() {
            observer.begin_turn();
        }
        Ok(())
    }

    fn observe_boundary(
        &mut self,
        boundary: super::super::GenerationBoundary,
    ) -> anyhow::Result<()> {
        self.observe(boundary)
    }

    fn before_turn_commit(&mut self, _turn: &super::super::TurnTransaction) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.pending.is_none(),
            "candidate-tree proposer at {} executed without its target at {}; the generic \
             workflow cannot commit a half-entered verification seam",
            self.plan.proposer_path,
            self.plan.target_path
        );
        anyhow::ensure!(
            self.authoritative_tokens == self.generated,
            "candidate-tree canonical generated-token output '{}' at {:?} diverged from the \
             committed accepted-path record before semantic commit; the authored S4 emit must \
             publish every accepted token exactly once",
            self.plan.token_output_authority.output(),
            self.plan.token_output_authority
        );
        self.observe(super::super::GenerationBoundary::BeforeAcceptedPathCommit)?;
        self.result_tokens = crate::TokenIds::copy_from(
            self.allocation_scope.clone(),
            &self.authoritative_tokens,
            crate::ProcessorAllocationRole::Output,
        )?;
        self.text = match self.tokenizer {
            Some(tokenizer) => crate::canonical_decode_bound::generation_text(
                tokenizer,
                &self.authoritative_tokens,
                self.options,
                crate::publication_decoder::PublicationContext {
                    scope: &self.allocation_scope,
                    prepared: self.publication_preparation.as_ref(),
                },
            )?,
            None => crate::Utf8Text::empty(),
        };
        if self.replay_callbacks || self.options.response_projection.is_some() {
            self.token_text = Some(crate::canonical_decode_bound::fragments(
                self.tokenizer,
                self.result_tokens.clone(),
                &self.options.effective_preserved_tokens(),
                crate::publication_decoder::PublicationContext {
                    scope: &self.allocation_scope,
                    prepared: self.publication_preparation.as_ref(),
                },
            )?);
        }
        if self.options.response_projection.is_some() {
            (self.channels, self.channel_fragments) = crate::text_publication::project_result(
                self.options,
                self.authoritative_tokens.len(),
                self.token_text
                    .as_ref()
                    .context("candidate-tree declared channels require prepared raw fragments")?,
                self.text.as_str(),
                &self.allocation_scope,
                &self.finish_reason,
            )?;
        }
        self.finalize_staged_output("candidate-tree semantic commit")?;
        match self.control.begin_commit() {
            Ok(true) => {
                self.commit_started = true;
                Ok(())
            }
            Ok(false) => Err(anyhow::Error::new(CandidateTreeGenerationCancelled {
                boundary: super::super::GenerationBoundary::BeforeSemanticCommit,
                outcome: self.transaction_outcome(super::super::TurnAbortReason::Cancellation),
            })),
            Err(error) => {
                Err(error.context("candidate-tree checkpoint failed before semantic commit"))
            }
        }
    }

    fn loop_host_outcome(&self) -> WorkflowLoopHostOutcome {
        self.loop_stop.clone().map_or(
            WorkflowLoopHostOutcome::Continue,
            WorkflowLoopHostOutcome::Stop,
        )
    }

    fn turn_committed(&mut self, _outcome: super::super::TurnTransactionOutcome) {
        if let Some(observer) = self.staged_output_observer.as_deref_mut() {
            observer.commit_turn();
        }
        if self.commit_started {
            self.control.finish_commit();
        }
    }

    fn turn_aborted(&mut self, _outcome: super::super::TurnTransactionOutcome) {
        if let Some(observer) = self.staged_output_observer.as_deref_mut() {
            observer.abort_turn();
        }
        self.control.abort_commit();
    }

    fn observe_staged_generation_tokens(
        &mut self,
        tokens: &[crate::TokenId],
    ) -> anyhow::Result<()> {
        self.authoritative_tokens.extend_from_slice(tokens);
        anyhow::ensure!(
            self.generated.starts_with(&self.authoritative_tokens),
            "candidate-tree canonical generated-token output '{}' at {:?} emitted tokens that \
             are not the committed accepted-path record",
            self.plan.token_output_authority.output(),
            self.plan.token_output_authority
        );
        Ok(())
    }

    fn execute_contract_node(
        &mut self,
        request: super::super::workflow::WorkflowNodeRequest<'_>,
    ) -> anyhow::Result<bool> {
        if request.component == self.plan.proposer {
            let context_binding = request
                .inputs
                .get(&self.plan.proposer_context_input)
                .expect("candidate-tree plan resolved proposer context binding");
            let context = request
                .values
                .get(context_binding)
                .with_context(|| {
                    format!(
                        "candidate-tree proposer context binding '{context_binding}' is \
                         unavailable at {}",
                        self.plan.proposer_path
                    )
                })?
                .to_vec_i64()?;
            self.invoke_proposer(context, request.values)?;
            return Ok(true);
        }
        if request.component == self.plan.target {
            self.execute_target(request.values)?;
            return Ok(true);
        }
        Ok(false)
    }
}

pub(super) fn probability_or_logits_rows(
    value: &Value,
    expected_rows: usize,
    authority: &str,
    probabilities: bool,
) -> anyhow::Result<Vec<Vec<f32>>> {
    anyhow::ensure!(
        matches!(
            value.dtype(),
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        ),
        "candidate-tree {authority} have {:?}; expected float16, bfloat16, or float32",
        value.dtype()
    );
    let shape = value.shape();
    anyhow::ensure!(
        shape.len() == 3 && shape[0] == 1 && shape[1] >= 0 && shape[2] > 0,
        "candidate-tree {authority} have shape {shape:?}; expected \
         [1, tree_nodes_plus_anchor, vocabulary]"
    );
    let rows = usize::try_from(shape[1]).context("candidate-tree row extent is negative")?;
    let vocabulary =
        usize::try_from(shape[2]).context("candidate-tree vocabulary extent is negative")?;
    anyhow::ensure!(
        rows == expected_rows,
        "candidate-tree {authority} have {rows} rows, but flattened path ordering requires \
         exactly {expected_rows}: anchor row 0 followed by one row per proposer node"
    );
    let data = value.to_vec_f32_lossy()?;
    let rows = data
        .chunks_exact(vocabulary)
        .enumerate()
        .map(|(row, values)| {
            anyhow::ensure!(
                values.iter().all(|value| value.is_finite()),
                "candidate-tree {authority} row {row} contains a non-finite value"
            );
            if probabilities {
                anyhow::ensure!(
                    values.iter().all(|value| *value >= 0.0),
                    "candidate-tree {authority} row {row} contains a negative probability"
                );
                let total = values.iter().sum::<f32>();
                anyhow::ensure!(
                    (total - 1.0).abs() <= 1e-4,
                    "candidate-tree {authority} row {row} sums to {total}, expected 1"
                );
            }
            Ok(values.to_vec())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(
        rows.len() == expected_rows,
        "candidate-tree {authority} payload length does not match its declared axes"
    );
    Ok(rows)
}
