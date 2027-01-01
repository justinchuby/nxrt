use super::*;

impl WorkflowRuntime {
    /// Execute canonical candidate-tree generation through one transaction
    /// authority. Component outputs remain provisional until accepted-path
    /// recomputation and the complete state/effect/output write set commit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_candidate_tree_generation(
        &self,
        request: super::super::PipelineGenerateRequest,
        tokenizer: Option<&nxrt_model_io::Tokenizer>,
        staged_output_observer: Option<&mut super::super::ToolCallStagedOutputObserver>,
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
            "candidate-tree generation requires max_new_tokens to be positive"
        );
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("candidate-tree generation was selected without a speculative contract")?;
        let plan = self
            .plan
            .execution_admission
            .candidate_tree_plan()
            .context(
                "candidate-tree generation has no construction-time SSA/dataflow execution plan",
            )?
            .clone();
        let token_policy = prepared_policy;
        let publication_preparation = prepare_speculative_publication(
            tokenizer,
            options,
            &allocation_scope,
            text_execution.clone(),
            token_policy.as_ref(),
        )?;
        let sampling = !options.selects_greedily();
        if sampling {
            contract
                .admit_sampling()
                .map_err(anyhow::Error::msg)
                .context("candidate-tree sampling admission failed before component execution")?;
            if token_policy.is_none() {
                anyhow::ensure!(
                    options.temperature == 1.0
                        && options.top_p >= 1.0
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
                    "candidate-tree sampling currently preserves the exact declared target \
                 distribution only; temperature/logit processors/grammar require matching \
                 proposer-side transforms and are refused before transaction admission"
                );
            }
        }
        let control = request.generation_control.clone().unwrap_or_default();
        let initial_context_exhausted = plan.execution_mode
            == CandidateTreeExecutionMode::DrainAtSeam
            && options
                .max_context
                .is_some_and(|limit| match &request.request.prompt {
                    crate::config::GeneratePrompt::TokenIds(tokens) => tokens.len() >= limit,
                    crate::config::GeneratePrompt::TokenRows(rows) => {
                        rows.first().is_some_and(|tokens| tokens.len() >= limit)
                    }
                    crate::config::GeneratePrompt::Text(_) => false,
                });
        let mut execution =
            super::super::WorkflowExecutionPlan::new_candidate_tree_driver(self, request)?;
        if initial_context_exhausted {
            return finish_without_generation(
                staged_output_observer,
                "candidate-tree initial context-limit boundary",
                FinishReason::Length,
                options,
                &allocation_scope,
                self.worker.next_turn_transaction_id(),
            );
        }
        let output_observer = if token_policy.is_some() {
            None
        } else {
            super::super::generation::GenerationOutputObserver::new(
                options,
                tokenizer,
                super::super::generation::OutputObservationMode::AcceptedPrefix,
                allocation_scope.clone(),
                text_execution.clone(),
            )
            .context("admit candidate-tree generation output controls")?
        };
        let mut host = CandidateTreeWorkflowHost {
            runtime: self,
            plan,
            contract,
            options,
            tokenizer,
            control: control.clone(),
            rng: StdRng::seed_from_u64(options.seed.unwrap_or(0)),
            token_policy,
            turn_identity: None,
            candidate_state: None,
            pending: None,
            generated: Vec::with_capacity(options.max_new_tokens),
            authoritative_tokens: Vec::with_capacity(options.max_new_tokens),
            traces: Vec::new(),
            blocks: 0,
            finish_reason: FinishReason::MaxTokens,
            text: crate::Utf8Text::empty(),
            channels: None,
            channel_fragments: crate::ChannelTextFragments::default(),
            token_text: None,
            result_tokens: crate::TokenIds::empty(),
            allocation_scope,
            publication_preparation,
            replay_callbacks: callback.is_some(),
            commit_started: false,
            loop_stop: None,
            staged_output_observer,
            staged_output_finalized: false,
            output_observer,
        };
        {
            let mut hosted: Option<&mut dyn super::super::workflow::WorkflowNodeHost> =
                Some(&mut host);
            execution.execute_retained_with_host_before_commit(&mut hosted, |_, _, _, _| Ok(()))?;
        }
        let published_tokens = candidate_tree_tokens_from_committed_publications(
            &self.worker.last_output_publications.borrow(),
            host.plan.token_output_authority.output(),
        )?;
        anyhow::ensure!(
            published_tokens == host.authoritative_tokens,
            "candidate-tree committed S4 output '{}' diverged from its admitted authored \
             accepted-path publication plan",
            host.plan.token_output_authority.output()
        );
        if host.finish_reason == FinishReason::MaxTokens
            && self.last_generation_ended_by_predicate()
        {
            host.finish_reason = FinishReason::EosToken;
        }
        for _ in 0..host.blocks {
            self.record_contract_execution(
                nxrt_metadata::decoder_workflow::SPECULATIVE_BLOCK_CONTRACT,
            );
        }
        *self.worker.last_candidate_tree_block_traces.borrow_mut() = host.traces;
        let tool_calls = host
            .staged_output_observer
            .as_deref()
            .map(super::super::ToolCallStagedOutputObserver::committed_calls)
            .unwrap_or_default();

        let result = GenerateResult {
            channels: host.channels,
            channel_fragments: host.channel_fragments,
            timings: None,
            retained_cache_tokens: 0,
            text_fragments: host.token_text.unwrap_or_default(),
            preserved_tokens: options.effective_preserved_tokens(),
            text: host.text,
            token_ids: host.result_tokens,
            finish_reason: host.finish_reason,
            tool_calls,
            prefix_cache_hit_len: 0,
            logprobs: None,
            budget_cap: None,
        };
        super::super::generation::deliver_committed(result, callback, Some(&control))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn invoke_candidate_tree_component(
        &self,
        plan: &CandidateTreeExecutionPlan,
        component: &str,
        context: &Value,
        tree: Option<&RuntimeCandidateTree>,
        accepted_tokens: &Value,
        state: &PipelineTensors,
        values: &mut PipelineTensors,
    ) -> anyhow::Result<()> {
        let (bindings, outputs, context_port) = if component == plan.proposer {
            (
                &plan.proposer_bindings,
                &plan.proposer_outputs,
                plan.proposer_context_input.as_str(),
            )
        } else if component == plan.target {
            (
                &plan.target_bindings,
                &plan.target_outputs,
                plan.target_context_input.as_str(),
            )
        } else {
            anyhow::bail!(
                "candidate-tree component '{component}' is neither proposer '{}' nor target '{}'",
                plan.proposer,
                plan.target
            );
        };
        let mut owned = Vec::with_capacity(bindings.len());
        for (port, value_name) in bindings {
            let value = if port == context_port {
                crate::decode::clone_value(context)?
            } else if component == plan.target && port.as_str() == plan.target_candidate_input {
                crate::decode::clone_value(values.get(&plan.target_candidate_value).with_context(
                    || {
                        format!(
                            "candidate-tree target input '{port}' lost its admitted proposer SSA \
                             value '{}'",
                            plan.target_candidate_value
                        )
                    },
                )?)?
            } else if component == plan.target && port.as_str() == plan.target_topology_input {
                match &plan.target_topology_value {
                    CandidateTreeTopologyInput::ProposerValue { value } => {
                        crate::decode::clone_value(values.get(value).with_context(|| {
                            format!(
                                "candidate-tree target topology input '{port}' lost its admitted \
                                 proposer SSA value '{value}'"
                            )
                        })?)?
                    }
                    CandidateTreeTopologyInput::DerivedFromParentIndices {
                        placeholder, ..
                    } => {
                        debug_assert_eq!(value_name, placeholder);
                        crate::decode::clone_value(
                            &tree
                                .context(
                                    "candidate-tree target invocation omitted derived ancestor mask",
                                )?
                                .ancestor_mask,
                        )?
                    }
                }
            } else if component == plan.target && port.as_str() == plan.target_position_input {
                debug_assert_eq!(value_name, &plan.target_position_placeholder);
                crate::decode::clone_value(
                    &tree
                        .context("candidate-tree target invocation omitted position ids")?
                        .position_ids,
                )?
            } else if component == plan.target && port.as_str() == plan.target_accepted_input {
                debug_assert_eq!(value_name, &plan.target_accepted_placeholder);
                crate::decode::clone_value(accepted_tokens)?
            } else if let Some(cell) = plan.state_for_input(&self.plan.workflow, component, port) {
                crate::decode::clone_value(state.get(cell).with_context(|| {
                    format!(
                        "candidate-tree component '{component}' reads unavailable transaction \
                         state '{cell}'"
                    )
                })?)?
            } else {
                crate::decode::clone_value(values.get(value_name).with_context(|| {
                    format!(
                        "candidate-tree component '{component}' input '{port}' references \
                         unavailable workflow value '{value_name}'"
                    )
                })?)?
            };
            owned.push((port.clone(), value));
        }
        let refs = owned
            .iter()
            .map(|(port, value)| (port.as_str(), value))
            .collect::<Vec<_>>();
        let produced = self.invoke_component_values(
            component,
            &refs,
            outputs,
            &std::collections::HashMap::new(),
            1,
        )?;
        for (port, value) in produced {
            let binding = outputs.get(&port).with_context(|| {
                format!("candidate-tree component '{component}' produced unbound output '{port}'")
            })?;
            values.insert(binding.clone(), value);
        }
        Ok(())
    }

    pub(super) fn decode_runtime_candidate_tree(
        &self,
        plan: &CandidateTreeExecutionPlan,
        values: &PipelineTensors,
    ) -> anyhow::Result<RuntimeCandidateTree> {
        let tokens_binding = &plan.target_candidate_value;
        let tokens_value = values.get(tokens_binding).with_context(|| {
            format!(
                "candidate-tree proposer did not produce candidate token value \
                 '{tokens_binding}'"
            )
        })?;
        anyhow::ensure!(
            tokens_value.dtype() == DataType::Int64,
            "candidate-tree tokens have {:?}; expected int64",
            tokens_value.dtype()
        );
        let shape = tokens_value.shape();
        anyhow::ensure!(
            shape.len() == 2 && shape[0] == 1 && shape[1] > 0,
            "candidate-tree tokens have shape {shape:?}; expected isolated [1, candidates] with \
             at least one candidate"
        );
        let candidate_count =
            usize::try_from(shape[1]).context("candidate-tree candidate extent is negative")?;
        anyhow::ensure!(
            candidate_count <= plan.max_proposal_width,
            "candidate-tree proposer emitted {candidate_count} candidates, exceeding declared \
             max_proposal_width {}",
            plan.max_proposal_width
        );
        let tokens = tokens_value
            .to_vec_i64()?
            .into_iter()
            .enumerate()
            .map(|(index, token)| {
                u32::try_from(token).with_context(|| {
                    format!(
                        "candidate-tree token at flattened node {index} is {token}, outside the \
                         non-negative u32 token domain"
                    )
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let topology_binding = match &plan.target_topology_value {
            CandidateTreeTopologyInput::ProposerValue { value } => value,
            CandidateTreeTopologyInput::DerivedFromParentIndices { topology_value, .. } => {
                topology_value
            }
        };
        let topology = values.get(topology_binding).with_context(|| {
            format!("candidate-tree proposer did not produce topology value '{topology_binding}'")
        })?;
        let tree = match plan.topology {
            CandidateTreeTopology::ParentIndices { .. } => {
                anyhow::ensure!(
                    topology.dtype() == DataType::Int64,
                    "candidate-tree parent topology has {:?}; expected int64",
                    topology.dtype()
                );
                anyhow::ensure!(
                    topology.shape() == [1, shape[1]],
                    "candidate-tree parent topology has shape {:?}; expected [1, {candidate_count}]",
                    topology.shape()
                );
                let parents = topology
                    .to_vec_i64()?
                    .into_iter()
                    .enumerate()
                    .map(|(node, parent)| {
                        if parent == -1 {
                            Ok(None)
                        } else {
                            usize::try_from(parent).map(Some).with_context(|| {
                                format!(
                                    "candidate-tree parent at node {node} is {parent}; version 1 \
                                     uses -1 for roots and non-negative preceding indices"
                                )
                            })
                        }
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                SpecTree::from_parent_indices(tokens, parents)?
            }
            CandidateTreeTopology::AncestorMask { .. } => {
                anyhow::ensure!(
                    topology.dtype() == DataType::Bool,
                    "candidate-tree ancestor topology has {:?}; expected bool",
                    topology.dtype()
                );
                anyhow::ensure!(
                    topology.shape() == [1, shape[1], shape[1]],
                    "candidate-tree ancestor topology has shape {:?}; expected \
                     [1, {candidate_count}, {candidate_count}]",
                    topology.shape()
                );
                let flat = topology.to_vec_bool()?;
                let mask = flat
                    .chunks_exact(candidate_count)
                    .map(|row| row.to_vec())
                    .collect::<Vec<_>>();
                SpecTree::from_ancestor_mask(tokens, &mask)?
            }
        };
        let roots = tree.roots();
        anyhow::ensure!(
            !roots.is_empty(),
            "candidate-tree proposer emitted no root attached to the committed anchor"
        );
        for parent in std::iter::once(None).chain((0..tree.len()).map(Some)) {
            let children = match parent {
                None => roots.clone(),
                Some(node) => tree.children(node),
            };
            let mut sibling_tokens = std::collections::HashSet::new();
            for child in &children {
                anyhow::ensure!(
                    sibling_tokens.insert(tree.nodes()[*child].token),
                    "candidate-tree siblings under parent {parent:?} repeat token {}; target \
                     verification could not identify one accepted node",
                    tree.nodes()[*child].token
                );
            }
            anyhow::ensure!(
                children.len() <= plan.max_proposal_width,
                "candidate-tree parent {parent:?} has {} children, exceeding declared rollback \
                 width {}",
                children.len(),
                plan.max_proposal_width
            );
        }
        let depth = tree
            .nodes()
            .iter()
            .map(|node| node.depth + 1)
            .max()
            .unwrap_or_default();
        anyhow::ensure!(
            depth <= plan.max_proposal_width,
            "candidate-tree depth {depth} exceeds declared rollback width {}",
            plan.max_proposal_width
        );
        let mask = crate::speculative::ancestor_attention_mask(&tree);
        let mask_bytes = mask
            .iter()
            .flat_map(|row| row.iter().map(|value| u8::from(*value)))
            .collect::<Vec<_>>();
        let ancestor_mask = Value::from_raw_bytes(
            mask_bytes,
            &[
                1,
                i64::try_from(tree.len()).context("candidate-tree width exceeds i64")?,
                i64::try_from(tree.len()).context("candidate-tree width exceeds i64")?,
            ],
            DataType::Bool,
        )?;
        let positions = crate::speculative::relative_position_ids(&tree)
            .into_iter()
            .map(i64::try_from)
            .collect::<Result<Vec<_>, _>>()
            .context("candidate-tree depth exceeds i64")?;
        let position_ids = Value::from_slice_i64(
            &positions,
            &[
                1,
                i64::try_from(tree.len()).context("candidate-tree width exceeds i64")?,
            ],
        )?;
        Ok(RuntimeCandidateTree {
            tree,
            ancestor_mask,
            position_ids,
        })
    }

    pub(super) fn target_tree_rows(
        &self,
        plan: &CandidateTreeExecutionPlan,
        tree: &SpecTree,
        values: &PipelineTensors,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        probability_or_logits_rows(
            values.get(&plan.target_logits_value).with_context(|| {
                format!(
                    "candidate-tree target did not produce declared verifier output '{}'",
                    plan.target_logits_value
                )
            })?,
            tree.len() + 1,
            "target logits",
            false,
        )
    }

    /// Verify only the traversed accepted path. Proposer q remains the actual
    /// declared distribution that sampled the path; processors transform target
    /// logits p, and receive feedback only for accepted/correction/bonus output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_candidate_tree_processed(
        &self,
        plan: &CandidateTreeExecutionPlan,
        tree: &SpecTree,
        values: &PipelineTensors,
        policy: &mut super::super::token_policy::PreparedTokenPolicy,
        tokenizer: &nxrt_model_io::Tokenizer,
        rng: &mut StdRng,
        greedy: bool,
    ) -> anyhow::Result<crate::speculative::AcceptOutcome> {
        let mut rows = self.target_tree_rows(plan, tree, values)?;
        if !greedy {
            // The declared target probability output is authoritative for
            // stochastic verification. It need not equal softmax of the
            // auxiliary greedy score output (calibrated authored profiles are
            // valid). Log weights preserve this actual distribution before
            // the canonical requested transforms; never replace it by q or by
            // a guessed normalization of a different tensor.
            let value = values
                .get(plan.target_probabilities_value.as_deref().context(
                    "candidate sampling has no declared actual target probability binding",
                )?)
                .context("candidate verifier omitted its actual target probabilities")?;
            let probabilities = probability_or_logits_rows(
                value,
                tree.len() + 1,
                "actual target probabilities",
                true,
            )?;
            for (position, (scores, probabilities)) in
                rows.iter_mut().zip(probabilities).enumerate()
            {
                anyhow::ensure!(
                    scores.len() == probabilities.len()
                        && crate::speculative::argmax(scores)
                            == crate::speculative::argmax(&probabilities),
                    "candidate target score/probability outputs disagree at physical row {position}; bind the same actual target distribution"
                );
                for (score, probability) in scores.iter_mut().zip(probabilities) {
                    *score = if probability > 0. {
                        probability.ln()
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
        }
        let mut proposed_path = Vec::new();
        let mut randomness = Vec::new();
        let proposal = if greedy {
            None
        } else {
            let value=values.get(plan.proposal_probabilities_value.as_deref().context("candidate-tree sampling omitted its actual proposal probability binding")?)
                .context("candidate-tree proposer omitted actual q; cannot verify a transformed target against fabricated proposal probabilities")?;
            let proposal = probability_or_logits_rows(
                value,
                tree.len() + 1,
                "actual proposal probabilities",
                true,
            )?;
            validate_candidate_probability_support(tree, &proposal)?;
            let mut previous = None;
            loop {
                let frontier = previous.map_or_else(|| tree.roots(), |node| tree.children(node));
                if frontier.is_empty() {
                    break;
                }
                let row = previous.map_or(0, |node| node + 1);
                let token = sample_declared_distribution(&proposal[row], rng.random())?;
                let node = frontier
                    .into_iter()
                    .find(|node| tree.nodes()[*node].token as usize == token)
                    .context("actual candidate proposal q sampled outside its declared frontier")?;
                proposed_path.push(node);
                previous = Some(node);
            }
            randomness = (0..=proposed_path.len())
                .map(|_| SamplingRandomness {
                    acceptance: rng.random(),
                    correction: rng.random(),
                })
                .collect();
            Some(proposal)
        };
        let mut previous = None;
        let mut nodes = Vec::new();
        let mut tokens = Vec::new();
        loop {
            if policy.finished() {
                break;
            }
            let row = previous.map_or(0, |node| node + 1);
            let target = policy.process_target(
                rows.get(row)
                    .context("candidate accepted path has no physical target row")?,
            )?;
            let (token, accepted_node) = if greedy {
                let token = target.greedy_token();
                let frontier = previous.map_or_else(|| tree.roots(), |node| tree.children(node));
                (
                    token,
                    frontier
                        .into_iter()
                        .find(|node| tree.nodes()[*node].token == token),
                )
            } else if let Some(&node) = proposed_path.get(nodes.len()) {
                let token = tree.nodes()[node].token;
                let q = proposal
                    .as_ref()
                    .expect("sampling proposal prepared")
                    .get(row)
                    .context("actual candidate q has no accepted-prefix row")?;
                let p = target.probabilities();
                anyhow::ensure!(
                    p.len() == q.len(),
                    "candidate target/proposal vocabulary differs; declare one actual vocabulary mapping before rejection sampling"
                );
                let probability = *q
                    .get(token as usize)
                    .context("candidate proposal token is outside actual q")?;
                anyhow::ensure!(
                    probability.is_finite() && probability > 0.,
                    "candidate proposed token {token} has zero or invalid actual q; export truthful proposal probabilities"
                );
                let random = randomness[nodes.len()];
                if random.acceptance < (p[token as usize] / probability).min(1.) {
                    (token, Some(node))
                } else {
                    let mut residual = policy.scratch_probabilities(p.len())?;
                    for (r, (p, q)) in residual.as_mut_slice().iter_mut().zip(p.iter().zip(q)) {
                        *r = (p - q).max(0.);
                    }
                    let total: f32 = residual.iter().sum();
                    anyhow::ensure!(
                        total.is_finite() && total > 0.,
                        "candidate rejection has no positive target-minus-actual-proposal correction mass; inspect declared q"
                    );
                    for p in residual.as_mut_slice() {
                        *p /= total;
                    }
                    (
                        u32::try_from(sample_probability_row(&residual, random.correction)?)
                            .context("candidate correction exceeds TokenId")?,
                        None,
                    )
                }
            } else {
                (
                    u32::try_from(sample_probability_row(
                        target.probabilities(),
                        randomness[nodes.len()].acceptance,
                    )?)
                    .context("candidate bonus exceeds TokenId")?,
                    None,
                )
            };
            policy.commit_accepted(target, token, tokenizer)?;
            tokens.push(token);
            match accepted_node {
                Some(node) => {
                    nodes.push(node);
                    previous = Some(node);
                }
                None => break,
            }
        }
        Ok(crate::speculative::AcceptOutcome { tokens, nodes })
    }

    pub(super) fn verify_candidate_tree_greedy(
        &self,
        plan: &CandidateTreeExecutionPlan,
        tree: &SpecTree,
        values: &PipelineTensors,
    ) -> anyhow::Result<crate::speculative::AcceptOutcome> {
        let rows = self.target_tree_rows(plan, tree, values)?;
        for node in tree.nodes() {
            anyhow::ensure!(
                (node.token as usize) < rows[0].len(),
                "candidate-tree token {} is outside target vocabulary {}",
                node.token,
                rows[0].len()
            );
        }
        tree.accept(AcceptanceRule::Greedy, &rows[0], &rows[1..])
    }

    pub(super) fn verify_candidate_tree_sampling(
        &self,
        plan: &CandidateTreeExecutionPlan,
        tree: &SpecTree,
        values: &PipelineTensors,
        rng: &mut StdRng,
    ) -> anyhow::Result<crate::speculative::AcceptOutcome> {
        let proposal_value = values
            .get(
                plan.proposal_probabilities_value
                    .as_deref()
                    .context("candidate-tree proposal probabilities were not admitted")?,
            )
            .context("candidate-tree proposer omitted declared proposal probabilities")?;
        let target_value = values
            .get(
                plan.target_probabilities_value
                    .as_deref()
                    .context("candidate-tree target probabilities were not admitted")?,
            )
            .context("candidate-tree target omitted declared target probabilities")?;
        let proposal = probability_or_logits_rows(
            proposal_value,
            tree.len() + 1,
            "proposal probabilities",
            true,
        )?;
        let target =
            probability_or_logits_rows(target_value, tree.len() + 1, "target probabilities", true)?;
        let logits = self.target_tree_rows(plan, tree, values)?;
        anyhow::ensure!(
            proposal[0].len() == target[0].len(),
            "candidate-tree proposal vocabulary {} does not match target vocabulary {}",
            proposal[0].len(),
            target[0].len()
        );
        anyhow::ensure!(
            logits[0].len() == target[0].len(),
            "candidate-tree target logits vocabulary {} does not match declared target \
             probability vocabulary {}",
            logits[0].len(),
            target[0].len()
        );
        for (row, (logits, probabilities)) in logits.iter().zip(&target).enumerate() {
            anyhow::ensure!(
                crate::speculative::argmax(logits) == crate::speculative::argmax(probabilities),
                "candidate-tree target logits and probability bindings disagree on row {row}; \
                 bind outputs from the same verifier distribution"
            );
        }
        validate_candidate_probability_support(tree, &proposal)?;
        let mut proposed_path = Vec::new();
        let mut previous = None;
        loop {
            let frontier = previous.map_or_else(|| tree.roots(), |node| tree.children(node));
            if frontier.is_empty() {
                break;
            }
            let row = previous.map_or(0, |node| node + 1);
            let token = sample_declared_distribution(&proposal[row], rng.random())?;
            let node = frontier
                .into_iter()
                .find(|node| tree.nodes()[*node].token as usize == token)
                .context(
                    "candidate-tree proposal distribution sampled outside its declared frontier",
                )?;
            proposed_path.push(node);
            previous = Some(node);
        }
        let randomness = (0..=proposed_path.len())
            .map(|_| SamplingRandomness {
                acceptance: rng.random(),
                correction: rng.random(),
            })
            .collect();
        let verification = verify_tree_sampling(
            tree,
            0,
            &TreeSamplingInputs {
                proposal_probabilities: proposal,
                target_probabilities: target,
                proposed_path,
                randomness,
            },
        )?;
        Ok(verification.outcome)
    }
}
