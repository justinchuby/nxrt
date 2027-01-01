use super::*;

impl WorkflowRuntime {
    /// Verify a DFlash proposal against the target's exact logits.
    pub(crate) fn verify_dflash(
        &self,
        verified: &PipelineTensors,
        proposal: &DFlashProposal,
        mode: DFlashVerificationMode,
        policy: Option<(
            &mut super::super::token_policy::PreparedTokenPolicy,
            &nxrt_model_io::Tokenizer,
        )>,
    ) -> anyhow::Result<DFlashAcceptance> {
        self.require_execution_admitted()?;
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("package declares no speculative contract")?;
        let plan = DFlashPlan::resolve(contract, &self.plan.workflow)?;
        if matches!(mode, DFlashVerificationMode::Sampling { .. }) {
            anyhow::ensure!(
                proposal.probabilities.is_some(),
                "DFlash sampling verification requires proposal probabilities; this proposal \
                 carries none, so rejection sampling cannot preserve the target distribution"
            );
        }
        let value_name = plan
            .target_outputs
            .get(&plan.outputs.verifier_logits.output)
            .with_context(|| {
                format!(
                    "DFlash verifier logits output '{}::{}' has no workflow binding",
                    plan.outputs.verifier_logits.component, plan.outputs.verifier_logits.output
                )
            })?;
        let logits = verified.get(value_name).with_context(|| {
            format!("DFlash verification pass did not produce target logits value '{value_name}'")
        })?;
        let shape = logits.shape();
        anyhow::ensure!(
            shape.len() == 3 && shape[0] == 1,
            "DFlash verifier logits have shape {shape:?}; isolated verification requires \
             [1, proposal_plus_bonus, vocabulary]"
        );
        let rows = usize::try_from(shape[1]).context("negative DFlash verifier row extent")?;
        let vocabulary =
            usize::try_from(shape[2]).context("negative DFlash verifier vocabulary extent")?;
        anyhow::ensure!(
            rows == proposal.tokens.len() + 1,
            "verifying a {}-token DFlash proposal requires {} target distributions (one bonus), \
             found {rows}",
            proposal.tokens.len(),
            proposal.tokens.len() + 1
        );
        let target_logits = logits.to_vec_f32()?;
        if let Some((policy, tokenizer)) = policy {
            return verify_dflash_processed_rows(
                &target_logits,
                vocabulary,
                proposal,
                mode,
                policy,
                tokenizer,
            );
        }

        let (accepted, correction) = match mode {
            DFlashVerificationMode::Greedy => {
                let mut accepted = 0usize;
                for (position, token) in proposal.tokens.iter().enumerate() {
                    let row = &target_logits[position * vocabulary..(position + 1) * vocabulary];
                    let target = crate::sampling::sample_greedy(row) as i64;
                    if target != *token {
                        break;
                    }
                    accepted += 1;
                }
                let row = &target_logits[accepted * vocabulary..(accepted + 1) * vocabulary];
                (accepted, crate::sampling::sample_greedy(row) as i64)
            }
            DFlashVerificationMode::Sampling { temperature } => {
                anyhow::ensure!(
                    temperature.is_finite() && temperature > 0.0,
                    "DFlash sampling temperature must be finite and positive, got {temperature}"
                );
                let probabilities = proposal
                    .probabilities
                    .as_ref()
                    .expect("sampling checked probabilities above");
                anyhow::ensure!(
                    probabilities.vocabulary() == vocabulary,
                    "DFlash proposal vocabulary {} does not match verifier vocabulary \
                     {vocabulary}",
                    probabilities.vocabulary()
                );
                let target_probabilities = target_logits
                    .chunks_exact(vocabulary)
                    .flat_map(|row| softmax(row, temperature))
                    .collect::<Vec<_>>();
                let mut rng = StdRng::seed_from_u64(proposal.verification_seed);
                let mut accepted = 0usize;
                for (position, token) in proposal.tokens.iter().enumerate() {
                    let token = usize::try_from(*token)
                        .ok()
                        .filter(|token| *token < vocabulary)
                        .with_context(|| {
                            format!(
                                "DFlash proposed token {} at position {position} outside \
                                 verifier vocabulary {vocabulary}",
                                proposal.tokens[position]
                            )
                        })?;
                    let q = probabilities.row(position)?;
                    let p_token = target_probabilities[position * vocabulary + token];
                    let q_token = q[token];
                    anyhow::ensure!(
                        q_token.is_finite() && q_token > 0.0,
                        "DFlash proposal probability q({token}) at position {position} is \
                         {q_token}; the emitted token must have positive finite probability"
                    );
                    if rng.random::<f32>() * q_token >= p_token {
                        let p = &target_probabilities
                            [position * vocabulary..(position + 1) * vocabulary];
                        let residual = p
                            .iter()
                            .zip(q)
                            .map(|(p, q)| (p - q).max(0.0))
                            .collect::<Vec<_>>();
                        let total: f32 = residual.iter().sum();
                        let distribution = if total > 0.0 && total.is_finite() {
                            residual
                                .iter()
                                .map(|probability| probability / total)
                                .collect::<Vec<_>>()
                        } else {
                            p.to_vec()
                        };
                        let correction =
                            sample_probability_row(&distribution, rng.random())? as i64;
                        return Ok(DFlashAcceptance {
                            accepted,
                            rejected_at: Some(position),
                            committed: proposal.tokens[..accepted]
                                .iter()
                                .copied()
                                .chain(std::iter::once(correction))
                                .collect(),
                        });
                    }
                    accepted += 1;
                }
                let bonus =
                    &target_probabilities[accepted * vocabulary..(accepted + 1) * vocabulary];
                (
                    accepted,
                    sample_probability_row(bonus, rng.random())? as i64,
                )
            }
        };
        Ok(DFlashAcceptance {
            accepted,
            rejected_at: (accepted < proposal.tokens.len()).then_some(accepted),
            committed: proposal.tokens[..accepted]
                .iter()
                .copied()
                .chain(std::iter::once(correction))
                .collect(),
        })
    }

    /// Admit every declared accepted-prefix participant under the S3
    /// transaction identity before proposer or verifier execution.
    pub(crate) fn begin_dflash_state_transaction(
        &self,
        current: &PipelineTensors,
    ) -> anyhow::Result<DFlashStateTransaction> {
        self.require_execution_admitted()?;
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("package declares no speculative contract")?;
        DFlashPlan::resolve(contract, &self.plan.workflow)?;
        let mut baseline = PipelineTensors::new();
        for cell in &contract.rollback_state {
            let value = current.get(cell).with_context(|| {
                format!(
                    "cannot admit DFlash transaction: rollback participant state '{cell}' has no \
                     current value"
                )
            })?;
            baseline.insert(cell.clone(), clone_value(value)?);
        }
        Ok(DFlashStateTransaction {
            turn: super::super::TurnTransaction::admit_runtime_participant(
                self.worker.next_turn_transaction_id(),
            ),
            baseline,
        })
    }

    /// Atomically replace every DFlash participant with the state for exactly
    /// the accepted proposal prefix.
    ///
    /// `acceptance.committed` remains commit-only output until this returns a
    /// committed outcome. A caller may deliver it to a non-retractable callback
    /// only afterwards; a callback error is then a post-commit delivery failure
    /// and never rewinds already committed target/draft state, matching the S3
    /// decoder baseline.
    pub(crate) fn commit_dflash_state_transaction(
        &self,
        mut transaction: DFlashStateTransaction,
        current: &mut PipelineTensors,
        proposal: &DFlashProposal,
        verified: &PipelineTensors,
        acceptance: &DFlashAcceptance,
        committed_target_tokens: usize,
    ) -> anyhow::Result<super::super::TurnTransactionOutcome> {
        self.require_execution_admitted()?;
        let contract = self
            .plan
            .speculative
            .as_ref()
            .context("package declares no speculative contract")?;
        let plan = DFlashPlan::resolve(contract, &self.plan.workflow)?;
        anyhow::ensure!(
            acceptance.accepted <= proposal.tokens.len(),
            "DFlash acceptance length {} exceeds proposal length {}",
            acceptance.accepted,
            proposal.tokens.len()
        );
        let mut committed = clone_pipeline_tensors(current)?;
        for (cell, commit) in plan.accepted_prefix_state {
            let state = self
                .plan
                .workflow
                .state
                .get(cell)
                .with_context(|| format!("DFlash state '{cell}' is undeclared"))?;
            let group_name = state
                .service_group
                .as_deref()
                .with_context(|| format!("DFlash state '{cell}' has no state-service group"))?;
            let group = self
                .plan
                .workflow
                .serving
                .as_ref()
                .and_then(|serving| serving.state_service.groups.get(group_name))
                .with_context(|| {
                    format!("DFlash state '{cell}' group '{group_name}' is undeclared")
                })?;
            let source = match commit {
                MaskedBlockStateCommit::Sequence { source }
                | MaskedBlockStateCommit::PrefixSnapshots { source, .. } => source,
            };
            let value = if source.component == contract.proposer {
                proposal.proposer_outputs.get(&source.output)
            } else if source.component == contract.target {
                let value_name = plan.source_value_name(source).with_context(|| {
                    format!(
                        "DFlash state '{cell}' source {}::{} has no workflow binding",
                        source.component, source.output
                    )
                })?;
                verified.get(value_name)
            } else {
                None
            }
            .with_context(|| {
                format!(
                    "DFlash state '{cell}' source {}::{} was not produced",
                    source.component, source.output
                )
            })?;
            let source_is_target = source.component == contract.target;
            let committed_prefix = if source_is_target {
                committed_target_tokens
            } else {
                acceptance.accepted
            };
            let accepted_value = match commit {
                MaskedBlockStateCommit::Sequence { .. } => {
                    let axis = group.binding.sequence_axis.with_context(|| {
                        format!("DFlash sequence state '{cell}' has no sequence axis")
                    })?;
                    let baseline = transaction.baseline.get(cell).with_context(|| {
                        format!("DFlash transaction has no baseline for state '{cell}'")
                    })?;
                    let baseline_len =
                        usize::try_from(*baseline.shape().get(axis).with_context(|| {
                            format!(
                                "DFlash state '{cell}' sequence axis {axis} is outside baseline \
                                 shape {:?}",
                                baseline.shape()
                            )
                        })?)
                        .context("negative DFlash baseline sequence extent")?;
                    let length = baseline_len
                        .checked_add(committed_prefix)
                        .context("DFlash accepted state length overflow")?;
                    super::super::device_ops::tensor_ops_for(value)?
                        .truncate_axis(value, axis, length)
                        .with_context(|| {
                            format!("truncate DFlash state '{cell}' to accepted prefix {length}")
                        })?
                }
                MaskedBlockStateCommit::PrefixSnapshots { axis, .. } => {
                    let snapshot = if source_is_target {
                        committed_prefix.checked_sub(1).with_context(|| {
                            format!(
                                "DFlash target state '{cell}' cannot select a snapshot for an \
                                 empty committed path"
                            )
                        })?
                    } else {
                        committed_prefix
                    };
                    let slice = super::super::device_ops::tensor_ops_for(value)?
                        .slice_axis(value, *axis, snapshot, 1)
                        .with_context(|| {
                            format!("select DFlash state '{cell}' prefix snapshot {snapshot}")
                        })?;
                    let mut shape = slice.shape().to_vec();
                    shape.remove(*axis);
                    alias_with_shape(slice, &shape).map_err(|error| {
                        anyhow::anyhow!("remove DFlash state '{cell}' prefix axis {axis}: {error}")
                    })?
                }
            };
            committed.insert(cell.clone(), accepted_value);
        }
        let outcome = transaction.turn.commit_runtime_participant()?;
        *current = committed;
        Ok(outcome)
    }

    /// Abort a DFlash block to its complete admitted participant baseline.
    pub(crate) fn abort_dflash_state_transaction(
        &self,
        mut transaction: DFlashStateTransaction,
        current: &mut PipelineTensors,
        reason: super::super::TurnAbortReason,
    ) -> anyhow::Result<super::super::TurnTransactionOutcome> {
        self.require_execution_admitted()?;
        for (cell, value) in transaction.baseline {
            current.insert(cell, value);
        }
        Ok(transaction.turn.abort(reason)?)
    }
}
