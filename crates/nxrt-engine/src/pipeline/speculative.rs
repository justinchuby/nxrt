//! Chained speculative proposal driving, owned by the universal interpreter.
//!
//! A `chained` proposer emits one distribution per invocation, so materializing
//! a proposal block means driving the *same* typed component repeatedly while
//! threading its recurrence forward. That loop used to live in a direct-`Engine`
//! Rust `propose()` bound to ORT `Session`s, which made it a second execution
//! engine that the backend-neutral component seam could not drive. It lives here
//! now: every proposer step runs through
//! [`WorkflowRuntime::invoke_component_values`], so ORT and native execute the
//! identical chain.
//!
//! Everything the loop needs is read from the package's
//! `speculative.proposal_execution` contract — never inferred from a model name,
//! a port spelling, or a tensor shape:
//!
//! * `token_embedding_input` — the proposer port receiving the fused input.
//! * `logits_output` — the port carrying the next-token distribution.
//! * `recurrent[]` — `{state, input, output}` triples the loop threads and
//!   checkpoints, one workflow state cell each.
//! * `folded_carry_output` — the proposer output carrying carry_k (k >= 1).
//! * `folded_carry_seed` — `{component, output}`: the target output read as
//!   carry_0.
//! * `token_embedding` — `{component, table}`: the embedding table the leading
//!   half of the fused input is gathered from.
//!
//! A folded carry re-enters as the *trailing* half of the fused input and owns
//! no state cell, so it is recomputed from committed tokens on rejection rather
//! than restored — which is why it never appears in `rollback_state`.

mod chained;
pub use chained::{ChainedPrediction, ChainedPrefix, VerifiedChainedBlock};

use std::collections::BTreeMap;

use anyhow::Context as _;
use nxrt_metadata::{
    CandidateTreeTopology, MaskedBlockStateCommit, MaskedBlockStructure, SpeculativeContract,
    SpeculativeProposalExecution, SpeculativeRecurrenceBinding, StatePortAccess, WorkflowSpec,
};
use nxrt_model_io::DataType;
use nxrt_model_io::Value;
use rand::rngs::StdRng;
use rand::{RngExt as _, SeedableRng as _};

use super::execution_admission::{
    CandidateTreeExecutionMode, CandidateTreeExecutionPlan, CandidateTreeTopologyInput,
    component_invocation,
};
use super::workflow::WorkflowLoopHostOutcome;
use super::{PipelineTensors, RetainedWorkflowPass, WorkflowRuntime};
use crate::config::{FinishReason, GenerateOptions, GenerateResult, GenerateTokenCallback};
use crate::speculative::{
    AcceptanceRule, SamplingRandomness, SpecTree, TreeSamplingInputs, verify_tree_sampling,
};

fn missing_retained_value(cell: &str, binding: &str) -> String {
    format!(
        "state cell '{cell}' needs final value '{binding}' missing from the retained pass, check that the workflow produces it on every verification path"
    )
}

/// Resolve only the dense fallback. Failure here leaves other recovery
/// mechanisms available to the same immutable workflow plan.
fn dense_prefix_axes(
    plan: &nxrt_metadata::state_plan::ResolvedStatePlan,
    contract: &SpeculativeContract,
) -> anyhow::Result<Vec<usize>> {
    use nxrt_metadata::state_plan::{StateCoordinateDomain, StateUpdateRelation};
    let mut roots = std::collections::BTreeSet::new();
    let mut axes = Vec::with_capacity(contract.rollback_state.len());
    for name in &contract.rollback_state {
        let cell = plan
            .cell(name)
            .with_context(|| format!("unknown rollback_state cell '{name}'"))?;
        let service = cell.service.as_ref().with_context(|| {
            format!("rollback_state cell '{name}' requires an explicit state service group")
        })?;
        roots.insert(service.group.as_str());
        let group = plan.tensor_group(&service.group).with_context(|| {
            format!(
                "rollback_state cell '{name}' has no resolved group '{}'",
                service.group
            )
        })?;
        let coordinate = group.binding.coordinate.with_context(|| format!(
                "rollback_state cell '{name}' declares no sequence axis, supply an exact snapshot or replay"
            ))?;
        let variable_axis = match &group
            .binding
            .members
            .get(name)
            .with_context(|| format!("state group '{}' lacks member '{name}'", service.group))?
            .recurrence
        {
            nxrt_metadata::ShapeRecurrence::Growing { axis, .. }
            | nxrt_metadata::ShapeRecurrence::Bounded { axis, .. } => Some(*axis),
            nxrt_metadata::ShapeRecurrence::Invariant => None,
        };
        anyhow::ensure!(
            variable_axis == Some(coordinate.axis)
                && group.binding.logical_lengths.is_none()
                && coordinate.domain == StateCoordinateDomain::Sequence
                && cell.update == StateUpdateRelation::Append
                && group.binding.compression.is_none()
                && group.retention.is_none()
                && group.extension.is_none(),
            "rollback_state cell '{name}' requires recovery through its store, only full append histories support dense truncation"
        );
        axes.push(coordinate.axis);
    }
    let dependencies = plan
        .recovery_groups(roots.iter().copied())
        .map_err(|missing| anyhow::anyhow!("unknown recovery group '{missing}'"))?;
    for dependency in dependencies {
        anyhow::ensure!(
            roots.contains(dependency),
            "rollback_state omits coordinated group '{dependency}', recover all affected groups together"
        );
    }

    Ok(axes)
}

/// One materialized chained proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainedProposal {
    /// The proposal block: the target's guaranteed token followed by the drafts
    /// the proposer chain produced, in order.
    pub tokens: Vec<i64>,
    /// Proposer invocations this proposal cost, including the bootstrap step.
    pub proposer_invocations: usize,
}

impl ChainedProposal {
    /// Draft tokens only — the block minus the target's guaranteed first token.
    pub fn drafts(&self) -> &[i64] {
        self.tokens.get(1..).unwrap_or_default()
    }
}

/// A verified block always commits one more token than it materializes.
/// That last token is the target's correction or its prediction after a
/// fully accepted block. Neither has been run through the model yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProposalAcceptance {
    committed: Vec<i64>,
    rejected: bool,
}

impl ProposalAcceptance {
    // The first mismatch consumes a correction draw. Later verification
    // rows belong to an abandoned history and must not advance the sampler.
    fn select(
        proposal: &ChainedProposal,
        mut predict: impl FnMut(usize) -> anyhow::Result<i64>,
    ) -> anyhow::Result<Self> {
        let mut committed = Vec::with_capacity(proposal.tokens.len() + 1);
        committed.push(proposal.tokens[0]);
        for (row, draft) in proposal.drafts().iter().enumerate() {
            let token = predict(row)?;
            committed.push(token);
            if token != *draft {
                return Ok(Self {
                    committed,
                    rejected: true,
                });
            }
        }
        committed.push(predict(proposal.drafts().len())?);
        Ok(Self {
            committed,
            rejected: false,
        })
    }

    /// Tokens to append to the logical output, including the pending token.
    pub fn committed(&self) -> &[i64] {
        &self.committed
    }

    /// Confirmed proposal inputs represented by the verification state.
    /// Add only this length to the starting prefix when recovering dense KV.
    pub fn materialized(&self) -> &[i64] {
        &self.committed[..self.committed.len() - 1]
    }

    /// Evaluate this token once when continuing from the materialized prefix.
    pub fn pending_token(&self) -> i64 {
        *self
            .committed
            .last()
            .expect("verification always selects a target token")
    }

    /// A rejected draft requires discarding the unconfirmed verification tail.
    pub fn requires_rollback(&self) -> bool {
        self.rejected
    }
}

/// Inputs a chained proposal needs beyond what the package declares.
#[derive(Debug, Clone, Copy)]
pub struct ChainedProposalOptions {
    /// The last committed context token, whose embedding seeds the first fused
    /// input. carry_0 is the target's hidden state for exactly this position.
    pub seed_token: i64,
    /// The target's own next token, taken for free and used to condition every
    /// draft that follows it.
    pub guaranteed_token: i64,
    /// Proposal block width, capped by the contract's `max_proposal_width`.
    pub width: usize,
}

/// One DFlash flat-block proposal.
pub struct DFlashProposal {
    /// Candidate tokens after the verifier-produced anchor.
    pub tokens: Vec<i64>,
    /// Proposal distribution required by rejection sampling.
    pub probabilities: Option<DFlashProposalProbabilities>,
    /// Proposer outputs retained for accepted-prefix draft-state commit.
    proposer_outputs: PipelineTensors,
    conditioning_trace: Vec<DFlashConditioningTrace>,
    verification_seed: u64,
}

impl std::fmt::Debug for DFlashProposal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DFlashProposal")
            .field("tokens", &self.tokens)
            .field("probabilities", &self.probabilities)
            .field(
                "proposer_outputs",
                &self.proposer_outputs.keys().collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// Exact proposal-distribution representation emitted by a DFlash contract.
#[derive(Debug, Clone, PartialEq)]
pub enum DFlashProposalProbabilities {
    /// One full target-vocabulary distribution per proposed position.
    FullVocabulary {
        values: Vec<f32>,
        proposal: usize,
        vocabulary: usize,
    },
    /// DFlash 2 selector distribution over explicitly emitted candidate ids.
    SparseCandidates {
        candidate_ids: Vec<i64>,
        values: Vec<f32>,
        proposal: usize,
        candidates: usize,
        vocabulary: usize,
    },
}

impl DFlashProposalProbabilities {
    fn proposal_len(&self) -> usize {
        match self {
            Self::FullVocabulary { proposal, .. } | Self::SparseCandidates { proposal, .. } => {
                *proposal
            }
        }
    }

    fn vocabulary(&self) -> usize {
        match self {
            Self::FullVocabulary { vocabulary, .. } | Self::SparseCandidates { vocabulary, .. } => {
                *vocabulary
            }
        }
    }

    fn row(&self, position: usize) -> anyhow::Result<Vec<f32>> {
        match self {
            Self::FullVocabulary {
                values,
                proposal,
                vocabulary,
            } => {
                anyhow::ensure!(
                    position < *proposal,
                    "proposal probability row {position} is outside {proposal} positions"
                );
                let start = position * vocabulary;
                Ok(values[start..start + vocabulary].to_vec())
            }
            Self::SparseCandidates {
                candidate_ids,
                values,
                proposal,
                candidates,
                vocabulary,
            } => {
                anyhow::ensure!(
                    position < *proposal,
                    "proposal probability row {position} is outside {proposal} positions"
                );
                let mut dense = vec![0.0f32; *vocabulary];
                let start = position * candidates;
                for (&token, &probability) in candidate_ids[start..start + candidates]
                    .iter()
                    .zip(&values[start..start + candidates])
                {
                    let token = usize::try_from(token)
                        .ok()
                        .filter(|token| *token < *vocabulary)
                        .with_context(|| {
                            format!(
                                "DFlash sparse candidate token {token} at proposal position \
                                 {position} is outside vocabulary {vocabulary}"
                            )
                        })?;
                    dense[token] += probability;
                }
                Ok(dense)
            }
        }
    }

    fn truncate(&mut self, proposal_len: usize) {
        match self {
            Self::FullVocabulary {
                values,
                proposal,
                vocabulary,
            } => {
                *proposal = proposal_len.min(*proposal);
                values.truncate(*proposal * *vocabulary);
            }
            Self::SparseCandidates {
                candidate_ids,
                values,
                proposal,
                candidates,
                ..
            } => {
                *proposal = proposal_len.min(*proposal);
                candidate_ids.truncate(*proposal * *candidates);
                values.truncate(*proposal * *candidates);
            }
        }
    }
}

/// Runtime-selected DFlash proposal mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DFlashProposalMode {
    Greedy,
    Sampling { seed: u64 },
}

/// Request-local values needed to materialize one DFlash block.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlashProposalOptions {
    /// Verifier-produced token at block position zero.
    pub anchor_token: i64,
    /// Number of masked candidate positions to predict.
    pub width: usize,
    /// Absolute position of the first target-hidden context row.
    pub context_start_position: i64,
    /// Candidate selection mode.
    pub mode: DFlashProposalMode,
    /// EOS ids crop the proposal at the first EOS, inclusive.
    pub eos_token_ids: Vec<i64>,
}

/// Result of exact target verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashAcceptance {
    /// Proposed positions accepted before correction/bonus.
    pub accepted: usize,
    /// First rejected proposal position, absent on full acceptance.
    pub rejected_at: Option<usize>,
    /// Accepted proposal prefix followed by the target correction or bonus.
    pub committed: Vec<i64>,
}

impl DFlashAcceptance {
    pub fn requires_rollback(&self) -> bool {
        self.rejected_at.is_some()
    }
}

/// Sampling parameters for exact DFlash verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DFlashVerificationMode {
    Greedy,
    Sampling { temperature: f32 },
}

/// Inspectable DFlash admission facts. This reports the contract the package
/// declared; it contains no scheduling, kernel, or proposal-budget policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashDiagnostic {
    pub version: String,
    pub proposer: String,
    pub target: String,
    pub target_hidden_sources: Vec<String>,
    pub max_proposal_width: usize,
    pub proposal_probabilities: bool,
    pub rollback_participants: Vec<String>,
    pub draft_private_state: Vec<String>,
    pub structure: &'static str,
    pub shared_batching_supported: bool,
}

/// Inspectable facts for the exact candidate-tree executor selected from a
/// canonical `onnx-genai.speculative@1` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateTreeDiagnostic {
    pub version: String,
    pub proposer: String,
    pub target: String,
    pub topology: &'static str,
    pub max_proposal_width: usize,
    pub distribution_preserving: bool,
    pub proposal_probabilities: bool,
    pub rollback_participants: Vec<String>,
    pub shared_batching_supported: bool,
}

/// Evidence from one committed candidate-tree verification block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateTreeBlockTrace {
    /// Actual successful target output rows, before accepted-prefix replay.
    pub verification_rows: usize,
    pub candidates: Vec<u32>,
    pub parents: Vec<Option<usize>>,
    pub accepted_nodes: Vec<usize>,
    pub committed_tokens: Vec<u32>,
}

/// Typed cancellation of an admitted candidate-tree turn.
#[derive(Debug, thiserror::Error)]
#[error(
    "candidate-tree generation cancelled {boundary}; the admitted turn aborted to its explicit \
     committed baseline"
)]
pub struct CandidateTreeGenerationCancelled {
    pub boundary: super::GenerationBoundary,
    pub outcome: super::TurnTransactionOutcome,
}

/// One target feature tensor that actually conditioned a committed DFlash
/// proposal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashConditioningTrace {
    pub source: String,
    pub shape: Vec<i64>,
}

/// Transport-neutral evidence from one committed DFlash block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashBlockTrace {
    /// Actual successful target output rows, including anchor/bonus width.
    pub verification_rows: usize,
    pub conditioning: Vec<DFlashConditioningTrace>,
    pub proposer_candidates: Vec<i64>,
    pub accepted: usize,
    pub committed_tokens: Vec<i64>,
}

/// Typed cancellation of an admitted DFlash generation.
#[derive(Debug, thiserror::Error)]
#[error(
    "DFlash generation cancelled {boundary}; the admitted turn aborted to its explicit \
     committed baseline"
)]
pub struct DFlashGenerationCancelled {
    pub boundary: super::GenerationBoundary,
    pub outcome: super::TurnTransactionOutcome,
}

/// S3 transaction participant for target, draft-private, recurrent, and
/// token-context state advanced by one DFlash block.
pub struct DFlashStateTransaction {
    turn: super::TurnTransaction,
    baseline: PipelineTensors,
}

impl std::fmt::Debug for DFlashStateTransaction {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DFlashStateTransaction")
            .field("states", &self.baseline.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl CandidateTreeExecutionPlan {
    fn state_for_input<'workflow>(
        &self,
        workflow: &'workflow WorkflowSpec,
        component: &str,
        input: &str,
    ) -> Option<&'workflow str> {
        workflow
            .serving
            .as_ref()?
            .state_service
            .groups
            .values()
            .find_map(|group| {
                group
                    .binding
                    .ports
                    .get(component)?
                    .iter()
                    .find_map(|(cell, alias)| {
                        (alias.access == StatePortAccess::ReadWrite && alias.input == input)
                            .then_some(cell.as_str())
                    })
            })
    }

    fn initial_state(
        &self,
        workflow: &WorkflowSpec,
        values: &PipelineTensors,
    ) -> anyhow::Result<PipelineTensors> {
        let mut state = PipelineTensors::new();
        for cell in &self.rollback_state {
            let Some(source) = [&self.proposer, &self.target]
                .into_iter()
                .find_map(|component| {
                    let alias = self.state_alias(workflow, component, cell)?;
                    let bindings = if component == &self.proposer {
                        &self.proposer_bindings
                    } else {
                        &self.target_bindings
                    };
                    bindings.get(&alias.input)
                })
            else {
                continue;
            };
            state.insert(
                cell.clone(),
                crate::decode::clone_value(values.get(source).with_context(|| {
                    format!(
                        "candidate-tree rollback participant '{cell}' starts from unavailable \
                         workflow value '{source}'"
                    )
                })?)?,
            );
        }
        Ok(state)
    }
}

struct RuntimeCandidateTree {
    tree: SpecTree,
    ancestor_mask: Value,
    position_ids: Value,
}

struct PendingCandidateTree {
    context: Vec<i64>,
    tree: RuntimeCandidateTree,
}

fn finalize_candidate_staged_output(
    staged_output_observer: Option<&mut super::ToolCallStagedOutputObserver>,
    boundary: &'static str,
    finish_reason: &FinishReason,
) -> anyhow::Result<Option<super::GenerationStopReason>> {
    let Some(observer) = staged_output_observer else {
        return Ok(None);
    };
    let observation = observer
        .finish(boundary, Some(finish_reason))
        .map_err(|error| {
            anyhow::Error::new(error)
                .context("validate candidate-tree tool protocol before semantic commit")
        })?;
    Ok((!finish_reason.permits_incomplete_channel()
        && matches!(
            observation,
            super::StagedOutputObservation::TerminalComplete(_)
        ))
    .then(|| {
        observer
            .stop_reason()
            .expect("terminal tool observer supplies a stop reason")
    }))
}

fn finish_without_generation(
    mut observer: Option<&mut super::ToolCallStagedOutputObserver>,
    boundary: &'static str,
    finish_reason: FinishReason,
    options: &GenerateOptions,
    scope: &crate::ProcessorAllocationScope,
    turn_id: super::TurnTransactionId,
) -> anyhow::Result<GenerateResult> {
    let mut turn = super::TurnTransaction::admit_runtime_participant(turn_id);
    if let Some(observer) = observer.as_deref_mut() {
        observer.begin_turn();
    }
    let prepared = (|| -> anyhow::Result<_> {
        let stop =
            finalize_candidate_staged_output(observer.as_deref_mut(), boundary, &finish_reason)?;
        let (channels, channel_fragments) = crate::text_publication::project_result(
            options,
            0,
            &crate::TokenTextFragments::empty(),
            "",
            scope,
            &finish_reason,
        )?;
        Ok((stop, channels, channel_fragments))
    })();
    let (stop, channels, channel_fragments) = match prepared {
        Ok(value) => value,
        Err(error) => {
            if let Some(observer) = observer.as_deref_mut() {
                observer.abort_turn();
            }
            turn.abort(super::TurnAbortReason::ExecutionFailure)?;
            return Err(error);
        }
    };
    turn.commit_runtime_participant()?;
    if let Some(observer) = observer.as_deref_mut() {
        observer.commit_turn();
    }
    Ok(GenerateResult {
        channels,
        channel_fragments,
        timings: None,
        retained_cache_tokens: 0,
        text_fragments: crate::TokenTextFragments::empty(),
        preserved_tokens: options.effective_preserved_tokens(),
        text: crate::Utf8Text::empty(),
        token_ids: crate::TokenIds::empty(),
        finish_reason: stop
            .as_ref()
            .map_or(finish_reason, |stop| stop.finish_reason()),
        tool_calls: observer
            .as_deref()
            .map(super::ToolCallStagedOutputObserver::committed_calls)
            .unwrap_or_default(),
        prefix_cache_hit_len: 0,
        logprobs: None,
        budget_cap: None,
    })
}

fn candidate_tree_tokens_from_committed_publications(
    publications: &[super::WorkflowOutputPublication],
    output: &str,
) -> anyhow::Result<Vec<u32>> {
    let mut tokens = Vec::new();
    for publication in publications {
        let payload = match publication {
            super::WorkflowOutputPublication::Materialized {
                output: published,
                payload,
                ..
            }
            | super::WorkflowOutputPublication::Event {
                output: published,
                payload,
                ..
            } if published == output => Some(payload),
            super::WorkflowOutputPublication::Revision(envelope)
                if envelope.output == output
                    && envelope.operation == super::TypedRevisionOperation::Append =>
            {
                envelope.payload.as_ref()
            }
            super::WorkflowOutputPublication::Revision(envelope) if envelope.output == output => {
                anyhow::ensure!(
                    envelope.operation == super::TypedRevisionOperation::Finalize,
                    "candidate-tree canonical output '{output}' committed unexpected {:?} \
                     revision operation",
                    envelope.operation
                );
                None
            }
            _ => None,
        };
        if let Some(payload) = payload {
            tokens.extend(payload.to_vec_i64()?.into_iter().map(|token| {
                u32::try_from(token).context(
                    "candidate-tree canonical generated-token output contains a token outside uint32",
                )
            }).collect::<anyhow::Result<Vec<_>>>()?);
        }
    }
    Ok(tokens)
}

mod tree_host;
use tree_host::*;

fn validate_candidate_probability_support(
    tree: &SpecTree,
    proposal: &[Vec<f32>],
) -> anyhow::Result<()> {
    for parent in std::iter::once(None).chain((0..tree.len()).map(Some)) {
        let children = parent.map_or_else(|| tree.roots(), |node| tree.children(node));
        if children.is_empty() {
            continue;
        }
        let row = parent.map_or(0, |node| node + 1);
        let expected = children
            .iter()
            .map(|node| tree.nodes()[*node].token as usize)
            .collect::<std::collections::HashSet<_>>();
        for token in &expected {
            anyhow::ensure!(
                *token < proposal[row].len(),
                "candidate-tree proposal frontier token {token} is outside vocabulary {}",
                proposal[row].len()
            );
            anyhow::ensure!(
                proposal[row][*token] > 0.0,
                "candidate-tree proposal row {row} gives declared frontier token {token} zero \
                 probability"
            );
        }
        for (token, probability) in proposal[row].iter().copied().enumerate() {
            anyhow::ensure!(
                probability <= 1e-6 || expected.contains(&token),
                "candidate-tree proposal row {row} assigns probability {probability} to token \
                 {token}, which is not a declared child of parent {parent:?}; the sampled path \
                 could leave the emitted tree"
            );
        }
    }
    Ok(())
}

fn sample_declared_distribution(probabilities: &[f32], random: f32) -> anyhow::Result<usize> {
    anyhow::ensure!(
        random.is_finite() && (0.0..1.0).contains(&random),
        "candidate-tree sampling random variate {random} is outside [0, 1)"
    );
    let mut cumulative = 0.0_f32;
    for (token, probability) in probabilities.iter().copied().enumerate() {
        cumulative += probability;
        if random < cumulative {
            return Ok(token);
        }
    }
    probabilities
        .iter()
        .rposition(|probability| *probability > 0.0)
        .context("candidate-tree sampling distribution has empty support")
}

/// Resolved, contract-derived view of a chained proposal execution.
#[derive(Debug)]
struct ChainedPlan<'a> {
    proposer: &'a str,
    token_embedding_input: &'a str,
    logits_output: &'a str,
    recurrent: &'a [SpeculativeRecurrenceBinding],
    folded_carry_output: Option<&'a str>,
    /// SSA value the target's `folded_carry_seed` output is bound to.
    folded_carry_seed_value: Option<String>,
    /// The declared token-embedding source, when a folded carry is declared.
    token_embedding: Option<&'a nxrt_metadata::TokenEmbeddingSource>,
    /// Proposer port -> SSA value, from the workflow's own invocation of it.
    proposer_bindings: &'a BTreeMap<String, String>,
    /// Proposer port -> SSA value for its outputs, from the same invocation.
    proposer_outputs: &'a BTreeMap<String, String>,
    /// Proposer port -> cell whose final value it borrows from the retained pass.
    ///
    /// Overrides `proposer_bindings` for exactly those ports: see
    /// [`borrowed_state_bindings`].
    borrowed_state: BTreeMap<String, String>,
}

#[derive(Debug)]
struct DFlashPlan<'a> {
    contract: &'a SpeculativeContract,
    version: &'a str,
    conditioning: &'a nxrt_metadata::MaskedBlockConditioning,
    block: &'a nxrt_metadata::MaskedBlockLayout,
    outputs: &'a nxrt_metadata::MaskedBlockOutputs,
    shared_weights: &'a nxrt_metadata::MaskedBlockSharedWeights,
    accepted_prefix_state: &'a BTreeMap<String, MaskedBlockStateCommit>,
    structure: &'a MaskedBlockStructure,
    proposer_bindings: BTreeMap<String, String>,
    proposer_outputs: BTreeMap<String, String>,
    target_bindings: BTreeMap<String, String>,
    target_outputs: BTreeMap<String, String>,
    target_tokens_input: String,
}

impl<'a> DFlashPlan<'a> {
    fn resolve(contract: &'a SpeculativeContract, workflow: &WorkflowSpec) -> anyhow::Result<Self> {
        let SpeculativeProposalExecution::MaskedBlock {
            version,
            conditioning,
            block,
            outputs,
            shared_weights,
            accepted_prefix_state,
            structure,
            ..
        } = &contract.proposal_execution
        else {
            anyhow::bail!(
                "speculative.proposal_execution is not masked_block; candidate-tree, \
                 chained, and generic block contracts are independent proposal forms"
            );
        };
        anyhow::ensure!(
            matches!(
                (version.as_str(), structure.as_ref()),
                ("1", MaskedBlockStructure::Base)
            ),
            "this runtime executes only DFlash flat-block version 1 with structure base; \
             version {version} / {structure:?} must be refused at admission"
        );
        let (proposer_bindings, proposer_outputs) =
            component_invocation(&workflow.steps, &contract.proposer).with_context(|| {
                format!(
                    "DFlash proposer '{}' is never invoked by the workflow, so its explicit \
                     bindings cannot be resolved",
                    contract.proposer
                )
            })?;
        let (target_bindings, target_outputs) =
            component_invocation(&workflow.steps, &contract.target).with_context(|| {
                format!(
                    "DFlash target '{}' is never invoked by the workflow, so hidden and verifier \
                     outputs cannot be resolved",
                    contract.target
                )
            })?;
        let target_token_inputs = target_bindings
            .iter()
            .filter(|(_, value)| {
                matches!(
                    workflow.inputs.get(*value).map(|input| &input.role),
                    Some(nxrt_metadata::SemanticInputRole::Runtime { role, .. })
                        if *role == nxrt_metadata::RuntimeInputRole::PromptTokens
                )
            })
            .map(|(port, _)| port.clone())
            .collect::<Vec<_>>();
        anyhow::ensure!(
            target_token_inputs.len() == 1,
            "DFlash target '{}' must bind exactly one declared runtime prompt_tokens input; \
             found {:?}. The verifier token port is semantic metadata, never inferred from a \
             port name.",
            contract.target,
            target_token_inputs
        );
        Ok(Self {
            contract,
            version,
            conditioning,
            block,
            outputs,
            shared_weights,
            accepted_prefix_state,
            structure,
            proposer_bindings: proposer_bindings.clone(),
            proposer_outputs: proposer_outputs.clone(),
            target_bindings: target_bindings.clone(),
            target_outputs: target_outputs.clone(),
            target_tokens_input: target_token_inputs
                .into_iter()
                .next()
                .expect("checked to contain exactly one target token input"),
        })
    }

    fn source_value_name(&self, source: &nxrt_metadata::SpeculativeValueRef) -> Option<&str> {
        if source.component == self.contract.proposer {
            self.proposer_outputs
                .get(&source.output)
                .map(String::as_str)
        } else if source.component == self.contract.target {
            self.target_outputs.get(&source.output).map(String::as_str)
        } else {
            None
        }
    }

    fn has_sampling_probabilities(&self) -> bool {
        if self.outputs.proposal_probabilities.is_some() {
            return true;
        }
        matches!(
            self.structure,
            MaskedBlockStructure::SelectorConvolutionV1 { selector, .. }
                if selector.conditional_probabilities_output.is_some()
        )
    }

    fn state_for_component_input<'workflow>(
        &self,
        workflow: &'workflow WorkflowSpec,
        component: &str,
        input: &str,
    ) -> Option<&'workflow str> {
        workflow
            .serving
            .as_ref()?
            .state_service
            .groups
            .iter()
            .find_map(|(_, group)| {
                group
                    .binding
                    .ports
                    .get(component)?
                    .iter()
                    .find_map(|(cell, alias)| {
                        (alias.access == StatePortAccess::ReadWrite && alias.input == input)
                            .then_some(cell.as_str())
                    })
            })
    }

    fn initial_state(
        &self,
        workflow: &WorkflowSpec,
        values: &PipelineTensors,
    ) -> anyhow::Result<PipelineTensors> {
        let mut state = PipelineTensors::new();
        for cell in &self.contract.rollback_state {
            let source = workflow
                .serving
                .as_ref()
                .and_then(|serving| {
                    serving.state_service.groups.values().find_map(|group| {
                        group.binding.ports.iter().find_map(|(component, aliases)| {
                            let alias = aliases.get(cell)?;
                            if alias.access != StatePortAccess::ReadWrite {
                                return None;
                            }
                            let binding = match component.as_str() {
                                component if component == self.contract.target => {
                                    self.target_bindings.get(&alias.input)
                                }
                                component if component == self.contract.proposer => {
                                    self.proposer_bindings.get(&alias.input)
                                }
                                _ => None,
                            }?;
                            Some(binding.as_str())
                        })
                    })
                })
                .with_context(|| {
                    format!(
                        "DFlash rollback participant '{cell}' has no read-write target or \
                         proposer input binding"
                    )
                })?;
            let value = values.get(source).with_context(|| {
                format!(
                    "DFlash rollback participant '{cell}' starts from unavailable workflow \
                     value '{source}'"
                )
            })?;
            state.insert(cell.clone(), clone_value(value)?);
        }
        Ok(state)
    }

    fn install_state_inputs(
        &self,
        workflow: &WorkflowSpec,
        state: &PipelineTensors,
        values: &mut PipelineTensors,
    ) -> anyhow::Result<()> {
        for (component, bindings) in [
            (self.contract.target.as_str(), &self.target_bindings),
            (self.contract.proposer.as_str(), &self.proposer_bindings),
        ] {
            for (port, value_name) in bindings {
                let Some(cell) = self.state_for_component_input(workflow, component, port) else {
                    continue;
                };
                let value = state.get(cell).with_context(|| {
                    format!(
                        "DFlash component '{component}' reads rollback state '{cell}', which \
                         has no transaction-local value"
                    )
                })?;
                values.insert(value_name.clone(), clone_value(value)?);
            }
        }
        Ok(())
    }
}

/// Proposer ports that are read-only views of another component's state.
///
/// `serving.state_service.groups[*].binding.ports.<proposer>` declares an alias with
/// `access: read_only`: the port is not an input of the proposer's own, it *is*
/// the cell some other component owns. Binding it from the value the pass
/// started with hands a drafter the cache as it stood *before* the owner ran —
/// for a pass over a fresh context, an empty one — so every token it drafts is
/// conditioned on nothing and the target contradicts all of them. The borrow is
/// silent, too: the proposal is well formed, the tally is plausible, and the
/// only symptom is an acceptance rate of zero.
///
/// Resolve only the cell here. The state plan selects its final writer,
/// including the terminal carry of a loop or the output of a branch.
fn borrowed_state_bindings(
    workflow: &WorkflowSpec,
    proposer: &str,
) -> anyhow::Result<BTreeMap<String, String>> {
    let Some(serving) = workflow.serving.as_ref() else {
        return Ok(BTreeMap::new());
    };
    let mut bound = BTreeMap::new();
    for group in serving.state_service.groups.values() {
        let Some(borrowed) = group.binding.ports.get(proposer) else {
            continue;
        };
        for (cell, alias) in borrowed {
            if alias.access != StatePortAccess::ReadOnly {
                continue;
            }
            let port = &alias.input;
            anyhow::ensure!(
                group.binding.ports.iter().any(|(component, ports)| {
                    component != proposer
                        && ports
                            .get(cell)
                            .and_then(|alias| alias.successor())
                            .is_some()
                }),
                "component '{proposer}' borrows state cell '{cell}' without a writer, declare its read-write owner"
            );
            if let Some(other) = bound.insert(port.clone(), cell.clone()) {
                anyhow::ensure!(
                    other == *cell,
                    "proposer '{proposer}' input '{port}' borrows both '{other}' and '{cell}', give each state a distinct input"
                );
            }
        }
    }
    Ok(bound)
}

mod candidate_tree;
mod chained_proposal;
mod dflash;
mod dflash_proposal;
mod dflash_verify;
mod rollback;
impl WorkflowRuntime {
    /// The package's speculative compatibility contract, when it declares one.
    pub fn speculative_contract(&self) -> Option<&SpeculativeContract> {
        self.plan.speculative.as_ref()
    }

    pub fn candidate_tree_diagnostic(&self) -> Option<CandidateTreeDiagnostic> {
        let contract = self.plan.speculative.as_ref()?;
        let plan = self.plan.execution_admission.candidate_tree_plan()?;
        Some(CandidateTreeDiagnostic {
            version: plan.version.clone(),
            proposer: plan.proposer.clone(),
            target: plan.target.clone(),
            topology: match &plan.topology {
                CandidateTreeTopology::ParentIndices { .. } => "parent_indices",
                CandidateTreeTopology::AncestorMask { .. } => "ancestor_mask",
            },
            max_proposal_width: plan.max_proposal_width,
            distribution_preserving: contract.distribution_preserving,
            proposal_probabilities: contract.verification.probabilities.is_some(),
            rollback_participants: plan.rollback_state.iter().cloned().collect(),
            shared_batching_supported: false,
        })
    }

    pub(crate) fn is_candidate_tree(&self) -> bool {
        self.candidate_tree_diagnostic().is_some()
    }

    pub(crate) fn reject_candidate_tree_raw_execution(
        &self,
        operation: &str,
    ) -> anyhow::Result<()> {
        self.require_execution_admitted()?;
        if self.is_candidate_tree() {
            return Err(
                crate::engine::PackageExecutionError::CandidateTreeRawWorkflowApi {
                    operation: operation.to_string(),
                }
                .into(),
            );
        }
        Ok(())
    }

    pub fn take_candidate_tree_block_traces(&mut self) -> Vec<CandidateTreeBlockTrace> {
        std::mem::take(&mut *self.worker.last_candidate_tree_block_traces.borrow_mut())
    }

    pub(crate) fn last_candidate_tree_block_trace_count(&self) -> usize {
        self.worker.last_candidate_tree_block_traces.borrow().len()
    }

    /// The winning token id of a logits row, read where the row already is.
    ///
    /// Four bytes per row, and on a device-resident chain it is the only
    /// per-step transfer there is. Counting it here — together with
    /// [`Self::adopt_into`], the seam's one other crossing, and the
    /// interpreter's own materialization, which counts itself in
    /// `host_staging_count` — accounts for every byte a proposal brings back.
    fn argmax_token(&self, logits: &Value) -> anyhow::Result<u32> {
        let ops = super::device_ops::tensor_ops_for(logits)?;
        let ids = ops.argmax_rows(logits, 1)?;
        let id = *ids.first().context("argmax returned no row")?;
        if ops.residency() != super::device_ops::Residency::Host {
            let bytes = (ids.len() * std::mem::size_of::<u32>()) as u64;
            self.worker.counters.device_readback_bytes.set(
                self.worker
                    .counters
                    .device_readback_bytes
                    .get()
                    .saturating_add(bytes),
            );
        }
        Ok(id)
    }

    fn proposer_output_bindings(&self, plan: &ChainedPlan<'_>) -> BTreeMap<String, String> {
        let mut outputs = plan.proposer_outputs.clone();
        // The chain reads its own recurrence and carry even when the single-pass
        // step list ignores them.
        outputs
            .entry(plan.logits_output.to_string())
            .or_insert_with(|| format!("{}.{}", plan.proposer, plan.logits_output));
        if let Some(port) = plan.folded_carry_output {
            outputs
                .entry(port.to_string())
                .or_insert_with(|| format!("{}.{port}", plan.proposer));
        }
        for binding in plan.recurrent {
            outputs
                .entry(binding.output.clone())
                .or_insert_with(|| format!("{}.{}", plan.proposer, binding.output));
        }
        outputs
    }

    fn shared_initializer(
        &self,
        source: &nxrt_metadata::MaskedBlockOutputProjection,
    ) -> anyhow::Result<Value> {
        let key = (source.component.clone(), source.initializer.clone());
        if let Some(cached) = self.worker.shared_initializers.borrow().get(&key) {
            return clone_value(cached);
        }
        let path = self
            .backend
            .models
            .assets
            .directory
            .model_paths
            .get(&source.component)
            .with_context(|| {
                format!(
                    "DFlash output projection names component '{}', which has no ONNX artifact",
                    source.component
                )
            })?
            .to_path_buf();
        let (graph, weights) = nxrt_loader::load_model_with_weights(
            &path,
            &self.backend.models.assets.onnx_load_limits,
        )
        .with_context(|| {
            format!(
                "failed to read DFlash shared output projection '{}' from component '{}'",
                source.initializer, source.component
            )
        })?;
        let (value_id, info) = graph
            .values()
            .iter()
            .find(|(_, value)| value.name.as_deref() == Some(source.initializer.as_str()))
            .with_context(|| {
                format!(
                    "DFlash output projection initializer '{}' is not a value in component '{}' \
                     ({})",
                    source.initializer,
                    source.component,
                    path.display()
                )
            })?;
        let weight = graph.initializers().get(&value_id).with_context(|| {
            format!(
                "DFlash output projection '{}' in component '{}' is not an immutable initializer",
                source.initializer, source.component
            )
        })?;
        let shape = nxrt_ir::as_static_shape(info.shape()).with_context(|| {
            format!(
                "DFlash output projection '{}' has no static matrix shape",
                source.initializer
            )
        })?;
        anyhow::ensure!(
            shape.len() == 2,
            "DFlash output projection '{}' must be a rank-2 matrix, found shape {shape:?}",
            source.initializer
        );
        let dtype = super::device_ops::workflow_value_dtype(info.dtype()).with_context(|| {
            format!(
                "DFlash output projection '{}' has unsupported element type {:?}",
                source.initializer,
                info.dtype()
            )
        })?;
        anyhow::ensure!(
            matches!(
                dtype,
                DataType::Float16 | DataType::BFloat16 | DataType::Float32
            ),
            "DFlash output projection '{}' must be floating, got {dtype:?}",
            source.initializer
        );
        let bytes = weights.bytes(weight).with_context(|| {
            format!(
                "DFlash output projection '{}' has no initializer bytes",
                source.initializer
            )
        })?;
        anyhow::ensure!(
            bytes.len() == shape[0] * shape[1] * dtype.byte_size(),
            "DFlash output projection '{}' holds {} bytes for shape {shape:?} {dtype:?}, which \
             needs {}",
            source.initializer,
            bytes.len(),
            shape[0] * shape[1] * dtype.byte_size()
        );
        let value =
            Value::from_raw_bytes(bytes.to_vec(), &[shape[0] as i64, shape[1] as i64], dtype)
                .map_err(|error| {
                    anyhow::anyhow!(
                        "materialize DFlash output projection '{}': {error}",
                        source.initializer
                    )
                })?;
        self.worker
            .shared_initializers
            .borrow_mut()
            .insert(key, std::rc::Rc::new(clone_value(&value)?));
        Ok(value)
    }

    /// Read the declared `[vocab, hidden]` embedding table out of a component's
    /// ONNX artifact.
    ///
    /// The contract names both the component and the initializer, so this never
    /// guesses which weight is the embedding: a missing or non-2D initializer is
    /// an error naming the contract field that pointed at it.
    /// The declared embedding table, resident where the chain will gather it.
    ///
    /// Read from the artifact once and — for a device residency — uploaded
    /// once, for the runtime's life. A loaded package's artifact cannot change
    /// under it, so re-reading a `[vocab, hidden]` initializer per proposal
    /// buys nothing; re-uploading one per *draft token* would cost more than
    /// the proposal it feeds. The cache is keyed by residency as well as by
    /// name, because a host table and a device mirror are different tensors
    /// answering the same question.
    pub fn embedding_table_resident(
        &self,
        source: &nxrt_metadata::TokenEmbeddingSource,
        residency: super::device_ops::Residency,
    ) -> anyhow::Result<std::rc::Rc<EmbeddingTable>> {
        let (component, table) = (source.component.as_str(), source.table.as_str());
        // The declared normalizer is part of what the cached rows *are*, so it
        // is part of what identifies them. Keyed on the bits rather than the
        // value because a cache key has to be hashable and total.
        let key = (
            component.to_string(),
            table.to_string(),
            residency.cache_key(),
            source.scale.map(f32::to_bits),
        );
        if let Some(cached) = self.worker.embedding_tables.borrow().get(&key) {
            return Ok(std::rc::Rc::clone(cached));
        }
        let loaded = std::rc::Rc::new(self.embedding_table(source)?.into_residency(
            residency,
        ).with_context(|| {
            format!("failed to make embedding table '{table}' of component '{component}' resident on {residency}")
        })?);
        self.worker
            .embedding_tables
            .borrow_mut()
            .insert(key, std::rc::Rc::clone(&loaded));
        Ok(loaded)
    }

    /// How many times an embedding table was read out of an artifact.
    ///
    /// The cache above is a performance contract, not an implementation detail:
    /// a multi-round speculative decode that re-read the table would be correct
    /// and unusably slow, which is the class of regression a throughput number
    /// does not attribute. This is what a test holds to one read per table.
    pub fn embedding_table_loads(&self) -> u64 {
        self.worker.counters.embedding_table_loads.get()
    }

    pub fn embedding_table(
        &self,
        source: &nxrt_metadata::TokenEmbeddingSource,
    ) -> anyhow::Result<EmbeddingTable> {
        let (component, table) = (source.component.as_str(), source.table.as_str());
        let path = self
            .backend
            .models
            .assets
            .directory
            .model_paths
            .get(component)
            .with_context(|| {
                format!("token_embedding names component '{component}', which has no ONNX artifact")
            })?
            .to_path_buf();
        let (graph, weights) = nxrt_loader::load_model_with_weights(
            &path,
            &self.backend.models.assets.onnx_load_limits,
        )
        .with_context(|| format!("failed to read '{component}' to gather '{table}'"))?;
        let (value_id, info) = graph
            .values()
            .iter()
            .find(|(_, value)| value.name.as_deref() == Some(table))
            .with_context(|| {
                format!(
                    "token_embedding.table '{table}' is not a value in component '{component}' \
                     ({})",
                    path.display()
                )
            })?;
        let weight = graph.initializers().get(&value_id).with_context(|| {
            format!("token_embedding.table '{table}' in '{component}' is not an initializer")
        })?;
        let shape = nxrt_ir::as_static_shape(info.shape()).with_context(|| {
            format!("token_embedding.table '{table}' has no static [vocab, hidden] shape")
        })?;
        anyhow::ensure!(
            shape.len() == 2,
            "token_embedding.table '{table}' must be a [vocab, hidden] matrix, found rank {}",
            shape.len()
        );
        let (vocab, hidden) = (shape[0], shape[1]);
        let dtype = super::device_ops::workflow_value_dtype(info.dtype()).with_context(|| {
            format!(
                "token_embedding.table '{table}' of component '{component}' has element type {:?} \
                 ({}), which the workflow value currency does not carry",
                info.dtype(),
                path.display()
            )
        })?;
        let bytes = weights
            .bytes(weight)
            .with_context(|| format!("token_embedding.table '{table}' has no weight bytes"))?;
        anyhow::ensure!(
            bytes.len() == vocab * hidden * dtype.byte_size(),
            "token_embedding.table '{table}' holds {} bytes for a [{vocab}, {hidden}] {dtype:?} \
             matrix, which needs {}",
            bytes.len(),
            vocab * hidden * dtype.byte_size()
        );
        // The declared normalizer is applied once, to the table, rather than
        // per gathered row: the proposer consumes the target's *scaled*
        // embedding at every step, and a real vocabulary would otherwise pay
        // the conversion per draft token.
        let rows = match source.scale {
            None => bytes.to_vec(),
            Some(scale) => scaled_rows(bytes, dtype, scale).with_context(|| {
                format!(
                    "failed to apply the declared token_embedding.scale {scale} to \
                     '{table}' of component '{component}'"
                )
            })?,
        };
        self.worker.counters.embedding_table_loads.set(
            self.worker
                .counters
                .embedding_table_loads
                .get()
                .saturating_add(1),
        );
        Ok(EmbeddingTable {
            vocab,
            hidden,
            value: Value::from_raw_bytes(
                rows,
                &[
                    i64::try_from(vocab).context("embedding vocabulary exceeds i64")?,
                    i64::try_from(hidden).context("embedding width exceeds i64")?,
                ],
                dtype,
            )
            .map_err(|error| {
                anyhow::anyhow!("failed to materialize embedding table '{table}': {error}")
            })?,
        })
    }
}

/// `bytes`, reinterpreted as `dtype` elements and multiplied by `scale`.
///
/// The multiply is done in `f32` and rounded back, which is what a graph
/// constant folded into a half-precision model computes. Only the float types
/// a table can hold are supported: scaling an integer table would quantize the
/// factor away silently, so it is refused with a diagnostic instead.
fn scaled_rows(bytes: &[u8], dtype: DataType, scale: f32) -> anyhow::Result<Vec<u8>> {
    Ok(match dtype {
        DataType::Float32 => bytes
            .chunks_exact(4)
            .flat_map(|chunk| {
                (f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * scale).to_le_bytes()
            })
            .collect(),
        DataType::Float16 => bytes
            .chunks_exact(2)
            .flat_map(|chunk| {
                half::f16::from_f32(half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32() * scale)
                    .to_le_bytes()
            })
            .collect(),
        DataType::BFloat16 => bytes
            .chunks_exact(2)
            .flat_map(|chunk| {
                half::bf16::from_f32(
                    half::bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32() * scale,
                )
                .to_le_bytes()
            })
            .collect(),
        other => anyhow::bail!(
            "token_embedding.scale is declared for a {other:?} table; a normalizer is only \
             meaningful on a float table, so either drop the scale or export the table scaled"
        ),
    })
}

fn clone_pipeline_tensors(values: &PipelineTensors) -> anyhow::Result<PipelineTensors> {
    values
        .iter()
        .map(|(name, value)| Ok((name.clone(), clone_value(value)?)))
        .collect()
}

#[allow(clippy::arc_with_non_send_sync)]
fn alias_with_shape(value: Value, shape: &[i64]) -> nxrt_model_io::Result<Value> {
    Value::alias_with_shape(std::sync::Arc::new(value), shape)
}

fn validate_probability_rows(
    values: &[f32],
    rows: usize,
    width: usize,
    name: &str,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        values.len() == rows * width,
        "DFlash probability output '{name}' has {} elements, expected {rows} * {width}",
        values.len()
    );
    for (row_index, row) in values.chunks_exact(width).enumerate() {
        anyhow::ensure!(
            row.iter()
                .all(|probability| probability.is_finite() && *probability >= 0.0),
            "DFlash probability output '{name}' row {row_index} contains a negative or non-finite \
             value"
        );
        let total: f32 = row.iter().sum();
        anyhow::ensure!(
            total.is_finite() && (total - 1.0).abs() <= 1e-4,
            "DFlash probability output '{name}' row {row_index} sums to {total}, expected 1; \
             rejection sampling requires normalized proposal probabilities"
        );
    }
    Ok(())
}

fn actual_verification_rows(logits: &Value) -> anyhow::Result<usize> {
    let rows = match logits.shape() {
        [rows, vocab] if *rows > 0 && *vocab > 0 => *rows,
        [1, rows, vocab] if *rows > 0 && *vocab > 0 => *rows,
        shape => anyhow::bail!(
            "physical verifier logits have shape {shape:?}; declare one nonempty request row with explicit position/vocabulary axes"
        ),
    };
    usize::try_from(rows).context("physical verifier row extent exceeds addressable memory")
}

/// Flat-block rejection sampling against actual proposer q. The canonical
/// target processor state sees only the accepted path, including the bonus or
/// residual correction, and never the verifier's uncommitted suffix.
fn verify_dflash_processed_rows(
    target_logits: &[f32],
    vocabulary: usize,
    proposal: &DFlashProposal,
    mode: DFlashVerificationMode,
    policy: &mut super::token_policy::PreparedTokenPolicy,
    tokenizer: &nxrt_model_io::Tokenizer,
) -> anyhow::Result<DFlashAcceptance> {
    let sampling = matches!(mode, DFlashVerificationMode::Sampling { .. });
    let mut rng = StdRng::seed_from_u64(proposal.verification_seed);
    let mut accepted = 0;
    let mut committed = Vec::new();
    let mut rejected_at = None;
    for position in 0..=proposal.tokens.len() {
        if policy.finished() {
            break;
        }
        let start = position
            .checked_mul(vocabulary)
            .context("DFlash target row offset overflow")?;
        let end = start
            .checked_add(vocabulary)
            .context("DFlash target row end overflow")?;
        let target = policy.process_target(target_logits.get(start..end).context(
            "DFlash physical verifier omitted an accepted-prefix target distribution",
        )?)?;
        let (token, is_accepted) = if let Some(&draft) = proposal.tokens.get(position) {
            let draft = u32::try_from(draft).context("DFlash proposal token is outside TokenId")?;
            if !sampling {
                let token = target.greedy_token();
                (token, token == draft)
            } else {
                let probabilities=proposal.probabilities.as_ref().context("DFlash actual proposal omitted q; do not substitute the masked target distribution")?;
                anyhow::ensure!(
                    probabilities.vocabulary() == vocabulary,
                    "DFlash actual q and target vocabulary differ; export one exact vocabulary mapping"
                );
                let q = probabilities.row(position)?;
                let p = target.probabilities();
                let q_token = *q
                    .get(draft as usize)
                    .context("DFlash draft is outside its actual proposal q")?;
                anyhow::ensure!(
                    q_token.is_finite() && q_token > 0.,
                    "DFlash proposed token {draft} has invalid actual q={q_token}; export the distribution that really sampled it"
                );
                if rng.random::<f32>() * q_token < p[draft as usize] {
                    (draft, true)
                } else {
                    let mut residual = policy.scratch_probabilities(vocabulary)?;
                    for (r, (p, q)) in residual.as_mut_slice().iter_mut().zip(p.iter().zip(q)) {
                        *r = (p - q).max(0.);
                    }
                    let total: f32 = residual.iter().sum();
                    anyhow::ensure!(
                        total.is_finite() && total > 0.,
                        "DFlash rejection has no positive target-minus-actual-proposal correction mass; inspect the exported proposal distribution"
                    );
                    for r in residual.as_mut_slice().iter_mut() {
                        *r /= total;
                    }
                    (
                        u32::try_from(sample_probability_row(&residual, rng.random())?)
                            .context("DFlash residual correction exceeds TokenId")?,
                        false,
                    )
                }
            }
        } else {
            let token = if sampling {
                u32::try_from(sample_probability_row(
                    target.probabilities(),
                    rng.random(),
                )?)
                .context("DFlash bonus exceeds TokenId")?
            } else {
                target.greedy_token()
            };
            policy.commit_accepted(target, token, tokenizer)?;
            committed.push(i64::from(token));
            break;
        };
        policy.commit_accepted(target, token, tokenizer)?;
        committed.push(i64::from(token));
        if is_accepted {
            accepted += 1;
        } else {
            rejected_at = Some(position);
            break;
        }
    }
    Ok(DFlashAcceptance {
        accepted,
        rejected_at,
        committed,
    })
}

fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let max = logits
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .map(|value| value / temperature)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        let mut probabilities = vec![0.0; logits.len()];
        if !probabilities.is_empty() {
            probabilities[0] = 1.0;
        }
        return probabilities;
    }
    let mut probabilities = logits
        .iter()
        .map(|value| {
            if value.is_finite() {
                (value / temperature - max).exp()
            } else {
                0.0
            }
        })
        .collect::<Vec<_>>();
    let total: f32 = probabilities.iter().sum();
    if total > 0.0 && total.is_finite() {
        for probability in &mut probabilities {
            *probability /= total;
        }
    }
    probabilities
}

fn sample_probability_row(probabilities: &[f32], draw: f32) -> anyhow::Result<usize> {
    anyhow::ensure!(
        !probabilities.is_empty(),
        "cannot sample an empty DFlash probability row"
    );
    anyhow::ensure!(
        probabilities
            .iter()
            .all(|probability| probability.is_finite() && *probability >= 0.0),
        "DFlash sampling distribution contains a negative or non-finite probability"
    );
    let total: f32 = probabilities.iter().sum();
    anyhow::ensure!(
        total.is_finite() && total > 0.0,
        "DFlash sampling distribution has total probability {total}"
    );
    let target = draw.clamp(0.0, 1.0 - f32::EPSILON) * total;
    let mut cumulative = 0.0f32;
    for (index, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if target < cumulative {
            return Ok(index);
        }
    }
    Ok(probabilities.len() - 1)
}

/// A dense `[vocab, hidden]` row-major embedding table read from a component,
/// held in one residency.
///
/// The table is a *tensor*, not a host array: the gather that reads it happens
/// wherever the proposal chain runs, and a table that only ever exists on the
/// host forces every gathered row across the bus. Holding it as a `Value` is
/// what lets the same type describe the host copy and the device mirror.
pub struct EmbeddingTable {
    vocab: usize,
    hidden: usize,
    value: Value,
}

impl std::fmt::Debug for EmbeddingTable {
    /// A table's contents are a `[vocab, hidden]` matrix that may not even be
    /// host-readable, so the shape is the whole of what is printable.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingTable")
            .field("vocab", &self.vocab)
            .field("hidden", &self.hidden)
            .field("shape", &self.value.shape())
            .finish()
    }
}

impl EmbeddingTable {
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// The element type this table's rows are held in.
    ///
    /// A table is read out of the artifact in the type the export wrote, so
    /// this is the package's answer, not a runtime preference. The chain
    /// checks it against the fused proposer input it is written into.
    pub fn dtype(&self) -> DataType {
        self.value.dtype()
    }

    /// The table as a `[vocab, hidden]` tensor, for a residency-preserving
    /// gather.
    pub(crate) fn value(&self) -> &Value {
        &self.value
    }

    /// This table mirrored into `residency`, uploading once if it must.
    ///
    /// Takes the table by value because a mirror *replaces* it: the host copy a
    /// device chain was built from has no further reader, and at a real
    /// vocabulary keeping it alive alongside the mirror would double the
    /// footprint of the largest tensor in the package.
    pub(crate) fn into_residency(
        self,
        residency: super::device_ops::Residency,
    ) -> anyhow::Result<Self> {
        if super::device_ops::residency_of(&self.value)? == residency {
            return Ok(self);
        }
        anyhow::ensure!(
            residency != super::device_ops::Residency::Host,
            "an embedding table already resident on a device is not brought back to the host; \
             gather it where it is, or run this package on the host backend"
        );
        // Adoption is the seam's own crossing, so this upload is ordered against
        // the kernels that will read the table by the same fence every other
        // device write goes through — rather than by an invariant this function
        // would otherwise have to state and the next caller remember.
        let mirror = super::device_ops::tensor_ops_for_residency(residency)?
            .adopt(&self.value)
            .with_context(|| {
                format!(
                    "failed to make a [{}, {}] embedding table resident on {residency}",
                    self.vocab, self.hidden
                )
            })?;
        Ok(Self {
            vocab: self.vocab,
            hidden: self.hidden,
            value: mirror,
        })
    }

    /// The embedding row for `token`, widened to `f32`.
    ///
    /// An out-of-range id is an error rather than a clamp: a proposer that
    /// drafted an id the table cannot embed has left the declared vocabulary,
    /// and silently embedding row 0 would hide that. A device-resident table
    /// has no host rows to borrow and says so.
    ///
    /// One row is widened, never the table: at a real vocabulary a whole-table
    /// conversion is gigabytes to answer a question about 1536 numbers. The
    /// gather the chain actually runs stays in the table's own element type.
    pub fn row(&self, token: i64) -> anyhow::Result<Vec<f32>> {
        let index = usize::try_from(token)
            .ok()
            .filter(|index| *index < self.vocab)
            .with_context(|| {
                format!(
                    "token id {token} has no embedding row in a [{}, {}] table",
                    self.vocab, self.hidden
                )
            })?;
        let dtype = self.value.dtype();
        let element = dtype.byte_size();
        let bytes = self.value.as_raw_bytes().map_err(|error| {
            anyhow::anyhow!("this embedding table's rows cannot be read from the host: {error}")
        })?;
        let row = &bytes[index * self.hidden * element..(index + 1) * self.hidden * element];
        match dtype {
            DataType::Float32 => Ok(row
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()),
            DataType::Float16 => Ok(row
                .chunks_exact(2)
                .map(|chunk| half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect()),
            DataType::BFloat16 => Ok(row
                .chunks_exact(2)
                .map(|chunk| half::bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32())
                .collect()),
            other => anyhow::bail!(
                "an embedding row of a {other:?} table has no lossless f32 widening; gather it \
                 in its own element type instead of reading rows"
            ),
        }
    }
}

impl<'a> ChainedPlan<'a> {
    fn resolve(
        contract: &'a SpeculativeContract,
        workflow: &'a WorkflowSpec,
    ) -> anyhow::Result<Self> {
        let SpeculativeProposalExecution::Chained {
            token_embedding_input,
            logits_output,
            recurrent,
            folded_carry_output,
            folded_carry_seed,
            token_embedding,
        } = &contract.proposal_execution
        else {
            anyhow::bail!(
                "speculative.proposal_execution is not `chained`; block proposers emit their \
                 whole block in one invocation and need no proposal chain"
            );
        };
        anyhow::ensure!(
            !recurrent.is_empty() || folded_carry_output.is_some(),
            "a chained proposer must declare at least one of `recurrent` or \
             `folded_carry_output`"
        );
        let (proposer_bindings, proposer_outputs) =
            component_invocation(&workflow.steps, &contract.proposer).with_context(|| {
                format!(
                    "speculative proposer '{}' is never invoked by the workflow, so its ports \
                     cannot be bound",
                    contract.proposer
                )
            })?;
        let folded_carry_seed_value = match folded_carry_seed {
            Some(seed) => {
                anyhow::ensure!(
                    seed.component == contract.target,
                    "folded_carry_seed.component '{}' must be the speculative target '{}'",
                    seed.component,
                    contract.target
                );
                let (_, target_outputs) = component_invocation(&workflow.steps, &contract.target)
                    .with_context(|| {
                    format!(
                        "speculative target '{}' is never invoked by the workflow",
                        contract.target
                    )
                })?;
                Some(
                    target_outputs
                        .get(&seed.output)
                        .with_context(|| {
                            format!(
                                "folded_carry_seed names target output '{}', which the workflow \
                                 does not bind to a value",
                                seed.output
                            )
                        })?
                        .clone(),
                )
            }
            None => None,
        };
        if folded_carry_output.is_some() {
            anyhow::ensure!(
                folded_carry_seed_value.is_some(),
                "a folded-carry proposer must declare `folded_carry_seed`"
            );
            anyhow::ensure!(
                token_embedding.is_some(),
                "a folded-carry proposer must declare `token_embedding`"
            );
            let destination = contract
                .port_bindings
                .get("target_hidden_context")
                .map(String::as_str);
            anyhow::ensure!(
                destination == Some(token_embedding_input.as_str()),
                "a folded carry lands in the fused `token_embedding_input` ('{token_embedding_input}'), \
                 but port_bindings.target_hidden_context names {destination:?}"
            );
        }
        Ok(Self {
            proposer: &contract.proposer,
            token_embedding_input,
            logits_output,
            recurrent,
            folded_carry_output: folded_carry_output.as_deref(),
            folded_carry_seed_value,
            token_embedding: token_embedding.as_ref(),
            proposer_bindings,
            proposer_outputs,
            borrowed_state: borrowed_state_bindings(workflow, &contract.proposer)?,
        })
    }
}

/// The shape symbol on the fused proposer input's position axis, if it has one.
fn position_symbol(declaration: &nxrt_metadata::WorkflowComponent, port: &str) -> Option<String> {
    let shape = &declaration.ports.inputs.get(port)?.shape;
    if shape.len() < 3 {
        return None;
    }
    match &shape[shape.len() - 2] {
        nxrt_metadata::TensorDimension::Symbol(symbol) => Some(symbol.clone()),
        nxrt_metadata::TensorDimension::Fixed(_) | nxrt_metadata::TensorDimension::Any => None,
    }
}

/// Shape symbols a proposer's outputs declare that none of its inputs carry.
///
/// A chain step binds one position of each input, so every symbol an input
/// declares is re-bound per step and must never be hinted. What is left is the
/// symbols only the *outputs* mention — a vocabulary, a projected hidden width
/// — whose extents the workflow's own invocation of this same component already
/// proved: the SSA values it bound those outputs to are in this run, with
/// concrete shapes.
///
/// Without those extents an output has no resolvable shape, so no device buffer
/// can be sized for it and the run returns it through host memory — a download
/// of the full logits row, per draft token, which is the transfer the whole
/// chain exists to avoid.
///
/// A symbol two outputs disagree about is dropped rather than guessed: the
/// consequence of omitting a hint is the host fallback that was there before,
/// while the consequence of a wrong one would be a wrongly sized buffer.
fn proposer_output_symbols(
    declaration: &nxrt_metadata::WorkflowComponent,
    plan: &ChainedPlan<'_>,
    run: &PipelineTensors,
) -> std::collections::HashMap<String, i64> {
    let input_symbols = declaration
        .ports
        .inputs
        .values()
        .flat_map(|contract| &contract.shape)
        .filter_map(|dimension| match dimension {
            nxrt_metadata::TensorDimension::Symbol(symbol) => Some(symbol.as_str()),
            nxrt_metadata::TensorDimension::Fixed(_) | nxrt_metadata::TensorDimension::Any => None,
        })
        .collect::<std::collections::HashSet<_>>();

    let mut hints: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut conflicted: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (port, value_name) in plan.proposer_outputs {
        let Some(contract) = declaration.ports.outputs.get(port) else {
            continue;
        };
        let shape = &contract.shape;
        let Some(produced) = run.get(value_name) else {
            continue;
        };
        if produced.shape().len() != shape.len() {
            continue;
        }
        for (dimension, extent) in shape.iter().zip(produced.shape()) {
            let nxrt_metadata::TensorDimension::Symbol(symbol) = dimension else {
                continue;
            };
            if input_symbols.contains(symbol.as_str()) || *extent < 0 {
                continue;
            }
            match hints.get(symbol.as_str()) {
                Some(known) if known != extent => {
                    conflicted.insert(symbol.clone());
                }
                _ => {
                    hints.insert(symbol.clone(), *extent);
                }
            }
        }
    }
    for symbol in conflicted {
        hints.remove(&symbol);
    }
    hints
}

/// The axis of `port` carrying `symbol`, if the port declares it.
fn symbol_axis(
    declaration: &nxrt_metadata::WorkflowComponent,
    port: &str,
    symbol: &str,
) -> Option<usize> {
    let shape = &declaration.ports.inputs.get(port)?.shape;
    shape.iter().position(|dimension| {
        matches!(dimension, nxrt_metadata::TensorDimension::Symbol(name) if name == symbol)
    })
}

/// The shape one proposal step binds for the fused proposer input.
///
/// A chained step advances exactly one position, so the position axis — the one
/// before the feature axis — collapses to 1. Rank-1 and rank-2 fused inputs have
/// no separate position axis and are passed through unchanged.
fn single_position_shape(shape: &[i64]) -> Option<Vec<i64>> {
    if shape.is_empty() {
        return None;
    }
    let mut resolved = shape.to_vec();
    if resolved.len() >= 3 {
        let position = resolved.len() - 2;
        resolved[position] = 1;
    }
    Some(resolved)
}

/// The most recent position of a `[.., positions, features]` per-position
/// value, left where it already is.
///
/// A folded carry is a per-position hidden state: the seed covers every prompt
/// position, and a proposer step covers one. Both reduce the same way — take the
/// final position — so the loop never has to know which of the two it holds.
///
/// The position axis is the one before the feature axis, which is the same
/// layout [`single_position_shape`] collapses when it builds one step's fused
/// input: a carry and the fused input it lands in cannot disagree about where
/// positions are. A rank-2 or smaller carry has no separate position axis and
/// already holds exactly one position.
fn last_position_of_carry(
    ops: &dyn super::device_ops::ResidentTensorOps,
    value: &Value,
) -> anyhow::Result<Value> {
    let shape = value.shape();
    anyhow::ensure!(
        !shape.is_empty(),
        "a folded carry has rank 0, so it has no feature axis"
    );
    match shape.len() >= 3 {
        true => ops.last_along_axis(value, shape.len() - 2),
        false => clone_value(value),
    }
}

/// The `(rows, width)` of a `[.., width]` value, for the fused-input split.
fn trailing_rows_and_width(value: &Value, role: &str) -> anyhow::Result<(usize, usize)> {
    let shape = value.shape();
    let width = usize::try_from(
        *shape
            .last()
            .with_context(|| format!("the {role} has rank 0, so it has no feature axis"))?,
    )
    .with_context(|| format!("the {role} has a negative width"))?;
    anyhow::ensure!(
        width > 0,
        "the {role} has a zero-width feature axis (shape {shape:?})"
    );
    Ok((value.numel() / width, width))
}

/// Clone a workflow value without changing where it lives.
///
/// A value backed by an allocation it owns — a native session's device buffer,
/// above all — is aliased in O(1) so it stays device-resident. Only an
/// owned-host-backing value is deep-copied.
fn clone_value(value: &Value) -> anyhow::Result<Value> {
    if let Some(aliased) = value.try_alias_clone() {
        return aliased
            .map_err(|error| anyhow::anyhow!("failed to alias a workflow value: {error}"));
    }
    value
        .clone_owned()
        .map_err(|error| anyhow::anyhow!("failed to clone a workflow value: {error}"))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod rollback_residency_tests;

#[cfg(test)]
mod named_version_driver_tests;

/// Preserve the single actual request authority even without a hosted sampler.
fn prepare_speculative_publication(
    tokenizer: Option<&nxrt_model_io::Tokenizer>,
    options: &GenerateOptions,
    scope: &crate::ProcessorAllocationScope,
    execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    policy: Option<&super::token_policy::PreparedTokenPolicy>,
) -> anyhow::Result<Option<std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>>>
{
    if let Some(policy) = policy {
        if let Some(projection) = &options.response_projection
            && let Some(plan) = policy.text_execution()
        {
            plan.validate_template(projection.template())?;
        }
        if let Some(prepared) = policy.publication_preparation() {
            anyhow::ensure!(
                prepared.allocation_scope().same_scope(scope),
                "speculative publication belongs to another processor scope; retain the actual request's prepared decoder"
            );
            return Ok(Some(prepared.clone()));
        }
    }
    let Some(tokenizer) = tokenizer else {
        return Ok(None);
    };
    crate::publication_decoder::PreparedPublicationDecoder::prepare(
        tokenizer, options, scope, execution,
    )
}
