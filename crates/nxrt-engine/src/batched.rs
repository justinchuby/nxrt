//! Native continuous batching and fixed request groups.

use crate::LogitsRow;

use crate::config::{
    FinishReason, GenerateOptions, GeneratePrompt, GenerateRequest, GenerateResult,
};
use crate::decode_loop::{
    DecodeLoopState, ProbabilitySnapshot, commit_selected_token, finish_result,
    reached_context_limit,
};
use crate::engine::{Engine, PendingNativePrefix, PrefixCapture, RecurrentPrefixes};
use crate::logits::{ProcessorChain, ProcessorContext, TokenId};
use crate::processors::{build_processor_chain, select_next_token_with_rng};
use crate::sampling::SamplingRng;
use anyhow::Context;
use nxrt_decode::batch::BatchedDecodeSession;
use nxrt_metadata::decoder_workflow::{CONTINUOUS_BATCH_CONTRACT, IterationPolicy};
use nxrt_model_io::DataType;
use nxrt_model_io::Tokenizer;
use nxrt_model_io::Value;
use nxrt_scheduler::policy::{AdmissionExpired, AdmissionOptions, AdmissionQueue};
use nxrt_scheduler::prefill::{DecodeRepayPacer, PrefillChunk};
use nxrt_scheduler::{PreemptionPolicy, Priority, PriorityPolicy, Scheduler};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::time::Instant;

use crate::pipeline::generation::CONTINUOUS_BATCH_CONTRACTS;
use crate::pipeline::{
    WorkflowGenerationCursor, WorkflowNodeHost, WorkflowNodeRequest, WorkflowRuntime,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContinuousBatchHandle {
    pub id: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ContinuousBatchEvent {
    Token {
        handle: ContinuousBatchHandle,
        token: crate::config::GenerateToken,
    },
    Finished {
        handle: ContinuousBatchHandle,
        result: GenerateResult,
    },
    Aborted {
        handle: ContinuousBatchHandle,
        outcome: crate::pipeline::TurnTransactionOutcome,
        error: String,
    },
}

#[derive(Debug)]
pub enum ContinuousBatchAdmission {
    Assigned {
        handle: ContinuousBatchHandle,
    },
    Rejected {
        handle: ContinuousBatchHandle,
        error: anyhow::Error,
    },
}

struct PendingContinuousRequest {
    handle: ContinuousBatchHandle,
    prefix_scope: Option<crate::PrefixCacheScope>,
    prompt_tokens: Vec<TokenId>,
    options: GenerateOptions,
    chain: ProcessorChain,
    max_context: Option<usize>,
}

struct ContinuousBatchRow {
    handle: ContinuousBatchHandle,
    prefix_scope: Option<crate::PrefixCacheScope>,
    context_tokens: Vec<TokenId>,
    options: GenerateOptions,
    chain: ProcessorChain,
    max_context: Option<usize>,
    state: DecodeLoopState,
    pending: Option<RowPending>,
    pending_rate: Option<crate::execution_metrics::RateStepObservation>,
    turn: ContinuousBatchTurn,
}

impl ContinuousBatchRow {
    fn resume_position(
        &mut self,
        decode: &mut dyn BatchedDecodeSession<'_>,
        index: usize,
    ) -> anyhow::Result<usize> {
        let len = decode
            .row_len(index)
            .with_context(|| format!("read continuous row {index} length"))?;
        anyhow::ensure!(
            len < self.context_tokens.len(),
            "continuous row {index} has no token at cursor {len} for {} context tokens; reset the row before retrying",
            self.context_tokens.len()
        );
        if len != 0 || self.options.cold_start || self.context_tokens.len() <= 1 {
            return Ok(len);
        }
        let restored = decode
            .try_restore_prefix_for_row(
                index,
                &self.context_tokens,
                self.prefix_scope
                    .as_ref()
                    .map(crate::PrefixCacheScope::as_bytes),
                self.options.semantic_prefix_len,
            )
            .with_context(|| format!("restore continuous row {index} prefix"))?;
        if restored > 0 {
            let actual = decode.row_len(index)?;
            anyhow::ensure!(
                actual == restored && restored < self.context_tokens.len(),
                "continuous row {index} reported {restored} cached rows at cursor {actual} for {} tokens; restore an exact prefix and leave the final logits row",
                self.context_tokens.len()
            );
            self.state.prefix_cache_hit_len = restored;
        }
        Ok(restored)
    }
}

/// A row's prepared next-token input after one decode step.
///
/// The per-row router decides this at extraction time so `advance_row` never
/// has to reason about device residency: a device-portable row already holds
/// the token id selected on the device (no host logits ever materialized),
/// while a host-required row carries the full `[vocab]` logits its chain and
/// logprobs need.
enum RowPending {
    /// Full host logits; the row's processor chain and sampler run in
    /// `advance_row`.
    HostLogits(LogitsRow),
    /// The token id already selected entirely on the device.
    DeviceToken(TokenId),
}

#[derive(Clone)]
struct ContinuousBatchRowBaseline {
    context_tokens: Vec<TokenId>,
    generated_tokens: Vec<TokenId>,
    generated_text: String,
    step: usize,
    prefix_cache_hit_len: usize,
    logprobs: Option<Vec<crate::config::TokenLogprob>>,
    rng: SamplingRng,
}

impl ContinuousBatchRowBaseline {
    fn capture(context_tokens: &[TokenId], state: &DecodeLoopState) -> anyhow::Result<Self> {
        anyhow::ensure!(
            state.custom_sampler.is_none(),
            "continuous batching cannot admit an atomic row turn with a custom sampler whose \
             state has no snapshot/restore contract; use isolated execution"
        );
        Ok(Self {
            context_tokens: context_tokens.to_vec(),
            generated_tokens: state.generated_tokens.clone(),
            generated_text: state.generated_text.clone(),
            step: state.step,
            prefix_cache_hit_len: state.prefix_cache_hit_len,
            logprobs: state.logprobs.clone(),
            rng: state.rng.clone(),
        })
    }

    fn restore(&self, row: &mut ContinuousBatchRow) {
        row.context_tokens.clone_from(&self.context_tokens);
        row.state
            .generated_tokens
            .clone_from(&self.generated_tokens);
        row.state.generated_text.clone_from(&self.generated_text);
        row.state.step = self.step;
        row.state.prefix_cache_hit_len = self.prefix_cache_hit_len;
        row.state.logprobs.clone_from(&self.logprobs);
        row.state.rng.clone_from(&self.rng);
        row.pending = None;
    }
}

struct ContinuousBatchTurn {
    authority: crate::pipeline::TurnTransaction,
    baseline: ContinuousBatchRowBaseline,
    backend: nxrt_decode::batch::BatchedRowSnapshot,
    output_baseline: usize,
    /// Offset into `staged_tokens` marking where the current workflow pass's
    /// provisional emits begin (0 initially; advanced on pass rollover so
    /// multi-pass staggered rows reconcile every pass accurately).
    pass_staged_start: usize,
    staged_tokens: Vec<TokenId>,
    staged_events: Vec<ContinuousBatchEvent>,
}

impl ContinuousBatchTurn {
    fn stage_token(&mut self, handle: ContinuousBatchHandle, token: crate::config::GenerateToken) {
        self.staged_tokens.push(token.token_id);
        self.staged_events
            .push(ContinuousBatchEvent::Token { handle, token });
    }

    fn stage_finished(&mut self, handle: ContinuousBatchHandle, result: GenerateResult) {
        self.staged_events
            .push(ContinuousBatchEvent::Finished { handle, result });
    }
}

/// Maximum live sequences for the loaded decoder, including both persistent
/// device batches and interleaved Native slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchingCapability {
    /// Maximum number of sequences that can be decoded concurrently in one
    /// shared forward pass. `None` means "not structurally capped": batching is
    /// supported and bounded only by memory and the operator's `--max-batch`.
    /// `Some(1)` means the decode path can only ever advance one sequence, so
    /// continuous batching is unavailable regardless of the requested width.
    max_concurrent_sequences: Option<usize>,
    /// Operator-facing explanation naming the backend / decode path and the
    /// reason for the limit. Safe to log and to surface over `/v1/resources`.
    reason: String,
}

impl BatchingCapability {
    /// Whether more than one sequence can share a decode step.
    pub fn supports_batching(&self) -> bool {
        !matches!(self.max_concurrent_sequences, Some(cap) if cap <= 1)
    }

    /// The structural cap on concurrently-decoded sequences, if any. `None`
    /// means "bounded only by memory / configuration".
    pub fn max_concurrent_sequences(&self) -> Option<usize> {
        self.max_concurrent_sequences
    }

    /// Operator-facing reason string describing the backend / decode path.
    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// Whether a requested batch width can be honored by this decode path.
    pub fn allows(&self, requested: usize) -> bool {
        match self.max_concurrent_sequences {
            None => true,
            Some(cap) => requested <= cap,
        }
    }

    /// The batch width that will actually take effect for `requested`: the
    /// request clamped to `[1, cap]` (or just floored at 1 when uncapped).
    pub fn effective_max_batch(&self, requested: usize) -> usize {
        match self.max_concurrent_sequences {
            None => requested.max(1),
            Some(cap) => requested.clamp(1, cap),
        }
    }
}

/// Synchronous continuous-batch manager for persistent device batches and interleaved slots.
///
/// Requests are submitted into a FIFO queue and admitted into a fixed number of
/// physical decode rows. Each `step` samples one token for rows that have
/// pending logits, emits token/result events, evicts finished rows, admits queued
/// requests into freed slots, then prepares logits for the next step.
pub struct ContinuousBatchManager<'a> {
    decode: Box<dyn BatchedDecodeSession<'a> + 'a>,
    tokenizer: &'a Tokenizer,
    vocabulary: crate::pipeline::token_policy::SelectionVocabulary,
    allocation_scope: crate::ProcessorAllocationScope,
    /// Every token id this model ends on, resolved once when the manager is
    /// built. Held here because the manager cannot reach the package's workflow
    /// itself, and reading only the tokenizer's first id is what made a
    /// multi-EOS model run past its end on the batched route while stopping
    /// correctly on the single-row one.
    end_tokens: crate::engine::EndTokenPolicy,
    metadata_max_context: Option<usize>,
    static_max_len: usize,
    queue: AdmissionQueue<PendingContinuousRequest>,
    rows: Vec<Option<ContinuousBatchRow>>,
    admissions: VecDeque<ContinuousBatchAdmission>,
    events: VecDeque<ContinuousBatchEvent>,
    next_handle: usize,
    /// Device→host logits transfer accounting for the per-row router. Populated
    /// only when the backend hands back a device-resident buffer
    /// ([`nxrt_decode::batch::BatchStepLogits::Device`]); it counts the full
    /// vocabulary copies paid for host-required rows separately from the 4-byte
    /// token ids read back for device-sampled rows, so a caller can prove a
    /// mixed batch moved `(host-required rows) x vocab x 4` bytes rather than
    /// `(all rows) x vocab x 4`.
    routed_stats: nxrt_decode::batch::LogitsD2hStats,
    used_device_routing: bool,
    occupancy: BatchOccupancy,
    /// The interpreter over this package's loop, re-authored to declare
    /// `onnx-genai.continuous-batch`.
    ///
    /// Every `step` is one iteration of *that* loop: the bound, the liveness
    /// predicate, the carried cells and the emit that publishes the token
    /// stream are read from the authored document, and the row-major forward
    /// pass below is reached because the body's node names the contract this
    /// manager registers an executor for. Nothing here asks what kind of
    /// package it holds.
    runtime: Rc<WorkflowRuntime>,
    /// The in-flight interpretation, held between externally driven steps.
    ///
    /// A server drives a batch one step at a time and admits work between
    /// steps, so the manager cannot call a function that loops to completion —
    /// but it must run *the same loop*, which is what the cursor gives it.
    cursor: Option<WorkflowGenerationCursor>,
    /// Iteration bound the authored loop is started with.
    iteration_bound: usize,
    /// Tokens this pass's executor committed, per positional row.
    ///
    /// Held against what the authored emit published — row by row, because a
    /// batch's emit accumulates one stream per row — so the declared emit stays
    /// load-bearing: a row whose tokens stopped reaching the stream would
    /// otherwise be invisible behind the event queue the caller actually reads.
    committed_per_row: Vec<Vec<i64>>,
    /// Row/output-head pairs whose provisional authored emits must be restored
    /// after the current cursor iteration returns from the hosted node.
    pending_output_rollbacks: Vec<(usize, usize)>,
    /// Declared passes this manager has completed.
    ///
    /// A pass that ended while work remained would restart transparently on the
    /// next `step`, so premature termination self-heals and is invisible in the
    /// token stream. Counting passes is what makes it visible: a batch driven
    /// to completion is one pass.
    passes: usize,
    /// Adaptive chunked-prefill + decode-repay pacer active when the underlying
    /// batched session supports multi-token chunked prefill.
    prefill_pacer: DecodeRepayPacer,
}

/// How many sequences actually shared each batched forward pass.
///
/// A server can admit many concurrent generations and still decode them one at
/// a time — an admission gauge counts requests in flight, not rows co-decoded,
/// so it cannot tell continuous batching from serialization. This counts the
/// rows carried by each forward the manager issues, so the distinction is
/// observable rather than inferred from latency.
///
/// `steps` counts forwards, not tokens: prompt-context steps advance rows
/// without emitting a token, and they are batched too.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchOccupancy {
    /// Batched forward passes issued by this manager.
    pub steps: u64,
    /// Sum over steps of the rows advanced by that step.
    pub rows_advanced: u64,
    /// Largest number of rows advanced by any single step.
    pub max_rows_in_step: usize,
    /// Physical decode rows the manager owns.
    pub max_batch: usize,
}

/// The manager-owned state of one physical decode row.
///
/// This is diagnostic evidence of row ownership and residency; it deliberately
/// exposes positions and handles rather than mutable decode/KV storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuousBatchRowDiagnostic {
    pub physical_row: usize,
    pub handle: Option<ContinuousBatchHandle>,
    pub logical_tokens: usize,
    pub generated_tokens: usize,
    pub has_pending_token: bool,
    pub resident_tokens: usize,
}

/// Snapshot of the live batch ownership and publication domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuousBatchDiagnostic {
    pub rows: Vec<ContinuousBatchRowDiagnostic>,
    pub queued_handles: Vec<ContinuousBatchHandle>,
    pub committed_output_journal: Vec<Vec<i64>>,
    pub pending_token_handles: Vec<ContinuousBatchHandle>,
    pub pending_completion_handles: Vec<ContinuousBatchHandle>,
    pub pending_abort_handles: Vec<ContinuousBatchHandle>,
}

impl BatchOccupancy {
    /// Mean rows per batched forward, or `None` before any forward ran.
    ///
    /// Strictly greater than 1.0 exactly when some forward carried more than
    /// one sequence, which is the property that distinguishes real continuous
    /// batching from serialized decode.
    pub fn mean_rows_per_step(&self) -> Option<f64> {
        (self.steps > 0).then(|| self.rows_advanced as f64 / self.steps as f64)
    }

    /// Peak fraction of the physical batch that was ever co-decoded, in `0.0..=1.0`.
    pub fn peak_utilization(&self) -> f64 {
        if self.max_batch == 0 {
            return 0.0;
        }
        self.max_rows_in_step as f64 / self.max_batch as f64
    }

    fn record_step(&mut self, rows: usize) {
        self.steps += 1;
        self.rows_advanced += rows as u64;
        self.max_rows_in_step = self.max_rows_in_step.max(rows);
    }
}

mod admission;
mod decode;
mod iteration;
impl<'a> ContinuousBatchManager<'a> {
    #[allow(
        clippy::too_many_arguments,
        reason = "one private row constructor explicitly binds decode, tokenizer, sampled domain, options and allocation authority"
    )]
    fn new(
        mut decode: Box<dyn BatchedDecodeSession<'a> + 'a>,
        tokenizer: &'a Tokenizer,
        end_tokens: crate::engine::EndTokenPolicy,
        metadata_max_context: Option<usize>,
        declared_output_width: Option<usize>,
        max_batch: usize,
        runtime: Rc<WorkflowRuntime>,
        allocation_scope: crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        if max_batch == 0 {
            anyhow::bail!("continuous batch max_batch must be greater than zero");
        }
        for row in 0..max_batch {
            decode.snapshot_row(row).map_err(|error| {
                anyhow::anyhow!(
                    "cannot admit atomic continuous-batch rows: backend row {row} has no complete \
                     snapshot/restore contract: {error}"
                )
            })?;
            decode
                .deactivate_row(row)
                .map_err(|e| anyhow::anyhow!("Failed to initialize continuous row {row}: {e}"))?;
        }
        let static_max_len = decode.max_len();
        let vocabulary = crate::pipeline::token_policy::SelectionVocabulary::for_decoder_workflow(
            runtime.workflow_spec(),
            tokenizer,
            declared_output_width,
        )?;
        Ok(Self {
            decode,
            tokenizer,
            vocabulary,
            allocation_scope,
            end_tokens,
            metadata_max_context,
            static_max_len,
            queue: AdmissionQueue::default(),
            rows: (0..max_batch).map(|_| None).collect(),
            admissions: VecDeque::new(),
            events: VecDeque::new(),
            next_handle: 0,
            routed_stats: nxrt_decode::batch::LogitsD2hStats::default(),
            used_device_routing: false,
            occupancy: BatchOccupancy {
                max_batch,
                ..Default::default()
            },
            runtime,
            cursor: None,
            // A continuous batch has no global token budget: each row carries
            // its own `max_new_tokens`, which the executor's token policy
            // applies, and the batch itself runs while any row is live. The
            // authored loop still declares a bound, so it is given the longest
            // sequence the package says it can hold — a bound that is real
            // rather than a number invented to be large.
            iteration_bound: metadata_max_context.unwrap_or(static_max_len).max(1),
            committed_per_row: vec![Vec::new(); max_batch],
            pending_output_rollbacks: Vec::new(),
            passes: 0,
            prefill_pacer: DecodeRepayPacer::default(),
        })
    }

    /// Queue a request for the next available decode row.
    pub fn submit(&mut self, request: GenerateRequest) -> anyhow::Result<ContinuousBatchHandle> {
        self.submit_with_admission(request, AdmissionOptions::default())
    }

    /// Queue a request with a priority and optional latest start time.
    /// A missed deadline before submission returns AdmissionExpired. A
    /// queued timeout emits one Rejected admission when the manager runs.
    /// Once selected, a row runs under the usual commit and cancel rules.
    pub fn submit_with_admission(
        &mut self,
        request: GenerateRequest,
        admission: AdmissionOptions,
    ) -> anyhow::Result<ContinuousBatchHandle> {
        self.enqueue(request, admission, None)
    }

    /// Queue a request in a trusted host's prefix reuse partition. A Native
    /// slot can share eligible blocks with named sessions in the same scope.
    /// The partition follows the request through scheduling and slot reuse.
    /// Use `AdmissionOptions::default()` for ordinary queue priority.
    pub fn submit_in_scope(
        &mut self,
        request: GenerateRequest,
        scope: crate::PrefixCacheScope,
        admission: AdmissionOptions,
    ) -> anyhow::Result<ContinuousBatchHandle> {
        self.enqueue(request, admission, Some(scope))
    }

    fn enqueue(
        &mut self,
        request: GenerateRequest,
        admission: AdmissionOptions,
        prefix_scope: Option<crate::PrefixCacheScope>,
    ) -> anyhow::Result<ContinuousBatchHandle> {
        let check_deadline = || -> Result<(), AdmissionExpired> {
            if admission
                .start_before
                .is_some_and(|limit| Instant::now() >= limit)
            {
                return Err(AdmissionExpired);
            }
            Ok(())
        };
        check_deadline()?;
        let handle = ContinuousBatchHandle {
            id: self.next_handle,
        };
        self.next_handle += 1;
        request.options.validate()?;
        let mut options = request.options;
        crate::engine::apply_eos_policy(&mut options, &self.end_tokens)?;
        let prompt_tokens = match request.prompt {
            GeneratePrompt::TokenIds(tokens) => tokens,
            GeneratePrompt::TokenRows(_) => {
                anyhow::bail!("multi-row prompts are supported only by workflow pipelines")
            }
            GeneratePrompt::Text(text) => self
                .tokenizer
                .encode(&text)
                .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}"))?,
        };
        if prompt_tokens.is_empty() {
            anyhow::bail!("prompt must contain at least one token");
        }
        let max_context = self.max_context_for_request(&options);
        let text_execution = options
            .prepare_text_execution(
                Some(self.tokenizer),
                &self.allocation_scope,
                if matches!(
                    options.constraint,
                    Some(crate::GenerateConstraint::LarkCatalog { .. })
                ) {
                    crate::text_execution::TextExecutionDemand::Required
                } else {
                    crate::text_execution::TextExecutionDemand::IfProjected
                },
            )
            .map_err(crate::ProcessorConfigurationError::classify)?;
        if let Some(execution) = &text_execution {
            execution
                .prepare_tool_catalog(&options, &crate::ToolCallPolicy::Disabled)
                .map_err(crate::ProcessorConfigurationError::classify)?;
        }
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            self.tokenizer,
            &options,
            &self.allocation_scope,
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut chain = build_processor_chain(
            &options,
            Some(self.tokenizer),
            false,
            preparation.clone(),
            self.allocation_scope.clone(),
            Some(self.vocabulary),
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        chain.bind_publication_preparation(preparation)?;
        chain.bind_text_execution(text_execution)?;
        check_deadline()?;
        if reached_context_limit(prompt_tokens.len(), max_context) {
            self.admissions
                .push_back(ContinuousBatchAdmission::Assigned { handle });

            self.events.push_back(ContinuousBatchEvent::Finished {
                handle,
                result: finish_result(
                    self.tokenizer,
                    &[],
                    FinishReason::Length,
                    0,
                    None,
                    &options,
                    crate::publication_decoder::PublicationContext::from_chain(&chain),
                )?,
            });
            return Ok(handle);
        }
        self.queue.push(
            admission,
            PendingContinuousRequest {
                handle,
                prefix_scope,
                prompt_tokens,
                options,
                chain,
                max_context,
            },
        );
        Ok(handle)
    }

    /// End the current pass, reconciling the declared emit with what the
    /// executor committed.
    ///
    /// A caller that stops stepping as soon as its results are in leaves the
    /// authored loop one liveness read short of ending, and the cross-check in
    /// [`Self::finish_pass`] would never run — a check nobody reaches is not a
    /// check. Draining is what makes the declared emit load-bearing for the
    /// run-to-completion routes, which is where most batches are driven.
    pub fn drain(&mut self) -> anyhow::Result<()> {
        while self.cursor.is_some() {
            anyhow::ensure!(
                !self.has_pending_work(),
                "a continuous batch cannot be drained while {} rows and {} queued requests are \
                 still live",
                self.active_len(),
                self.pending_len()
            );
            self.step()?;
        }
        Ok(())
    }

    /// Assign queued requests to currently available decode rows.
    pub fn admit_pending(&mut self) {
        self.admit_available_rows();
    }

    /// Publish queued admissions before events, moving each item directly to
    /// the receiver. Call after registering a submit handle for immediate
    /// completions, or let the next drive_step deliver them.
    pub fn publish_ready(&mut self, receiver: &mut impl crate::BatchReceiver) {
        for admission in self.admissions.drain(..) {
            receiver.admission(admission);
        }
        for event in self.events.drain(..) {
            receiver.event(event);
        }
    }

    /// Advance a serving batch once, allowing backfill between calls.
    /// Admission precedes the forward. When the last row retires, reconcile
    /// the declared workflow emit even if all results were already delivered.
    /// On failure retire this manager and fail any outstanding routes. Never
    /// replay results already published to a consumer.
    pub fn drive_step(&mut self, receiver: &mut impl crate::BatchReceiver) -> anyhow::Result<()> {
        self.publish_ready(receiver);
        self.admit_pending();
        self.publish_ready(receiver);
        if self.has_pending_work() {
            self.step()?;
            self.publish_ready(receiver);
        }
        if self.is_idle() {
            self.drain()
                .context("reconcile continuous batch workflow emit after delivery")?;
        }
        Ok(())
    }

    /// Drain token/result events emitted by previous `submit` or `step` calls.
    pub fn poll(&mut self) -> Vec<ContinuousBatchEvent> {
        self.events.drain(..).collect()
    }

    pub fn poll_admissions(&mut self) -> Vec<ContinuousBatchAdmission> {
        self.admissions.drain(..).collect()
    }

    pub fn cancel_pending(&mut self, handle: ContinuousBatchHandle) -> bool {
        self.queue.cancel(|pending| pending.handle == handle)
    }

    /// Cancel a queued request or atomically abort an admitted row.
    ///
    /// An active row is first restored to its admission-time baseline, then
    /// released. Its staged token/completion events are discarded and replaced
    /// by one typed abort outcome.
    pub fn cancel(&mut self, handle: ContinuousBatchHandle) -> anyhow::Result<bool> {
        if self.cancel_pending(handle) {
            return Ok(true);
        }
        let Some(row) = self
            .rows
            .iter()
            .position(|row| row.as_ref().is_some_and(|row| row.handle == handle))
        else {
            return Ok(false);
        };
        self.abort_row(
            row,
            crate::pipeline::TurnAbortReason::Cancellation,
            "continuous batch request was cancelled".to_string(),
        )?;
        Ok(true)
    }

    pub fn max_batch(&self) -> usize {
        self.rows.len()
    }

    pub fn pending_len(&self) -> usize {
        self.queue.iter().len()
    }

    pub fn active_len(&self) -> usize {
        self.rows.iter().filter(|row| row.is_some()).count()
    }

    pub fn has_pending_work(&self) -> bool {
        self.pending_len() > 0 || self.active_len() > 0
    }

    pub fn is_idle(&self) -> bool {
        !self.has_pending_work() && self.events.is_empty()
    }

    /// Rows actually co-decoded per batched forward so far.
    ///
    /// Read this instead of an admitted-request gauge to tell whether the
    /// backend really advanced several sequences per step.
    pub fn occupancy(&self) -> BatchOccupancy {
        self.occupancy
    }

    /// Inspect the manager's current row ownership, logical/physical positions,
    /// and unpublished output journal without draining events.
    pub fn diagnostic(&self) -> anyhow::Result<ContinuousBatchDiagnostic> {
        let rows = self
            .rows
            .iter()
            .enumerate()
            .map(|(physical_row, row)| {
                let resident_tokens = self.decode.row_len(physical_row).map_err(|error| {
                    anyhow::anyhow!(
                        "failed to inspect continuous physical row {physical_row}: {error}"
                    )
                })?;
                Ok(ContinuousBatchRowDiagnostic {
                    physical_row,
                    handle: row.as_ref().map(|row| row.handle),
                    logical_tokens: row.as_ref().map_or(0, |row| row.context_tokens.len()),
                    generated_tokens: row
                        .as_ref()
                        .map_or(0, |row| row.state.generated_tokens.len()),
                    has_pending_token: row.as_ref().is_some_and(|row| row.pending.is_some()),
                    resident_tokens,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut pending_token_handles = Vec::new();
        let mut pending_completion_handles = Vec::new();
        let mut pending_abort_handles = Vec::new();
        for event in &self.events {
            match event {
                ContinuousBatchEvent::Token { handle, .. } => pending_token_handles.push(*handle),
                ContinuousBatchEvent::Finished { handle, .. } => {
                    pending_completion_handles.push(*handle);
                }
                ContinuousBatchEvent::Aborted { handle, .. } => {
                    pending_abort_handles.push(*handle);
                }
            }
        }
        Ok(ContinuousBatchDiagnostic {
            rows,
            queued_handles: self.queue.iter().map(|request| request.handle).collect(),
            committed_output_journal: self.committed_per_row.clone(),
            pending_token_handles,
            pending_completion_handles,
            pending_abort_handles,
        })
    }

    /// Cumulative device→host logits transfer cost of the backend driving this
    /// manager.
    ///
    /// When the backend hands back a device-resident logits buffer, the per-row
    /// router owns the transfers and this returns the router's accounting: full
    /// vocabulary copies charged only to host-required rows, plus the 4-byte
    /// token ids read back for device-sampled rows. Otherwise it reports the
    /// measured readback cost. Host-only slots have no D2H traffic.
    pub fn logits_d2h_stats(&self) -> Option<nxrt_decode::batch::LogitsD2hStats> {
        if self.used_device_routing {
            Some(self.routed_stats)
        } else {
            self.decode.logits_d2h_stats()
        }
    }
}

mod generation;
use generation::*;

fn native_token_ids(next_token_ids: &[i64]) -> nxrt_model_io::Result<Vec<crate::logits::TokenId>> {
    next_token_ids
        .iter()
        .map(|&id| {
            crate::logits::TokenId::try_from(id).map_err(|_| {
                nxrt_model_io::ModelIoError::InvalidArgument(format!(
                    "native continuous batch token id {id} is out of range for u32"
                ))
            })
        })
        .collect()
}

fn native_past_lens(position_ids: &[i64]) -> nxrt_model_io::Result<Vec<usize>> {
    position_ids
        .iter()
        .map(|&pos| {
            usize::try_from(pos).map_err(|_| {
                nxrt_model_io::ModelIoError::InvalidArgument(format!(
                    "native continuous batch position id {pos} is negative or out of range"
                ))
            })
        })
        .collect()
}

fn native_err(context: &str, err: anyhow::Error) -> nxrt_model_io::ModelIoError {
    nxrt_model_io::ModelIoError::InvalidArgument(format!("{context}: {err:#}"))
}

impl<'a> BatchedDecodeSession<'a> for NativeBatchedDecodeSession<'a> {
    fn batch_size(&self) -> usize {
        self.batch
    }

    fn max_len(&self) -> usize {
        self.max_len
    }

    fn row_len(&self, row: usize) -> nxrt_model_io::Result<usize> {
        self.session
            .batch_row_len(row)
            .map_err(|e| native_err("native continuous row_len", e))
    }

    fn active_rows(&self) -> Vec<usize> {
        self.session.active_batch_rows()
    }

    fn deactivate_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        self.session
            .deactivate_batch_row(row)
            .map_err(|e| native_err("native continuous deactivate_row", e))
    }

    fn assign_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        self.session
            .assign_batch_row(row)
            .map_err(|e| native_err("native continuous assign_row", e))
    }

    fn snapshot_row(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
        if !self.session.snapshot_batch_row_supported() {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(
                "native continuous batching cannot admit an atomic row turn because this \
                 decoder carries fixed recurrent/convolution state without an independent \
                 row-slice snapshot; use isolated execution"
                    .to_string(),
            ));
        }
        Ok(nxrt_decode::batch::BatchedRowSnapshot::new(
            row,
            self.session
                .batch_row_len(row)
                .map_err(|e| native_err("native continuous snapshot row length", e))?,
            self.session
                .batch_row_is_active(row)
                .map_err(|e| native_err("native continuous snapshot row activity", e))?,
        ))
    }

    fn restore_row(
        &mut self,
        row: usize,
        snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
    ) -> nxrt_model_io::Result<()> {
        snapshot.validate_row(row)?;
        self.session
            .restore_batch_row(row, snapshot.logical_len(), snapshot.active())
            .map_err(|e| native_err("native continuous restore_row", e))
    }

    fn step_select(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
        advance_rows: &[bool],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        let tokens = native_token_ids(next_token_ids)?;
        let past_lens = native_past_lens(position_ids)?;
        let step = self
            .session
            .decode_greedy_batch_ragged_logits(&tokens, &past_lens, advance_rows)
            .map_err(|e| native_err("native continuous step_select", e))?;
        self.accumulate_d2h(&step);
        // Physical-row indexed: `logits[slot]` is slot `slot`'s row. Move each
        // row into the trait's owned container — no per-row copy.
        Ok(nxrt_decode::batch::BatchStepLogits::HostRows(
            step.logits.into_iter().map(Some).collect(),
        ))
    }

    fn step_active(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        let active = self.session.active_batch_rows();
        if next_token_ids.len() != active.len() || position_ids.len() != active.len() {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native continuous step_active expects one input per active row: {} active, \
                 {} tokens, {} positions",
                active.len(),
                next_token_ids.len(),
                position_ids.len()
            )));
        }
        // Expand active-order inputs to full physical-slot arrays the ragged seam
        // expects (empty slots are held at advance=false so they neither grow nor
        // perturb the active rows).
        let tokens_active = native_token_ids(next_token_ids)?;
        let past_active = native_past_lens(position_ids)?;
        let mut tokens = vec![0_u32; self.batch];
        let mut past_lens = vec![0_usize; self.batch];
        let mut advances = vec![false; self.batch];
        for (active_index, &slot) in active.iter().enumerate() {
            tokens[slot] = tokens_active[active_index];
            past_lens[slot] = past_active[active_index];
            advances[slot] = true;
        }
        let mut step = self
            .session
            .decode_greedy_batch_ragged_logits(&tokens, &past_lens, &advances)
            .map_err(|e| native_err("native continuous step_active", e))?;
        self.accumulate_d2h(&step);
        // Gather into active-row order, moving each row out of the physical-slot
        // vector (no per-row copy).
        let mut rows = Vec::with_capacity(active.len());
        for &slot in &active {
            rows.push(Some(std::mem::take(&mut step.logits[slot])));
        }
        Ok(nxrt_decode::batch::BatchStepLogits::HostRows(rows))
    }

    fn logits_d2h_stats(&self) -> Option<nxrt_decode::batch::LogitsD2hStats> {
        Some(self.d2h)
    }
}

/// The manager exclusively borrows the same index used by named turns.
/// Each row can stage at most one publication. A miss is also remembered
/// so a prefill waiting for service at position zero never probes twice.
struct SlotPrefixes<'a> {
    store: Option<std::sync::Arc<nxrt_kv::TieredPrefixStore>>,
    identity: crate::native_decode::TieredPrefixIdentity,
    memory: crate::memory_authority::DomainBindings,
    recurrent: bool,
    radix: &'a mut RecurrentPrefixes,
    stats: &'a mut crate::config::RecurrentPrefixCacheStats,
    rows: Vec<Option<SlotPrefix>>,
}

enum SlotPrefix {
    Miss,
    Planned { end: usize, target: PrefixCapture },
    Staged(PendingNativePrefix),
}

impl SlotPrefixes<'_> {
    fn stage_at_boundary(
        &mut self,
        row: usize,
        native: &mut crate::native_decode::NativeDecodeSession,
    ) {
        let reached = self.rows[row].take_if(|state| {
            matches!(state, SlotPrefix::Planned { end, .. } if *end == native.current_len())
        });
        if let Some(SlotPrefix::Planned { target, .. }) = reached {
            self.rows[row] = target.stage(native, &self.memory).map(SlotPrefix::Staged);
        }
    }

    fn restore(
        &mut self,
        row: usize,
        native: &mut crate::native_decode::NativeDecodeSession,
        tokens: &[u32],
        scope: Option<crate::PrefixCacheScope>,
        hint: Option<usize>,
    ) -> anyhow::Result<usize> {
        self.rows[row] = Some(SlotPrefix::Miss);
        let recurrent = self.recurrent
            && (hint.is_some() || self.radix.may_improve(0))
            && !native.has_semantic_node_state()?;
        let hint = hint.filter(|&n| recurrent && n > 0 && n < tokens.len());
        let limit = hint.unwrap_or(tokens.len() - 1);
        let plan = if recurrent {
            self.radix
                .plan(native, scope, &tokens[..limit], hint.is_some(), self.stats)?
        } else {
            Default::default()
        };
        let best = plan.hit.as_ref().map_or(0, |entry| entry.snapshot.len());
        let mut restored = 0;
        // Hash and probe only blocks which could beat the radix hit. The
        // hint caps both searches and takes priority for publication.
        if let Some(store) = &self.store
            && limit / store.block_tokens() > best / store.block_tokens()
        {
            let (chain, sidecar) = native.tiered_prefix_block_chain(
                self.identity,
                scope,
                &tokens[..=limit],
                store.block_tokens(),
            );
            for (block, tier) in store.prefix_candidates(&chain, best, sidecar.as_deref()) {
                match native.import_tiered_prefix_block(&block, scope, None) {
                    Ok(()) => {
                        restored = block.token_len;
                        store.record_restored_tokens(restored);
                        tracing::info!(
                            row,
                            restored,
                            ?tier,
                            "restored tiered continuous-batch prefix"
                        );
                        break;
                    }
                    Err(error) => {
                        tracing::warn!(row, %error, "tiered prefix rejected, trying a shorter cut")
                    }
                }
            }
            if hint.is_none()
                && let Some(&(end, hash)) = chain.last()
                && end > restored.max(best)
            {
                self.rows[row] = Some(SlotPrefix::Planned {
                    end,
                    target: PrefixCapture::Tiered {
                        store: store.clone(),
                        scope,
                        hash,
                        sidecar,
                    },
                });
            }
        }
        if restored == 0
            && let Some(entry) = plan.hit
        {
            native.restore_affine_host_snapshot(&entry.snapshot, &entry.origin)?;
            restored = best;
            self.stats.hits += 1;
            self.stats.restored_tokens += restored as u64;
        }
        if let Some(target) = plan.capture {
            self.rows[row] = Some(SlotPrefix::Planned { end: limit, target });
            // A tiered hit can land exactly on the requested capture.
            self.stage_at_boundary(row, native);
        }
        Ok(restored)
    }
}

/// Multi-slot interleaved continuous-batch adapter for non-CUDA native
/// decoders (Drift Metal, CPU, hybrid GDN/Conv/PLE/QSA).
///
/// Each active row owns an isolated [`crate::native_decode::NativeSlotState`]
/// holding its full KV + recurrent/compressed state map. Switching slots on
/// the underlying [`crate::native_decode::NativeDecodeSession`] is an `O(1)`
/// pointer swap with zero tensor copies or Metal UMA buffer re-imports.
/// Exact checkpoints and tiered blocks use the same index and cuts as named sessions.
struct NativeSlotBatchedDecodeSession<'a> {
    session: &'a mut crate::native_decode::NativeDecodeSession,
    slots: Vec<crate::native_decode::NativeSlotState>,
    max_len: usize,
    prefixes: Option<SlotPrefixes<'a>>,
}

impl<'a> NativeSlotBatchedDecodeSession<'a> {
    fn new(
        session: &'a mut crate::native_decode::NativeDecodeSession,
        max_batch: usize,
        prefixes: Option<SlotPrefixes<'a>>,
    ) -> anyhow::Result<Self> {
        let limit = session.slot_continuous_batch_limit();
        if limit < 2 {
            anyhow::bail!(
                "multi-slot continuous batching is not enabled on this native decode session \
                 (pass --max-batch >= 2)"
            );
        }
        if max_batch == 0 || max_batch > limit {
            anyhow::bail!(
                "native multi-slot continuous batch size {max_batch} must be in 1..={limit}"
            );
        }
        session.reset()?;
        let max_len = session.slot_batch_max_len();
        let slots = (0..max_batch)
            .map(|_| crate::native_decode::NativeSlotState::empty())
            .collect();
        Ok(Self {
            session,
            slots,
            max_len,
            prefixes,
        })
    }

    fn slot(&self, row: usize) -> nxrt_model_io::Result<&crate::native_decode::NativeSlotState> {
        self.slots.get(row).ok_or_else(|| {
            nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} out of range for max_batch {}",
                self.slots.len()
            ))
        })
    }

    fn slot_mut(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<&mut crate::native_decode::NativeSlotState> {
        let len = self.slots.len();
        self.slots.get_mut(row).ok_or_else(|| {
            nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} out of range for max_batch {len}"
            ))
        })
    }

    fn decode_one_slot(
        &mut self,
        row: usize,
        token: crate::logits::TokenId,
        past_len: usize,
    ) -> nxrt_model_io::Result<Vec<f32>> {
        let slot = self.slots.get_mut(row).ok_or_else(|| {
            nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} out of range"
            ))
        })?;
        if !slot.is_active() {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} is not active"
            )));
        }
        if slot.current_len() != past_len {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} expected past_len {} but received {past_len}",
                slot.current_len()
            )));
        }
        let logits = self
            .session
            .with_slot_state(slot, |s| s.decode_next_logits(&[token], past_len))
            .map_err(|e| native_err("native slot decode_next_logits", e))?;
        let last = logits
            .last()
            .ok_or_else(|| {
                nxrt_model_io::ModelIoError::InvalidArgument(format!(
                    "native slot continuous batch row {row} produced empty logits"
                ))
            })?
            .to_vec();
        Ok(last)
    }
}

impl Drop for NativeSlotBatchedDecodeSession<'_> {
    fn drop(&mut self) {
        self.slots.clear();
        let _ = self.session.reset();
    }
}

impl<'a> BatchedDecodeSession<'a> for NativeSlotBatchedDecodeSession<'a> {
    fn batch_size(&self) -> usize {
        self.slots.len()
    }

    fn max_len(&self) -> usize {
        self.max_len
    }

    fn row_len(&self, row: usize) -> nxrt_model_io::Result<usize> {
        Ok(self.slot(row)?.current_len())
    }

    fn active_rows(&self) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.is_active().then_some(idx))
            .collect()
    }

    fn deactivate_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        self.slot_mut(row)?.deactivate();
        if let Some(cache) = &mut self.prefixes {
            cache.rows[row] = None;
        }
        Ok(())
    }

    fn assign_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
        let slot = self.slot_mut(row)?;
        if slot.is_active() {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} is already active"
            )));
        }
        slot.assign();
        Ok(())
    }

    fn snapshot_row(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
        let slot = self.slot(row)?;
        let cloned = self
            .session
            .clone_slot_state(slot)
            .map_err(|e| native_err("native slot snapshot_row", e))?;
        Ok(nxrt_decode::batch::BatchedRowSnapshot::with_backend_state(
            row,
            cloned.current_len(),
            cloned.is_active(),
            cloned,
        ))
    }

    fn restore_row(
        &mut self,
        row: usize,
        snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
    ) -> nxrt_model_io::Result<()> {
        if snapshot.row() != row {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot snapshot belongs to row {}, not row {row}",
                snapshot.row()
            )));
        }
        let saved = snapshot
            .backend_state::<crate::native_decode::NativeSlotState>()
            .ok_or_else(|| {
                nxrt_model_io::ModelIoError::InvalidArgument(format!(
                    "native slot snapshot for row {row} is missing backend state"
                ))
            })?;
        let restored = self
            .session
            .clone_slot_state(saved)
            .map_err(|e| native_err("native slot restore_row", e))?;
        *self.slot_mut(row)? = restored;
        if let Some(cache) = &mut self.prefixes {
            cache.rows[row] = None;
        }
        Ok(())
    }

    fn step_select(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
        advance_rows: &[bool],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        let batch = self.slots.len();
        if next_token_ids.len() != batch
            || position_ids.len() != batch
            || advance_rows.len() != batch
        {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot step_select expects length {batch}, got tokens={} pos={} mask={}",
                next_token_ids.len(),
                position_ids.len(),
                advance_rows.len()
            )));
        }
        let mut rows = vec![None; batch];
        for row in 0..batch {
            if !advance_rows[row] {
                continue;
            }
            let token = crate::logits::TokenId::try_from(next_token_ids[row]).map_err(|_| {
                nxrt_model_io::ModelIoError::InvalidArgument(format!(
                    "native slot token id {} is out of range for u32",
                    next_token_ids[row]
                ))
            })?;
            let past_len = usize::try_from(position_ids[row]).map_err(|_| {
                nxrt_model_io::ModelIoError::InvalidArgument(format!(
                    "native slot position id {} is negative or out of range",
                    position_ids[row]
                ))
            })?;
            rows[row] = Some(self.decode_one_slot(row, token, past_len)?);
        }
        Ok(nxrt_decode::batch::BatchStepLogits::HostRows(rows))
    }

    fn step_active(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
    ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
        let active = self.active_rows();
        if next_token_ids.len() != active.len() || position_ids.len() != active.len() {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot step_active expects {} active rows, got tokens={} pos={}",
                active.len(),
                next_token_ids.len(),
                position_ids.len()
            )));
        }
        let tokens = native_token_ids(next_token_ids)?;
        let past_lens = native_past_lens(position_ids)?;
        let mut rows = Vec::with_capacity(active.len());
        for (idx, &slot_row) in active.iter().enumerate() {
            rows.push(Some(self.decode_one_slot(
                slot_row,
                tokens[idx],
                past_lens[idx],
            )?));
        }
        Ok(nxrt_decode::batch::BatchStepLogits::HostRows(rows))
    }

    fn interleaves_independent_rows(&self) -> bool {
        true
    }

    fn supports_chunked_prefill(&self) -> bool {
        true
    }

    fn try_restore_prefix_for_row(
        &mut self,
        row: usize,
        prompt_tokens: &[u32],
        scope: Option<&[u8; 32]>,
        semantic_prefix_len: Option<usize>,
    ) -> nxrt_model_io::Result<usize> {
        let Some(cache) = &mut self.prefixes else {
            return Ok(0);
        };
        let slot = self.slots.get_mut(row).ok_or_else(|| {
            nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} out of range"
            ))
        })?;
        if !slot.is_active()
            || slot.current_len() != 0
            || cache.rows[row].is_some()
            || prompt_tokens.len() < 2
        {
            return Ok(0);
        }
        let wants_recurrent =
            cache.recurrent && (cache.radix.may_improve(0) || semantic_prefix_len.is_some());
        if !wants_recurrent
            && cache
                .store
                .as_ref()
                .is_none_or(|store| prompt_tokens.len() <= store.block_tokens())
        {
            return Ok(0);
        }
        let scope = scope.copied().map(crate::PrefixCacheScope::new);
        self.session
            .with_slot_state(slot, |native| {
                cache.restore(row, native, prompt_tokens, scope, semantic_prefix_len)
            })
            .map_err(|error| native_err("restore Native slot prefix", error))
    }

    fn prefill_boundary(&self, row: usize) -> Option<usize> {
        let slot = self.slots.get(row)?;
        let checkpoint =
            self.prefixes
                .as_ref()
                .and_then(|cache| match cache.rows.get(row)?.as_ref()? {
                    SlotPrefix::Planned { end, .. } => Some(*end),
                    SlotPrefix::Miss | SlotPrefix::Staged(_) => None,
                });
        self.session
            .slot_prefill_boundary(slot)
            .into_iter()
            .chain(checkpoint)
            .min()
    }

    fn finish_row(
        &mut self,
        row: usize,
    ) -> nxrt_model_io::Result<Option<nxrt_decode::batch::RowPublication<'_>>> {
        self.slot_mut(row)?.deactivate();
        let Some(cache) = &mut self.prefixes else {
            return Ok(None);
        };
        let Some(SlotPrefix::Staged(pending)) = cache.rows[row].take() else {
            return Ok(None);
        };
        Ok(Some(Box::new(move || {
            pending.publish_to(cache.radix, cache.stats, &cache.memory)
        })))
    }

    fn prefill_row_chunk(
        &mut self,
        row: usize,
        token_ids: &[i64],
        start_pos: usize,
        want_logits: bool,
    ) -> nxrt_model_io::Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(
                "native slot prefill_row_chunk requires at least one token".to_string(),
            ));
        }
        let tokens = native_token_ids(token_ids)?;
        let slot = self.slots.get_mut(row).ok_or_else(|| {
            nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} out of range"
            ))
        })?;
        if !slot.is_active() {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot continuous batch row {row} is not active"
            )));
        }
        if slot.current_len() != start_pos {
            return Err(nxrt_model_io::ModelIoError::InvalidArgument(format!(
                "native slot prefill_row_chunk row {row} expected start_pos {} but got {start_pos}",
                slot.current_len()
            )));
        }
        if want_logits {
            let logits = self
                .session
                .with_slot_state(slot, |s| s.decode_next_logits(&tokens, start_pos))
                .map_err(|e| native_err("native slot prefill_row_chunk logits", e))?;
            let last = logits
                .last()
                .ok_or_else(|| {
                    nxrt_model_io::ModelIoError::InvalidArgument(format!(
                        "native slot prefill_row_chunk row {row} produced empty logits"
                    ))
                })?
                .to_vec();
            Ok(Some(last))
        } else {
            let prefixes = &mut self.prefixes;
            self.session
                .with_slot_state(slot, |s| {
                    s.prefill_prefix(&tokens)?;
                    if let Some(cache) = prefixes {
                        cache.stage_at_boundary(row, s);
                    }
                    Ok(())
                })
                .map_err(|e| native_err("native slot prefill_row_chunk", e))?;
            Ok(None)
        }
    }
}

fn collect_batch_results(
    results: Vec<Option<GenerateResult>>,
) -> anyhow::Result<Vec<GenerateResult>> {
    results
        .into_iter()
        .enumerate()
        .map(|(index, result)| {
            result.with_context(|| format!("batch request {index} did not finish"))
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn finish_batch_request(
    manager: &mut ContinuousBatchManager<'_>,
    req: GenerateRequest,
) -> anyhow::Result<GenerateResult> {
    let handle = manager.submit(req)?;
    finish_batch_handle(manager, handle)
}

#[cfg(test)]
pub(crate) fn finish_batch_handle(
    manager: &mut ContinuousBatchManager<'_>,
    handle: ContinuousBatchHandle,
) -> anyhow::Result<GenerateResult> {
    while manager.has_pending_work() {
        manager.step()?;
    }
    manager.drain()?;
    for event in manager.poll() {
        match event {
            ContinuousBatchEvent::Finished { handle: h, result } if h == handle => {
                return Ok(result);
            }
            ContinuousBatchEvent::Aborted { error, .. } => anyhow::bail!("{error}"),
            _ => {}
        }
    }
    anyhow::bail!("batch request never finished")
}

#[cfg(test)]
mod tests;
