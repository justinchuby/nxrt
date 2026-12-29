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

    /// Advance the authored loop by one iteration.
    ///
    /// The iteration is the workflow's, not this method's: the cursor walks the
    /// re-authored body, the body's node names
    /// `onnx-genai.continuous-batch`, and the interpreter routes that node here
    /// because this manager registered an executor for that contract. What used
    /// to be the loop is now [`Self::run_batch_node`], which advances the rows
    /// once and publishes the predicate the loop reads.
    pub fn step(&mut self) -> anyhow::Result<()> {
        // Admitted before the pass is started so the loop's first liveness read
        // sees the rows a caller submitted, rather than ending a batch that has
        // work waiting.
        self.admit_available_rows();
        let runtime = Rc::clone(&self.runtime);
        let mut cursor = match self.cursor.take() {
            Some(cursor) => cursor,
            None => {
                let request = self.iteration_request()?;
                let mut host: Option<&mut dyn WorkflowNodeHost> = Some(self);
                WorkflowGenerationCursor::start(
                    &runtime,
                    request,
                    CONTINUOUS_BATCH_CONTRACTS,
                    &mut host,
                )?
            }
        };
        let ran = {
            let mut host: Option<&mut dyn WorkflowNodeHost> = Some(self);
            cursor.advance(&runtime, &mut host)
        };
        for (row, output_head) in self.pending_output_rollbacks.drain(..) {
            cursor.restore_emitted_token_row(&runtime, row, output_head)?;
        }
        let ran = ran?;
        if ran {
            self.cursor = Some(cursor);
            return Ok(());
        }
        // The loop ended: no row will decode again, or the declared bound is
        // spent. A later `submit` starts a new pass rather than resuming a
        // finished one, which is what keeps the emitted stream a statement
        // about one batch. Reading the emitted rows back is deliberately done
        // here and not per step: it materializes every row's accumulated
        // stream, which on the per-token path would be quadratic in the tokens
        // it is only checking.
        let emitted = cursor.emitted_token_rows(&runtime)?;
        self.finish_pass(&emitted)
    }

    /// Cross-check the pass's declared emit against what the executor committed.
    ///
    /// Row by row. An aggregate comparison would be satisfied by a body that
    /// published one row's tokens twice and another's not at all, which is
    /// exactly the failure a recycled batch row can produce.
    fn finish_pass(&mut self, emitted: &[Vec<i64>]) -> anyhow::Result<()> {
        for (row, committed) in self.committed_per_row.iter().enumerate() {
            let published = emitted.get(row).map_or(&[][..], Vec::as_slice);
            let mut expected = committed.clone();
            if let Some(live) = &self.rows[row] {
                expected.extend(
                    live.turn.staged_tokens[live.turn.pass_staged_start..]
                        .iter()
                        .copied()
                        .map(i64::from),
                );
            }
            anyhow::ensure!(
                published == expected,
                "the authored continuous-batch loop emitted {published:?} into row {row} \
                 while its executor committed {expected:?}; the declared token stream and the \
                 generated one must be the same stream"
            );
        }
        self.cursor = None;
        self.committed_per_row = vec![Vec::new(); self.rows.len()];
        for live in self.rows.iter_mut().flatten() {
            live.turn.pass_staged_start = live.turn.staged_tokens.len();
            live.turn.output_baseline = 0;
        }
        self.passes += 1;
        Ok(())
    }

    /// The request the authored loop is bound with.
    ///
    /// Its prompt is a one-token placeholder per physical row, and that is a
    /// statement rather than a shortcut: every package input this body consumes
    /// is consumed by the hosted node, so the plan classifies them as
    /// host-supplied and the executor answers for them out of the rows it
    /// holds. What the placeholder does is fix the row axis — the loop's
    /// row-scoped cells are seeded at the batch's width, so a row that stops
    /// keeps its position instead of shifting its neighbours'.
    ///
    /// The bound is the loop's own, read from the authored document.
    fn iteration_request(&self) -> anyhow::Result<crate::pipeline::PipelineGenerateRequest> {
        let rows = self.rows.len();
        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenRows(vec![vec![0]; rows]),
            options: GenerateOptions {
                max_new_tokens: self.iteration_bound,
                ..GenerateOptions::default()
            },
        });
        let declared = &self.runtime.workflow_spec().inputs;
        let rows_i64 = i64::try_from(rows).context("continuous batch width exceeds int64")?;
        for (cell, seed) in [
            ("active", RowSeed::Flag(true)),
            ("done", RowSeed::Flag(false)),
            ("accepted_len", RowSeed::Count(0)),
            ("cache_lengths", RowSeed::Count(0)),
        ] {
            let name = format!("package.{cell}");
            if !declared.contains_key(&name) {
                continue;
            }
            let value = match seed {
                RowSeed::Flag(flag) => row_flags(&vec![flag; rows])?,
                RowSeed::Count(count) => Value::from_slice_i64(&vec![count; rows], &[rows_i64])?,
            };
            request = request.with_input(&name, value);
        }
        Ok(request)
    }

    /// Advance every live row by one shared forward pass, then say which rows
    /// are still generating.
    ///
    /// One iteration of the declared loop. It holds nothing about the loop
    /// itself: how many iterations may run, whether another may, and what the
    /// emit publishes are the interpreter's, read from the authored document.
    fn run_batch_node(&mut self, request: &mut WorkflowNodeRequest<'_>) -> anyhow::Result<()> {
        self.admit_available_rows();
        let ready_rows = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| {
                row.as_ref()
                    .and_then(|row| row.pending.is_some().then_some(row_index))
            })
            .collect::<Vec<_>>();

        let mut committed = vec![None; self.rows.len()];
        let mut finished_rows = Vec::new();
        for row_index in ready_rows {
            let mut row = self.rows[row_index]
                .take()
                .context("ready continuous row disappeared")?;
            match self.advance_row(&mut row) {
                Ok((token, true)) => {
                    if let Some(ticket) = &row.options.execution_ticket {
                        ticket.finish();
                    }
                    committed[row_index] = Some(token);
                    finished_rows.push((row_index, row));
                }
                Ok((token, false)) => {
                    committed[row_index] = Some(token);
                    self.rows[row_index] = Some(row);
                }
                Err(error) => {
                    self.rows[row_index] = Some(row);
                    self.abort_row(
                        row_index,
                        crate::pipeline::TurnAbortReason::ExecutionFailure,
                        format!("{error:#}"),
                    )?;
                }
            }
        }

        let advancing_rows = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| {
                row.as_ref()
                    .is_some_and(|row| row.pending.is_none())
                    .then_some(row_index)
            })
            .collect::<Vec<_>>();
        // Only proven independent forwards may report individual failures.
        // A shared failure invalidates every row that could have advanced.
        let failures = self
            .decode_next_pending_rows(&advancing_rows)
            .unwrap_or_else(|error| {
                let message = format!("{error:#}");
                advancing_rows
                    .into_iter()
                    .map(|row| (row, message.clone()))
                    .collect()
            });
        for (row_index, message) in failures {
            committed[row_index] = None;
            self.abort_row(
                row_index,
                crate::pipeline::TurnAbortReason::ExecutionFailure,
                message,
            )?;
        }
        if let Err(error) = self.publish_row_outputs(request, &committed) {
            let message = format!("{error:#}");
            for (row_index, row) in finished_rows.drain(..) {
                self.abort_detached_row(
                    row_index,
                    row,
                    crate::pipeline::TurnAbortReason::CommitFailure,
                    message.clone(),
                )?;
            }
            let live_rows = self
                .rows
                .iter()
                .enumerate()
                .filter_map(|(row, state)| state.is_some().then_some(row))
                .collect::<Vec<_>>();
            for row in live_rows {
                self.abort_row(
                    row,
                    crate::pipeline::TurnAbortReason::CommitFailure,
                    message.clone(),
                )?;
            }
            return Err(error);
        }
        for (row_index, mut row) in finished_rows {
            let error = match self.decode.finish_row(row_index) {
                Ok(publication) => {
                    row.turn.authority.commit_runtime_participant()?;
                    self.committed_per_row[row_index].extend(
                        row.turn.staged_tokens[row.turn.pass_staged_start..]
                            .iter()
                            .copied()
                            .map(i64::from),
                    );
                    if let Some(publish) = publication {
                        publish();
                    }
                    self.events.extend(row.turn.staged_events);
                    continue;
                }
                Err(error) => error,
            };
            self.abort_detached_row(
                row_index,
                row,
                crate::pipeline::TurnAbortReason::CommitFailure,
                format!("failed to deactivate completed continuous row: {error}"),
            )?;
        }
        Ok(())
    }

    /// Rows that will decode again on the next iteration.
    ///
    /// This is the *batch's* liveness, published for every slot, and it has to
    /// be: the loop reads its predicate before the body runs and preserves an
    /// inactive row's carried state afterwards, so a slot that published
    /// `false` can never be brought back within the pass. A slot that retires
    /// while another row is still generating may be backfilled before the next
    /// body runs — by an admission this node performs, or by a `submit` between
    /// two steps — and a per-slot `false` would retire it permanently, dropping
    /// the backfilled request's tokens out of the declared stream and, once its
    /// neighbours finish, ending a pass that still has work.
    ///
    /// The per-row question the emit actually needs — *did this slot contribute
    /// a token this iteration?* — is answered by `accepted_len`, which is zero
    /// for a slot that sat the step out. So a retired slot reported live here
    /// publishes nothing.
    ///
    /// When no slot holds a request and nothing is queued, no row is live and
    /// the loop's own predicate ends the pass, which is precisely the batch's
    /// stop condition, stated once, in the document.
    fn live_rows(&self) -> Vec<bool> {
        vec![self.has_pending_work(); self.rows.len()]
    }

    /// Define the SSA values the batch node declares.
    ///
    /// One entry per *physical* row, always, so the row axis the emit slices is
    /// the same width on every iteration: a row nobody occupies is inactive and
    /// contributes nothing, rather than shifting its neighbours' positions.
    ///
    /// State ports the block also declares — the KV halves the decoder bound —
    /// are deliberately left undefined: their buffers belong to the decode
    /// session this executor owns, exactly as they do for the single-row
    /// decode core, and materializing them here would mean copying a cache the
    /// loop never reads.
    fn publish_row_outputs(
        &self,
        request: &mut WorkflowNodeRequest<'_>,
        committed: &[Option<TokenId>],
    ) -> anyhow::Result<()> {
        let rows = self.rows.len();
        for (port, value) in request.outputs.iter() {
            let tensor = match port.as_str() {
                "token" => {
                    let tokens = committed
                        .iter()
                        .map(|token| i64::from(token.unwrap_or(0)))
                        .collect::<Vec<_>>();
                    Value::from_slice_i64(&tokens, &[rows as i64, 1])?
                }
                // A row is live while it will decode again: it holds a
                // request, or the batch has one queued that this slot will be
                // backfilled with. Reporting the *request*'s liveness instead
                // would retire a slot the batch is about to refill, and the
                // loop preserves an inactive row's carried state — so a
                // recycled row would stay retired for the rest of the pass.
                "active" => row_flags(&self.live_rows())?,
                "done" => row_flags(
                    &self
                        .live_rows()
                        .into_iter()
                        .map(|live| !live)
                        .collect::<Vec<_>>(),
                )?,
                "accepted_len" => {
                    let accepted = committed
                        .iter()
                        .map(|token| i64::from(token.is_some()))
                        .collect::<Vec<_>>();
                    Value::from_slice_i64(&accepted, &[rows as i64])?
                }
                "cache_lengths" | "lengths" => {
                    let lengths = (0..rows)
                        .map(|row| {
                            self.decode
                                .row_len(row)
                                .map_err(|e| {
                                    anyhow::anyhow!("Failed to read continuous row length: {e}")
                                })
                                .and_then(|len| {
                                    i64::try_from(len).context("cache length exceeds int64")
                                })
                        })
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    Value::from_slice_i64(&lengths, &[rows as i64])?
                }
                _ => continue,
            };
            request.values.insert(value.clone(), tensor);
        }
        Ok(())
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

    fn abort_row(
        &mut self,
        row_index: usize,
        reason: crate::pipeline::TurnAbortReason,
        error: String,
    ) -> anyhow::Result<()> {
        let row = self.rows[row_index]
            .take()
            .with_context(|| format!("continuous row {row_index} disappeared before abort"))?;
        if let Some(ticket) = &row.options.execution_ticket {
            ticket.finish();
        }
        self.abort_detached_row(row_index, row, reason, error)
    }

    fn abort_detached_row(
        &mut self,
        row_index: usize,
        mut row: ContinuousBatchRow,
        reason: crate::pipeline::TurnAbortReason,
        error: String,
    ) -> anyhow::Result<()> {
        if let Some(ticket) = &row.options.execution_ticket {
            ticket.finish();
        }
        self.decode
            .restore_row(row_index, &row.turn.backend)
            .map_err(|restore| {
                anyhow::anyhow!(
                    "failed to restore continuous row {row_index} to its admitted baseline after \
                     '{error}': {restore}"
                )
            })?;
        let baseline = row.turn.baseline.clone();
        baseline.restore(&mut row);
        self.decode.deactivate_row(row_index).map_err(|release| {
            anyhow::anyhow!(
                "restored continuous row {row_index} after '{error}', but failed to release it: \
                 {release}"
            )
        })?;
        let handle = row.handle;
        self.pending_output_rollbacks
            .push((row_index, row.turn.output_baseline));
        let outcome = row.turn.authority.abort(reason)?;
        self.events.push_back(ContinuousBatchEvent::Aborted {
            handle,
            outcome,
            error,
        });
        Ok(())
    }

    fn max_context_for_request(&self, options: &GenerateOptions) -> Option<usize> {
        options.effective_context_limit(self.metadata_max_context, Some(self.static_max_len))
    }

    fn admit_available_rows(&mut self) {
        self.admit_with_clock(Instant::now);
    }

    fn admit_with_clock(&mut self, mut clock: impl FnMut() -> Instant) {
        while self.pending_len() > 0 {
            let row = self.rows.iter().position(Option::is_none);
            let Some(pending) = self.queue.poll(row.is_some(), &mut clock, |expired| {
                self.admissions
                    .push_back(ContinuousBatchAdmission::Rejected {
                        handle: expired.handle,
                        error: AdmissionExpired.into(),
                    });
            }) else {
                break;
            };
            let row_index = row.expect("selection requires a free row");
            let handle = pending.handle;
            match self.admit_pending_into_row(pending, row_index) {
                Ok(()) => self
                    .admissions
                    .push_back(ContinuousBatchAdmission::Assigned { handle }),
                Err(error) => self
                    .admissions
                    .push_back(ContinuousBatchAdmission::Rejected { handle, error }),
            }
        }
    }

    fn admit_pending_into_row(
        &mut self,
        pending: PendingContinuousRequest,
        row_index: usize,
    ) -> anyhow::Result<()> {
        self.decode
            .assign_row(row_index)
            .map_err(|e| anyhow::anyhow!("Failed to assign continuous row: {e}"))?;
        let rollback_ticket = pending.options.execution_ticket.clone();
        let mut ticket_started = false;
        let setup = (|| -> anyhow::Result<ContinuousBatchRow> {
            if let Some(ticket) = &pending.options.execution_ticket {
                ticket.start()?;
                ticket_started = true;
            }
            let rng = SamplingRng::for_row(pending.options.seed, row_index);
            let loop_state = DecodeLoopState::with_rng(
                0,
                rng,
                pending.options.top_logprobs,
                pending.chain.allocation_scope().clone(),
            );
            let baseline =
                ContinuousBatchRowBaseline::capture(&pending.prompt_tokens, &loop_state)?;
            let backend = self.decode.snapshot_row(row_index).map_err(|error| {
                anyhow::anyhow!(
                    "cannot admit atomic continuous row {row_index}: failed to snapshot its \
                     assigned backend state: {error}"
                )
            })?;
            Ok(ContinuousBatchRow {
                handle: pending.handle,
                prefix_scope: pending.prefix_scope,
                context_tokens: pending.prompt_tokens,
                options: pending.options,
                chain: pending.chain,
                max_context: pending.max_context,
                state: loop_state,
                pending: None,
                pending_rate: None,
                turn: ContinuousBatchTurn {
                    authority: crate::pipeline::TurnTransaction::admit_runtime_participant(
                        self.runtime.next_turn_transaction_id(),
                    ),
                    baseline,
                    backend,
                    output_baseline: self.committed_per_row[row_index].len(),
                    pass_staged_start: 0,
                    staged_tokens: Vec::new(),
                    staged_events: Vec::new(),
                },
            })
        })();
        match setup {
            Ok(row) => {
                self.rows[row_index] = Some(row);
                Ok(())
            }
            Err(error) => {
                if ticket_started && let Some(ticket) = &rollback_ticket {
                    ticket.finish();
                }
                let _ = self.decode.deactivate_row(row_index);
                Err(error)
            }
        }
    }

    fn advance_row(&mut self, row: &mut ContinuousBatchRow) -> anyhow::Result<(TokenId, bool)> {
        let rate = row.pending_rate.take();
        let _binding = rate.as_ref().map(|rate| rate.enter());
        let token_id = match row
            .pending
            .take()
            .context("active continuous row has no pending token")?
        {
            // The row was sampled entirely on the device; its token id is
            // already selected and no host logits were ever materialized. The
            // request RNG was advanced when the token was drawn (`take_row_pending`),
            // so the seeded stream matches the host path.
            RowPending::DeviceToken(token_id) => token_id,
            RowPending::HostLogits(mut logits) => {
                let context = ProcessorContext {
                    prompt_tokens: &row.context_tokens,
                    generated_tokens: &row.state.generated_tokens,
                    generated_text: &row.state.generated_text,
                    step: row.state.step,
                };
                let probabilities = ProbabilitySnapshot::capture(
                    &row.options,
                    &logits,
                    row.chain.allocation_scope(),
                    row.chain.defined_token_ids(),
                )?;
                let token_id = select_next_token_with_rng(
                    logits.try_mut()?,
                    &context,
                    &row.options,
                    &row.chain,
                    &mut row.state.rng,
                )?;
                if let (Some(probabilities), Some(logprobs)) =
                    (probabilities, row.state.logprobs.as_mut())
                {
                    logprobs.push(probabilities.for_token(&logits, token_id)?);
                }
                token_id
            }
        };

        row.context_tokens.push(token_id);

        let mut emitted_token = None;
        let mut callback = |token| {
            emitted_token = Some(token);
            Ok(())
        };
        let finish_reason = commit_selected_token(
            crate::decode_loop::SelectionObservation::Immediate,
            &mut row.state,
            &row.context_tokens,
            token_id,
            &row.options,
            &row.chain,
            self.tokenizer,
            Some(&mut callback),
            None,
        )?;
        if let Some(token) = emitted_token {
            row.turn.stage_token(row.handle, token);
        }

        let finish_reason = match finish_reason {
            Some(reason) => Some(reason),
            None if row.state.generated_tokens.len() >= row.options.max_new_tokens => {
                Some(FinishReason::MaxTokens)
            }
            None if reached_context_limit(row.context_tokens.len(), row.max_context) => {
                Some(FinishReason::Length)
            }
            None => None,
        };

        if let Some(reason) = finish_reason {
            let result = finish_result(
                self.tokenizer,
                &row.state.generated_tokens,
                reason,
                row.state.prefix_cache_hit_len,
                row.state.logprobs.as_deref(),
                &row.options,
                crate::publication_decoder::PublicationContext::from_chain(&row.chain),
            )?;
            row.turn.stage_finished(row.handle, result);
            Ok((token_id, true))
        } else {
            Ok((token_id, false))
        }
    }

    /// Note that a decode step produced device-resident logits so the manager's
    /// D2H accounting (not the backend's) is authoritative for `logits_d2h_stats`.
    fn account_device_step(&mut self, logits: &nxrt_decode::batch::BatchStepLogits) {
        if matches!(logits, nxrt_decode::batch::BatchStepLogits::Device(_)) {
            self.used_device_routing = true;
            self.routed_stats.steps += 1;
        }
    }

    /// Route one row's step logits: sample device-portable rows entirely on the
    /// device (only a 4-byte token id crosses the bus) and copy the full
    /// `[vocab]` row to the host only for rows that need it (history-dependent
    /// processors, logprobs). `buf_index` indexes the step's logits buffer
    /// (active-row order after `step_active`, physical row after `step_select`);
    /// `row_index` indexes `self.rows`.
    ///
    /// For a host-only backend (`Ort`/`HostRows`) every row is `Host`, so this
    /// is exactly the previous demux with no behavior change. The per-row win is
    /// realized only when the backend hands back a `Device` buffer.
    fn take_row_pending(
        &mut self,
        logits: &mut nxrt_decode::batch::BatchStepLogits,
        row_index: usize,
        buf_index: usize,
    ) -> anyhow::Result<()> {
        let device_available = matches!(logits, nxrt_decode::batch::BatchStepLogits::Device(_));
        let row = self.rows[row_index]
            .as_mut()
            .context("continuous row is not assigned")?;
        let plan = crate::processors::device_sampling_plan(
            &row.chain,
            &row.options,
            row.state.custom_sampler.is_some(),
            device_available,
            device_available,
        );
        match plan {
            crate::processors::DeviceSamplingPlan::Greedy
            | crate::processors::DeviceSamplingPlan::Sampled => {
                let mut preview_rng = row.state.rng.clone();
                let params = nxrt_ir::sample_logits::DeviceSampleParams {
                    temperature: row.options.temperature,
                    top_k: row.options.top_k,
                    top_p: row.options.top_p,
                    min_p: row.options.min_p,
                    greedy: matches!(plan, crate::processors::DeviceSamplingPlan::Greedy),
                    // Draw from the same request RNG as the host categorical path
                    // so the seeded token stream is identical whether the row is
                    // routed to the device or the host.
                    rng_value: preview_rng.value_for(&row.options),
                    temperature_last: crate::processors::device_portable_temperature_last(
                        &row.chain,
                    )
                    .unwrap_or(false),
                };
                let token = device_sample_row(logits, buf_index, &params)?;
                row.state.rng = preview_rng;
                row.pending = Some(RowPending::DeviceToken(token));
                self.routed_stats.rows_device_sampled += 1;
                self.routed_stats.token_id_bytes += u128::from(TOKEN_ID_BYTES);
            }
            crate::processors::DeviceSamplingPlan::Host => {
                let host = take_row_logits(logits, buf_index, 0)?;
                if device_available {
                    self.routed_stats.bytes += host.len() as u128 * u128::from(LOGIT_BYTES);
                    self.routed_stats.rows_host_copied += 1;
                }
                row.pending = Some(RowPending::HostLogits(LogitsRow::from_host_row(host)));
            }
        }
        Ok(())
    }

    /// Record one batched forward and log the rows it carried.
    ///
    /// `seam` names which backend entry point issued it, because the two seams
    /// index their logits buffers differently and a wrong-seam row count would
    /// otherwise be invisible.
    fn record_forward(&mut self, rows: usize, seam: &'static str) {
        self.occupancy.record_step(rows);
        tracing::debug!(
            seam,
            rows,
            max_batch = self.occupancy.max_batch,
            queued = self.queue.iter().len(),
            step = self.occupancy.steps,
            "continuous batch forward"
        );
    }

    fn observe_forward(
        &self,
        rows: &[usize],
        positions: &[i64],
    ) -> crate::execution_metrics::BatchForwardObservation {
        let prompt = rows
            .iter()
            .filter(|&&index| {
                self.rows[index]
                    .as_ref()
                    .is_some_and(|row| row.state.generated_tokens.is_empty())
            })
            .count();
        let context = positions
            .iter()
            .filter_map(|&position| usize::try_from(position).ok())
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        crate::execution_metrics::BatchForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(prompt),
            crate::execution_metrics::ForwardRows(rows.len() - prompt),
            crate::execution_metrics::SequenceLength(context),
            crate::execution_metrics::BusyRequests(self.rows.iter().flatten().count()),
        )
    }
    fn decode_next_pending_rows(
        &mut self,
        advancing_rows: &[usize],
    ) -> anyhow::Result<Vec<(usize, String)>> {
        if advancing_rows.is_empty() {
            return Ok(Vec::new());
        }
        if self.decode.supports_chunked_prefill() {
            return self.decode_next_pending_rows_chunked(advancing_rows);
        }
        self.decode_fused_rows(advancing_rows)?;
        Ok(Vec::new())
    }

    fn decode_fused_rows(&mut self, advancing_rows: &[usize]) -> anyhow::Result<()> {
        // One physical batch owns one rate observation. Each pending row keeps
        // a share across scheduler yields; only the last selection/abort flushes
        // its duration and all selected rows into a scrape window together.
        let rate = crate::execution_metrics::rate_step();
        let _rate_binding = rate.enter();
        for &index in advancing_rows {
            if let Some(row) = &mut self.rows[index] {
                row.pending_rate = Some(rate.clone());
            }
        }
        let active_rows = self.decode.active_rows();
        if advancing_rows.len() == active_rows.len() {
            self.record_forward(active_rows.len(), "step_active");
            let mut input_ids = vec![0_i64; active_rows.len()];
            let mut position_ids = vec![0_i64; active_rows.len()];
            let mut completes_context = vec![false; active_rows.len()];
            for (active_index, &logical_row) in active_rows.iter().enumerate() {
                let row = self.rows[logical_row]
                    .as_ref()
                    .context("active continuous row is not assigned")?;
                let row_len = self
                    .decode
                    .row_len(logical_row)
                    .map_err(|e| anyhow::anyhow!("Failed to read continuous row length: {e}"))?;
                let token = *row.context_tokens.get(row_len).with_context(|| {
                    format!(
                        "continuous row {logical_row} has no token to advance at offset {row_len}"
                    )
                })?;
                input_ids[active_index] = i64::from(token);
                position_ids[active_index] = row_len as i64;
                completes_context[active_index] = row_len + 1 == row.context_tokens.len();
            }
            let execution = self.observe_forward(&active_rows, &position_ids);
            let _batch_owner = crate::execution_metrics::phase(
                crate::execution_metrics::ExecutionClass::NestedBatch,
            );
            let mut logits = self
                .decode
                .step_active(&input_ids, &position_ids)
                .map_err(|e| {
                    crate::execution_metrics::uncovered_operation();
                    anyhow::anyhow!("Continuous active static-cache step failed: {e}")
                })?;
            execution.completed();
            drop(_batch_owner);
            self.account_device_step(&logits);
            for (active_index, logical_row) in active_rows.into_iter().enumerate() {
                if completes_context[active_index] {
                    self.take_row_pending(&mut logits, logical_row, active_index)?;
                }
            }
            return Ok(());
        }

        let mut input_ids = vec![0_i64; self.max_batch()];
        let mut position_ids = vec![0_i64; self.max_batch()];
        let mut advance_rows = vec![false; self.max_batch()];
        let mut completes_context = vec![false; self.max_batch()];
        self.record_forward(advancing_rows.len(), "step_select");
        for (row_index, row) in self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| row.as_ref().map(|row| (row_index, row)))
        {
            if row.pending.is_none() {
                let row_len = self
                    .decode
                    .row_len(row_index)
                    .map_err(|e| anyhow::anyhow!("Failed to read continuous row length: {e}"))?;
                let token = *row.context_tokens.get(row_len).with_context(|| {
                    format!(
                        "continuous row {row_index} has no token to advance at offset {row_len}"
                    )
                })?;
                input_ids[row_index] = i64::from(token);
                position_ids[row_index] = row_len as i64;
                advance_rows[row_index] = true;
                completes_context[row_index] = row_len + 1 == row.context_tokens.len();
            }
        }
        let execution = self.observe_forward(advancing_rows, &position_ids);
        let _batch_owner =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let mut logits = self
            .decode
            .step_select(&input_ids, &position_ids, &advance_rows)
            .map_err(|e| {
                crate::execution_metrics::uncovered_operation();
                anyhow::anyhow!("Continuous static-cache decode step failed: {e}")
            })?;
        execution.completed();
        drop(_batch_owner);
        self.account_device_step(&logits);
        let extract_rows = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row_index, row)| {
                row.as_ref()
                    .is_some_and(|_| advance_rows[row_index] && completes_context[row_index])
                    .then_some(row_index)
            })
            .collect::<Vec<_>>();
        for physical_row in extract_rows {
            self.take_row_pending(&mut logits, physical_row, physical_row)?;
        }
        Ok(())
    }

    /// Chunked-prefill + decode-repay interleaved step for backends that
    /// support multi-token per-row prefill (`supports_chunked_prefill() == true`).
    ///
    /// Partitioning advancing rows into prefill candidates (>= 2 prompt tokens left)
    /// and `decode_rows` (1 token left to produce logits) lets active decoders
    /// emit tokens every step while new arrivals prefill in bounded chunks
    /// governed by [`DecodeRepayPacer`].
    fn decode_next_pending_rows_chunked(
        &mut self,
        advancing_rows: &[usize],
    ) -> anyhow::Result<Vec<(usize, String)>> {
        let independent = self.decode.interleaves_independent_rows();
        let mut failures = Vec::new();
        let mut prefill = self.prefill_pacer.round();
        let mut decode_rows = Vec::new();
        for &row_index in advancing_rows {
            let row = self.rows[row_index]
                .as_mut()
                .context("advancing continuous row is not assigned")?;
            let context_len = row.context_tokens.len();
            let row_len = match row.resume_position(self.decode.as_mut(), row_index) {
                Ok(position) => position,
                Err(error) if independent => {
                    failures.push((row_index, format!("{error:#}")));
                    continue;
                }
                Err(error) => return Err(error),
            };
            if row_len + 1 < context_len {
                prefill.offer(
                    row_index,
                    row_len..context_len,
                    row.state.prefix_cache_hit_len,
                    self.decode.prefill_boundary(row_index),
                );
            } else {
                decode_rows.push((row_index, row_len));
            }
        }

        if let Some(chunk) = prefill.admit(decode_rows.len()) {
            let index = chunk.row;
            if let Err(error) = self.run_prefill_chunk(chunk) {
                if !independent {
                    return Err(error);
                }
                failures.push((index, format!("{error:#}")));
            }
        }
        if independent {
            for (index, position) in decode_rows {
                if let Err(error) = self.decode_interleaved_row(index, position) {
                    failures.push((
                        index,
                        format!("continuous decode row {index} failed: {error:#}"),
                    ));
                }
            }
        } else if !decode_rows.is_empty() {
            self.decode_coupled_rows(decode_rows)?;
        }
        Ok(failures)
    }

    fn run_prefill_chunk(&mut self, chunk: PrefillChunk) -> anyhow::Result<()> {
        let PrefillChunk {
            row: row_index,
            tokens,
            want_logits,
        } = chunk;
        let row_len = tokens.start;
        let end = tokens.end;
        let token_ids: Vec<i64> = {
            let row = self.rows[row_index]
                .as_ref()
                .context("prefill continuous row is not assigned")?;
            row.context_tokens[tokens]
                .iter()
                .map(|&t| i64::from(t))
                .collect()
        };
        let rate = if want_logits {
            let rate = crate::execution_metrics::rate_step();
            if let Some(row) = &mut self.rows[row_index] {
                row.pending_rate = Some(rate.clone());
            }
            Some(rate)
        } else {
            None
        };
        let _rate_binding = rate.as_ref().map(|r| r.enter());
        self.record_forward(1, "prefill_row_chunk");
        let execution = crate::execution_metrics::BatchForwardObservation::new(
            crate::execution_metrics::ExecutedTokens(token_ids.len()),
            crate::execution_metrics::ForwardRows(0),
            crate::execution_metrics::SequenceLength(end),
            crate::execution_metrics::BusyRequests(self.rows.iter().flatten().count()),
        );
        let _batch_owner =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let started = std::time::Instant::now();
        let maybe_logits = self
            .decode
            .prefill_row_chunk(row_index, &token_ids, row_len, want_logits)
            .map_err(|e| {
                crate::execution_metrics::uncovered_operation();
                anyhow::anyhow!("Continuous chunked prefill failed for row {row_index}: {e}")
            })?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        execution.completed();
        drop(_batch_owner);
        self.prefill_pacer.charge_prefill(elapsed_ms);
        if want_logits {
            let row_logits = maybe_logits.with_context(|| {
                format!(
                    "chunked prefill for row {row_index} completed prompt without returning logits"
                )
            })?;
            let mut wrapped = nxrt_decode::batch::BatchStepLogits::HostRows(vec![Some(row_logits)]);
            self.take_row_pending(&mut wrapped, row_index, 0)?;
        }
        Ok(())
    }

    fn decode_interleaved_row(&mut self, index: usize, position: usize) -> anyhow::Result<()> {
        let rate = crate::execution_metrics::rate_step();
        let _binding = rate.enter();
        let row = self.rows[index]
            .as_mut()
            .context("missing interleaved row")?;
        let token = *row
            .context_tokens
            .get(position)
            .context("missing interleaved token")?;
        row.pending_rate = Some(rate.clone());
        self.record_forward(1, "interleaved_row");
        let observation = self.observe_forward(&[index], &[position as i64]);
        let phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let start = std::time::Instant::now();
        let logits = self
            .decode
            .prefill_row_chunk(index, &[i64::from(token)], position, true)
            .inspect_err(|_| crate::execution_metrics::uncovered_operation())?
            .context("interleaved single-row forward returned no logits")?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        observation.completed();
        drop(phase);
        self.prefill_pacer.repay_decode(elapsed);
        let mut wrapped = nxrt_decode::batch::BatchStepLogits::HostRows(vec![Some(logits)]);
        self.take_row_pending(&mut wrapped, index, 0)
    }

    fn decode_coupled_rows(&mut self, decode_rows: Vec<(usize, usize)>) -> anyhow::Result<()> {
        let rate = crate::execution_metrics::rate_step();
        let _rate_binding = rate.enter();
        for &(row_index, _) in &decode_rows {
            if let Some(row) = &mut self.rows[row_index] {
                row.pending_rate = Some(rate.clone());
            }
        }

        let mut input_ids = vec![0_i64; self.max_batch()];
        let mut position_ids = vec![0_i64; self.max_batch()];
        let mut advance_rows = vec![false; self.max_batch()];
        let mut decode_indices = Vec::with_capacity(decode_rows.len());
        self.record_forward(decode_rows.len(), "step_select_decode");
        for (row_index, row_len) in decode_rows {
            let row = self.rows[row_index]
                .as_ref()
                .context("decode continuous row is not assigned")?;
            let token = *row.context_tokens.get(row_len).with_context(|| {
                format!("continuous row {row_index} has no token to advance at offset {row_len}")
            })?;
            input_ids[row_index] = i64::from(token);
            position_ids[row_index] = row_len as i64;
            advance_rows[row_index] = true;
            decode_indices.push(row_index);
        }
        let execution = self.observe_forward(&decode_indices, &position_ids);
        let _batch_owner =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::NestedBatch);
        let started = std::time::Instant::now();
        let mut logits = self
            .decode
            .step_select(&input_ids, &position_ids, &advance_rows)
            .map_err(|e| {
                crate::execution_metrics::uncovered_operation();
                anyhow::anyhow!("Continuous interleaved decode step failed: {e}")
            })?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        execution.completed();
        drop(_batch_owner);
        self.prefill_pacer.repay_decode(elapsed_ms);
        self.account_device_step(&logits);
        for physical_row in decode_indices {
            self.take_row_pending(&mut logits, physical_row, physical_row)?;
        }
        Ok(())
    }
}

impl Engine {
    /// Why this engine must use isolated generation rather than a shared
    /// live-row forward.
    ///
    /// This is deliberately an eligibility check rather than package
    /// validation.  The workflow remains executable when the selected backend
    /// cannot share its forward, when the graph shape is unsuitable for the
    /// specialized runner, or when its declared loop has no compactable
    /// row-major form.
    fn shared_batch_ineligible_reason(&self) -> Option<String> {
        if !self.holds_decode_core() {
            return Some(
                "the declared workflow has no fused decode executor that can issue a shared \
                 live-row forward"
                    .to_string(),
            );
        }
        if let Err(error) =
            crate::pipeline::validate_generation_workflow(self.workflow.workflow_spec())
        {
            return Some(format!(
                "the declared generation loop is not eligible for the specialized shared \
                 live-row executor: {error:#}"
            ));
        }
        if self.workflow.workflow_spec().inputs.values().any(|input| {
            matches!(
                 &input.role,
                 nxrt_metadata::SemanticInputRole::Runtime { role, .. }
                     if *role == nxrt_metadata::RuntimeInputRole::RowSelection
            )
        }) {
            return Some(
                "the declared workflow supplies a positional row plan, but the specialized \
                  shared decoder cannot apply that plan atomically to backend KV state, request \
                  values, semantic state, effects, RNG, and output ownership; use isolated \
                  workflow execution"
                    .to_string(),
            );
        }
        let capability = self.batching_capability();
        (!capability.supports_batching()).then(|| capability.reason().to_string())
    }

    /// Execute each request through the ordinary single-request path.
    ///
    /// Formation, row placement, and shared-forward support are optimization
    /// concerns.  This is therefore the only fallback: it preserves the normal
    /// scheduler admission, request-local state, callbacks, EOS handling, and
    /// result order without inventing a second isolated token policy.
    fn run_isolated_batch(
        &mut self,
        requests: Vec<GenerateRequest>,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        requests
            .into_iter()
            .enumerate()
            .map(|(index, request)| {
                self.generate(request)
                    .with_context(|| format!("isolated batch request {index}"))
            })
            .collect()
    }

    /// Refuse a package whose declared workflow the batched routes cannot run.
    ///
    /// Batching advances N rows through *one* decoder forward pass, so it needs
    /// a package whose declared graph is that decoder and whose stop policy is
    /// the runtime's. A package that declares an in-graph sampler or several
    /// components has a loop of its own shape, and the row-major batch would be
    /// executing something other than what it declared.
    ///
    /// Checked at the routes' single admission point, before a slot is taken.
    fn assert_batched_generation_declared(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.holds_decode_core(),
            "batched generation runs N rows through one decoder forward pass, which requires the \
             package's declared decode step to be one this runtime has a fused executor for; \
             this package declares a workflow whose components the interpreter invokes \
             individually, so its declared loop is not a row-major batch"
        );
        crate::pipeline::validate_generation_workflow(self.workflow.workflow_spec())
    }
    /// Generate a fixed batch of independent requests.
    ///
    /// A fixed batch and a continuously backfilled one are the *same* iteration
    /// algorithm with different admission: N rows advance through one shared
    /// forward pass, each row keeps its own processor chain, sampling options,
    /// stop conditions and context limit, and a finished row stops being
    /// sampled. So this runs the same authored body — the one whose node
    /// declares `onnx-genai.continuous-batch` — through the same executor,
    /// admitting every request up front and never backfilling.
    ///
    /// Reserve one physical row per request, including prompts which
    /// already fill the context and finish at submission.
    pub fn generate_batched_static(
        &mut self,
        requests: Vec<GenerateRequest>,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let max_batch = requests.len();
        self.run_continuous_batch(requests, max_batch)
    }

    /// Report the width supported by the loaded Native session.
    pub fn batching_capability(&self) -> BatchingCapability {
        if let Some(batch) = self
            .native_session
            .as_ref()
            .map(crate::native_decode::NativeDecodeSession::native_decode_batch)
            .filter(|&batch| batch >= 2)
        {
            return BatchingCapability {
                max_concurrent_sequences: Some(batch),
                reason: format!(
                    "the native CUDA persistent decode session is pinned to batch {batch}: \
                         the continuous-batch manager advances up to {batch} sequences per fused \
                         forward (NXRT_NATIVE_DECODE_BATCH)"
                ),
            };
        }
        if let Some(batch) = self
            .native_session
            .as_ref()
            .map(crate::native_decode::NativeDecodeSession::slot_continuous_batch_limit)
            .filter(|&batch| batch >= 2)
        {
            return BatchingCapability {
                max_concurrent_sequences: Some(batch),
                reason: format!(
                    "the native decoder supports multi-slot interleaved continuous batching \
                         with chunked prefill and decode-repay pacing for up to {batch} \
                         concurrent sequences (--max-batch {batch})"
                ),
            };
        }
        BatchingCapability {
            max_concurrent_sequences: Some(1),
            reason: "the native decoder has no multiple-slot or persistent device batch configured; use a supported decoder with --max-batch >= 2".to_string(),
        }
    }

    /// Borrow the Native session exclusively for the lifetime of the batch.
    pub fn continuous_batch_manager(
        &mut self,
        max_batch: usize,
    ) -> anyhow::Result<ContinuousBatchManager<'_>> {
        if max_batch == 0 {
            anyhow::bail!("continuous batch max_batch must be greater than zero");
        }
        // The single admission point for both continuous-batch entry points, so
        // the precondition is checked once, here, rather than once per caller
        // where a new caller could forget it.
        self.assert_batched_generation_declared()?;
        let allocation_scope = self.processor_allocation_scope()?;
        // The authored document this batch iterates. Built before the session
        // borrows below because it is read from the package's declared
        // workflow, which the manager cannot reach once it holds a mutable
        // borrow of the decode session.
        let runtime = self
            .workflow
            .iteration_runtime(IterationPolicy::ContinuousBatch)?;
        // Resolved before the session borrows below, and from the same source
        // the single-row path uses: the manager cannot reach the package's
        // workflow once it holds a mutable session borrow.
        let end_tokens = self.default_end_token_policy()?;
        let metadata_max_context = self
            .metadata
            .model
            .as_ref()
            .and_then(|model| model.max_sequence_length);
        let use_slot_batch = self
            .native_session
            .as_ref()
            .is_some_and(|s| s.native_decode_batch() < 2 && s.slot_continuous_batch_limit() >= 2);
        if use_slot_batch && !self.batching_capability().allows(max_batch) {
            anyhow::bail!(
                "requested width {max_batch} exceeds the Native slot limit; {}",
                self.batching_capability().reason()
            );
        }
        let recurrent = use_slot_batch
            && self
                .native_session
                .as_ref()
                .is_some_and(|s| s.has_recurrent_state());
        let allow_prefixes = (recurrent || (use_slot_batch && self.tiered_prefix_store.is_some()))
            && self.can_share_native_prefix()?;
        if use_slot_batch && self.native_active_session.is_some() {
            // Preserve any active conversation's materialized boundary
            // before multi-slot batching resets the shared decoder.
            self.retain_active_native_owner()?;
            self.native_active_session = None;
        }
        let tokenizer = self.tokenizer.as_ref().context(
            "continuous batching requires a tokenizer, which this package does not declare",
        )?;
        let session = self.native_session.as_mut().context(
            "continuous batching on the native backend requires an engine-owned native \
                 decode session; none is loaded",
        )?;
        let decode: Box<dyn BatchedDecodeSession<'_> + '_> = if use_slot_batch {
            let prefixes = allow_prefixes.then(|| SlotPrefixes {
                store: self.tiered_prefix_store.clone(),
                identity: self.tiered_prefix_identity,
                memory: self.governor.memory().clone(),
                recurrent,
                radix: &mut self.prefix_cache,
                stats: &mut self.native_recurrent_prefix_stats,
                rows: (0..max_batch).map(|_| None).collect(),
            });
            Box::new(NativeSlotBatchedDecodeSession::new(
                session, max_batch, prefixes,
            )?)
        } else {
            Box::new(NativeBatchedDecodeSession::new(session, max_batch)?)
        };
        ContinuousBatchManager::new(
            decode,
            tokenizer,
            end_tokens,
            metadata_max_context,
            self.metadata
                .model
                .as_ref()
                .and_then(|model| model.vocab_size)
                .map(usize::try_from)
                .transpose()
                .context("declared batch output vocabulary is not addressable")?,
            max_batch,
            runtime,
            allocation_scope,
        )
    }

    /// Run requests to completion through a dynamic continuous batch.
    pub fn run_continuous_batch(
        &mut self,
        requests: Vec<GenerateRequest>,
        max_batch: usize,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if max_batch == 0 {
            anyhow::bail!("continuous batch max_batch must be greater than zero");
        }
        if let Some(reason) = self.shared_batch_ineligible_reason() {
            tracing::debug!(%reason, "declining shared live-row batching; using isolated execution");
            return self.run_isolated_batch(requests);
        }
        // Constructing a shared session only allocates its private execution
        // resources.  If a backend rejects its shape, capture, or binding ABI
        // here, nothing request-visible has run yet and isolation remains
        // correct.  Errors after construction are never retried in isolation:
        // a forward may already have changed state or published output.
        let fallback_requests = requests.clone();
        let expected_results = requests.len();
        let manager_result = self.continuous_batch_manager(max_batch);
        if let Err(error) = &manager_result {
            tracing::debug!(
                %error,
                "shared live-row setup declined; using isolated execution"
            );
        }
        if manager_result.is_err() {
            drop(manager_result);
            return self.run_isolated_batch(fallback_requests);
        }
        let mut manager = manager_result.expect("checked shared manager construction");
        let mut results = vec![None; expected_results];
        for request in requests {
            manager.submit(request)?;
            collect_finished_events(manager.poll(), &mut results)?;
        }
        while results.iter().any(|result| result.is_none()) {
            if !manager.has_pending_work() {
                break;
            }
            manager.step()?;
            collect_finished_events(manager.poll(), &mut results)?;
        }
        manager.drain()?;
        collect_batch_results(results)
    }

    /// Run requests to completion through a continuous batch whose formation is
    /// driven by the [`Scheduler`], rather than by the manager's greedy
    /// self-admission.
    ///
    /// This is the engine-serving counterpart to [`Self::run_continuous_batch`]:
    /// instead of self-admitting every arrival, each iteration the scheduler
    /// decides which waiting requests are *eligible* to enter the batch — FCFS
    /// order gated by the shared KV byte budget and total-token ceiling — and
    /// only those requests are handed to the batch. Physical concurrency is
    /// bounded by the manager's `max_batch` decode rows, which run one *shared*
    /// batched forward pass per iteration; finished rows are backfilled from the
    /// admitted set so the batch stays continuously occupied.
    ///
    /// Because a request's tokens never depend on which rows share its batch,
    /// the per-request output is byte-identical to running each request on its
    /// own (`Engine::generate`) and to the greedy [`Self::run_continuous_batch`]
    /// — batching here is a throughput optimization, not an output change.
    ///
    /// The scheduler is run with preemption disabled: this batch owns its KV in
    /// the batched decode session's physical rows, which cannot be swapped out
    /// and resumed in place, so mid-flight eviction/swap of a running row is
    /// deferred (tracked with session-level continuous batching). Byte-budget
    /// admission still holds because each row reserves its worst-case footprint
    /// up front.
    pub fn run_continuous_batch_scheduled(
        &mut self,
        requests: Vec<GenerateRequest>,
        max_batch: usize,
    ) -> anyhow::Result<Vec<GenerateResult>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if max_batch == 0 {
            anyhow::bail!("continuous batch max_batch must be greater than zero");
        }
        if let Some(reason) = self.shared_batch_ineligible_reason() {
            tracing::debug!(%reason, "declining scheduled shared live-row batching; using isolated execution");
            return self.run_isolated_batch(requests);
        }
        let fallback_requests = requests.clone();
        let expected_results = requests.len();

        // Tokenize every prompt up front so the scheduler and the batch manager
        // agree on the exact prompt length, and feed the manager token ids so no
        // re-tokenization can drift between the two.
        let mut prepared = Vec::with_capacity(expected_results);
        let mut token_requests = Vec::with_capacity(expected_results);
        for mut request in requests {
            let prompt_tokens = match &request.prompt {
                GeneratePrompt::TokenIds(tokens) => tokens.clone(),
                GeneratePrompt::TokenRows(_) => {
                    anyhow::bail!("multi-row prompts are supported only by workflow pipelines")
                }
                GeneratePrompt::Text(text) => self
                    .require_tokenizer()?
                    .encode(text)
                    .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}"))?,
            };
            prepared.push((prompt_tokens.len(), request.options.max_new_tokens));
            request.prompt = GeneratePrompt::TokenIds(prompt_tokens);
            token_requests.push(request);
        }

        // A dedicated FCFS scheduler governs admission for this batch. Physical
        // concurrency is enforced by the manager's `max_batch` decode rows, so
        // the scheduler's own batch-size cap is opened up to the request count:
        // its role here is admission *eligibility* — ordering plus the shared
        // token/byte budget — not row count. Preemption is disabled because this
        // batch owns its KV in the decode session's physical rows, which cannot
        // be swapped out and resumed in place.
        let mut scheduler_config = self.scheduler.config().clone();
        scheduler_config.max_batch_size = expected_results.max(max_batch);
        scheduler_config.preemption_policy = PreemptionPolicy::Disabled;
        scheduler_config.priority_policy = PriorityPolicy::Fcfs;
        let mut scheduler = Scheduler::new(scheduler_config);

        // Every request waits in the scheduler keyed by its result index. Each
        // iteration the scheduler decides which waiting requests are eligible to
        // admit (subject to the token/byte budget); those — and only those — are
        // submitted into the manager, whose greedy `step()` then keeps its
        // physical rows continuously occupied via same-step backfill. Because the
        // eligible set is fed to the manager as spare queue entries (never fewer
        // rows than the manager can fill), the decode path is byte-identical to
        // `run_continuous_batch`; the scheduler simply gates which requests are
        // allowed into the batch.
        for (index, (prompt_len, max_new_tokens)) in prepared.iter().enumerate() {
            scheduler.enqueue_generate_request(
                index as u64,
                *prompt_len,
                (*max_new_tokens).max(1),
                Priority::Normal,
            );
        }

        let manager_result = self.continuous_batch_manager(max_batch);
        if let Err(error) = &manager_result {
            tracing::debug!(
                %error,
                "scheduled shared live-row setup declined; using isolated execution"
            );
        }
        if manager_result.is_err() {
            drop(manager_result);
            return self.run_isolated_batch(fallback_requests);
        }
        let mut manager = manager_result.expect("checked shared manager construction");
        let mut results = vec![None; expected_results];
        let mut pending_requests: Vec<Option<GenerateRequest>> =
            token_requests.into_iter().map(Some).collect();
        // Manager handle id -> original result index (handles are minted lazily
        // as requests are admitted, so this preserves the caller's ordering).
        let mut handle_to_index: HashMap<usize, usize> = HashMap::new();

        while results.iter().any(|result| result.is_none()) {
            let decision = scheduler.schedule();
            let admitted_this_iter = decision.prefill.len();
            for seq_id in &decision.prefill {
                let index = *seq_id as usize;
                let request = pending_requests[index]
                    .take()
                    .with_context(|| format!("request {index} admitted twice"))?;
                let handle = manager.submit(request)?;
                handle_to_index.insert(handle.id, index);
            }

            // Progress guard: if nothing is running and the scheduler admitted
            // nothing this iteration, the batch cannot make progress (e.g. the
            // token budget is too small to fit even one queued request).
            if admitted_this_iter == 0 && manager.active_len() == 0 && !manager.has_pending_work() {
                if scheduler.waiting_count() > 0 {
                    anyhow::bail!(
                        "scheduler-driven continuous batch stalled: {} request(s) queued but none could be admitted (scheduler budget too small for max_batch={max_batch})",
                        scheduler.waiting_count()
                    );
                }
                break;
            }

            manager.step()?;
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Finished { handle, result } => {
                        let index = *handle_to_index.get(&handle.id).with_context(|| {
                            format!("continuous handle {} is unmapped", handle.id)
                        })?;
                        results[index] = Some(result);
                        scheduler.complete(index as u64);
                    }
                    ContinuousBatchEvent::Aborted {
                        handle,
                        outcome,
                        error,
                    } => {
                        let index = *handle_to_index.get(&handle.id).with_context(|| {
                            format!("continuous handle {} is unmapped", handle.id)
                        })?;
                        scheduler.complete(index as u64);
                        anyhow::bail!(
                            "scheduled continuous batch request {index} aborted as \
                             {outcome:?}: {error}"
                        );
                    }
                    ContinuousBatchEvent::Token { .. } => {}
                }
            }
        }
        manager.drain()?;

        collect_batch_results(results)
    }
}

/// The row-major iteration executor, as the interpreter reaches it.
///
/// One node per call, and nothing about the loop: the manager holds the rows,
/// the decode session and the per-row token policy, while the bound, the
/// liveness predicate and the emit stay the authored document's.
impl WorkflowNodeHost for ContinuousBatchManager<'_> {
    fn hosted_contracts(&self) -> &'static [&'static str] {
        CONTINUOUS_BATCH_CONTRACTS
    }

    fn execute_contract_node(
        &mut self,
        mut request: WorkflowNodeRequest<'_>,
    ) -> anyhow::Result<bool> {
        match request.contract {
            CONTINUOUS_BATCH_CONTRACT => {
                self.run_batch_node(&mut request)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// The seed one row-scoped serving cell starts a batch pass with.
enum RowSeed {
    Flag(bool),
    Count(i64),
}

/// One boolean per physical batch row.
fn row_flags(flags: &[bool]) -> anyhow::Result<Value> {
    Value::from_raw_bytes(
        flags.iter().copied().map(u8::from).collect(),
        &[flags.len() as i64],
        DataType::Bool,
    )
    .map_err(Into::into)
}

fn collect_finished_events(
    events: Vec<ContinuousBatchEvent>,
    results: &mut [Option<GenerateResult>],
) -> anyhow::Result<()> {
    for event in events {
        match event {
            ContinuousBatchEvent::Finished { handle, result } => {
                let slot = results
                    .get_mut(handle.id)
                    .with_context(|| format!("continuous handle {} is out of range", handle.id))?;
                *slot = Some(result);
            }
            ContinuousBatchEvent::Aborted {
                handle,
                outcome,
                error,
            } => {
                anyhow::bail!(
                    "continuous batch request {} aborted as {outcome:?}: {error}",
                    handle.id
                );
            }
            ContinuousBatchEvent::Token { .. } => {}
        }
    }
    Ok(())
}

/// Move the selected host row out of the per-step logits buffer.
fn take_row_logits(
    logits: &mut nxrt_decode::batch::BatchStepLogits,
    row: usize,
    seq_index: usize,
) -> anyhow::Result<Vec<f32>> {
    logits
        .take_row(row, seq_index)
        .map_err(|e| anyhow::anyhow!("Failed to extract row logits: {e}"))
}

/// Bytes copied device→host for one full `f32` logit.
const LOGIT_BYTES: u32 = 4;
/// Bytes copied device→host for one device-sampled token id (`u32`).
const TOKEN_ID_BYTES: u32 = 4;

/// Sample one row entirely on the device from a device-resident step buffer,
/// returning the selected token id (only 4 bytes cross the bus). Only ever
/// called for the [`nxrt_decode::batch::BatchStepLogits::Device`] variant,
/// which the per-row router selects via [`crate::processors::device_sampling_plan`].
fn device_sample_row(
    logits: &mut nxrt_decode::batch::BatchStepLogits,
    row: usize,
    params: &nxrt_ir::sample_logits::DeviceSampleParams,
) -> anyhow::Result<TokenId> {
    match logits {
        nxrt_decode::batch::BatchStepLogits::Device(device) => device
            .sample_row(row, params)
            .map_err(|e| anyhow::anyhow!("Failed to device-sample continuous row {row}: {e}")),
        _ => anyhow::bail!("device_sample_row requires a device-resident logits buffer"),
    }
}

/// Adapts the native CUDA persistent batch decode seams
/// (`NativeDecodeSession::decode_greedy_batch_ragged_logits`,
/// `assign_batch_row`/`deactivate_batch_row`, `active_batch_rows`,
/// `batch_row_len`) to [`BatchedDecodeSession`] so a [`ContinuousBatchManager`]
/// can assign, advance and retire rows without owning the session.
///
/// The per-row host logits the seam already reads back are handed to the manager
/// as [`nxrt_decode::batch::BatchStepLogits::HostRows`], which `take_row`
/// *moves* out — the throughput path pays only its single `[B, 1, vocab]`
/// device→host read, no extra copy. The cumulative cost of that read is exposed
/// through [`nxrt_decode::batch::BatchedDecodeSession::logits_d2h_stats`] so
/// a caller can report the manager's honest D2H cost.
struct NativeBatchedDecodeSession<'a> {
    session: &'a mut crate::native_decode::NativeDecodeSession,
    batch: usize,
    max_len: usize,
    d2h: nxrt_decode::batch::LogitsD2hStats,
}

impl<'a> NativeBatchedDecodeSession<'a> {
    fn new(
        session: &'a mut crate::native_decode::NativeDecodeSession,
        max_batch: usize,
    ) -> anyhow::Result<Self> {
        let batch = session.native_decode_batch();
        if batch < 2 {
            anyhow::bail!(
                "continuous batching on the native backend requires a CUDA persistent decode \
                 session pinned to batch >= 2 (set NXRT_NATIVE_DECODE_BATCH); this session \
                 bound batch {batch}"
            );
        }
        if max_batch != batch {
            anyhow::bail!(
                "native continuous batch max_batch {max_batch} must equal the pinned native \
                 decode batch extent {batch} (set NXRT_NATIVE_DECODE_BATCH={max_batch}); \
                 the manager owns every physical decode row"
            );
        }
        let max_len = session.batch_kv_max_len().context(
            "native continuous batching requires a CUDA decode session with a known KV max_len",
        )?;
        Ok(Self {
            session,
            batch,
            max_len,
            d2h: nxrt_decode::batch::LogitsD2hStats::default(),
        })
    }

    fn accumulate_d2h(&mut self, step: &crate::native_decode::RaggedLogitsStep) {
        self.d2h.bytes += step.d2h_bytes as u128;
        self.d2h.time += step.d2h_time;
        self.d2h.steps += 1;
    }
}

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
    memory: crate::memory_authority::EngineMemoryGovernor,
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
mod tests {
    /// The authored row-major body every manager in this module iterates.
    ///
    /// Built from the same canonical decoder workflow a real minimal package
    /// declares, re-authored by the metadata emitter into the body whose node
    /// names `onnx-genai.continuous-batch`. Using it here rather than a bespoke
    /// document is what keeps these cases on the production path: a manager
    /// that stopped selecting the declared executor would fail here first.
    fn batch_runtime() -> std::rc::Rc<crate::pipeline::WorkflowRuntime> {
        crate::pipeline::generation::test_decoder_runtime()
            .expect("a minimal decoder is expressible as a workflow")
            .iteration_runtime(nxrt_metadata::decoder_workflow::IterationPolicy::ContinuousBatch)
            .expect("its loop is re-authorable as a row-major batch")
    }

    use super::*;
    use crate::sampling::sample_categorical;
    use nxrt_decode::batch::BatchedDecodeSession;
    use nxrt_model_io::ModelIoError;
    use std::path::Path;

    struct RejectAssignDecode;

    impl<'a> BatchedDecodeSession<'a> for RejectAssignDecode {
        fn batch_size(&self) -> usize {
            1
        }

        fn max_len(&self) -> usize {
            32
        }

        fn row_len(&self, _row: usize) -> nxrt_model_io::Result<usize> {
            Ok(0)
        }

        fn active_rows(&self) -> Vec<usize> {
            Vec::new()
        }

        fn deactivate_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
            Ok(())
        }

        fn assign_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
            Err(ModelIoError::InvalidArgument(
                "deliberate row assignment failure".to_string(),
            ))
        }

        fn snapshot_row(
            &mut self,
            row: usize,
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
            Ok(nxrt_decode::batch::BatchedRowSnapshot::new(row, 0, false))
        }

        fn restore_row(
            &mut self,
            _row: usize,
            _snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
        ) -> nxrt_model_io::Result<()> {
            Ok(())
        }

        fn step_select(
            &mut self,
            _next_token_ids: &[i64],
            _position_ids: &[i64],
            _advance_rows: &[bool],
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
            unreachable!("a rejected row must never decode")
        }

        fn step_active(
            &mut self,
            _next_token_ids: &[i64],
            _position_ids: &[i64],
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
            unreachable!("a rejected row must never decode")
        }
    }

    struct AcceptAssignDecode;

    impl<'a> BatchedDecodeSession<'a> for AcceptAssignDecode {
        fn batch_size(&self) -> usize {
            1
        }

        fn max_len(&self) -> usize {
            32
        }

        fn row_len(&self, _row: usize) -> nxrt_model_io::Result<usize> {
            Ok(0)
        }

        fn active_rows(&self) -> Vec<usize> {
            Vec::new()
        }

        fn deactivate_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
            Ok(())
        }

        fn assign_row(&mut self, _row: usize) -> nxrt_model_io::Result<()> {
            Ok(())
        }

        fn snapshot_row(
            &mut self,
            row: usize,
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
            Ok(nxrt_decode::batch::BatchedRowSnapshot::new(row, 0, true))
        }

        fn restore_row(
            &mut self,
            _row: usize,
            _snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
        ) -> nxrt_model_io::Result<()> {
            Ok(())
        }

        fn step_select(
            &mut self,
            _next_token_ids: &[i64],
            _position_ids: &[i64],
            _advance_rows: &[bool],
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
            unreachable!("admission must not require backend generation")
        }

        fn step_active(
            &mut self,
            _next_token_ids: &[i64],
            _position_ids: &[i64],
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchStepLogits> {
            unreachable!("admission must not require backend generation")
        }
    }

    fn test_tokenizer() -> Tokenizer {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json");
        Tokenizer::from_file(path).expect("load tiny tokenizer")
    }

    #[test]
    fn per_row_sampling_is_seedable_and_independent() {
        let options = GenerateOptions {
            greedy: false,
            ..Default::default()
        };
        let sequence = |row| {
            let mut rng = SamplingRng::for_row(Some(99), row);
            (0..32)
                .map(|_| sample_categorical(&[0.0, 0.0, 0.0], rng.value_for(&options)))
                .collect::<Vec<_>>()
        };

        assert_eq!(sequence(0), sequence(0));
        assert_eq!(sequence(1), sequence(1));
        assert_eq!(sequence(0), sequence(1));
    }

    #[test]
    fn batch_one_sampling_matches_the_independent_sequence() {
        let options = GenerateOptions {
            greedy: false,
            temperature: 0.8,
            seed: Some(17),
            ..Default::default()
        };
        let mut batched_rng = SamplingRng::for_row(options.seed, 0);
        let batched = (0..16)
            .map(|_| sample_categorical(&[0.0, 1.0, 2.0], batched_rng.value_for(&options)))
            .collect::<Vec<_>>();
        let mut independent_rng = SamplingRng::for_row(options.seed, 0);
        let independent = (0..16)
            .map(|_| sample_categorical(&[0.0, 1.0, 2.0], independent_rng.value_for(&options)))
            .collect::<Vec<_>>();
        assert_eq!(batched, independent);
    }

    #[test]
    fn heterogeneous_batch_sampling_matches_independent_active_row_runs() {
        let options = [
            GenerateOptions {
                greedy: false,
                temperature: 0.7,
                seed: Some(11),
                ..Default::default()
            },
            GenerateOptions {
                greedy: true,
                seed: Some(22),
                ..Default::default()
            },
            GenerateOptions {
                greedy: false,
                temperature: 1.3,
                seed: Some(33),
                ..Default::default()
            },
        ];
        let active_steps = [
            [true, true, true],
            [true, false, true],
            [false, false, true],
            [true, false, true],
        ];
        let logits = [[0.0, 1.0, 2.0], [3.0, 2.0, 1.0], [0.5, 0.5, 0.5]];

        let mut batched_rng = options
            .iter()
            .enumerate()
            .map(|(row, options)| SamplingRng::for_row(options.seed, row))
            .collect::<Vec<_>>();
        let mut batched = vec![Vec::new(); options.len()];
        for active in active_steps {
            for row in 0..options.len() {
                if active[row] {
                    let rng = batched_rng[row].value_for(&options[row]);
                    batched[row].push(sample_categorical(&logits[row], rng));
                }
            }
        }

        for row in 0..options.len() {
            let mut rng = SamplingRng::new(options[row].seed);
            let expected = active_steps
                .iter()
                .filter(|active| active[row])
                .map(|_| sample_categorical(&logits[row], rng.value_for(&options[row])))
                .collect::<Vec<_>>();
            assert_eq!(batched[row], expected);
        }
        assert_eq!(batched[1], vec![0]);
    }

    #[test]
    fn row_assignment_failure_is_reported_for_the_submitted_handle() {
        let tokenizer = test_tokenizer();
        let mut manager = ContinuousBatchManager::new(
            Box::new(RejectAssignDecode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let handle = manager
            .submit(GenerateRequest::new(GeneratePrompt::TokenIds(vec![1])))
            .unwrap();

        assert!(manager.poll_admissions().is_empty());
        manager.step().unwrap();
        let admissions = manager.poll_admissions();
        assert_eq!(admissions.len(), 1);
        match &admissions[0] {
            ContinuousBatchAdmission::Rejected {
                handle: rejected,
                error,
            } => {
                assert_eq!(*rejected, handle);
                assert!(
                    error
                        .to_string()
                        .contains("deliberate row assignment failure")
                );
            }
            ContinuousBatchAdmission::Assigned { .. } => panic!("failed row was acknowledged"),
        }
        assert!(!manager.has_pending_work());
    }

    #[test]
    fn successful_row_admission_is_observable_before_backend_generation() {
        let tokenizer = test_tokenizer();
        let mut manager = ContinuousBatchManager::new(
            Box::new(AcceptAssignDecode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let handle = manager
            .submit(GenerateRequest::new(GeneratePrompt::TokenIds(vec![1])))
            .unwrap();

        manager.admit_pending();
        let admissions = manager.poll_admissions();
        assert!(matches!(
            admissions.as_slice(),
            [ContinuousBatchAdmission::Assigned { handle: assigned }] if *assigned == handle
        ));
    }

    #[test]
    fn pending_request_can_be_cancelled_without_an_admission_event() {
        let tokenizer = test_tokenizer();
        let mut manager = ContinuousBatchManager::new(
            Box::new(RejectAssignDecode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let handle = manager
            .submit(GenerateRequest::new(GeneratePrompt::TokenIds(vec![1])))
            .unwrap();

        assert!(manager.cancel_pending(handle));
        assert!(!manager.has_pending_work());
        assert!(manager.poll_admissions().is_empty());
    }

    // ---- Per-row device routing (#1022) ---------------------------------

    use crate::sampling::sample_greedy;
    use nxrt_decode::batch::{BatchStepLogits, DeviceRowLogits};
    use std::collections::HashMap;

    /// A device-resident logits buffer stand-in.
    ///
    /// It runs the *host* reference selection so a device-routed row is provably
    /// byte-identical to the host path for the same RNG draw (the routing seam,
    /// not the device kernel, is what this exercises — the CUDA filter math has
    /// its own host-oracle parity in `device_sampler.rs`). Accounting lives in
    /// the manager, so this only has to select tokens and hand back rows.
    struct MockDeviceRowLogits {
        logits: Vec<Vec<f32>>,
        vocab: usize,
    }

    impl DeviceRowLogits for MockDeviceRowLogits {
        fn rows(&self) -> usize {
            self.logits.len()
        }

        fn vocab(&self) -> usize {
            self.vocab
        }

        fn sample_row(
            &mut self,
            row: usize,
            params: &nxrt_ir::sample_logits::DeviceSampleParams,
        ) -> nxrt_model_io::Result<u32> {
            let logits = &self.logits[row];
            let token = if params.greedy {
                sample_greedy(logits)
            } else {
                sample_categorical(logits, params.rng_value)
            };
            Ok(token)
        }

        fn copy_row_to_host(&mut self, row: usize) -> nxrt_model_io::Result<Vec<f32>> {
            Ok(self.logits[row].clone())
        }
    }

    /// Scripted batched backend that returns fixed per-row logits every step,
    /// either as a device-resident buffer (`device = true`) or as host rows.
    /// A one-token prompt makes the first decode step complete each row's
    /// context, so `step()` immediately produces routed pending tokens.
    struct ScriptedBatchDecode {
        batch: usize,
        vocab: usize,
        max_len: usize,
        row_len: Vec<usize>,
        active: Vec<bool>,
        row_logits: Vec<Vec<f32>>,
        device: bool,
        steps: usize,
        fail_on_step: Option<usize>,
    }

    impl ScriptedBatchDecode {
        fn new(row_logits: Vec<Vec<f32>>, vocab: usize, device: bool) -> Self {
            let batch = row_logits.len();
            Self {
                batch,
                vocab,
                max_len: 4096,
                row_len: vec![0; batch],
                active: vec![false; batch],
                row_logits,
                device,
                steps: 0,
                fail_on_step: None,
            }
        }

        fn fail_once_on_step(mut self, step: usize) -> Self {
            self.fail_on_step = Some(step);
            self
        }

        fn begin_step(&mut self) -> nxrt_model_io::Result<()> {
            self.steps += 1;
            if self.fail_on_step == Some(self.steps) {
                self.fail_on_step = None;
                return Err(ModelIoError::InvalidArgument(format!(
                    "deliberate batched forward failure at step {}",
                    self.steps
                )));
            }
            Ok(())
        }

        fn wrap(&self, buffer: Vec<Vec<f32>>) -> BatchStepLogits {
            if self.device {
                BatchStepLogits::Device(Box::new(MockDeviceRowLogits {
                    logits: buffer,
                    vocab: self.vocab,
                }))
            } else {
                BatchStepLogits::HostRows(buffer.into_iter().map(Some).collect())
            }
        }
    }

    impl<'a> BatchedDecodeSession<'a> for ScriptedBatchDecode {
        fn batch_size(&self) -> usize {
            self.batch
        }

        fn max_len(&self) -> usize {
            self.max_len
        }

        fn row_len(&self, row: usize) -> nxrt_model_io::Result<usize> {
            Ok(self.row_len[row])
        }

        fn active_rows(&self) -> Vec<usize> {
            (0..self.batch).filter(|&r| self.active[r]).collect()
        }

        fn deactivate_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
            self.active[row] = false;
            Ok(())
        }

        fn assign_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
            self.active[row] = true;
            self.row_len[row] = 0;
            Ok(())
        }

        fn snapshot_row(
            &mut self,
            row: usize,
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
            Ok(nxrt_decode::batch::BatchedRowSnapshot::new(
                row,
                self.row_len[row],
                self.active[row],
            ))
        }

        fn restore_row(
            &mut self,
            row: usize,
            snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
        ) -> nxrt_model_io::Result<()> {
            snapshot.validate_row(row)?;
            if snapshot.logical_len() > self.row_len[row] {
                return Err(ModelIoError::InvalidArgument(format!(
                    "cannot restore scripted row {row} forward from {} to {}",
                    self.row_len[row],
                    snapshot.logical_len()
                )));
            }
            self.row_len[row] = snapshot.logical_len();
            self.active[row] = snapshot.active();
            Ok(())
        }

        fn step_select(
            &mut self,
            _next_token_ids: &[i64],
            _position_ids: &[i64],
            advance_rows: &[bool],
        ) -> nxrt_model_io::Result<BatchStepLogits> {
            self.begin_step()?;
            // Physical-row indexed buffer.
            let buffer = (0..self.batch)
                .map(|r| self.row_logits[r].clone())
                .collect();
            for row in 0..self.batch {
                if self.active[row] && advance_rows.get(row).copied().unwrap_or(false) {
                    self.row_len[row] += 1;
                }
            }
            Ok(self.wrap(buffer))
        }

        fn step_active(
            &mut self,
            _next_token_ids: &[i64],
            _position_ids: &[i64],
        ) -> nxrt_model_io::Result<BatchStepLogits> {
            self.begin_step()?;
            // Active-row ordered buffer.
            let active = self.active_rows();
            let buffer = active.iter().map(|&r| self.row_logits[r].clone()).collect();
            for &row in &active {
                self.row_len[row] += 1;
            }
            Ok(self.wrap(buffer))
        }
    }

    fn one_hot(vocab: usize, token: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; vocab];
        v[token] = 10.0;
        v
    }

    fn greedy_req(prompt: TokenId) -> GenerateRequest {
        GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![prompt]),
            options: GenerateOptions {
                greedy: true,
                stop_on_eos: false,
                max_new_tokens: 6,
                ..Default::default()
            },
        }
    }

    #[test]
    fn continuous_batch_probability_source_matches_committed_stream_metadata() {
        for source in [crate::LogprobSource::Model, crate::LogprobSource::Processed] {
            let tokenizer = test_tokenizer();
            let decode = ScriptedBatchDecode::new(vec![vec![0.0; 8]], 8, true);
            let mut manager = ContinuousBatchManager::new(
                Box::new(decode),
                &tokenizer,
                crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
                None,
                None,
                1,
                batch_runtime(),
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            )
            .unwrap();
            let mut request = greedy_req(1);
            request.options.max_new_tokens = 1;
            request.options.top_logprobs = Some(1);
            request.options.preserved_tokens.insert(4);
            request.options.logprob_source = source;
            request
                .options
                .logit_bias
                .insert(4, crate::logits::LogitBias::Add(1000.0));
            manager.submit(request).unwrap();
            let mut events = Vec::new();
            for _ in 0..8 {
                if manager.is_idle() {
                    break;
                }
                manager.step().unwrap();
                events.extend(manager.poll());
            }
            let token = events
                .iter()
                .find_map(|event| match event {
                    ContinuousBatchEvent::Token { token, .. } => Some(token),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("one committed streaming token: {events:?}"));
            let result = events
                .iter()
                .find_map(|event| match event {
                    ContinuousBatchEvent::Finished { result, .. } => Some(result),
                    _ => None,
                })
                .expect("completed single-token request");
            assert_eq!(
                result.preserved_tokens,
                std::collections::BTreeSet::from([4])
            );
            let probability = token
                .logprob
                .as_ref()
                .expect("stream carries requested distribution");
            assert_eq!(probability.token_id(), 4);
            let reporting = result.logprobs.as_ref().unwrap();
            assert_eq!(reporting.len(), 1);
            assert_eq!(reporting.first(), Some(probability));
            let expected = if source == crate::LogprobSource::Model {
                -(8.0_f32).ln()
            } else {
                0.0
            };
            assert!(
                (probability.logprob() - expected).abs() < 1e-5,
                "{source:?}: {probability:?}"
            );
        }
    }

    /// A MIXED batch: some rows are device-portable and some genuinely need the
    /// full host vocabulary. This is the property #1022 locks in — it fails
    /// today (all rows go to the host), fails again under a naive whole-batch
    /// fallback, and passes only under per-row routing: exactly the
    /// host-required rows pay the `vocab x 4` copy while the device-portable
    /// rows copy back only a 4-byte token id.
    #[test]
    fn mixed_batch_moves_only_host_required_rows() {
        let tokenizer = test_tokenizer();
        let vocab = 8usize;
        let row_logits = vec![
            one_hot(vocab, 1),
            one_hot(vocab, 2),
            one_hot(vocab, 3),
            one_hot(vocab, 4),
        ];
        let decode = ScriptedBatchDecode::new(row_logits, vocab, true);
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            4,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();

        // Rows 0,1: greedy → device-portable. Row 2: repetition penalty (a
        // history-dependent processor) → host-required. Row 3: top_logprobs →
        // host-required. Submission order fills physical rows 0..3 in order.
        manager.submit(greedy_req(1)).unwrap();
        manager.submit(greedy_req(1)).unwrap();
        let mut penalty = greedy_req(1);
        penalty.options.repetition_penalty = 1.2;
        manager.submit(penalty).unwrap();
        let mut logprobs = greedy_req(1);
        logprobs.options.top_logprobs = Some(2);
        manager.submit(logprobs).unwrap();

        manager.step().unwrap();

        let stats = manager
            .logits_d2h_stats()
            .expect("device-routing manager reports its own D2H accounting");
        let vocab_bytes = vocab as u128 * u128::from(LOGIT_BYTES);
        assert_eq!(stats.rows_host_copied, 2, "only the 2 host rows are copied");
        assert_eq!(
            stats.rows_device_sampled, 2,
            "the 2 greedy rows sample on device"
        );
        assert_eq!(
            stats.bytes,
            2 * vocab_bytes,
            "moved bytes must equal (host-required rows) x vocab x 4"
        );
        assert_ne!(
            stats.bytes,
            4 * vocab_bytes,
            "must NOT copy the whole batch (that is the defect #1022 removes)"
        );
        assert_eq!(stats.token_id_bytes, 2 * u128::from(TOKEN_ID_BYTES));
        assert_eq!(stats.steps, 1);
    }

    /// An all-host batch keeps paying the full per-row copy — routing does not
    /// change behavior when nothing qualifies (the naive whole-batch cost).
    #[test]
    fn all_host_batch_still_copies_every_row() {
        let tokenizer = test_tokenizer();
        let vocab = 8usize;
        let decode =
            ScriptedBatchDecode::new(vec![one_hot(vocab, 1), one_hot(vocab, 2)], vocab, true);
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            2,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        for _ in 0..2 {
            let mut req = greedy_req(1);
            req.options.repetition_penalty = 1.2; // forces host for every row
            manager.submit(req).unwrap();
        }
        manager.step().unwrap();
        let stats = manager.logits_d2h_stats().unwrap();
        assert_eq!(stats.rows_host_copied, 2);
        assert_eq!(stats.rows_device_sampled, 0);
        assert_eq!(stats.bytes, 2 * vocab as u128 * u128::from(LOGIT_BYTES));
    }

    #[test]
    fn commit_only_defers_token_and_completion_events_until_the_row_finishes() {
        let tokenizer = test_tokenizer();
        let vocab = 8;
        let mut manager = ContinuousBatchManager::new(
            Box::new(ScriptedBatchDecode::new(
                vec![one_hot(vocab, 3)],
                vocab,
                false,
            )),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let mut request = greedy_req(1);
        request.options.max_new_tokens = 3;
        let handle = manager.submit(request).unwrap();

        for generated in 0..3 {
            manager.step().unwrap();
            assert!(
                manager.poll().is_empty(),
                "row {handle:?} leaked a success-shaped event with only {generated} committed \
                 tokens"
            );
            assert!(
                manager.diagnostic().unwrap().committed_output_journal[0].is_empty(),
                "the public output journal advanced before the turn committed"
            );
        }

        manager.step().unwrap();
        let events = manager.poll();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, ContinuousBatchEvent::Token { .. }))
                .count(),
            3
        );
        assert!(matches!(
            events.last(),
            Some(ContinuousBatchEvent::Finished {
                handle: finished,
                ..
            }) if *finished == handle
        ));
        assert_eq!(
            manager.diagnostic().unwrap().committed_output_journal[0],
            vec![3, 3, 3]
        );
    }

    #[test]
    fn cancelling_one_row_restores_its_baseline_without_rewinding_its_sibling() {
        let tokenizer = test_tokenizer();
        let vocab = 8;
        let mut manager = ContinuousBatchManager::new(
            Box::new(ScriptedBatchDecode::new(
                vec![one_hot(vocab, 1), one_hot(vocab, 2)],
                vocab,
                false,
            )),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            2,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let mut first_request = greedy_req(1);
        first_request.options.max_new_tokens = 3;
        let first = manager.submit(first_request.clone()).unwrap();
        let mut sibling_request = greedy_req(1);
        sibling_request.options.max_new_tokens = 3;
        let sibling = manager.submit(sibling_request).unwrap();

        manager.step().unwrap();
        manager.step().unwrap();
        assert!(manager.poll().is_empty());
        let before_abort = manager.diagnostic().unwrap();
        assert_eq!(before_abort.rows[1].generated_tokens, 1);
        assert_eq!(before_abort.rows[1].resident_tokens, 2);

        assert!(manager.cancel(first).unwrap());
        let abort_events = manager.poll();
        assert!(matches!(
            abort_events.as_slice(),
            [ContinuousBatchEvent::Aborted {
                handle,
                outcome: crate::pipeline::TurnTransactionOutcome::AbortToBaseline {
                    reason: crate::pipeline::TurnAbortReason::Cancellation,
                    ..
                },
                ..
            }] if *handle == first
        ));
        let after_abort = manager.diagnostic().unwrap();
        assert!(after_abort.rows[0].handle.is_none());
        assert_eq!(after_abort.rows[0].resident_tokens, 0);
        assert_eq!(after_abort.rows[1].handle, Some(sibling));
        assert_eq!(after_abort.rows[1].generated_tokens, 1);
        assert_eq!(after_abort.rows[1].resident_tokens, 2);
        assert!(after_abort.committed_output_journal[0].is_empty());

        let retry = manager.submit(first_request).unwrap();
        let mut token_events: HashMap<usize, Vec<TokenId>> = HashMap::new();
        let mut finished = HashMap::new();
        let mut guard = 0;
        while manager.has_pending_work() {
            manager.step().unwrap();
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Token { handle, token } => {
                        token_events
                            .entry(handle.id)
                            .or_default()
                            .push(token.token_id);
                    }
                    ContinuousBatchEvent::Finished { handle, result } => {
                        finished.insert(handle.id, result);
                    }
                    ContinuousBatchEvent::Aborted { error, .. } => {
                        panic!("retry unexpectedly aborted: {error}")
                    }
                }
            }
            guard += 1;
            assert!(guard < 100, "runaway retry");
        }
        manager.drain().unwrap();

        assert!(!finished.contains_key(&first.id));
        assert_eq!(token_events[&sibling.id], vec![2, 2, 2]);
        assert_eq!(token_events[&retry.id], vec![1, 1, 1]);
        assert_eq!(finished[&sibling.id].token_ids, vec![2, 2, 2]);
        assert_eq!(finished[&retry.id].token_ids, vec![1, 1, 1]);
    }

    #[test]
    fn a_forward_failure_retracts_staged_output_and_retry_replays_from_admission() {
        let tokenizer = test_tokenizer();
        let vocab = 8;
        let decode =
            ScriptedBatchDecode::new(vec![one_hot(vocab, 4)], vocab, false).fail_once_on_step(2);
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let mut request = greedy_req(1);
        request.options.max_new_tokens = 2;
        let aborted = manager.submit(request.clone()).unwrap();

        manager.step().unwrap();
        manager.step().unwrap();
        let events = manager.poll();
        assert!(matches!(
            events.as_slice(),
            [ContinuousBatchEvent::Aborted {
                handle,
                outcome: crate::pipeline::TurnTransactionOutcome::AbortToBaseline {
                    reason: crate::pipeline::TurnAbortReason::ExecutionFailure,
                    ..
                },
                error,
            }] if *handle == aborted && error.contains("deliberate batched forward failure")
        ));
        let restored = manager.diagnostic().unwrap();
        assert!(restored.rows[0].handle.is_none());
        assert_eq!(restored.rows[0].resident_tokens, 0);
        assert!(restored.committed_output_journal[0].is_empty());

        let retry = manager.submit(request).unwrap();
        let tokens = drive_to_completion(&mut manager);
        manager.drain().unwrap();
        assert_eq!(tokens[&retry.id], vec![4, 4]);
        assert!(!tokens.contains_key(&aborted.id));
    }

    fn drive_to_completion(manager: &mut ContinuousBatchManager) -> HashMap<usize, Vec<TokenId>> {
        let mut tokens: HashMap<usize, Vec<TokenId>> = HashMap::new();
        let mut guard = 0;
        while manager.has_pending_work() {
            manager.step().unwrap();
            for event in manager.poll() {
                if let ContinuousBatchEvent::Token { handle, token } = event {
                    tokens.entry(handle.id).or_default().push(token.token_id);
                }
            }
            guard += 1;
            assert!(guard < 1000, "runaway decode loop");
        }
        tokens
    }

    /// A slot that retires into an empty queue must still be usable.
    ///
    /// This is the failure the row-liveness rule exists to prevent. The
    /// interpreter reads the loop's predicate *before* the body runs and
    /// preserves an inactive row's carried state afterwards, so a slot that
    /// once published `false` can never come back within the pass. Drive a
    /// short row to completion while the queue is empty, submit a second
    /// request into the freed slot, and keep stepping: the backfilled request
    /// must generate its own tokens, its tokens must reach the *declared* emit
    /// (which `finish_pass` checks row by row when the pass ends), and the pass
    /// must not end while it is still running.
    ///
    /// The teeth are the `drain()` below and the pass count, not the token
    /// counts: the caller's event stream is populated by the *executor*, so a
    /// backfilled request's tokens still arrive there even when they never
    /// reach the declared emit. Deleting either of those two assertions removes
    /// the coverage while leaving a green test, so neither is decoration.
    #[test]
    fn a_slot_freed_into_an_empty_queue_is_reused_by_a_later_submission() {
        let vocab = 8;
        let tokenizer = test_tokenizer();
        let mut manager = ContinuousBatchManager::new(
            Box::new(ScriptedBatchDecode::new(
                vec![one_hot(vocab, 3), one_hot(vocab, 4)],
                vocab,
                false,
            )),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            2,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();

        let mut short = greedy_req(1);
        short.options.max_new_tokens = 2;
        let short = manager.submit(short).unwrap();
        let mut long = greedy_req(1);
        long.options.max_new_tokens = 6;
        let long = manager.submit(long).unwrap();

        let mut tokens: HashMap<usize, Vec<TokenId>> = HashMap::new();
        let mut late = None;
        let mut guard = 0;
        while manager.has_pending_work() {
            manager.step().expect("a pass with live work must not fail");
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Token { handle, token } => {
                        tokens.entry(handle.id).or_default().push(token.token_id);
                    }
                    ContinuousBatchEvent::Finished { handle, .. } if handle == short => {
                        // The queue is empty at this moment, so the freed slot
                        // is exactly the one a per-slot `false` would retire.
                        assert!(manager.pending_len() == 0);
                        let mut request = greedy_req(1);
                        request.options.max_new_tokens = 3;
                        late = Some(manager.submit(request).unwrap());
                    }
                    ContinuousBatchEvent::Finished { .. } => {}
                    ContinuousBatchEvent::Aborted { error, .. } => {
                        panic!("unexpected aborted row: {error}")
                    }
                }
            }
            guard += 1;
            assert!(guard < 1000, "runaway decode loop");
        }

        // Ending the pass is what reconciles the declared emit with the
        // executor's commits, row by row. Without it the latch below is
        // invisible: the caller's event stream comes from the executor, so a
        // row whose tokens stopped reaching the *emit* still looks correct.
        manager
            .drain()
            .expect("the declared emit must hold every row's committed tokens");

        let late = late.expect("the short row must have finished");
        // One declared pass. A loop that ended while a row was still generating
        // would restart on the next `step` and produce the right tokens anyway,
        // so the token counts below cannot see it — the pass count can.
        assert_eq!(
            manager.passes, 1,
            "a batch driven to completion runs one declared pass"
        );
        assert_eq!(tokens.get(&short.id).map(Vec::len), Some(2));
        assert_eq!(tokens.get(&long.id).map(Vec::len), Some(6));
        assert_eq!(
            tokens.get(&late.id).map(Vec::len),
            Some(3),
            "the backfilled request must generate its own tokens"
        );
    }

    #[test]
    fn prediction_time_limit_finishes_a_continuous_row_and_releases_it_for_reuse()
    -> anyhow::Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json");
        let mut definition: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let vocab = definition["model"]["vocab"].as_object_mut().unwrap();
        vocab.retain(|_, id| *id != 5);
        vocab.insert("\n".into(), serde_json::json!(5));
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&definition)?)?;
        let tokenizer = Tokenizer::from_file(path)?;
        let mut manager = ContinuousBatchManager::new(
            Box::new(ScriptedBatchDecode::new(vec![one_hot(8, 5)], 8, false)),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None)?,
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )?;
        let mut request = greedy_req(1);
        request.options.max_prediction_time = Some(std::time::Duration::from_millis(1));
        manager.submit(request)?;
        let mut tokens = Vec::new();
        let mut result = None;
        let mut waited = false;
        for _ in 0..20 {
            if !manager.has_pending_work() {
                break;
            }
            manager.step()?;
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Token { token, .. } => tokens.push(token.token_id),
                    ContinuousBatchEvent::Finished {
                        result: finished, ..
                    } => result = Some(finished),
                    _ => {}
                }
            }
            // Public events are commit-only. Wait after the first provisional
            // row token, before the row's terminal transaction publishes them.
            if !waited
                && manager
                    .rows
                    .iter()
                    .flatten()
                    .any(|row| !row.state.generated_tokens.is_empty())
            {
                std::thread::sleep(std::time::Duration::from_millis(10));
                waited = true;
            }
        }
        assert!(!manager.has_pending_work());
        assert_eq!(tokens, vec![5, 5]);
        assert_eq!(
            result.unwrap().finish_reason,
            FinishReason::PredictionTimeLimit
        );
        manager.submit(greedy_req(1))?;
        assert_eq!(
            drive_to_completion(&mut manager)
                .values()
                .cloned()
                .collect::<Vec<_>>(),
            vec![vec![5; 6]]
        );
        Ok(())
    }

    /// A continuous-batch row stops on a declared end token that is not the
    /// first.
    ///
    /// Scripted logits isolate stop policy from the fixture weights.
    /// The unreachable id is declared *first*: a manager that kept only `ids[0]`
    /// would never stop and would run to the budget.
    #[test]
    fn a_continuous_row_stops_on_a_non_first_declared_end_token() {
        let vocab = 8;
        let tokenizer = test_tokenizer();
        let stop = 3u32;
        let unreachable = 7u32;

        let mut manager = ContinuousBatchManager::new(
            Box::new(ScriptedBatchDecode::new(
                vec![one_hot(vocab, 3)],
                vocab,
                false,
            )),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(vec![unreachable, stop], None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();

        let mut request = greedy_req(16);
        request.options.stop_on_eos = true;
        manager.submit(request).unwrap();
        let tokens = drive_to_completion(&mut manager);

        assert_eq!(
            tokens.values().cloned().collect::<Vec<_>>(),
            vec![vec![stop]],
            "the row must end at the declared end token rather than at the budget"
        );
    }

    /// Device-routed rows must produce the SAME token stream as the pure-host
    /// path for the same RNG draw — both greedy (argmax) and seeded categorical
    /// rows, alongside a host-required repetition-penalty row that is never
    /// device-routed in either configuration.
    #[test]
    fn device_routing_matches_host_token_stream() {
        let tokenizer = test_tokenizer();
        let vocab = 8usize;
        // Row 0: greedy. Row 1: seeded categorical (device-portable, empty
        // chain). Row 2: repetition penalty (host-required in both configs).
        let build_requests = || {
            let mut greedy = greedy_req(1);
            greedy.options.seed = Some(7);
            let categorical = GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![1]),
                options: GenerateOptions {
                    greedy: false,
                    temperature: 1.0,
                    seed: Some(7),
                    stop_on_eos: false,
                    max_new_tokens: 6,
                    ..Default::default()
                },
            };
            let mut penalty = greedy_req(1);
            penalty.options.repetition_penalty = 1.3;
            penalty.options.seed = Some(7);
            vec![greedy, categorical, penalty]
        };
        let logits = || {
            vec![
                one_hot(vocab, 3),
                vec![1.0, 2.0, 0.5, 3.0, 2.5, 0.1, 1.5, 0.2],
                one_hot(vocab, 5),
            ]
        };

        let mut device_manager = ContinuousBatchManager::new(
            Box::new(ScriptedBatchDecode::new(logits(), vocab, true)),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            3,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let mut host_manager = ContinuousBatchManager::new(
            Box::new(ScriptedBatchDecode::new(logits(), vocab, false)),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            3,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        for req in build_requests() {
            device_manager.submit(req).unwrap();
        }
        for req in build_requests() {
            host_manager.submit(req).unwrap();
        }

        let device_tokens = drive_to_completion(&mut device_manager);
        let host_tokens = drive_to_completion(&mut host_manager);

        assert_eq!(
            device_tokens, host_tokens,
            "per-row device routing must not change the token stream vs the host path"
        );
        // The device run must have actually routed the two portable rows on the
        // device (otherwise this would trivially pass by taking the host path).
        let stats = device_manager.logits_d2h_stats().unwrap();
        assert!(
            stats.rows_device_sampled > 0,
            "expected device sampling to occur; got {stats:?}"
        );
        assert!(host_manager.logits_d2h_stats().is_none() || !host_manager.used_device_routing);
    }

    // ---- Co-decoded batch occupancy -------------------------------------

    /// Drive to completion recording, per handle, the tokens it received *and*
    /// the order they arrived in, so a routing mix-up is detectable.
    fn drive_recording_rows(
        manager: &mut ContinuousBatchManager,
        mut on_step: impl FnMut(&mut ContinuousBatchManager),
    ) -> HashMap<usize, Vec<TokenId>> {
        let mut tokens: HashMap<usize, Vec<TokenId>> = HashMap::new();
        let mut guard = 0;
        while manager.has_pending_work() {
            manager.step().unwrap();
            for event in manager.poll() {
                if let ContinuousBatchEvent::Token { handle, token } = event {
                    tokens.entry(handle.id).or_default().push(token.token_id);
                }
            }
            on_step(manager);
            guard += 1;
            assert!(guard < 1000, "runaway decode loop");
        }
        tokens
    }

    fn capped_greedy_req(prompt: TokenId, max_new_tokens: usize) -> GenerateRequest {
        let mut req = greedy_req(prompt);
        req.options.max_new_tokens = max_new_tokens;
        req
    }

    /// The whole point of the counter: a batch of three concurrent requests must
    /// report forwards that carried three rows, not three forwards of one row.
    #[test]
    fn concurrent_rows_are_reported_as_co_decoded_in_one_forward() {
        let tokenizer = test_tokenizer();
        let vocab = 8usize;
        let decode = ScriptedBatchDecode::new(
            vec![one_hot(vocab, 1), one_hot(vocab, 2), one_hot(vocab, 3)],
            vocab,
            false,
        );
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            3,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        for _ in 0..3 {
            manager.submit(capped_greedy_req(1, 4)).unwrap();
        }

        let tokens = drive_recording_rows(&mut manager, |_| {});
        let occupancy = manager.occupancy();

        assert_eq!(occupancy.max_batch, 3);
        assert_eq!(
            occupancy.max_rows_in_step, 3,
            "three concurrent requests must share a forward"
        );
        assert!(
            occupancy.mean_rows_per_step().unwrap() > 1.0,
            "mean rows per forward proves the batch was not serialized: {occupancy:?}"
        );
        assert_eq!(occupancy.peak_utilization(), 1.0);
        // Each row's scripted logits are one-hot on a different token, so
        // identical streams would mean the demux crossed rows.
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens[&0], vec![1; 4]);
        assert_eq!(tokens[&1], vec![2; 4]);
        assert_eq!(tokens[&2], vec![3; 4]);
    }

    /// One request on an eight-row manager must report occupancy 1, so the
    /// counter cannot be mistaken for "the configured maximum".
    #[test]
    fn a_lone_request_reports_occupancy_of_one() {
        let tokenizer = test_tokenizer();
        let vocab = 8usize;
        let decode = ScriptedBatchDecode::new(vec![one_hot(vocab, 1); 8], vocab, false);
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            8,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        manager.submit(capped_greedy_req(1, 3)).unwrap();

        drive_recording_rows(&mut manager, |_| {});
        let occupancy = manager.occupancy();

        assert_eq!(occupancy.max_rows_in_step, 1);
        assert_eq!(occupancy.mean_rows_per_step(), Some(1.0));
        assert_eq!(occupancy.peak_utilization(), 0.125);
    }

    /// Ragged rows: when a short row retires early the remaining forwards carry
    /// fewer rows, so the mean lands strictly between the peak and 1.
    #[test]
    fn ragged_rows_shrink_the_batch_as_they_retire() {
        let tokenizer = test_tokenizer();
        let vocab = 8usize;
        let decode = ScriptedBatchDecode::new(
            vec![one_hot(vocab, 1), one_hot(vocab, 2), one_hot(vocab, 3)],
            vocab,
            false,
        );
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            3,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        manager.submit(capped_greedy_req(1, 1)).unwrap();
        manager.submit(capped_greedy_req(1, 2)).unwrap();
        manager.submit(capped_greedy_req(1, 9)).unwrap();

        let tokens = drive_recording_rows(&mut manager, |_| {});
        let occupancy = manager.occupancy();

        assert_eq!(tokens[&0].len(), 1, "row 0 stops after its own budget");
        assert_eq!(tokens[&1].len(), 2);
        assert_eq!(tokens[&2].len(), 9);
        assert_eq!(tokens[&2], vec![3; 9], "the long row keeps its own token");
        assert_eq!(occupancy.max_rows_in_step, 3);
        let mean = occupancy.mean_rows_per_step().unwrap();
        assert!(
            mean > 1.0 && mean < 3.0,
            "a ragged batch decodes fewer rows once short rows retire: {occupancy:?}"
        );
    }

    /// A request queued behind a full batch must be admitted into the slot a
    /// retired row frees, and must then receive *that physical row's* tokens.
    #[test]
    fn a_queued_request_reuses_the_slot_a_retired_row_freed() {
        let tokenizer = test_tokenizer();
        let vocab = 8usize;
        // Physical row 0 emits token 1, row 1 emits token 2.
        let decode =
            ScriptedBatchDecode::new(vec![one_hot(vocab, 1), one_hot(vocab, 2)], vocab, false);
        let mut manager = ContinuousBatchManager::new(
            Box::new(decode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            2,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let short = manager.submit(capped_greedy_req(1, 1)).unwrap();
        let long = manager.submit(capped_greedy_req(1, 6)).unwrap();
        // Third request cannot be assigned: both physical rows are taken.
        let late = manager.submit(capped_greedy_req(1, 2)).unwrap();
        manager.admit_pending();
        assert_eq!(manager.active_len(), 2);
        assert_eq!(manager.pending_len(), 1, "the third request must wait");

        let mut admitted_late_while_long_ran = false;
        let tokens = drive_recording_rows(&mut manager, |manager| {
            if manager.pending_len() == 0 && manager.active_len() == 2 {
                admitted_late_while_long_ran = true;
            }
        });
        let occupancy = manager.occupancy();

        assert!(
            admitted_late_while_long_ran,
            "the queued request must enter the freed slot while the long row still decodes"
        );
        assert_eq!(tokens[&short.id], vec![1]);
        assert_eq!(tokens[&long.id], vec![2; 6]);
        assert_eq!(
            tokens[&late.id],
            vec![1; 2],
            "the late request must take over physical row 0 and read its logits"
        );
        assert_eq!(occupancy.max_rows_in_step, 2);
        assert!(occupancy.mean_rows_per_step().unwrap() > 1.0);
    }

    /// Before any forward there is nothing honest to report.
    #[test]
    fn occupancy_is_empty_before_the_first_forward() {
        let tokenizer = test_tokenizer();
        let manager = ContinuousBatchManager::new(
            Box::new(AcceptAssignDecode),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            None,
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let occupancy = manager.occupancy();
        assert_eq!(occupancy.steps, 0);
        assert_eq!(occupancy.mean_rows_per_step(), None);
        assert_eq!(occupancy.peak_utilization(), 0.0);
        assert_eq!(occupancy.max_batch, 1);
    }

    #[derive(Clone, Copy, PartialEq)]
    enum RowFault {
        Restore,
        WrongCursor,
        Fused,
        Forward(usize),
    }

    struct ScriptedChunkedDecode {
        independent: bool,
        fault: Option<RowFault>,
        chunked: bool,
        batch: usize,
        vocab: usize,
        row_len: Vec<usize>,
        active: Vec<bool>,
        row_tokens: Vec<Vec<i64>>,
        row_logits: Vec<Vec<f32>>,
        prefix_restore_len: usize,
        prefill_chunks: std::rc::Rc<std::cell::RefCell<Vec<(usize, usize, bool)>>>,
        decode_steps: std::rc::Rc<std::cell::RefCell<Vec<Vec<usize>>>>,
        timeline: std::rc::Rc<std::cell::RefCell<Vec<String>>>,
        restored_rows: std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
    }

    impl ScriptedChunkedDecode {
        fn new(row_logits: Vec<Vec<f32>>, vocab: usize, prefix_restore_len: usize) -> Self {
            let batch = row_logits.len();
            Self {
                independent: false,
                fault: None,
                chunked: true,
                batch,
                vocab,
                row_len: vec![0; batch],
                active: vec![false; batch],
                row_tokens: vec![Vec::new(); batch],
                row_logits,
                prefix_restore_len,
                prefill_chunks: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
                decode_steps: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
                timeline: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
                restored_rows: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
            }
        }
    }

    impl<'a> BatchedDecodeSession<'a> for ScriptedChunkedDecode {
        fn batch_size(&self) -> usize {
            self.batch
        }

        fn max_len(&self) -> usize {
            4096
        }

        fn row_len(&self, row: usize) -> nxrt_model_io::Result<usize> {
            Ok(self.row_len[row])
        }

        fn active_rows(&self) -> Vec<usize> {
            self.active
                .iter()
                .enumerate()
                .filter_map(|(i, &a)| a.then_some(i))
                .collect()
        }

        fn deactivate_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
            self.active[row] = false;
            self.row_len[row] = 0;
            self.row_tokens[row].clear();
            Ok(())
        }

        fn assign_row(&mut self, row: usize) -> nxrt_model_io::Result<()> {
            self.active[row] = true;
            self.row_len[row] = 0;
            self.row_tokens[row].clear();
            Ok(())
        }

        fn snapshot_row(
            &mut self,
            row: usize,
        ) -> nxrt_model_io::Result<nxrt_decode::batch::BatchedRowSnapshot> {
            Ok(nxrt_decode::batch::BatchedRowSnapshot::with_backend_state(
                row,
                self.row_len[row],
                self.active[row],
                self.row_tokens[row].clone(),
            ))
        }

        fn restore_row(
            &mut self,
            row: usize,
            snapshot: &nxrt_decode::batch::BatchedRowSnapshot,
        ) -> nxrt_model_io::Result<()> {
            self.row_len[row] = snapshot.logical_len();
            self.active[row] = snapshot.active();
            if let Some(tokens) = snapshot.backend_state::<Vec<i64>>() {
                self.row_tokens[row] = tokens.clone();
            }
            self.restored_rows.borrow_mut().push(row);
            Ok(())
        }

        fn step_select(
            &mut self,
            next_token_ids: &[i64],
            position_ids: &[i64],
            advance_rows: &[bool],
        ) -> nxrt_model_io::Result<BatchStepLogits> {
            let mut stepped = Vec::new();
            let mut rows = vec![None; self.batch];
            for row in 0..self.batch {
                if !advance_rows[row] {
                    continue;
                }
                assert_eq!(position_ids[row] as usize, self.row_len[row]);
                self.row_tokens[row].push(next_token_ids[row]);
                self.row_len[row] += 1;
                if row == 1 && self.fault == Some(RowFault::Fused) {
                    self.fault = None;
                    return Err(ModelIoError::InvalidArgument(
                        "injected row failure in shared forward".into(),
                    ));
                }
                stepped.push(row);
                rows[row] = Some(self.row_logits[row].clone());
            }
            self.decode_steps.borrow_mut().push(stepped.clone());
            self.timeline
                .borrow_mut()
                .push(format!("decode:{stepped:?}"));
            Ok(BatchStepLogits::HostRows(rows))
        }

        fn step_active(
            &mut self,
            next_token_ids: &[i64],
            position_ids: &[i64],
        ) -> nxrt_model_io::Result<BatchStepLogits> {
            let active = self.active_rows();
            let mut rows = Vec::with_capacity(active.len());
            for (idx, &row) in active.iter().enumerate() {
                assert_eq!(position_ids[idx] as usize, self.row_len[row]);
                self.row_tokens[row].push(next_token_ids[idx]);
                self.row_len[row] += 1;
                rows.push(Some(self.row_logits[row].clone()));
            }
            self.decode_steps.borrow_mut().push(active);
            Ok(BatchStepLogits::HostRows(rows))
        }

        fn interleaves_independent_rows(&self) -> bool {
            self.independent
        }

        fn supports_chunked_prefill(&self) -> bool {
            self.chunked
        }

        fn try_restore_prefix_for_row(
            &mut self,
            row: usize,
            prompt_tokens: &[u32],
            _scope: Option<&[u8; 32]>,
            _semantic_prefix_len: Option<usize>,
        ) -> nxrt_model_io::Result<usize> {
            if row == 1 && self.fault == Some(RowFault::WrongCursor) {
                self.row_len[row] = 1;
                self.fault = None;
                return Ok(2);
            }
            if row == 1 && self.fault == Some(RowFault::Restore) {
                self.row_len[row] = 1;
                self.fault = None;
                return Err(ModelIoError::InvalidArgument(
                    "injected row failure after restore".into(),
                ));
            }
            if self.prefix_restore_len > 0 && prompt_tokens.len() > self.prefix_restore_len {
                self.row_len[row] = self.prefix_restore_len;
                self.row_tokens[row] = prompt_tokens[..self.prefix_restore_len]
                    .iter()
                    .map(|&t| i64::from(t))
                    .collect();
                Ok(self.prefix_restore_len)
            } else {
                Ok(0)
            }
        }

        fn prefill_row_chunk(
            &mut self,
            row: usize,
            token_ids: &[i64],
            start_pos: usize,
            want_logits: bool,
        ) -> nxrt_model_io::Result<Option<Vec<f32>>> {
            assert_eq!(start_pos, self.row_len[row]);
            self.row_tokens[row].extend_from_slice(token_ids);
            self.row_len[row] += token_ids.len();
            if row == 1 && self.fault == Some(RowFault::Forward(start_pos)) {
                self.fault = None;
                return Err(ModelIoError::InvalidArgument(
                    "injected row failure after write".into(),
                ));
            }
            self.prefill_chunks
                .borrow_mut()
                .push((row, token_ids.len(), want_logits));
            self.timeline.borrow_mut().push(format!(
                "prefill:row={row}:len={}:done={want_logits}",
                token_ids.len()
            ));
            let _ = self.vocab;
            Ok(want_logits.then(|| self.row_logits[row].clone()))
        }
    }

    fn check_chunked_failure(fault: RowFault, independent: bool, prompt_len: usize) {
        let tokenizer = test_tokenizer();
        let mut backend =
            ScriptedChunkedDecode::new((1..=3).map(|token| one_hot(8, token)).collect(), 8, 0);
        backend.independent = independent;
        backend.fault = Some(fault);
        let restored = backend.restored_rows.clone();
        let mut manager = ContinuousBatchManager::new(
            Box::new(backend),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            Some(8),
            3,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1 << 20),
        )
        .unwrap();
        let mut victim = greedy_req(1);
        victim.prompt = GeneratePrompt::TokenIds(vec![1; prompt_len]);
        let first = manager.submit(greedy_req(1)).unwrap();
        let failed = manager.submit(victim.clone()).unwrap();
        let last = manager.submit(greedy_req(1)).unwrap();

        // A restore or prefill can fail before the first selection. A
        // subsequent decode can fail after every row has staged a token.
        let prior_steps = match fault {
            RowFault::Forward(position) => position,
            _ => 0,
        };
        for _ in 0..prior_steps {
            manager.step().unwrap();
            assert!(manager.poll().is_empty());
        }
        manager.step().unwrap();
        let mut aborted = Vec::new();
        for event in manager.poll() {
            let ContinuousBatchEvent::Aborted { handle, error, .. } = event else {
                panic!("provisional output leaked");
            };
            let expected = if fault == RowFault::WrongCursor {
                "2 cached rows at cursor 1"
            } else {
                "injected row failure"
            };
            assert!(error.contains(expected), "{error}");
            aborted.push(handle);
        }
        let view = manager.diagnostic().unwrap();
        assert!(view.committed_output_journal.iter().all(Vec::is_empty));
        if independent {
            assert_eq!(aborted, [failed]);
            assert_eq!(restored.borrow().as_slice(), [1]);
            for (slot, handle) in [(0, first), (2, last)] {
                assert_eq!(view.rows[slot].handle, Some(handle));
                assert_eq!(view.rows[slot].resident_tokens, prior_steps + 1);
            }
        } else {
            assert_eq!(aborted, [first, failed, last]);
            assert_eq!(restored.borrow().as_slice(), [0, 1, 2]);
        }
        assert_eq!(view.rows[1].resident_tokens, 0);
        let retry = manager.submit(victim).unwrap();
        let tokens = drive_to_completion(&mut manager);
        manager.drain().unwrap();
        if independent {
            assert_eq!(tokens[&first.id], vec![1; 6]);
            assert_eq!(tokens[&retry.id], vec![2; 6]);
            assert_eq!(tokens[&last.id], vec![3; 6]);
        } else {
            assert_eq!(tokens[&retry.id], vec![1; 6]);
        }
        assert!(!tokens.contains_key(&failed.id));
    }

    #[test]
    fn independent_row_failure_rolls_back_only_the_affected_slot() {
        check_chunked_failure(RowFault::Forward(2), true, 1);
        check_chunked_failure(RowFault::WrongCursor, true, 3);
        check_chunked_failure(RowFault::Forward(0), true, 3);
        check_chunked_failure(RowFault::Restore, true, 3);
    }

    #[test]
    fn coupled_row_failure_preserves_batch_wide_abort() {
        check_chunked_failure(RowFault::Fused, false, 1);
        check_chunked_failure(RowFault::Forward(0), false, 3);
        check_chunked_failure(RowFault::Restore, false, 3);
    }

    // One greedy token isolates time to first publication in manager steps.
    // Count actual forwards separately because one step can run multiple rows.
    fn prefill_trace(
        width: usize,
        prompts: &[usize],
        restore: usize,
        chunked: bool,
    ) -> (Vec<usize>, Vec<usize>) {
        let tokenizer = test_tokenizer();
        let mut logits = vec![0.0; 8];
        logits[2] = 5.0;
        let mut backend = ScriptedChunkedDecode::new(vec![logits; width], 8, restore);
        backend.chunked = chunked;
        let chunks = backend.prefill_chunks.clone();
        let steps = backend.decode_steps.clone();
        let mut manager = ContinuousBatchManager::new(
            Box::new(backend),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            Some(8),
            width,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();
        let mut indices = HashMap::new();
        for (index, &len) in prompts.iter().enumerate() {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; len]));
            request.options.greedy = true;
            request.options.max_new_tokens = 1;
            indices.insert(manager.submit(request).unwrap(), index);
        }
        let mut finished = vec![0; prompts.len()];
        let mut turn = 0;
        while manager.has_pending_work() {
            turn += 1;
            assert!(turn <= prompts.iter().sum::<usize>() + prompts.len());
            manager.step().unwrap();
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Finished { handle, result } => {
                        assert_eq!(result.token_ids, [2]);
                        assert_eq!(result.prefix_cache_hit_len, restore);
                        finished[indices.remove(&handle).unwrap()] = turn;
                    }
                    ContinuousBatchEvent::Aborted { error, .. } => panic!("{error}"),
                    ContinuousBatchEvent::Token { .. } => {}
                }
            }
        }
        manager.drain().unwrap();
        assert!(indices.is_empty());
        let chunks = chunks.borrow();
        let work = chunks.iter().map(|&(_, len, _)| len).sum::<usize>()
            + steps.borrow().iter().map(Vec::len).sum::<usize>();
        assert_eq!(work, prompts.iter().map(|len| len - restore).sum::<usize>());
        eprintln!(
            "width={width} chunked={chunked} turns={turn} forwards={} work={work} finished={finished:?}",
            chunks.len() + steps.borrow().len()
        );
        (finished, chunks.iter().map(|&(row, _, _)| row).collect())
    }

    #[test]
    fn batch_admission_expires_waiters_without_touching_live_rows() -> anyhow::Result<()> {
        let tokenizer = test_tokenizer();
        let mut logits = vec![0.0; 8];
        logits[2] = 5.0;
        let backend = ScriptedChunkedDecode::new(vec![logits], 8, 0);
        let mut manager = ContinuousBatchManager::new(
            Box::new(backend),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None)?,
            None,
            Some(8),
            1,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )?;
        let request = || {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 16]));
            request.options.greedy = true;
            request.options.max_new_tokens = 1;
            request
        };
        let due = Instant::now() + std::time::Duration::from_secs(3600);
        let urgent = AdmissionOptions {
            priority: Priority::High,
            start_before: Some(due),
        };
        let late = AdmissionOptions {
            start_before: Some(Instant::now()),
            ..urgent
        };
        assert!(
            manager
                .submit_with_admission(request(), late)
                .unwrap_err()
                .is::<AdmissionExpired>()
        );
        let first = manager.submit(request())?;
        let live = manager.submit_with_admission(request(), urgent)?;
        let expired = manager.submit_with_admission(request(), urgent)?;
        let cancelled = manager.submit_with_admission(request(), urgent)?;
        manager.admit_pending();
        assert!(matches!(manager.poll_admissions().as_slice(),
            [ContinuousBatchAdmission::Assigned { handle }] if *handle == live));
        assert!(manager.cancel_pending(cancelled));
        // All slots busy. The already assigned row may finish after its start deadline.
        manager.admit_with_clock(|| due);
        assert!(matches!(manager.poll_admissions().as_slice(),
            [ContinuousBatchAdmission::Rejected { handle, error }]
            if *handle == expired && error.is::<AdmissionExpired>()));
        assert_eq!(manager.active_len(), 1);
        assert_eq!(manager.pending_len(), 1);
        assert!(manager.poll().is_empty());
        let later = manager.submit_with_admission(
            request(),
            AdmissionOptions {
                priority: Priority::High,
                start_before: None,
            },
        )?;
        let mut finished = Vec::new();
        while manager.has_pending_work() {
            manager.step()?;
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Finished { handle, result } => {
                        assert_eq!(result.token_ids, [2]);
                        finished.push(handle);
                    }
                    ContinuousBatchEvent::Aborted { error, .. } => panic!("{error}"),
                    ContinuousBatchEvent::Token { handle, .. } => {
                        assert!([live, first, later].contains(&handle))
                    }
                }
            }
        }
        manager.drain()?;
        assert_eq!(finished, [live, first, later]);
        assert!(matches!(manager.poll_admissions().as_slice(),
            [ContinuousBatchAdmission::Assigned { handle: a }, ContinuousBatchAdmission::Assigned { handle: b }]
            if *a == first && *b == later));
        Ok(())
    }

    #[test]
    fn prefill_trace_long_log_progresses_during_short_backfill() {
        let mut prompts = [16; 33];
        prompts[0] = 1536;
        let (baseline, _) = prefill_trace(3, &prompts, 0, false);
        let (finished, rows) = prefill_trace(3, &prompts, 0, true);
        assert!(baseline[0] > *baseline[1..].iter().max().unwrap());
        assert_eq!(rows[0], 1, "a short prompt should still finish first");
        assert!(rows[..6].contains(&0), "long log starved: {rows:?}");
        assert!(
            finished[0] < finished[12],
            "long log must progress before the queue drains"
        );
    }

    #[test]
    fn prefill_trace_four_resumes_share_each_round() {
        let (finished, rows) = prefill_trace(4, &[1792; 4], 256, true);
        assert_eq!(rows, [0, 1, 2, 3].repeat(3));
        assert_eq!(
            finished.iter().max().unwrap() - finished.iter().min().unwrap(),
            3
        );
    }

    #[test]
    fn chunked_prefill_interleaves_with_active_decode_and_backfills() {
        let tokenizer = test_tokenizer();
        let vocab = 8;
        let mut logits_row0 = vec![0.0; vocab];
        logits_row0[2] = 5.0;
        let mut logits_row1 = vec![0.0; vocab];
        logits_row1[3] = 5.0;
        let backend = ScriptedChunkedDecode::new(vec![logits_row0, logits_row1], vocab, 256);
        let chunks = backend.prefill_chunks.clone();
        let decode_steps = backend.decode_steps.clone();
        let timeline = backend.timeline.clone();
        let mut manager = ContinuousBatchManager::new(
            Box::new(backend),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            Some(vocab),
            2,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();

        // Row 0: short prompt (16 tokens) generating 4 tokens.
        // Row 1: long prompt (900 tokens; 256 restored from prefix cache, 644 left) generating 2 tokens.
        // Row 2: queued backfill request (20 tokens) generating 2 tokens.
        let mut short_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 16]));
        short_req.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 4,
            ..Default::default()
        };
        let mut long_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 900]));
        long_req.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 2,
            ..Default::default()
        };
        let mut backfill_req = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 20]));
        backfill_req.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 2,
            ..Default::default()
        };

        let h0 = manager.submit(short_req).unwrap();
        let h1 = manager.submit(long_req).unwrap();
        let h2 = manager.submit(backfill_req).unwrap();

        let mut finished: HashMap<usize, GenerateResult> = HashMap::new();
        while manager.has_pending_work() {
            manager.step().unwrap();
            for event in manager.poll() {
                match event {
                    ContinuousBatchEvent::Finished { handle, result } => {
                        finished.insert(handle.id, result);
                    }
                    ContinuousBatchEvent::Aborted { error, .. } => {
                        panic!("unexpected abort: {error}");
                    }
                    ContinuousBatchEvent::Token { .. } => {}
                }
            }
        }
        manager.drain().unwrap();

        let events = timeline.borrow();
        let first_row0_decode = events
            .iter()
            .position(|e| e == "decode:[0]")
            .expect("row 0 must advance through interleaved decode");
        let row1_prefill_done = events
            .iter()
            .position(|e| e.starts_with("prefill:row=1:") && e.ends_with(":done=true"))
            .expect("row 1 must complete chunked prefill");
        assert!(
            first_row0_decode < row1_prefill_done,
            "short request must decode before long request finishes chunked prefill: {events:?}"
        );
        assert_eq!(finished[&h0.id].token_ids, vec![2, 2, 2, 2]);
        assert_eq!(finished[&h1.id].token_ids, vec![3, 3]);
        assert_eq!(
            finished[&h1.id].prefix_cache_hit_len, 256,
            "restored tiered prefix length must be propagated to row result"
        );
        assert_eq!(finished[&h2.id].token_ids, vec![2, 2]);

        let recorded_chunks = chunks.borrow();
        let row1_chunks: Vec<usize> = recorded_chunks
            .iter()
            .filter(|&&(row, _, _)| row == 1)
            .map(|&(_, len, _)| len)
            .collect();
        assert_eq!(
            row1_chunks.iter().sum::<usize>(),
            900 - 256,
            "remaining prompt tokens after prefix restore must sum exactly"
        );
        assert!(
            row1_chunks.iter().all(|&len| len <= 512),
            "prefill chunks must respect DecodeRepayPacer bounds: {row1_chunks:?}"
        );
        assert!(
            !decode_steps.borrow().is_empty(),
            "active decode rows must advance through step_select"
        );
    }

    #[test]
    fn chunked_prefill_cancellation_rolls_back_atomically() {
        let tokenizer = test_tokenizer();
        let vocab = 8;
        let mut logits_row0 = vec![0.0; vocab];
        logits_row0[2] = 5.0;
        let mut logits_row1 = vec![0.0; vocab];
        logits_row1[3] = 5.0;
        let backend = ScriptedChunkedDecode::new(vec![logits_row0, logits_row1], vocab, 0);
        let restored = backend.restored_rows.clone();
        let mut manager = ContinuousBatchManager::new(
            Box::new(backend),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            None,
            Some(vocab),
            2,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();

        let mut req0 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 1200]));
        req0.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 3,
            ..Default::default()
        };
        let mut req1 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1; 16]));
        req1.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 3,
            ..Default::default()
        };
        let h0 = manager.submit(req0).unwrap();
        let h1 = manager.submit(req1).unwrap();

        // Advance one step so row 0 has partially prefilled (512 / 1200 tokens), then cancel row 0.
        manager.step().unwrap();
        assert!(manager.cancel(h0).unwrap());

        let mut aborted_h0 = false;
        let mut finished_h1 = None;
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Aborted { handle, .. } if handle == h0 => {
                    aborted_h0 = true;
                }
                ContinuousBatchEvent::Finished { handle, result } if handle == h1 => {
                    finished_h1 = Some(result);
                }
                _ => {}
            }
        }
        while manager.has_pending_work() {
            manager.step().unwrap();
            for event in manager.poll() {
                if let ContinuousBatchEvent::Finished { handle, result } = event
                    && handle == h1
                {
                    finished_h1 = Some(result);
                }
            }
        }
        manager.drain().unwrap();

        assert!(aborted_h0, "cancelled mid-prefill row must emit Aborted");
        assert!(
            restored.borrow().contains(&0),
            "cancelled mid-prefill row must restore its snapshot baseline"
        );
        assert_eq!(
            finished_h1
                .expect("sibling row must finish cleanly")
                .token_ids,
            vec![3, 3, 3]
        );
    }

    fn tiered_batch_fixture(cache: &Path) -> anyhow::Result<Engine> {
        Engine::from_dir(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
            crate::EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                native_decode_batch: Some(2),
                kv_cache_dir: Some(cache.to_owned()),
                kv_cache_block_tokens: Some(3),
                kv_cache_ram_bytes: Some(1 << 20),
                kv_cache_disk_bytes: Some(1 << 20),
                ..Default::default()
            },
        )
    }

    fn tiered_request(len: u32) -> GenerateRequest {
        let mut req = greedy_req(1);
        req.prompt = GeneratePrompt::TokenIds((1..=len).collect());
        req.options.max_new_tokens = 2;
        req
    }

    #[test]
    fn tiered_batch_publishes_committed_prefixes_across_slots_and_sessions() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut engine = tiered_batch_fixture(dir.path())?;
        let store = engine.tiered_prefix_store.clone().unwrap();
        let mut manager = engine.continuous_batch_manager(2)?;
        let first = finish_batch_request(&mut manager, tiered_request(7))?;
        assert_eq!(first.prefix_cache_hit_len, 0);
        assert_eq!(store.stats().puts, 1);
        let cached = finish_batch_request(&mut manager, tiered_request(7))?;
        assert_eq!(cached.prefix_cache_hit_len, 6);
        assert_eq!(cached.token_ids, first.token_ids);
        assert_eq!(store.stats().puts, 1);
        let extended = finish_batch_request(&mut manager, tiered_request(10))?;
        assert_eq!(extended.prefix_cache_hit_len, 6);
        assert_eq!(store.stats().puts, 2);
        drop(manager);
        store.flush();
        assert_eq!(store.stats().ssd_blocks, 2);
        let mut reader = tiered_batch_fixture(dir.path())?;
        let id = reader.create_session()?;
        let result = reader.generate_in_session(id, tiered_request(10))?;
        assert_eq!(result.prefix_cache_hit_len, 9);
        assert_eq!(result.token_ids, extended.token_ids);
        assert_eq!(reader.tiered_prefix_cache_stats().unwrap().ssd_hits, 1);
        Ok(())
    }

    #[test]
    fn tiered_batch_scopes_follow_requests_through_priority_and_reload() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut engine = tiered_batch_fixture(dir.path())?;
        let a = crate::PrefixCacheScope::new([0; 32]);
        let b = crate::PrefixCacheScope::new([1; 32]);
        // Two partitions have different saved cuts. The third is empty.
        let source = engine.create_native_session_in_scope(a)?;
        let seven = engine.generate_in_session(source, tiered_request(7))?;
        engine.close_session(source)?;
        let default = engine.create_session()?;
        let four = engine.generate_in_session(default, tiered_request(4))?;
        engine.close_session(default)?;

        let mut manager = engine.continuous_batch_manager(2)?;
        let first = manager.submit_in_scope(tiered_request(10), a, AdmissionOptions::default())?;
        let urgent = manager.submit_in_scope(
            tiered_request(7),
            b,
            AdmissionOptions {
                priority: Priority::High,
                ..Default::default()
            },
        )?;
        let queued = manager.submit(tiered_request(4))?;
        manager.admit_pending();
        assert!(matches!(manager.poll_admissions().as_slice(), [
            ContinuousBatchAdmission::Assigned { handle: u },
            ContinuousBatchAdmission::Assigned { handle: f },
        ] if *u == urgent && *f == first));
        assert_eq!(manager.pending_len(), 1);
        while manager.has_pending_work() {
            manager.step()?;
        }
        manager.drain()?;
        let mut finished = HashMap::new();
        for event in manager.poll() {
            match event {
                ContinuousBatchEvent::Finished { handle, result } => {
                    assert!(finished.insert(handle, result).is_none());
                }
                ContinuousBatchEvent::Aborted { error, .. } => anyhow::bail!("{error}"),
                _ => {}
            }
        }
        assert_eq!(finished.len(), 3);
        assert_eq!(finished[&first].prefix_cache_hit_len, 6);
        assert_eq!(finished[&urgent].prefix_cache_hit_len, 0);
        assert_eq!(finished[&queued].prefix_cache_hit_len, 3);
        assert_eq!(finished[&urgent].token_ids, seven.token_ids);
        assert_eq!(finished[&queued].token_ids, four.token_ids);
        drop(manager);
        engine.flush_tiered_prefix_cache();
        drop(engine);

        // The same ten tokens must resume from different committed cuts,
        // even after both the source sessions and physical slots are gone.
        let mut reader = tiered_batch_fixture(dir.path())?;
        for (scope, hit) in [(Some(a), 9), (Some(b), 6), (None, 3)] {
            let id = match scope {
                Some(scope) => reader.create_native_session_in_scope(scope)?,
                None => reader.create_session()?,
            };
            let result = reader.generate_in_session(id, tiered_request(10))?;
            assert_eq!(result.prefix_cache_hit_len, hit);
            assert_eq!(result.token_ids, finished[&first].token_ids);
            reader.close_session(id)?;
        }
        assert_eq!(reader.tiered_prefix_cache_stats().unwrap().ssd_hits, 3);
        Ok(())
    }

    #[test]
    fn tiered_batch_scopes_discard_cancelled_cuts_and_bypass_cold_requests() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut engine = tiered_batch_fixture(dir.path())?;
        let store = engine.tiered_prefix_store.clone().unwrap();
        let mut manager = engine.continuous_batch_manager(2)?;
        let a = crate::PrefixCacheScope::new([2; 32]);
        let b = crate::PrefixCacheScope::new([3; 32]);
        let handle = manager.submit_in_scope(tiered_request(7), a, Default::default())?;
        manager.step()?;
        assert_eq!(manager.diagnostic()?.rows[0].resident_tokens, 6);
        assert!(manager.cancel(handle)?);
        assert!(
            matches!(manager.poll().as_slice(), [ContinuousBatchEvent::Aborted { handle: h, .. }] if *h == handle)
        );
        assert_eq!(store.stats().puts, 0);

        // Reuse the slot for B, then return to A. Neither can see A's
        // cancelled checkpoint. A must also miss B's committed checkpoint.
        let other = manager.submit_in_scope(tiered_request(7), b, Default::default())?;
        let expected = finish_batch_handle(&mut manager, other)?;
        assert_eq!(expected.prefix_cache_hit_len, 0);
        for (cold, hits, puts) in [(false, 0, 2), (true, 0, 2), (false, 6, 2)] {
            let mut req = tiered_request(7);
            req.options.cold_start = cold;
            let retry = manager.submit_in_scope(req, a, Default::default())?;
            let result = finish_batch_handle(&mut manager, retry)?;
            assert_eq!(result.prefix_cache_hit_len, hits);
            assert_eq!(result.token_ids, expected.token_ids);
            assert_eq!(store.stats().puts, puts);
        }
        Ok(())
    }

    #[test]
    fn tiered_batch_drops_provisional_prefix_on_cancel_and_slot_reuse() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut engine = tiered_batch_fixture(dir.path())?;
        let store = engine.tiered_prefix_store.clone().unwrap();
        engine
            .native_session
            .as_mut()
            .unwrap()
            .set_prefill_chunk_size(Some(4));
        let mut manager = engine.continuous_batch_manager(2)?;
        let handle = manager.submit(tiered_request(7))?;
        // Yield at the forward limit first, then stop at the exact cache cut.
        for position in [4, 6] {
            manager.step()?;
            assert_eq!(manager.diagnostic()?.rows[0].resident_tokens, position);
        }
        assert_eq!(store.stats().puts, 0);
        assert!(manager.cancel(handle)?);
        assert!(
            matches!(manager.poll().as_slice(), [ContinuousBatchEvent::Aborted { handle: h, .. }] if *h == handle)
        );
        let mut cold = tiered_request(7);
        cold.options.cold_start = true;
        let expected = finish_batch_request(&mut manager, cold)?;
        assert_eq!(expected.prefix_cache_hit_len, 0);
        store.flush();
        assert_eq!(store.stats().puts, 0);
        assert_eq!(store.stats().ssd_blocks, 0);
        let retry = finish_batch_request(&mut manager, tiered_request(7))?;
        assert_eq!(retry.prefix_cache_hit_len, 0);
        assert_eq!(retry.token_ids, expected.token_ids);
        assert_eq!(store.stats().puts, 1);
        Ok(())
    }

    #[test]
    fn tiered_batch_failed_suffix_discards_only_its_own_checkpoint() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut engine = tiered_batch_fixture(dir.path())?;
        let store = engine.tiered_prefix_store.clone().unwrap();
        let mut manager = engine.continuous_batch_manager(2)?;
        let mut req = tiered_request(7);
        req.prompt = GeneratePrompt::TokenIds(vec![11, 12, 13, 14, 15, 16, u32::MAX]);
        let bad = manager.submit(req.clone())?;
        let good = manager.submit(tiered_request(7))?;
        manager.step()?;
        assert_eq!(manager.diagnostic()?.rows[0].resident_tokens, 6);
        assert_eq!(store.stats().puts, 0);
        while manager.has_pending_work() {
            manager.step()?;
        }
        manager.drain()?;
        let events = manager.poll();
        assert!(
            events.iter().any(|event| matches!(event,
                ContinuousBatchEvent::Aborted { handle, .. } if *handle == bad
            )),
            "{events:?}"
        );
        let expected = events
            .iter()
            .find_map(|event| match event {
                ContinuousBatchEvent::Finished { handle, result } if *handle == good => {
                    Some(&result.token_ids)
                }
                _ => None,
            })
            .context("healthy row did not finish")?;
        assert_eq!(store.stats().puts, 1);
        let hit = finish_batch_request(&mut manager, tiered_request(7))?;
        assert_eq!(hit.prefix_cache_hit_len, 6);
        assert_eq!(&hit.token_ids, expected);
        req.prompt = GeneratePrompt::TokenIds((11..=17).collect());
        assert_eq!(
            finish_batch_request(&mut manager, req)?.prefix_cache_hit_len,
            0
        );
        assert_eq!(store.stats().puts, 2);
        Ok(())
    }

    #[test]
    fn native_row_failure_keeps_siblings_and_recycles_the_bad_slot() -> anyhow::Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let open = |batch| {
            Engine::from_dir(
                &fixture,
                crate::EngineConfig {
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    native_decode_batch: Some(batch),
                    ..Default::default()
                },
            )
        };
        let mut oracle = open(1)?;
        let expected = [1, 2, 3].map(|token| oracle.generate(greedy_req(token)).unwrap().token_ids);
        let mut engine = open(3)?;
        let mut manager = engine.continuous_batch_manager(3)?;
        let first = manager.submit(greedy_req(1))?;
        // The embedding lookup fails during the middle slot's forward.
        let bad = manager.submit(greedy_req(u32::MAX))?;
        let last = manager.submit(greedy_req(3))?;
        manager.step()?;
        let events = manager.poll();
        assert!(
            matches!(events.as_slice(), [ContinuousBatchEvent::Aborted { handle, outcome: crate::pipeline::TurnTransactionOutcome::AbortToBaseline {
            reason: crate::pipeline::TurnAbortReason::ExecutionFailure, ..
        }, .. }] if *handle == bad),
            "{events:?}"
        );
        let replacement = manager.submit(greedy_req(2))?;
        let tokens = drive_to_completion(&mut manager);
        manager.drain()?;
        assert!(!tokens.contains_key(&bad.id));
        for (handle, expected) in [first, replacement, last].into_iter().zip(expected) {
            assert_eq!(tokens[&handle.id], expected);
        }
        Ok(())
    }

    #[test]
    fn native_slot_continuous_batch_matches_single_request_greedy_on_tiny_llm() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");

        // Default config (no native_decode_batch) keeps single-sequence capability.
        let mut default_engine = Engine::from_dir(
            &fixture,
            crate::EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .expect("load tiny-llm default native engine");
        assert_eq!(
            default_engine
                .batching_capability()
                .max_concurrent_sequences,
            Some(1)
        );
        let prompts: Vec<Vec<TokenId>> =
            vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8, 9, 10], vec![2, 4, 6]];
        let make_req = |tokens: &[TokenId]| {
            let mut req = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.to_vec()));
            req.options = GenerateOptions {
                greedy: true,
                max_new_tokens: 6,
                stop_on_eos: false,
                ..Default::default()
            };
            req
        };

        let expected: Vec<Vec<TokenId>> = prompts
            .iter()
            .map(|tokens| {
                default_engine
                    .generate(make_req(tokens))
                    .expect("single-request reference generation")
                    .token_ids
                    .to_vec()
            })
            .collect();
        assert!(expected.iter().all(|tokens| tokens.len() == 6));
        drop(default_engine);

        let mut engine = Engine::from_dir(
            &fixture,
            crate::EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                native_decode_batch: Some(3),
                ..Default::default()
            },
        )
        .expect("load tiny-llm multi-slot native engine");
        let capability = engine.batching_capability();
        assert_eq!(
            capability.max_concurrent_sequences(),
            Some(3),
            "{}",
            capability.reason()
        );
        let batched_requests: Vec<GenerateRequest> = prompts.iter().map(|t| make_req(t)).collect();
        let batched = engine
            .run_continuous_batch(batched_requests, 3)
            .expect("native slot continuous batch generation");
        let actual: Vec<Vec<TokenId>> = batched.into_iter().map(|r| r.token_ids.to_vec()).collect();

        assert_eq!(
            actual, expected,
            "multi-slot native continuous batch must produce bit-identical greedy tokens to solo generation"
        );
    }

    #[test]
    fn chunked_prefill_pass_rollover_preserves_live_staged_tokens() {
        let tokenizer = test_tokenizer();
        let vocab = 8;
        let mut logits_row0 = vec![0.0; vocab];
        logits_row0[2] = 5.0;
        let mut logits_row1 = vec![0.0; vocab];
        logits_row1[3] = 5.0;
        let backend = ScriptedChunkedDecode::new(vec![logits_row0, logits_row1], vocab, 0);
        // Tight metadata_max_context = 8 forces a workflow pass rollover while
        // staggered rows still hold staged tokens.
        let mut manager = ContinuousBatchManager::new(
            Box::new(backend),
            &tokenizer,
            crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
            Some(8),
            Some(vocab),
            2,
            batch_runtime(),
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        )
        .unwrap();

        let mut req0 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
        req0.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 6,
            ..Default::default()
        };
        let mut req1 = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2]));
        req1.options = GenerateOptions {
            greedy: true,
            max_new_tokens: 6,
            ..Default::default()
        };
        let h0 = manager.submit(req0).unwrap();
        let h1 = manager.submit(req1).unwrap();

        let mut finished: HashMap<usize, GenerateResult> = HashMap::new();
        while manager.has_pending_work() {
            manager.step().unwrap();
            for event in manager.poll() {
                if let ContinuousBatchEvent::Finished { handle, result } = event {
                    finished.insert(handle.id, result);
                }
            }
        }
        manager.drain().unwrap();
        assert!(
            manager.passes >= 2,
            "tight bound must exercise pass rollover"
        );
        assert_eq!(finished[&h0.id].token_ids, vec![2; 6]);
        assert_eq!(finished[&h1.id].token_ids, vec![3; 6]);
    }
}
