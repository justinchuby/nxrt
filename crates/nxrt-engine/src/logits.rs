//! Logit processor chain.
//!
//! Mandatory bias, constraints and stop checks surround a declared ordered
//! sampler pipeline. Default stages follow llama.cpp ordering; Mirostat owns
//! its own temperature/selector mode. Device shortcuts require a cached typed
//! transform proof, including actual parameters and equivalent stage order.

use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorWorkspace,
};
use anyhow::Context as _;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::config::MirostatVersion;
use nxrt_llguidance::api::{GrammarInit, ParserLimits, TopLevelGrammar};
use nxrt_llguidance::toktrie::{ApproximateTokEnv, InferenceCapabilities, TokRxInfo, TokTrie};
use nxrt_llguidance::{Constraint as LlgConstraint, ParserFactory};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha12Rng;

/// Token id used by the generation engine.
pub type TokenId = u32;

/// A stop sequence expressed either as generated text or token ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopSequence {
    /// Stop when this string first appears in generated text, including inside
    /// a token's decoded fragment.
    Text(String),
    /// Stop when generated token ids end with this sequence.
    Tokens(Vec<TokenId>),
}

/// Borrowed history valid for one processor/sampler call. Retaining it requires
/// an explicit caller-owned copy; engine producers retain admitted owners.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessorContext<'a> {
    /// Prompt token ids for the sequence.
    pub prompt_tokens: &'a [TokenId],
    /// Tokens generated so far in this sequence.
    pub generated_tokens: &'a [TokenId],
    /// Generated text so far, if detokenization is available.
    pub generated_text: &'a str,
    /// Current step index.
    pub step: usize,
}

/// Non-logit side-channel emitted by processors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessorSignal {
    /// Insufficient indentation after a generated newline.
    IndentationLimit {
        visible_bytes: usize,
    },
    PredictionTimeLimit,
    /// A configured stop sequence matched the current generated output.
    StopSequence {
        index: usize,
    },
}

pub use crate::token_candidate::{TokenCandidate, TokenCandidateSource};

/// A decoding constraint returns the mask of tokens that keep the output valid.
///
/// The processor owns pre-decoded token text so constraints can validate at the
/// character level. Decoding every vocabulary token is intentionally simple and
/// correct, but can be slow for large vocabularies.
pub trait Constraint: Send + Sync {
    /// Prepare owned replacements without changing semantic state or old capacity.
    fn prepare(
        &self,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        Ok(crate::PreparedConstraint::empty(context, scope))
    }

    /// Stage synchronization of zero or one token emitted by an authored
    /// quantum. The replacement remains unpublished until the quantum's
    /// validated history is bound and consumed.
    fn prepare_advance(
        &self,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<crate::PreparedConstraint> {
        Ok(self.prepare(context, scope)?.for_successor(context))
    }

    /// Return exactly one decision per candidate. A grammar rejection is false;
    /// parser/history failures are errors, never a fabricated all-false mask.
    fn allowed_next_tokens(
        &self,
        context: &ProcessorContext,
        candidates: TokenCandidateSource<'_>,
        allowed: &mut [bool],
        prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()>;

    /// Whether [`apply_to_logits`](Self::apply_to_logits) masks a dense
    /// vocabulary slice directly without requiring a caller-allocated `bool`
    /// flag buffer. Constraints returning `true` must implement
    /// [`apply_to_logits`](Self::apply_to_logits).
    fn supports_direct_logit_mask(&self) -> bool {
        false
    }

    /// Mask `logits` in place directly (setting disallowed entries to `-inf`).
    ///
    /// Called by [`ConstraintProcessor`] whenever
    /// [`supports_direct_logit_mask`](Self::supports_direct_logit_mask) returns
    /// `true`.
    fn apply_to_logits(
        &self,
        _logits: &mut [f32],
        _context: &ProcessorContext,
        _eos_token_ids: &[TokenId],
        _prepared: &mut crate::PreparedConstraint,
    ) -> anyhow::Result<()> {
        anyhow::bail!(
            "{} advertised direct logit masking without implementing apply_to_logits",
            self.name()
        )
    }

    /// Whether accepting a selected token can change constraint validity before
    /// another mask is requested (for example, lazy grammar activation).
    fn needs_selection_feedback(&self) -> bool {
        false
    }

    /// Validate selected output before it is committed or published. Context
    /// contains the history preceding `token`; errors abort the selection.
    fn on_selected(&self, _token: TokenId, _context: &ProcessorContext) -> anyhow::Result<()> {
        Ok(())
    }

    fn name(&self) -> &str;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarConstraintKind {
    JsonSchema,
    Regex,
    Lark,
}

/// Exact transforms supported by device selection or draft verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeviceSamplingTransform {
    /// Verification only. Each row sees the committed history and its own draft prefix.
    Presence(f32),
    Temperature(f32),
    TopK(usize),
    TopP(f32),
    MinP(f32),
    TopKTopP {
        top_k: usize,
        top_p: f32,
    },
}

fn compare_candidate_logits(a: usize, b: usize, logits: &[f32]) -> std::cmp::Ordering {
    logits[a]
        .is_nan()
        .cmp(&logits[b].is_nan())
        .then_with(|| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .then_with(|| a.cmp(&b))
}

/// Logical candidate identities, allocated only for identity-sensitive stages.
/// Numeric masks alone do not remove a candidate from this set.
pub struct SamplingCandidates {
    indices: ProcessorArray<usize>,
    length: usize,
    hard_allowed: ProcessorArray<bool>,
}
impl SamplingCandidates {
    fn prepare(length: usize, scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        Ok(Self {
            indices: scope.allocate(length, ProcessorAllocationRole::Scratch)?,
            length,
            hard_allowed: scope.allocate(length, ProcessorAllocationRole::Scratch)?,
        })
    }
    fn reset(&mut self, logits: &[f32]) {
        self.length = logits.len();
        for (index, target) in self.indices.as_mut_slice().iter_mut().enumerate() {
            *target = index;
        }
        for (target, value) in self.hard_allowed.as_mut_slice().iter_mut().zip(logits) {
            *target = !value.is_nan() && *value != f32::NEG_INFINITY;
        }
    }
    #[cfg(test)]
    fn new(logits: &[f32], scope: &ProcessorAllocationScope) -> anyhow::Result<Self> {
        let mut candidates = Self::prepare(logits.len(), scope)?;
        candidates.reset(logits);
        Ok(candidates)
    }
    pub fn indices(&self) -> &[usize] {
        &self.indices.as_slice()[..self.length]
    }
    pub fn len(&self) -> usize {
        self.length
    }
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
    pub fn retain(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let indices = self.indices.as_mut_slice();
        let mut kept = 0;
        for position in 0..self.length {
            let id = indices[position];
            if keep(id) {
                indices[kept] = id;
                kept += 1;
            }
        }
        self.length = kept;
    }
    fn top_k(&mut self, logits: &[f32], k: usize) {
        if k == 0 || k >= self.length {
            return;
        }
        self.indices.as_mut_slice()[..self.length]
            .sort_unstable_by(|&a, &b| compare_candidate_logits(a, b, logits));
        self.length = k;
    }
}

/// A logit processor modifies the logit distribution before sampling.
pub trait LogitProcessor: Send + Sync {
    fn prepare(
        &self,
        _logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        Ok(ProcessorWorkspace::empty(scope))
    }

    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()>;
    fn name(&self) -> &str;

    /// Whether selected tokens update request-local sampler state.
    fn needs_selection_feedback(&self) -> bool {
        false
    }

    /// Stage a selected token. A later process call may rewind this choice
    /// using its generated-token prefix before retrying a branch.
    fn on_selected(
        &self,
        _token: TokenId,
        _context: &ProcessorContext,
        _scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn needs_candidate_identity(&self) -> bool {
        false
    }
    /// Preserve identities by default; a compacting stage must describe removal.
    fn process_with_candidates(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        candidates: &mut SamplingCandidates,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let count =
            self.process_with_candidate_count(logits, context, candidates.len(), _workspace)?;
        anyhow::ensure!(
            count == candidates.len(),
            "sampling stage '{}' changed candidate count from {} to {count} without an identity contract; implement process_with_candidates for this stage",
            self.name(),
            candidates.len()
        );
        Ok(())
    }

    /// Whether this processor needs logical candidate cardinality after truncation.
    fn needs_candidate_count(&self) -> bool {
        false
    }

    /// Process logits and carry the logical candidate-array size. Masking alone
    /// preserves the size; truncating samplers override this to describe removal.
    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        self.process(logits, context, _workspace)?;
        Ok(count)
    }

    /// Declare exact fixed-device semantics; unknown/custom transforms stay on host.
    fn device_sampling_transform(&self) -> Option<DeviceSamplingTransform> {
        None
    }

    /// Return a termination signal for the current context, if this processor owns one.
    fn signal(&self, _context: &ProcessorContext) -> Option<ProcessorSignal> {
        None
    }

    /// True only when processing leaves logits/candidates and selection feedback
    /// unchanged, and the processor observes committed output solely via signal.
    /// Such processors can share a raw-greedy speculative verification path.
    fn only_observes_committed_output(&self) -> bool {
        false
    }

    /// Explicit proof that raw greedy selection can omit this processor's
    /// process/prepare calls at speculative candidate positions. The processor
    /// must be stateless, preserve the first winning token, have no selection
    /// feedback or fallible per-token validation, and require no processed
    /// distribution for later signal/selection. This is stronger than merely
    /// preserving argmax; unknown and custom processors do not qualify.
    fn stateless_raw_greedy_equivalent(&self) -> bool {
        false
    }

    /// True when this processor may dynamically act as a no-op depending on
    /// runtime control state (e.g. an unlimited `reasoning_control` budget
    /// whose live end-reasoning signal has not fired). Checked via
    /// [`Self::is_currently_passthrough`] before each fast-path step.
    fn supports_dynamic_passthrough(&self) -> bool {
        false
    }

    /// True when this processor currently leaves logits untouched at the
    /// active step. Must only return `true` when [`Self::supports_dynamic_passthrough`]
    /// is also `true` and the processor can resynchronize from `generated_tokens`
    /// on any later step when it becomes active.
    fn is_currently_passthrough(&self) -> bool {
        false
    }

    /// Whether this processor is guaranteed to leave the position of the maximum
    /// logit unchanged, for every possible input.
    ///
    /// This is what lets greedy decoding skip the chain and take the device
    /// argmax, which never materializes logits on the host at all.
    ///
    /// Rank-preserving truncations and a static zero-temperature point mass
    /// may qualify. History penalties, constraints, typical sampling and XTC
    /// can change the winning token and must execute on host before selection.
    fn preserves_argmax(&self) -> bool {
        false
    }
}

/// Per-step prepared ownership proof. Numeric payloads cannot be reused for
/// another geometry or consumed twice.
pub struct PreparedProcessorChain {
    context_fingerprint: [u8; 32],
    identity: std::sync::Arc<ProcessorChainIdentity>,
    stages: Vec<ProcessorWorkspace>,
    candidates: Option<SamplingCandidates>,
    logits_len: usize,
    prompt_len: usize,
    generated_len: usize,
    step: usize,
    consumed: bool,
}

/// Ordered chain of logit processors.
struct ProcessorChainIdentity;
pub struct ProcessorChain {
    channel_delivery: crate::text_publication::ChannelDelivery,
    identity: std::sync::Arc<ProcessorChainIdentity>,
    vocabulary: Option<crate::pipeline::token_policy::SelectionVocabulary>,
    defined_token_ids: Option<nxrt_model_io::TokenIdInventory>,
    allocation_scope: ProcessorAllocationScope,
    processors: Vec<Box<dyn LogitProcessor>>,
    device_transforms: Option<Vec<DeviceSamplingTransform>>,
    has_dynamic_passthrough: bool,
    track_candidates: bool,
    track_candidate_ids: bool,
    optional_start: Option<usize>,
    selection_feedback: bool,
    publication_preparation:
        Option<std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
    text_execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
}

impl ProcessorChain {
    pub(crate) fn with_channel_delivery(
        mut self,
        delivery: crate::text_publication::ChannelDelivery,
    ) -> Self {
        self.channel_delivery = delivery;
        self
    }
    pub(crate) fn channel_delivery(&self) -> crate::text_publication::ChannelDelivery {
        self.channel_delivery
    }

    pub(crate) fn with_sampling_vocabulary(
        mut self,
        vocabulary: Option<crate::pipeline::token_policy::SelectionVocabulary>,
        defined_token_ids: Option<nxrt_model_io::TokenIdInventory>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.processors.is_empty() && self.vocabulary.is_none(),
            "sampling output authority must bind once before adding processors; compile a fresh chain for another domain"
        );
        self.identity = std::sync::Arc::new(ProcessorChainIdentity);
        self.vocabulary = vocabulary;
        self.defined_token_ids = defined_token_ids;
        if self.masks_undefined_output_ids() {
            self.device_transforms = None;
        }
        Ok(self)
    }
    /// Mandatory output membership can change raw argmax even without an
    /// explicit processor. All fast-path decisions consume this same fact.
    fn masks_undefined_output_ids(&self) -> bool {
        self.defined_token_ids
            .as_ref()
            .zip(self.vocabulary)
            .is_some_and(|(ids, domain)| ids.contiguous_prefix_len() < domain.preparation_width())
    }
    pub(crate) fn defined_token_ids(&self) -> Option<&nxrt_model_io::TokenIdInventory> {
        self.defined_token_ids.as_ref()
    }
    pub(crate) fn sampling_vocabulary(
        &self,
    ) -> Option<crate::pipeline::token_policy::SelectionVocabulary> {
        self.vocabulary
    }
    pub fn allocation_scope(&self) -> &ProcessorAllocationScope {
        &self.allocation_scope
    }
    pub(crate) fn text_execution(
        &self,
    ) -> Option<&std::sync::Arc<crate::text_execution::PreparedTextExecution>> {
        self.text_execution.as_ref()
    }
    pub(crate) fn bind_text_execution(
        &mut self,
        execution: Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<()> {
        self.text_execution = execution;
        Ok(())
    }
    pub(crate) fn publication_preparation(
        &self,
    ) -> Option<&std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>> {
        self.publication_preparation.as_ref()
    }
    pub(crate) fn publication_decoder(
        &self,
    ) -> Option<&std::sync::Arc<crate::byte_stream::ByteStreamContract>> {
        self.publication_preparation
            .as_ref()
            .and_then(|prepared| prepared.contract())
    }
    pub(crate) fn bind_publication_preparation(
        &mut self,
        decoder: Option<std::sync::Arc<crate::publication_decoder::PreparedPublicationDecoder>>,
    ) -> anyhow::Result<()> {
        if let Some(execution) = decoder
            .as_ref()
            .and_then(|decoder| decoder.text_execution())
        {
            self.bind_text_execution(Some(execution.clone()))?;
        }
        self.publication_preparation = decoder;
        Ok(())
    }
    pub fn new(allocation_scope: ProcessorAllocationScope) -> Self {
        Self {
            channel_delivery: Default::default(),
            identity: std::sync::Arc::new(ProcessorChainIdentity),
            vocabulary: None,
            defined_token_ids: None,
            allocation_scope,
            publication_preparation: None,
            text_execution: None,
            processors: Vec::new(),
            device_transforms: Some(Vec::new()),
            has_dynamic_passthrough: false,
            track_candidates: false,
            track_candidate_ids: false,
            optional_start: None,
            selection_feedback: false,
        }
    }

    pub fn builder(scope: ProcessorAllocationScope) -> ProcessorChainBuilder {
        ProcessorChainBuilder::new(scope)
    }

    pub fn add(&mut self, processor: Box<dyn LogitProcessor>) {
        self.identity = std::sync::Arc::new(ProcessorChainIdentity);
        self.track_candidates |= processor.needs_candidate_count();
        self.track_candidate_ids |= processor.needs_candidate_identity();
        self.selection_feedback |= processor.needs_selection_feedback();
        if self.selection_feedback {
            self.device_transforms = None;
        }
        if let Some(transforms) = &mut self.device_transforms {
            if let Some(transform) = processor.device_sampling_transform() {
                transforms.push(transform);
            } else if processor.only_observes_committed_output() {
                // Committed-output observers do not mutate logits.
            } else if processor.supports_dynamic_passthrough() {
                self.has_dynamic_passthrough = true;
            } else {
                self.device_transforms = None;
            }
        }
        self.processors.push(processor);
    }

    pub(crate) fn begin_optional_stages(&mut self) {
        self.identity = std::sync::Arc::new(ProcessorChainIdentity);
        self.optional_start = Some(self.processors.len());
    }

    pub(crate) fn has_dynamic_passthrough(&self) -> bool {
        self.has_dynamic_passthrough
    }

    /// True when every dynamic-passthrough processor (such as an unlimited
    /// `reasoning_control` budget) is currently idle and leaves logits untouched.
    pub(crate) fn all_dynamic_passthrough_idle(&self) -> bool {
        !self.has_dynamic_passthrough
            || self.processors.iter().all(|processor| {
                !processor.supports_dynamic_passthrough() || processor.is_currently_passthrough()
            })
    }

    pub(crate) fn device_transforms(&self) -> Option<&[DeviceSamplingTransform]> {
        if self.masks_undefined_output_ids() || !self.all_dynamic_passthrough_idle() {
            None
        } else {
            self.device_transforms.as_deref()
        }
    }

    /// Static portable-transform eligibility ignoring whether a live
    /// dynamic-passthrough control (e.g. "End thinking") has fired.
    pub(crate) fn has_static_device_transforms(&self) -> bool {
        !self.masks_undefined_output_ids()
            && self.device_transforms.as_ref().is_some_and(|ts| {
                !ts.iter()
                    .any(|t| matches!(t, DeviceSamplingTransform::Presence(_)))
            })
    }

    pub(crate) fn fuse_last_top_k_with_top_p(&mut self, top_p: f32) -> bool {
        let Some(DeviceSamplingTransform::TopK(top_k)) = self
            .processors
            .last()
            .and_then(|processor| processor.device_sampling_transform())
        else {
            return false;
        };
        self.identity = std::sync::Arc::new(ProcessorChainIdentity);
        self.processors.pop();
        self.processors
            .push(Box::new(TopKTopPProcessor { top_k, top_p }));
        self.device_transforms = if self.selection_feedback || self.masks_undefined_output_ids() {
            None
        } else {
            self.processors
                .iter()
                .try_fold(Vec::new(), |mut transforms, processor| {
                    if let Some(transform) = processor.device_sampling_transform() {
                        transforms.push(transform);
                        Some(transforms)
                    } else if processor.only_observes_committed_output()
                        || processor.supports_dynamic_passthrough()
                    {
                        Some(transforms)
                    } else {
                        None
                    }
                })
        };
        true
    }

    /// Whether explicit processors and mandatory output membership need no
    /// processing. Only then can raw argmax enable the decode fast path that
    /// selects the token on the device/buffer without materializing the full
    /// vocabulary on the host.
    pub fn is_empty(&self) -> bool {
        self.processors.is_empty() && !self.masks_undefined_output_ids()
    }
    pub(crate) fn supports_raw_greedy_speculation(&self) -> bool {
        !self.masks_undefined_output_ids()
            && !self.selection_feedback
            && self.processors.iter().all(|processor| {
                processor.only_observes_committed_output()
                    || processor.stateless_raw_greedy_equivalent()
                    || processor.is_currently_passthrough()
            })
    }

    /// Static single-forward greedy eligibility ignoring live control state
    /// so an armed `End thinking` signal falls back cleanly to a single
    /// host-processed step inside the sidecar loop rather than aborting.
    pub(crate) fn supports_raw_greedy_speculation_static(&self) -> bool {
        !self.masks_undefined_output_ids()
            && !self.selection_feedback
            && self.processors.iter().all(|processor| {
                processor.only_observes_committed_output()
                    || processor.stateless_raw_greedy_equivalent()
                    || processor.supports_dynamic_passthrough()
            })
    }

    /// Whether greedy selection over the raw logits gives the same token as
    /// greedy selection over this chain's output.
    ///
    /// An empty chain trivially qualifies, and so does a greedy request that
    /// only carries stop sequences -- which is what a chat template leaves
    /// behind once the sampling warpers are dropped. Requiring literal
    /// emptiness here denied the device argmax to every model shipping a chat
    /// template, which is nearly all of them.
    pub fn preserves_argmax(&self) -> bool {
        !self.masks_undefined_output_ids()
            && !self.selection_feedback
            && self.processors.iter().all(|processor| {
                processor.preserves_argmax() || processor.is_currently_passthrough()
            })
    }

    pub fn add_constraint(
        &mut self,
        constraint: Box<dyn Constraint>,
        token_texts: Vec<Option<String>>,
        eos_token_ids: Vec<TokenId>,
    ) {
        self.add(Box::new(ConstraintProcessor::new(
            constraint,
            token_texts,
            eos_token_ids,
        )));
    }

    /// Admit every stage's geometry-bound numeric owners before any stage
    /// mutates logits, semantic state, or RNG. A failed preparation drops the
    /// entire new candidate while leaving prior state unchanged.
    pub fn prepare(
        &self,
        logits_len: usize,
        context: &ProcessorContext,
    ) -> anyhow::Result<PreparedProcessorChain> {
        if let Some(vocabulary) = self.vocabulary {
            vocabulary.validate_row(logits_len)?;
        }
        let mut stages = Vec::new();
        stages
            .try_reserve_exact(self.processors.len())
            .context("prepare processor-stage descriptors; release memory")?;
        for processor in &self.processors {
            stages.push(
                processor
                    .prepare(logits_len, context, &self.allocation_scope)
                    .with_context(|| {
                        format!(
                            "prepare sampling stage '{}' before mutation",
                            processor.name()
                        )
                    })?,
            );
        }
        let candidates = self
            .track_candidate_ids
            .then(|| SamplingCandidates::prepare(logits_len, &self.allocation_scope))
            .transpose()?;
        Ok(PreparedProcessorChain {
            context_fingerprint: crate::constraint_workspace::fingerprint(context),
            identity: self.identity.clone(),
            stages,
            candidates,
            logits_len,
            prompt_len: context.prompt_tokens.len(),
            generated_len: context.generated_tokens.len(),
            step: context.step,
            consumed: false,
        })
    }
    fn retain_defined_rows(&self, logits: &mut [f32]) {
        let Some(ids) = &self.defined_token_ids else {
            return;
        };
        if ids.contiguous_prefix_len() >= logits.len() {
            return;
        }
        let mut defined = ids.ids().iter().copied().peekable();
        for (index, value) in logits.iter_mut().enumerate() {
            while defined.peek().is_some_and(|id| (*id as usize) < index) {
                defined.next();
            }
            if !defined.peek().is_some_and(|id| (*id as usize) == index) {
                *value = f32::NEG_INFINITY;
            }
        }
    }
    pub fn process(&self, logits: &mut [f32], context: &ProcessorContext) -> anyhow::Result<()> {
        let mut prepared = self.prepare(logits.len(), context)?;
        self.process_prepared(logits, context, &mut prepared)
    }
    pub fn process_prepared(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        prepared: &mut PreparedProcessorChain,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            std::sync::Arc::ptr_eq(&self.identity, &prepared.identity)
                && prepared.context_fingerprint
                    == crate::constraint_workspace::fingerprint(context)
                && !prepared.consumed
                && prepared.logits_len == logits.len()
                && prepared.stages.len() == self.processors.len()
                && prepared.prompt_len == context.prompt_tokens.len()
                && prepared.generated_len == context.generated_tokens.len()
                && prepared.step == context.step,
            "prepared processor chain geometry/history differs or was already consumed; prepare this exact step before sampling"
        );
        prepared.consumed = true;
        self.retain_defined_rows(logits);
        if self.track_candidate_ids {
            let split = self.optional_start.unwrap_or(0);
            for (processor, workspace) in self.processors[..split]
                .iter()
                .zip(&mut prepared.stages[..split])
            {
                processor
                    .process(logits, context, workspace)
                    .with_context(|| format!("mandatory stage '{}' failed", processor.name()))?;
            }
            let candidates = prepared.candidates.as_mut().context(
                "prepared candidate identities are missing; prepare this chain before execution",
            )?;
            candidates.reset(logits);
            for (processor, workspace) in self.processors[split..]
                .iter()
                .zip(&mut prepared.stages[split..])
            {
                processor
                    .process_with_candidates(logits, context, candidates, workspace)
                    .with_context(|| {
                        format!(
                            "sampling stage '{}' failed at generated token {}",
                            processor.name(),
                            context.generated_tokens.len()
                        )
                    })?;
            }
        } else if self.track_candidates {
            let mut count = logits.len();
            for (processor, workspace) in self.processors.iter().zip(&mut prepared.stages) {
                count = processor
                    .process_with_candidate_count(logits, context, count, workspace)
                    .with_context(|| {
                        format!(
                            "sampling stage '{}' failed at generated token {}",
                            processor.name(),
                            context.generated_tokens.len()
                        )
                    })?;
            }
        } else {
            for (processor, workspace) in self.processors.iter().zip(&mut prepared.stages) {
                processor
                    .process(logits, context, workspace)
                    .with_context(|| {
                        format!(
                            "sampling stage '{}' failed at generated token {}",
                            processor.name(),
                            context.generated_tokens.len()
                        )
                    })?;
            }
        }
        self.retain_defined_rows(logits);
        if self.masks_undefined_output_ids() {
            anyhow::ensure!(
                logits
                    .iter()
                    .any(|value| !value.is_nan() && *value > f32::NEG_INFINITY),
                "sampling output row of {} entries has no selectable defined token after enforcing its admitted output domain; inspect model logits and token bans instead of selecting an undefined or zero-probability ID",
                logits.len()
            );
        }
        Ok(())
    }

    /// Stage feedback only after processing and selecting against this context.
    /// Keep generated history unchanged until this method succeeds.
    pub fn on_selected(&self, token: TokenId, context: &ProcessorContext) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.defined_token_ids
                .as_ref()
                .is_none_or(|ids| ids.contains(token))
                && self
                    .vocabulary
                    .is_none_or(|domain| (token as usize) < domain.preparation_width()),
            "selected token {token} is outside the admitted defined output inventory; obey the canonical sampled domain before committing sampler state"
        );
        if self.selection_feedback {
            for processor in &self.processors {
                processor.on_selected(token, context, &self.allocation_scope).with_context(|| format!(
                    "sampling stage '{}' could not stage selected token {token} at generated token {}",
                    processor.name(), context.generated_tokens.len()
                ))?;
            }
        }
        Ok(())
    }

    /// Return the first termination signal from the ordered chain.
    pub fn signal(&self, context: &ProcessorContext) -> Option<ProcessorSignal> {
        // All observers must see committed output, even when an earlier one
        // wins the label priority (for example time versus indentation).
        self.processors.iter().fold(None, |first, processor| {
            let current = processor.signal(context);
            first.or(current)
        })
    }

    /// Processor names in configured order, useful for diagnostics and tests.
    pub fn names(&self) -> Vec<&str> {
        self.processors.iter().map(|proc| proc.name()).collect()
    }
}

/// Builder/registry for assembling custom processor chains.
pub struct ProcessorChainBuilder {
    chain: ProcessorChain,
}

impl ProcessorChainBuilder {
    pub fn new(scope: ProcessorAllocationScope) -> Self {
        Self {
            chain: ProcessorChain::new(scope),
        }
    }

    pub fn register_processor(mut self, processor: Box<dyn LogitProcessor>) -> Self {
        self.chain.add(processor);
        self
    }

    pub fn register_constraint(
        mut self,
        constraint: Box<dyn Constraint>,
        token_texts: Vec<Option<String>>,
        eos_token_ids: Vec<TokenId>,
    ) -> Self {
        self.chain
            .add_constraint(constraint, token_texts, eos_token_ids);
        self
    }

    pub fn build(self) -> ProcessorChain {
        self.chain
    }
}

// --- Built-in processors ---

pub struct ConstraintProcessor {
    constraint: Box<dyn Constraint>,
    token_texts: Vec<Option<String>>,
    /// Every id the model ends on, so a constrained decode treats each of them
    /// as terminal rather than only the one a caller happened to name.
    eos_token_ids: Vec<TokenId>,
}

impl ConstraintProcessor {
    pub fn new(
        constraint: Box<dyn Constraint>,
        token_texts: Vec<Option<String>>,
        eos_token_ids: Vec<TokenId>,
    ) -> Self {
        Self {
            constraint,
            token_texts,
            eos_token_ids,
        }
    }
}

impl LogitProcessor for ConstraintProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        // Validate token ID geometry before admitting or mutating parser state.
        TokenCandidateSource::vocabulary(&self.token_texts, &self.eos_token_ids, logits_len)?;
        let flags: &[usize] = if self.constraint.supports_direct_logit_mask() {
            &[]
        } else {
            &[logits_len]
        };
        let mut workspace = ProcessorWorkspace::allocate(scope, &[], &[], flags, &[])?;
        workspace.set_constraint(self.constraint.prepare(context, scope)?, logits_len);
        Ok(workspace)
    }
    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let candidates =
            TokenCandidateSource::vocabulary(&self.token_texts, &self.eos_token_ids, logits.len())?;
        if self.constraint.supports_direct_logit_mask() {
            workspace.validate_prepared_logits_len(logits.len())?;
            let mut prepared = workspace.take_constraint()?;
            prepared.validate_context(context)?;
            self.constraint
                .apply_to_logits(logits, context, &self.eos_token_ids, &mut prepared)
                .with_context(|| {
                    format!(
                        "{} could not compute a token mask at generated offset {}",
                        self.constraint.name(),
                        context.generated_tokens.len()
                    )
                })?;
            anyhow::ensure!(
                logits.iter().any(|logit| logit.is_finite()),
                "{} leaves no finite selectable token at generated offset {}; verify the tokenizer vocabulary can continue the grammar and relax incompatible token bans or constraints",
                self.constraint.name(),
                context.generated_tokens.len()
            );
            return Ok(());
        }
        let mut mask = workspace.take_flags(0)?;
        candidates.validate_mask(mask.as_slice())?;
        workspace.validate_prepared_logits_len(logits.len())?;
        let mut prepared = workspace.take_constraint()?;
        prepared.validate_context(context)?;
        self.constraint
            .allowed_next_tokens(context, candidates, mask.as_mut_slice(), &mut prepared)
            .with_context(|| {
                format!(
                    "{} could not compute a token mask at generated offset {}",
                    self.constraint.name(),
                    context.generated_tokens.len()
                )
            })?;
        for (idx, logit) in logits.iter_mut().enumerate() {
            if !mask.get(idx).copied().unwrap_or(false) {
                *logit = f32::NEG_INFINITY;
            }
        }
        anyhow::ensure!(
            logits.iter().any(|logit| logit.is_finite()),
            "{} leaves no finite selectable token at generated offset {}; verify the tokenizer vocabulary can continue the grammar and relax incompatible token bans or constraints",
            self.constraint.name(),
            context.generated_tokens.len()
        );
        Ok(())
    }

    fn needs_selection_feedback(&self) -> bool {
        self.constraint.needs_selection_feedback()
    }

    fn on_selected(
        &self,
        token: TokenId,
        context: &ProcessorContext,
        _scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        self.constraint.on_selected(token, context)
    }

    fn name(&self) -> &str {
        self.constraint.name()
    }
}

/// Validate an existing prefix as JSON syntax before model-aware admission.
/// Schema recognition and token masks use the shared byte-oriented constraint.
pub fn validate_json_prefix(text: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        JsonPrefixParser::parse(text).is_ok(),
        "JSON constraint prefix is not a valid partial JSON value; continue a syntactically valid JSON prefix or omit constrained JSON output"
    );
    Ok(())
}

/// Existing output could not be admitted into a requested grammar.
#[derive(Debug, thiserror::Error)]
#[error(
    "existing assistant prefix is rejected by the declared grammar: {source:#}; continue a prefix accepted by this grammar or change the requested grammar"
)]
pub struct ConstraintPrefixError {
    #[source]
    pub(crate) source: anyhow::Error,
}

mod grammar;
pub use grammar::*;

mod json_prefix;
use json_prefix::*;

mod penalties;
pub use penalties::*;

mod truncation;
pub use truncation::*;

mod mirostat;
pub use mirostat::*;

mod infill;
pub(crate) use infill::*;

mod adaptive;
pub use adaptive::*;

mod ranking;
use ranking::*;

/// Explicit finite allocation fixture for direct built-in processor tests.
#[cfg(test)]
pub(crate) trait ProcessorTestApply: LogitProcessor {
    fn process_for_test(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
    ) -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024 * 1024);
        let mut workspace = self.prepare(logits.len(), context, &scope)?;
        self.process(logits, context, &mut workspace)
    }
    fn process_with_candidate_count_for_test(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
    ) -> anyhow::Result<usize> {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024 * 1024);
        let mut workspace = self.prepare(logits.len(), context, &scope)?;
        self.process_with_candidate_count(logits, context, count, &mut workspace)
    }
    fn process_with_candidates_for_test(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        candidates: &mut SamplingCandidates,
    ) -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024 * 1024);
        let mut workspace = self.prepare(logits.len(), context, &scope)?;
        self.process_with_candidates(logits, context, candidates, &mut workspace)
    }
}
#[cfg(test)]
impl<P: LogitProcessor + ?Sized> ProcessorTestApply for P {}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "processor_workspace_tests.rs"]
mod prepared_workspace_tests;

#[cfg(test)]
#[path = "constraint_payload_tests.rs"]
mod constraint_payload_tests;
