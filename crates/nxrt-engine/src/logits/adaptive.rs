use super::*;

/// Request-local adaptive probability transform. The ordinary terminal sampler
/// supplies the draw; selected-token feedback records original probabilities.
pub(crate) struct AdaptivePProcessor {
    pub(super) config: crate::AdaptivePConfig,
    pub(super) state: Mutex<AdaptivePState>,
}

#[derive(Clone, Copy)]
pub(super) struct AdaptivePStats {
    pub(super) weighted_sum: f32,
    pub(super) total_weight: f32,
}

#[derive(Clone, Copy)]
pub(super) struct AdaptivePSelection {
    pub(super) token: TokenId,
    pub(super) before: AdaptivePStats,
}

#[derive(Default)]
pub(super) struct AdaptivePSelections {
    pub(super) tokens: Option<ProcessorArray<u32>>,
    pub(super) weighted: Option<ProcessorArray<f32>>,
    pub(super) total: Option<ProcessorArray<f32>>,
    pub(super) length: usize,
}

impl AdaptivePSelections {
    pub(super) fn prepared(workspace: &mut ProcessorWorkspace) -> anyhow::Result<Self> {
        Ok(Self {
            tokens: Some(workspace.take_tokens(0)?),
            weighted: Some(workspace.take_floats(1)?),
            total: Some(workspace.take_floats(2)?),
            length: 0,
        })
    }
    pub(super) fn len(&self) -> usize {
        self.length
    }
    pub(super) fn before(&self, index: usize) -> AdaptivePStats {
        AdaptivePStats {
            weighted_sum: self.weighted.as_ref().expect("prepared selection weights")[index],
            total_weight: self.total.as_ref().expect("prepared selection totals")[index],
        }
    }
    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = AdaptivePSelection> + '_ {
        (0..self.length).map(|index| AdaptivePSelection {
            token: self.tokens.as_ref().expect("prepared selection tokens")[index],
            before: self.before(index),
        })
    }
    pub(super) fn truncate(&mut self, length: usize) {
        self.length = self.length.min(length);
    }
    pub(super) fn push(&mut self, selection: AdaptivePSelection) -> anyhow::Result<()> {
        let tokens=self.tokens.as_mut().context("adaptive_p selection token capacity was not prepared; prepare this step before selection")?;
        let weighted=self.weighted.as_mut().context("adaptive_p selection weight capacity was not prepared; prepare this step before selection")?;
        let total=self.total.as_mut().context("adaptive_p selection total capacity was not prepared; prepare this step before selection")?;
        anyhow::ensure!(
            self.length < tokens.len() && self.length < weighted.len() && self.length < total.len(),
            "adaptive_p selected beyond prepared history capacity; prepare the same generated-history geometry before selection"
        );
        tokens.as_mut_slice()[self.length] = selection.token;
        weighted.as_mut_slice()[self.length] = selection.before.weighted_sum;
        total.as_mut_slice()[self.length] = selection.before.total_weight;
        self.length += 1;
        Ok(())
    }
}

pub(super) struct AdaptivePPending {
    pub(super) generated_len: usize,
    pub(super) original_probabilities: ProcessorArray<f32>,
    pub(super) next_selections: AdaptivePSelections,
}

pub(super) struct AdaptivePState {
    pub(super) stats: AdaptivePStats,
    pub(super) selections: AdaptivePSelections,
    pub(super) pending: Option<AdaptivePPending>,
}

impl AdaptivePProcessor {
    pub(crate) fn new(config: crate::AdaptivePConfig) -> anyhow::Result<Self> {
        config.validate()?;
        anyhow::ensure!(
            config.target >= 0.0,
            "adaptive_p processor requires a non-negative adaptive_target; omit the processor when adaptation is disabled"
        );
        Ok(Self {
            config,
            state: Mutex::new(AdaptivePState {
                stats: AdaptivePStats {
                    weighted_sum: config.target / (1.0 - config.decay),
                    total_weight: 1.0 / (1.0 - config.decay),
                },
                selections: AdaptivePSelections::default(),
                pending: None,
            }),
        })
    }
}

impl LogitProcessor for AdaptivePProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        let length = context
            .generated_tokens
            .len()
            .checked_add(1)
            .context("adaptive_p selection history length overflows; shorten generation")?;
        ProcessorWorkspace::allocate(
            scope,
            &[
                (logits_len, ProcessorAllocationRole::Probabilities),
                (length, ProcessorAllocationRole::History),
                (length, ProcessorAllocationRole::History),
            ],
            &[],
            &[],
            &[length],
        )
    }

    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let mut next_selections = AdaptivePSelections::prepared(_workspace)?;
        let probabilities = softmax_probabilities(logits,_workspace.take_floats(0)?).ok_or_else(|| anyhow::anyhow!("adaptive_p could not normalize model logits; leave a finite unmasked candidate by reducing penalties/token bans, or inspect non-finite model outputs"))?;
        let mut state = self.state.lock().map_err(|_| {
            anyhow::anyhow!("adaptive_p request state is poisoned; restart this generation")
        })?;
        let common = state
            .selections
            .iter()
            .zip(context.generated_tokens)
            .take_while(|(selection, token)| selection.token == **token)
            .count();
        if common < state.selections.len() {
            state.stats = state.selections.before(common);
            state.selections.truncate(common);
        }
        anyhow::ensure!(
            common == context.generated_tokens.len(),
            "adaptive_p history contains tokens without selection feedback at offset {common}; restart generation or use the engine's token-selection pipeline"
        );
        state.pending = None;
        for selection in state.selections.iter() {
            next_selections.push(selection)?;
        }
        let target = (2.0 * self.config.target
            - state.stats.weighted_sum / state.stats.total_weight)
            .clamp(0.0, 1.0);
        for (logit, probability) in logits.iter_mut().zip(&probabilities) {
            if logit.is_nan() || *logit == f32::NEG_INFINITY {
                *logit = f32::NEG_INFINITY;
                continue;
            }
            let distance = ((*probability - target) * (1.0 / 0.3)).abs();
            *logit = 5.0 - 10.0 * distance * distance / (1.0 + distance);
        }
        state.pending = Some(AdaptivePPending {
            generated_len: context.generated_tokens.len(),
            original_probabilities: probabilities,
            next_selections,
        });
        Ok(())
    }
    fn needs_selection_feedback(&self) -> bool {
        true
    }
    fn on_selected(
        &self,
        token: TokenId,
        context: &ProcessorContext,
        _scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        let mut state = self.state.lock().map_err(|_| {
            anyhow::anyhow!("adaptive_p request state is poisoned; restart this generation")
        })?;
        let mut pending = state.pending.take().ok_or_else(|| anyhow::anyhow!("adaptive_p selection has no pending probability distribution; process logits before staging a token"))?;
        anyhow::ensure!(
            pending.generated_len == context.generated_tokens.len()
                && state.selections.len() == pending.generated_len
                && state
                    .selections
                    .iter()
                    .zip(context.generated_tokens)
                    .all(|(selection, token)| selection.token == *token),
            "adaptive_p selection history changed after logits were processed; restart this generation"
        );
        let probability = *pending.original_probabilities.get(token as usize).ok_or_else(|| anyhow::anyhow!(
            "adaptive_p selected token {token} is outside the processed vocabulary; select a token from the model logits"
        ))?;
        let before = state.stats;
        pending
            .next_selections
            .push(AdaptivePSelection { token, before })?;
        state.stats = AdaptivePStats {
            weighted_sum: probability + self.config.decay * before.weighted_sum,
            total_weight: 1.0 + self.config.decay * before.total_weight,
        };
        state.selections = pending.next_selections;
        Ok(())
    }
    fn name(&self) -> &str {
        "adaptive_p"
    }
}

/// XTC randomly removes all but the least-probable token among top choices.
pub struct XtcProcessor {
    pub probability: f32,
    pub threshold: f32,
    pub(super) rng: Mutex<ChaCha12Rng>,
}

impl XtcProcessor {
    pub fn new(probability: f32, threshold: f32, seed: Option<u64>) -> Self {
        let rng = seed.map_or_else(rand::make_rng, ChaCha12Rng::seed_from_u64);
        Self {
            probability,
            threshold,
            rng: Mutex::new(rng),
        }
    }
}

impl LogitProcessor for XtcProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.probability.is_finite()
            || self.probability <= 0.0
            || !self.threshold.is_finite()
            || logits_len == 0
        {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        ProcessorWorkspace::allocate(
            scope,
            &[(logits_len, ProcessorAllocationRole::Scratch)],
            &[],
            &[logits_len],
            &[],
        )
    }

    fn process_with_candidates(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        candidates: &mut SamplingCandidates,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.probability.is_finite()
            || self.probability <= 0.0
            || !self.threshold.is_finite()
            || logits.is_empty()
        {
            return Ok(());
        }
        let mut masked = _workspace.take_flags(0)?;
        for (target, value) in masked.as_mut_slice().iter_mut().zip(logits.iter()) {
            *target = *value == f32::NEG_INFINITY || value.is_nan();
        }
        self.process(logits, context, _workspace)?;
        candidates.retain(|id| masked[id] || logits[id] != f32::NEG_INFINITY);
        Ok(())
    }

    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        let before = logits.iter().filter(|value| value.is_finite()).count();
        self.process(logits, context, _workspace)?;
        let after = logits.iter().filter(|value| value.is_finite()).count();
        Ok(count.saturating_sub(before.saturating_sub(after)))
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.probability.is_finite()
            || self.probability <= 0.0
            || !self.threshold.is_finite()
            || logits.is_empty()
        {
            return Ok(());
        }
        let should_apply = match self.rng.lock() {
            Ok(mut rng) => rng.random::<f32>() < self.probability.min(1.0),
            Err(_) => false,
        };
        if !should_apply {
            return Ok(());
        }
        let Some(probabilities) = softmax_probabilities(logits, _workspace.take_floats(0)?) else {
            return Ok(());
        };
        let qualifies =
            |probability: f32| probability > 0.0 && probability > self.threshold.max(0.0);
        let candidates = || {
            probabilities
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, probability)| qualifies(*probability))
        };
        if candidates().count() < 2 {
            return Ok(());
        }
        let keep_index = candidates()
            .min_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| left.0.cmp(&right.0))
            })
            .map(|(index, _)| index)
            .expect("XTC candidates are nonempty");
        for (index, _) in candidates() {
            if index != keep_index {
                logits[index] = f32::NEG_INFINITY;
            }
        }

        Ok(())
    }

    fn name(&self) -> &str {
        "xtc"
    }
}
