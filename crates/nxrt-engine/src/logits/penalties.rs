use super::*;

pub struct TemperatureProcessor {
    pub temperature: f32,
    pub dynamic: Option<crate::config::DynamicTemperatureConfig>,
}

impl TemperatureProcessor {
    pub(super) fn resolved_temperature(
        &self,
        logits: &[f32],
        candidates: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<f32> {
        let Some(dynamic) = self.dynamic.filter(|config| config.range > 0.0) else {
            return Ok(self.temperature);
        };
        if candidates <= 1 {
            return Ok(1.0);
        }
        let Some(probabilities) = softmax_probabilities(logits, _workspace.take_floats(0)?) else {
            return Ok(self.temperature);
        };
        let entropy: f32 = probabilities
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| -p * p.ln())
            .sum();
        let normalized = (entropy / (candidates as f32).ln()).clamp(0.0, 1.0);
        let minimum = (self.temperature - dynamic.range).max(0.0);
        let maximum = self.temperature + dynamic.range;
        Ok(minimum + (maximum - minimum) * normalized.powf(dynamic.exponent))
    }
}

impl LogitProcessor for TemperatureProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.dynamic.is_some_and(|config| config.range > 0.0) || logits_len == 0 {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        ProcessorWorkspace::allocate(
            scope,
            &[(logits_len, ProcessorAllocationRole::Scratch)],
            &[],
            &[],
            &[],
        )
    }

    fn stateless_raw_greedy_equivalent(&self) -> bool {
        // Only a static point mass. Dynamic entropy temperature and nonzero
        // scaling retain their full per-position processing path.
        self.temperature == 0.0 && self.dynamic.is_none_or(|config| config.range == 0.0)
    }

    fn preserves_argmax(&self) -> bool {
        self.temperature == 0.0 && self.dynamic.is_none_or(|config| config.range == 0.0)
    }

    fn device_sampling_transform(&self) -> Option<DeviceSamplingTransform> {
        if self.temperature.is_finite()
            && self.temperature > 0.0
            && self.dynamic.is_none_or(|config| config.range == 0.0)
        {
            Some(DeviceSamplingTransform::Temperature(self.temperature))
        } else {
            None
        }
    }

    fn needs_candidate_count(&self) -> bool {
        self.dynamic.is_some_and(|config| config.range > 0.0)
    }
    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        self.process_with_candidate_count(logits, context, logits.len(), _workspace)?;
        Ok(())
    }
    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        let temperature = self.resolved_temperature(logits, count, _workspace)?;
        if temperature == 0.0 {
            // A collapsed interval is a point mass on the first maximum, as
            // in llama.cpp's temperature sampler. Preserve exclusions and never
            // divide by zero when entropy underflows for a peaked distribution.
            if let Some((best, _)) = logits
                .iter()
                .enumerate()
                .filter(|(_, value)| !value.is_nan() && **value != f32::NEG_INFINITY)
                .max_by(|(a, x), (b, y)| {
                    x.partial_cmp(y)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.cmp(a))
                })
            {
                for (index, logit) in logits.iter_mut().enumerate() {
                    if index != best {
                        *logit = f32::NEG_INFINITY;
                    }
                }
            }
        } else if temperature.is_finite() && temperature > 0.0 && temperature != 1.0 {
            for logit in logits.iter_mut() {
                *logit /= temperature;
            }
        }
        Ok(count)
    }

    fn name(&self) -> &str {
        if self.dynamic.is_some_and(|config| config.range > 0.0) {
            "dynamic_temperature"
        } else {
            "temperature"
        }
    }
}

/// A finite additive bias or an explicit token exclusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LogitBias {
    Add(f32),
    Ban,
}

pub struct LogitBiasProcessor {
    pub biases: std::collections::BTreeMap<TokenId, LogitBias>,
}

impl LogitProcessor for LogitBiasProcessor {
    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        for (id, bias) in &self.biases {
            if let Some(logit) = usize::try_from(*id).ok().and_then(|id| logits.get_mut(id)) {
                match bias {
                    LogitBias::Add(value) => *logit += value,
                    LogitBias::Ban => *logit = f32::NEG_INFINITY,
                }
            }
        }
        Ok(())
    }
    fn name(&self) -> &str {
        "logit_bias"
    }
}

/// Repetition, frequency and presence penalties share one history window.
/// The count covers prompt tokens followed by committed generated tokens.
pub struct PenaltiesProcessor {
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// None uses the whole history; Some(0) disables all penalties.
    pub window: Option<usize>,
}

impl Default for PenaltiesProcessor {
    fn default() -> Self {
        Self {
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            window: None,
        }
    }
}

impl LogitProcessor for PenaltiesProcessor {
    fn device_sampling_transform(&self) -> Option<DeviceSamplingTransform> {
        (self.window.is_none()
            && self.repetition_penalty == 1.0
            && self.frequency_penalty == 0.0
            && self.presence_penalty.is_finite()
            && self.presence_penalty != 0.0)
            .then_some(DeviceSamplingTransform::Presence(self.presence_penalty))
    }

    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if self.window == Some(0)
            || (self.repetition_penalty == 1.0
                && self.frequency_penalty == 0.0
                && self.presence_penalty == 0.0)
        {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        ProcessorWorkspace::allocate(scope, &[], &[logits_len], &[], &[])
    }

    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if self.window == Some(0)
            || (self.repetition_penalty == 1.0
                && self.frequency_penalty == 0.0
                && self.presence_penalty == 0.0)
        {
            return Ok(());
        }
        let total = context
            .prompt_tokens
            .len()
            .saturating_add(context.generated_tokens.len());
        let skip = self.window.map_or(0, |window| total.saturating_sub(window));
        let mut counts = _workspace.take_indices(0)?;
        for &token in context
            .prompt_tokens
            .iter()
            .chain(context.generated_tokens.iter())
            .skip(skip)
        {
            if let Some(count) = counts.as_mut_slice().get_mut(token as usize) {
                *count += 1;
            }
        }
        for (token, &count) in counts
            .as_slice()
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
        {
            let logit = &mut logits[token];
            if *logit <= 0.0 {
                *logit *= self.repetition_penalty;
            } else {
                *logit /= self.repetition_penalty;
            }
            *logit -= count as f32 * self.frequency_penalty + self.presence_penalty;
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "penalties"
    }
}

/// Penalizes tokens that would extend a repeated suffix from the context.
///
/// For every earlier occurrence of the current suffix, DRY considers the token
/// that followed that occurrence. Once the repeated suffix reaches
/// `allowed_length`, that continuation receives
/// `multiplier * base^(matched_length - allowed_length)`.
pub struct DryProcessor {
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
    pub sequence_breakers: Vec<Vec<TokenId>>,
    pub window: Option<usize>,
}

impl LogitProcessor for DryProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.multiplier.is_finite()
            || self.multiplier <= 0.0
            || !self.base.is_finite()
            || self.base < 1.0
            || self.allowed_length == 0
        {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        let total = context
            .prompt_tokens
            .len()
            .checked_add(context.generated_tokens.len())
            .context("DRY history length overflows; shorten the request")?;
        if total <= self.allowed_length {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        let length = total.min(self.window.unwrap_or(total));
        ProcessorWorkspace::allocate(
            scope,
            &[(logits_len, ProcessorAllocationRole::Scratch)],
            &[],
            &[length, logits_len],
            &[],
        )
    }

    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.multiplier.is_finite()
            || self.multiplier <= 0.0
            || !self.base.is_finite()
            || self.base < 1.0
            || self.allowed_length == 0
        {
            return Ok(());
        }

        let total = context
            .prompt_tokens
            .len()
            .checked_add(context.generated_tokens.len())
            .context("DRY history length overflows; shorten the request")?;
        if total <= self.allowed_length {
            return Ok(());
        }
        let length = total.min(self.window.unwrap_or(total));
        let start = total - length;
        let token_at = |index: usize| {
            let index = start + index;
            if index < context.prompt_tokens.len() {
                context.prompt_tokens[index]
            } else {
                context.generated_tokens[index - context.prompt_tokens.len()]
            }
        };
        let mut boundary = _workspace.take_flags(0)?;
        let mut seen = _workspace.take_flags(1)?;
        let mut penalties = _workspace.take_floats(0)?;
        for breaker in self
            .sequence_breakers
            .iter()
            .filter(|breaker| !breaker.is_empty())
        {
            if breaker.len() > length {
                continue;
            }
            for offset in 0..=length - breaker.len() {
                if breaker
                    .iter()
                    .enumerate()
                    .all(|(index, &token)| token_at(offset + index) == token)
                {
                    boundary.as_mut_slice()[offset..offset + breaker.len()].fill(true);
                }
            }
        }
        for continuation_index in 1..length {
            let continuation = token_at(continuation_index) as usize;
            if boundary.as_slice()[continuation_index] {
                continue;
            }
            let mut matched_length = 0;
            let mut historical_index = continuation_index;
            let mut recent_index = length;
            while historical_index > 0 && recent_index > 0 {
                if token_at(historical_index - 1) != token_at(recent_index - 1)
                    || boundary.as_slice()[historical_index - 1]
                    || boundary.as_slice()[recent_index - 1]
                {
                    break;
                }
                matched_length += 1;
                historical_index -= 1;
                recent_index -= 1;
            }
            if matched_length >= self.allowed_length && continuation < logits.len() {
                let penalty = self.multiplier
                    * self
                        .base
                        .powi((matched_length - self.allowed_length) as i32);
                let current = &mut penalties.as_mut_slice()[continuation];
                if seen.as_slice()[continuation] {
                    *current = current.max(penalty);
                } else {
                    *current = penalty;
                    seen.as_mut_slice()[continuation] = true;
                }
            }
        }
        for (index, logit) in logits.iter_mut().enumerate() {
            if seen.as_slice()[index] {
                *logit -= penalties.as_slice()[index];
            }
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "dry"
    }
}

/// Request-owned observer of append-only generated output. A context at step
/// zero starts a new scan; repeated observations of a matched context agree.
/// Stop sequences remain immutable for the lifetime of the scan.
pub struct StopSequenceProcessor {
    pub(super) sequences: Vec<StopSequence>,
    pub(super) text_overlap: usize,
    pub(super) observed_text: AtomicUsize,
}

impl StopSequenceProcessor {
    pub fn new(sequences: Vec<StopSequence>) -> Self {
        let text_overlap = sequences
            .iter()
            .filter_map(|sequence| match sequence {
                StopSequence::Text(text) => Some(text.len().saturating_sub(1)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        Self {
            sequences,
            text_overlap,
            observed_text: AtomicUsize::new(0),
        }
    }
}

/// Earliest textual occurrence; configured order resolves equal positions.
pub fn first_text_stop<'a>(
    text: &str,
    sequences: impl Iterator<Item = (usize, &'a str)>,
    from: usize,
) -> Option<(usize, usize)> {
    let mut from = from.min(text.len());
    while !text.is_char_boundary(from) {
        from -= 1;
    }
    sequences
        .filter(|(_, stop)| !stop.is_empty())
        .filter_map(|(index, stop)| {
            text[from..]
                .find(stop)
                .map(|position| (from + position, index))
        })
        .min()
}

/// Output delivery boundary after full stops and incomplete stop prefixes.
pub struct TextStopBoundary {
    /// UTF-8-safe prefix that can be published now.
    pub visible_bytes: usize,
    /// Full stop's configured index; none means any held suffix is incomplete.
    pub matched_sequence: Option<usize>,
}

/// Match the same full-stop/held-prefix visibility rule as output delivery.
pub fn text_stop_boundary<'a>(
    text: &str,
    sequences: impl Iterator<Item = (usize, &'a str)> + Clone,
) -> TextStopBoundary {
    if let Some((position, index)) = first_text_stop(text, sequences.clone(), 0) {
        return TextStopBoundary {
            visible_bytes: position,
            matched_sequence: Some(index),
        };
    }
    let held = sequences
        .map(|(_, stop)| {
            stop.char_indices()
                .skip(1)
                .filter_map(|(length, _)| text.ends_with(&stop[..length]).then_some(length))
                .max()
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0);
    TextStopBoundary {
        visible_bytes: text.len() - held,
        matched_sequence: None,
    }
}

impl LogitProcessor for StopSequenceProcessor {
    fn process(
        &self,
        _logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// This processor never touches the logits -- it exists only for its
    /// [`signal`](Self::signal), which the loop reads through
    /// `finish_reason_after_token` on every step whether or not the chain was
    /// applied. So skipping the chain here loses nothing.
    fn only_observes_committed_output(&self) -> bool {
        true
    }
    fn preserves_argmax(&self) -> bool {
        true
    }

    fn signal(&self, context: &ProcessorContext) -> Option<ProcessorSignal> {
        let text = &context.generated_text;
        let previous = self.observed_text.load(Ordering::Relaxed);
        // Each request owns its chain. A new/reset context starts scanning at
        // zero; append-only steps scan only new text plus the longest overlap.
        let from = if context.step == 0 || previous > text.len() {
            0
        } else {
            previous.saturating_sub(self.text_overlap)
        };
        let text_match = first_text_stop(
            text,
            self.sequences
                .iter()
                .enumerate()
                .filter_map(|(index, sequence)| match sequence {
                    StopSequence::Text(stop) => Some((index, stop.as_str())),
                    _ => None,
                }),
            from,
        );
        let token_match = self
            .sequences
            .iter()
            .enumerate()
            .find_map(|(index, sequence)| match sequence {
                StopSequence::Tokens(tokens)
                    if !tokens.is_empty() && context.generated_tokens.ends_with(tokens) =>
                {
                    Some((text.len(), index))
                }
                _ => None,
            });
        let matched = text_match.into_iter().chain(token_match).min();
        // Retain a matched position so repeated observation remains idempotent.
        self.observed_text.store(
            matched.map_or(text.len(), |(position, _)| position),
            Ordering::Relaxed,
        );
        matched.map(|(_, index)| ProcessorSignal::StopSequence { index })
    }

    fn name(&self) -> &str {
        "stop_sequence"
    }
}
