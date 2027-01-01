use super::*;

#[derive(Debug)]
pub(super) struct MirostatPreviousStep {
    pub(super) generated_length: usize,
    pub(super) probabilities: ProcessorArray<f32>,
}

#[derive(Debug)]
pub(super) struct MirostatState {
    pub(super) mu: f32,
    pub(super) previous_step: Option<MirostatPreviousStep>,
}

/// Mirostat v1/v2 adaptive surprise controller.
///
/// The processor applies the current `mu` cutoff before sampling. On the next
/// call it observes the token appended to `generated_tokens`, measures that
/// token's surprise under the prior full distribution, and applies
/// `mu -= eta * (surprise - tau)`.
pub struct MirostatProcessor {
    pub tau: f32,
    pub eta: f32,
    pub version: MirostatVersion,
    pub(super) state: Mutex<MirostatState>,
}

impl MirostatProcessor {
    pub fn new(tau: f32, eta: f32, version: MirostatVersion) -> Self {
        Self {
            tau,
            eta,
            version,
            state: Mutex::new(MirostatState {
                mu: 2.0 * tau,
                previous_step: None,
            }),
        }
    }

    #[cfg(test)]
    pub(super) fn current_mu(&self) -> f32 {
        self.state.lock().expect("mirostat state").mu
    }

    pub(super) fn v1_keep_count(ranked: &RankedProbabilities<'_>, mu: f32) -> usize {
        let positive = ranked
            .iter()
            .filter(|(_, probability)| *probability > 0.0)
            .count();
        let estimate_count = positive.min(100);
        if estimate_count < 2 {
            return positive.min(1);
        }
        let mut numerator = 0.0_f32;
        let mut denominator = 0.0_f32;
        for rank in 0..estimate_count - 1 {
            let probability = ranked.get(rank).expect("ranked positive entry").1;
            let next_probability = ranked.get(rank + 1).expect("ranked positive successor").1;
            if probability <= 0.0 || next_probability <= 0.0 {
                break;
            }
            let rank_ratio = ((rank + 2) as f32 / (rank + 1) as f32).ln();
            let probability_ratio = (probability / next_probability).ln();
            numerator += rank_ratio * probability_ratio;
            denominator += rank_ratio * rank_ratio;
        }
        let slope = numerator / denominator;
        let epsilon = slope - 1.0;
        let vocabulary = positive as f32;
        let keep =
            ((epsilon * 2.0_f32.powf(mu)) / (1.0 - vocabulary.powf(-epsilon))).powf(1.0 / slope);
        if !keep.is_finite() || slope <= 1.0 || epsilon <= 0.0 {
            return mirostat_v2_keep_count_prefix(ranked, positive, mu);
        }
        (keep.round() as usize).clamp(1, positive)
    }
}

impl LogitProcessor for MirostatProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.tau.is_finite()
            || self.tau <= 0.0
            || !self.eta.is_finite()
            || self.eta <= 0.0
            || logits_len == 0
        {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        ProcessorWorkspace::allocate(
            scope,
            &[(logits_len, ProcessorAllocationRole::Probabilities)],
            &[logits_len],
            &[],
            &[],
        )
    }

    fn process(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.tau.is_finite()
            || self.tau <= 0.0
            || !self.eta.is_finite()
            || self.eta <= 0.0
            || logits.is_empty()
        {
            return Ok(());
        }
        let Some(probabilities) = softmax_probabilities(logits, _workspace.take_floats(0)?) else {
            return Ok(());
        };
        let ranked = ranked_probabilities(&probabilities, _workspace.take_indices(0)?);
        let mut state = self.state.lock().map_err(|_| {
            anyhow::anyhow!("Mirostat request state is poisoned; restart this generation")
        })?;

        if let Some(previous) = state.previous_step.take() {
            if context.generated_tokens.len() < previous.generated_length {
                state.mu = 2.0 * self.tau;
            } else if let Some(&token_id) = context.generated_tokens.get(previous.generated_length)
                && let Some(&probability) = previous.probabilities.get(token_id as usize)
                && probability > 0.0
            {
                let surprise = -probability.log2();
                state.mu -= self.eta * (surprise - self.tau);
            }
        }

        let keep_count = match self.version {
            MirostatVersion::V1 => Self::v1_keep_count(&ranked, state.mu),
            MirostatVersion::V2 => mirostat_v2_keep_count(&ranked, state.mu),
        };
        for (index, _) in ranked.iter().skip(keep_count) {
            logits[index] = f32::NEG_INFINITY;
        }
        drop(ranked);
        state.previous_step = Some(MirostatPreviousStep {
            generated_length: context.generated_tokens.len(),
            probabilities,
        });
        Ok(())
    }

    fn name(&self) -> &str {
        match self.version {
            MirostatVersion::V1 => "mirostat_v1",
            MirostatVersion::V2 => "mirostat_v2",
        }
    }
}

pub(super) fn mirostat_v2_keep_count(ranked: &RankedProbabilities<'_>, mu: f32) -> usize {
    mirostat_v2_keep_count_prefix(ranked, ranked.len(), mu)
}

pub(super) fn mirostat_v2_keep_count_prefix(
    ranked: &RankedProbabilities<'_>,
    length: usize,
    mu: f32,
) -> usize {
    ranked
        .iter()
        .take(length)
        .position(|(_, probability)| probability <= 0.0 || -probability.log2() > mu)
        .unwrap_or(length)
        .max(1)
}
