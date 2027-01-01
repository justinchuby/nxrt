use super::*;

/// Top-n-sigma masks logits below maximum minus n population standard deviations.
pub struct TopNSigmaProcessor {
    pub n: f32,
}

impl LogitProcessor for TopNSigmaProcessor {
    fn preserves_argmax(&self) -> bool {
        true
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if self.n <= 0.0 {
            return Ok(());
        }
        let mut count = 0usize;
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        let mut maximum = f32::NEG_INFINITY;
        for &logit in logits.iter().filter(|logit| logit.is_finite()) {
            count += 1;
            let delta = f64::from(logit) - mean;
            mean += delta / count as f64;
            m2 += delta * (f64::from(logit) - mean);
            maximum = maximum.max(logit);
        }
        if count <= 1 {
            return Ok(());
        }
        let cutoff = f64::from(maximum) - f64::from(self.n) * (m2 / count as f64).sqrt();
        for logit in logits {
            if f64::from(*logit) < cutoff {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }
    fn name(&self) -> &str {
        "top_n_sigma"
    }
}

pub struct TopKProcessor {
    pub top_k: usize,
}

impl LogitProcessor for TopKProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        let length = if self.top_k > 256 && self.top_k < logits_len {
            logits_len
        } else {
            0
        };
        ProcessorWorkspace::allocate(
            scope,
            &[(length, ProcessorAllocationRole::Scratch)],
            &[],
            &[],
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
        candidates.top_k(logits, self.top_k);
        self.process(logits, context, _workspace)
    }

    fn preserves_argmax(&self) -> bool {
        true
    }

    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        self.process(logits, context, _workspace)?;

        Ok(if self.top_k > 0 {
            count.min(self.top_k)
        } else {
            count
        })
    }

    fn device_sampling_transform(&self) -> Option<DeviceSamplingTransform> {
        Some(DeviceSamplingTransform::TopK(self.top_k))
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let Some(mut boundary) = top_k_boundary(logits, self.top_k, _workspace)? else {
            return Ok(());
        };

        for logit in logits.iter_mut() {
            if !boundary.keeps(*logit) {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "top_k"
    }
}

/// Fused top-k then top-p.
///
/// Both are configured together in the common case, and running them as two
/// independent processors wastes most of the work. `TopKProcessor` prunes by
/// writing `-inf` in place while keeping the full vocabulary array, so
/// `TopPProcessor` then reads all of it -- on a 151,936-entry vocabulary with
/// `top_k = 40`, that is 151,896 entries scanned to learn they are already
/// excluded, twice (once to find the maximum, once to build the weights).
///
/// Fusing them keeps the k survivors from the top-k step and runs the nucleus
/// search on that set alone, which turns the top-p half from O(V) into O(k).
/// Measured at ~195 us versus ~0.5 us per token for the sizes above.
///
/// Behaviour is identical to running the two processors in sequence: the same
/// tokens survive, and the nucleus boundary uses the same f64 accumulation.
pub struct TopKTopPProcessor {
    pub top_k: usize,
    pub top_p: f32,
}

impl LogitProcessor for TopKTopPProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        let bounded = self.top_k > 0 && self.top_k < logits_len;
        let boundary = if bounded && self.top_k > 256 {
            logits_len
        } else {
            0
        };
        let probability = if self.top_p.is_finite() && self.top_p < 1.0 {
            if bounded { self.top_k } else { logits_len }
        } else {
            0
        };
        let ranks = if bounded { probability } else { 0 };
        ProcessorWorkspace::allocate(
            scope,
            &[
                (boundary, ProcessorAllocationRole::Scratch),
                (probability, ProcessorAllocationRole::Scratch),
            ],
            &[probability, ranks],
            &[],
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
        candidates.top_k(logits, self.top_k);
        let compact = self.top_p < 1.0
            && logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .is_finite();
        self.process(logits, context, _workspace)?;
        if compact {
            candidates.retain(|id| logits[id].is_finite());
        }
        Ok(())
    }

    fn preserves_argmax(&self) -> bool {
        true
    }

    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        self.process(logits, context, _workspace)?;
        let live = logits.iter().filter(|value| value.is_finite()).count();
        let limited = if self.top_k > 0 {
            count.min(self.top_k)
        } else {
            count
        };
        Ok(if self.top_p < 1.0 && live > 0 {
            live.min(limited)
        } else {
            limited
        })
    }

    fn device_sampling_transform(&self) -> Option<DeviceSamplingTransform> {
        Some(DeviceSamplingTransform::TopKTopP {
            top_k: self.top_k,
            top_p: self.top_p,
        })
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let boundary = top_k_boundary(logits, self.top_k, _workspace)?;
        let active = self.top_p.is_finite() && self.top_p < 1.0 && !logits.is_empty();
        let Some(mut boundary) = boundary else {
            if active {
                return apply_top_p(
                    logits,
                    self.top_p,
                    _workspace.take_floats(1)?,
                    _workspace.take_indices(0)?,
                );
            }
            return Ok(());
        };
        if !active {
            for logit in logits.iter_mut() {
                if !boundary.keeps(*logit) {
                    *logit = f32::NEG_INFINITY;
                }
            }
            return Ok(());
        }
        let mut weights = _workspace.take_floats(1)?;
        let mut tokens = _workspace.take_indices(0)?;
        let mut ranks = _workspace.take_indices(1)?;
        let mut length = 0;
        let mut maximum = f32::NEG_INFINITY;
        for (index, logit) in logits.iter_mut().enumerate() {
            if !boundary.keeps(*logit) {
                *logit = f32::NEG_INFINITY;
                continue;
            }
            if *logit > maximum {
                maximum = *logit;
            }
            tokens.as_mut_slice()[length] = index;
            weights.as_mut_slice()[length] = *logit;
            length += 1;
        }
        if length == 0 || !maximum.is_finite() {
            return Ok(());
        }
        let mut total = 0.0_f32;
        for weight in &mut weights.as_mut_slice()[..length] {
            *weight = (*weight - maximum).exp();
            total += *weight;
        }
        if !total.is_finite() || total <= 0.0 {
            return Ok(());
        }
        let inverse_total = 1.0_f32 / total;
        let mut kept = 0;
        for position in 0..length {
            let token = tokens[position];
            let probability = weights[position] * inverse_total;
            if probability > 0.0 {
                tokens.as_mut_slice()[kept] = token;
                weights.as_mut_slice()[kept] = probability;
                ranks.as_mut_slice()[kept] = kept;
                kept += 1;
            } else {
                logits[token] = f32::NEG_INFINITY;
            }
        }
        if kept == 0 {
            return Ok(());
        }
        let ranks = &mut ranks.as_mut_slice()[..kept];
        let tokens = &tokens.as_slice()[..kept];
        let keep = top_p_keep_count(
            ranks,
            &weights.as_slice()[..kept],
            Some(tokens),
            self.top_p.max(0.0),
        );
        for &position in ranks.iter().skip(keep) {
            logits[tokens[position]] = f32::NEG_INFINITY;
        }

        Ok(())
    }

    fn name(&self) -> &str {
        "top_k_top_p"
    }
}

pub struct TopPProcessor {
    pub top_p: f32,
}

impl LogitProcessor for TopPProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.top_p.is_finite() || self.top_p >= 1.0 || logits_len == 0 {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        ProcessorWorkspace::allocate(
            scope,
            &[(logits_len, ProcessorAllocationRole::Scratch)],
            &[logits_len],
            &[],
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
        let compact = self.top_p < 1.0
            && logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .is_finite();
        self.process(logits, context, _workspace)?;
        if compact {
            candidates.retain(|id| logits[id].is_finite());
        }
        Ok(())
    }

    fn preserves_argmax(&self) -> bool {
        true
    }

    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        self.process(logits, context, _workspace)?;
        let live = logits.iter().filter(|value| value.is_finite()).count();
        Ok(if self.top_p < 1.0 {
            if live > 0 { live.min(count) } else { count }
        } else {
            count
        })
    }

    fn device_sampling_transform(&self) -> Option<DeviceSamplingTransform> {
        Some(DeviceSamplingTransform::TopP(self.top_p))
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.top_p.is_finite() || self.top_p >= 1.0 || logits.is_empty() {
            return Ok(());
        }

        apply_top_p(
            logits,
            self.top_p,
            _workspace.take_floats(0)?,
            _workspace.take_indices(0)?,
        )
    }

    fn name(&self) -> &str {
        "top_p"
    }
}

pub struct MinPProcessor {
    pub min_p: f32,
}

impl LogitProcessor for MinPProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.min_p.is_finite() || self.min_p <= 0.0 || logits_len == 0 {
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

    fn process_with_candidates(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        candidates: &mut SamplingCandidates,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let compact = self.min_p > 0.0
            && logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .is_finite();
        self.process(logits, context, _workspace)?;
        if compact {
            candidates.retain(|id| logits[id].is_finite());
        }
        Ok(())
    }

    fn preserves_argmax(&self) -> bool {
        true
    }

    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        self.process(logits, context, _workspace)?;
        let live = logits.iter().filter(|value| value.is_finite()).count();
        Ok(if self.min_p > 0.0 {
            if live > 0 { live.min(count) } else { count }
        } else {
            count
        })
    }

    fn device_sampling_transform(&self) -> Option<DeviceSamplingTransform> {
        Some(DeviceSamplingTransform::MinP(self.min_p))
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.min_p.is_finite() || self.min_p <= 0.0 || logits.is_empty() {
            return Ok(());
        }

        let Some(probabilities) = softmax_probabilities(logits, _workspace.take_floats(0)?) else {
            return Ok(());
        };

        let top_prob = probabilities.iter().copied().fold(0.0, f32::max);
        let threshold = self.min_p.min(1.0) * top_prob;
        for (logit, prob) in logits.iter_mut().zip(probabilities.iter().copied()) {
            if !prob.is_finite() || prob < threshold {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "min_p"
    }
}

/// Top-A sampling keeps tokens with `p >= top_a * p_max^2`.
pub struct TopAProcessor {
    pub top_a: f32,
}

impl LogitProcessor for TopAProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.top_a.is_finite() || self.top_a <= 0.0 || logits_len == 0 {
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

    fn process_with_candidates(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        candidates: &mut SamplingCandidates,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        let compact = self.top_a > 0.0
            && logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .is_finite();
        self.process(logits, context, _workspace)?;
        if compact {
            candidates.retain(|id| logits[id].is_finite());
        }
        Ok(())
    }

    fn preserves_argmax(&self) -> bool {
        true
    }

    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        self.process(logits, context, _workspace)?;
        let live = logits.iter().filter(|value| value.is_finite()).count();
        Ok(if self.top_a > 0.0 {
            if live > 0 { live.min(count) } else { count }
        } else {
            count
        })
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.top_a.is_finite() || self.top_a <= 0.0 || logits.is_empty() {
            return Ok(());
        }
        let Some(probabilities) = softmax_probabilities(logits, _workspace.take_floats(0)?) else {
            return Ok(());
        };
        let maximum_probability = probabilities.iter().copied().fold(0.0, f32::max);
        let threshold = self.top_a.min(1.0) * maximum_probability * maximum_probability;
        for (logit, probability) in logits.iter_mut().zip(probabilities.iter().copied()) {
            if probability < threshold {
                *logit = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "top_a"
    }
}

/// Locally typical sampling ordered by distance from the distribution entropy.
pub struct TypicalPProcessor {
    pub typical_p: f32,
}

impl LogitProcessor for TypicalPProcessor {
    fn prepare(
        &self,
        logits_len: usize,
        _context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorWorkspace> {
        if !self.typical_p.is_finite() || self.typical_p >= 1.0 || logits_len == 0 {
            return Ok(ProcessorWorkspace::empty(scope));
        }
        ProcessorWorkspace::allocate(
            scope,
            &[
                (logits_len, ProcessorAllocationRole::Scratch),
                (logits_len, ProcessorAllocationRole::Scratch),
            ],
            &[logits_len],
            &[],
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
        let compact = self.typical_p < 1.0
            && logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .is_finite();
        self.process(logits, context, _workspace)?;
        if compact {
            candidates.retain(|id| logits[id].is_finite());
        }
        Ok(())
    }

    fn process_with_candidate_count(
        &self,
        logits: &mut [f32],
        context: &ProcessorContext,
        count: usize,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<usize> {
        self.process(logits, context, _workspace)?;
        let live = logits.iter().filter(|value| value.is_finite()).count();
        Ok(if self.typical_p < 1.0 {
            if live > 0 { live.min(count) } else { count }
        } else {
            count
        })
    }

    fn process(
        &self,
        logits: &mut [f32],
        _context: &ProcessorContext,
        _workspace: &mut ProcessorWorkspace,
    ) -> anyhow::Result<()> {
        if !self.typical_p.is_finite() || self.typical_p >= 1.0 || logits.is_empty() {
            return Ok(());
        }
        let Some(probabilities) = softmax_probabilities(logits, _workspace.take_floats(0)?) else {
            return Ok(());
        };
        let entropy: f32 = probabilities
            .iter()
            .copied()
            .filter(|probability| *probability > 0.0)
            .map(|probability| -probability * probability.ln())
            .sum();
        let mut scores = _workspace.take_floats(1)?;
        let mut ranked = _workspace.take_indices(0)?;
        let mut length = 0;
        for (index, &probability) in probabilities
            .iter()
            .enumerate()
            .filter(|(_, probability)| **probability > 0.0)
        {
            scores.as_mut_slice()[index] = (-probability.ln() - entropy).abs();
            ranked.as_mut_slice()[length] = index;
            length += 1;
        }
        let ranked = &mut ranked.as_mut_slice()[..length];
        ranked.sort_unstable_by(|&a, &b| {
            scores[a]
                .total_cmp(&scores[b])
                .then_with(|| probabilities[b].total_cmp(&probabilities[a]))
                .then_with(|| a.cmp(&b))
        });
        let cutoff = self.typical_p.max(0.0);
        let mut cumulative = 0.0;
        let mut keep_count = 0;
        for &index in ranked.iter() {
            keep_count += 1;
            cumulative += probabilities[index];
            if cumulative >= cutoff {
                break;
            }
        }
        for &index in ranked.iter().skip(keep_count) {
            logits[index] = f32::NEG_INFINITY;
        }

        Ok(())
    }

    fn name(&self) -> &str {
        "typical_p"
    }
}
