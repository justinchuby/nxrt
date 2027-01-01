use super::*;

pub(super) fn softmax_probabilities(
    logits: &[f32],
    mut weights: ProcessorArray<f32>,
) -> Option<ProcessorArray<f32>> {
    let maximum_logit = logits
        .iter()
        .copied()
        .filter(|value| !value.is_nan())
        .fold(f32::NEG_INFINITY, f32::max);
    if !maximum_logit.is_finite() {
        return None;
    }
    for (weight, &logit) in weights.as_mut_slice().iter_mut().zip(logits) {
        *weight = if logit.is_nan() {
            0.0
        } else {
            (logit - maximum_logit).exp()
        };
    }
    let total: f32 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    for weight in weights.as_mut_slice() {
        *weight /= total;
    }
    Some(weights)
}

/// Surviving `(index, probability)` pairs together with the indices whose
/// probability is forced to zero. Named to keep the sampler helpers readable
/// and satisfy `clippy::type_complexity`.
pub(super) fn nonzero_softmax_probabilities(
    logits: &[f32],
    weights: &mut [f32],
    indices: &mut [usize],
) -> Option<usize> {
    let mut maximum_logit = f32::NEG_INFINITY;
    for &logit in logits {
        if !logit.is_nan() && logit != f32::NEG_INFINITY && logit > maximum_logit {
            maximum_logit = logit;
        }
    }
    if !maximum_logit.is_finite() {
        return None;
    }
    weights.fill(0.0);
    let mut length = 0;
    let mut total = 0.0_f32;
    for (index, &logit) in logits.iter().enumerate() {
        if logit.is_nan() || logit == f32::NEG_INFINITY {
            continue;
        }
        let weight = (logit - maximum_logit).exp();
        total += weight;
        if weight > 0.0 {
            weights[index] = weight;
            indices[length] = index;
            length += 1;
        }
    }
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let inverse_total = 1.0_f32 / total;
    for &index in &indices[..length] {
        weights[index] *= inverse_total;
    }
    Some(length)
}

pub(super) fn apply_top_p(
    logits: &mut [f32],
    top_p: f32,
    mut weights: ProcessorArray<f32>,
    mut indices: ProcessorArray<usize>,
) -> anyhow::Result<()> {
    let Some(length) =
        nonzero_softmax_probabilities(logits, weights.as_mut_slice(), indices.as_mut_slice())
    else {
        return Ok(());
    };
    if length == 0 {
        return Ok(());
    }
    let indices = &mut indices.as_mut_slice()[..length];
    let keep = top_p_keep_count(indices, weights.as_slice(), None, top_p.max(0.0));
    for (index, logit) in logits.iter_mut().enumerate() {
        if logit.is_nan() || (weights[index] == 0.0 && *logit != f32::NEG_INFINITY) {
            *logit = f32::NEG_INFINITY;
        }
    }
    for &index in indices.iter().skip(keep) {
        logits[index] = f32::NEG_INFINITY;
    }
    Ok(())
}

/// Exactly-k boundary. Equal logits consume the quota in ascending token order.
pub(super) struct TopKBoundary {
    pub(super) threshold: f32,
    pub(super) remaining_ties: usize,
}

impl TopKBoundary {
    pub(super) fn keeps(&mut self, value: f32) -> bool {
        if value > self.threshold {
            true
        } else if value == self.threshold && self.remaining_ties > 0 {
            self.remaining_ties -= 1;
            true
        } else {
            false
        }
    }
}

pub(super) fn top_k_boundary(
    logits: &[f32],
    top_k: usize,
    workspace: &mut ProcessorWorkspace,
) -> anyhow::Result<Option<TopKBoundary>> {
    if top_k == 0 || top_k >= logits.len() {
        return Ok(None);
    }
    if top_k <= 256 {
        return Ok(top_k_boundary_bounded_heap(logits, top_k));
    }
    let mut candidates = workspace.take_floats(0)?;
    let mut length = 0;
    for &value in logits.iter().filter(|value| !value.is_nan()) {
        candidates.as_mut_slice()[length] = value;
        length += 1;
    }
    if length == 0 {
        return Ok(None);
    }
    let candidates = &mut candidates.as_mut_slice()[..length];
    let rank = top_k.saturating_sub(1).min(length - 1);
    let (above, threshold, _) = candidates.select_nth_unstable_by(rank, |left, right| {
        right.partial_cmp(left).unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(Some(TopKBoundary {
        threshold: *threshold,
        remaining_ties: rank + 1 - above.iter().filter(|&&value| value > *threshold).count(),
    }))
}

pub(super) fn top_k_boundary_bounded_heap(logits: &[f32], top_k: usize) -> Option<TopKBoundary> {
    // The existing <=256 algorithm boundary permits a fixed stack min-heap;
    // no vocabulary-sized or hidden BinaryHeap allocation is required.
    let mut heap = [0.0_f32; 256];
    let mut length = 0;
    for value in logits.iter().copied().filter(|value| !value.is_nan()) {
        if length < top_k {
            let mut at = length;
            length += 1;
            heap[at] = value;
            while at > 0 {
                let parent = (at - 1) / 2;
                if heap[parent] <= heap[at] {
                    break;
                }
                heap.swap(parent, at);
                at = parent;
            }
        } else if value > heap[0] {
            heap[0] = value;
            let mut at = 0;
            loop {
                let left = at * 2 + 1;
                if left >= length {
                    break;
                }
                let right = left + 1;
                let child = if right < length && heap[right] < heap[left] {
                    right
                } else {
                    left
                };
                if heap[at] <= heap[child] {
                    break;
                }
                heap.swap(at, child);
                at = child;
            }
        }
    }
    if length == 0 {
        return None;
    }
    let threshold = heap[0];
    Some(TopKBoundary {
        threshold,
        remaining_ties: heap[..length]
            .iter()
            .filter(|&&value| value == threshold)
            .count(),
    })
}

pub(super) fn compare_probability_indices(
    a: usize,
    b: usize,
    probabilities: &[f32],
    identities: Option<&[usize]>,
) -> std::cmp::Ordering {
    probabilities[b].total_cmp(&probabilities[a]).then_with(|| {
        identities
            .map_or(a, |ids| ids[a])
            .cmp(&identities.map_or(b, |ids| ids[b]))
    })
}

pub(super) fn sorted_top_p_keep_count(
    indices: &mut [usize],
    probabilities: &[f32],
    identities: Option<&[usize]>,
    cutoff: f64,
) -> usize {
    indices.sort_unstable_by(|&a, &b| compare_probability_indices(a, b, probabilities, identities));
    let mut cumulative = 0.0_f64;
    for (offset, &index) in indices.iter().enumerate() {
        cumulative += f64::from(probabilities[index]);
        if cumulative >= cutoff {
            return offset + 1;
        }
    }
    indices.len()
}

pub(super) fn top_p_keep_count(
    indices: &mut [usize],
    probabilities: &[f32],
    identities: Option<&[usize]>,
    cutoff: f32,
) -> usize {
    if indices.is_empty() {
        return 0;
    }
    if cutoff <= 0.0 {
        indices.select_nth_unstable_by(0, |&a, &b| {
            compare_probability_indices(a, b, probabilities, identities)
        });
        return 1;
    }
    let cutoff = f64::from(cutoff);
    if indices.len() <= 64 {
        return sorted_top_p_keep_count(indices, probabilities, identities, cutoff);
    }
    partition_top_p_keep_count(indices, probabilities, identities, cutoff)
}

pub(super) fn partition_top_p_keep_count(
    indices: &mut [usize],
    probabilities: &[f32],
    identities: Option<&[usize]>,
    cutoff: f64,
) -> usize {
    if indices.len() <= 64 {
        return sorted_top_p_keep_count(indices, probabilities, identities, cutoff);
    }
    let prefix_len = indices.len() / 2;
    indices.select_nth_unstable_by(prefix_len - 1, |&a, &b| {
        compare_probability_indices(a, b, probabilities, identities)
    });
    let prefix_mass: f64 = indices[..prefix_len]
        .iter()
        .map(|&index| f64::from(probabilities[index]))
        .sum();
    if prefix_mass >= cutoff {
        partition_top_p_keep_count(
            &mut indices[..prefix_len],
            probabilities,
            identities,
            cutoff,
        )
    } else {
        prefix_len
            + partition_top_p_keep_count(
                &mut indices[prefix_len..],
                probabilities,
                identities,
                cutoff - prefix_mass,
            )
    }
}

pub(super) struct RankedProbabilities<'a> {
    pub(super) probabilities: &'a [f32],
    pub(super) indices: ProcessorArray<usize>,
    pub(super) length: usize,
}

impl RankedProbabilities<'_> {
    pub(super) fn len(&self) -> usize {
        self.length
    }
    pub(super) fn get(&self, index: usize) -> Option<(usize, f32)> {
        self.indices
            .as_slice()
            .get(index)
            .filter(|_| index < self.length)
            .map(|&id| (id, self.probabilities[id]))
    }
    pub(super) fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (usize, f32)> + DoubleEndedIterator + '_ {
        self.indices.as_slice()[..self.length]
            .iter()
            .map(|&id| (id, self.probabilities[id]))
    }
}

pub(super) fn ranked_probabilities(
    probabilities: &[f32],
    mut indices: ProcessorArray<usize>,
) -> RankedProbabilities<'_> {
    for (index, target) in indices.as_mut_slice().iter_mut().enumerate() {
        *target = index;
    }
    indices.as_mut_slice().sort_unstable_by(|&a, &b| {
        probabilities[b]
            .total_cmp(&probabilities[a])
            .then_with(|| a.cmp(&b))
    });
    RankedProbabilities {
        probabilities,
        indices,
        length: probabilities.len(),
    }
}
