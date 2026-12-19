//! Use measured primary work to prioritize independent prefill handoffs.
//! A proposal still has to pass normal calibration and replay.
use super::*;
use nxrt_scheduler::fleet::workload::{
    JointSearch, SlotCurve, phase_cost_ms, priced_slot_trials, weighted_mean,
};
use std::num::NonZeroU32;

fn eligible<'a>(config: &'a Config, search: &'a DriftSearch) -> impl Iterator<Item = usize> + 'a {
    search
        .eligible
        .iter()
        .copied()
        .filter(|&i| config.models[i].supports_split())
}

fn variants(
    config: &Config,
    search: &DriftSearch,
    whole: &Placement,
    index: usize,
) -> anyhow::Result<Vec<Placement>> {
    let mut split = whole.clone();
    split.whole.retain(|&i| i != index);
    split.decode_only.push(index);
    let mut plans = vec![split];
    config.expand_variants(search, &mut plans)?;
    if search.compare_packed_prefill {
        #[cfg(feature = "ane")]
        ensure!(
            !search.adaptive_prefill.contains(&index),
            "compare_packed_prefill needs a fixed split. Remove model {index} from adaptive_prefill"
        );
        ensure!(
            plans.len() <= search.max_candidates.get() / 2,
            "compare_packed_prefill exceeds max_candidates. Raise the trial budget or reduce variants"
        );
        for i in 0..plans.len() {
            let mut peer = plans[i].clone();
            peer.packed_prefill.push(index);
            plans.push(peer);
        }
    }
    Ok(plans)
}

/// Before loading weights, account for the most expensive possible shortlist.
/// Generate one owner's alternatives at a time, never their cross product.
pub(super) fn reserve(
    config: &Config,
    search: &DriftSearch,
    plans: &[Placement],
) -> anyhow::Result<usize> {
    let Some(limit) = search.split_probes else {
        return Ok(0);
    };
    ensure!(
        search.include_split && search.require_drift_decode,
        "split_probes needs include_split and require_drift_decode. Enable both with whole_reference or omit split_probes"
    );
    #[cfg(feature = "ane")]
    ensure!(
        !config
            .models
            .iter()
            .any(|m| m.guard_prompt_weights.is_some()),
        "split_probes ranks one prompt per model. Omit split_probes for weighted guard prompts"
    );
    let whole = plans
        .iter()
        .find(|p| p.whole.len() == config.models.len())
        .context(
            "split_probes requires a whole reference. Include every model in drift_search.eligible",
        )?;
    // Each full split, independent or joint, owns a bounded retry chain
    // and a separate grant budget. Neither can start the other.
    let per_split = 1usize
        .saturating_add(search.split_retries.map_or(0, NonZeroUsize::get))
        .saturating_add(search.split_pipeline_probes.map_or(0, NonZeroUsize::get));
    let mut sizes = Vec::new();
    for index in eligible(config, search) {
        let count = variants(config, search, whole, index)?.len();
        let model = &config.models[index];
        let widths =
            1usize.saturating_add(model.ane_tile_search_max.map_or(0, |_| model.tile_probes()));
        // Retries and prefix probes are siblings. Neither spawns the other.
        let trials = per_split;
        #[cfg(feature = "ane")]
        let trials = trials.saturating_add(
            config.models[index]
                .split_cut_probes
                .map_or(0, NonZeroUsize::get),
        );
        sizes.push(count.saturating_mul(widths).saturating_mul(trials));
    }
    ensure!(
        !sizes.is_empty(),
        "split_probes has no eligible handoff. Provide a fixed-attention model with positive decode_steps or omit split_probes"
    );
    let extra = joint_search(config).remaining();
    ensure!(
        search.joint_split_probes.is_none() || extra > 0,
        "joint_split_probes needs two eligible splits. Increase split_probes and provide two fixed-attention models with decode steps"
    );
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let extra = extra.saturating_mul(per_split);
    Ok(sizes
        .into_iter()
        .take(limit.get())
        .fold(extra, usize::saturating_add))
}

pub(super) fn joint_search(config: &Config) -> JointSearch {
    let Some(search) = &config.drift_search else {
        return JointSearch::new(0, 0);
    };
    let owners = search
        .split_probes
        .map_or(0, NonZeroUsize::get)
        .min(eligible(config, search).count());
    JointSearch::new(
        owners,
        search.joint_split_probes.map_or(0, NonZeroUsize::get),
    )
}

pub(super) fn combine(search: &mut JointSearch, scores: &[(Placement, Score)]) -> Vec<Placement> {
    // A retry changes the fleet-wide region limit. It cannot be transplanted
    // as an independent model option. Guards and cuts have separate searches.
    let measured = scores
        .iter()
        .filter(|(p, _)| {
            p.recovery.is_none()
                && p.pipelines.is_empty()
                && p.cuts.is_empty()
                && p.decode_guard.is_none()
        })
        .map(|(p, s)| (p.decode_only.as_slice(), s.total(), p));
    search
        .propose(measured)
        .into_iter()
        .map(|(anchor, extra)| {
            let mut next = anchor.clone();
            let i = extra.decode_only[0];
            next.whole.retain(|&j| j != i);
            next.decode_only.push(i);
            next.tile_rows.extend_from_slice(&extra.tile_rows);
            next.staged.extend_from_slice(&extra.staged);
            next.literal.extend_from_slice(&extra.literal);
            next.swiglu_only.extend_from_slice(&extra.swiglu_only);
            next.packed_prefill.extend_from_slice(&extra.packed_prefill);
            println!(
                "{}",
                json!({"joint_split_anchor":anchor,"additional_split":extra})
            );
            next
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(super) struct Recovery {
    pub(super) region_limit: NonZeroUsize,
    attempt: usize,
}

pub(super) fn retry(
    config: &Config,
    placement: &Placement,
    mismatch: Option<usize>,
    region_limit: Option<NonZeroUsize>,
) -> Option<Placement> {
    let limit = config.drift_search.as_ref()?.split_retries?;
    let previous = placement.recovery.map_or(0, |r| r.attempt);
    if previous >= limit.get()
        || !placement.pipelines.is_empty()
        || placement.decode_only.is_empty()
        || mismatch.is_some_and(|i| !placement.decode_only.contains(&i))
        || placement.whole.len() + placement.decode_only.len() != config.models.len()
        || placement.decode_guard.is_some()
        || !placement.cuts.is_empty()
        || !placement.prefill_only.is_empty()
    {
        return None;
    }
    let mut candidate = placement.clone();
    candidate.recovery = Some(Recovery {
        region_limit: region_limit?,
        attempt: previous + 1,
    });
    Some(candidate)
}

// Allocate from the *current* admission. A joint trial can change which
// banks are funded even if it uses both owners' original tile widths.
fn pipeline_trials(
    placement: &Placement,
    offers: Vec<(usize, SlotCurve)>,
    spare: usize,
    probes: NonZeroUsize,
) -> Vec<Placement> {
    let (owners, curves): (Vec<_>, Vec<_>) = offers.into_iter().unzip();
    priced_slot_trials(&curves, spare, probes)
        .into_iter()
        .map(|grants| Placement {
            pipelines: owners
                .iter()
                .zip(grants)
                .filter_map(|(&i, n)| Some((i, NonZeroUsize::new(n)?)))
                .collect(),
            ..placement.clone()
        })
        .collect()
}

#[test]
fn joint_grants_follow_local_prices_and_respect_new_admission() {
    let nz = |n| NonZeroUsize::new(n).unwrap();
    let joint = Placement {
        whole: vec![1],
        decode_only: vec![2, 0],
        ..Default::default()
    };
    let trials = |prices: &[(usize, f64)], spare| {
        let offers = prices
            .iter()
            .map(|&(i, price)| {
                (
                    i,
                    SlotCurve {
                        duration_ns: 100,
                        cost_ns: (price * 100.) as u64,
                        setup_ns: 0,
                        saved_ns: vec![10; [2, 0, 8][i]],
                    },
                )
            })
            .collect();
        pipeline_trials(&joint, offers, spare, nz(2))
    };
    let p = trials(&[(0, 1.), (2, 3.)], 4);
    assert_eq!(p.len(), 2);
    assert_eq!(p[0].pipelines, [(0, nz(1)), (2, nz(3))]);
    assert_eq!(p[1].pipelines, [(2, nz(4))]);
    assert_eq!(p[1].whole, [1]);
    assert_eq!(p[1].decode_only, [2, 0]);
    let p = trials(&[(0, 5.), (2, 1.)], 4);
    // The proportional control is already optimal, leaving a probe for
    // the most valuable owner running its extra work alone.
    assert_eq!(p[0].pipelines, [(0, nz(2)), (2, nz(2))]);
    assert_eq!(p[1].pipelines, [(0, nz(2))]);
    assert!(trials(&[(0, 1.), (2, 2.)], 0).is_empty());
    let one = trials(&[(0, 1.), (2, 9.)], 1);
    assert_eq!(one[0].pipelines, [(2, nz(1))]);
    assert_eq!(one[1].pipelines, [(0, nz(1))]);
    for trial in one {
        // Only the extra program changes hands. Both models still split.
        assert_eq!(trial.whole, joint.whole);
        assert_eq!(trial.decode_only, joint.decode_only);
    }
}

pub(super) fn tile_owner(config: &Config, placement: &Placement) -> Option<usize> {
    let &[i] = placement.decode_only.as_slice() else {
        return None;
    };
    // Weighted workloads search only the full guard. Ordinary split
    // shortlists own their own trials, even when a guard also exists.
    let guard = config.models.get(i)?.weighted_guard();
    (placement.recovery.is_none()
        && placement.pipelines.is_empty()
        && placement.decode_guard.is_some() == guard
        && placement.tile_rows.is_empty()
        && placement.cuts.is_empty())
    .then_some(i)
}

pub(super) fn tile_candidates(
    config: &Config,
    placement: &Placement,
    ready: &[Ready],
) -> anyhow::Result<Vec<Placement>> {
    let Some(i) = tile_owner(config, placement) else {
        return Ok(vec![]);
    };
    let entry = &ready[i];
    if entry.tile_offers.is_empty() {
        return Ok(vec![]);
    }
    // Reprice only this owner's graph, keeping every peer in the same
    // shared allocation problem. No admission is committed during scoring.
    let score = |regions: &[RegionEstimate]| -> anyhow::Result<_> {
        let owners = ready.iter().enumerate().map(|(j, peer)| {
            if i == j {
                regions
            } else {
                peer.offers.as_slice()
            }
        });
        Ok(residency(config, owners)?.plan)
    };
    let baseline = score(&entry.offers)?;
    let mut ranked = vec![];
    for (width, regions) in &entry.tile_offers {
        let trial = score(regions)?;
        if trial.savings_ns > baseline.savings_ns {
            ranked.push((trial.savings_ns, *width, trial.selected.len()));
        }
    }
    ranked.sort_by_key(|&(gain, width, _)| (std::cmp::Reverse(gain), width));
    let mut candidates = vec![];
    for (gain, width, funded) in ranked.into_iter().take(config.models[i].tile_probes()) {
        println!(
            "{}",
            json!({"tile_probe_model":i, "tokens":entry.tokens,
            "baseline_tile_rows":config.models[i].ane_tile_rows, "suggested_tile_rows":width,
            "baseline_fleet_regions":baseline.selected.len(),"suggested_fleet_regions":funded,
            "baseline_fleet_savings_ms":baseline.savings_ns as f64/1e6,
            "suggested_fleet_savings_ms":gain as f64/1e6})
        );
        let mut candidate = placement.clone();
        candidate.tile_rows.push((i, width));
        candidates.push(candidate);
    }
    Ok(candidates)
}

#[derive(Clone, Default)]
struct Prefills {
    duration: Vec<f64>,
    price: Vec<f64>,
}

pub(super) struct Samples<'a> {
    config: &'a Config,
    search: &'a DriftSearch,
    limit: NonZeroUsize,
    // Warm rounds per schedule, then model.
    times: Vec<Vec<Prefills>>,
}

impl<'a> Samples<'a> {
    pub(super) fn new(config: &'a Config, placement: &Placement) -> Option<Self> {
        let search = config.drift_search.as_ref()?;
        let limit = if placement.whole.len() == config.models.len() {
            search.split_probes?
        } else {
            if placement.decode_only.is_empty()
                || placement.whole.len() + placement.decode_only.len() != config.models.len()
                || placement.recovery.is_some()
                || !placement.pipelines.is_empty()
                || !placement.cuts.is_empty()
                || placement.decode_guard.is_some()
            {
                return None;
            }
            search.split_pipeline_probes?
        };
        Some(Self {
            search,
            limit,
            config,
            times: vec![vec![Prefills::default(); config.models.len()]; config.schedules().len()],
        })
    }

    pub(super) fn record(&mut self, schedule: usize, requests: &[Measure]) -> anyhow::Result<()> {
        for (i, (times, request)) in self.times[schedule].iter_mut().zip(requests).enumerate() {
            let metrics = request.prefill_latencies(&self.config.models[i]);
            let price = phase_cost_ms(request.prefill_ms, metrics.into_iter().flatten())
                .with_context(|| format!("invalid prefill price for model {i}, schedule {schedule}. Check timings and latency weights"))?;
            times.duration.push(request.prefill_ms);
            times.price.push(price);
        }
        Ok(())
    }

    pub(super) fn propose(
        mut self,
        placement: &Placement,
        ready: &[Ready],
        resident: usize,
    ) -> anyhow::Result<Vec<Placement>> {
        let config = self.config;
        let mut durations = vec![];
        let mut ranking = vec![];
        for i in eligible(config, self.search) {
            if !placement.decode_only.is_empty() && !placement.decode_only.contains(&i) {
                continue;
            }
            let mut costs = Vec::new();
            let mut raw = Vec::new();
            for (s, samples) in self.times.iter_mut().enumerate() {
                let weight = config
                    .arrival_mix()
                    .map_or(NonZeroU32::MIN, |mix| mix[s].weight);
                let times = &mut samples[i];
                ensure!(
                    !times.duration.is_empty(),
                    "missing or invalid prefill time for model {i}, schedule {s}. Rerun placement calibration"
                );
                raw.push((weight, Some(median(&mut times.duration))));
                costs.push((weight, Some(median(&mut times.price))));
            }
            durations.push((
                i,
                weighted_mean(&raw)
                    .context("invalid prefill duration. Check schedule weights and timings")?,
            ));
            ranking.push((
                i,
                weighted_mean(&costs)
                    .context("invalid prefill cost. Check schedule weights and timings")?,
            ));
        }
        if !placement.decode_only.is_empty() {
            let spare = config
                .ane_max_regions
                .map_or(0, NonZeroUsize::get)
                .saturating_sub(resident);
            let offers = ranking
                .iter()
                .zip(&durations)
                .map(|(&(i, cost), &(_, duration))| {
                    let model = &config.models[i];
                    let setup_ns = if self.search.amortize_setup {
                        (model.setup_us(config) as f64 * 1000.
                            / model.expected_requests.get() as f64) as u64
                    } else {
                        0
                    };
                    let saved_ns = ready[i]
                        .counters
                        .pipeline_savings_us()
                        .into_iter()
                        .map(|us| (us * 1000.) as u64)
                        .collect();
                    (
                        i,
                        SlotCurve {
                            duration_ns: (duration * 1e6) as u64,
                            cost_ns: (cost * 1e6) as u64,
                            setup_ns,
                            saved_ns,
                        },
                    )
                })
                .collect();
            let trials = pipeline_trials(placement, offers, spare, self.limit);
            println!(
                "{}",
                json!({"split_prefill_cost_ms":ranking, "spare_slots":spare, "pipeline_trials":trials.len(),
                       "pipeline_grants":trials.iter().map(|t| &t.pipelines).collect::<Vec<_>>()})
            );
            return Ok(trials);
        }
        durations.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranking.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut plans = vec![];
        for &(index, _) in ranking.iter().take(self.limit.get()) {
            let mut alternatives = variants(config, self.search, placement, index)?;
            let model = &config.models[index];
            if let Some(cap) = model.ane_tile_search_max
                && model.tile_probes() == 0
            {
                let rows = ready.get(index).and_then(|r| NonZeroUsize::new(r.tokens))
                    .with_context(|| format!("model {index} needs a nonempty tokenized prompt for ANE tile selection. Check the whole reference"))?;
                let width = model.profile(false).preferred_prefill_tile(rows, cap)?;
                println!(
                    "{}",
                    json!({"tile_choice_model":index, "tokens":rows,
                    "baseline_tile_rows":model.ane_tile_rows, "chosen_tile_rows":width})
                );
                for candidate in &mut alternatives {
                    candidate.tile_rows.push((index, width));
                }
            }
            plans.extend(alternatives);
        }
        println!(
            "{}",
            json!({"ranked_prefill_ms":durations,"ranked_prefill_cost_ms":ranking,"split_probes":self.limit,"split_candidates":plans.len()})
        );
        Ok(plans)
    }
}
