//! Measure every candidate over the same prompt distribution. A guard can
//! route individual lengths to its resident whole decoder without reloading.
use super::*;
use nxrt_scheduler::fleet::workload::{RouteCost, assign, weighted_mean};
use std::num::NonZeroU32;

#[derive(Clone, Copy, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct BankSearch {
    pub probes: NonZeroUsize,
    #[serde(default)]
    require_unstaged: bool,
}

impl BankSearch {
    fn accepts(self, copied_bytes: usize) -> bool {
        !self.require_unstaged || copied_bytes == 0
    }
}

/// A region is eligible for this comparison only with evidence that
/// none of its observed dispatches needed a copy.
fn direct_subset(
    banks: &[(u32, NonZeroUsize)],
    staged: impl Fn(u32) -> Option<usize>,
) -> Option<nxrt_apple_placement::fleet::Regions> {
    let direct: Vec<_> = banks
        .iter()
        .copied()
        .filter(|&(id, _)| staged(id) == Some(0))
        .collect();
    (!direct.is_empty() && direct.len() < banks.len())
        .then_some(nxrt_apple_placement::fleet::Regions(direct))
}

/// A direct prefix can still start its suffix too early for a live peer.
/// Return the least valuable projection to Host and time the whole plan again.
fn trim_direct_banks(
    banks: &[(u32, NonZeroUsize)],
    offers: &[RegionEstimate],
) -> Option<nxrt_apple_placement::fleet::Regions> {
    if banks.len() < 2 {
        return None;
    }
    let funded: std::collections::HashSet<_> = banks.iter().copied().collect();
    let drop = offers
        .iter()
        .filter(|r| funded.contains(&(r.node.0, r.weight_bytes)))
        .min_by(|a, b| {
            a.prefill_saved_us
                .total_cmp(&b.prefill_saved_us)
                .then_with(|| b.weight_bytes.cmp(&a.weight_bytes))
        })?;
    let mut keep = banks.to_vec();
    keep.retain(|&(node, _)| node != drop.node.0);
    Some(nxrt_apple_placement::fleet::Regions(keep))
}

struct Sample {
    weight: NonZeroU32,
    reference: Vec<Vec<u32>>,
    whole_ms: Option<f64>,
}

#[derive(Clone)]
struct Trial {
    // All offers in dependency order, before the residency budget is applied.
    layout: Vec<(u32, NonZeroUsize)>,
    placement: Placement,
    regions: Vec<(u32, NonZeroUsize)>,
    costs: Vec<(NonZeroUsize, Option<f64>)>,
    setup: SetupCharge,
}

pub(super) struct Mix {
    direct: Vec<(bool, Placement)>,
    direct_limit: Option<NonZeroUsize>,
    issued: usize,
    whole_setup_ms: f64,
    trials: Vec<Trial>,
    model: usize,
    samples: Vec<Sample>,
}

impl Mix {
    pub(super) fn new(config: &Config) -> Option<Self> {
        let search = config.drift_search.as_ref()?;
        let model = search.decode_guard?;
        let weights = config.models.get(model)?.guard_prompt_weights.as_ref()?;
        Some(Self {
            whole_setup_ms: 0.,
            direct: vec![],
            issued: 0,
            direct_limit: search.guard_banks.map(|s| s.probes),
            trials: vec![],
            model,
            samples: weights
                .iter()
                .map(|&weight| Sample {
                    weight,
                    reference: vec![],
                    whole_ms: None,
                })
                .collect(),
        })
    }

    // Retry the deepest misses first, then the shallowest feasible cuts.
    // Both can sit near the point at which a peer finishes decoding.
    pub(super) fn direct_probes(&mut self) -> impl Iterator<Item = Placement> {
        let start = self.issued;
        if let Some(limit) = self.direct_limit {
            self.direct[start..].sort_by_key(|(passed, placement)| {
                let cut = placement.cut(self.model).map_or(0, NonZeroUsize::get);
                (*passed, if *passed { cut } else { usize::MAX - cut })
            });
            self.direct.truncate(limit.get());
            self.issued = self.direct.len();
            // Leave the remaining budget available for feedback from this batch.
            if start == self.issued || self.issued == limit.get() {
                self.direct_limit = None;
            }
        }
        self.direct[start..self.issued]
            .iter()
            .map(|(_, p)| p.clone())
    }

    pub(super) fn needs_alternate(&self) -> bool {
        self.samples.iter().any(|s| s.whole_ms.is_none())
    }

    // A shorter graph can afford banks the deeper graph omitted. Use the
    // standalone timings only to choose one probe. Its new measurements
    // must qualify independently before entering the ranked combinations.
    pub(super) fn shared_probe(&self, scores: &[(Placement, Score)]) -> Option<Placement> {
        let mut best = scores
            .iter()
            .map(|(_, s)| s.total())
            .fold(f64::INFINITY, f64::min);
        // A compatible combination already costs no additional search slot.
        for owner in &self.trials {
            if let Some((_, work, setup)) = self.combine(owner, &self.trials) {
                best = best.min(work + setup);
            }
        }
        let mut probe = None;
        for owner in &self.trials {
            let mut selected = owner.regions.iter().peekable();
            let mask: Vec<_> = owner
                .layout
                .iter()
                .map(|bank| selected.next_if_eq(&bank).is_some())
                .collect();
            for local in &self.trials {
                if local.placement.cut(self.model) >= owner.placement.cut(self.model)
                    || local.layout.len() > owner.layout.len()
                    || !local
                        .layout
                        .iter()
                        .zip(&owner.layout)
                        .all(|(a, b)| a.1 == b.1)
                {
                    continue;
                }
                let mut projected = local.clone();
                projected.regions = local
                    .layout
                    .iter()
                    .zip(&mask)
                    .filter_map(|(&bank, &keep)| keep.then_some(bank))
                    .collect();
                if projected.regions == local.regions || projected.regions.is_empty() {
                    continue;
                }
                if let Some((_, work, setup)) =
                    self.combine(owner, std::slice::from_ref(&projected))
                    && work + setup < best
                {
                    projected.placement.prefix_banks =
                        Some(nxrt_apple_placement::fleet::Regions(projected.regions));
                    if !self.direct.iter().any(|(_, p)| p == &projected.placement) {
                        best = work + setup;
                        probe = Some(projected.placement);
                    }
                }
            }
        }
        probe
    }

    // Evaluate each measured owner without opening more sessions. Only one
    // proposed combination consumes a replay slot, regardless of its depth count.
    pub(super) fn combined(&self, config: &Config) -> Option<(Placement, Score)> {
        self.trials
            .iter()
            .filter_map(|owner| {
                let (placement, workload_ms, setup_ms) = self.combine(owner, &self.trials)?;
                Some((
                    placement,
                    Score {
                        schedules: config.schedules(),
                        workload_ms,
                        setup_ms,
                    },
                ))
            })
            .min_by(|a, b| a.1.total().total_cmp(&b.1.total()))
    }

    fn combine(&self, owner: &Trial, others: &[Trial]) -> Option<(Placement, f64, f64)> {
        use nxrt_apple_placement::fleet::{GuardPrefix, Regions};
        let depth = owner.placement.cut(self.model)?;
        let pool = nxrt_ep_ane::prefill::ProgramPool::default();
        let mut trials = vec![owner];
        for other in others {
            let Some(cut) = other.placement.cut(self.model) else {
                continue;
            };
            if cut >= depth
                || trials
                    .iter()
                    .any(|t| t.placement.cut(self.model) == Some(cut))
            {
                continue;
            }
            let mut comparable = other.placement.clone();
            comparable
                .prefix_banks
                .clone_from(&owner.placement.prefix_banks);
            for (model, value) in &mut comparable.cuts {
                if *model == self.model {
                    *value = depth;
                }
            }
            if comparable == owner.placement
                && other
                    .costs
                    .iter()
                    .map(|c| c.0)
                    .eq(owner.costs.iter().map(|c| c.0))
                && pool.prefix_view(&owner.regions, &other.regions).is_ok()
            {
                trials.push(other);
            }
        }
        if trials.len() < 2 {
            return None;
        }
        let fallback = self
            .samples
            .iter()
            .map(|s| (s.weight, s.whole_ms))
            .collect::<Vec<_>>();
        let costs = trials
            .iter()
            .enumerate()
            .map(|(i, trial)| RouteCost {
                cases_ms: trial.costs.iter().map(|c| c.1).collect(),
                // All combinations use this primary. The owner pays the
                // bank floor once. Each shorter route pays its own excess.
                setup_ms: if i == 0 { 0. } else { trial.setup.prefix_ms },
            })
            .collect::<Vec<_>>();
        let decision = assign(&fallback, &costs)?;
        let mut placement = owner.placement.clone();
        let mut groups = vec![vec![]; trials.len()];
        for (&(rows, _), choice) in owner.costs.iter().zip(decision.routes) {
            if let Some(i) = choice {
                groups[i].push(rows);
                placement.guarded_rows.push(rows);
            }
        }
        if groups[0].is_empty() {
            return None;
        }
        let mut prefixes = vec![];
        for (trial, mut rows) in trials.into_iter().zip(groups).skip(1) {
            if rows.is_empty() {
                continue;
            }
            rows.sort_unstable();
            prefixes.push(GuardPrefix {
                cut: trial.placement.cut(self.model)?,
                rows,
                regions: Regions(trial.regions.clone()),
            });
        }
        if prefixes.is_empty() {
            return None;
        }
        placement.guarded_rows.sort_unstable();
        placement.combination = Some(Combo {
            owner: owner.regions.clone(),
            prefixes,
        });
        Some((
            placement,
            decision.workload_ms,
            owner.setup.total_ms + decision.setup_ms,
        ))
    }

    // Only the full guard owns a second-stage pool. Prefix cuts and tile
    // probes are siblings. Each proposal must pass measured replay.
    pub(super) fn pipeline_trials(
        &self,
        config: &Config,
        placement: &Placement,
        assigned: &Assigned,
        ready: &[Ready],
    ) -> Vec<Placement> {
        use nxrt_scheduler::fleet::workload::{SlotDemand, slot_trials};
        let Some(probes) = config
            .drift_search
            .as_ref()
            .and_then(|s| s.split_pipeline_probes)
        else {
            return vec![];
        };
        if placement.decode_guard != Some(self.model)
            || !placement.cuts.is_empty()
            || !placement.pipelines.is_empty()
        {
            return vec![];
        }
        let spare = config
            .ane_max_regions
            .map_or(0, NonZeroUsize::get)
            .saturating_sub(assigned.iter().map(Vec::len).sum());
        let savings = ready[self.model].counters.pipeline_savings_us();
        let owner = SlotDemand {
            capacity: savings.len(),
            weight: NonZeroU64::MIN,
        };
        let trials = slot_trials(&[owner], spare, probes)
            .filter_map(|grant| {
                Some(Placement {
                    pipelines: vec![(self.model, NonZeroUsize::new(grant[0])?)],
                    ..placement.clone()
                })
            })
            .collect::<Vec<_>>();
        println!(
            "{}",
            json!({"weighted_pipeline_model":self.model,"spare_slots":spare,"pipeline_savings_us":savings,"pipeline_trials":trials.len()})
        );
        trials
    }

    pub(super) fn evaluate(
        &mut self,
        config: &Config,
        placement: &Placement,
        workers: &[Worker],
        assigned: &Assigned,
        ready: &[Ready],
        reopen: Option<&Score>,
    ) -> anyhow::Result<(Option<Score>, Vec<NonZeroUsize>)> {
        let validating = reopen.is_some();
        let entry = &ready[self.model];
        let guard = placement.decode_guard == Some(self.model);
        let baseline = placement.whole.len() == config.models.len();
        let margin = config
            .drift_search
            .as_ref()
            .and_then(|s| s.min_pipeline_gain_percent)
            .unwrap_or(3.);
        if let Some(combo) = &placement.combination {
            ensure!(
                assigned[self.model] == combo.owner,
                NoPlacement("reopened guard funding changed")
            );
        }
        if validating && let Some(banks) = &placement.prefix_banks {
            ensure!(
                assigned[self.model] == banks.0,
                NoPlacement("restricted prefix funding changed during replay")
            );
        }
        let track = !validating
            && guard
            && placement.cut(self.model).is_some()
            && self.direct_limit.is_some();
        let policy = config.drift_search.as_ref().and_then(|s| s.guard_banks);
        let banks = &assigned[self.model];
        if track {
            entry
                .counters
                .track_staging(banks.iter().map(|r| nxrt_ir::NodeId(r.0)))?;
        }
        let mut peer_miss = false;
        let mut eligible = vec![];
        let mut approved = vec![];
        let mut costs = Vec::with_capacity(self.samples.len());
        let mut setup = SetupCharge::default();
        let mut primary_costs = vec![];
        ensure!(
            entry.extra_rows.len() + 1 == self.samples.len(),
            "model {} has {} extra lengths for {} weighted prompts. Recheck guard_prompts and weights",
            self.model,
            entry.extra_rows.len(),
            self.samples.len()
        );
        let base = NonZeroUsize::new(entry.tokens)
            .context("empty weighted prompt. Supply multiple tokens")?;
        for (index, (sample, rows)) in self
            .samples
            .iter_mut()
            .zip(std::iter::once(base).chain(entry.extra_rows.iter().copied()))
            .enumerate()
        {
            let force_whole = guard && validating && !placement.guarded_rows.contains(&rows);
            let case = PromptCase {
                extra: index.checked_sub(1),
                force_whole,
            };
            let branch = placement.combination.as_ref().and_then(|c| {
                c.prefixes
                    .iter()
                    .find(|b| b.rows.binary_search(&rows).is_ok())
            });
            let counters = if let Some(branch) = branch {
                &entry
                    .branches
                    .get(&branch.cut)
                    .context("missing guard counters. Reopen all calibrated prefixes")?
                    .1
            } else {
                &entry.counters
            };
            let calls = counters.snapshot().1;
            let before = counters.staged_bytes();
            println!(
                "{}",
                json!({"weighted_prompt":index, "rows":rows, "weight":sample.weight, "validation":validating, "force_whole":force_whole})
            );
            if validating && guard && !force_whole {
                let pair = guard_prompts::compare(
                    config,
                    workers,
                    counters,
                    case.extra,
                    &mut sample.reference,
                )?;
                ensure!(
                    policy.is_none_or(|s| s.accepts(counters.staged_bytes() - before)),
                    NoPlacement(
                        "reopened guard copied data despite require_unstaged. Recalibrate the selected prefix banks"
                    )
                );
                primary_costs.push((sample.weight, pair.whole));
                // Keep a losing length on its measured resident primary. A
                // missing cost on both paths still invalidates the whole mix.
                if pair.guard.is_some() {
                    approved.push(rows);
                }
                costs.push((sample.weight, pair.guard.or(pair.whole)));
                continue;
            }
            let result = measure(
                config,
                workers,
                assigned,
                &mut sample.reference,
                case,
                SetupBasis::for_placement(placement, self.whole_setup_ms),
                if guard
                    && !validating
                    && config
                        .drift_search
                        .as_ref()
                        .is_some_and(|s| s.prune_calibration)
                {
                    Calibration::Guard {
                        ceiling: sample.whole_ms.map(|ms| pipeline_ceiling(ms, margin)),
                    }
                } else {
                    Calibration::Full
                },
            );
            let Measurement {
                score,
                charge,
                missed_decode,
            } = match result {
                Err(e)
                    if guard
                        && !validating
                        && e.is::<PredictionMismatch>()
                        && !(index == 0
                            && config
                                .drift_search
                                .as_ref()
                                .is_some_and(|s| s.amortize_setup)) =>
                {
                    println!(
                        "{}",
                        json!({"rows":rows, "rejected":"prediction_mismatch", "reason":e.to_string()})
                    );
                    Measurement::default()
                }
                other => other?,
            };
            // The whole reference is always first. Retain every token sequence
            // even if one of its latency limits rules out that route.
            let measured = score.as_ref().map(|s| s.workload_ms);
            if baseline && !validating {
                sample.whole_ms = measured;
            }
            if index == 0 {
                setup = charge;
            }
            let mut selected = measured;
            if force_whole {
                ensure!(
                    counters.snapshot().1 == calls,
                    "model {} dispatched ANE for {rows} rows on a Drift-only length. Check the forced primary route",
                    self.model
                );
                primary_costs.push((sample.weight, measured));
            } else if guard {
                let ran = counters.snapshot().1 > calls;
                // Only refine a measured prefix with no valid primary fallback.
                peer_miss |= ran
                    && sample.whole_ms.is_none()
                    && missed_decode.iter().any(|&i| i != self.model);
                let staged = counters.staged_bytes() - before;
                let staging_ok = policy.is_none_or(|s| s.accepts(staged));
                let use_guard =
                    ran && staging_ok && guard_prompts::admit(sample.whole_ms, measured, margin);
                eligible.push((rows, measured.filter(|_| use_guard)));
                if use_guard {
                    approved.push(rows);
                } else {
                    selected = sample.whole_ms;
                }
                println!(
                    "{}",
                    json!({"weighted_guard_rows":rows,"whole_ms":sample.whole_ms,"guard_ms":measured,"staged_bytes":staged,
                        "staging_eligible":staging_ok,"accepted":use_guard})
                );
            }
            costs.push((sample.weight, selected));
        }
        let mut setup_ms = setup.total_ms;
        if baseline && !validating {
            self.whole_setup_ms = setup_ms;
        }
        let workload = weighted_mean(&costs);
        if let Some(chosen) = reopen.filter(|_| guard) {
            // Retain both original cold-start estimates. Either executor may
            // already be warm by the time the first guarded length is replayed.
            setup_ms = chosen.setup_ms;
            let primary = weighted_mean(&primary_costs).map(|ms| ms + self.whole_setup_ms);
            let candidate = workload.map(|ms| ms + setup_ms);
            let accepted = !approved.is_empty() && guard_prompts::admit(primary, candidate, margin);
            println!(
                "{}",
                json!({"guard_replay":self.model,"retained_rows":approved,"whole_score_ms":primary,"guard_score_ms":candidate,
                "min_gain_percent":margin,"accepted":accepted})
            );
            ensure!(
                accepted,
                NoPlacement(
                    "reopened guard missed a per-length or weighted gain or latency target"
                )
            );
        }
        if !validating
            && !approved.is_empty()
            && placement.cut(self.model).is_some()
            && config
                .drift_search
                .as_ref()
                .is_some_and(|s| s.combine_guard_cuts)
        {
            let prepared = entry
                .prefix
                .as_ref()
                .and_then(|p| p.get())
                .context("missing measured prefix graph. Reopen the guard")?;
            let mut offers = prepared.offers.iter().collect::<Vec<_>>();
            fleet_prefix::order_banks(&mut offers, &prepared.order);
            self.trials.push(Trial {
                layout: offers
                    .into_iter()
                    .map(|r| (r.node.0, r.weight_bytes))
                    .collect(),
                placement: placement.clone(),
                regions: assigned[self.model].clone(),
                costs: eligible,
                setup,
            });
        }
        approved.sort_unstable();
        let score = workload
            .filter(|_| !guard || validating || !approved.is_empty())
            .map(|workload_ms| Score {
                schedules: config.schedules(),
                workload_ms,
                setup_ms,
            });
        if track {
            let staged = |id| entry.counters.region_staged_bytes(nxrt_ir::NodeId(id));
            let measured: Vec<_> = banks.iter().map(|&(id, _)| (id, staged(id))).collect();
            let cut = placement.cut(self.model);
            println!(
                "{}",
                json!({"staged_bytes_by_region":measured,"model":self.model,"cut":cut})
            );
            let direct = direct_subset(banks, staged).or_else(|| {
                if peer_miss && measured.iter().all(|(_, bytes)| *bytes == Some(0)) {
                    trim_direct_banks(banks, &entry.offers)
                } else {
                    None
                }
            });
            if let Some(regions) = direct {
                self.direct.push((
                    score.is_some(),
                    Placement {
                        prefix_banks: Some(regions),
                        ..placement.clone()
                    },
                ));
            }
        }
        Ok((score, approved))
    }
}

#[test]
fn a_rare_length_can_veto_a_cut_but_cannot_dominate_its_score() {
    let one = NonZeroU32::MIN;
    let nine = NonZeroU32::new(9).unwrap();
    let wins = |short, long| {
        let whole = weighted_mean(&[(short, Some(100.)), (long, Some(200.))]);
        // The short prompt stays on the primary. Only the long one gains.
        let mixed = weighted_mean(&[(short, Some(100.)), (long, Some(180.))]);
        guard_prompts::admit(whole, mixed, 3.)
    };
    assert!(wins(one, nine));
    assert!(!wins(nine, one));
    assert_eq!(weighted_mean(&[(nine, Some(100.)), (one, None)]), None);
}

#[test]
fn guard_bank_constraints_are_explicit_and_bounded() -> anyhow::Result<()> {
    let open: BankSearch = serde_json::from_value(json!({"probes":1}))?;
    let strict: BankSearch = serde_json::from_value(json!({"probes":2,"require_unstaged":true}))?;
    assert!(open.accepts(4));
    assert!(strict.accepts(0));
    assert!(!strict.accepts(4));
    assert!(serde_json::from_value::<BankSearch>(json!({"probes":0})).is_err());
    assert!(serde_json::from_value::<BankSearch>(json!({"probes":1,"unstaged":true})).is_err());
    Ok(())
}

#[test]
fn direct_trials_keep_only_observed_zero_copy_regions_in_order_and_respect_the_cap() {
    let n = |v| NonZeroUsize::new(v).unwrap();
    let banks = [(9, n(8)), (5, n(4)), (2, n(6)), (3, n(8))];
    assert!(direct_subset(&banks, |_| Some(0)).is_none());
    assert!(direct_subset(&banks, |_| Some(8)).is_none());
    assert!(direct_subset(&banks, |_| None).is_none());
    let regions = direct_subset(&banks, |id| match id {
        5 => Some(4),
        2 => None,
        _ => Some(0),
    })
    .unwrap();
    assert_eq!(regions.0, [banks[0], banks[3]]);
    let mut mix = Mix {
        model: 1,
        samples: vec![],
        trials: vec![],
        whole_setup_ms: 0.,
        issued: 0,
        direct_limit: Some(n(3)),
        direct: [(true, 7), (false, 2), (true, 5), (false, 3)]
            .map(|(pass, cut)| {
                (
                    pass,
                    Placement {
                        prefix_banks: Some(regions.clone()),
                        decode_guard: Some(1),
                        ..Default::default()
                    }
                    .with_cut(1, n(cut), true),
                )
            })
            .into(),
    };
    assert_eq!(
        mix.direct_probes()
            .map(|p| p.cut(1).unwrap())
            .collect::<Vec<_>>(),
        [n(3), n(2), n(5)]
    );
    assert_eq!(mix.direct_probes().count(), 0);

    // New observations can propose another trial, but prior measurements
    // must not be scheduled again or consume a second budget.
    let mut next = mix.direct.split_off(1);
    mix.issued = 0;
    mix.direct_limit = Some(n(2));
    assert_eq!(mix.direct_probes().next().unwrap().cut(1), Some(n(3)));
    mix.direct.append(&mut next);
    assert_eq!(
        mix.direct_probes()
            .map(|p| p.cut(1).unwrap())
            .collect::<Vec<_>>(),
        [n(2)]
    );
    assert_eq!(mix.direct_probes().count(), 0);
    assert!(mix.direct_limit.is_none());
}

#[test]
fn retention_retry_removes_the_smallest_prefill_gain_and_keeps_bank_order() {
    let n = |v| NonZeroUsize::new(v).unwrap();
    let banks = [(9, n(8)), (5, n(4)), (2, n(6))];
    let offer = |node, bytes, gain| RegionEstimate {
        node: nxrt_ir::NodeId(node),
        weight_bytes: n(bytes),
        prefill_saved_us: gain,
        decode_saved_us: 0.,
        pipeline_saved_us: 0.,
    };
    let offers = [
        offer(1, 1, 0.), // not funded
        offer(9, 4, 0.), // different bank size
        offer(2, 6, 12.),
        offer(5, 4, 1.),
        offer(9, 8, 9.),
    ];
    let first = trim_direct_banks(&banks, &offers).unwrap();
    assert_eq!(first.0, [banks[0], banks[2]]);
    let second = trim_direct_banks(&first.0, &offers).unwrap();
    assert_eq!(second.0, [banks[2]]);
    assert!(trim_direct_banks(&second.0, &offers).is_none());
    assert!(trim_direct_banks(&banks, &offers[..2]).is_none());
}

#[test]
fn sharing_requires_a_new_measurement_when_the_short_graph_funds_extra_banks() {
    let n = |v| NonZeroUsize::new(v).unwrap();
    let mut mix = Mix {
        direct: vec![],
        issued: 0,
        direct_limit: None,
        model: 0,
        whole_setup_ms: 0.,
        trials: vec![],
        samples: (0..2)
            .map(|_| Sample {
                weight: NonZeroU32::MIN,
                reference: vec![],
                whole_ms: None,
            })
            .collect(),
    };
    let placement = |depth| {
        Placement {
            decode_guard: Some(0),
            ..Default::default()
        }
        .with_cut(0, n(depth), true)
    };
    let owner = Trial {
        placement: placement(4),
        layout: vec![(2, n(8)), (7, n(4)), (9, n(8))],
        regions: vec![(2, n(8)), (9, n(8))],
        costs: vec![(n(10), None), (n(20), Some(80.))],
        setup: SetupCharge::default(),
    };
    let short = Trial {
        placement: placement(2),
        layout: vec![(12, n(8)), (1, n(4))],
        regions: vec![(12, n(8)), (1, n(4))],
        costs: vec![(n(10), Some(40.)), (n(20), None)],
        setup: SetupCharge::default(),
    };
    mix.trials = vec![owner, short];
    let fast = Score {
        schedules: vec![],
        workload_ms: 59.,
        setup_ms: 0.,
    };
    assert!(mix.shared_probe(&[(Placement::default(), fast)]).is_none());
    mix.trials[1].layout[0].1 = n(7);
    assert!(mix.shared_probe(&[]).is_none());
    mix.trials[1].layout[0].1 = n(8);
    mix.trials[1].placement.staged.push(0);
    assert!(mix.shared_probe(&[]).is_none());
    mix.trials[1].placement.staged.clear();
    let probe = mix.shared_probe(&[]).unwrap();
    assert_eq!(probe.cut(0), Some(n(2)));
    assert_eq!(probe.prefix_banks.as_ref().unwrap().0, [(12, n(8))]);
    // Do not schedule a second calibration for the exact same bank list.
    mix.direct.push((false, probe.clone()));
    assert!(mix.shared_probe(&[]).is_none());
    mix.direct.clear();
    let combined = |m: &Mix| m.combine(&m.trials[0], &m.trials);
    assert!(combined(&mix).is_none());
    let mut retry = mix.trials[1].clone();
    retry.placement = probe;
    retry.regions.truncate(1);
    retry.costs[0].1 = None;
    mix.trials.push(retry);
    assert!(combined(&mix).is_none());
    mix.trials[2].costs[0].1 = Some(50.);
    let (result, cost, _) = combined(&mix).unwrap();
    assert_eq!(cost, 65.);
    let restricted = nxrt_apple_placement::fleet::Regions(mix.trials[0].regions.clone());
    mix.trials[0].placement.prefix_banks = Some(restricted.clone());
    let (restricted_owner, _, _) = combined(&mix).unwrap();
    assert_eq!(restricted_owner.prefix_banks, Some(restricted));
    mix.trials[0].placement.prefix_banks = None;
    // A faster compatible route removes the need for an extra probe.
    mix.trials[2].costs[0].1 = Some(35.);
    assert!(mix.shared_probe(&[]).is_none());
    assert!(result.prefix_banks.is_none());
    assert_eq!(
        result.combination.unwrap().prefixes[0].regions.0,
        [(12, n(8))]
    );
}

#[test]
fn combine_only_compatible_depths_with_distinct_winning_lengths() {
    let n = |i| NonZeroUsize::new(i).unwrap();
    let mut mix = Mix {
        direct: vec![],
        issued: 0,
        direct_limit: None,
        model: 0,
        whole_setup_ms: 0.,
        trials: vec![],
        samples: (0..3)
            .map(|_| Sample {
                weight: NonZeroU32::MIN,
                reference: vec![],
                whole_ms: Some(100.),
            })
            .collect(),
    };
    let trial = |depth, last, prices: [Option<f64>; 3]| Trial {
        placement: Placement {
            decode_guard: Some(0),
            ..Default::default()
        }
        .with_cut(0, n(depth), true),
        layout: vec![(last, n(8))],
        regions: vec![(last, n(8))],
        costs: [n(4), n(8), n(6)].into_iter().zip(prices).collect(),
        setup: SetupCharge::default(),
    };
    let deep = trial(4, 7, [Some(70.), None, None]);
    let mut shallow = trial(2, 5, [Some(80.), Some(85.), None]);
    let (p, cost, _) = mix.combine(&deep, std::slice::from_ref(&shallow)).unwrap();
    assert_eq!(cost, 85.);
    assert_eq!(p.guarded_rows, [n(4), n(8)]);
    assert_eq!(p.combination.as_ref().unwrap().prefixes[0].rows, [n(8)]);
    assert!(p.replayed_guard(vec![n(4)]).is_err());
    assert!(p.replayed_guard(vec![n(8)]).is_err());
    assert!(p.replayed_guard(vec![n(4), n(6), n(8)]).is_err());
    let mut expanded = p.clone();
    expanded.guarded_rows = vec![n(2), n(4), n(6), n(8)];
    expanded.combination.as_mut().unwrap().prefixes[0].rows = vec![n(6), n(8)];
    assert_eq!(expanded.replayed_guard(vec![n(4), n(8)]).unwrap(), p);
    let mid = trial(3, 6, [None, None, Some(55.)]);
    let (multi, workload, _) = mix
        .combine(&deep, &[mid, trial(2, 5, [None, Some(85.), None])])
        .unwrap();
    assert_eq!(workload, 70.);
    assert_eq!(multi.combination.as_ref().unwrap().prefixes.len(), 2);
    assert_eq!(multi.replayed_guard(vec![n(4), n(6), n(8)]).unwrap(), multi);
    assert!(multi.replayed_guard(vec![n(4), n(6)]).is_err());
    assert!(multi.replayed_guard(vec![n(6), n(8)]).is_err());
    // The owner's total includes the primary. The compatible prefix
    // contributes its own measured first use but no duplicate bank floor.
    shallow.setup.total_ms = 40.;
    shallow.setup.prefix_ms = 1.;
    let mut owner = trial(4, 7, [Some(70.), None, None]);
    owner.setup.total_ms = 12.;
    let (_, _, charge) = mix.combine(&owner, std::slice::from_ref(&shallow)).unwrap();
    assert_eq!(charge, 13.);
    shallow.setup.prefix_ms = 6.;
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());
    shallow.setup = SetupCharge::default();
    shallow.placement.staged.push(0);
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());
    shallow.placement.staged.clear();
    shallow.regions[0].1 = n(9);
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());
    shallow.regions[0].1 = n(8);
    mix.samples[2].whole_ms = None;
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());

    // The deepest trial has different execution settings. It must not
    // prevent compatible shallower owners from competing.
    mix.samples[2].whole_ms = Some(100.);
    let mut isolated = trial(8, 9, [None, None, Some(55.)]);
    isolated.placement.staged.push(0);
    mix.trials = vec![deep, shallow, isolated];
    let config = Config {
        cpu_cores: None,
        cpu_core_candidates: vec![],
        ane_weight_bytes: 8,
        ane_max_regions: None,
        setup_us_per_region: 0,
        runs: n(1),
        models: vec![],
        drift_search: None,
    };
    let (chosen, score) = mix.combined(&config).unwrap();
    assert_eq!(chosen, p);
    assert_eq!(score.total(), 85.);
}
