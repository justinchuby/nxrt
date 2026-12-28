//! Rank independently movable source regions. Discovery applies provider
//! policy before scoring. A compiled claim never enters budget reassignment.
use super::*;
use nxrt_ep_api::source_region::{
    NativeLeafDecline, NativeLeafNodePolicy, independent_source_regions,
};

#[derive(Clone, Copy)]
pub(super) struct RankedCandidate {
    pub(super) ep: EpId,
    pub(super) compute_cost: Option<Cost>,
    pub(super) regime: RooflineRegime,
    // None when the candidate would mix a structural priority with a
    // calibrated duration. Such a move remains possible as a last resort.
    score: Option<f64>,
}

pub(super) struct NodeDecision {
    pub(super) selected: RankedCandidate,
    pinned: bool,
    pub(super) rationale: PlacementRationale,
    ranked_alternatives: Vec<RankedCandidate>,
}

impl NodeDecision {
    fn for_owner(&self, ep: EpId) -> Option<RankedCandidate> {
        if self.selected.ep == ep {
            Some(self.selected)
        } else {
            // Pinned decisions have no alternatives.
            self.ranked_alternatives
                .iter()
                .find(|alt| alt.ep == ep)
                .copied()
        }
    }
}

pub(super) struct IndependentSelection {
    pub(super) plan: HeterogeneousPlan,
    pub(super) cost: LoweredCoverCost,
    pub(super) decisions: HashMap<NodeId, NodeDecision>,
    pub(super) by_cost: bool,
}

pub(super) struct RankingInputs<'a> {
    pub(super) graph: &'a Graph,
    pub(super) analyses: &'a HashMap<NodeId, NodeWorkloadAnalysis>,
    pub(super) excluded: &'a BTreeSet<EpId>,
    pub(super) pins: HashMap<NodeId, (EpId, String)>,
    pub(super) effective_budgets: &'a HashMap<EpId, Option<u64>>,
    pub(super) init_byte_sizes: &'a HashMap<ValueId, u64>,
    pub(super) shared_weights: &'a HashMap<ValueId, (WeightId, u64)>,
    pub(super) held: &'a PlacementPins,
}

/// Inbound values already placed on a destination are shared by all
/// later consumers there. Candidate probes cannot commit a realization.
/// The final region plan recomputes physical copies after budget spills.
#[derive(Default)]
struct SelectedInputs<'a> {
    producers: HashMap<ValueId, &'a EpCandidate>,
    realized: HashSet<(ValueId, EpId)>,
    sharing: crate::hetero::HostBoundaryProofs,
}

impl<'a> SelectedInputs<'a> {
    fn select(
        &mut self,
        inputs: &[(ValueId, &EpCandidate)],
        node: &nxrt_ir::Node,
        owner: &'a EpCandidate,
    ) {
        self.realized.extend(
            inputs
                .iter()
                .filter(|(_, producer)| producer.ep != owner.ep)
                .map(|(value, _)| (*value, owner.ep)),
        );
        self.producers
            .extend(node.output_values().map(|value| (value, owner)));
    }

    fn inbound_cost(
        &mut self,
        planner: &PlacementPlanner,
        graph: &Graph,
        inputs: &[(ValueId, &EpCandidate)],
        candidate: &EpCandidate,
    ) -> Option<Cost> {
        let mut total = Cost::zero();
        for &(value, producer) in inputs {
            let Some(transfer) = Transfer::crossing(
                value,
                (producer.ep, producer.provider.device_id()),
                (candidate.ep, candidate.provider.device_id()),
            ) else {
                continue;
            };
            if self.realized.contains(&transfer.realization())
                || self.sharing.borrows(&transfer, || {
                    Some((&producer.provider, &candidate.provider))
                })
            {
                continue;
            }
            total = total.checked_add(planner.estimate_boundary_copy(
                graph.value(value),
                &transfer,
                false,
            )?)?;
        }
        Some(total)
    }
}

/// Only independent offers can be reassigned during budget enforcement.
/// Each row is consumed before the next source region is queried.
pub(super) struct RegionCandidates<'a> {
    node: &'a nxrt_ir::Node,
    eligible: Vec<(&'a EpCandidate, usize)>,
    rejections: Vec<(EpId, String)>,
}

impl PlacementPlanner {
    pub(super) fn independent_candidates<'a>(
        &'a self,
        planned_graph: &'a Graph,
        topo_order: &[NodeId],
        hard: &HardPlacementConstraints<'_>,
        analyses: &HashMap<NodeId, NodeWorkloadAnalysis>,
    ) -> impl Iterator<Item = Result<RegionCandidates<'a>>> {
        let providers = self.candidates.iter().map(|cand| cand.provider.as_ref());
        let regions = independent_source_regions(
            planned_graph,
            topo_order.iter().copied(),
            providers,
            move |node, index| {
                let ep = self.candidates[index].ep;
                if !hard.allows_provider(ep) {
                    return NativeLeafNodePolicy::Excluded(match hard.exclusive {
                        Some(req) if req != ep => {
                            format!("excluded by require_exclusive(EpId({}))", req.0).into()
                        }
                        _ => "excluded by PlacementControl".into(),
                    });
                }
                crate::hetero::standalone_policy(node, self.candidates.len() == 1)
            },
        );
        regions.map(move |row| {
            let (node, offers) = row?;
            let nid = node.id();
            let analysis = &analyses[&nid];

            let mut eligible = Vec::new();
            let mut rejections = Vec::new();
            for (cand_idx, offer) in offers.enumerate() {
                let cand = &self.candidates[cand_idx];
                #[cfg(test)]
                if match &offer {
                    Ok(region) => !region.executor_owned(),
                    Err(reason) => matches!(reason, NativeLeafDecline::Provider(_)),
                } {
                    SCORED_SOURCE_LEAF_PROBES.set(SCORED_SOURCE_LEAF_PROBES.get() + 1);
                }
                match offer {
                    Err(decline) => {
                        let separator =
                            if matches!(decline, NativeLeafDecline::ClosedSourceRequired) {
                                " "
                            } else {
                                ": "
                            };
                        rejections.push((
                            cand.ep,
                            format!(
                                "{}{separator}{}",
                                cand.provider.name(),
                                decline.into_reason()
                            ),
                        ));
                        continue;
                    }
                    Ok(region) if region.executor_owned() => {
                        eligible.push((cand, cand_idx));
                        continue;
                    }
                    Ok(_) => {}
                }
                if let Some(reason) = hardware_rejection(
                    analysis,
                    &cand.hardware_profile,
                    ShapeAdmission::SourceNodes,
                ) {
                    rejections.push((cand.ep, format!("{}: {reason}", cand.provider.name())));
                    continue;
                }
                eligible.push((cand, cand_idx));
            }

            if eligible.is_empty() {
                let opset = planned_graph.effective_opset(node).unwrap_or(u64::MAX);
                let providers_str = self
                    .candidates
                    .iter()
                    .map(|c| c.provider.name())
                    .collect::<Vec<_>>()
                    .join(", ");
                let reason = rejections
                    .iter()
                    .map(|(_, r)| r.as_str())
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(SessionError::unsupported_op(
                    node,
                    nid,
                    opset,
                    providers_str,
                    reason,
                ));
            }

            Ok(RegionCandidates {
                node,
                eligible,
                rejections,
            })
        })
    }

    fn independent_compute(
        &self,
        candidate: &EpCandidate,
        analysis: &NodeWorkloadAnalysis,
    ) -> (Option<Cost>, RooflineRegime) {
        PlacementCostModel::op_cost_detailed_with_profile(
            &analysis.structure,
            self.effective_device_profile(candidate, candidate.provider.device_id()),
            candidate.hardware_profile.effective_parallelism(),
        )
        .map_or((None, RooflineRegime::Unknown), |estimate| {
            (Some(estimate.cost), estimate.regime)
        })
    }

    pub(super) fn select_independent_cover<'a>(
        &'a self,
        providers: &[ProviderPlacement],
        regions: impl Iterator<Item = Result<RegionCandidates<'a>>>,
        topo_order: &[NodeId],
        mut inputs: RankingInputs<'_>,
    ) -> Result<IndependentSelection> {
        let mut decisions = self.rank_independent_regions(regions, topo_order, &mut inputs)?;
        let graph = inputs.graph;
        let mut plan = plan_assigned(std::borrow::Cow::Borrowed(graph), false, providers, |id| {
            decisions.get(&id).map(|dec| dec.selected.ep)
        })?;
        let price = |cover: &HeterogeneousPlan| {
            self.price_cover(graph, cover, |part| {
                let candidate = self
                    .candidates
                    .iter()
                    .find(|c| c.ep == part.ep)
                    .ok_or_else(|| {
                        SessionError::Internal(format!(
                            "unknown independent region owner EpId({})",
                            part.ep.0
                        ))
                    })?;
                let dispatch =
                    Cost::region_dispatch(self.region_dispatch_overhead(candidate, part.device));
                Ok(part.nodes.iter().try_fold(dispatch, |total, id| {
                    total.checked_add(decisions[id].for_owner(part.ep)?.compute_cost?)
                }))
            })
        };
        let mut cost = price(&plan)?;
        let mut winner = None;
        // Greedy entry pricing cannot amortize a dispatch across future
        // launches. Compare at most one complete assignment per provider,
        // using only the offers already admitted for every source node.
        if providers.len() > 1
            && self.control.effective_preferences() == (1.0, KvPlacementPreference::Auto)
            && cost.comparable_time().is_some()
        {
            for (candidate, slot) in self.candidates.iter().zip(providers) {
                let ep = candidate.ep;
                if decisions.values().all(|dec| dec.selected.ep == ep) {
                    continue;
                }
                // One dispatch is an optimistic floor. Only build the actual
                // cuts if even this floor could strictly beat the incumbent.
                let dispatch = Cost::region_dispatch(
                    self.region_dispatch_overhead(candidate, candidate.provider.device_id()),
                );
                let floor = decisions.values().try_fold(dispatch, |total, dec| {
                    total.checked_add(dec.for_owner(ep)?.compute_cost?)
                });
                if !floor.is_some_and(|estimate| {
                    !estimate.is_lower_bound
                        && cost
                            .comparable_time()
                            .is_some_and(|best| estimate.time < best)
                }) {
                    continue;
                }
                if let Some(limit) = inputs.effective_budgets.get(&ep).copied().flatten() {
                    let mut footprint = ModeledFootprint::default();
                    for id in topo_order {
                        footprint.include(&inputs.analyses[id], inputs.init_byte_sizes);
                    }
                    let credit = Self::shared_credit(
                        inputs.held,
                        ep,
                        inputs.shared_weights,
                        &footprint.initializers,
                    );
                    if footprint.total_bytes(credit) > limit {
                        continue;
                    }
                }
                let trial = plan_assigned(
                    std::borrow::Cow::Borrowed(graph),
                    false,
                    std::slice::from_ref(slot),
                    |_| Some(ep),
                )?;
                let estimate = price(&trial)?;
                if estimate.is_cheaper_than(&cost) {
                    plan = trial;
                    cost = estimate;
                    winner = Some(ep);
                }
            }
        }
        if let Some(ep) = winner {
            for dec in decisions.values_mut() {
                dec.selected = dec.for_owner(ep).expect("complete cover priced every node");
                if !dec.pinned {
                    dec.rationale = PlacementRationale::CheaperRegionCover;
                }
            }
        }
        Ok(IndependentSelection {
            plan,
            cost,
            decisions,
            by_cost: winner.is_some(),
        })
    }

    fn rank_independent_regions<'a>(
        &'a self,
        regions: impl Iterator<Item = Result<RegionCandidates<'a>>>,
        topo_order: &[NodeId],
        inputs: &mut RankingInputs<'_>,
    ) -> Result<HashMap<NodeId, NodeDecision>> {
        let RankingInputs {
            graph: planned_graph,
            analyses,
            excluded,
            ref mut pins,
            effective_budgets,
            init_byte_sizes,
            shared_weights,
            held,
        } = *inputs;

        let phase = self.control.phase;
        let phase_ov = self.control.active_override();
        let (bias, kv_pref) = self.control.effective_preferences();

        // Incremental bytes on this candidate, crediting any
        // weights already resident in `SharedWeightGroup` for `cand`'s namespace.
        let node_incremental_bytes = |cand: &EpCandidate, analysis: &NodeWorkloadAnalysis| -> u64 {
            let raw = analysis.structure.weight_bytes;
            let saved =
                Self::shared_credit(held, cand.ep, shared_weights, &analysis.initializer_values)
                    .min(raw);
            (raw - saved).saturating_add(analysis.structure.activation_bytes)
        };

        let mut decisions: HashMap<NodeId, NodeDecision> = HashMap::with_capacity(topo_order.len());
        let mut selected = SelectedInputs::default();
        let mut seen = HashSet::new();
        let mut inputs = Vec::new();
        for region in regions {
            let RegionCandidates {
                node,
                eligible,
                rejections,
            } = region?;
            let nid = node.id();
            let pinned_target = pins.remove(&nid);
            let analysis = &analyses[&nid];
            // Preserve port order for locality, but charge repeated operands once.
            inputs.clear();
            seen.clear();
            inputs.extend(node.input_values().filter_map(|value| {
                let producer = *selected.producers.get(&value)?;
                seen.insert(value).then_some((value, producer))
            }));

            // Enforce hard pin_region.
            if let Some((pin_ep, selector_desc)) = pinned_target {
                let Some((cand, _)) = eligible.iter().find(|(c, _)| c.ep == pin_ep).copied() else {
                    let why = rejections
                        .iter()
                        .find(|(ep, _)| *ep == pin_ep)
                        .map(|(_, r)| r.as_str())
                        .unwrap_or("EP is ineligible for this node");
                    return Err(SessionError::Internal(format!(
                        "cannot satisfy PlacementControl::pin_region({selector_desc}) -> EpId({}) for node '{}' ({}, node#{}): {why}; unpin this region or enable a compatible provider",
                        pin_ep.0, node.name, node.op_type, nid.0
                    )));
                };
                let (compute_cost, regime) = self.independent_compute(cand, analysis);
                let decision = NodeDecision {
                    selected: RankedCandidate {
                        ep: pin_ep,
                        score: None,
                        compute_cost,
                        regime,
                    },
                    pinned: true,
                    rationale: PlacementRationale::PinnedByCaller {
                        selector: selector_desc,
                    },
                    ranked_alternatives: Vec::new(),
                };
                selected.select(&inputs, node, cand);
                decisions.insert(nid, decision);
                continue;
            }

            // Score every eligible candidate.
            #[derive(Clone)]
            struct ScoredCandidate<'a> {
                cand: &'a EpCandidate,
                cand_idx: usize,
                unpriced_copy: bool,
                score: f64,
                compute_cost: Option<Cost>,
                regime: RooflineRegime,
                rationale: PlacementRationale,
            }
            let mut scored: Vec<ScoredCandidate<'_>> = Vec::with_capacity(eligible.len());

            // An unmeasured link or latency is not a free provider crossing.
            let mut links_known = true;
            let mut compute_known = true;
            let mut raw_evals = Vec::with_capacity(eligible.len());
            for &(cand, cand_idx) in &eligible {
                let (compute_cost, regime) = self.independent_compute(cand, analysis);
                let transfer_cost = selected
                    .inbound_cost(self, planned_graph, &inputs, cand)
                    .filter(|cost| !cost.is_lower_bound);
                // Price entry into a new region, including the graph root.
                // A local producer can extend its region. Convex cuts and
                // budget moves are priced from the final cover below.
                let work = compute_cost.and_then(|cost| {
                    if inputs.iter().any(|(_, producer)| producer.ep == cand.ep) {
                        Some(cost)
                    } else {
                        Cost::region_dispatch(
                            self.region_dispatch_overhead(cand, cand.provider.device_id()),
                        )
                        .checked_add(cost)
                    }
                });
                compute_known &= work.is_some_and(|cost| !cost.is_lower_bound);
                let increment = work.and_then(|cost| cost.checked_add(transfer_cost?));
                links_known &= increment.is_some();
                let ridge = analysis.structure.compute_dtype.and_then(|dt| {
                    let eff = self.effective_device_profile(cand, cand.provider.device_id());
                    let bw = eff
                        .memory_bandwidth
                        .at_parallelism(cand.hardware_profile.effective_parallelism())?;
                    let tp = eff.compute_throughput.get(dt)?;
                    (bw > 0.0 && tp > 0.0).then_some(tp / bw)
                });
                raw_evals.push((cand, cand_idx, compute_cost, increment, regime, ridge));
            }

            let primary_upstream_ep = inputs.first().map(|(_, producer)| producer.ep);
            // When compute is calibrated, an unmeasured crossing must not
            // displace a priced route just because its provider comes first.
            // Explicit KV policy still decides attention placement.
            let compare_costs = compute_known
                && (links_known
                    || kv_pref == KvPlacementPreference::Auto
                    || analysis.workload_class != WorkloadClass::Attention);

            for (cand, cand_idx, compute_cost, increment, regime, ridge) in raw_evals {
                let is_host = cand.provider.device_id().is_host_accessible();
                let is_discrete =
                    cand.hardware_profile.memory_topology == MemoryTopology::DiscreteDevice;
                let inc_bytes = node_incremental_bytes(cand, analysis);

                let (mut score, mut rationale) = if compare_costs && let Some(cost) = increment {
                    let total_s = cost.time.as_secs_f64();
                    let latency_weight = 0.1 + 1.9 * (bias as f64);
                    let mut s = total_s * latency_weight;

                    // Dimensionally consistent, scale-invariant memory pressure
                    // factor for discrete devices when bias < 1.0 (zero on
                    // UnifiedHost or when weights are already shared/resident).
                    if is_discrete && inc_bytes > 0 && bias < 1.0 {
                        s *= 1.0 + memory_pressure(inc_bytes, effective_budgets[&cand.ep], bias);
                    }

                    // High-vocab sparse table lookup penalty on discrete devices
                    // when table bytes vastly exceed gathered traffic.
                    if analysis.workload_class == WorkloadClass::SparseEmbeddingLookup
                        && is_discrete
                        && analysis.structure.weight_bytes > 0
                        && bias < 0.95
                    {
                        s *= 1.0 + (1.0 - bias as f64) * 2.0;
                    }

                    // Small tie-break for preferred quantization format.
                    if let Some(qfmt) = &analysis.structure.quantization_format
                        && let Some(rank) = cand.hardware_profile.quantization_preference_rank(qfmt)
                    {
                        s -= 1.0e-9 / (1.0 + rank as f64);
                    }

                    let rat = PlacementRationale::BestCostModel {
                        estimated_time_us: total_s * 1.0e6,
                        regime,
                        arithmetic_intensity: analysis.structure.arithmetic_intensity(),
                        ridge_point: ridge,
                    };
                    (s, rat)
                } else {
                    // Honest uncalibrated structural scoring: never fabricate
                    // fake durations; rank by hardware capability match,
                    // structural workload affinity, locality, and priority.
                    let mut s = (cand_idx as f64) * 1.0;
                    let mut rat = PlacementRationale::PriorityFallback;

                    if let Some(qfmt) = &analysis.structure.quantization_format
                        && let Some(rank) = cand.hardware_profile.quantization_preference_rank(qfmt)
                    {
                        s -= 5.0 / (1.0 + rank as f64);
                        rat = PlacementRationale::HardwareCapabilityMatch {
                            detail: format!("preferred quantization {qfmt:?} (rank {rank})"),
                        };
                    }

                    // Sparse embedding table prefers host / unified memory when
                    // discrete device memory is finite or bias favors memory.
                    if analysis.workload_class == WorkloadClass::SparseEmbeddingLookup {
                        if is_host || !is_discrete {
                            s -= 4.0 * (1.0 - bias as f64 + 0.25);
                            rat = PlacementRationale::HardwareCapabilityMatch {
                                detail: "sparse indexed table prefers host/unified memory".into(),
                            };
                        } else {
                            s += 4.0;
                        }
                    }

                    // Locality bonus to avoid unnecessary cross-EP ping-ponging.
                    if primary_upstream_ep == Some(cand.ep) {
                        s -= 0.25;
                    }

                    // Memory bias: when bias < 0.5 and discrete device holds
                    // large weights, favor host/UMA.
                    if bias < 0.5 && is_discrete && inc_bytes > 0 {
                        s += (0.5 - bias as f64) * 10.0;
                    }

                    (s, rat)
                };

                // KV placement policy applies to Attention nodes regardless of
                // calibration state (respecting explicit caller preference).
                if analysis.workload_class == WorkloadClass::Attention {
                    match kv_pref {
                        KvPlacementPreference::HostDynamic => {
                            if is_host {
                                score -= 1_000.0;
                                rationale = PlacementRationale::KvPlacementPolicy {
                                    preference: KvPlacementPreference::HostDynamic,
                                };
                            } else {
                                score += 1_000.0;
                            }
                        }
                        KvPlacementPreference::DeviceStatic => {
                            if !is_host {
                                score -= 1_000.0;
                                rationale = PlacementRationale::KvPlacementPolicy {
                                    preference: KvPlacementPreference::DeviceStatic,
                                };
                            } else {
                                score += 1_000.0;
                            }
                        }
                        KvPlacementPreference::Auto => {}
                    }
                }

                // Annotate explicit override / exclusion / capability fallback
                // rationales when higher-priority candidates were disqualified.
                if self.control.require_exclusive == Some(cand.ep) {
                    rationale = PlacementRationale::ExclusiveRequirement;
                } else if phase_ov.is_some()
                    && !matches!(
                        rationale,
                        PlacementRationale::KvPlacementPolicy { .. }
                            | PlacementRationale::BestCostModel { .. }
                    )
                {
                    rationale = PlacementRationale::PhaseOverride {
                        phase,
                        detail: format!("{rationale}"),
                    };
                }

                scored.push(ScoredCandidate {
                    cand,
                    cand_idx,
                    unpriced_copy: compare_costs && increment.is_none(),
                    score,
                    compute_cost,
                    regime,
                    rationale,
                });
            }

            scored.sort_by(|a, b| {
                a.unpriced_copy
                    .cmp(&b.unpriced_copy)
                    .then_with(|| {
                        a.score
                            .partial_cmp(&b.score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| a.cand_idx.cmp(&b.cand_idx))
            });

            let best = scored[0].clone();
            let best_cand = best.cand;
            let best_idx = best.cand_idx;
            let mut best_rat = best.rationale;

            // If every higher-priority candidate (lower cand_idx) was rejected,
            // surface the exact reason in the rationale.
            let higher_rejected: Vec<String> = rejections
                .iter()
                .filter(|(ep, _)| {
                    self.candidates
                        .iter()
                        .position(|c| c.ep == *ep)
                        .is_some_and(|idx| idx < best_idx)
                })
                .map(|(_, r)| r.clone())
                .collect();
            if !higher_rejected.is_empty()
                && matches!(best_rat, PlacementRationale::PriorityFallback)
            {
                let excluded_higher = self.candidates[..best_idx]
                    .iter()
                    .find(|c| excluded.contains(&c.ep));
                best_rat = if let Some(ex) = excluded_higher {
                    PlacementRationale::ExcludedEpFallback { excluded_ep: ex.ep }
                } else {
                    PlacementRationale::CapabilityFallback {
                        rejected_eps: higher_rejected,
                    }
                };
            }

            let ranked_alternatives: Vec<_> = scored
                .iter()
                .map(|s| RankedCandidate {
                    ep: s.cand.ep,
                    score: (!s.unpriced_copy || best.unpriced_copy).then_some(s.score),
                    compute_cost: s.compute_cost,
                    regime: s.regime,
                })
                .collect();

            selected.select(&inputs, node, best_cand);
            decisions.insert(
                nid,
                NodeDecision {
                    selected: ranked_alternatives[0],
                    pinned: self.control.require_exclusive.is_some(),
                    rationale: best_rat,
                    ranked_alternatives,
                },
            );
        }

        // Pass 1b: co-locate private helper nodes inside recognized declarative
        // IR regions (e.g. `DequantizeLinear -> [Transpose] -> MatMul`) onto
        // their anchor node's EP whenever eligible, so EPs receive the intact
        // standard pattern for local fusion (e.g. AffineMatMul / QNN QDQ).
        for &nid in topo_order {
            let Some(anchor) = analyses[&nid].coplacement_anchor else {
                continue;
            };
            if decisions[&nid].pinned {
                continue;
            }
            let Some(anchor_ep) = decisions.get(&anchor).map(|d| d.selected.ep) else {
                continue;
            };
            if decisions[&nid].selected.ep == anchor_ep {
                continue;
            }
            if let Some(&target) = decisions[&nid]
                .ranked_alternatives
                .iter()
                .find(|alt| alt.ep == anchor_ep)
            {
                let dec = decisions.get_mut(&nid).unwrap();
                dec.selected = target;
                dec.rationale = PlacementRationale::HardwareCapabilityMatch {
                    detail: format!(
                        "co-located with recognized pattern anchor node#{} for intact EP fusion",
                        anchor.0
                    ),
                };
            }
        }

        // Pass 2: enforce per-EP resource budgets with deterministic
        // value-density spilling (lowest benefit-per-byte spills first).
        let compute_ep_footprint = |ep: EpId,
                                    decisions: &HashMap<NodeId, NodeDecision>,
                                    trial_add: Option<NodeId>|
         -> u64 {
            let mut footprint = ModeledFootprint::default();
            for (&nid, dec) in decisions {
                if dec.selected.ep == ep {
                    footprint.include(&analyses[&nid], init_byte_sizes);
                }
            }
            if let Some(extra_nid) = trial_add
                && decisions
                    .get(&extra_nid)
                    .is_none_or(|d| d.selected.ep != ep)
            {
                footprint.include(&analyses[&extra_nid], init_byte_sizes);
            }
            let shared_saved =
                Self::shared_credit(held, ep, shared_weights, &footprint.initializers);
            footprint.total_bytes(shared_saved)
        };

        // Iterate until every bounded EP fits within its budget.
        let max_spill_iters = topo_order.len().saturating_mul(self.candidates.len()) + 1;
        for _ in 0..max_spill_iters {
            let mut spilled_any = false;
            for cand in &self.candidates {
                let Some(budget) = effective_budgets.get(&cand.ep).copied().flatten() else {
                    continue;
                };
                let total_used = compute_ep_footprint(cand.ep, &decisions, None);
                if total_used <= budget {
                    continue;
                }

                // Spilling must not subtract a provider priority from a
                // duration. Prefer comparable losses, then later nodes so
                // earlier producer chains stay together on ties.
                let best_move = topo_order
                    .iter()
                    .enumerate()
                    .filter_map(|(index, &nid)| {
                        let dec = &decisions[&nid];
                        if dec.selected.ep != cand.ep || dec.pinned {
                            return None;
                        }
                        let target = dec.ranked_alternatives.iter().copied().find(|alt| {
                            alt.ep != cand.ep
                                && effective_budgets
                                    .get(&alt.ep)
                                    .copied()
                                    .flatten()
                                    .is_none_or(|limit| {
                                        compute_ep_footprint(alt.ep, &decisions, Some(nid)) <= limit
                                    })
                        })?;
                        let bytes = node_incremental_bytes(cand, &analyses[&nid]).max(1) as f64;
                        let density = target.score.map(|cost| {
                            dec.selected
                                .score
                                .map_or(0.0, |current| (cost - current).max(0.0) / bytes)
                        });
                        Some((nid, index, target, density))
                    })
                    .min_by(|a, b| {
                        match (a.3, b.3) {
                            (Some(x), Some(y)) => x.total_cmp(&y),
                            (Some(_), None) => std::cmp::Ordering::Less,
                            (None, Some(_)) => std::cmp::Ordering::Greater,
                            (None, None) => std::cmp::Ordering::Equal,
                        }
                        .then_with(|| b.1.cmp(&a.1))
                    });
                let Some((spill_nid, _, target, density)) = best_move else {
                    return Err(SessionError::Internal(format!(
                        "EP '{}' (EpId({})) requires {total_used} bytes which exceeds its budget of {budget} bytes, and no spillable nodes have an eligible fallback EP with available budget; raise max_device_bytes, add a fallback EP, or relax pin_region/require_exclusive constraints",
                        cand.provider.name(),
                        cand.ep.0
                    )));
                };
                let target_cand = self.candidates.iter().find(|c| c.ep == target.ep).unwrap();
                let dec = decisions.get_mut(&spill_nid).unwrap();
                dec.selected = target;
                dec.rationale = PlacementRationale::BudgetFallback {
                    preferred_ep: cand.ep,
                    preferred_ep_name: cand.provider.name().to_string(),
                    required_bytes: total_used,
                    available_bytes: budget,
                    reason: if density.is_none() {
                        format!(
                            "spilled to '{}' with unpriced transfer",
                            target_cand.provider.name()
                        )
                    } else {
                        format!(
                            "spilled lowest benefit-per-byte node to '{}'",
                            target_cand.provider.name()
                        )
                    },
                };
                spilled_any = true;
                break;
            }
            if !spilled_any {
                break;
            }
        }

        Ok(decisions)
    }
}
