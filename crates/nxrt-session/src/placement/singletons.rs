//! Compatibility placement for providers that admit independent singleton
//! offers. Only these offers may move between owners after admission.
use super::*;
use nxrt_ep_api::abi::{NativeLeafDecline, NativeLeafSingleton};

pub(super) struct NodeDecision {
    pub(super) ep: EpId,
    pinned: bool,
    score: f64,
    pub(super) compute_cost: Option<Cost>,
    pub(super) regime: RooflineRegime,
    pub(super) rationale: PlacementRationale,
    /// Eligible candidates ordered best-first for deterministic budget spilling.
    ranked_alternatives: Vec<(EpId, f64, Option<Cost>, RooflineRegime)>,
}

pub(super) struct SingletonInputs<'a> {
    pub(super) graph: &'a Graph,
    pub(super) analyses: &'a HashMap<NodeId, NodeWorkloadAnalysis>,
    pub(super) constraints: CoverConstraints<'a>,
    pub(super) effective_budgets: &'a HashMap<EpId, Option<u64>>,
    pub(super) init_byte_sizes: &'a HashMap<ValueId, u64>,
    pub(super) shared_weights: &'a HashMap<ValueId, (WeightId, u64)>,
    pub(super) held: &'a PlacementPins,
}

impl PlacementPlanner {
    pub(super) fn score_singletons(
        &self,
        inputs: SingletonInputs<'_>,
    ) -> Result<HashMap<NodeId, NodeDecision>> {
        let SingletonInputs {
            graph: planned_graph,
            analyses,
            constraints,
            effective_budgets,
            init_byte_sizes,
            shared_weights,
            held,
        } = inputs;
        let excluded = &constraints.hard.excluded;
        let mut pins = constraints.pinned_nodes;
        let phase = self.control.phase;
        let phase_ov = self.control.active_override();
        let (bias, kv_pref) = self.control.effective_preferences();
        let topo_order = planned_graph.topological_order()?;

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
        let mut value_producer_ep: HashMap<ValueId, EpId> = HashMap::new();
        for &nid in &topo_order {
            let node = planned_graph.node(nid);
            let analysis = &analyses[&nid];

            let pinned_target = pins.remove(&nid);
            let singleton = NativeLeafSingleton::new(planned_graph, nid).ok_or_else(|| {
                SessionError::Internal(format!(
                    "legacy placement has no source singleton for node #{}. Rebuild the placement graph",
                    nid.0,
                ))
            })?;

            // Evaluate eligibility across all candidates.
            let mut eligible: Vec<(&EpCandidate, usize)> = Vec::new();
            let mut rejections: Vec<(EpId, String)> = Vec::new();

            for (cand_idx, cand) in self.candidates.iter().enumerate() {
                if let Some(req) = self.control.require_exclusive
                    && cand.ep != req
                {
                    rejections.push((
                        cand.ep,
                        format!(
                            "{}: excluded by require_exclusive(EpId({}))",
                            cand.provider.name(),
                            req.0
                        ),
                    ));
                    continue;
                }
                if excluded.contains(&cand.ep) {
                    rejections.push((
                        cand.ep,
                        format!("{}: excluded by PlacementControl", cand.provider.name()),
                    ));
                    continue;
                }
                if self.candidates.len() == 1 && executor_owns_node(node) {
                    eligible.push((cand, cand_idx));
                    continue;
                }
                let offer = singleton.offer(cand.provider.as_ref());
                #[cfg(test)]
                if !matches!(offer, Err(NativeLeafDecline::ClosedSourceRequired)) {
                    SCORED_SOURCE_LEAF_PROBES.set(SCORED_SOURCE_LEAF_PROBES.get() + 1);
                }
                if let Err(decline) = offer {
                    let separator = if matches!(decline, NativeLeafDecline::ClosedSourceRequired) {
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
                let (compute_cost, _transfer_cost, regime) = self.evaluate_node_costs(
                    planned_graph,
                    nid,
                    cand,
                    analysis,
                    &value_producer_ep,
                );
                let decision = NodeDecision {
                    ep: pin_ep,
                    pinned: true,
                    score: 0.0,
                    compute_cost,
                    regime,
                    rationale: PlacementRationale::PinnedByCaller {
                        selector: selector_desc,
                    },
                    ranked_alternatives: vec![(pin_ep, 0.0, compute_cost, regime)],
                };
                for out in node.output_values() {
                    value_producer_ep.insert(out, pin_ep);
                }
                decisions.insert(nid, decision);
                continue;
            }

            // Score every eligible candidate.
            #[derive(Clone)]
            struct ScoredCandidate<'a> {
                cand: &'a EpCandidate,
                cand_idx: usize,
                score: f64,
                compute_cost: Option<Cost>,
                regime: RooflineRegime,
                rationale: PlacementRationale,
            }
            let mut scored: Vec<ScoredCandidate<'_>> = Vec::with_capacity(eligible.len());

            // An unmeasured link or latency is not a free provider crossing.
            let mut all_calibrated = true;
            let mut raw_evals = Vec::with_capacity(eligible.len());
            for &(cand, cand_idx) in &eligible {
                let (compute_cost, transfer_cost, regime) = self.evaluate_node_costs(
                    planned_graph,
                    nid,
                    cand,
                    analysis,
                    &value_producer_ep,
                );
                if compute_cost.is_none() || transfer_cost.is_none_or(|cost| cost.is_lower_bound) {
                    all_calibrated = false;
                }
                let ridge = analysis.structure.compute_dtype.and_then(|dt| {
                    let eff = self.effective_device_profile(cand, cand.provider.device_id());
                    let bw = eff
                        .memory_bandwidth
                        .at_parallelism(cand.hardware_profile.effective_parallelism())?;
                    let tp = eff.compute_throughput.get(dt)?;
                    (bw > 0.0 && tp > 0.0).then_some(tp / bw)
                });
                raw_evals.push((cand, cand_idx, compute_cost, transfer_cost, regime, ridge));
            }

            // Upstream producer locality: which EP produced most of this node's
            // non-initializer inputs?
            let primary_upstream_ep = node
                .inputs()
                .iter()
                .flatten()
                .filter_map(|v| value_producer_ep.get(v).copied())
                .next();

            for (cand, cand_idx, compute_cost, transfer_cost, regime, ridge) in raw_evals {
                let is_host = cand.provider.device_id().is_host_accessible();
                let is_discrete =
                    cand.hardware_profile.memory_topology == MemoryTopology::DiscreteDevice;
                let inc_bytes = node_incremental_bytes(cand, analysis);

                let (mut score, mut rationale) = if all_calibrated {
                    let comp_s = compute_cost.map_or(0.0, |c| c.time.as_secs_f64());
                    let xfer_s = transfer_cost.map_or(0.0, |c| c.time.as_secs_f64());
                    let switch_s = if primary_upstream_ep.is_some_and(|up| up != cand.ep) {
                        cand.hardware_profile
                            .effective_dispatch_overhead()
                            .as_secs_f64()
                    } else {
                        0.0
                    };
                    let total_s = comp_s + xfer_s + switch_s;
                    let latency_weight = 0.1 + 1.9 * (bias as f64);
                    let mut s = total_s * latency_weight;

                    // Dimensionally consistent, scale-invariant memory pressure
                    // factor for discrete devices when bias < 1.0 (zero on
                    // UnifiedHost or when weights are already shared/resident).
                    if is_discrete && inc_bytes > 0 && bias < 1.0 {
                        let budget_scale = effective_budgets
                            .get(&cand.ep)
                            .copied()
                            .flatten()
                            .unwrap_or(1024 * 1024 * 1024)
                            .max(1) as f64;
                        let mem_frac = ((inc_bytes as f64) / budget_scale).min(4.0);
                        s *= 1.0 + (1.0 - bias as f64) * mem_frac;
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
                    score,
                    compute_cost,
                    regime,
                    rationale,
                });
            }

            scored.sort_by(|a, b| {
                a.score
                    .partial_cmp(&b.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cand_idx.cmp(&b.cand_idx))
            });

            let best = scored[0].clone();
            let best_cand = best.cand;
            let best_idx = best.cand_idx;
            let best_score = best.score;
            let best_comp = best.compute_cost;
            let best_regime = best.regime;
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

            let ranked_alternatives = scored
                .iter()
                .map(|s| (s.cand.ep, s.score, s.compute_cost, s.regime))
                .collect();

            for out in node.output_values() {
                value_producer_ep.insert(out, best_cand.ep);
            }
            decisions.insert(
                nid,
                NodeDecision {
                    ep: best_cand.ep,
                    pinned: self.control.require_exclusive.is_some(),
                    score: best_score,
                    compute_cost: best_comp,
                    regime: best_regime,
                    rationale: best_rat,
                    ranked_alternatives,
                },
            );
        }

        // Pass 1b: co-locate private helper nodes inside recognized declarative
        // IR regions (e.g. `DequantizeLinear -> [Transpose] -> MatMul`) onto
        // their anchor node's EP whenever eligible, so EPs receive the intact
        // standard pattern for local fusion (e.g. AffineMatMul / QNN QDQ).
        for &nid in &topo_order {
            let Some(anchor) = analyses[&nid].coplacement_anchor else {
                continue;
            };
            if decisions[&nid].pinned {
                continue;
            }
            let Some(anchor_ep) = decisions.get(&anchor).map(|d| d.ep) else {
                continue;
            };
            if decisions[&nid].ep == anchor_ep {
                continue;
            }
            if let Some(&(alt_ep, alt_score, alt_comp, alt_reg)) = decisions[&nid]
                .ranked_alternatives
                .iter()
                .find(|(ep, _, _, _)| *ep == anchor_ep)
            {
                let dec = decisions.get_mut(&nid).unwrap();
                dec.ep = alt_ep;
                dec.score = alt_score;
                dec.compute_cost = alt_comp;
                dec.regime = alt_reg;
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
                if dec.ep == ep {
                    footprint.include(&analyses[&nid], init_byte_sizes);
                }
            }
            if let Some(extra_nid) = trial_add
                && decisions.get(&extra_nid).is_none_or(|d| d.ep != ep)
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

                // Collect spillable nodes currently assigned to `cand.ep` that
                // have an eligible fallback EP with room.
                let mut candidates_to_spill: Vec<(
                    NodeId,
                    usize,
                    EpId,
                    f64,
                    Option<Cost>,
                    RooflineRegime,
                )> = Vec::new();

                for (topo_idx, &nid) in topo_order.iter().enumerate() {
                    let dec = &decisions[&nid];
                    if dec.ep != cand.ep || dec.pinned {
                        continue;
                    }
                    let analysis = &analyses[&nid];
                    let node_bytes = node_incremental_bytes(cand, analysis);

                    // Evaluate trial-move footprint on `alt_ep` using the exact
                    // same initializer-deduplicating + peak-activation formula
                    // as final accounting so destinations already holding the
                    // weight are never spuriously rejected.
                    let best_fallback = dec.ranked_alternatives.iter().find_map(
                        |&(alt_ep, alt_score, alt_comp, alt_reg)| {
                            if alt_ep == cand.ep {
                                return None;
                            }
                            if let Some(alt_budget) =
                                effective_budgets.get(&alt_ep).copied().flatten()
                            {
                                let trial_total =
                                    compute_ep_footprint(alt_ep, &decisions, Some(nid));
                                if trial_total > alt_budget {
                                    return None;
                                }
                            }
                            let benefit = (alt_score - dec.score).max(0.0);
                            let density = benefit / (node_bytes.max(1) as f64);
                            Some((alt_ep, density, alt_comp, alt_reg))
                        },
                    );
                    if let Some((alt_ep, density, alt_comp, alt_reg)) = best_fallback {
                        candidates_to_spill
                            .push((nid, topo_idx, alt_ep, density, alt_comp, alt_reg));
                    }
                }

                if candidates_to_spill.is_empty() {
                    return Err(SessionError::Internal(format!(
                        "EP '{}' (EpId({})) requires {total_used} bytes which exceeds its budget of {budget} bytes, and no spillable nodes have an eligible fallback EP with available budget; raise max_device_bytes, add a fallback EP, or relax pin_region/require_exclusive constraints",
                        cand.provider.name(),
                        cand.ep.0
                    )));
                }

                // Spill the lowest benefit-per-byte node first (ties broken by
                // later topological order so earlier producer chains stay together).
                candidates_to_spill.sort_by(|a, b| {
                    a.3.partial_cmp(&b.3)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.1.cmp(&a.1))
                });
                let (spill_nid, _, target_ep, _, target_comp, target_reg) = candidates_to_spill[0];
                let target_cand = self.candidates.iter().find(|c| c.ep == target_ep).unwrap();

                let dec = decisions.get_mut(&spill_nid).unwrap();
                dec.ep = target_ep;
                dec.compute_cost = target_comp;
                dec.regime = target_reg;
                dec.rationale = PlacementRationale::BudgetFallback {
                    preferred_ep: cand.ep,
                    preferred_ep_name: cand.provider.name().to_string(),
                    required_bytes: total_used,
                    available_bytes: budget,
                    reason: format!(
                        "spilled lowest benefit-per-byte node to '{}'",
                        target_cand.provider.name()
                    ),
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
