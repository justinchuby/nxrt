//! Rank complete Host covers subject to placement and resource constraints.

use super::*;

impl HostRegionOffers {
    /// Choose among complete covers of this snapshot's offers in priority
    /// order, without rediscovery or compilation. Apply pins, exclusions, and
    /// exclusivity to whole covers, without splitting any offers. The caller
    /// must first admit memory and residency for each alternative. Partial,
    /// overlapping, or unschedulable covers are errors, never filled with leaves.
    /// The result retains the providers and initializer store used for discovery.
    ///
    /// An alternative displaces the current winner only when both estimates
    /// are complete and it is strictly faster. Keep priority when estimates
    /// are unknown, lower bounds, or tied.
    pub fn plan<'a>(
        &'a self,
        covers: impl IntoIterator<Item = Vec<&'a HostRegionOffer>>,
        model: PlacementCostModel,
        control: PlacementControl,
    ) -> Result<SelectedHostCover> {
        let issued: HashSet<_> = self.offers.iter().map(std::ptr::from_ref).collect();
        let planner = PlacementPlanner::new(self.candidates.clone())
            .with_cost_model(model)
            .with_control(control);
        let constraints = planner.host_cover_constraints(&self.source)?;
        let mut best = None;
        let mut first_decline = None;
        for (index, selected) in covers.into_iter().enumerate() {
            let mut regions = Vec::with_capacity(selected.len());
            for offer in selected {
                if !issued.contains(&std::ptr::from_ref(offer)) {
                    return Err(SessionError::Internal(format!(
                        "Host cover alternative #{index} uses an offer from a different discovery snapshot; build the cover from this query's offers",
                    )));
                }
                regions.push(compiled_host_partition(
                    &offer.provider,
                    offer.claim.clone(),
                    Some(&self.source),
                ));
            }
            let context = |source| SessionError::HostCoverAlternative {
                index,
                source: Box::new(source),
            };
            let candidate = plan_selected_regions(&self.source, regions).map_err(context)?;
            let provider = |ep| self.candidate_provider(ep);
            if let Some(reason) = constraints
                .violation(&candidate)
                .or_else(|| host_exclusive_conflict(&candidate.partitions, provider))
            {
                if first_decline.is_none() {
                    first_decline = Some((index, reason));
                }
                continue;
            }
            let mut candidate =
                finalize_host_cover(&self.source, candidate, provider).map_err(context)?;
            candidate.host_preparation = Some(self.preparation);
            self.consider_cover(&planner, &mut best, candidate)
                .map_err(context)?;
        }
        let selected = best.ok_or_else(|| match first_decline {
            Some((index, reason)) => SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "no complete Host cover satisfies the placement constraints; alternative #{index}: {reason}. Supply compatible whole offers or relax the constraints"
                ),
            },
            None => SessionError::Internal(
                "Host cover comparison requires at least one complete cover in provider priority order".into(),
            ),
        })?;
        Ok(self.bind_plan(selected))
    }

    /// Search this snapshot for complete covers, keeping each offer intact.
    /// At each uncovered source node, try offers in provider and discovery
    /// order. Search allows one trial per source node plus a bounded number
    /// of additional trials, including overlapping offers. A result is not a
    /// proof of global optimality. A first admitted cover with unknown or
    /// lower-bound cost ends the search because priority cannot be displaced.
    ///
    /// `admit_resources` checks memory and residency on a complete plan before
    /// it is priced. It must not compile, mutate providers, or reserve resources
    /// for an alternative. Cloning a candidate does not make it executable.
    /// `false` declines that cover. If the search finds no
    /// admitted cover, select explicit covers or adjust the policy.
    pub fn search(
        &self,
        model: PlacementCostModel,
        control: PlacementControl,
        admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        self.search_with_policy(model, control, true, false, admit_resources)
    }

    pub(crate) fn search_with_policy(
        &self,
        model: PlacementCostModel,
        control: PlacementControl,
        allow_split: bool,
        retry_partial_pins: bool,
        admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        let planner = PlacementPlanner::new(self.candidates.clone())
            .with_cost_model(model)
            .with_control(control);
        let constraints = planner.host_cover_constraints(&self.source)?;
        let reserved_whole_owners = if allow_split {
            BTreeSet::new()
        } else {
            self.candidates
                .iter()
                .map(|candidate| candidate.ep)
                .collect()
        };
        self.search_with_recovery(
            &planner,
            &constraints,
            HostCoverSearchPolicy {
                allow_split,
                reserved_whole_owners: &reserved_whole_owners,
                priority_only: false,
            },
            retry_partial_pins.then_some(|_, _: &[NodeId]| true),
            |_| true,
            admit_resources,
        )
    }

    pub(crate) fn search_with_recovery(
        &self,
        planner: &PlacementPlanner,
        constraints: &crate::placement::CoverConstraints<'_>,
        policy: HostCoverSearchPolicy<'_>,
        recovery_membership: Option<impl Fn(EpId, &[NodeId]) -> bool>,
        mut fits_modeled_budget: impl FnMut(&HeterogeneousPlan) -> bool,
        mut admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        let mut search = |offers: &Self, progress: &mut HostCoverSearchProgress| {
            offers.search_with_constraints(planner, constraints, &policy, |plan| {
                progress.found_complete_cover = true;
                if !fits_modeled_budget(plan) {
                    return Ok(false);
                }
                progress.reached_resource_admission = true;
                admit_resources(plan)
            })
        };
        let mut initial = HostCoverSearchProgress::default();
        let selected = search(self, &mut initial);
        let Some(admits_members) = recovery_membership.filter(|_| {
            policy.allow_split
                && !initial.reached_resource_admission
                && self.source.subgraphs().is_empty()
                && constraints.has_partial_pins(self.source.num_nodes())
                && matches!(
                    &selected,
                    Err(SessionError::HeterogeneousExecutionUnsupported { .. })
                )
        }) else {
            return selected;
        };
        let refined = self.retry_around_partial_pins(constraints, admits_members)?;
        let mut recovery = HostCoverSearchProgress::default();
        let retried = search(&refined, &mut recovery);
        // Keep the original mismatch if rediscovery finds no cover either.
        if !recovery.found_complete_cover
            && matches!(
                &retried,
                Err(SessionError::HeterogeneousExecutionUnsupported { .. })
            )
        {
            selected
        } else {
            retried
        }
    }

    fn search_with_constraints(
        &self,
        planner: &PlacementPlanner,
        constraints: &crate::placement::CoverConstraints<'_>,
        policy: &HostCoverSearchPolicy<'_>,
        mut admit_resources: impl FnMut(&HeterogeneousPlan) -> Result<bool>,
    ) -> Result<SelectedHostCover> {
        let HostCoverSearchPolicy {
            allow_split,
            reserved_whole_owners,
            priority_only,
        } = *policy;
        let cache = source_view_cache(&self.source)?;
        let view = nxrt_ir::GraphView::new(&self.source, &cache);
        let ports = OrtGraphView::new(&view);
        let nodes = self.source.topological_order()?;
        let compare_work = !priority_only && self.preparation == crate::PreparationOptions::Fixed;
        let shape_cuts = std::cell::LazyCell::new(|| HostShapeCuts::new(&self.source));
        let mut geometry = HashMap::new();
        let mut rejected_geometry = HashMap::new();
        let mut first_geometry_decline = None;
        let mut by_node = HashMap::<_, Vec<_>>::new();
        let mut seen = HashSet::new();
        for offer in &self.offers {
            if constraints
                .region_violation(offer.ep(), &offer.claim.node_ids)
                .is_some()
                || !offer.boundary.is_closed()
            {
                continue;
            }
            let invocation = host_invocation_key(&offer.claim);
            // Geometry belongs to the source cut, not its provider or work estimate.
            let compatible = *match geometry.entry(invocation) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(match shape_cuts.validate(&offer.claim) {
                        Ok(()) => true,
                        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                            tracing::trace!(%placement_summary, "declining Host cut before cover search");
                            let detail = Arc::<str>::from(placement_summary);
                            first_geometry_decline.get_or_insert_with(|| Arc::clone(&detail));
                            for &node in &offer.claim.node_ids {
                                rejected_geometry.entry(node).or_insert_with(|| Arc::clone(&detail));
                            }
                            false
                        }
                        Err(error) => return Err(error),
                    })
                }
            };
            if !compatible {
                continue;
            }
            // Only comparable work distinguishes reports for the same
            // ordered invocation. Keep the original claim either way.
            let key = (
                invocation,
                compare_work
                    .then_some(offer.claim.lowered_work.as_deref())
                    .flatten(),
            );
            if !seen.insert((offer.ep(), key)) {
                continue;
            }
            for &node in &offer.claim.node_ids {
                by_node.entry(node).or_default().push(offer);
            }
        }
        if let Some(node) = nodes.iter().find(|node| !by_node.contains_key(node)) {
            let op = self.source.node(*node);
            let domain = if op.is_default_domain() {
                "ai.onnx"
            } else {
                op.domain()
            };
            let pin = constraints
                .pinned_owner(*node)
                .map_or_else(String::new, |ep| format!(" pinned to EpId({})", ep.0));
            let detail = rejected_geometry
                .get(node)
                .map_or_else(String::new, |reason| {
                    format!(" Rejected boundary: {reason}")
                });
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "no compatible closed Host offer covers source node #{} ({domain}::{}){pin}; supply a provider offer with its complete boundary or relax placement constraints.{detail}",
                    node.0, op.op_type,
                ),
            });
        }
        let mut best = None;
        let mut first_decline = None;
        let exclusive: HashMap<_, _> = self
            .candidates
            .iter()
            .filter(|candidate| candidate.provider.requires_exclusive_graph_claim())
            .map(|candidate| (candidate.ep, candidate.provider.as_ref()))
            .collect();
        let mut exclusive_decline = None;
        let mut blocked_split = false;
        let mut resource_decline = false;
        let mut work_cache = HostWorkCache::new();
        let mut evaluate = |selected: &[&HostRegionOffer]| {
            if !ports.source_regions_are_schedulable(
                selected.iter().map(|offer| offer.claim.node_ids.as_slice()),
            ) {
                return Ok(true);
            }
            let regions = selected
                .iter()
                .map(|offer| {
                    compiled_host_partition(
                        &offer.provider,
                        offer.claim.clone(),
                        Some(&self.source),
                    )
                })
                .collect();
            let mut candidate = match self.finalize_cover(regions) {
                Ok(candidate) => candidate,
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                    tracing::trace!(%placement_summary, "declining a complete Host cover");
                    first_decline.get_or_insert(placement_summary);
                    return Ok(true);
                }
                Err(error) => return Err(error),
            };
            if admit_resources(&candidate)? {
                if compare_work && !self.required_work_collected {
                    self.collect_admitted_work(&mut candidate, &mut work_cache)?;
                }
                self.consider_cover(planner, &mut best, candidate)?;
            } else {
                resource_decline = true;
            }
            // Priority-only results and unpriced or lower-bound winners
            // cannot be displaced.
            Ok(best
                .as_ref()
                .is_none_or(|winner| !priority_only && winner.comparable_time().is_some()))
        };
        let mut reached_whole_owners = HashSet::new();
        let limit_reached = visit_disjoint_covers(
            &nodes,
            &by_node,
            |offer| &offer.claim.node_ids,
            |selected, next| {
                // An exclusive provider can join only a prefix it already owns.
                let Some(first) = selected.first() else {
                    return true;
                };
                if first.ep() == next.ep() {
                    return true;
                }
                if !allow_split {
                    blocked_split = true;
                    return false;
                }
                for ep in [first.ep(), next.ep()] {
                    if let Some(provider) = exclusive.get(&ep) {
                        exclusive_decline
                            .get_or_insert_with(|| host_exclusive_conflict_reason(ep, *provider));
                        return false;
                    }
                }
                true
            },
            |selected| {
                if let [offer] = selected
                    && reserved_whole_owners.contains(&offer.ep())
                    && offer.boundary == SourceBoundary::ExactWhole
                {
                    reached_whole_owners.insert(offer.ep());
                }
                evaluate(selected)
            },
        )?;
        if limit_reached {
            tracing::debug!(
                source_nodes = nodes.len(),
                "Host cover search reached its trial limit"
            );
            // A large subtree must not use up the opportunity to price at
            // least one reserved exact whole offer per owner.
            if let Some(first) = nodes.first() {
                for &offer in &by_node[first] {
                    if !reserved_whole_owners.contains(&offer.ep())
                        || reached_whole_owners.contains(&offer.ep())
                        || offer.boundary != SourceBoundary::ExactWhole
                    {
                        continue;
                    }
                    reached_whole_owners.insert(offer.ep());
                    if !evaluate(&[offer])? {
                        break;
                    }
                }
            }
        }
        best.map(|selected| self.bind_plan(selected)).ok_or_else(|| {
            let reason = if limit_reached { "within its trial limit" } else { "from the available offers" };
            let detail = first_decline.or(exclusive_decline)
                .or_else(|| blocked_split.then(|| "NXRT_HETERO=0 forbids mixed covers; allow heterogeneous placement or select a whole Host cover".into()))
                .or_else(|| resource_decline.then(|| "a complete Host cover did not meet the resource constraints; adjust memory ceilings or resource admission".into()))
                .or_else(|| first_geometry_decline.map(|reason| reason.to_string()))
                .map_or_else(String::new, |reason| format!(" Incompatible offers: {reason}."));
            SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "Host cover search found no complete schedulable, resource-admitted cover {reason}; supply explicit covers or relax placement constraints.{detail}"
                ),
            }
        })
    }

    fn collect_admitted_work(
        &self,
        plan: &mut HeterogeneousPlan,
        cache: &mut HostWorkCache,
    ) -> Result<()> {
        for region in &mut plan.partitions {
            let PartitionExecution::CompiledHost(offer) = &mut region.execution else {
                return Err(SessionError::Internal(
                    "Host cover work estimation received a region without a selected Host offer; rebuild the cover from its discovery snapshot".into(),
                ));
            };
            if offer.claim.lowered_work.is_some() {
                continue;
            }
            // The snapshot owns the issued claim throughout the search. Its
            // identity survives topological reordering and repeated covers.
            let key = (offer.ep, Arc::as_ptr(&offer.claim));
            let work = match cache.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(offer.required_host_work(&self.source)?)
                }
            };
            if let Some(work) = work {
                Arc::make_mut(&mut offer.claim).lowered_work = Some(Arc::clone(work));
            }
        }
        Ok(())
    }

    fn finalize_cover(&self, regions: Vec<Partition>) -> Result<HeterogeneousPlan> {
        let mut plan = plan_host_cover(Arc::clone(&self.source), regions, |ep| {
            self.candidate_provider(ep)
        })?;
        plan.host_preparation = Some(self.preparation);
        Ok(plan)
    }

    fn candidate_provider(&self, ep: EpId) -> Option<&Arc<dyn ExecutionProvider>> {
        self.candidates
            .iter()
            .find(|candidate| candidate.ep == ep)
            .map(|candidate| &candidate.provider)
    }

    fn consider_cover(
        &self,
        planner: &PlacementPlanner,
        best: &mut Option<RankedHostCover>,
        candidate: HeterogeneousPlan,
    ) -> Result<()> {
        if best
            .as_ref()
            .is_some_and(|winner| winner.comparable_time().is_none())
        {
            return Ok(());
        }
        let cost = planner.lowered_cover_cost_for_candidates(
            &self.source,
            &candidate,
            &self.candidates,
        )?;
        if best
            .as_ref()
            .is_none_or(|winner| cost.is_cheaper_than(&winner.cost))
        {
            *best = Some(RankedHostCover {
                plan: candidate,
                cost,
                selected_by_cost: best.is_some(),
            });
        }
        Ok(())
    }

    fn bind_plan(&self, selected: RankedHostCover) -> SelectedHostCover {
        let RankedHostCover {
            mut plan,
            cost,
            selected_by_cost,
        } = selected;
        plan.host_model_path = self.model_path.clone();
        plan.host_offer_weights = Some(Arc::downgrade(&self.weights));
        let selected_eps: HashSet<_> = plan
            .partitions
            .iter()
            .map(|partition| partition.ep)
            .collect();
        SelectedHostCover {
            plan,
            cost,
            selected_by_cost,
            weights: self.weights.clone(),
            providers: self
                .candidates
                .iter()
                .filter(|candidate| selected_eps.contains(&candidate.ep))
                .map(|candidate| ProviderPlacement {
                    ep: candidate.ep,
                    provider: candidate.provider.clone(),
                })
                .collect(),
            limits: self.limits,
        }
    }
}

/// Visit disjoint complete covers, returning whether the trial limit was hit.
pub(super) fn visit_disjoint_covers<'a, T>(
    nodes: &[NodeId],
    by_node: &HashMap<NodeId, Vec<&'a T>>,
    members: impl Fn(&'a T) -> &'a [NodeId],
    mut permits_extension: impl FnMut(&[&'a T], &'a T) -> bool,
    mut visit: impl FnMut(&[&'a T]) -> Result<bool>,
) -> Result<bool> {
    const EXTRA_HOST_COVER_TRIALS: usize = 64;
    if nodes.is_empty() {
        visit(&[])?;
        return Ok(false);
    }
    let mut remaining = nodes.len().saturating_add(EXTRA_HOST_COVER_TRIALS);
    let mut covered = HashSet::with_capacity(nodes.len());
    let mut selected: Vec<&T> = Vec::new();
    // Each frame tries offers for the first uncovered node. Its parent
    // owns the last selected offer, undone when this frame is exhausted.
    let mut frames = vec![(0, 0)];
    while let Some((pivot, choice)) = frames.last_mut() {
        let next = by_node
            .get(&nodes[*pivot])
            .and_then(|offers| offers.get(*choice))
            .copied();
        let Some(offer) = next else {
            frames.pop();
            if let Some(parent) = selected.pop() {
                for id in members(parent) {
                    covered.remove(id);
                }
            }
            continue;
        };
        *choice += 1;
        if !permits_extension(&selected, offer) {
            continue;
        }
        if remaining == 0 {
            return Ok(true);
        }
        remaining -= 1;
        let member_ids = members(offer);
        if member_ids.iter().any(|id| covered.contains(id)) {
            continue;
        }
        covered.extend(member_ids.iter().copied());
        selected.push(offer);
        if let Some(next_pivot) =
            ((*pivot + 1)..nodes.len()).find(|&index| !covered.contains(&nodes[index]))
        {
            frames.push((next_pivot, 0));
        } else {
            if !visit(&selected)? {
                return Ok(false);
            }
            selected.pop();
            for id in member_ids {
                covered.remove(id);
            }
        }
    }
    Ok(false)
}
