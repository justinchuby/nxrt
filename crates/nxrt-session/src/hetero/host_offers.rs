//! Query Host compilers and keep the resulting offers bound to their owners.

use super::*;

/// An offer as returned by the Host provider queried in a [`HostRegionOffers`] snapshot.
pub struct HostRegionOffer {
    pub(super) provider: ProviderPlacement,
    pub(super) claim: Arc<SourceRegionClaim>,
    pub(super) boundary: SourceBoundary,
}

impl HostRegionOffer {
    pub(super) fn new(
        provider: &ProviderPlacement,
        claim: SourceRegionClaim,
        ports: &OrtGraphView<'_, '_>,
    ) -> Self {
        Self {
            provider: provider.clone(),
            boundary: ports.classify_boundary(&claim),
            claim: Arc::new(claim),
        }
    }

    pub fn ep(&self) -> EpId {
        self.provider.ep
    }

    pub fn claim(&self) -> &SourceRegionClaim {
        &self.claim
    }
}

/// Discovered Host offers bound to one source graph, initializer store, and
/// the exact configured providers that supplied them.
pub struct HostRegionOffers {
    pub(super) source: Arc<Graph>,
    pub(super) weights: Arc<WeightStore>,
    pub(super) model_path: Option<PathBuf>,
    pub(super) candidates: Vec<EpCandidate>,
    pub(super) offers: Vec<HostRegionOffer>,
    pub(super) limits: OnnxLoadLimits,
    pub(super) preparation: crate::PreparationOptions,
    // An eagerly queried snapshot must not re-query work reported as unknown.
    pub(super) required_work_collected: bool,
}

pub(crate) struct HostAssignmentBasis {
    pub independent: HashSet<(EpId, NodeId)>,
    pub uses_fused_pins: bool,
}

pub(crate) enum HostOfferConstraints<'a> {
    /// First discovery can install a compiler on the selected provider's context.
    Resolve {
        control: PlacementControl,
        shared_weights: Option<&'a nxrt_ep_api::SharedWeightSessionGuard>,
    },
    /// The placement planner supplied the eligible compilers.
    Resolved(&'a crate::placement::CoverConstraints<'a>),
    /// Reuse the original issuers and reserve even the partial pins.
    RetryPartialPins(&'a crate::placement::CoverConstraints<'a>),
}

pub(crate) struct HostCoverSearchPolicy<'a> {
    pub allow_split: bool,
    pub reserved_whole_owners: &'a BTreeSet<EpId>,
    /// Keep the first admitted cover without requesting optional work estimates.
    pub priority_only: bool,
}

#[derive(Default)]
pub(super) struct HostCoverSearchProgress {
    pub(super) found_complete_cover: bool,
    pub(super) reached_resource_admission: bool,
}

pub(super) type HostWorkCache =
    HashMap<(EpId, *const SourceRegionClaim), Option<Arc<[KernelStructure]>>>;
type HostInvocationKey<'a> = (&'a [NodeId], &'a [ValueId], &'a [ValueId]);

pub(super) fn host_invocation_key(claim: &SourceRegionClaim) -> HostInvocationKey<'_> {
    (&claim.node_ids, &claim.input_values, &claim.output_values)
}

pub(super) fn host_search_offer_key(
    claim: &SourceRegionClaim,
) -> (HostInvocationKey<'_>, Option<&[KernelStructure]>) {
    (host_invocation_key(claim), claim.lowered_work.as_deref())
}

pub(super) struct RankedHostCover {
    pub(super) plan: HeterogeneousPlan,
    pub(super) cost: LoweredCoverCost,
    pub(super) selected_by_cost: bool,
}

impl RankedHostCover {
    pub(super) fn comparable_time(&self) -> Option<std::time::Duration> {
        self.cost.comparable_time()
    }
}

/// An admitted Host cover and the exact source, weights and providers that
/// issued its offers. Its execution plan is inspectable but not mutable.
pub struct SelectedHostCover {
    pub(super) plan: HeterogeneousPlan,
    pub(super) cost: LoweredCoverCost,
    pub(super) selected_by_cost: bool,
    pub(super) weights: Arc<WeightStore>,
    pub(super) providers: Vec<ProviderPlacement>,
    pub(super) limits: OnnxLoadLimits,
}

impl std::fmt::Debug for SelectedHostCover {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SelectedHostCover")
            .field("partitions", &self.plan.partitions.len())
            .field("transfers", &self.plan.transfers.len())
            .finish_non_exhaustive()
    }
}

impl SelectedHostCover {
    pub fn plan(&self) -> &HeterogeneousPlan {
        &self.plan
    }

    /// Cost of the selected lowered work and planned boundary copies, not
    /// measured latency or admitted storage. Unknown work or rates return
    /// `None`; lower bounds are retained but cannot displace priority.
    pub fn estimated_cost(&self) -> Option<Cost> {
        self.cost.total
    }

    /// The region and copy estimates used for comparison, in plan order.
    /// Inspecting the breakdown does not query providers or reprice the cover.
    pub fn cost_breakdown(&self) -> &LoweredCoverCost {
        &self.cost
    }

    pub(crate) fn into_costed_plan(self) -> (HeterogeneousPlan, LoweredCoverCost, bool) {
        (self.plan, self.cost, self.selected_by_cost)
    }

    /// Compile the selected offers once into a reusable Native session.
    /// The caller has already admitted the cover's resources. The compiled
    /// regions keep their original source ports and discovery's rewrite policy.
    /// The session uses the graph's I/O metadata and default runtime settings;
    /// model-container metadata is not part of an offer snapshot.
    /// The first selected provider in candidate order owns Host allocations.
    /// Only a forwarding-only graph needs a separate CPU allocation owner.
    /// Use `InferenceSession::run` or `run_host_inputs`. Persistent bindings and
    /// capture remain unavailable on this path.
    pub fn into_session(self) -> Result<crate::InferenceSession> {
        self.build_session(None, None)
    }

    /// Compile the selected cover using an already prepared resource envelope.
    /// Every chosen provider must belong to its domain. The first chosen
    /// provider in candidate order also owns session-level Host allocations,
    /// including byte-backed copies for forwarded and repeated outputs.
    /// An empty cover has no selected allocation owner and cannot use a scope.
    pub fn into_session_with_resources(
        self,
        resources: Arc<nxrt_ep_api::resources::ExecutionResources>,
    ) -> Result<crate::InferenceSession> {
        self.build_session(Some(resources), None)
    }

    pub(crate) fn build_session(
        self,
        resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
        shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    ) -> Result<crate::InferenceSession> {
        let source = self.plan.legalized_graph.as_ref().cloned().ok_or_else(|| {
            SessionError::Internal(
                "selected Host cover has no source snapshot; discover and select the offers again"
                    .into(),
            )
        })?;
        let execution = crate::session_build::build_selected_cover(
            self.plan,
            &source,
            &self.weights,
            &self.providers,
            &self.limits,
            resources,
            shared_weights.clone(),
        )?;
        let mut session = crate::InferenceSession::from_region_plan(execution);
        session.shared_weights = shared_weights;
        session.lowered_cover_cost = Some(self.cost);
        Ok(session)
    }
}

impl HostRegionOffers {
    /// Discover candidates' offers without compiling. Keep unseeded offers
    /// and ask for residual offers when a candidate's region crosses the
    /// preferred higher-priority cut. An eligible Host provider can install
    /// its own compiling fork on the original execution context; the snapshot
    /// retains that fork for pricing and compilation. An optional model path
    /// must be absolute so discovery and compilation resolve the same artifacts.
    /// Graphs with private control-flow bodies return only exact whole-graph
    /// offers, with no residual queries.
    pub fn query(
        graph: &Graph,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
    ) -> Result<Self> {
        Self::query_with_control(
            graph,
            weights,
            model_path,
            candidates,
            limits,
            PlacementControl::default(),
        )
    }

    /// Discover offers around preferred cuts that respect the active hard
    /// placement controls. Excluded providers are not queried, and an offer
    /// that disagrees with a pin cannot become a retained cut. A compatible
    /// residual of such an offer may still be discovered.
    /// Pins select top-level source nodes, not nodes inside private bodies.
    /// For graphs with private control-flow bodies, all selected pins must
    /// agree on one provider because offers cover the whole graph.
    ///
    /// Use the same controls when comparing the resulting covers. Discovery
    /// does not authorize or compile any cover. Admit memory separately.
    /// Non-default latency or KV preferences require a fixed assignment
    /// (all nodes pinned or one allowed provider).
    pub fn query_with_control(
        graph: &Graph,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
        control: PlacementControl,
    ) -> Result<Self> {
        Self::query_for_preparation(
            graph,
            weights,
            model_path,
            candidates,
            limits,
            control,
            crate::PreparationOptions::Fixed,
        )
    }

    pub(crate) fn query_for_preparation(
        graph: &Graph,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
        control: PlacementControl,
        preparation: crate::PreparationOptions,
    ) -> Result<Self> {
        let mut offers = Self::query_for_providers(
            Arc::new(graph.clone()),
            weights,
            model_path,
            candidates,
            limits,
            HostOfferConstraints::Resolve {
                control,
                shared_weights: None,
            },
            preparation,
            |_, _| true,
        )?;
        offers.populate_required_work()?;
        Ok(offers)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Discovery binds source, candidates, and preparation; a fixed assignment can omit providers that own no nodes"
    )]
    pub(crate) fn query_for_providers(
        source: Arc<Graph>,
        weights: Arc<WeightStore>,
        model_path: Option<&Path>,
        mut candidates: Vec<EpCandidate>,
        limits: &OnnxLoadLimits,
        constraints: HostOfferConstraints<'_>,
        preparation: crate::PreparationOptions,
        admits_members: impl Fn(EpId, &[NodeId]) -> bool,
    ) -> Result<Self> {
        validate_host_offer_path(model_path)?;
        let providers: Vec<_> = candidates
            .iter()
            .map(|candidate| ProviderPlacement {
                ep: candidate.ep,
                provider: candidate.provider.clone(),
            })
            .collect();
        let whole_graph_nodes = if source.subgraphs().is_empty() {
            validate_source_for_host_regions(&source, &providers, limits)?;
            None
        } else {
            validate_source_for_whole_host_region(&source, &providers, limits)?;
            // The installed compiler can have a larger budget than its
            // caller. Audit the complete tree before querying any issuer.
            validate_portable_host_calls(&source, limits)?;
            Some(source.nodes().keys().collect::<Vec<_>>())
        };
        let admission_nodes = whole_graph_nodes.as_deref().unwrap_or_default();
        let planner;
        let resolved;
        let (constraints, shared_weights, retry) = match constraints {
            HostOfferConstraints::Resolve {
                control,
                shared_weights,
            } => {
                planner = PlacementPlanner::new(candidates.clone()).with_control(control);
                resolved = planner.host_cover_constraints(&source)?;
                (&resolved, shared_weights, false)
            }
            HostOfferConstraints::Resolved(constraints) => (constraints, None, false),
            HostOfferConstraints::RetryPartialPins(constraints) => (constraints, None, true),
        };
        let reserve_pins = retry || constraints.pins_cover_source(source.num_nodes());
        let cache = source_view_cache(&source)?;
        let view = nxrt_ir::GraphView::new(&source, &cache);
        let ports = OrtGraphView::new(&view);
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let shape_cuts = std::cell::OnceCell::new();
        let mut offers = Vec::new();
        let mut preferred = Vec::<Partition>::new();
        let mut occupied = HashSet::new();
        for (mut provider, candidate) in providers.into_iter().zip(&mut candidates) {
            if !admits_members(provider.ep, admission_nodes)
                || constraints
                    .region_violation(provider.ep, admission_nodes)
                    .is_some()
            {
                continue;
            }
            if provider.provider.device_id().is_host_accessible()
                && provider.provider.host_region_compiler().is_none()
                && let Some(fork) = crate::session_build::compiled_host_fallback(
                    &provider.provider,
                    &weights,
                    limits,
                )?
            {
                candidate.provider = fork.clone();
                provider.provider = fork;
            }
            require_host_region_compiler(&provider)?;
            crate::session_build::attach_host_compiler(&provider.provider, shared_weights)?;
            let mut claims = SourceRegionClaim::query(
                provider.provider.as_ref(),
                &source,
                &resolver,
                model_path,
            )?;
            if whole_graph_nodes.is_some() {
                offers.extend(
                    claims
                        .into_iter()
                        .filter(|claim| claim.node_ids.len() == source.num_nodes())
                        .map(|claim| HostRegionOffer::new(&provider, claim, &ports))
                        .filter(|offer| offer.boundary == SourceBoundary::ExactWhole),
                );
                continue;
            }
            let retain_hints = !provider.provider.requires_exclusive_graph_claim()
                && occupied.len() < source.num_nodes();
            let mut pinned_elsewhere: Vec<_> = if retain_hints && reserve_pins {
                constraints
                    .nodes_pinned_elsewhere(provider.ep)
                    .filter(|id| !occupied.contains(id))
                    .collect()
            } else {
                Vec::new()
            };
            pinned_elsewhere.sort_unstable();
            let mut unavailable = Cow::Borrowed(&occupied);
            if !pinned_elsewhere.is_empty() {
                unavailable
                    .to_mut()
                    .extend(pinned_elsewhere.iter().copied());
            }
            let crosses_preferred = retain_hints
                && !occupied.is_empty()
                && claims.iter().any(|claim| {
                    claim.node_ids.iter().any(|id| occupied.contains(id))
                        && claim.node_ids.iter().any(|id| !occupied.contains(id))
                });
            let uncovered_pins = !crosses_preferred
                && retain_hints
                && reserve_pins
                && !unavailable.is_empty()
                && unavailable.len() < source.num_nodes()
                && {
                    let mut covered = unavailable.as_ref().clone();
                    for claim in &claims {
                        if claim.node_ids.iter().all(|id| !unavailable.contains(id))
                            && ports.classify_boundary(claim).is_closed()
                            && admits_members(provider.ep, &claim.node_ids)
                            && constraints
                                .region_violation(provider.ep, &claim.node_ids)
                                .is_none()
                            && shape_cuts
                                .get_or_init(|| HostShapeCuts::new(&source))
                                .validate(claim)
                                .is_ok()
                        {
                            covered.extend(claim.node_ids.iter().copied());
                        }
                    }
                    covered.len() < source.num_nodes()
                };
            if crosses_preferred || uncovered_pins {
                // Reserve pins as source singletons, not as executable offers
                // or requirements that the other providers fuse them together.
                let mut retained: Vec<_> =
                    preferred.iter().map(|part| part.nodes.as_slice()).collect();
                retained.extend(pinned_elsewhere.iter().map(std::slice::from_ref));
                let mut residual = SourceRegionClaim::query_with_retained_regions(
                    provider.provider.as_ref(),
                    &source,
                    &resolver,
                    model_path,
                    &retained,
                )?;
                let key = |claim: &SourceRegionClaim| {
                    let mut members = claim.node_ids.clone();
                    members.sort_unstable_by_key(|id| id.0);
                    (
                        members,
                        claim.input_values.clone(),
                        claim.output_values.clone(),
                    )
                };
                let mut issued = HashMap::<_, (Vec<NodeId>, HashSet<_>)>::new();
                let priced = preparation == crate::PreparationOptions::Fixed;
                for claim in &claims {
                    let (invocation, estimates) = issued
                        .entry(key(claim))
                        .or_insert_with(|| (claim.node_ids.clone(), HashSet::new()));
                    if priced && *invocation == claim.node_ids {
                        estimates.extend(claim.lowered_work.iter().cloned());
                    }
                }
                residual.retain(|claim| {
                    if claim.node_ids.iter().any(|id| unavailable.contains(id)) {
                        return false;
                    }
                    match issued.entry(key(claim)) {
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert((
                                claim.node_ids.clone(),
                                claim
                                    .lowered_work
                                    .iter()
                                    .filter(|_| priced)
                                    .cloned()
                                    .collect(),
                            ));
                            true
                        }
                        std::collections::hash_map::Entry::Occupied(mut entry) => {
                            let (invocation, estimates) = entry.get_mut();
                            // Retain the first invocation for this geometry.
                            // Different known prices are useful; neither a
                            // reordered invocation nor an unknown repeat is.
                            priced
                                && *invocation == claim.node_ids
                                && claim
                                    .lowered_work
                                    .as_ref()
                                    .is_some_and(|work| estimates.insert(Arc::clone(work)))
                        }
                    }
                });
                claims.extend(residual);
            }
            // An incompatible offer can request residual discovery but can
            // never be retained as a hint or need a lowered-work estimate.
            let start = offers.len();
            offers.extend(
                claims
                    .into_iter()
                    .filter(|claim| admits_members(provider.ep, &claim.node_ids))
                    .map(|claim| HostRegionOffer::new(&provider, claim, &ports)),
            );
            if retain_hints {
                let hints = offers[start..].iter().filter_map(|offer| {
                    let claim = offer.claim();
                    if !offer.boundary.is_closed()
                        || constraints.region_violation(provider.ep, &claim.node_ids).is_some()
                    {
                        return None;
                    }
                    if let Err(error) = shape_cuts
                        .get_or_init(|| HostShapeCuts::new(&source))
                        .validate(claim)
                    {
                        tracing::trace!(provider = provider.provider.name(), %error, "not retaining a Host discovery hint");
                        return None;
                    }
                    Some(claim)
                });
                for claim in select_closed_host_offers(&ports, &preferred, &occupied, hints, None)?
                {
                    occupied.extend(claim.node_ids.iter().copied());
                    preferred.push(compiled_host_partition(&provider, claim.clone(), None));
                }
            }
        }
        Ok(Self {
            source,
            weights,
            model_path: model_path.map(Path::to_path_buf),
            candidates,
            offers,
            limits: *limits,
            preparation,
            required_work_collected: false,
        })
    }

    pub(super) fn retry_around_partial_pins(
        &self,
        constraints: &crate::placement::CoverConstraints<'_>,
        admits_members: impl Fn(EpId, &[NodeId]) -> bool,
    ) -> Result<Self> {
        Self::query_for_providers(
            self.source.clone(),
            self.weights.clone(),
            self.model_path.as_deref(),
            self.candidates.clone(),
            &self.limits,
            HostOfferConstraints::RetryPartialPins(constraints),
            self.preparation,
            admits_members,
        )
    }

    fn populate_required_work(&mut self) -> Result<()> {
        if self.preparation == crate::PreparationOptions::Fixed {
            for offer in &mut self.offers {
                if offer.boundary.is_closed()
                    && offer.claim.lowered_work.is_none()
                    && validate_host_region_ports(
                        &self.source,
                        offer
                            .claim
                            .input_values
                            .iter()
                            .chain(&offer.claim.output_values)
                            .copied(),
                    )
                    .is_ok()
                {
                    let compiler = require_host_region_compiler(&offer.provider)?;
                    let work = compiler.required_host_work(&self.source, &offer.claim)?;
                    Arc::make_mut(&mut offer.claim).lowered_work = work;
                }
            }
        }
        self.required_work_collected = true;
        Ok(())
    }

    pub fn offers(&self) -> &[HostRegionOffer] {
        &self.offers
    }

    /// Drop partial offers from whole-program owners and return owners without a valid offer.
    pub(crate) fn retain_exact_whole_offers(&mut self, owners: &BTreeSet<EpId>) -> BTreeSet<EpId> {
        let shape_cuts = HostShapeCuts::new(&self.source);
        let mut missing = owners.clone();
        self.offers.retain(|offer| {
            let ep = offer.ep();
            if !owners.contains(&ep) {
                return true;
            }
            let admitted = offer.boundary == SourceBoundary::ExactWhole
                && shape_cuts.validate(&offer.claim).is_ok();
            if admitted {
                missing.remove(&ep);
            }
            admitted
        });
        missing
    }

    /// Keep a schedulable baseline for pinned nodes while allowing every
    /// unpinned node to be assigned independently. Pinned offers may be fused
    /// but must not consume any work whose owner is still open.
    pub(crate) fn independent_node_offers(
        &self,
        pinned: &HashMap<NodeId, (EpId, String)>,
    ) -> Result<Option<HostAssignmentBasis>> {
        let shape_cuts = HostShapeCuts::new(&self.source);
        let independent: HashSet<_> = self
            .offers
            .iter()
            .filter_map(|offer| {
                let [node] = offer.claim.node_ids.as_slice() else {
                    return None;
                };
                (offer.boundary.is_closed() && shape_cuts.validate(&offer.claim).is_ok())
                    .then_some((offer.ep(), *node))
            })
            .collect();
        if pinned
            .iter()
            .all(|(&node, &(ep, _))| independent.contains(&(ep, node)))
        {
            return Ok(Some(HostAssignmentBasis {
                independent,
                uses_fused_pins: false,
            }));
        }

        let mut by_node = HashMap::<_, Vec<_>>::new();
        let mut seen = HashSet::new();
        for offer in &self.offers {
            let claim = offer.claim.as_ref();
            if offer.boundary.is_closed()
                && claim
                    .node_ids
                    .iter()
                    .all(|id| pinned.get(id).is_some_and(|(ep, _)| *ep == offer.ep()))
                && shape_cuts.validate(claim).is_ok()
                && seen.insert((offer.ep(), host_invocation_key(claim)))
            {
                for &node in &claim.node_ids {
                    by_node.entry(node).or_default().push(claim);
                }
            }
        }
        if pinned.keys().any(|node| !by_node.contains_key(node)) {
            return Ok(None);
        }
        let nodes: Vec<_> = self
            .source
            .topological_order()?
            .into_iter()
            .filter(|node| pinned.contains_key(node))
            .collect();
        let cache = source_view_cache(&self.source)?;
        let view = nxrt_ir::GraphView::new(&self.source, &cache);
        let ports = OrtGraphView::new(&view);
        let mut covered = false;
        visit_disjoint_covers(
            &nodes,
            &by_node,
            |offer| &offer.node_ids,
            |_, _| true,
            |selected| {
                covered = ports.source_regions_are_schedulable(
                    selected.iter().map(|offer| offer.node_ids.as_slice()),
                );
                Ok(!covered)
            },
        )?;
        Ok(covered.then_some(HostAssignmentBasis {
            independent,
            uses_fused_pins: true,
        }))
    }
}
