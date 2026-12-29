//! Validate Host sources and find disjoint completions around pinned cuts.

use super::*;

pub(super) fn require_host_region_compiler(
    slot: &ProviderPlacement,
) -> Result<&dyn nxrt_ep_api::HostRegionCompiler> {
    slot.provider
        .host_region_compiler()
        .filter(|_| slot.provider.device_id().is_host_accessible())
        .ok_or_else(|| SessionError::HeterogeneousExecutionUnsupported {
            placement_summary: format!(
                "provider '{}' cannot compile a selected Host region; choose a Host compiler with caller-owned boundaries",
                slot.provider.name(),
            ),
        })
}

pub(super) fn selected_host_partitions(
    providers: &[ProviderPlacement],
    selected: Vec<(EpId, SourceRegionClaim)>,
) -> Result<Vec<Partition>> {
    let mut regions = Vec::with_capacity(selected.len());
    for (ep, claim) in selected {
        let slot = providers.iter().find(|slot| slot.ep == ep).ok_or_else(|| {
            SessionError::Internal(format!("selected Host region refers to missing EpId({}); supply the provider that offered it", ep.0))
        })?;
        require_host_region_compiler(slot)?;
        regions.push(compiled_host_partition(slot, claim, None));
    }
    Ok(regions)
}

/// Private child graphs and lexical captures must stay with one compiler.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HostRegionScope {
    Splittable,
    Whole,
}

pub(super) fn validate_source_for_host_regions(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<HostRegionScope> {
    validate_region_source(graph, providers, limits)?;
    if graph.subgraphs().is_empty() {
        validate_host_split_boundary(graph)?;
        return Ok(HostRegionScope::Splittable);
    }
    validate_tensor_program_boundary(graph, TensorProgram::WholeHost)?;
    validate_immutable_initializer_inputs(graph)?;
    validate_host_region_ports(graph, source_ports_requiring_fixed_geometry(graph))?;
    Ok(HostRegionScope::Whole)
}

pub(crate) fn validate_host_split_boundary(graph: &Graph) -> Result<()> {
    validate_mixed_tensor_graph(graph)?;
    validate_static_values(graph, source_ports_requiring_fixed_geometry(graph))
}

pub(super) fn validate_region_source(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
) -> Result<()> {
    if providers.is_empty() {
        return Err(SessionError::Internal(
            "region planning requires at least one provider".into(),
        ));
    }
    let mut provider_ids = HashSet::with_capacity(providers.len());
    if let Some(duplicate) = providers.iter().find(|slot| !provider_ids.insert(slot.ep)) {
        return Err(SessionError::Internal(format!(
            "two providers use EpId({}); assign distinct IDs before selecting Host regions",
            duplicate.ep.0,
        )));
    }
    nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits).graph(graph, 0)?;
    graph.validate().map_err(|errors| {
        SessionError::Internal(format!(
            "invalid source graph for region placement: {errors:?}; repair the IR before planning"
        ))
    })
}

type HostCompletionCheck<'a> = dyn Fn(&[&SourceRegionClaim]) -> Result<()> + 'a;

pub(super) enum HostCompletion<'a> {
    IncompleteOnly(&'a HostCompletionCheck<'a>),
    ValidateGreedy(&'a HostCompletionCheck<'a>),
    RequireComplete(&'a HostCompletionCheck<'a>),
}

pub(super) fn validate_host_completion(
    graph: &Graph,
    provider: &ProviderPlacement,
    retained: &[Partition],
    candidate: &[&SourceRegionClaim],
) -> Result<()> {
    let tail: Vec<_> = candidate
        .iter()
        .map(|&offer| compiled_host_partition(provider, offer.clone(), None))
        .collect();
    validate_host_cover_shapes(graph, retained.iter().chain(&tail))
}

/// Score already checked boundaries. Keep membership and scheduling local
/// to this trial since the selected prefix may change during backtracking.
pub(super) fn select_closed_host_offers<'a>(
    view: &OrtGraphView<'_, '_>,
    retained: &[Partition],
    covered: &HashSet<NodeId>,
    offers: impl Iterator<Item = &'a SourceRegionClaim> + Clone,
    completion: Option<(&Graph, HostCompletion<'_>)>,
) -> Result<Vec<&'a SourceRegionClaim>> {
    let eligible = || {
        offers
            .clone()
            .filter(|offer| offer.node_ids.iter().all(|id| !covered.contains(id)))
    };
    let schedulable = |chosen: &[&SourceRegionClaim]| {
        view.source_regions_are_schedulable(
            retained
                .iter()
                .map(|region| region.nodes.as_slice())
                .chain(chosen.iter().map(|offer| offer.node_ids.as_slice())),
        )
    };
    // Disjoint offers normally all fit. Only pay for individual trials
    // when the combined batch would close a cycle.
    let mut occupied = HashSet::new();
    let mut skipped = false;
    let mut chosen: Vec<_> = eligible()
        .filter(|offer| {
            if offer.node_ids.iter().any(|id| occupied.contains(id)) {
                skipped = true;
                return false;
            }
            occupied.extend(offer.node_ids.iter().copied());
            true
        })
        .collect();
    if !chosen.is_empty() && !schedulable(&chosen) {
        skipped = true;
        chosen.clear();
        occupied.clear();
        for offer in eligible() {
            if offer.node_ids.iter().any(|id| occupied.contains(id)) {
                continue;
            }
            chosen.push(offer);
            if schedulable(&chosen) {
                occupied.extend(offer.node_ids.iter().copied());
            } else {
                chosen.pop();
            }
        }
    }

    // Keep earlier regions fixed while looking for another completion if
    // the greedy choice is incomplete or exposes incompatible geometry.
    if let Some((graph, completion)) = completion {
        let complete = covered.len() + occupied.len() == graph.num_nodes();
        let require_complete = matches!(completion, HostCompletion::RequireComplete(_));
        let validate_completion = match completion {
            HostCompletion::IncompleteOnly(_) if complete => return Ok(chosen),
            HostCompletion::IncompleteOnly(validate)
            | HostCompletion::ValidateGreedy(validate)
            | HostCompletion::RequireComplete(validate) => validate,
        };
        if complete {
            match validate_completion(&chosen) {
                Ok(()) => return Ok(chosen),
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                    tracing::trace!(%placement_summary, "declining the greedy Host completion");
                }
                Err(error) => return Err(error),
            }
        } else if !skipped {
            // All eligible offers were selected; there is no alternate
            // combination that can cover the missing nodes.
            return Ok(if require_complete { Vec::new() } else { chosen });
        }
        let mut by_node = HashMap::<_, Vec<_>>::new();
        let mut seen = HashSet::new();
        for offer in eligible().filter(|offer| seen.insert(host_invocation_key(offer))) {
            for &node in &offer.node_ids {
                by_node.entry(node).or_default().push(offer);
            }
        }
        if covered.len() + by_node.len() == graph.num_nodes() {
            let mut nodes = graph.topological_order()?;
            nodes.retain(|node| !covered.contains(node));
            let mut recovered = None;
            let limit_reached = visit_disjoint_covers(
                &nodes,
                &by_node,
                |offer| &offer.node_ids,
                |_, _| true,
                |candidate| {
                    if (complete && candidate == chosen.as_slice()) || !schedulable(candidate) {
                        return Ok(true);
                    }
                    match validate_completion(candidate) {
                        Ok(()) => {}
                        Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary,
                        }) => {
                            tracing::trace!(%placement_summary, "declining a Host completion");
                            return Ok(true);
                        }
                        Err(error) => return Err(error),
                    }
                    recovered = Some(candidate.to_vec());
                    Ok(false)
                },
            )?;
            if limit_reached {
                tracing::debug!(
                    remaining_nodes = nodes.len(),
                    "Host completion reached its trial limit"
                );
            }
            // Preserve the original candidate if no valid alternative exists
            // so the caller can report the original boundary error.
            if let Some(recovered) = recovered {
                return Ok(recovered);
            }
        }
        if require_complete {
            return Ok(Vec::new());
        }
    }
    Ok(chosen)
}

pub(super) fn source_view_cache(graph: &Graph) -> Result<GraphViewCache> {
    GraphViewCache::build(graph)
        .map_err(|error| SessionError::Internal(format!("graph view: {error}")))
}

pub(super) fn visit_pinned_host_cuts<'a>(
    ports: &OrtGraphView<'_, '_>,
    host: &ProviderPlacement,
    occupied: &HashSet<NodeId>,
    pins: &[NodeId],
    offers: &'a [SourceRegionClaim],
    mut visit: impl FnMut(Vec<Partition>) -> Result<bool>,
) -> Result<()> {
    let mut seen = HashSet::new();
    let eligible: Vec<_> = offers
        .iter()
        .filter(|claim| {
            claim.node_ids.iter().all(|node| !occupied.contains(node))
                && ports.classify_boundary(claim).is_exact()
        })
        // Match the complete-cover visitor: work estimates do not change
        // the invocation or the cuts submitted for Device confirmation.
        .filter(|claim| seen.insert(host_invocation_key(claim)))
        .collect();
    let mut tried = HashSet::new();
    let mut visit_once = |claims: &[&'a SourceRegionClaim]| {
        let mut key: Vec<_> = claims
            .iter()
            .map(|claim| host_invocation_key(claim))
            .collect();
        key.sort_unstable();
        if !tried.insert(key) {
            return Ok(true);
        }
        visit(
            claims
                .iter()
                .map(|&claim| compiled_host_partition(host, claim.clone(), None))
                .collect(),
        )
    };
    let mut by_node: HashMap<_, Vec<_>> = pins.iter().map(|&node| (node, Vec::new())).collect();
    for &offer in &eligible {
        for node in &offer.node_ids {
            if let Some(options) = by_node.get_mut(node) {
                options.push(offer);
            }
        }
    }
    if by_node.values().any(Vec::is_empty) {
        return Ok(());
    }
    let mut stopped = false;
    let limit_reached = visit_disjoint_covers(
        pins,
        &by_node,
        |offer| &offer.node_ids,
        |_, _| true,
        |offers| {
            if !ports.source_regions_are_schedulable(
                offers.iter().map(|offer| offer.node_ids.as_slice()),
            ) {
                return Ok(true);
            }
            let selected: Vec<_> = offers
                .iter()
                .map(|&claim| compiled_host_partition(host, claim.clone(), None))
                .collect();
            let mut covered = occupied.clone();
            covered.extend(selected.iter().flat_map(|part| part.nodes.iter().copied()));
            let optional = select_closed_host_offers(
                ports,
                &selected,
                &covered,
                eligible.iter().copied(),
                None,
            )?;
            let claims: Vec<_> = offers.iter().copied().chain(optional).collect();
            let keep_searching = visit_once(&claims)?;
            stopped = !keep_searching;
            Ok(keep_searching)
        },
    )?;
    if limit_reached {
        tracing::debug!(
            pins = pins.len(),
            "pinned Host cover reached its trial limit"
        );
    }
    if stopped {
        return Ok(());
    }

    // Keep the existing greedy extensions first. If none completes, consider
    // other Host offers or leave optional members for the exact Device complement.
    enum Choice<'a> {
        Host(&'a SourceRegionClaim),
        DeviceRemainder(NodeId),
    }
    impl Choice<'_> {
        fn members(&self) -> &[NodeId] {
            match self {
                Self::Host(claim) => &claim.node_ids,
                Self::DeviceRemainder(node) => std::slice::from_ref(node),
            }
        }
    }
    let optional: BTreeSet<_> = eligible
        .iter()
        .flat_map(|claim| claim.node_ids.iter().copied())
        .filter(|node| !by_node.contains_key(node))
        .collect();
    if optional.is_empty() {
        return Ok(());
    }
    let nodes: Vec<_> = pins.iter().chain(&optional).copied().collect();
    let choices: Vec<_> = eligible
        .into_iter()
        .map(Choice::Host)
        .chain(optional.into_iter().map(Choice::DeviceRemainder))
        .collect();
    let mut by_node: HashMap<_, Vec<_>> = HashMap::new();
    for choice in &choices {
        for &node in choice.members() {
            by_node.entry(node).or_default().push(choice);
        }
    }
    let limit_reached = visit_disjoint_covers(
        &nodes,
        &by_node,
        Choice::members,
        |_, _| true,
        |choices| {
            let claims: Vec<_> = choices
                .iter()
                .filter_map(|choice| match choice {
                    Choice::Host(claim) => Some(*claim),
                    Choice::DeviceRemainder(_) => None,
                })
                .collect();
            if !ports.source_regions_are_schedulable(
                claims.iter().map(|claim| claim.node_ids.as_slice()),
            ) {
                return Ok(true);
            }
            visit_once(&claims)
        },
    )?;
    if limit_reached {
        tracing::debug!(
            nodes = nodes.len(),
            "optional Host cover reached its trial limit"
        );
    }
    Ok(())
}
