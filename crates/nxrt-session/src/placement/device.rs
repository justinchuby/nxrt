//! Search whole owners before split Device/Host offers under the caller's pins.
use super::*;
use std::ops::ControlFlow;

pub(super) struct Source<'a> {
    pub(super) graph: &'a Graph,
    pub(super) pinned: &'a HashMap<NodeId, (EpId, String)>,
    pub(super) pinned_owners: &'a BTreeSet<EpId>,
    pub(super) plain: bool,
    pub(super) unprepared: bool,
}

fn pinned_live_functions(
    source: &Graph,
    pinned: &HashMap<NodeId, (EpId, String)>,
) -> Option<Vec<(NodeId, EpId)>> {
    if !crate::hetero::is_unprepared_region_source(source) {
        return None;
    }

    let calls = source
        .nodes()
        .iter()
        .filter(|(_, node)| {
            source
                .model_functions
                .contains_key(&nxrt_ir::ModelFunctionKey::from_node(node))
        })
        .map(|(id, _)| pinned.get(&id).map(|(ep, _)| (id, *ep)))
        .collect::<Option<Vec<_>>>()?;
    (!calls.is_empty()).then_some(calls)
}

// A retained call must be verified by its actual Device owner. The portable
// remainder shares one expansion budget, including calls nested in bodies.
fn admits_pinned_calls(
    source: &Graph,
    limits: &OnnxLoadLimits,
    calls: &[(NodeId, EpId)],
    device: &ProviderPlacement,
    fully_pinned: bool,
) -> Result<bool> {
    nxrt_loader::function_inline::IrFunctionExpansionBudget::new(limits).graph(source, 0)?;
    let retained: HashSet<_> = calls
        .iter()
        .filter_map(|&(id, ep)| (ep == device.ep).then_some(id))
        .collect();
    if !fully_pinned && retained.is_empty() {
        return Ok(false);
    }
    if retained.len() != calls.len() {
        match nxrt_executor::validate_portable_function_expansion_with_retained(
            source, limits, &retained,
        ) {
            Ok(()) => {}
            Err(
                error @ nxrt_executor::PreparationError::Load(nxrt_loader::LoaderError::LoadLimit {
                    ..
                }),
            ) if fully_pinned => return Err(error.into()),
            Err(error) => {
                tracing::trace!(%error, "leaving live function expansion to compatibility placement");
                return Ok(false);
            }
        }
    }
    Ok(retained.is_empty()
        || resident_device_plugin(device.provider.as_ref()).is_some_and(|plugin| {
            plugin.verifies_device_function_members(source, retained.iter().copied())
        }))
}

impl PlacementPlanner {
    /// Continue to Host discovery when no Device cohort applies. Break with
    /// a winner or with None when the caller must retry ordinary placement.
    pub(super) fn try_device_cover(
        &self,
        request: &CoverRequest<'_>,
        input: Source<'_>,
        can_compete: bool,
        caller_byte_ceilings: bool,
        fixed_budget_geometry: impl Fn() -> bool,
        analyses: &mut Option<HashMap<NodeId, NodeWorkloadAnalysis>>,
    ) -> Result<ControlFlow<Option<PricedRegionCover>>> {
        let &CoverRequest {
            limits,
            hard,
            effective_budgets,
            providers,
            context,
            weights,
        } = request;
        let Source {
            graph: source,
            pinned,
            pinned_owners,
            plain: plain_source,
            unprepared: unprepared_source,
        } = input;
        let fully_pinned = pinned.len() == source.num_nodes();
        let unpinned = pinned.is_empty();
        let whole_only = !source.subgraphs().is_empty();
        let fixed_device_ceiling = fully_pinned
            && (caller_byte_ceilings
                || pinned_owners
                    .iter()
                    .any(|ep| effective_budgets[ep].is_some()));
        let budgeted_device_cover = providers.iter().any(|slot| {
            resident_device_plugin(slot.provider.as_ref()).is_some()
                && if fully_pinned {
                    fixed_device_ceiling && pinned_owners.contains(&slot.ep)
                } else {
                    hard.allows_provider(slot.ep) && effective_budgets[&slot.ep].is_some()
                }
        }) && fixed_budget_geometry();
        let fits_pins = |host, device| pinned_owners.iter().all(|&ep| ep == host || ep == device);

        if caller_byte_ceilings && !budgeted_device_cover {
            return Ok(ControlFlow::Continue(()));
        }
        // Each Device must require closed offers. A CPU without a
        // compiler can lend its own context to a private compiler.
        let assigned: Vec<_> = providers
            .iter()
            .filter(|slot| {
                if fully_pinned {
                    pinned_owners.contains(&slot.ep)
                } else {
                    !hard.excluded.contains(&slot.ep)
                }
            })
            .collect();
        let closed_cohort = closed_device_cohort_host(assigned.iter().copied()).is_some();
        // Pin every live call before deciding which calls need portable
        // expansion and which must be retained by the Device. A complete
        // owner assignment does not replace that cumulative audit.
        let pinned_calls = (!whole_only
            && !unprepared_source
            && (!fully_pinned || closed_cohort)
            && hard.pins_use_source_node_ids())
        .then(|| pinned_live_functions(source, pinned))
        .flatten();
        let unpinned_portable_source = can_compete
            && !unprepared_source
            && !whole_only
            && unpinned
            && hard.pins_use_source_node_ids()
            && crate::hetero::is_unprepared_region_source(source);
        let region_only = !whole_only
            && closed_cohort
            && (unprepared_source || pinned_calls.is_some() || unpinned_portable_source);
        let defer_device_certification = unpinned && self.cost_model.is_none();

        if !region_only && !fully_pinned {
            return Ok(ControlFlow::Continue(()));
        }
        let Some(host) = governed_device_cohort_host(assigned.iter().copied()) else {
            return Ok(ControlFlow::Continue(()));
        };
        if !assigned.iter().all(|slot| {
            if budgeted_device_cover && slot.ep != host.ep {
                // The modeled ceiling can only reject offers. Actual
                // Device backing still requires governed admission.
                region_only && host_resources_match(slot.provider.as_ref(), context.resources)
            } else {
                !request.restricted_resources(slot.ep, slot.provider.as_ref())
            }
        }) {
            return Ok(ControlFlow::Continue(()));
        }
        let devices = assigned
            .iter()
            .copied()
            .filter(|slot| slot.ep != host.ep && fits_pins(host.ep, slot.ep));
        let Some(first_device) = devices.clone().next() else {
            return Ok(ControlFlow::Continue(()));
        };
        let functions_fit = if let Some(calls) = &pinned_calls {
            admits_pinned_calls(source, limits, calls, first_device, fully_pinned)?
        } else {
            !unpinned_portable_source
                || crate::hetero::host_source_fits_function_expansion_budget(source, limits)
        };
        if !functions_fit
            || (!defer_device_certification && !certify_governed_cover_devices(devices.clone())?)
        {
            return Ok(ControlFlow::Continue(()));
        }
        nxrt_loader::validate_native_source(source)?;
        let source_analyses =
            analyses.get_or_insert_with(|| analyze_graph(source, self.control.phase));
        let assignment = pinned.iter().map(|(&node, &(ep, _))| (node, ep)).collect();
        // Infer only missing owners for custom source. For a complete
        // custom assignment, keep clean decline on the compatibility path.
        let infer_owners = region_only && (!fully_pinned || plain_source);
        let mut assignment = if infer_owners {
            match crate::hetero::propagate_fixed_cut_pins(source, assignment) {
                Err(error @ SessionError::HeterogeneousExecutionUnsupported { .. })
                    if pinned_calls
                        .as_ref()
                        .is_some_and(|calls| calls.iter().any(|&(_, ep)| ep == host.ep)) =>
                {
                    tracing::trace!(%error, "leaving live function placement to compatibility placement");
                    return Ok(ControlFlow::Break(None));
                }
                result => result?,
            }
        } else {
            assignment
        };
        let unassigned: Vec<_> = if assignment.len() == source.num_nodes() {
            Vec::new()
        } else {
            source
                .nodes()
                .keys()
                .filter(|id| !assignment.contains_key(id))
                .collect()
        };
        let source = Arc::new(source.clone());
        let cover_budgets = if budgeted_device_cover {
            ModeledCoverBudgets::new(
                &source,
                assigned.iter().map(|slot| slot.ep),
                effective_budgets,
            )
        } else {
            ModeledCoverBudgets::default()
        };
        let mut budget_decline = None;
        let build = DeviceBuild {
            shared_weights: None,
            limits,
            model_path: context.model_path,
            preparation: context.preparation,
            log_growing_symbols: false,
            resources: context.resources.cloned(),
        };
        let check_hardware = |node: NodeId, ep: EpId| {
            let candidate = self
                .candidates
                .iter()
                .find(|candidate| candidate.ep == ep)
                .ok_or_else(|| format!("no hardware profile is registered for EpId({})", ep.0))?;
            match hardware_rejection(
                &source_analyses[&node],
                &candidate.hardware_profile,
                ShapeAdmission::StaticRegionPorts,
            ) {
                Some(reason) => Err(reason),
                None => Ok(()),
            }
        };
        let admits_hardware = |node, ep| check_hardware(node, ep).is_ok();
        // A verified portable call can still use the compatibility
        // path if a Device offer cleanly declines the inferred cover.
        let required = unprepared_source && infer_owners && unassigned.is_empty();
        if required {
            for (node, source_node) in source.nodes().iter() {
                let ep = assignment[&node];
                if let Err(reason) = check_hardware(node, ep) {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: format!(
                            "fixed Device/Host assignment cannot place source node #{} ({}) on EpId({}): {reason}; adjust the pins or choose a compatible provider",
                            node.0, source_node.op_type, ep.0,
                        ),
                    });
                }
            }
        }
        // Deduplicated initializer bytes and peak activation bytes
        // cannot decrease when a cover extends a fixed assignment.
        if !cover_budgets.owners.is_empty()
            && (required
                || assignment
                    .iter()
                    .all(|(&node, &ep)| admits_hardware(node, ep)))
            && let Some(decline) = cover_budgets.decline_required_assignment(
                || assignment.iter().map(|(&node, &ep)| (node, ep)),
                source_analyses,
            )
        {
            let provider = assigned
                .iter()
                .find(|slot| slot.ep == decline.ep)
                .expect("modeled budget belongs to an assigned provider");
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "The required Device/Host assignment already exceeds the modeled ceilings. {}",
                    decline.message(provider.provider.name()),
                ),
            });
        }
        // Visit whole-remainder owners in order. Only mixed admission
        // permits searching a Device's split alternatives with its Host.
        let whole = assigned.iter().copied().filter_map(|slot| {
            if slot.ep == host.ep {
                Some((Some(host.ep), first_device, DeviceHostTrialOrder::HostFirst))
            } else {
                fits_pins(host.ep, slot.ep).then_some((
                    Some(slot.ep),
                    slot,
                    DeviceHostTrialOrder::HostFirst,
                ))
            }
        });
        let splits = devices
            .clone()
            .filter(|_| can_compete)
            .map(|device| (None, device, DeviceHostTrialOrder::HostFirst));
        let compare = self.cost_model.is_some() && !unassigned.is_empty();
        let preferences = CoverPreferences::new(
            &self.control,
            &source,
            &unassigned,
            source_analyses,
            compare,
            fixed_budget_geometry,
        );
        // Preserve priority over all existing Host-first covers, not
        // just the current Device's alternatives.
        let recover_priority = can_compete && !unassigned.is_empty() && !compare;
        let recovery = devices
            .filter(|_| recover_priority)
            .map(|device| (None, device, DeviceHostTrialOrder::DeviceFirstOnly));
        let proposals = whole.chain(splits).chain(recovery);
        let mut best: Option<(HeterogeneousPlan, LoweredCoverCost, PreferenceRank)> = None;
        let mut priority = None;
        let mut host_work = MixedHostWorkCache::default();
        let mut host_fork = None;
        let mut certified_devices = BTreeSet::new();
        let mut priority_split_probes = HashMap::new();
        for (remainder, device, order) in
            proposals.take(if unassigned.is_empty() { 1 } else { usize::MAX })
        {
            for &node in &unassigned {
                if let Some(owner) = remainder {
                    assignment.insert(node, owner);
                } else {
                    assignment.remove(&node);
                }
            }
            if !required
                && !assignment
                    .iter()
                    .all(|(&node, &ep)| admits_hardware(node, ep))
            {
                continue;
            }
            // Every offer completing this assignment has the same
            // modeled footprint. A smaller split can still compete.
            if defer_device_certification
                && remainder == Some(device.ep)
                && let Some(&(_, ceiling)) = cover_budgets
                    .owners
                    .iter()
                    .find(|&&(ep, _)| ep == device.ep)
                && let Some(rejection) = cover_budgets.decline_owner(
                    device.ep,
                    ceiling,
                    assignment
                        .iter()
                        .filter_map(|(&node, &ep)| (ep == device.ep).then_some(node)),
                    source_analyses,
                )
            {
                budget_decline.get_or_insert(rejection);
                continue;
            }
            // Certify only Device proposals the priority search
            // reaches. A preferred Host winner needs no Device query.
            if defer_device_certification
                && remainder != Some(host.ep)
                && certified_devices.insert(device.ep)
                && !certify_governed_cover_devices(std::iter::once(device))?
            {
                // A soft preference can extend the search beyond the
                // priority winner. A clean decline cannot invalidate it.
                if best.is_some() {
                    break;
                }
                return Ok(ControlFlow::Break(None));
            }
            let mut admitted = false;
            // A preference may decide between unpriced alternatives.
            // For latency alone, even a launch-free Device region
            // needs a calibrated dispatch to beat a priced cover.
            let order = if compare
                && remainder.is_none()
                && (!best.as_ref().is_some_and(|(_, winner, rank)| {
                    winner.comparable_time().is_some() && !preferences.can_improve(rank)
                }) || self.can_price_device_dispatch(device)?)
            {
                DeviceHostTrialOrder::HostThenDevice
            } else {
                order
            };
            let mut proposal_probes = MAX_OPTIONAL_DEVICE_REGION_PROBES;
            let remaining = if recover_priority && remainder.is_none() {
                priority_split_probes
                    .entry(device.ep)
                    .or_insert(MAX_OPTIONAL_DEVICE_REGION_PROBES)
            } else {
                &mut proposal_probes
            };
            if matches!(order, DeviceHostTrialOrder::DeviceFirstOnly) && *remaining <= 1 {
                continue;
            }
            // Pin propagation fixed every owner; no remainder or
            // standalone alternative can repair a failed cut proof.
            let attempt = if required {
                crate::hetero::PinnedDeviceHostAssignment::Required(&assignment)
            } else if fully_pinned && region_only && (unprepared_source || pinned_calls.is_some()) {
                crate::hetero::PinnedDeviceHostAssignment::FixedTrial(&assignment)
            } else {
                crate::hetero::PinnedDeviceHostAssignment::Trial {
                    owners: &assignment,
                    order,
                }
            };
            // Keep a whole Device winner independent of CPU compiler
            // availability. Reuse one issuer for all Host proposals
            // so the work cache, selected claims and Compile agree.
            if host.provider.host_region_compiler().is_none()
                && host_fork.is_none()
                && (assignment.len() != source.num_nodes()
                    || assignment.values().any(|owner| *owner == host.ep))
            {
                let Some(compiler) =
                    crate::session_build::optional_host_compiler(&host.provider, weights, limits)?
                else {
                    if best.is_some() {
                        break;
                    }
                    return Ok(ControlFlow::Break(None));
                };
                validate_host_compiler_fork(host.ep, &host.provider, &compiler, context.resources)?;
                if let Some(group) = &self.shared_weight_group {
                    compiler.attach_shared_weight_group(group)?;
                }
                host_fork = Some(HostCompilerFork {
                    ep: host.ep,
                    registration: Arc::downgrade(&host.provider),
                    compiler,
                });
            }
            let keep_searching = SessionPlan::visit_pinned_device_host_covers(
                &source,
                weights,
                [host, device],
                host_fork.as_ref(),
                attempt,
                &build,
                remaining,
                admits_hardware,
                |mut plan| {
                    if !unassigned.is_empty()
                        && let Some(rejection) = cover_budgets.decline(&plan, source_analyses)
                    {
                        budget_decline.get_or_insert(rejection);
                        return Ok(DeviceCoverVisit::Decline);
                    }
                    admitted = true;
                    let mut cost = self.lowered_cover_cost(&source, &plan)?;
                    if compare && Self::can_complete_mixed_cost(&plan, &cost) {
                        plan.collect_mixed_host_work(&source, &mut host_work)?;
                        cost = self.lowered_cover_cost(&source, &plan)?;
                    }
                    let rank = preferences.rank(
                        &plan,
                        host.ep,
                        compare.then_some(&cost),
                        source_analyses,
                        effective_budgets,
                    );
                    priority.get_or_insert(rank);
                    if best
                        .as_ref()
                        .is_none_or(|(_, _, prior)| preferences.replacement(&rank, prior).is_some())
                    {
                        best = Some((plan, cost, rank));
                    }
                    Ok(
                        if best.as_ref().is_some_and(|(_, winner, rank)| {
                            preferences.can_improve(rank)
                                || (compare && winner.comparable_time().is_some())
                        }) {
                            DeviceCoverVisit::AcceptAndContinue
                        } else {
                            DeviceCoverVisit::AcceptAndStop
                        },
                    )
                },
            )?;
            if !admitted {
                tracing::trace!(
                    ep = ?remainder,
                    device_ep = device.ep.0,
                    "no admitted Device/Host cover for the current remainder"
                );
            }
            if !keep_searching {
                break;
            }
        }
        if let (Some((plan, cost, rank)), Some(first)) = (best, priority) {
            return Ok(ControlFlow::Break(Some(PricedRegionCover {
                plan,
                cost,
                analyses: std::mem::take(source_analyses),
                selection: preferences.selection(&rank, &first),
            })));
        }
        if let Some(decline) = budget_decline {
            let provider = assigned
                .iter()
                .find(|slot| slot.ep == decline.ep)
                .expect("modeled budget belongs to an assigned provider");
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: format!(
                    "No confirmed Device/Host cover fits the modeled ceilings. {}",
                    decline.message(provider.provider.name()),
                ),
            });
        }

        Ok(ControlFlow::Continue(()))
    }
}
