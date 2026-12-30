//! Enumerate and admit candidate Device and Host covers.

use super::*;

/// The same cold inputs and prepared resource owners apply to every
/// candidate and every region in a Device cover.
pub(crate) struct DeviceBuild<'a> {
    pub(crate) shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    pub(crate) limits: &'a OnnxLoadLimits,
    pub(crate) model_path: Option<&'a Path>,
    pub(crate) preparation: crate::PreparationOptions,
    pub(crate) log_growing_symbols: bool,
    pub(crate) resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
}

impl<'a> DeviceBuild<'a> {
    pub(super) fn explicit(limits: &'a OnnxLoadLimits) -> Self {
        Self {
            limits,
            model_path: None,
            preparation: crate::PreparationOptions::Fixed,
            log_growing_symbols: false,
            resources: None,
            shared_weights: None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DeviceCoverPolicy {
    WholeDevice(EpId),
    DeviceOnly(EpId),
    SuppliedHostCompiler,
    AllowHostCompilerFork {
        host: EpId,
        device: EpId,
        optional: bool,
    },
}

impl DeviceCoverPolicy {
    pub(crate) fn validate_source(
        self,
        graph: &Graph,
        plugin: &crate::PluginExecutionProvider,
    ) -> Result<DeviceSourceGeometry> {
        // Session setup validates plugin context payloads before placement.
        // Only the intact primary may consume them. Public discovery and
        // even a single cut must reject a compiled context.
        if matches!(self, Self::WholeDevice(_)) {
            validate_tensor_program_boundary(graph, TensorProgram::RestoredDevice)?;
            validate_immutable_initializer_inputs(graph)?;
            validate_device_geometry(graph, plugin)
        } else {
            validate_device_source(graph, plugin)
        }
    }

    pub(crate) fn device_slot(self) -> EpId {
        match self {
            Self::WholeDevice(device)
            | Self::DeviceOnly(device)
            | Self::AllowHostCompilerFork { device, .. } => device,
            Self::SuppliedHostCompiler => EpId(1),
        }
    }

    pub(super) fn host_slot(self) -> EpId {
        match self {
            Self::AllowHostCompilerFork { host, .. } => host,
            // The private Host context must not share the assigned Device slot.
            _ => EpId(u32::from(self.device_slot() == EpId(0))),
        }
    }
}

/// Compiled offers and session builds share an exact graph. A borrowed
/// source can be planned without a snapshot until execution needs one.
pub(crate) enum RegionSource<'a> {
    Session(&'a Arc<Graph>),
    Borrowed(&'a Graph),
}

impl<'a> From<&'a Graph> for RegionSource<'a> {
    fn from(graph: &'a Graph) -> Self {
        Self::Borrowed(graph)
    }
}

impl<'a> From<&'a Arc<Graph>> for RegionSource<'a> {
    fn from(graph: &'a Arc<Graph>) -> Self {
        Self::Session(graph)
    }
}

impl RegionSource<'_> {
    pub(super) fn graph(&self) -> &Graph {
        match self {
            Self::Session(source) => source,
            Self::Borrowed(source) => source,
        }
    }

    pub(super) fn shared(&self) -> Option<Arc<Graph>> {
        match self {
            Self::Session(source) => Some(Arc::clone(source)),
            Self::Borrowed(_) => None,
        }
    }

    pub(super) fn retain(&self) -> Arc<Graph> {
        self.shared()
            .unwrap_or_else(|| Arc::new(self.graph().clone()))
    }
}

pub(super) enum DeviceSelection<'a> {
    Complete(DeviceRegionPorts, nxrt_ep_api::abi::PluginCompiledKernel),
    Batch {
        offers: Vec<StrictDeviceRegionOffer<'a>>,
        automatic: Option<AutomaticDeviceCoverDecline>,
    },
}

impl DeviceSelection<'_> {
    /// Kernel slots follow discovery order even when placement later
    /// reorders the partitions. A precompiled program occupies one slot.
    pub(super) fn ports(&self) -> impl Iterator<Item = &DeviceRegionPorts> {
        let (ready, pending) = match self {
            Self::Complete(ports, _) => (Some(ports), &[][..]),
            Self::Batch { offers, .. } => (None, offers.as_slice()),
        };
        ready
            .into_iter()
            .chain(pending.iter().map(|offer| &offer.admission().ports))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DeviceHostTrialOrder {
    HostFirst,
    HostThenDevice,
    DeviceFirstOnly,
}

pub(crate) enum DeviceCoverVisit {
    Decline,
    AcceptAndContinue,
    AcceptAndStop,
}

impl DeviceCoverVisit {
    pub(super) fn keep_searching(&self) -> bool {
        !matches!(self, Self::AcceptAndStop)
    }
}

#[cfg(test)]
impl From<bool> for DeviceCoverVisit {
    fn from(keep_searching: bool) -> Self {
        if keep_searching {
            Self::AcceptAndContinue
        } else {
            Self::AcceptAndStop
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PinnedDeviceHostAssignment<'a> {
    /// Pins fix every owner and there is no standalone alternative.
    Required(&'a HashMap<NodeId, EpId>),
    /// Pins fix every owner, but a clean decline can still use compatibility.
    FixedTrial(&'a HashMap<NodeId, EpId>),
    Trial {
        owners: &'a HashMap<NodeId, EpId>,
        order: DeviceHostTrialOrder,
    },
}

impl PinnedDeviceHostAssignment<'_> {
    fn admit_geometry<T>(self, result: Result<T>) -> Result<Option<T>> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if !matches!(self, Self::Required(_)) =>
            {
                tracing::trace!(%placement_summary, "declining trial Device/Host geometry");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}

pub(super) fn checked_device_proposal_members(
    ports: &OrtGraphView<'_, '_>,
    provider: &str,
    claims: &[SourceRegionClaim],
) -> Result<HashSet<NodeId>> {
    let mut members = HashSet::new();
    for claim in claims {
        if !ports.classify_boundary(claim).is_exact() {
            return Err(EpError::KernelFailed(format!(
                "provider '{provider}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                claim.node_ids,
            ))
            .into());
        }
        members.extend(claim.node_ids.iter().copied());
    }
    Ok(members)
}

type DeviceRegionKey = (Vec<NodeId>, Vec<ValueId>, Vec<ValueId>);
type ConfirmedDeviceCuts = HashMap<DeviceRegionKey, Arc<StrictDeviceAdmission>>;

fn device_region_key(claim: &SourceRegionClaim, inputs: Vec<ValueId>) -> DeviceRegionKey {
    let mut members = claim.node_ids.clone();
    members.sort_unstable();
    (members, inputs, claim.output_values.clone())
}

type MixedCoverKey = Vec<(EpId, Vec<NodeId>, Vec<ValueId>, Vec<ValueId>)>;

fn mixed_cover_key(plan: &HeterogeneousPlan) -> MixedCoverKey {
    plan.partitions
        .iter()
        .map(|part| {
            (
                part.ep,
                part.nodes.clone(),
                part.inputs.clone(),
                part.outputs.clone(),
            )
        })
        .collect()
}

/// A single ordered search first admits Device-only covers. If the caller
/// permits Host completion later, it resumes the same source claims. Keep
/// admission metadata only, never a resolver, graph projection or kernel.
pub(crate) enum DeviceSearch<'a> {
    Probe,
    Record(&'a mut Option<Box<OrderedDeviceOffers>>),
    Resume(&'a OrderedDeviceOffers),
}

pub(crate) struct OrderedDeviceOffers {
    pub(super) source: Weak<Graph>,
    pub(super) weights: Weak<WeightStore>,
    pub(super) device: Weak<dyn ExecutionProvider>,
    pub(super) slot: EpId,
    pub(super) model_path: Option<PathBuf>,
    pub(super) decline: String,
    // None means the first pass could probe only a whole program. An empty
    // batch means it searched for cuts and found none.
    pub(super) cuts: Option<OrderedCuts>,
}

pub(super) struct OrderedCuts {
    pub(super) initial_count: usize,
    pub(super) admissions: Vec<Arc<StrictDeviceAdmission>>,
}

impl OrderedDeviceOffers {
    pub(super) fn check(
        &self,
        source: &RegionSource<'_>,
        weights: &Arc<WeightStore>,
        device: &Arc<dyn ExecutionProvider>,
        policy: DeviceCoverPolicy,
        model_path: Option<&Path>,
    ) -> Result<()> {
        if !matches!(source, RegionSource::Session(graph) if self.source.ptr_eq(&Arc::downgrade(graph)))
            || !self.weights.ptr_eq(&Arc::downgrade(weights))
            || !self.device.ptr_eq(&Arc::downgrade(device))
            || self.slot != policy.device_slot()
            || self.model_path.as_deref() != model_path
            || !matches!(
                policy,
                DeviceCoverPolicy::AllowHostCompilerFork { optional: true, .. }
            )
        {
            return Err(SessionError::Internal(
                "ordered Device offers belong to a different source, registration or build. Repeat discovery with the original providers".into()
            ));
        }
        Ok(())
    }
}

pub(super) struct AutomaticDeviceCoverDecline {
    pub(super) whole_decline: EpError,
    pub(super) allow_no_cover: bool,
}

impl AutomaticDeviceCoverDecline {
    pub(super) fn reject<T>(&self, provider: &str, detail: &str) -> Result<Option<T>> {
        let reason = format!("{}; {detail}", self.whole_decline);
        if self.allow_no_cover {
            tracing::trace!(%reason, "declining automatic Device cover");
            Ok(None)
        } else {
            Err(SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
                    provider: provider.to_owned(),
                    reason,
                },
            ))
        }
    }
}

impl SessionPlan {
    pub(super) fn pinned_device_registration(
        slot: &ProviderPlacement,
    ) -> Result<Option<(&crate::PluginExecutionProvider, DeviceId, usize)>> {
        let Some(plugin) = slot
            .provider
            .as_any()
            .and_then(|provider| provider.downcast_ref::<crate::PluginExecutionProvider>())
        else {
            return Ok(None);
        };
        let Some(crate::plugin_provider::DevicePlacement::Governed(scratch)) =
            plugin.device_placement()?
        else {
            return Ok(None);
        };
        let Some(device) = plugin.region_device(DeviceCoverPolicy::DeviceOnly(slot.ep))? else {
            return Err(SessionError::Internal(format!(
                "governed provider '{}' lost its assigned ordinal; use the original Device registration",
                plugin.name(),
            )));
        };
        Ok(Some((plugin, device, scratch)))
    }

    /// Visit admitted covers without compiling. A false visitor result stops
    /// both recovery and the caller's remaining assignment proposals.
    #[allow(
        clippy::too_many_arguments,
        reason = "The caller shares the Device probe budget across priority phases"
    )]
    pub(crate) fn visit_pinned_device_host_covers<T: Into<DeviceCoverVisit>>(
        graph: &Arc<Graph>,
        weights: &Arc<WeightStore>,
        [registration, device]: [&ProviderPlacement; 2],
        host_fork: Option<&HostCompilerFork>,
        assignment: PinnedDeviceHostAssignment<'_>,
        build: &DeviceBuild<'_>,
        remaining: &mut usize,
        admits_hardware: impl Fn(NodeId, EpId) -> bool,
        mut visit: impl FnMut(HeterogeneousPlan) -> Result<T>,
    ) -> Result<bool> {
        let issuer;
        let host = if let Some(fork) = host_fork {
            if fork.ep != registration.ep
                || !fork
                    .registration
                    .ptr_eq(&Arc::downgrade(&registration.provider))
            {
                return Err(SessionError::Internal("Host compiler lost its registered owner during Device placement. Rebuild the cover from the original CPU registration".into()));
            }
            issuer = ProviderPlacement {
                ep: fork.ep,
                provider: fork.compiler.clone(),
            };
            &issuer
        } else {
            registration
        };
        let mut visit = |mut plan: HeterogeneousPlan| {
            if let Some(fork) = host_fork {
                plan.bind_host_compiler_forks(vec![fork.clone()]);
            }
            visit(plan).map(Into::into)
        };
        let (placement, require_complete_cover, trial_order) = match assignment {
            PinnedDeviceHostAssignment::Required(owners) => {
                (owners, true, DeviceHostTrialOrder::HostFirst)
            }
            PinnedDeviceHostAssignment::FixedTrial(owners) => {
                (owners, false, DeviceHostTrialOrder::HostFirst)
            }
            PinnedDeviceHostAssignment::Trial { owners, order } => (owners, false, order),
        };
        if host.provider.requires_exclusive_graph_claim() {
            return Ok(true);
        }
        if placement.len() == graph.num_nodes() && placement.values().all(|owner| *owner == host.ep)
        {
            // An all-Host assignment does not depend on any Device's
            // negotiation for independent Compile batches.
            let mut candidates = [host.clone()];
            return match OrderedHostSource::new(graph, weights, build.limits, build.model_path)
                .plan(&mut candidates, build.preparation, None)
            {
                Ok(Some(plan)) if plan.is_compiled_host_cover() => {
                    Ok(visit(plan)?.keep_searching())
                }
                Ok(_)
                | Err(
                    SessionError::UnsupportedOp { .. }
                    | SessionError::HeterogeneousExecutionUnsupported { .. },
                ) => Ok(true),
                Err(error) => Err(error),
            };
        }
        let Some((plugin, device_id, _)) = Self::pinned_device_registration(device)? else {
            return Ok(true);
        };
        if !Arc::ptr_eq(plugin.host_context(), &registration.provider) {
            return Ok(true);
        }
        let mut providers = [host.clone(), device.clone()];
        validate_region_source(graph, &providers, build.limits)?;
        let Some(geometry) = assignment.admit_geometry(
            Self::validate_device_host(host.provider.as_ref())
                .and_then(|()| validate_device_source(graph, plugin)),
        )?
        else {
            return Ok(true);
        };
        nxrt_loader::validate_native_operators(graph)?;
        let cache = source_view_cache(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let ports = OrtGraphView::new(&view);
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let allows_raw_members = |device_nodes: &HashSet<NodeId>| {
            let proposed_owner = |node| {
                if device_nodes.contains(&node) {
                    device.ep
                } else {
                    host.ep
                }
            };
            placement
                .iter()
                .all(|(&node, &ep)| proposed_owner(node) == ep)
                && graph
                    .nodes()
                    .keys()
                    .all(|node| admits_hardware(node, proposed_owner(node)))
        };
        let function_projection = std::cell::OnceCell::new();
        let discover = |claims: Vec<SourceRegionClaim>,
                        mut budget: Option<&mut usize>,
                        raw_candidates: bool|
         -> Result<Option<Vec<_>>> {
            let ports = claims
                .iter()
                .flat_map(|claim| claim.input_values.iter().chain(&claim.output_values))
                .copied();
            if budget.is_some() && !raw_candidates && !require_complete_cover {
                // This entire complement must be bindable. Unlike raw
                // recovery, we cannot drop a Device region from the batch.
                if let Err(reason) = StrictDeviceProbe::validate_static_ports(graph, ports) {
                    tracing::trace!(%reason, "declining unbindable Host-first Device complement");
                    return Ok(None);
                }
                if !graph.model_functions.is_empty()
                    && let Err(reason) = StrictDeviceProbe::validate_retained_functions(
                        function_projection
                            .get_or_init(|| plugin.device_proposal_projection(graph)),
                        claims
                            .iter()
                            .flat_map(|claim| claim.node_ids.iter().copied()),
                    )
                {
                    tracing::trace!(%reason, "declining Host-first Device complement with unverified functions");
                    return Ok(None);
                }
            } else if !raw_candidates
                && geometry.needs_cut_proof()
                && assignment
                    .admit_geometry(validate_static_values(graph, ports))?
                    .is_none()
            {
                return Ok(None);
            }
            let refine = !raw_candidates
                && placement.len() == graph.num_nodes()
                && (require_complete_cover
                    || matches!(assignment, PinnedDeviceHostAssignment::FixedTrial(_)));
            if refine && let Some(budget) = budget.as_deref_mut() {
                // The exact owned cuts already have one trial. Only finer
                // alternatives spend the optional search budget.
                return Ok(Some(plugin.pinned_device_cover_offers(
                    graph,
                    &resolver,
                    build.model_path,
                    claims,
                    require_complete_cover,
                    budget,
                )?));
            }
            let expected = claims.len();
            if let Some(budget) = budget.as_deref_mut() {
                // Bound the attempt before making any callbacks.
                let Some(remaining) = budget.checked_sub(expected) else {
                    tracing::trace!(
                        regions = expected,
                        "Device complement exceeds remaining probe budget"
                    );
                    return Ok(None);
                };
                *budget = remaining;
            }
            if raw_candidates {
                return Ok(Some(plugin.confirm_raw_device_candidates(
                    graph,
                    &resolver,
                    build.model_path,
                    claims,
                )?));
            }
            let offers = plugin.assigned_device_offers(
                graph,
                &resolver,
                build.model_path,
                claims,
                require_complete_cover,
            )?;
            if let Some(budget) = budget
                && offers.len() < expected
            {
                // Exact discovery stops at the first decline. Only its
                // accepted prefix and the declined cut consumed probes.
                *budget += expected - offers.len() - 1;
            }
            Ok(Some(offers))
        };
        let reuse_device_offers =
            matches!(trial_order, DeviceHostTrialOrder::HostThenDevice) && !placement.is_empty();
        let has_host_pins = placement.values().any(|&owner| owner == host.ep);
        let mut confirmed_cuts = HashMap::new();
        let mut declined_cuts = HashSet::new();
        let confirmed_key =
            |claim: &SourceRegionClaim| device_region_key(claim, claim.input_values.clone());
        let decline_key = |claim: &SourceRegionClaim| {
            device_region_key(
                claim,
                crate::plugin_provider::strict_device_runtime_inputs(graph, &claim.input_values)
                    .collect(),
            )
        };
        let mut confirm = |claims: Vec<SourceRegionClaim>,
                           host_regions: Option<Vec<Partition>>,
                           budget: Option<&mut usize>,
                           raw_candidates: bool,
                           confirmed: &mut ConfirmedDeviceCuts,
                           declined: &mut HashSet<DeviceRegionKey>|
         -> Result<Option<HeterogeneousPlan>> {
            // Exact confirmation preserves the proposed membership and ports,
            // so a bad Host-first cut need not spend a Device probe.
            let prechecked_geometry = if !require_complete_cover
                && geometry.needs_cut_proof()
                && let Some(regions) = host_regions.as_deref()
            {
                if assignment
                    .admit_geometry(validate_device_host_cut_shapes(
                        graph,
                        regions,
                        claims.iter(),
                    ))?
                    .is_none()
                {
                    return Ok(None);
                }
                true
            } else {
                false
            };
            let expected = claims.len();
            let offers = if reuse_device_offers || (raw_candidates && has_host_pins) {
                if !raw_candidates
                    && claims
                        .iter()
                        .any(|claim| declined.contains(&decline_key(claim)))
                {
                    return Ok(None);
                }
                let keys: Vec<_> = claims.iter().map(confirmed_key).collect();
                let unconfirmed: Vec<_> = claims
                    .into_iter()
                    .zip(&keys)
                    .filter_map(|(claim, key)| (!confirmed.contains_key(key)).then_some(claim))
                    .collect();
                if !unconfirmed.is_empty() {
                    let attempted: Vec<_> = unconfirmed
                        .iter()
                        .map(|claim| (confirmed_key(claim), decline_key(claim)))
                        .collect();
                    let Some(offers) = discover(unconfirmed, budget, raw_candidates)? else {
                        return Ok(None);
                    };
                    let accepted = offers.len();
                    confirmed.extend(offers.into_iter().map(|offer| {
                        (confirmed_key(offer.claim()), Arc::clone(offer.admission()))
                    }));
                    if raw_candidates {
                        // Raw discovery attempts every cut in the submitted batch.
                        // Missing admissions are clean declines, not skipped cuts.
                        declined.extend(attempted.into_iter().filter_map(|(key, rejected)| {
                            (!confirmed.contains_key(&key)).then_some(rejected)
                        }));
                    } else {
                        // Keep the accepted prefix even when the next cut
                        // declined. The untried suffix has no evidence.
                        if let Some((_, key)) = attempted.into_iter().nth(accepted) {
                            declined.insert(key);
                            return Ok(None);
                        }
                    }
                }
                let selected: Vec<_> = keys
                    .into_iter()
                    .filter_map(|key| {
                        confirmed.get(&key).map(|admission| {
                            StrictDeviceRegionOffer::from_selected_admission(
                                plugin,
                                graph,
                                &resolver,
                                Arc::clone(admission),
                            )
                        })
                    })
                    .collect();
                if !raw_candidates && selected.len() != expected {
                    return Err(SessionError::Internal(
                        "confirmed Device admissions no longer match their exact source cuts; query a fresh placement cover".into(),
                    ));
                }
                selected
            } else {
                let expected_members: usize = claims.iter().map(|claim| claim.node_ids.len()).sum();
                let Some(offers) = discover(claims, budget, raw_candidates)? else {
                    return Ok(None);
                };
                if !raw_candidates
                    && !require_complete_cover
                    && offers
                        .iter()
                        .map(|offer| offer.claim().node_ids.len())
                        .sum::<usize>()
                        != expected_members
                {
                    return Ok(None);
                }
                offers
            };
            if raw_candidates {
                let confirmed: HashSet<_> = offers
                    .iter()
                    .flat_map(|offer| offer.claim().node_ids.iter().copied())
                    .collect();
                if confirmed.is_empty()
                    || confirmed.len() == graph.num_nodes()
                    || !allows_raw_members(&confirmed)
                {
                    return Ok(None);
                }
            }
            let mut partitions = if let Some(regions) = host_regions {
                regions
            } else {
                let Some(regions) = Self::complete_device_cuts(
                    graph,
                    weights,
                    &mut providers,
                    &offers,
                    build,
                    DeviceCoverPolicy::SuppliedHostCompiler,
                    geometry.needs_cut_proof(),
                )?
                else {
                    if require_complete_cover {
                        return Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: format!(
                                "Host provider '{}' (EpId({})) offered no complete closed cover of the pinned Host remainder; adjust the pins or choose a compatible Host compiler",
                                host.provider.name(),
                                host.ep.0,
                            ),
                        });
                    }
                    return Ok(None);
                };
                regions
            };
            if !prechecked_geometry
                && geometry.needs_cut_proof()
                && assignment
                    .admit_geometry(validate_device_host_cut_shapes(
                        graph,
                        &partitions,
                        offers.iter().map(|offer| offer.claim()),
                    ))?
                    .is_none()
            {
                return Ok(None);
            }
            partitions.extend(offers.iter().map(|offer| {
                compiled_partition(
                    device,
                    Arc::clone(&offer.admission().ports.claim),
                    Some(graph),
                    device_id,
                    |selected| {
                        PartitionExecution::CompiledDevice(
                            selected,
                            DeviceRegionInputs::Admitted(Arc::clone(offer.admission())),
                        )
                    },
                )
            }));
            let mut plan = plan_selected_regions(graph, partitions)?;
            if placement
                .iter()
                .any(|(node, owner)| plan.node_placement.get(node) != Some(owner))
            {
                return Err(SessionError::Internal(
                    "selected Device/Host offers changed a pinned source assignment; supply closed offers that respect every pin".into(),
                ));
            }
            if !StrictDeviceRegionOffer::batch_stream_support(&offers)?
                && let Some(value) = synchronous_device_cut_resident_input(&plan, graph)?
            {
                if require_complete_cover {
                    return Err(SessionError::HeterogeneousExecutionUnsupported {
                        placement_summary: resident_device_stream_requirement(graph, value),
                    });
                }
                tracing::trace!(
                    value = value.0,
                    "declining pinned cover without a Device stream"
                );
                return Ok(None);
            }
            plan.host_model_path = build.model_path.map(Path::to_path_buf);
            plan.retain_host_discovery_context(weights, Some(build.preparation))?;
            plan.pinned_device_host_owner = Some(host.ep);
            Ok(Some(plan))
        };
        if placement.len() == graph.num_nodes() {
            let claims = ports
                .partition_selected_nodes(|index| {
                    placement.get(&view.node_id(index)) == Some(&device.ep)
                })
                .into_iter()
                .map(SourceRegionClaim::from)
                .collect();
            return match confirm(
                claims,
                None,
                (!matches!(assignment, PinnedDeviceHostAssignment::Trial { .. }))
                    .then_some(remaining),
                false,
                &mut confirmed_cuts,
                &mut declined_cuts,
            )? {
                Some(plan) => Ok(visit(plan)?.keep_searching()),
                None => Ok(true),
            };
        }

        let mut keep_searching = true;
        let mut admitted_host_first = false;
        let mut visited_covers = HashSet::new();
        if !matches!(trial_order, DeviceHostTrialOrder::DeviceFirstOnly) {
            #[cfg(test)]
            HOST_FIRST_SPLIT_QUERIES.set(HOST_FIRST_SPLIT_QUERIES.get() + 1);
            // Reserve members without imposing a Device region boundary.
            let pinned_device: Vec<_> = view
                .nodes()
                .map(|index| view.node_id(index))
                .filter(|node| placement.get(node) == Some(&device.ep))
                .collect();
            let retained: Vec<_> = pinned_device.iter().map(std::slice::from_ref).collect();
            let occupied = pinned_device.iter().copied().collect();
            let pinned_host: Vec<_> = view
                .nodes()
                .map(|index| view.node_id(index))
                .filter(|node| placement.get(node) == Some(&host.ep))
                .collect();
            let offers = Self::query_host_cut_offers(graph, weights, host, &retained, build)?;
            visit_pinned_host_cuts(&ports, host, &occupied, &pinned_host, &offers, |regions| {
                if regions.is_empty() {
                    // Empty Host selection would repeat the all-Device proposal.
                    return Ok(true);
                }
                let retained: Vec<_> = regions.iter().map(|part| part.nodes.as_slice()).collect();
                let claims =
                    crate::plugin_provider::propose_remaining_device_regions(&ports, &retained)?;
                if claims.is_empty() {
                    // The all-Host assignment was already offered separately.
                    return Ok(true);
                }
                if regions
                    .iter()
                    .flat_map(|part| part.nodes.iter().copied())
                    .any(|node| !admits_hardware(node, host.ep))
                    || claims
                        .iter()
                        .flat_map(|claim| claim.node_ids.iter().copied())
                        .any(|node| !admits_hardware(node, device.ep))
                {
                    tracing::trace!("declining split remainder outside a hardware profile");
                    return Ok(true);
                }
                if let Some(plan) = confirm(
                    claims,
                    Some(regions),
                    Some(&mut *remaining),
                    false,
                    &mut confirmed_cuts,
                    &mut declined_cuts,
                )? {
                    if matches!(trial_order, DeviceHostTrialOrder::HostThenDevice) {
                        visited_covers.insert(mixed_cover_key(&plan));
                    }
                    let outcome = visit(plan)?;
                    admitted_host_first |= !matches!(outcome, DeviceCoverVisit::Decline);
                    keep_searching = outcome.keep_searching();
                    if !keep_searching {
                        return Ok(false);
                    }
                }
                if *remaining == 0 {
                    tracing::debug!("split remainder exhausted the Device probe budget");
                }
                Ok(*remaining != 0)
            })?;
        }
        let probe_device_first = match trial_order {
            DeviceHostTrialOrder::HostFirst => false,
            DeviceHostTrialOrder::HostThenDevice => !admitted_host_first || reuse_device_offers,
            DeviceHostTrialOrder::DeviceFirstOnly => true,
        };
        if keep_searching && probe_device_first && *remaining > usize::from(!reuse_device_offers) {
            // Pins constrain ownership, not the extent of the Device
            // proposal. A Host-only pin can leave an unpinned Host tail.
            *remaining -= 1;
            #[cfg(test)]
            OPTIONAL_DEVICE_FIRST_PROBES.set(OPTIONAL_DEVICE_FIRST_PROBES.get() + 1);
            let (projection, claims) =
                plugin.source_device_candidates(graph, &resolver, build.model_path)?;
            let overlaps_host_pin = has_host_pins
                && claims.iter().any(|claim| {
                    claim
                        .node_ids
                        .iter()
                        .any(|id| placement.get(id) == Some(&host.ep))
                });
            let requires_device =
                |node| placement.get(&node) == Some(&device.ep) || !admits_hardware(node, host.ep);
            let required_on_device =
                |claim: &SourceRegionClaim| claim.node_ids.iter().copied().any(requires_device);
            let raw_rejection = |claim: &SourceRegionClaim, declined: &HashSet<DeviceRegionKey>| {
                if !declined.is_empty() && declined.contains(&decline_key(claim)) {
                    Some("Device offer already declined exact confirmation".into())
                } else if claim.node_ids.iter().any(|node| {
                    placement.get(node) == Some(&host.ep) || !admits_hardware(*node, device.ep)
                }) {
                    Some("Device offer conflicts with a Host pin or hardware constraint".into())
                } else {
                    // Pinned region placement only admits governed static registrations.
                    crate::plugin_provider::validate_static_device_source_offer(&projection, claim)
                        .err()
                        .map(|error| error.to_string())
                }
            };
            let mut submit_raw = |mut claims: Vec<SourceRegionClaim>,
                                  remaining: &mut usize,
                                  confirmed_cuts: &mut ConfirmedDeviceCuts,
                                  declined_cuts: &mut HashSet<DeviceRegionKey>|
             -> Result<Option<HeterogeneousPlan>> {
                let mut device_nodes =
                    checked_device_proposal_members(&ports, plugin.name(), &claims)?;
                claims.retain(|claim| {
                    if let Some(reason) = raw_rejection(claim, declined_cuts) {
                        tracing::trace!(%reason, "leaving the ineligible Device proposal to Host");
                        // Raw offers are indivisible. Removing a hint does not
                        // authorize a split of its members.
                        for node in &claim.node_ids {
                            device_nodes.remove(node);
                        }
                        false
                    } else {
                        true
                    }
                });
                let needs_probe = |claim: &SourceRegionClaim| {
                    confirmed_cuts.is_empty() || !confirmed_cuts.contains_key(&confirmed_key(claim))
                };
                if claims.iter().filter(|claim| needs_probe(claim)).count() > *remaining {
                    let required = claims
                        .iter()
                        .filter(|claim| needs_probe(claim) && required_on_device(claim))
                        .count();
                    let Some(mut optional) = remaining.checked_sub(required) else {
                        tracing::trace!(
                            required,
                            "required Device offers exceed remaining probe budget"
                        );
                        return Ok(None);
                    };
                    // Preserve provider order among admitted offers, but reserve
                    // enough confirmations for every forced Device assignment.
                    claims.retain(|claim| {
                        if !needs_probe(claim) || required_on_device(claim) {
                            return true;
                        }
                        if optional > 0 {
                            optional -= 1;
                            return true;
                        }
                        for node in &claim.node_ids {
                            device_nodes.remove(node);
                        }
                        false
                    });
                }
                // A full union can leave a Host remainder only when it contains
                // independent offers and at least one declines confirmation.
                if claims.is_empty()
                    || (device_nodes.len() == graph.num_nodes() && claims.len() == 1)
                    || !allows_raw_members(&device_nodes)
                {
                    return Ok(None);
                }
                confirm(
                    claims,
                    None,
                    Some(remaining),
                    true,
                    confirmed_cuts,
                    declined_cuts,
                )
            };
            if let Some(plan) =
                submit_raw(claims, remaining, &mut confirmed_cuts, &mut declined_cuts)?
                && visited_covers.insert(mixed_cover_key(&plan))
            {
                let outcome = visit(plan)?;
                if !matches!(outcome, DeviceCoverVisit::Decline) {
                    return Ok(outcome.keep_searching());
                }
            }
            if overlaps_host_pin && !admitted_host_first && *remaining > 1 {
                let pinned_host: Vec<_> = view
                    .nodes()
                    .map(|index| view.node_id(index))
                    .filter(|node| placement.get(node) == Some(&host.ep))
                    .collect();
                if !pinned_host.is_empty() {
                    // A provider can offer a different cut when the Host
                    // pins are absent. They are reservations, not claims.
                    let retained: Vec<_> = pinned_host.iter().map(std::slice::from_ref).collect();
                    let claims = plugin.source_device_remainder_candidates(
                        graph,
                        &resolver,
                        build.model_path,
                        &retained,
                        crate::plugin_provider::DeviceRemainderBudget {
                            remaining,
                            requires_device: &requires_device,
                            needs_confirmation: &|claim| {
                                (confirmed_cuts.is_empty()
                                    || !confirmed_cuts.contains_key(&confirmed_key(claim)))
                                    && raw_rejection(claim, &declined_cuts).is_none()
                            },
                        },
                    )?;
                    if let Some(plan) =
                        submit_raw(claims, remaining, &mut confirmed_cuts, &mut declined_cuts)?
                        && visited_covers.insert(mixed_cover_key(&plan))
                    {
                        return Ok(visit(plan)?.keep_searching());
                    }
                }
            }
        }
        Ok(keep_searching)
    }
}
