//! Compile accepted Device cuts and complete their Host regions.

use super::*;

impl SessionPlan {
    pub(crate) fn compile_pinned_device_host_cover(
        mut plan: HeterogeneousPlan,
        weights: &Arc<WeightStore>,
        slots: &[ProviderPlacement],
        build: &DeviceBuild<'_>,
    ) -> Result<Self> {
        let stale = || {
            SessionError::Internal(
            "pinned Device/Host cover lost its source, providers or initializer context; replan with the original selected offers"
                .into(),
        )
        };
        let source = plan.legalized_graph.clone().ok_or_else(stale)?;
        let graph = source.as_ref();
        if !plan
            .host_offer_weights
            .as_ref()
            .is_some_and(|owner| owner.ptr_eq(&Arc::downgrade(weights)))
            || plan.host_preparation != Some(build.preparation)
            || plan.host_model_path.as_deref() != build.model_path
        {
            return Err(stale());
        }
        let slot_for = |ep| slots.iter().find(|slot| slot.ep == ep).cloned();
        let device_ep = plan
            .partitions
            .iter()
            .find(|part| part.is_compiled_device())
            .ok_or_else(stale)?
            .ep;
        let device = slot_for(device_ep).ok_or_else(stale)?;
        let host =
            slot_for(plan.pinned_device_host_owner.take().ok_or_else(stale)?).ok_or_else(stale)?;
        let (plugin, device_id, scratch) =
            Self::pinned_device_registration(&device)?.ok_or_else(stale)?;
        if !Arc::ptr_eq(plugin.host_context(), &host.provider) {
            return Err(stale());
        }
        Self::validate_device_host(host.provider.as_ref())?;
        // The first registered provider can be excluded. Bind mappings
        // against the selected publication owner before any Compile.
        let build = DeviceBuild {
            resources: crate::executor::bind_execution_resources(
                host.provider.as_ref(),
                weights,
                build.resources.as_ref(),
            )?,
            shared_weights: build.shared_weights.clone(),
            ..*build
        };
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let mut offers = Vec::new();
        // Keep the chosen graph, cuts, transfer schedule and their order.
        let host_issuer = plan
            .host_execution_provider(host.ep, &host.provider)?
            .clone();
        // Rebind the selected admissions only after checking their issuers.
        for region in &mut plan.partitions {
            if region.ep == device.ep && region.device == device_id {
                region
                    .selected_source_offer(graph, &device.provider)?
                    .ok_or_else(stale)?;
                let PartitionExecution::CompiledDevice(selected, inputs) = &mut region.execution
                else {
                    return Err(stale());
                };
                let DeviceRegionInputs::Admitted(admission) = inputs else {
                    return Err(stale());
                };
                if !Arc::ptr_eq(&selected.claim, &admission.ports.claim) {
                    return Err(stale());
                }
                let slot = DeviceKernelSlot(offers.len());
                offers.push(StrictDeviceRegionOffer::from_selected_admission(
                    plugin,
                    graph,
                    &resolver,
                    Arc::clone(admission),
                ));
                *inputs =
                    DeviceRegionInputs::Bound(slot, Arc::clone(&admission.ports.runtime_inputs));
            } else if matches!(region.execution, PartitionExecution::CompiledHost(_))
                && region.ep == host.ep
            {
                region
                    .selected_source_offer(graph, &host_issuer)?
                    .ok_or_else(stale)?;
            } else {
                return Err(stale());
            }
        }
        // SAFETY: pinned_device_registration proved the governed image
        // certifies repeated Compile, and the original source cuts are closed.
        unsafe {
            Self::compile_planned_cover(
                plan,
                weights,
                &[host.clone(), device.clone()],
                &host.provider,
                device_id,
                DeviceSelection::Batch {
                    offers,
                    automatic: None,
                },
                scratch,
                &build,
            )?
            .ok_or_else(stale)
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The session supplies its existing provider and preparation policies without changing default explicit-cover behavior"
    )]
    pub(crate) unsafe fn build_automatic_for_session(
        source: RegionSource<'_>,
        weights: &Arc<WeightStore>,
        host: Arc<dyn ExecutionProvider>,
        device: Arc<dyn ExecutionProvider>,
        scratch_bytes_per_region: usize,
        build: &DeviceBuild<'_>,
        policy: DeviceCoverPolicy,
        search: DeviceSearch<'_>,
    ) -> Result<Option<Self>> {
        let graph = source.graph();
        let limits = build.limits;
        let model_path = build.model_path;
        let plugin = device
            .as_any()
            .and_then(|provider| provider.downcast_ref::<crate::PluginExecutionProvider>())
            .ok_or_else(|| SessionError::Internal(format!(
                "provider '{}' is not a Native Device plugin; select a compatible governed plugin", device.name(),
            )))?;
        // Host discovery may replace the compiler slot with a private
        // fork. The session's allocation owner remains the supplied Host.
        let (mut providers, device_id) =
            Self::device_cover_providers(host.clone(), device.clone(), plugin, policy)?;
        let geometry = match validate_region_source(graph, &providers, limits)
            .and_then(|()| policy.validate_source(graph, plugin))
        {
            Ok(geometry) => geometry,
            Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) => {
                tracing::trace!(%placement_summary, "declining automatic Device cover");
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let permit_cuts = geometry.permits_cuts(plugin.is_governed_static_device());
        use crate::plugin_provider::{DeviceOffers, WholeDeviceAdmission};
        let previous = if let DeviceSearch::Resume(saved) = &search {
            saved.check(&source, weights, &device, policy, model_path)?;
            Some(*saved)
        } else {
            None
        };
        let rebind = |admission: &Arc<StrictDeviceAdmission>| {
            StrictDeviceRegionOffer::from_selected_admission(
                plugin,
                graph,
                &resolver,
                Arc::clone(admission),
            )
        };
        let retained = previous
            .filter(|_| permit_cuts)
            .and_then(|saved| saved.cuts.as_ref());
        let candidates = match (previous, retained) {
            (Some(saved), Some(cuts)) => DeviceOffers::Cuts {
                whole_decline: EpError::DeviceClaimDeclined(saved.decline.clone()),
                offers: cuts.admissions[..cuts.initial_count]
                    .iter()
                    .map(rebind)
                    .collect(),
                retry: None,
            },
            _ => plugin.automatic_device_offers(
                graph,
                &resolver,
                model_path,
                policy,
                permit_cuts,
                previous.map_or(WholeDeviceAdmission::Probe, |saved| {
                    WholeDeviceAdmission::PreviousDecline(&saved.decline)
                }),
            )?,
        };
        let (offers, partitions, context) = match candidates {
            DeviceOffers::Whole {
                ports,
                kernel,
                context,
            } => (
                DeviceSelection::Complete(ports, kernel),
                Vec::new(),
                context,
            ),
            DeviceOffers::Cuts {
                mut offers,
                whole_decline,
                retry,
            } => {
                let decline = AutomaticDeviceCoverDecline {
                    whole_decline,
                    allow_no_cover: matches!(
                        policy,
                        DeviceCoverPolicy::SuppliedHostCompiler
                            | DeviceCoverPolicy::AllowHostCompilerFork { optional: true, .. }
                    ),
                };
                let mut completion = Self::complete_device_cuts(
                    graph,
                    weights,
                    &mut providers,
                    &offers,
                    build,
                    policy,
                    geometry.needs_cut_proof(),
                )?;
                let initial_count = offers.len();
                if completion.is_none() {
                    // Give the initial cuts the same chance at Host completion
                    // as fresh discovery before introducing narrower remainders.
                    let refined = if let Some(cuts) = retained {
                        cuts.admissions[cuts.initial_count..]
                            .iter()
                            .map(rebind)
                            .collect()
                    } else if let Some(retry) = retry {
                        plugin.refine_automatic_device_remainders(
                            graph, &resolver, model_path, &offers, retry,
                        )?
                    } else {
                        Vec::new()
                    };
                    if !refined.is_empty() {
                        offers.extend(refined);
                        let retry_policy =
                            if matches!(policy, DeviceCoverPolicy::AllowHostCompilerFork { .. })
                                && providers[0].provider.host_region_compiler().is_some()
                            {
                                DeviceCoverPolicy::SuppliedHostCompiler
                            } else {
                                policy
                            };
                        completion = Self::complete_device_cuts(
                            graph,
                            weights,
                            &mut providers,
                            &offers,
                            build,
                            retry_policy,
                            geometry.needs_cut_proof(),
                        )?;
                    }
                }
                if let DeviceSearch::Record(record) = search
                    && let RegionSource::Session(source) = &source
                    && let EpError::DeviceClaimDeclined(reason) = &decline.whole_decline
                {
                    *record = Some(Box::new(OrderedDeviceOffers {
                        source: Arc::downgrade(source),
                        weights: Arc::downgrade(weights),
                        device: Arc::downgrade(&device),
                        slot: policy.device_slot(),
                        model_path: model_path.map(Path::to_path_buf),
                        decline: reason.clone(),
                        cuts: (permit_cuts && matches!(policy, DeviceCoverPolicy::DeviceOnly(_)))
                            .then(|| OrderedCuts {
                                initial_count,
                                admissions: offers
                                    .iter()
                                    .map(|offer| Arc::clone(offer.admission()))
                                    .collect(),
                            }),
                    }));
                }
                let Some(partitions) = completion else {
                    let recovery = if !permit_cuts {
                        "This geometry requires a complete Device program; specialize the source dimensions before selecting cuts or use a compatible whole provider"
                    } else if geometry.needs_cut_proof() {
                        "Keep unresolved shapes private behind fixed cut ports or select a whole provider"
                    } else if matches!(policy, DeviceCoverPolicy::DeviceOnly(_)) {
                        "This candidate cannot use Host completion; select a provider or profile that covers the graph on Device"
                    } else {
                        "Select a provider that covers the graph or configure a compatible Host compiler"
                    };
                    return decline.reject(
                        plugin.name(),
                        &format!("No permitted region cover was found. {recovery}"),
                    );
                };
                if geometry.needs_cut_proof() {
                    match validate_device_host_cut_shapes(
                        graph,
                        &partitions,
                        offers.iter().map(|offer| offer.claim()),
                    ) {
                        Ok(()) => {}
                        Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary,
                        }) => {
                            return decline.reject(plugin.name(), &placement_summary);
                        }
                        Err(error) => return Err(error),
                    }
                }
                (
                    DeviceSelection::Batch {
                        offers,
                        automatic: Some(decline),
                    },
                    partitions,
                    None,
                )
            }
        };
        // SAFETY: only a split uses repeated Compile, certified by the caller.
        let plan = unsafe {
            Self::compile_cover(
                &source,
                weights,
                &providers,
                &host,
                device_id,
                partitions,
                offers,
                scratch_bytes_per_region,
                build,
            )
        }?;
        if plan.is_some()
            && let Some(context) = context
        {
            context.publish(graph, Some(&resolver), model_path)?;
        }
        Ok(plan)
    }

    /// Complete disjoint Device cuts with Host claims only where needed.
    /// An empty Host list is a valid cover. None means the source is uncovered.
    pub(super) fn complete_device_cuts(
        graph: &Graph,
        weights: &Arc<WeightStore>,
        providers: &mut [ProviderPlacement; 2],
        offers: &[crate::plugin_interop::StrictDeviceRegionOffer<'_>],
        build: &DeviceBuild<'_>,
        policy: DeviceCoverPolicy,
        needs_cut_proof: bool,
    ) -> Result<Option<Vec<Partition>>> {
        let occupied: HashSet<_> = offers
            .iter()
            .flat_map(|offer| offer.claim().node_ids.iter().copied())
            .collect();
        if occupied.is_empty() {
            return Ok(None);
        }
        if occupied.len() == graph.num_nodes() {
            return Ok(Some(Vec::new()));
        }
        match policy {
            DeviceCoverPolicy::WholeDevice(_) | DeviceCoverPolicy::DeviceOnly(_) => {
                return Ok(None);
            }
            DeviceCoverPolicy::SuppliedHostCompiler => {}
            DeviceCoverPolicy::AllowHostCompilerFork { .. } => {
                let Some(compiler) = crate::session_build::compiled_host_fallback(
                    &providers[0].provider,
                    weights,
                    build.limits,
                )?
                else {
                    return Ok(None);
                };
                crate::session_build::attach_host_compiler(
                    &compiler,
                    build.shared_weights.as_deref(),
                )?;
                providers[0].provider = compiler;
            }
        }
        let retained_members: Vec<_> = offers
            .iter()
            .map(|offer| offer.claim().node_ids.as_slice())
            .collect();
        let host_offers =
            Self::query_host_cut_offers(graph, weights, &providers[0], &retained_members, build)?;
        let cache = source_view_cache(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let ports = OrtGraphView::new(&view);
        let retained: Vec<_> = offers
            .iter()
            .map(|offer| partition_from_offer(&providers[1], offer.claim().clone()))
            .collect();
        let exact = || {
            host_offers
                .iter()
                .filter(|offer| ports.classify_boundary(offer).is_exact())
        };
        let complete = |selected: &[&SourceRegionClaim]| {
            occupied.len()
                + selected
                    .iter()
                    .map(|claim| claim.node_ids.len())
                    .sum::<usize>()
                == graph.num_nodes()
        };
        let validate_completion = |candidate: &[&SourceRegionClaim]| {
            validate_region_shape_relations(
                graph,
                retained_members
                    .iter()
                    .copied()
                    .chain(candidate.iter().map(|claim| claim.node_ids.as_slice())),
                "selected",
            )
        };
        let mut rejected_shape = false;
        let mut selected = Vec::new();
        if needs_cut_proof {
            let shape_cuts = HostShapeCuts::new(graph);
            let eligible: Vec<_> = exact()
                .filter(|offer| match shape_cuts.validate(offer) {
                    Ok(()) => true,
                    Err(error) => {
                        rejected_shape = true;
                        tracing::trace!(%error, "declining a Host offer for Device completion");
                        false
                    }
                })
                .collect();
            selected = select_closed_host_offers(
                &ports,
                &retained,
                &occupied,
                eligible.into_iter(),
                Some((graph, HostCompletion::ValidateGreedy(&validate_completion))),
            )?;
        }
        if !needs_cut_proof || (rejected_shape && !complete(&selected)) {
            // If no better cut exists, preserve the original complete
            // candidate so the caller can report its precise geometry error.
            let validate_completion = |candidate: &[&SourceRegionClaim]| {
                validate_host_completion(graph, &providers[0], &retained, candidate)
            };
            selected = select_closed_host_offers(
                &ports,
                &retained,
                &occupied,
                exact(),
                Some((graph, HostCompletion::IncompleteOnly(&validate_completion))),
            )?;
        }
        if !complete(&selected) {
            return Ok(None);
        }
        Ok(Some(
            selected
                .into_iter()
                .map(|claim| compiled_host_partition(&providers[0], claim.clone(), None))
                .collect(),
        ))
    }

    pub(super) fn query_host_cut_offers(
        graph: &Graph,
        weights: &WeightStore,
        host: &ProviderPlacement,
        retained: &[&[NodeId]],
        build: &DeviceBuild<'_>,
    ) -> Result<Vec<SourceRegionClaim>> {
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights);
        require_host_region_compiler(host)?;
        Ok(SourceRegionClaim::query_with_retained_regions(
            host.provider.as_ref(),
            graph,
            &resolver,
            build.model_path,
            retained,
        )?)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The shared build receives the checked source, provider placements, offers, and allocation limits"
    )]
    pub(super) unsafe fn compile_cover(
        source: &RegionSource<'_>,
        weights: &Arc<WeightStore>,
        providers: &[ProviderPlacement; 2],
        memory_owner: &Arc<dyn ExecutionProvider>,
        device_id: Option<DeviceId>,
        mut partitions: Vec<Partition>,
        selection: DeviceSelection<'_>,
        scratch_bytes_per_region: usize,
        build: &DeviceBuild<'_>,
    ) -> Result<Option<Self>> {
        let device_id = match (device_id, &selection) {
            (Some(id), _) => id,
            (None, DeviceSelection::Complete(_, kernel)) => DeviceId::new(
                providers[1].provider.device_type(),
                kernel.registered_device_ordinal().ok_or_else(|| SessionError::Internal(
                    "complete Device program has no registered hardware. Check the plugin's device enumeration".into(),
                ))?,
            ),
            (None, DeviceSelection::Batch { .. }) => return Err(SessionError::Internal(
                "a split Device cover requires an assigned ordinal. Select a governed factory".into(),
            )),
        };
        let source = source.retain();
        let mut bind = |slot: DeviceKernelSlot, ports: &DeviceRegionPorts| {
            partitions.push(compiled_partition(
                &providers[1],
                Arc::clone(&ports.claim),
                Some(&source),
                device_id,
                |selected| {
                    PartitionExecution::CompiledDevice(
                        selected,
                        DeviceRegionInputs::Bound(slot, Arc::clone(&ports.runtime_inputs)),
                    )
                },
            ));
        };
        match &selection {
            DeviceSelection::Complete(ports, _) => bind(DeviceKernelSlot(0), ports),
            DeviceSelection::Batch { offers, .. } => {
                for (index, offer) in offers.iter().enumerate() {
                    bind(DeviceKernelSlot(index), &offer.admission().ports);
                }
            }
        }
        let mut plan = plan_selected_regions(&source, partitions)?;
        plan.host_model_path = build.model_path.map(Path::to_path_buf);
        plan.retain_host_discovery_context(weights, Some(build.preparation))?;
        // SAFETY: the caller certifies repeated Compile on this provider.
        unsafe {
            Self::compile_planned_cover(
                plan,
                weights,
                providers,
                memory_owner,
                device_id,
                selection,
                scratch_bytes_per_region,
                build,
            )
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The selected cover shares the original provider, memory and preparation context"
    )]
    unsafe fn compile_planned_cover(
        plan: HeterogeneousPlan,
        weights: &Arc<WeightStore>,
        providers: &[ProviderPlacement; 2],
        memory_owner: &Arc<dyn ExecutionProvider>,
        device_id: DeviceId,
        selection: DeviceSelection<'_>,
        scratch_bytes_per_region: usize,
        build: &DeviceBuild<'_>,
    ) -> Result<Option<Self>> {
        let source = plan.legalized_graph.clone().ok_or_else(|| {
            SessionError::Internal(
                "selected Device cover lost its source graph; repeat placement before compiling"
                    .into(),
            )
        })?;
        let graph = source.as_ref();
        let mut compiled = match selection {
            DeviceSelection::Complete(_, kernel) => vec![kernel],
            DeviceSelection::Batch { offers, automatic } => {
                let provider = providers[1].provider.name();
                let stream_aware = StrictDeviceRegionOffer::batch_stream_support(&offers)?;
                if !stream_aware
                    && let Some(value) = synchronous_device_cut_resident_input(&plan, graph)?
                {
                    let reason = resident_device_stream_requirement(graph, value);
                    let Some(automatic) = automatic else {
                        return Err(SessionError::HeterogeneousExecutionUnsupported {
                            placement_summary: reason,
                        });
                    };
                    return automatic.reject(provider, &reason);
                }
                // SAFETY: the caller certifies repeated Compile on this exact provider.
                unsafe { StrictDeviceRegionOffer::compile_together(offers) }?
            }
        };
        for (index, kernel) in compiled.iter_mut().enumerate() {
            if kernel.registered_device_ordinal() != Some(device_id.index) {
                return Err(SessionError::Internal(format!(
                    "compiled Device region #{index} reported a different Device ordinal ({:?}, expected {}). Select the registered device before compiling",
                    kernel.registered_device_ordinal(),
                    device_id.index
                )));
            }
            if let Some(resources) = &build.resources {
                kernel.bind_device_resources(resources.clone())?;
            }
        }
        RegionPlanBuilder {
            weights,
            providers,
            memory_owner,
            execution_resources: build.resources.clone(),
            log_growing_symbols: build.log_growing_symbols,
            preparation: build.preparation,
            limits: build.limits,
            shared_weights: build.shared_weights.clone(),
        }
        .assemble(
            plan,
            source,
            RegionBindings::CompiledDevice {
                kernels: compiled,
                scratch_bytes: scratch_bytes_per_region,
            },
        )
    }

    pub(super) fn device_cover_providers(
        host: Arc<dyn ExecutionProvider>,
        device: Arc<dyn ExecutionProvider>,
        plugin: &crate::PluginExecutionProvider,
        policy: DeviceCoverPolicy,
    ) -> Result<([ProviderPlacement; 2], Option<DeviceId>)> {
        let device_id = plugin.region_device(policy)?;
        Self::validate_device_host(host.as_ref())?;
        let host = ProviderPlacement {
            ep: policy.host_slot(),
            provider: host,
        };
        Ok((
            [
                host,
                ProviderPlacement {
                    ep: policy.device_slot(),
                    provider: device,
                },
            ],
            device_id,
        ))
    }

    pub(super) fn validate_device_host(host: &dyn ExecutionProvider) -> Result<()> {
        if host.device_type() != DeviceType::Cpu || !host.device_id().is_host_accessible() {
            return Err(SessionError::HeterogeneousExecutionUnsupported {
                placement_summary:
                    "select a caller-buffer CPU compiler for the Host part of the mixed cover"
                        .into(),
            });
        }
        Ok(())
    }
}
