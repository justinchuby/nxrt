use super::*;

impl PluginExecutionProvider {
    pub(crate) fn assigned_device_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        claims: Vec<SourceRegionClaim>,
        required: bool,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            model_path,
            StrictDeviceRegions::Exact {
                claims,
                required,
                recovery_budget: None,
            },
        )
    }

    /// Pins specify owners, not fused boundaries. When a proposed cut cleanly
    /// declines, ask this provider for a complete cover of just that cut.
    pub(crate) fn pinned_device_cover_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        claims: Vec<SourceRegionClaim>,
        required: bool,
        recovery_budget: &mut usize,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            model_path,
            StrictDeviceRegions::Exact {
                claims,
                required,
                recovery_budget: Some(recovery_budget),
            },
        )
    }

    pub(crate) fn confirm_raw_device_candidates<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        claims: Vec<SourceRegionClaim>,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        self.discover_strict_device_regions(
            graph,
            initializers,
            model_path,
            StrictDeviceRegions::RawCandidates(claims),
        )
    }

    pub(crate) fn source_device_candidates<'g>(
        &self,
        graph: &'g Graph,
        initializers: &dyn InitializerResolver,
        model_path: Option<&Path>,
    ) -> nxrt_ep_api::Result<(Cow<'g, Graph>, Vec<SourceRegionClaim>)> {
        let model_path = resolve_device_model_path(model_path)?;
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let projection = self.device_proposal_projection(graph);
        let claims = StrictDeviceProbe::source_candidates(
            &projection,
            Some(initializers),
            &library,
            spec.registration(),
            model_path.as_deref(),
            self.cpu.resource_domain(),
        )?
        .into_iter()
        .map(Into::into)
        .collect();
        Ok((projection, claims))
    }

    pub(crate) fn source_device_remainder_candidates(
        &self,
        graph: &Graph,
        initializers: &dyn InitializerResolver,
        model_path: Option<&Path>,
        retained: &[&[NodeId]],
        budget: DeviceRemainderBudget<'_>,
    ) -> nxrt_ep_api::Result<Vec<SourceRegionClaim>> {
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let boundary = nxrt_ep_api::abi::OrtGraphView::new(&view);
        let mut cuts = propose_remaining_device_regions(&boundary, retained)?;
        let requires_device =
            |claim: &SourceRegionClaim| claim.node_ids.iter().copied().any(budget.requires_device);
        cuts.sort_by_key(|claim| !requires_device(claim));
        let model_path = resolve_device_model_path(model_path)?;
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let mut probe =
            StrictDeviceProbe::new(&library, spec.registration(), PluginDeviceGeometry::Static)?;
        let mut claims = Vec::new();
        let mut reserved = 0;
        for cut in cuts {
            // A projection query and at least one novel confirmation must
            // fit without consuming slots already needed by required offers.
            if budget.remaining.saturating_sub(reserved) <= 1 {
                break;
            }
            *budget.remaining -= 1;
            let source = isolate_strict_device_region(graph, &cut)?;
            let projection = self.device_proposal_projection(&source);
            for claim in probe
                .propose(
                    &projection,
                    Some(initializers),
                    model_path.as_deref(),
                    self.cpu.resource_domain(),
                )?
                .into_iter()
                .map(SourceRegionClaim::from)
            {
                if requires_device(&claim) && (budget.needs_confirmation)(&claim) {
                    reserved += 1;
                }
                claims.push(claim);
            }
        }
        Ok(claims)
    }

    pub(super) fn offered_governed_device_cuts<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        retained: &[&[NodeId]],
        confirmed: &[StrictDeviceRegionOffer<'_>],
        retry: Option<DeviceRemainderRetry>,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let boundary = nxrt_ep_api::abi::OrtGraphView::new(&view);
        let model_path = resolve_device_model_path(model_path)?;
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let mut probe =
            StrictDeviceProbe::new(&library, spec.registration(), PluginDeviceGeometry::Static)?;
        let mut remaining = retry
            .as_ref()
            .map_or(MAX_OPTIONAL_DEVICE_REGION_PROBES, |retry| retry.remaining);
        let mut bindable = Vec::new();
        let mut discover = |source: &Graph, is_remainder: bool| {
            if is_remainder {
                // Unlike the one whole-source callback, a retained cover
                // can produce arbitrarily many discovery projections.
                remaining -= 1;
            }
            let projection = self.device_proposal_projection(source);
            let proposals = probe.propose(
                &projection,
                Some(initializers),
                model_path.as_deref(),
                self.cpu.resource_domain(),
            )?;
            for claim in proposals.into_iter().map(SourceRegionClaim::from) {
                if !boundary.classify_boundary(&claim).is_exact() {
                    return Err(EpError::KernelFailed(format!(
                        "provider '{}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                        self.name(),
                        claim.node_ids,
                    )));
                }
                let already_probed = match &retry {
                    Some(retry) => {
                        claim.node_ids.len() < 2
                            || previously_declined_device_cut(
                                graph,
                                &retry.declined,
                                &claim.node_ids,
                                &claim.input_values,
                                &claim.output_values,
                            )
                    }
                    None => repeats_device_invocation(graph, source, &claim),
                };
                if already_probed || remaining == 0 {
                    continue;
                }
                if let Err(reason) = validate_static_device_source_offer(&projection, &claim) {
                    tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining unbindable Device source offer");
                    continue;
                }
                remaining -= 1;
                bindable.push(claim);
            }
            Ok(remaining > 1)
        };
        if retained.is_empty() {
            discover(graph, false)?;
        } else {
            let covered: HashSet<_> = confirmed
                .iter()
                .flat_map(|offer| offer.claim().node_ids.iter().copied())
                .collect();
            // This complement supplies provider discovery context only.
            // It never authorizes a region that the provider did not offer.
            for remainder in propose_remaining_device_regions(&boundary, retained)? {
                if retry.is_some() && remainder.node_ids.len() < 2 {
                    continue;
                }
                if remainder.node_ids.iter().any(|id| covered.contains(id)) {
                    // Exact confirmation cannot accept part of a remainder.
                    continue;
                }
                let source = isolate_strict_device_region(graph, &remainder)?;
                if !discover(&source, true)? {
                    break;
                }
            }
        }
        drop(probe);
        self.confirm_raw_device_candidates(graph, initializers, model_path.as_deref(), bindable)
    }

    pub(crate) fn refine_automatic_device_remainders<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        confirmed: &[StrictDeviceRegionOffer<'a>],
        retry: DeviceRemainderRetry,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        let retained: Vec<_> = confirmed
            .iter()
            .map(|offer| offer.claim().node_ids.as_slice())
            .collect();
        self.offered_governed_device_cuts(
            graph,
            initializers,
            model_path,
            &retained,
            &[],
            Some(retry),
        )
    }

    pub(crate) fn device_proposal_projection<'g>(&self, graph: &'g Graph) -> Cow<'g, Graph> {
        let matcher = self
            .function_matcher
            .get_or_init(|| self.identity.function_matcher());
        verified_plugin_projection(Cow::Borrowed(graph), matcher.as_ref())
    }

    pub(crate) fn automatic_device_offers<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        policy: crate::hetero::DeviceCoverPolicy,
        permit_cuts: bool,
        whole: WholeDeviceAdmission<'_>,
    ) -> nxrt_ep_api::Result<DeviceOffers<'a>> {
        use crate::hetero::DeviceCoverPolicy;
        use nxrt_ep_api::abi::OrtGraphView;
        let model_path = resolve_device_model_path(model_path)?;
        let Some((_, geometry)) = self.spec().contract().resident_binding() else {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' needs a strict Device registration to discover mixed offers",
                self.name(),
            )));
        };
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let partition = OrtGraphView::new(&view);
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let matcher = self
            .function_matcher
            .get_or_init(|| self.identity.function_matcher());
        let projection = verified_plugin_projection(Cow::Borrowed(graph), matcher.as_ref());
        let domain = self.cpu.resource_domain();
        let source = DeviceOfferSource {
            provider: self,
            graph,
            initializers,
            model_path: model_path.clone(),
            geometry,
        };

        // Whole compilation checks geometry and GetCapability before Compile.
        // Only its pre-Compile decline can authorize searching for cuts.
        let whole_attempt = match whole {
            WholeDeviceAdmission::PreviousDecline(reason) => {
                Err(EpError::DeviceClaimDeclined(reason.to_owned()))
            }
            WholeDeviceAdmission::Probe => RegionCompiler {
                spec: &spec,
                library: &library,
                cpu: &self.cpu,
                initializers: Some(initializers),
                model_path: model_path.as_deref(),
            }
            .compile(
                &projection,
                nxrt_ep_api::abi::PluginClaimRequirement::AtLeastOneNode,
            ),
        };
        let whole_decline = match whole_attempt {
            Ok(compilation) => {
                let [claim] = compilation.claims() else {
                    return Err(EpError::KernelFailed(format!(
                        "provider '{}' must compile exactly one complete Device claim. Check the strict plugin registration",
                        self.name(),
                    )));
                };
                let kernel = compilation.plan().kernel(0).ok_or_else(|| EpError::KernelFailed(format!(
                        "provider '{}' omitted the complete Device kernel. Check the plugin Compile callback", self.name(),
                    )))?;
                let plan = compilation.plan();
                let context = match (
                    ContextTarget::requested(&spec, self.ep_context_override.as_ref()),
                    plan.ep_context_nodes().first(),
                ) {
                    (Some(target), Some(Some(node))) => Some(Box::new(PendingDeviceContext {
                        target,
                        partitions: vec![(claim.clone(), node.clone())],
                        compatibility: plan.compatibility_info().map(str::to_owned),
                    })),
                    _ => None,
                };
                return Ok(DeviceOffers::Whole {
                    ports: DeviceRegionPorts::whole(&view, claim.clone().into()),
                    kernel,
                    context,
                });
            }
            Err(decline @ EpError::DeviceClaimDeclined(_)) => decline,
            Err(error) => return Err(error),
        };
        if !permit_cuts || matches!(policy, DeviceCoverPolicy::WholeDevice(_)) {
            return Ok(DeviceOffers::Cuts {
                whole_decline,
                offers: Vec::new(),
                retry: None,
            });
        }

        let candidates = StrictDeviceProbe::source_candidates(
            &projection,
            Some(initializers),
            &library,
            spec.registration(),
            model_path.as_deref(),
            domain,
        )?;
        // Isolating a proposal currently clones source arenas; bound this
        // optional search rather than probing every leaf of a large miss.
        let mut remaining_probes = MAX_OPTIONAL_DEVICE_REGION_PROBES;
        let mut probe = StrictDeviceProbe::new(&library, spec.registration(), geometry)?;
        let mut confirm = |candidate: &SubgraphClaim,
                           remaining_probes: &mut usize|
         -> nxrt_ep_api::Result<_> {
            if *remaining_probes == 0 {
                return Ok(None);
            }
            let mut claim = SourceRegionClaim::from(candidate.clone());
            if !partition.classify_boundary(&claim).is_exact() {
                return Err(EpError::KernelFailed(format!(
                    "provider '{}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                    self.name(),
                    claim.node_ids,
                )));
            }
            if repeats_device_invocation(&projection, &projection, &claim) {
                tracing::trace!(
                    provider = self.name(),
                    "skipping an identical declined whole Device invocation"
                );
                return Ok(None);
            }
            if geometry == PluginDeviceGeometry::Static
                && let Err(reason) = StrictDeviceProbe::validate_static_ports(
                    &projection,
                    claim
                        .input_values
                        .iter()
                        .chain(&claim.output_values)
                        .copied(),
                )
            {
                tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining unbindable Device cut before exact probing");
                return Ok(None);
            }
            if !projection.model_functions.is_empty()
                && let Err(reason) = StrictDeviceProbe::validate_retained_functions(
                    &projection,
                    claim.node_ids.iter().copied(),
                )
            {
                tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining unverified Device functions before exact probing");
                return Ok(None);
            }
            *remaining_probes -= 1;
            let region = isolate_strict_device_region(&projection, &claim)?;
            match probe.confirm(&region, Some(initializers), model_path.as_deref(), domain)? {
                StrictDeviceRegionDiscovery::Complete {
                    claim: accepted,
                    lowered_work,
                    stream_aware,
                } => {
                    claim.lowered_work = lowered_work;
                    Ok(Some(source.offer(
                        &region,
                        DeviceRegionPorts::cut(claim, accepted),
                        stream_aware,
                    )))
                }
                StrictDeviceRegionDiscovery::Declined(reason) => {
                    tracing::trace!(provider = self.name(), nodes = ?claim.node_ids, %reason, "declining Device placement candidate");
                    Ok(None)
                }
            }
        };
        let mut claims = Vec::new();
        let mut offers = Vec::new();
        let mut members = std::collections::HashMap::new();
        let mut declined = HashMap::new();
        for candidate in candidates {
            if remaining_probes == 0 {
                break;
            }
            if candidate.node_ids.iter().any(|id| members.contains_key(id)) {
                continue;
            }
            if let Some(offer) = confirm(&candidate, &mut remaining_probes)? {
                members.extend(candidate.node_ids.iter().map(|&id| (id, offers.len())));
                claims.push(candidate);
                offers.push(Some(offer));
            } else {
                remember_declined_device_cut(&mut declined, candidate);
            }
        }
        for index in view.nodes() {
            if remaining_probes == 0 {
                break;
            }
            let id = view.node_id(index);
            if members.contains_key(&id) {
                continue;
            }
            // A legacy singleton can lower to work the ordinary registry
            // never claimed in source coordinates.
            let singleton =
                SourceRegionClaim::from_membership(&view, &[index], |node| node == index);
            if previously_declined_device_cut(
                graph,
                &declined,
                &singleton.node_ids,
                &singleton.input_values,
                &singleton.output_values,
            ) {
                continue;
            }
            let candidate = SubgraphClaim {
                ep_id: nxrt_ep_api::EpId(0),
                node_ids: singleton.node_ids,
                input_values: singleton.input_values,
                output_values: singleton.output_values,
                meta_def: None,
            };
            if let Some(offer) = confirm(&candidate, &mut remaining_probes)? {
                members.insert(id, offers.len());
                claims.push(candidate);
                offers.push(Some(offer));
            }
        }
        if claims.is_empty() {
            return Ok(DeviceOffers::Cuts {
                whole_decline,
                offers: Vec::new(),
                retry: None,
            });
        }
        let coalesced = partition.coalesce_claims(&claims).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "provider '{}' returned Device offers that do not form an acyclic cover; correct the capability callback",
                self.name(),
            ))
        })?;
        let mut result = Vec::with_capacity(coalesced.len());
        for candidate in coalesced {
            let mut components: Vec<_> = candidate.node_ids.iter().map(|id| members[id]).collect();
            components.sort_unstable();
            components.dedup();
            if components.len() > 1
                && !previously_declined_device_cut(
                    graph,
                    &declined,
                    &candidate.node_ids,
                    &candidate.input_values,
                    &candidate.output_values,
                )
            {
                if let Some(offer) = confirm(&candidate, &mut remaining_probes)? {
                    result.push(offer);
                    continue;
                }
                remember_declined_device_cut(&mut declined, candidate);
            }
            result.extend(components.into_iter().map(|index| {
                offers[index]
                    .take()
                    .expect("coalescing does not split source claims")
            }));
        }
        let retry = (self.is_governed_static_device() && remaining_probes > 1).then_some(
            DeviceRemainderRetry {
                remaining: remaining_probes,
                declined,
            },
        );
        Ok(DeviceOffers::Cuts {
            whole_decline,
            offers: result,
            retry,
        })
    }
}
