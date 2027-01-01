use super::*;

impl PluginExecutionProvider {
    pub(super) fn discover_strict_device_regions<'a>(
        &'a self,
        graph: &'a Graph,
        initializers: &'a dyn InitializerResolver,
        model_path: Option<&Path>,
        selection: StrictDeviceRegions<'_>,
    ) -> nxrt_ep_api::Result<Vec<StrictDeviceRegionOffer<'a>>> {
        let Some((_, geometry)) = self.spec().contract().resident_binding() else {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' is not configured for strict Device execution; use the strict Device profile to discover closed Device offers",
                self.name(),
            )));
        };
        let model_path = resolve_device_model_path(model_path)?;
        let cache = nxrt_ir::GraphViewCache::build(graph)?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let (spec, library) = self
            .identity
            .effective_configuration(self.ep_context_override.as_ref())?;
        let matcher = self
            .function_matcher
            .get_or_init(|| self.identity.function_matcher());
        let require_complete_cover = match &selection {
            StrictDeviceRegions::Remaining { required, .. }
            | StrictDeviceRegions::Exact { required, .. } => *required,
            StrictDeviceRegions::RawCandidates(_) => false,
        };
        let exact = matches!(&selection, StrictDeviceRegions::Exact { .. });
        let reuse_probe = matches!(&selection, StrictDeviceRegions::RawCandidates(_))
            || self.is_governed_static_device();
        let mut batch_probe = reuse_probe
            .then(|| StrictDeviceProbe::new(&library, spec.registration(), geometry))
            .transpose()?;
        let mut discover = |candidate: &Graph| match &mut batch_probe {
            Some(probe) => probe.confirm(
                candidate,
                Some(initializers),
                model_path.as_deref(),
                self.cpu.resource_domain(),
            ),
            None => PluginExecutionPlan::discover_strict_device_claim(
                candidate,
                Some(initializers),
                &library,
                spec.registration(),
                geometry,
                model_path.as_deref(),
                self.cpu.resource_domain(),
            ),
        };
        let required_decline = |label: std::fmt::Arguments<'_>, reason: &EpError| {
            EpError::KernelFailed(format!(
                "provider '{}' declined {label}: {reason}; choose an admitted cut or move unsupported nodes to Host",
                self.name(),
            ))
        };
        let source = DeviceOfferSource {
            provider: self,
            graph,
            initializers,
            model_path: model_path.clone(),
            geometry,
        };
        if matches!(&selection, StrictDeviceRegions::Remaining { retained, .. } if retained.is_empty())
        {
            let region = verified_plugin_projection(Cow::Borrowed(graph), matcher.as_ref());
            let (claim, lowered_work, stream_aware) = match discover(&region)? {
                StrictDeviceRegionDiscovery::Complete {
                    claim,
                    lowered_work,
                    stream_aware,
                } => (claim, lowered_work, stream_aware),
                StrictDeviceRegionDiscovery::Declined(reason) => {
                    if require_complete_cover {
                        return Err(required_decline(
                            format_args!(
                                "required Device region of {} nodes starting at {:?}",
                                region.num_nodes(),
                                region.nodes().keys().next(),
                            ),
                            &reason,
                        ));
                    }
                    tracing::trace!(provider = self.name(), %reason, "declining strict Device offer");
                    return Ok(Vec::new());
                }
            };
            let mut claim = SourceRegionClaim::from(claim);
            claim.lowered_work = lowered_work;
            return Ok(vec![source.offer(
                &region,
                DeviceRegionPorts::whole(&view, claim),
                stream_aware,
            )]);
        }
        let boundary = nxrt_ep_api::abi::OrtGraphView::new(&view);
        let (claims, mut recovery_budget) = match selection {
            StrictDeviceRegions::Remaining { retained, .. } => {
                (propose_remaining_device_regions(&boundary, retained)?, None)
            }
            StrictDeviceRegions::Exact {
                claims,
                recovery_budget,
                ..
            } => (claims, recovery_budget),
            StrictDeviceRegions::RawCandidates(claims) => (claims, None),
        };
        let mut offers = Vec::new();
        // Isolating a flat cut preserves its source scope and function
        // catalog. The image and catalog stay fixed for this confirmation batch.
        let mut flat_proofs = (!graph.model_functions.is_empty() && graph.subgraphs().is_empty())
            .then(|| PluginFunctionProofs::new(graph, matcher.as_ref()));
        for (index, mut claim) in claims.into_iter().enumerate() {
            let mut region = isolate_strict_device_region(graph, &claim)?;
            if let Some(proofs) = &mut flat_proofs {
                for (id, tag) in proofs.tag_changes(&region) {
                    region
                        .node_mut(id)
                        .set_verified_function_specialization(tag);
                }
            } else {
                region =
                    verified_plugin_projection(Cow::Owned(region), matcher.as_ref()).into_owned();
            }
            match discover(&region)? {
                StrictDeviceRegionDiscovery::Complete {
                    claim: discovery,
                    lowered_work,
                    stream_aware,
                } => {
                    claim.lowered_work = lowered_work;
                    offers.push(source.offer(
                        &region,
                        DeviceRegionPorts::cut(claim, discovery),
                        stream_aware,
                    ));
                }
                StrictDeviceRegionDiscovery::Declined(reason) => {
                    if let Some(budget) = recovery_budget.as_deref_mut()
                        && *budget > 1
                        && validate_static_device_source_offer(&region, &claim).is_ok()
                    {
                        *budget -= 1;
                        let (projection, candidates) = self.source_device_candidates(
                            &region,
                            initializers,
                            model_path.as_deref(),
                        )?;
                        for candidate in &candidates {
                            if !boundary.classify_boundary(candidate).is_exact() {
                                return Err(EpError::KernelFailed(format!(
                                    "provider '{}' proposed an inexact source boundary for Device nodes {:?}; correct the capability callback before selecting this cover",
                                    self.name(),
                                    candidate.node_ids,
                                )));
                            }
                        }
                        // The raw callback has already validated disjoint live
                        // membership against this isolated cut.
                        let covers_cut = candidates
                            .iter()
                            .map(|candidate| candidate.node_ids.len())
                            .sum::<usize>()
                            == region.num_nodes();
                        let repeats_decline = matches!(candidates.as_slice(), [candidate]
                            if repeats_device_invocation(graph, &region, candidate));
                        if covers_cut
                            && !repeats_decline
                            && candidates.len() <= *budget
                            && candidates.iter().all(|candidate| {
                                validate_static_device_source_offer(&projection, candidate).is_ok()
                            })
                        {
                            *budget -= candidates.len();
                            let expected = candidates.len();
                            let recovered = self.confirm_raw_device_candidates(
                                graph,
                                initializers,
                                model_path.as_deref(),
                                candidates,
                            )?;
                            if recovered.len() == expected {
                                offers.extend(recovered);
                                continue;
                            }
                        }
                    }
                    if require_complete_cover {
                        let label = if exact {
                            format!(
                                "proposed Device region #{index} with source nodes {:?}",
                                claim.node_ids
                            )
                        } else {
                            format!(
                                "required Device region of {} nodes starting at {:?}",
                                region.num_nodes(),
                                region.nodes().keys().next(),
                            )
                        };
                        return Err(required_decline(format_args!("{label}"), &reason));
                    }
                    tracing::trace!(provider = self.name(), %reason, "declining strict Device offer");
                    if exact {
                        break;
                    }
                }
            }
        }
        Ok(offers)
    }

    pub(super) fn allows_cpu_fallback(&self) -> bool {
        self.identity.spec.contract().allows_cpu_fallback()
    }

    /// Bind a cold plugin spec to the CPU provider used for Host staging and,
    /// where the profile permits it, CPU fallback. The image is loaded lazily.
    pub fn new(
        spec: impl Into<NativePluginSpec>,
        cpu: Arc<dyn ExecutionProvider>,
    ) -> nxrt_ep_api::Result<Self> {
        if cpu.device_type() != DeviceType::Cpu {
            return Err(EpError::KernelFailed(format!(
                "plugin CPU fallback '{}' is bound to {:?}; pass an initialized CPU provider with this session's resources",
                cpu.name(),
                cpu.device_id()
            )));
        }
        let spec = spec.into();
        spec.contract()
            .validate_workspace_domain(cpu.resource_domain())?;
        Ok(Self {
            cpu,
            identity: Arc::new(PluginIdentity {
                spec,
                image: OnceLock::new(),
            }),
            function_matcher: std::sync::OnceLock::new(),
            fusion_min_net_score: 0,
            ep_context_override: None,
            device_placement: None,
        })
    }

    /// Override the minimum estimated net fusion score required before a
    /// plugin claim is accepted when CPU fallback is allowed (default `0`).
    #[must_use]
    pub fn with_fusion_min_net_score(mut self, min_net_score: i64) -> Self {
        self.fusion_min_net_score = min_net_score;
        self
    }

    /// Permit automatic Host/Device region placement for this governed
    /// strict-static registration. Disabling heterogeneous placement still
    /// admits a complete cover made only of this provider's Device regions.
    /// An explicit whole-graph assignment can also use those regions without
    /// changing the assigned provider or recruiting Host work.
    /// This pins the exact plugin image to check its
    /// independent ComputeInfo guarantee. A whole Device graph remains
    /// preferred; an incomplete mixed cover does not authorize all-CPU fallback.
    pub fn with_mixed_device_placement(
        &self,
        scratch_bytes_per_region: usize,
    ) -> nxrt_ep_api::Result<Self> {
        if !self.is_governed_static_device() {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' needs a governed strict static Device registration for ordinary mixed placement; select that profile or keep the whole-provider path",
                self.name(),
            )));
        }
        if !self.library()?.supports_independent_compute_infos() {
            return Err(EpError::KernelFailed(format!(
                "provider '{}' at '{}' does not certify independent Compile batches; install a compatible plugin or keep whole-provider placement",
                self.name(),
                self.spec().library().display(),
            )));
        }
        Ok(Self {
            cpu: self.cpu.clone(),
            identity: self.identity.clone(),
            function_matcher: OnceLock::new(),
            fusion_min_net_score: self.fusion_min_net_score,
            ep_context_override: self.ep_context_override.clone(),
            device_placement: Some(DevicePlacement::Governed(scratch_bytes_per_region)),
        })
    }

    #[cfg(any(
        feature = "cuda",
        all(test, any(target_os = "linux", target_os = "macos"))
    ))]
    pub(crate) fn prefer_mixed_device_placement(mut self, scratch_bytes_per_region: usize) -> Self {
        self.device_placement = Some(DevicePlacement::Governed(scratch_bytes_per_region));
        self
    }

    #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
    pub(crate) fn prefer_probed_mixed_device_placement(mut self, ordinal: u32) -> Self {
        self.device_placement = Some(DevicePlacement::Probe { ordinal });
        self
    }

    /// A standard plugin may enumerate its own ordinal during Compile.
    /// Every split cover needs its assignment before any region compiles.
    pub(crate) fn region_device(
        &self,
        policy: crate::hetero::DeviceCoverPolicy,
    ) -> crate::Result<Option<DeviceId>> {
        use crate::hetero::DeviceCoverPolicy;
        use nxrt_ep_api::abi::{PluginDeviceEnumeration, PluginDeviceFactory};
        let assigned = |index| DeviceId::new(self.spec().device_type(), index);
        let binding = self.spec().contract().resident_binding();
        match (binding, policy) {
            (Some((PluginDeviceFactory::Governed(memory), PluginDeviceGeometry::Static)), _)
            | (Some((PluginDeviceFactory::Governed(memory), _)), DeviceCoverPolicy::WholeDevice(_)) =>
                Ok(Some(assigned(memory.ordinal()))),
            (
                Some((PluginDeviceFactory::Standard(PluginDeviceEnumeration::Explicit(candidate)), _)),
                DeviceCoverPolicy::WholeDevice(_),
            ) => Ok(Some(assigned(candidate.ordinal()))),
            (
                Some((PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin), _)),
                DeviceCoverPolicy::WholeDevice(_),
            ) => {
                #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
                if let Some(DevicePlacement::Probe { ordinal }) = self.device_placement {
                    return Ok(Some(assigned(ordinal)));
                }
                Ok(None)
            }
            _ => Err(crate::SessionError::HeterogeneousExecutionUnsupported {
                placement_summary: "the selected mixed Device path requires a governed strict Device registration with static geometry".into(),
            }),
        }
    }

    pub(crate) fn is_governed_static_device(&self) -> bool {
        matches!(
            self.spec().contract().resident_binding(),
            Some((
                nxrt_ep_api::abi::PluginDeviceFactory::Governed(_),
                PluginDeviceGeometry::Static
            )),
        )
    }

    pub(crate) fn requests_governed_device_cover(&self) -> bool {
        matches!(self.device_placement, Some(DevicePlacement::Governed(_)))
            && self.is_governed_static_device()
            && !self.has_ep_context_configuration()
    }

    pub(crate) fn has_ep_context_configuration(&self) -> bool {
        self.ep_context_override.is_some()
            || self
                .spec()
                .options()
                .get("ep.context_enable")
                .is_some_and(|value| value != "0")
    }

    pub(crate) fn device_placement(&self) -> nxrt_ep_api::Result<Option<DevicePlacement>> {
        if self.spec().contract().resident_binding().is_none() {
            return Ok(None);
        }
        // A plugin context belongs to the complete primary claim.
        if self.has_ep_context_configuration() || self.spec().contract().uses_symbolic_geometry() {
            return Ok(Some(DevicePlacement::Whole));
        }
        let Some(memory) = self.device_placement else {
            return Ok(Some(DevicePlacement::Whole));
        };
        let library = self.library()?;
        if !library.supports_independent_compute_infos() {
            tracing::trace!(
                provider = self.name(),
                "keeping strict Device placement without independent Compile batches"
            );
            return Ok(Some(DevicePlacement::Whole));
        }
        let eligible = match memory {
            DevicePlacement::Whole => false,
            DevicePlacement::Governed(_) => self.is_governed_static_device(),
            #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
            DevicePlacement::Probe { .. } => {
                use nxrt_ep_api::abi::{PluginDeviceEnumeration, PluginDeviceFactory, extensions};
                let required = extensions::CAP_PROBE_DEVICE_MEMORY_V1
                    | extensions::CAP_CREATE_CONFIGURED_FACTORY_V1;
                matches!(
                    self.spec().contract().resident_binding(),
                    Some((
                        PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                        PluginDeviceGeometry::Static
                    ))
                ) && library.extension_capabilities() & required == required
            }
        };
        Ok(Some(if eligible {
            memory
        } else {
            DevicePlacement::Whole
        }))
    }

    #[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
    pub(crate) fn probe_governed_mixed_device(
        &self,
        ordinal: u32,
    ) -> nxrt_ep_api::Result<Option<(Self, usize)>> {
        use nxrt_ep_api::abi::{GovernedDeviceMemory, StrictDevicePluginSpec};
        use nxrt_memory_api::DeviceKey;
        use nxrt_memory_governor::{LeaseLedger, MemoryLedger};

        let library = self.library()?;
        let info = library.probe_device_memory(ordinal)?.ok_or_else(|| {
            EpError::KernelFailed(format!(
                "provider '{}' lost the Device memory probe for ordinal {ordinal}; install a compatible plugin or use strict placement",
                self.name(),
            ))
        })?;
        if info.free_bytes == 0 {
            return Ok(None);
        }
        let ledger = LeaseLedger::new_for_device(DeviceKey::device(ordinal), info.free_bytes, 0, 0);
        let memory = GovernedDeviceMemory::new(ordinal, Arc::new(MemoryLedger::new(ledger)))?;
        let spec = self.spec();
        let registration = spec.registration().map(|name| name.to_str().map(str::to_owned))
            .transpose()
            .map_err(|error| EpError::KernelFailed(format!(
                "provider '{}' has an invalid registration name for a governed retry: {error}; select a UTF-8 registration name", self.name(),
            )))?;
        // SAFETY: this retry reuses the already pinned trusted plugin image
        // and changes only its factory to the certified governed registration.
        let governed = unsafe {
            StrictDevicePluginSpec::new_configured(
                spec.library().to_path_buf(),
                registration,
                spec.provider_name(),
                spec.device_type(),
                spec.options().clone(),
                memory,
                PluginDeviceGeometry::Static,
            )
        }?;
        let spec = NativePluginSpec::from(governed);
        let image = library.clone().with_native_spec(&spec)?;
        Ok(Some((
            Self {
                cpu: self.cpu.clone(),
                identity: Arc::new(PluginIdentity {
                    spec,
                    image: OnceLock::from(image),
                }),
                function_matcher: OnceLock::new(),
                fusion_min_net_score: self.fusion_min_net_score,
                ep_context_override: None,
                device_placement: None,
            },
            usize::try_from(info.free_bytes).unwrap_or(usize::MAX),
        )))
    }

    pub(crate) fn host_context(&self) -> &Arc<dyn ExecutionProvider> {
        &self.cpu
    }

    /// Return this provider's immutable plugin configuration.
    pub fn spec(&self) -> &NativePluginSpec {
        &self.identity.spec
    }

    /// Return the lazily opened plugin image for compatibility queries.
    pub fn library(&self) -> nxrt_ep_api::Result<&PluginLibrary> {
        self.identity.library()
    }

    /// Clone this provider configured to dump an `EPContext` model to `ctx_path`
    /// while preserving the exact `Arc<PluginIdentity>` for resident invocation.
    pub(in super::super) fn with_ep_context_cache_target(
        &self,
        ctx_path: &std::path::Path,
    ) -> nxrt_ep_api::Result<Self> {
        let _ = self
            .identity
            .spec
            .with_ep_context_options(true, Some(ctx_path))?;
        Ok(self.with_context_override(EpContextOverride::DumpTo(ctx_path.to_owned())))
    }

    pub(in super::super) fn with_ep_context_capture(
        &self,
        slot: &Arc<OnceLock<crate::EmbeddedEpContext>>,
    ) -> Self {
        // The retained provider cannot keep a stage or its compiled bytes alive.
        self.with_context_override(EpContextOverride::Capture(Arc::downgrade(slot)))
    }
}
