use super::*;

impl CudaWeightResidency {
    /// The per-bank *dedicated* VMM reservation the coarse route-residency plan
    /// would remap for `value`, or `None` when this residency cannot provide one
    /// (issue #1810 Slice 7E).
    ///
    /// The shipped residency admits every paged weight into **one shared** VMM
    /// reservation ([`PhysicalAdmission::allocator`]) with per-key stable-VA
    /// slots (issue #716), keyed by page-key rather than by expert-bank
    /// [`ValueId`]. The coarse plan ([`Self::apply_coarse_residency_plan`])
    /// addresses each bank at *catalog-relative* offsets, which only a dedicated
    /// per-bank reservation (base at the bank's first byte) satisfies — so there
    /// is no per-bank reservation in this layout to hand back, and the install
    /// seam fail-closes with
    /// [`RouteResidencyBindingReject::NoPerBankReservation`](crate::route_residency::RouteResidencyBindingReject::NoPerBankReservation)
    /// rather than remapping the wrong bytes. The per-bank-reservation bridge is
    /// the disclosed Slice-7E residual; when a later slice admits routed banks
    /// into dedicated reservations this method returns `Some` and the same seam
    /// installs a real binding.
    pub fn install_route_bank_reservations(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        artifact_generation: ExecutorArtifactGeneration,
        banks: &[FinalizedExpertBank],
        device_ordinal: i32,
    ) -> Result<RouteReservationAuthorities, RouteBankReservationReject> {
        let physical = self
            .physical
            .get()
            .ok_or(RouteBankReservationReject::NoPhysicalAdmission)?;
        let queue = self
            .queue
            .as_ref()
            .ok_or(RouteBankReservationReject::NoDeferredReleaseQueue)?;
        if banks.is_empty() {
            return Err(RouteBankReservationReject::NoBanks);
        }
        if device_ordinal < 0 {
            return Err(RouteBankReservationReject::InvalidDeviceOrdinal {
                ordinal: device_ordinal,
            });
        }
        let expected_device = nxrt_memory_api::DeviceKey::device(device_ordinal as u32);
        let actual_device = physical.allocator.device_key();
        if actual_device != expected_device {
            return Err(RouteBankReservationReject::DeviceMismatch {
                expected: expected_device,
                actual: actual_device,
            });
        }

        // This mutex is also the install gate. Holding it through validation,
        // reservation and publication prevents concurrent first resolved
        // specializations from double-reserving the same executor.
        let mut installed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = installed.get(&executor) {
            existing
                .health
                .validate_artifact_scope(
                    provider,
                    executor,
                    artifact_generation,
                    device_ordinal as u32,
                )
                .map_err(
                    |reason| RouteBankReservationReject::ExistingReservationMismatch { reason },
                )?;
            validate_existing_route_reservations(existing, banks, device_ordinal).map_err(
                |reason| RouteBankReservationReject::ExistingReservationMismatch { reason },
            )?;
            return Ok(Self::authorities_from_set(existing));
        }

        let host_numa = nxrt_cuda_memory::capability::host_numa_capability(device_ordinal)
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
        let device_location = nxrt_cuda_memory::virtual_memory::PhysicalLocation::Device {
            ordinal: device_ordinal,
        };
        let host_location = nxrt_cuda_memory::virtual_memory::PhysicalLocation::HostNuma {
            node: host_numa.host_numa_id,
        };
        let device_granularity =
            nxrt_cuda_memory::virtual_memory::allocation_granularity_for_location(device_location);
        let host_granularity =
            nxrt_cuda_memory::virtual_memory::allocation_granularity_for_location(host_location);
        if device_granularity != host_granularity {
            return Err(RouteBankReservationReject::GranularityMismatch {
                device: device_granularity,
                host: host_granularity,
            });
        }
        let granularity = device_granularity;

        let mut seen = HashSet::new();
        let mut external_ranges = Vec::<(PathBuf, usize, usize, ValueId)>::new();
        for bank in banks.iter().filter(|bank| bank.lazy_members().is_some()) {
            if bank.group().boundary == Some(LazyWeightBoundary::BlockQuantizedMoe) {
                return Err(RouteBankReservationReject::BlockQuantizedMoeUnavailable {
                    node: bank.group().node,
                });
            }
            if bank.group().boundary != Some(LazyWeightBoundary::QMoe) {
                return Err(RouteBankReservationReject::IdentityMismatch {
                    value: bank
                        .group()
                        .members
                        .first()
                        .copied()
                        .unwrap_or(ValueId(u32::MAX)),
                    reason: "only the production QMoE boundary has routed-bank telemetry".into(),
                });
            }
            let members: HashMap<_, _> = bank
                .lazy_members()
                .unwrap_or(&[])
                .iter()
                .map(|member| (member.value, member))
                .collect();
            if members.len() != bank.lazy_members().unwrap_or(&[]).len() {
                let value = bank
                    .lazy_members()
                    .unwrap_or(&[])
                    .iter()
                    .find(|candidate| {
                        bank.lazy_members()
                            .unwrap_or(&[])
                            .iter()
                            .filter(|other| other.value == candidate.value)
                            .count()
                            > 1
                    })
                    .map(|member| member.value)
                    .unwrap_or(ValueId(u32::MAX));
                return Err(RouteBankReservationReject::DuplicateValue { value });
            }
            for value in &bank.group().members {
                if !members.contains_key(value) {
                    return Err(RouteBankReservationReject::MissingFinalizedMember {
                        node: bank.group().node,
                        value: *value,
                    });
                }
            }
            for member in bank.lazy_members().unwrap_or(&[]) {
                if !bank.group().contains(member.value) {
                    return Err(RouteBankReservationReject::UnexpectedFinalizedMember {
                        node: bank.group().node,
                        value: member.value,
                    });
                }
                if !seen.insert(member.value) {
                    return Err(RouteBankReservationReject::DuplicateValue {
                        value: member.value,
                    });
                }
                if !member.catalog.is_pageable() {
                    return Err(RouteBankReservationReject::NonPageable {
                        value: member.value,
                    });
                }
                if member.catalog.path() != Some(member.external_path.as_path()) {
                    return Err(RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason:
                            "pageable bank catalog path differs from the finalized external property"
                                .into(),
                    });
                }
                let region = match member.weight.regions.as_slice() {
                    [region] => region,
                    _ => {
                        return Err(RouteBankReservationReject::IdentityMismatch {
                            value: member.value,
                            reason: "coarse bank members require one contiguous mmap identity"
                                .into(),
                        });
                    }
                };
                let expected_shape = &member.catalog.layout().source_shape;
                let endpoint = region.offset.checked_add(region.len).ok_or_else(|| {
                    RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason: "mmap range endpoint overflow".into(),
                    }
                })?;
                for (path, start, end, value) in &external_ranges {
                    if path == &member.external_path && region.offset < *end && *start < endpoint {
                        return Err(RouteBankReservationReject::OverlappingExternalRange {
                            first: *value,
                            second: member.value,
                            start: region.offset.max(*start),
                            end: endpoint.min(*end),
                        });
                    }
                }
                if endpoint > isize::MAX as usize
                    || region.mapping_id == 0
                    || Some(member.weight.boundary) != bank.group().boundary
                    || member.weight.dtype != member.catalog.dtype()
                    || member.weight.shape != *expected_shape
                    || region.offset != member.catalog.tensor_offset()
                    || region.len != member.catalog.tensor_len()
                    || member.weight.region_bytes_len() != member.catalog.tensor_len()
                    || region.len % granularity != 0
                {
                    return Err(RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason:
                            "boundary/format/shape/mmap mapping and catalog byte properties disagree"
                                .into(),
                    });
                }
                external_ranges.push((
                    member.external_path.clone(),
                    region.offset,
                    endpoint,
                    member.value,
                ));
                let mut prior_end = 0usize;
                for expert in 0..member.catalog.layout().experts {
                    let range = member.catalog.relative_range(expert).ok_or_else(|| {
                        RouteBankReservationReject::IdentityMismatch {
                            value: member.value,
                            reason: format!("expert {expert} has no exact relative byte range"),
                        }
                    })?;
                    let len = range.end.saturating_sub(range.start);
                    if range.start != prior_end
                        || range.end > member.catalog.tensor_len()
                        || range.start % granularity != 0
                        || len == 0
                        || len % granularity != 0
                    {
                        return Err(RouteBankReservationReject::UnalignedExpertRange {
                            value: member.value,
                            expert,
                            offset: range.start,
                            len,
                            granularity,
                        });
                    }
                    prior_end = range.end;
                }
                if prior_end != member.catalog.tensor_len() {
                    return Err(RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason: "expert ranges do not exactly partition the tensor byte range"
                            .into(),
                    });
                }
            }
            let mut expert_counts = bank
                .lazy_members()
                .unwrap_or(&[])
                .iter()
                .map(|member| member.catalog.layout().experts);
            if let Some(first) = expert_counts.next()
                && expert_counts.any(|experts| experts != first)
            {
                return Err(RouteBankReservationReject::InconsistentExpertCount {
                    node: bank.group().node,
                });
            }
        }

        // Resolve every host artifact before reserving VA or charging either
        // governor tier. A materializer failure therefore cannot leave a
        // partially installed bank.
        let materialized = banks
            .iter()
            .flat_map(|bank| bank.lazy_members().unwrap_or(&[]))
            .map(|member| {
                let resident = member.weight.materialize().map_err(|error| {
                    RouteBankReservationReject::Materialization {
                        value: member.value,
                        reason: error.to_string(),
                    }
                })?;
                if resident.dtype != member.weight.dtype
                    || resident.shape != member.weight.shape
                    || resident.bytes().len() != member.catalog.tensor_len()
                {
                    return Err(RouteBankReservationReject::Materialization {
                        value: member.value,
                        reason: "resolved bytes differ from finalized dtype/shape/catalog".into(),
                    });
                }
                Ok((member.clone(), resident))
            })
            .collect::<Result<Vec<_>, RouteBankReservationReject>>()?;

        let context = self.runtime.cuda_context();
        let role = nxrt_memory_api::MemoryRole::Weights;
        let holder_seed = executor.get().wrapping_mul(2);
        let device_pool =
            nxrt_cuda_memory::virtual_memory::PhysicalHandlePool::new_isolated_at_location(
                Arc::clone(&context),
                device_ordinal,
                device_location,
                0,
                physical.governor.as_ref(),
                nxrt_memory_governor::HolderId::new(holder_seed.wrapping_add(0x1810)),
                role,
            )
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
        let host_pool =
            nxrt_cuda_memory::virtual_memory::PhysicalHandlePool::new_isolated_at_location(
                Arc::clone(&context),
                device_ordinal,
                host_location,
                0,
                physical.governor.as_ref(),
                nxrt_memory_governor::HolderId::new(holder_seed.wrapping_add(0x1811)),
                role,
            )
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
        let reservation_queue: Arc<dyn nxrt_cuda_memory::virtual_memory::DeferredReservationQueue> =
            Arc::clone(queue) as Arc<dyn nxrt_cuda_memory::virtual_memory::DeferredReservationQueue>;

        let health = RouteReservationHealth::new_scoped(
            provider,
            executor,
            artifact_generation,
            device_ordinal as u32,
            Arc::clone(&self.route_retirement_counters),
        )
        .ok_or_else(|| {
            RouteBankReservationReject::Reservation(
                "route-reservation generation identity exhausted".to_string(),
            )
        })?;
        let mut by_key = HashMap::new();
        let mut catalogs = HashMap::new();
        let mut allocators = HashMap::new();
        for (member, resident) in materialized {
            let allocator = Arc::new(
                nxrt_cuda_memory::vmm_allocator::CudaVmmAllocator::new_with_physical_pool_and_reservation_queue(
                    Arc::clone(&context),
                    expected_device,
                    device_ordinal,
                    member.catalog.tensor_len(),
                    physical.governor.as_ref(),
                    nxrt_memory_governor::HolderId::new(holder_seed.wrapping_add(0x1810)),
                    role,
                    Arc::clone(&device_pool),
                    Arc::clone(&reservation_queue),
                )
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?,
            );
            let full_range = 0..member.catalog.tensor_len();
            let ptr = allocator
                .allocate_committed(
                    member.catalog.tensor_len(),
                    granularity,
                    std::slice::from_ref(&full_range),
                )
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            let mut staging = self
                .runtime
                .alloc_pinned(member.catalog.tensor_len())
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            staging.as_mut_slice().copy_from_slice(resident.bytes());
            // SAFETY: `ptr` is the exact committed tensor reservation and the
            // pinned source remains live until the copy stream is synchronized.
            unsafe {
                self.runtime
                    .htod_async(staging.as_slice(), ptr.as_ptr() as CUdeviceptr)
            }
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            self.runtime
                .sync_copy_stream()
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            let reservation = Arc::new(RouteWeightReservation {
                identity: member.clone(),
                allocator: Arc::clone(&allocator),
                health: Arc::clone(&health),
                ptr: ptr.as_ptr() as CUdeviceptr,
                len: member.catalog.tensor_len(),
            });
            catalogs.insert(member.value, member.catalog.clone());
            allocators.insert(member.value, allocator);
            by_key.insert(member.value.0 as u64, reservation);
        }

        let set = Arc::new(RouteReservationSet {
            by_key,
            catalogs,
            allocators,
            device_pool,
            host_pool,
            groups: banks
                .iter()
                .filter(|bank| bank.lazy_members().is_some())
                .map(|bank| bank.group().clone())
                .collect(),
            health,
        });
        installed.insert(executor, Arc::clone(&set));
        Ok(Self::authorities_from_set(&set))
    }

    pub(super) fn authorities_from_set(set: &RouteReservationSet) -> RouteReservationAuthorities {
        RouteReservationAuthorities {
            catalogs: set.catalogs.clone(),
            allocators: set.allocators.clone(),
            device_pool: Arc::clone(&set.device_pool),
            host_pool: Arc::clone(&set.host_pool),
            groups: set.groups.clone(),
            health: Arc::clone(&set.health),
        }
    }

    pub fn route_reservation_authorities(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<RouteReservationAuthorities> {
        let installed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        installed
            .get(&executor)
            .map(|set| Self::authorities_from_set(set))
    }

    pub(crate) fn take_route_bank_reservations(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<RouteReservationRetirementResources> {
        let removed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&executor);
        removed.map(|set| RouteReservationRetirementResources {
            _allocators: set.allocators.values().cloned().collect(),
            _device_pool: Arc::clone(&set.device_pool),
            _host_pool: Arc::clone(&set.host_pool),
        })
    }

    pub fn remove_route_bank_reservations(&self, executor: ExecutorInstanceId) -> bool {
        self.take_route_bank_reservations(executor).is_some()
    }

    pub fn route_reservation_count(&self) -> usize {
        self.route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    pub(crate) fn route_reservation_resource_stats(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<(usize, u64)> {
        self.route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&executor)
            .map(|set| {
                (
                    set.allocators.len(),
                    set.by_key
                        .values()
                        .map(|reservation| reservation.len as u64)
                        .sum(),
                )
            })
    }

    pub fn route_reservation_retirement_stats(&self) -> RouteReservationRetirementStats {
        self.route_retirement_counters.snapshot()
    }

    pub(crate) fn route_weight_page(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        weight: &LazyWeight,
        device: DeviceId,
    ) -> Result<Option<PagedWeight>, WeightHandleError> {
        let reservation = {
            let installed = self
                .route_reservations
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            installed
                .get(&executor)
                .and_then(|set| set.by_key.get(&key))
                .cloned()
        };
        let Some(reservation) = reservation else {
            return Ok(None);
        };
        reservation.health.ensure_usable().map_err(|reason| {
            WeightHandleError::DeviceBinding(format!(
                "route-bank value key {key} is unavailable because its executor-scoped \
                 reservation was invalidated after a failed atomic residency transition: \
                 {reason}; tear down and rebuild the executor"
            ))
        })?;
        if weight.boundary != reservation.identity.weight.boundary
            || weight.dtype != reservation.identity.weight.dtype
            || weight.shape != reservation.identity.weight.shape
            || weight.regions != reservation.identity.weight.regions
            || weight.region_bytes_len() != reservation.len
        {
            return Err(WeightHandleError::DeviceBinding(format!(
                "route-bank value key {key} no longer matches its finalized property identity"
            )));
        }
        let reservation_device = reservation.allocator.device_key();
        let requested_device = nxrt_memory_api::DeviceKey::device(device.index);
        if device.device_type != DeviceType::Cuda || requested_device != reservation_device {
            return Err(WeightHandleError::DeviceBinding(format!(
                "route-bank value key {key} requested on {requested_device:?}, reservation is on \
                 {reservation_device:?}"
            )));
        }
        let ptr = reservation.ptr;
        let keep_alive: Arc<dyn std::any::Any + Send + Sync> = reservation;
        Ok(Some(PagedWeight::new(
            ptr as *const std::ffi::c_void,
            device,
            weight.region_bytes_len(),
            keep_alive,
        )))
    }

    /// The executor-scoped dedicated VMM reservation for one finalized bank
    /// member. Graph-local ValueIds cannot collide across sibling executors.
    pub fn coarse_route_bank_reservation(
        &self,
        executor: ExecutorInstanceId,
        value: nxrt_ir::ValueId,
    ) -> Option<Arc<crate::vmm_allocator::CudaVmmAllocator>> {
        self.route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&executor)?
            .allocators
            .get(&value)
            .cloned()
    }

    pub(crate) fn route_reservation_health(
        &self,
        executor: ExecutorInstanceId,
        value: ValueId,
    ) -> Option<Arc<RouteReservationHealth>> {
        let installed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let set = installed.get(&executor)?;
        set.allocators
            .contains_key(&value)
            .then(|| Arc::clone(&set.health))
    }

    /// #1810 Slice 5 — Apply a [`ResidencyPlan`] at the model-load coarse
    /// boundary, delegating to
    /// [`crate::coarse_residency::apply_residency_plan_at_boundary`].
    ///
    /// This is a thin, byte-identical-when-disabled convenience wrapper: it
    /// is off by default (gated by
    /// [`crate::coarse_residency::COARSE_RESIDENCY_ENABLE_ENV`]) and, when
    /// off, returns a no-op outcome without touching any allocator. When on,
    /// every mutation goes through the Slice-4 transition primitive with
    /// full safe-point / drain / rollback semantics.
    ///
    /// `expert_groups` should be
    /// [`nxrt_ep_api::expert_weight_groups`] derived from the same
    /// graph these catalogs came from, so multi-tensor logical experts
    /// (fc1/fc2/fc3/scales of one QMoE bank) are tiered atomically. Pass
    /// `&[]` to validate every value independently (no cross-tensor
    /// grouping).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_coarse_residency_plan(
        &self,
        plan: &nxrt_ep_api::ResidencyPlan,
        catalogs: &std::collections::HashMap<
            nxrt_ir::ValueId,
            nxrt_ir::weight_layout::WeightRegionCatalog,
        >,
        allocators: &std::collections::HashMap<
            nxrt_ir::ValueId,
            Arc<nxrt_cuda_memory::vmm_allocator::CudaVmmAllocator>,
        >,
        device_pool: &Arc<nxrt_cuda_memory::virtual_memory::PhysicalHandlePool>,
        host_pool: &Arc<nxrt_cuda_memory::virtual_memory::PhysicalHandlePool>,
        device_count: usize,
        device_ordinal: i32,
        expert_groups: &[nxrt_ep_api::ExpertWeightGroup],
    ) -> crate::coarse_residency::BoundaryApplicationOutcome {
        crate::coarse_residency::apply_residency_plan_at_boundary(
            &self.runtime,
            self,
            plan,
            catalogs,
            allocators,
            device_pool,
            host_pool,
            device_count,
            device_ordinal,
            expert_groups,
        )
    }

    /// Apply a coarse plan for an executor generation whose immutable artifact
    /// configuration already resolved route residency as enabled.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_resolved_coarse_residency_plan(
        &self,
        plan: &nxrt_ep_api::ResidencyPlan,
        catalogs: &std::collections::HashMap<
            nxrt_ir::ValueId,
            nxrt_ir::weight_layout::WeightRegionCatalog,
        >,
        allocators: &std::collections::HashMap<
            nxrt_ir::ValueId,
            Arc<nxrt_cuda_memory::vmm_allocator::CudaVmmAllocator>,
        >,
        device_pool: &Arc<nxrt_cuda_memory::virtual_memory::PhysicalHandlePool>,
        host_pool: &Arc<nxrt_cuda_memory::virtual_memory::PhysicalHandlePool>,
        device_count: usize,
        device_ordinal: i32,
        expert_groups: &[nxrt_ep_api::ExpertWeightGroup],
    ) -> crate::coarse_residency::BoundaryApplicationOutcome {
        crate::coarse_residency::apply_resolved_residency_plan_at_boundary(
            &self.runtime,
            self,
            plan,
            catalogs,
            allocators,
            device_pool,
            host_pool,
            device_count,
            device_ordinal,
            expert_groups,
        )
    }

    /// Prove residency for a QMoE-family dispatch and mint a guard that keeps
    /// this residency's resize seam closed until the guard is dropped.
    ///
    /// This wraps [`nxrt_ep_api::prove_routed_residency`] (pure
    /// validation over `catalog`) with the one piece only this residency
    /// owner can add: an unforgeable, counted lifetime. The bytes themselves
    /// are already resident by the time this is called — every input this
    /// method's caller (`execute_kernel`) is proving over has already been
    /// paged in via the existing `resident_mapped` call on the same
    /// dispatch — so this mints the typed attestation of *which* coverage
    /// claim (whole-bank, today always) the caller may rely on, and blocks
    /// `resize_safe_point` from reporting a safe point for as long as any
    /// guard remains alive, so a concurrent resize cannot relocate or unmap
    /// what this dispatch was just promised is resident.
    pub fn acquire_routed_residency(
        self: &Arc<Self>,
        requirement: nxrt_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
    ) -> RoutedResidencyGuard {
        let proof = nxrt_ep_api::prove_routed_residency(requirement, catalog);
        self.routed_guards_active.fetch_add(1, Ordering::SeqCst);
        RoutedResidencyGuard {
            proof,
            residency: Arc::clone(self),
            _reservation_use: None,
        }
    }

    pub(crate) fn acquire_route_reservation_use(
        self: &Arc<Self>,
        executor: ExecutorInstanceId,
        device_ordinal: u32,
        requirement: nxrt_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &nxrt_ir::weight_layout::WeightRegionCatalog,
        health: Arc<RouteReservationHealth>,
    ) -> Result<RoutedResidencyGuard, String> {
        let generation = health.generation().ok_or_else(|| {
            "route reservation use requires an executor/device/generation identity".to_string()
        })?;
        let reservation_use = health.acquire_use(executor, device_ordinal, generation)?;
        let proof = nxrt_ep_api::prove_routed_residency(requirement, catalog);
        self.routed_guards_active.fetch_add(1, Ordering::SeqCst);
        Ok(RoutedResidencyGuard {
            proof,
            residency: Arc::clone(self),
            _reservation_use: Some(reservation_use),
        })
    }
}
