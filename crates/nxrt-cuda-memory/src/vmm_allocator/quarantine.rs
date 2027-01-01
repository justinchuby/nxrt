use super::*;

impl CudaVmmAllocator {
    /// Spans this arena still owns after a release that could not finish.
    ///
    /// Empty in a correct run. A non-empty list is a standing fault: the
    /// address ranges named here are permanently withdrawn from the arena and
    /// their physical bytes stay charged.
    pub fn quarantined_spans(&self) -> Vec<QuarantinedSpan> {
        self.lock().spans.quarantine.values().cloned().collect()
    }

    /// Physical bytes this arena owns but could not release.
    pub fn quarantined_owned_bytes(&self) -> u64 {
        self.lock()
            .spans
            .quarantine
            .values()
            .map(|span| span.retained_owned_bytes)
            .sum()
    }

    /// Attach a deterministic driver fault plan to this allocator's backing.
    ///
    /// Test-only, and scoped to this allocator: no other allocator, pool or
    /// test in the same process can observe the injected faults.
    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn install_driver_faults(&mut self, plan: Arc<crate::release::DriverFaultPlan>) {
        self.backing = self.backing.clone().with_driver_faults(plan);
    }

    /// Declare a CUDA graph capture (or replay window) open on this allocator.
    ///
    /// While the returned guard is alive, [`commit_shared_prefix`] refuses to
    /// map a shared prefix, because `cuMemMap` inside a capture returns
    /// `CUDA_SUCCESS` but is not proven replayable (#727/#777). This turns the
    /// "never map inside a captured region" rule into an enforced error rather
    /// than a comment. Nest freely: the gate lifts when the last guard drops.
    ///
    /// [`commit_shared_prefix`]: Self::commit_shared_prefix
    pub fn enter_graph_capture(&self) -> SharedPrefixCaptureGuard<'_> {
        self.capture_depth.fetch_add(1, Ordering::AcqRel);
        SharedPrefixCaptureGuard { allocator: self }
    }

    /// Create a pinned, read-only shared prefix of `bytes`, rounded up to whole
    /// granules and charged **once** on the owned axis.
    ///
    /// The prefix's physical granules are created through the same #740 pool as
    /// every other allocation here — there is no second allocator and no
    /// per-sequence physical reservation. Fill the prefix's KV once through
    /// [`SharedPrefix::device_ptr`], then map it into each sequence with
    /// [`commit_shared_prefix`](Self::commit_shared_prefix).
    ///
    /// Errors, rather than mis-mapping, when this allocator was built without
    /// the production physical-handle pool: a shared prefix is defined by
    /// physical-handle identity across reservations, which only the pool
    /// provides.
    pub fn create_shared_prefix(&self, bytes: usize) -> Result<SharedPrefix, MemoryError> {
        if bytes == 0 {
            return Err(invalid(
                bytes,
                String::from("a shared prefix must cover at least one byte"),
            ));
        }
        let granularity = self.lock().spans.granularity;
        let granule_count = bytes.div_ceil(granularity);
        let reservation = self
            .backing
            .reserve_and_map_shared_prefix(granule_count)
            .map_err(|error| invalid(bytes, format!("shared prefix reservation: {error}")))?;
        Ok(SharedPrefix {
            reservation,
            device: self.device,
            authority: self.physical_pool_authority(),
            requested_bytes: bytes,
        })
    }

    pub(super) fn validate_shared_prefix_source(
        &self,
        prefix: &SharedPrefix,
        requested: usize,
    ) -> Result<(), MemoryError> {
        if prefix.device != self.device {
            return Err(invalid(
                requested,
                format!(
                    "shared prefix belongs to device {:?} but this allocator serves {:?}",
                    prefix.device, self.device
                ),
            ));
        }
        match (prefix.authority, self.physical_pool_authority()) {
            (Some(prefix_authority), Some(self_authority))
                if prefix_authority == self_authority =>
            {
                Ok(())
            }
            (None, _) | (_, None) => Err(invalid(
                requested,
                String::from(
                    "shared prefix requires the production physical-handle pool on both the \
                     prefix and the committing allocator",
                ),
            )),
            _ => Err(invalid(
                requested,
                String::from(
                    "shared prefix was created under a different pool authority than this \
                     allocator",
                ),
            )),
        }
    }

    /// Estimate the incremental owned bytes to admit one more sharer.
    ///
    /// A compatible prefix is already owned and costs zero. Foreign device or
    /// pool-authority inputs are rejected before reporting a cost, exactly as
    /// the mapping operation rejects them.
    pub fn incremental_owned_bytes_for_shared_prefix(
        &self,
        prefix: &SharedPrefix,
    ) -> Result<u64, MemoryError> {
        self.validate_shared_prefix_source(prefix, prefix.requested_bytes)?;
        Ok(0)
    }

    /// Map `prefix` into the live allocation `ptr` at `byte_offset`,
    /// **read-only**, taking one granule-reference per shared granule.
    ///
    /// The prefix's physical handles are already owned, so this maps existing
    /// memory: it charges **zero** incremental owned bytes and keeps the shared
    /// granules alive until the last sharer (or the prefix owner) leaves. Every
    /// mapped granule is `PROT_READ`, so a mis-targeted store faults loudly
    /// (Q3) instead of corrupting another request's KV.
    ///
    /// Errors — never mis-maps — when:
    ///
    /// * a graph capture is declared open (see [`enter_graph_capture`]);
    /// * `prefix` belongs to a different device or pool authority;
    /// * `byte_offset` is not granule-aligned, or the prefix would not fit
    ///   inside the allocation there;
    /// * `ptr` is not a live allocation of exactly `allocation_bytes`;
    /// * any target granule is already committed (this never overlays live KV).
    ///
    /// [`enter_graph_capture`]: Self::enter_graph_capture
    pub fn commit_shared_prefix(
        &self,
        prefix: &SharedPrefix,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        byte_offset: usize,
    ) -> Result<SharedPrefixCommit, MemoryError> {
        let _section = crate::capture_gate::synchronizing_section();
        if self.capture_depth.load(Ordering::Acquire) > 0 {
            return Err(invalid(
                allocation_bytes,
                String::from(
                    "cannot map a shared prefix while a graph capture is open: cuMemMap inside a \
                     capture is not proven replayable (#727/#777)",
                ),
            ));
        }
        self.validate_shared_prefix_source(prefix, allocation_bytes)?;

        let mut arena = self.lock();
        let granularity = arena.spans.granularity;
        if !byte_offset.is_multiple_of(granularity) {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "shared prefix offset {byte_offset} is not granule-aligned ({granularity}); a \
                     shared prefix maps whole physical granules"
                ),
            ));
        }
        let prefix_bytes = prefix.granule_count() * prefix.granularity();
        if prefix.granularity() != granularity {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "shared prefix granularity {} does not match this arena's {granularity}",
                    prefix.granularity()
                ),
            ));
        }
        let end = byte_offset.checked_add(prefix_bytes).ok_or_else(|| {
            invalid(
                allocation_bytes,
                format!("shared prefix at offset {byte_offset} overflows the address space"),
            )
        })?;
        if end > allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "shared prefix {byte_offset}..{end} exceeds the allocation of \
                     {allocation_bytes} bytes"
                ),
            ));
        }

        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let address = ptr.as_ptr() as usize;
        let Some(offset) = address.checked_sub(base) else {
            return Err(invalid(
                allocation_bytes,
                String::from("shared prefix pointer is below the VMM arena reservation"),
            ));
        };
        let Some(live) = arena.spans.live.get(&offset) else {
            return Err(invalid(
                allocation_bytes,
                String::from("shared prefix pointer is not a live VMM allocation"),
            ));
        };
        if live.len != allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "shared prefix allocation size {allocation_bytes} does not match live VMM \
                     allocation size {}",
                    live.len
                ),
            ));
        }

        if !(offset + byte_offset).is_multiple_of(granularity) {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "shared prefix target address (allocation offset {offset} + {byte_offset}) is \
                     not granule-aligned ({granularity}); allocate the sequence at granule \
                     alignment so its prefix maps whole physical granules"
                ),
            ));
        }

        let first_granule = (offset + byte_offset) / granularity;
        let granule_count = prefix.granule_count();
        arena.spans.validate_shared_prefix_target(
            first_granule..first_granule + granule_count,
            allocation_bytes,
        )?;

        // Map every granule read-only, unwinding cleanly on any failure so a
        // partial map never lingers.
        let mut mapped: Vec<usize> = Vec::with_capacity(granule_count);
        for i in 0..granule_count {
            let granule = first_granule + i;
            let handle = prefix.reservation.handle(i).ok_or_else(|| {
                invalid(
                    allocation_bytes,
                    format!("shared prefix has no handle for granule {i}"),
                )
            })?;
            match self.backing.map_shared_prefix_readonly(
                &mut arena.reservation,
                granule * granularity,
                handle,
            ) {
                Ok(()) => mapped.push(granule),
                Err(error) => {
                    // Unmap what this call mapped. The handle goes back to the
                    // pool's shared refcount, not to `available`, so the other
                    // sharers and the prefix owner keep the physical granule:
                    // its lifetime is the union of every mapping, and a failed
                    // sharer must not shorten it.
                    let mut residual = Vec::new();
                    // The granule that just failed may itself still be mapped:
                    // `map_shared_prefix_readonly` records the block when its
                    // own cleanup unmap fails. Leaving it out here would let
                    // the arena believe an address with a live read-only
                    // mapping under it is free.
                    let failed_offset = granule * granularity;
                    residual.extend(
                        arena
                            .reservation
                            .mapped_blocks()
                            .iter()
                            .copied()
                            .filter(|block| block.offset == failed_offset),
                    );
                    for &done in &mapped {
                        let report = self.backing.release_range_reporting(
                            &mut arena.reservation,
                            done * granularity,
                            granularity,
                        );
                        residual.extend(report.still_mapped.iter().copied());
                        residual.extend(report.unmapped_handle_owned.iter().copied());
                    }
                    for block in &residual {
                        // Never entered `granule_refs` in the first place, so
                        // taking a reference here is what keeps a granule whose
                        // mapping survived from being handed out again, and
                        // charging `committed` keeps the mapped-byte gauge
                        // truthful about memory that really is mapped.
                        let granule = block.offset / granularity;
                        arena.spans.granule_refs[granule] = 1;
                        arena.spans.poisoned.insert(granule);
                        arena.spans.committed += granularity;
                        note_commit(granularity);
                    }
                    if residual.is_empty() {
                        return Err(invalid(
                            allocation_bytes,
                            format!("shared prefix mapping: {error}"),
                        ));
                    }
                    return Err(invalid(
                        allocation_bytes,
                        format!(
                            "shared prefix mapping: {error}; rolling back left {} granule(s) \
                             ({} B) mapped and owned, which are quarantined and can never be \
                             committed again",
                            residual.len(),
                            block_bytes(&residual),
                        ),
                    ));
                }
            }
        }

        for &granule in &mapped {
            arena.spans.granule_refs[granule] = 1;
            arena.spans.committed += granularity;
            note_commit(granularity);
        }
        if let Some(live) = arena.spans.live.get_mut(&offset) {
            live.committed.extend(mapped.iter().copied());
        }

        Ok(SharedPrefixCommit {
            additional_owned_bytes: 0,
            newly_mapped_bytes: (granule_count * granularity) as u64,
            granules: granule_count,
        })
    }

    pub(super) fn uncommitted_granules(
        &self,
        arena: &Arena,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        byte_offset: usize,
        bytes: usize,
    ) -> Result<(usize, Vec<usize>), MemoryError> {
        let end = byte_offset.checked_add(bytes).ok_or_else(|| {
            invalid(
                allocation_bytes,
                format!("commit range offset {byte_offset} plus {bytes} bytes overflows"),
            )
        })?;
        if end > allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "commit range {byte_offset}..{end} exceeds allocation of {allocation_bytes} bytes"
                ),
            ));
        }
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let address = ptr.as_ptr() as usize;
        let Some(offset) = address.checked_sub(base) else {
            return Err(invalid(
                allocation_bytes,
                "commit pointer is below the VMM arena reservation".to_string(),
            ));
        };
        let Some(live) = arena.spans.live.get(&offset) else {
            return Err(invalid(
                allocation_bytes,
                quarantine_or(arena, offset, "commit pointer is not a live VMM allocation"),
            ));
        };
        if live.len != allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "commit allocation size {allocation_bytes} does not match live VMM allocation size {}",
                    live.len
                ),
            ));
        }
        if bytes == 0 {
            return Ok((offset, Vec::new()));
        }
        let absolute = offset + byte_offset..offset + end;
        let granules = arena
            .spans
            .granules(absolute.start, absolute.len())
            .filter(|granule| !live.committed.contains(granule))
            .collect();
        Ok((offset, granules))
    }
}
