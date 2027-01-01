use super::*;

impl CudaVmmAllocator {
    /// Estimate new authority-owned physical bytes needed to back a live span.
    ///
    /// This is an observation only. Callers making an admission decision must
    /// use [`Self::try_commit_span`] for the race-safe check-and-commit.
    pub fn incremental_owned_bytes_for_span(
        &self,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        byte_offset: usize,
        bytes: usize,
    ) -> Result<u64, MemoryError> {
        let arena = self.lock();
        let (offset, granules) =
            self.uncommitted_granules(&arena, ptr, allocation_bytes, byte_offset, bytes)?;
        let _ = offset;
        let handles = granules
            .into_iter()
            .filter(|&granule| arena.spans.granule_refs[granule] == 0)
            .count();
        Ok(self.backing.incremental_owned_bytes_for_handles(handles))
    }

    pub fn incremental_mapped_bytes_for_span(
        &self,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        byte_offset: usize,
        bytes: usize,
    ) -> Result<u64, MemoryError> {
        let arena = self.lock();
        let (_, granules) =
            self.uncommitted_granules(&arena, ptr, allocation_bytes, byte_offset, bytes)?;
        Ok(granules
            .into_iter()
            .filter(|&granule| arena.spans.granule_refs[granule] == 0)
            .count()
            .saturating_mul(arena.spans.granularity) as u64)
    }

    /// Atomically check physical headroom and commit a live allocation span.
    ///
    /// The arena lock fixes the span's granule coverage while the pool checkout
    /// consumes either an already-owned retained handle (zero incremental
    /// bytes) or creates a new handle under the authority lease. Concurrent
    /// allocators can make an estimate stale, but cannot make this transaction
    /// exceed `max_additional_owned_bytes` or the governor's physical limit.
    pub fn try_commit_span(
        &self,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        byte_offset: usize,
        bytes: usize,
        max_additional_mapped_bytes: u64,
        max_additional_owned_bytes: u64,
    ) -> Result<SpanCommit, MemoryError> {
        let _section = crate::capture_gate::synchronizing_section();
        let mut arena = self.lock();
        let (offset, granules) =
            self.uncommitted_granules(&arena, ptr, allocation_bytes, byte_offset, bytes)?;
        let handles = granules
            .iter()
            .filter(|&&granule| arena.spans.granule_refs[granule] == 0)
            .count();
        let required = self.backing.incremental_owned_bytes_for_handles(handles);
        let required_mapped = handles.saturating_mul(arena.spans.granularity) as u64;
        if required_mapped > max_additional_mapped_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "candidate requires {required_mapped} incremental mapped bytes but only \
                     {max_additional_mapped_bytes} bytes of weight-zone headroom are available"
                ),
            ));
        }
        if required > max_additional_owned_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "candidate requires {required} incremental committed bytes but only \
                     {max_additional_owned_bytes} bytes of physical headroom are available"
                ),
            ));
        }
        let (claimed, commit) =
            self.claim_granules_limited(&mut arena, granules, max_additional_owned_bytes, None)?;
        if let Some(live) = arena.spans.live.get_mut(&offset) {
            live.committed.extend(claimed);
        }
        Ok(commit)
    }

    /// Release a live allocation and report physical bytes actually unmapped.
    ///
    /// Migration adapter over [`deallocate_span_outcome`]. Zero here means
    /// "nothing was unmapped", which is a legitimate answer for an allocation
    /// with no committed granules *and* for one whose release was quarantined;
    /// callers that must tell those apart use the structured form.
    ///
    /// [`deallocate_span_outcome`]: Self::deallocate_span_outcome
    pub fn deallocate_span(&self, ptr: NonNull<u8>) -> u64 {
        self.deallocate_span_outcome(ptr).unmapped_bytes()
    }

    /// Release a live allocation, reporting what is still owned afterwards.
    ///
    /// This is the honest whole-allocation release:
    ///
    /// * [`AllocationReleaseOutcome::Complete`] — the address range is back in
    ///   the free list and nothing is owed. Zero unmapped bytes is a normal
    ///   complete result: the allocation may have committed nothing, or every
    ///   granule under it may still be shared with a live neighbour.
    /// * [`AllocationReleaseOutcome::Quarantined`] — some CUDA mutation
    ///   succeeded and a later one did not. The address range is **not**
    ///   returned to the free list, the residual mappings and handles stay
    ///   owned, and the outcome carries both.
    /// * [`AllocationReleaseOutcome::Failed`] — nothing was mutated, because
    ///   the pointer named no live allocation of this arena.
    ///
    /// The address range only returns to the free list once every mapping and
    /// handle under it has reached a terminal state, which is what stops a
    /// later allocation from inheriting a stale mapping.
    pub fn deallocate_span_outcome(&self, ptr: NonNull<u8>) -> AllocationReleaseOutcome {
        let _section = crate::capture_gate::synchronizing_section();
        let mut arena = self.lock();
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let address = ptr.as_ptr() as usize;
        let Some(offset) = address.checked_sub(base) else {
            return AllocationReleaseOutcome::failed(format!(
                "address {address:#x} is below this VMM arena reservation ({base:#x}); nothing \
                 was released"
            ));
        };
        if let Some(span) = arena.spans.quarantine.get(&offset) {
            return AllocationReleaseOutcome::failed(format!(
                "address {address:#x} names a span quarantined after a failed release ({}); it \
                 retains {} B of physical ownership and can never be released, reused, or \
                 committed again: {}",
                span.reason,
                span.retained_owned_bytes,
                span.fault_summary(),
            ));
        }
        let Some(live) = arena.spans.live.remove(&offset) else {
            return AllocationReleaseOutcome::failed(format!(
                "address {address:#x} is not a live allocation of this VMM arena; it was already \
                 released or never came from here"
            ));
        };
        let (len, align) = (live.len, live.align);
        let release = self.drop_granule_references(&mut arena, &live.committed);
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let outcome = release.outcome(len as u64, base + offset, align);
        if release.is_complete() {
            arena.spans.give_back(offset, len);
            return outcome;
        }
        let record = self.quarantine_record(
            &arena,
            offset,
            len,
            align,
            release,
            QuarantineReason::PartialRelease,
        );
        arena.spans.quarantine_span(record);
        outcome
    }

    /// Decommit part of a live allocation, transactionally.
    ///
    /// Either the requested granules are unmapped and the allocation stays
    /// live with exactly the topology the caller asked for, or the topology it
    /// had is restored. There is no third answer in which part of a live
    /// allocation is missing: a decommit that unmapped two of three granules
    /// and stopped would leave a live buffer with a hole in it, and the caller
    /// would keep using it.
    ///
    /// Rollback works because the unmap phase retains every physical handle
    /// until it is known complete — a handle already given back cannot be
    /// mapped in again. If the rollback itself fails, the whole allocation is
    /// quarantined rather than reported as restored.
    pub fn decommit_allocation_range_outcome(
        &self,
        ptr: NonNull<u8>,
        allocation_bytes: usize,
        byte_offset: usize,
        bytes: usize,
    ) -> Result<DecommitOutcome, MemoryError> {
        let end = byte_offset.checked_add(bytes).ok_or_else(|| {
            invalid(
                allocation_bytes,
                format!("decommit range offset {byte_offset} plus {bytes} bytes overflows"),
            )
        })?;
        if end > allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "decommit range {byte_offset}..{end} exceeds allocation of \
                     {allocation_bytes} bytes"
                ),
            ));
        }
        let _section = crate::capture_gate::synchronizing_section();
        let mut arena = self.lock();
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let address = ptr.as_ptr() as usize;
        let Some(offset) = address.checked_sub(base) else {
            return Err(invalid(
                allocation_bytes,
                "decommit pointer is below the VMM arena reservation".to_string(),
            ));
        };
        if let Some(span) = arena.spans.quarantine.get(&offset) {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "decommit pointer names a span quarantined after a failed release ({}); it \
                     retains {} B of physical ownership and can never be committed or decommitted \
                     again",
                    span.reason, span.retained_owned_bytes,
                ),
            ));
        }
        let Some(live) = arena.spans.live.get(&offset) else {
            return Err(invalid(
                allocation_bytes,
                "decommit pointer is not a live VMM allocation".to_string(),
            ));
        };
        if live.len != allocation_bytes {
            return Err(invalid(
                allocation_bytes,
                format!(
                    "decommit allocation size {allocation_bytes} does not match live VMM \
                     allocation size {}",
                    live.len
                ),
            ));
        }
        if bytes == 0 {
            return Ok(DecommitOutcome::Complete {
                accounting: DecommitAccounting::default(),
            });
        }
        let granularity = arena.spans.granularity;
        let align = live.align;
        let len = live.len;
        let absolute_start = offset + byte_offset;
        let absolute_end = offset + end;
        let requested = live
            .committed
            .iter()
            .copied()
            .filter(|granule| {
                let start = granule * granularity;
                start >= absolute_start && start < absolute_end
            })
            .collect::<BTreeSet<_>>();
        if requested.is_empty() {
            return Ok(DecommitOutcome::Complete {
                accounting: DecommitAccounting::default(),
            });
        }
        // References are not dropped until the driver work is known to have
        // succeeded, so a rollback needs no compensating re-increment: the
        // counts were never touched.
        let releasable = requested
            .iter()
            .copied()
            .filter(|&granule| arena.spans.granule_refs[granule] == 1)
            .collect::<Vec<_>>();
        let blocks = releasable
            .iter()
            .flat_map(|&granule| {
                arena
                    .reservation
                    .mapped_blocks()
                    .iter()
                    .copied()
                    .filter(move |block| block.offset / granularity == granule)
            })
            .collect::<Vec<_>>();
        let decommit = self
            .backing
            .decommit_blocks_transactional(&mut arena.reservation, blocks);
        match decommit {
            RangeDecommit::Unmapped(report) => {
                let unmapped = report.unmapped_bytes();
                for &granule in &requested {
                    match arena.spans.granule_refs[granule].checked_sub(1) {
                        Some(remaining) => arena.spans.granule_refs[granule] = remaining,
                        None => {
                            GLOBAL_REF_UNDERFLOWS.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                if unmapped > 0 {
                    arena.spans.committed = arena.spans.committed.saturating_sub(unmapped as usize);
                    note_release(unmapped as usize);
                }
                self.give_back_lease(&mut arena, block_bytes(&report.settled) as usize);
                if let Some(live) = arena.spans.live.get_mut(&offset) {
                    for granule in &requested {
                        live.committed.remove(granule);
                    }
                }
                Ok(DecommitOutcome::Complete {
                    accounting: DecommitAccounting {
                        requested_bytes: bytes as u64,
                        unmapped_bytes: unmapped,
                        quarantined_owned_bytes: block_bytes(&report.unmapped_handle_owned),
                    },
                })
            }
            RangeDecommit::RolledBack(fault) => Ok(DecommitOutcome::RolledBack {
                reason: fault.to_string(),
            }),
            RangeDecommit::Poisoned {
                still_mapped,
                unmapped_handle_owned,
                faults,
            } => {
                // The mapping topology is neither the old one nor the new one,
                // so the allocation cannot honestly be called live. Retire it
                // whole, keeping its address range and every residual.
                let unmapped = block_bytes(&unmapped_handle_owned);
                if unmapped > 0 {
                    arena.spans.committed = arena.spans.committed.saturating_sub(unmapped as usize);
                    note_release(unmapped as usize);
                }
                let live = arena.spans.live.remove(&offset);
                let mut retained = live.map(|live| live.committed).unwrap_or_default();
                for block in &unmapped_handle_owned {
                    let granule = block.offset / granularity;
                    arena.spans.granule_refs[granule] = 0;
                    retained.remove(&granule);
                }
                for block in &still_mapped {
                    let granule = block.offset / granularity;
                    arena.spans.granule_refs[granule] = 1;
                    arena.spans.poisoned.insert(granule);
                }
                // Granules of this allocation that the failed decommit never
                // touched are still mapped and still owned by the quarantined
                // span; nothing may unmap them again.
                let mut still_mapped = still_mapped;
                let untouched = retained
                    .iter()
                    .filter(|&&granule| {
                        still_mapped
                            .iter()
                            .all(|block| block.offset / granularity != granule)
                    })
                    .filter_map(|&granule| {
                        arena
                            .reservation
                            .mapped_blocks()
                            .iter()
                            .copied()
                            .find(|block| block.offset / granularity == granule)
                    })
                    .collect::<Vec<_>>();
                for block in untouched {
                    arena.spans.poisoned.insert(block.offset / granularity);
                    still_mapped.push(block);
                }
                still_mapped.sort_unstable_by_key(|block| block.offset);
                let record = self.quarantine_record(
                    &arena,
                    offset,
                    len,
                    align,
                    SpanReleaseReport {
                        settled: Vec::new(),
                        still_mapped,
                        unmapped_handle_owned,
                        faults,
                    },
                    QuarantineReason::PartialRelease,
                );
                let residual = record.residual();
                let reason = record.fault_summary();
                arena.spans.quarantine_span(record);
                Ok(DecommitOutcome::Quarantined {
                    accounting: DecommitAccounting {
                        requested_bytes: bytes as u64,
                        unmapped_bytes: unmapped,
                        quarantined_owned_bytes: unmapped,
                    },
                    residual,
                    reason,
                })
            }
        }
    }
}
