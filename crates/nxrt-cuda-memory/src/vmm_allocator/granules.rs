use super::*;

impl CudaVmmAllocator {
    /// Commit every granule in `range` that is not already mapped, leasing the
    /// bytes first.
    ///
    /// Leasing before mapping is the same order [`VirtualBuffer`] uses and for
    /// the same reason: a refusal that has already taken device memory makes
    /// the budget decorative.
    ///
    /// [`VirtualBuffer`]: nxrt_virtual_memory::VirtualBuffer
    pub(super) fn claim_granules(
        &self,
        arena: &mut Arena,
        granules: impl IntoIterator<Item = usize>,
    ) -> Result<BTreeSet<usize>, MemoryError> {
        self.claim_granules_limited(arena, granules, u64::MAX, None)
            .map(|(claimed, _)| claimed)
            .map_err(Into::into)
    }

    pub(super) fn claim_granules_limited(
        &self,
        arena: &mut Arena,
        granules: impl IntoIterator<Item = usize>,
        max_additional_owned_bytes: u64,
        mut capacity: Option<&mut MappedPhysicalCapacityToken>,
    ) -> Result<(BTreeSet<usize>, SpanCommit), RangeCommitFailure> {
        let granularity = arena.spans.granularity;
        let claimed = granules.into_iter().collect::<BTreeSet<_>>();
        // Fail closed before touching the driver: a poisoned granule is one
        // whose old mapping could not be removed, so committing over it would
        // either be refused by CUDA or, worse, quietly alias live memory.
        if let Some(granule) = arena.spans.first_poisoned(claimed.iter().copied()) {
            return Err(invalid(
                claimed.len().saturating_mul(granularity),
                format!(
                    "granule {granule} has a retained or unverified CUDA mapping; settle the \
                     exact failed commit or restart the CUDA context/process before remapping it"
                ),
            )
            .into());
        }
        let mut shared_claimed = BTreeSet::new();
        let mut newly_mapped = Vec::new();
        for &granule in &claimed {
            if arena.spans.granule_refs[granule] > 0 {
                arena.spans.granule_refs[granule] += 1;
                shared_claimed.insert(granule);
            } else {
                newly_mapped.push(granule);
            }
        }
        if newly_mapped.is_empty() {
            return Ok((claimed, SpanCommit::default()));
        }
        let mapped_bytes = newly_mapped.len().saturating_mul(granularity);
        let offsets = newly_mapped
            .iter()
            .map(|granule| granule * granularity)
            .collect::<Vec<_>>();
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.take(arena, mapped_bytes, capacity.as_deref_mut())?;
            Ok::<_, MemoryError>(self.backing.commit_offsets_with_owned_limit_and_capacity(
                &mut arena.reservation,
                &offsets,
                max_additional_owned_bytes,
                capacity,
            ))
        }));
        let additional_owned = match attempt {
            Ok(Ok(Ok(bytes))) => bytes,
            Ok(Err(error)) => {
                self.release_granules(arena, &shared_claimed);
                return Err(error.into());
            }
            Err(payload) => {
                std::mem::forget(payload);
                arena.reservation.retain_unknown_commit();
                let outcome = arena.spans.record_unknown_commit(
                    invalid(mapped_bytes, "range commit panicked without an exact mapping outcome; no new ranges were published and the CUDA arena remains charged; restart the CUDA context/process".into()),
                    &newly_mapped,
                );
                self.release_granules(arena, &shared_claimed);
                return Err(outcome);
            }
            Ok(Ok(Err(failure))) => {
                // Both are read before `failure.error` is moved out below.
                // `rendered` is the whole account, residual included, and is
                // only used where nothing else carries the cause; the typed
                // arm keeps the cause in `source` and so must not restate it
                // in `detail`, or a reader is shown the same sentence twice.
                let rendered = failure.to_string();
                let mapped = block_bytes(&failure.residual_mapped);
                let unmapped = block_bytes(&failure.residual_unmapped);
                let clean = failure.unwound_cleanly();
                let residual_bytes = mapped + unmapped;
                let residual_note = if clean {
                    String::new()
                } else {
                    format!(
                        " (rollback retained {residual_bytes} B across {} mapped and {} \
                         unmapped handle(s))",
                        failure.residual_mapped.len(),
                        failure.residual_unmapped.len()
                    )
                };
                let error = match failure.error {
                    nxrt_virtual_memory::VirtualMemoryError::Delegated {
                        operation: "growing physical handle pool lease",
                        source,
                    } => MemoryError::CapacityUnavailable {
                        tier: "device",
                        requested: mapped_bytes as u64,
                        available: 0,
                        role: self.role,
                        detail: format!(
                            "cuMemMap could not grow the physical handle pool{residual_note}"
                        ),
                        // Carried whole rather than folded into `detail`: an
                        // admission caller needs to tell "we declined, retry
                        // smaller" from "the driver failed, give up", and only
                        // the typed refusal says which this was.
                        source: Some(source),
                    },
                    _ => invalid(mapped_bytes, format!("cuMemMap: {rendered}")),
                };
                let outcome = arena.spans.record_mapping_failure(
                    error,
                    failure.residual_mapped,
                    failure.residual_unmapped,
                );
                for _ in 0..mapped / granularity as u64 {
                    note_commit(granularity);
                }
                self.give_back_lease(arena, mapped_bytes.saturating_sub(residual_bytes as usize));
                self.release_granules(arena, &shared_claimed);
                return Err(outcome);
            }
        };
        for granule in newly_mapped {
            arena.spans.granule_refs[granule] = 1;
            arena.spans.committed += granularity;
            note_commit(granularity);
        }
        Ok((
            claimed,
            SpanCommit {
                additional_owned_bytes: additional_owned,
                newly_mapped_bytes: mapped_bytes as u64,
            },
        ))
    }

    pub(super) fn take(
        &self,
        arena: &mut Arena,
        bytes: usize,
        capacity: Option<&mut MappedPhysicalCapacityToken>,
    ) -> Result<(), MemoryError> {
        if matches!(
            self.backing.physical_memory_accounting(),
            PhysicalMemoryAccounting::Backing { .. }
        ) {
            Ok(())
        } else {
            match capacity {
                Some(capacity) => arena
                    .lease
                    .grow_from_mapped_capacity(capacity, bytes as u64),
                None => arena.lease.grow(bytes as u64),
            }
        }
    }

    pub(super) fn give_back_lease(&self, arena: &mut Arena, bytes: usize) {
        if matches!(
            self.backing.physical_memory_accounting(),
            PhysicalMemoryAccounting::Buffer
        ) {
            arena.lease.shrink(bytes as u64);
        }
    }

    /// Drop this allocation's claims, unmapping whatever it was the last user
    /// of, and report exactly what would not go away.
    pub(super) fn release_granules(&self, arena: &mut Arena, granules: &BTreeSet<usize>) {
        let _ = self.drop_granule_references(arena, granules);
    }

    /// Give up one reference per granule and release the ones that reach zero.
    ///
    /// The two accounting axes are settled separately and each exactly once:
    ///
    /// * a block that is unmapped refunds the **mapped** axis (arena committed
    ///   bytes and the process gauge) whether or not its handle could then be
    ///   given back;
    /// * a block whose handle could not be given back keeps its **owned**
    ///   bytes charged, in the pool or on the reservation, because the driver
    ///   has not confirmed the physical memory is gone.
    ///
    /// A run whose unmap fails refunds neither: nothing was mutated, so its
    /// granule keeps a retained reference and is poisoned rather than silently
    /// re-entering circulation.
    pub(super) fn drop_granule_references(
        &self,
        arena: &mut Arena,
        granules: &BTreeSet<usize>,
    ) -> SpanReleaseReport {
        let granularity = arena.spans.granularity;
        let mut releasable = Vec::new();
        for &granule in granules {
            match arena.spans.granule_refs[granule].checked_sub(1) {
                Some(0) => releasable.push(granule),
                Some(remaining) => arena.spans.granule_refs[granule] = remaining,
                None => {
                    // Already released. Continuing is the safe action --
                    // unmapping here would pull memory out from under
                    // whichever allocation still holds the granule.
                    //
                    // But reaching this line at all means the reference counts
                    // no longer balance. It is counted for release builds and
                    // asserted in debug builds, rather than panicking from a
                    // Drop-reachable path and aborting during unwinding.
                    GLOBAL_REF_UNDERFLOWS.fetch_add(1, Ordering::Relaxed);
                    debug_assert!(
                        false,
                        "vmm arena: released granule {granule} whose reference count was \
                         already zero -- some allocation committed it without taking a \
                         reference, or freed it twice"
                    );
                }
            }
        }
        let mut result = SpanReleaseReport::default();
        for (start, end) in contiguous_granule_runs(releasable) {
            let report = self.backing.release_range_reporting(
                &mut arena.reservation,
                start * granularity,
                (end - start) * granularity,
            );
            let unmapped = arena.spans.settle_release_run(start..end, &report);
            if unmapped > 0 {
                note_release(unmapped as usize);
            }
            self.give_back_lease(arena, block_bytes(&report.settled) as usize);
            result.merge(report);
        }
        result
    }

    /// Undo a half-built allocation, keeping whatever will not let go.
    ///
    /// Returning the address range to the free list here is only correct when
    /// every granule this allocation had already claimed came all the way
    /// back. If any did not, the range is quarantined instead: an allocation
    /// that failed to be born still owns physical memory, and handing its
    /// address to the next caller is the same defect as handing out a
    /// partially released one.
    pub(super) fn unwind_partial_allocation(
        &self,
        arena: &mut Arena,
        offset: usize,
        bytes: usize,
        align: usize,
        committed: &BTreeSet<usize>,
        reason: String,
    ) -> MemoryError {
        let release = self.drop_granule_references(arena, committed);
        if release.is_complete() {
            arena.spans.give_back(offset, bytes);
            return invalid(bytes, reason);
        }
        let record = self.quarantine_record(
            arena,
            offset,
            bytes,
            align,
            release,
            QuarantineReason::PartialRelease,
        );
        let detail = format!(
            "{reason}; rolling the allocation back left {} B of physical memory owned at \
             {:#x}, so its {bytes} byte address range is quarantined rather than reused: {}",
            record.retained_owned_bytes,
            record.address,
            record.fault_summary(),
        );
        arena.spans.quarantine_span(record);
        invalid(bytes, detail)
    }

    /// Why `ptr`/`bytes`/`align` do not describe a live allocation, if they do
    /// not. `None` means the release may proceed.
    pub(super) fn release_size_mismatch(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> Option<String> {
        let arena = self.lock();
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        let offset = (ptr.as_ptr() as usize).checked_sub(base)?;
        let live = arena.spans.live.get(&offset)?;
        if live.len != bytes {
            return Some(format!(
                "release names {bytes} bytes at {:#x} but that live VMM allocation is {} bytes; \
                 nothing was released",
                ptr.as_ptr() as usize,
                live.len
            ));
        }
        // `allocate_committed` normalizes a zero alignment to one, so compare
        // against the same normalization rather than rejecting a caller that
        // passes back exactly what it passed in.
        if live.align != align.max(1) {
            return Some(format!(
                "release names alignment {align} at {:#x} but that live VMM allocation was made \
                 at alignment {}; nothing was released",
                ptr.as_ptr() as usize,
                live.align
            ));
        }
        None
    }

    /// Build the quarantine record for a span whose release left residuals.
    pub(super) fn quarantine_record(
        &self,
        arena: &Arena,
        offset: usize,
        len: usize,
        align: usize,
        release: SpanReleaseReport,
        reason: QuarantineReason,
    ) -> QuarantinedSpan {
        let base = <CudaVirtualBacking as ReservationBacking>::base(&arena.reservation);
        QuarantinedSpan {
            offset,
            len,
            align,
            address: base + offset,
            device: self.device,
            retained_owned_bytes: release.retained_owned_bytes(),
            refunded_mapped_bytes: release.unmapped_bytes(),
            state: release
                .residual_state()
                .unwrap_or(AllocationReleaseState::Released),
            still_mapped: release.still_mapped,
            unmapped_handle_owned: release.unmapped_handle_owned,
            reason,
            faults: release.faults.iter().map(ToString::to_string).collect(),
        }
    }
}
