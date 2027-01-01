use super::*;

impl CudaWeightResidency {
    /// Ahead-of-need `BlockQuantizedMoE` prefill prefetch (issue #82 cycle 7):
    /// start copying `key`'s device page before the node that needs it
    /// actually dispatches.
    ///
    /// Called from the executor's generic look-ahead
    /// (`prefetch_lazy_weights_after`), strictly before the dispatch that will
    /// call [`Self::resident_mapped`] (or [`Self::resident`]) for the same
    /// `key`. Returns `Ok(true)` only when a transfer was genuinely started
    /// asynchronously; the caller uses that to attribute a launch gap to
    /// prefetch overlap. `Ok(false)` always means "no transfer started,
    /// on-demand paging will run at its normal rate" -- never an error, and
    /// indistinguishable from this method not existing, which is what keeps
    /// every dense/`QMoE` boundary's behaviour byte-for-byte unchanged.
    ///
    /// Declines whenever the invariant this increment can prove is not met
    /// (see the overlap invariant documented on [`PendingPrefetch`]):
    /// - `weight.boundary != BlockQuantizedMoe` -- out of scope for this
    ///   cycle; dense/`QMoE` weights are untouched.
    /// - VMM stable-VA admission or the zero-copy hybrid is installed -- both
    ///   have their own admission/eviction state machines this increment does
    ///   not touch or duplicate.
    /// - `key` is already resident (nothing to prefetch), or a prefetch is
    ///   already in flight for `key` or for a different key -- the single
    ///   `pending_prefetch` slot is the entire "one provably-known next
    ///   boundary" safety story; see [`PendingPrefetch`].
    /// - `!can_fit(bytes)` -- never evict a resident page to make room for a
    ///   prefetch: the page a prefetch would have to evict may be the very one
    ///   an in-flight kernel is reading right now.
    pub fn prefetch_block_quantized_moe(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
    ) -> Result<bool, WeightHandleError> {
        if weight.boundary != LazyWeightBoundary::BlockQuantizedMoe {
            return Ok(false);
        }
        if self.physical.get().is_some() || self.zero_copy_hybrid {
            GLOBAL_PREFETCH_DECLINED_UNSUPPORTED.fetch_add(1, Ordering::Relaxed);
            self.lock().prefetch_stats.declined_unsupported += 1;
            return Ok(false);
        }
        let bytes = weight.region_bytes_len() as u64;
        if bytes == 0 {
            return Ok(false);
        }
        {
            let mut inner = self.lock();
            if inner.pages.contains_key(&key) {
                GLOBAL_PREFETCH_DECLINED_RESIDENT.fetch_add(1, Ordering::Relaxed);
                inner.prefetch_stats.declined_resident += 1;
                return Ok(false);
            }
            if inner.pending_prefetch.is_some() {
                // Either this exact key is already being prefetched (nothing
                // further to do) or a different one is in flight -- the
                // single-slot invariant means a second candidate cannot
                // preempt or queue behind the first, so both cases decline
                // identically.
                GLOBAL_PREFETCH_DECLINED_BUSY.fetch_add(1, Ordering::Relaxed);
                inner.prefetch_stats.declined_busy += 1;
                return Ok(false);
            }
            if !inner.policy.can_fit(bytes) {
                GLOBAL_PREFETCH_DECLINED_BUDGET.fetch_add(1, Ordering::Relaxed);
                inner.prefetch_stats.declined_budget += 1;
                return Ok(false);
            }
        }
        // Soundness gate (issue #82): a look-ahead prefetch needs the pinned
        // staging pool to retain *two* concurrently-live buffers of this
        // boundary's byte size in steady state -- the buffer this call is
        // about to acquire for `key`, and the buffer the *previous* turn's
        // promoted prefetch releases moments later (see
        // `PinnedStagingPool::can_retain_concurrent`'s doc for the exact
        // call-order argument). If the pool's retention bounds cannot hold
        // both, every steady-state cycle would evict one on release and pay a
        // fresh `cuMemHostAlloc`/`cuMemFreeHost` pair -- reintroducing issue
        // #837's cost for a path meant to avoid it, and potentially costing
        // more than the transfer this prefetch is trying to hide. Decline up
        // front rather than land a silently self-defeating "optimization".
        if !self.staging_pool.can_retain_concurrent(bytes as usize, 2) {
            let mut inner = self.lock();
            GLOBAL_PREFETCH_DECLINED_POOL_CAPACITY.fetch_add(1, Ordering::Relaxed);
            inner.prefetch_stats.declined_pool_capacity += 1;
            return Ok(false);
        }
        // Do the actual work with the lock released: filling the staging
        // buffer from mmap and enqueuing the H2D copy must not block a
        // concurrent on-demand page-in for a different key.
        let mut staging = self
            .staging_pool
            .acquire(bytes as usize)
            .map_err(|error| WeightHandleError::DeviceBinding(format!("pinned alloc: {error}")))?;
        fill_staging_from_regions(weight, source, staging.staging_mut())?;
        let ptr = self
            .runtime
            .alloc_raw(bytes as usize)
            .map_err(|error| WeightHandleError::DeviceBinding(format!("VRAM alloc: {error}")))?;
        let page = Arc::new(CudaWeightPage {
            runtime: Arc::clone(&self.runtime),
            queue: self.queue.clone(),
            allocation: WeightAllocation::Runtime,
            ptr,
            len: bytes as usize,
            dtype: weight.dtype,
            shape: weight.shape.clone(),
        });
        // SAFETY: `ptr` is a fresh `bytes`-byte device allocation `page` now
        // owns exclusively; `staging` holds exactly `bytes` valid bytes and is
        // kept alive (stored in `pending_prefetch`, not dropped/released)
        // until `promote_pending_prefetch` proves the transfer stream's read
        // of it has completed via `resolve_prefetch_fence` and returns it to
        // the pool with that witness.
        if let Err(error) = unsafe { self.runtime.htod_async(staging.as_slice(), ptr) } {
            // Nothing was published to `pending_prefetch`; `page`'s Drop
            // returns its VRAM through the deferred-release queue, and
            // `staging`'s Drop (leak-safe fallback, never reuse-while-in-
            // flight) frees its pinned host pages -- no accounting needs
            // undoing.
            return Err(WeightHandleError::DeviceBinding(format!(
                "H2D prefetch enqueue: {error}"
            )));
        }
        // Real DMA bytes were enqueued regardless of whether this prefetch is
        // later promoted or lost a race and is discarded -- `GLOBAL_HTOD_BYTES`
        // is "bytes actually streamed H2D", and a discarded prefetch still
        // streamed them (wasted, like a bypassed page-in re-streaming the same
        // bytes; see `GLOBAL_BYPASSED_PAGE_IN_BYTES`).
        GLOBAL_HTOD_BYTES.fetch_add(bytes, Ordering::Relaxed);
        let fence_id = self
            .runtime
            .record_copy_fence()
            .map_err(|error| WeightHandleError::DeviceBinding(format!("record fence: {error}")))?;
        let mut inner = self.lock();
        if inner.pages.contains_key(&key) || inner.pending_prefetch.is_some() {
            // Lost the race to an on-demand page-in (or a different prefetch)
            // that ran while the lock above was released. Resolve the fence
            // (minting the completion witness) so returning `staging` to the
            // pool cannot race the DMA read, then discard everything just
            // built; there is nothing to admit.
            drop(inner);
            match self.runtime.resolve_prefetch_fence(fence_id) {
                Ok(completed) => staging.retire(completed),
                Err(error) => {
                    let (detail, completion) = error.into_parts();
                    if matches!(completion, FailedHtodCompletion::MayBeInFlight) {
                        // Neither the fence-specific wait nor the fallback
                        // copy-stream sync could prove the DMA read of
                        // `staging` (and write into `page`, discarded here)
                        // has ended. Quarantine both for process lifetime
                        // rather than free memory a driver-level transfer
                        // might still be touching -- the same rule
                        // `handle_pinned_refill_failure` and
                        // `upload_staged_async_inner` already apply to this
                        // exact hazard.
                        quarantine_in_flight_fill(Box::new((page, staging)));
                    } else {
                        // `Completed`: the fallback copy-stream sync proved
                        // the read ended, so it is safe to let `staging`'s
                        // ordinary `Drop` free its pinned pages -- this
                        // doomed attempt never entered the pool's own reuse
                        // bookkeeping.
                        eprintln!(
                            "cuda_ep: note: prefetch fence resolution recovered via a fallback \
                             copy-stream sync while discarding a lost-race prefetch: {detail}"
                        );
                    }
                }
            }
            return Ok(false);
        }
        inner.pending_prefetch = Some(PendingPrefetch {
            key,
            page,
            fence_id,
            staging,
            bytes,
        });
        inner.prefetch_stats.issued += 1;
        inner.prefetch_stats.issued_bytes += bytes;
        drop(inner);
        GLOBAL_PREFETCH_ISSUED.fetch_add(1, Ordering::Relaxed);
        GLOBAL_PREFETCH_ISSUED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        Ok(true)
    }

    /// Promote `key`'s pending prefetch (if any) into the resident set:
    /// resolve its transfer fence (ordering the compute stream after the copy
    /// and host-verifying the source staging buffer's read is complete), then
    /// run it through the same [`Self::admit`] every on-demand page-in uses,
    /// so accounting, eviction bookkeeping, and hit stats are identical
    /// whichever way the page arrived.
    ///
    /// Returns `None` when there is no pending prefetch for `key` (including
    /// when a *different* key's prefetch is pending -- it is left untouched
    /// and is promoted when its own key is next requested, or, per
    /// [`PendingPrefetch`], blocks further prefetch issuance until then: a
    /// known, documented limitation of the single-slot design, not a
    /// correctness gap).
    pub(super) fn promote_pending_prefetch(
        &self,
        key: u64,
    ) -> Option<Result<Arc<CudaWeightPage>, WeightHandleError>> {
        let pending = {
            let mut inner = self.lock();
            match inner.pending_prefetch.as_ref() {
                Some(pending) if pending.key == key => inner.pending_prefetch.take(),
                _ => None,
            }
        }?;
        let wait_start = std::time::Instant::now();
        let resolved = self.runtime.resolve_prefetch_fence(pending.fence_id);
        let wait_elapsed = wait_start.elapsed();
        add_duration(&GLOBAL_PREFETCH_PROMOTE_WAIT_NS, wait_elapsed);
        let completed = match resolved {
            Ok(completed) => completed,
            Err(error) => {
                let (detail, completion) = error.into_parts();
                let error =
                    WeightHandleError::DeviceBinding(format!("resolving prefetch fence: {detail}"));
                if matches!(completion, FailedHtodCompletion::MayBeInFlight) {
                    // Neither the fence-specific wait nor the fallback
                    // copy-stream sync could prove the DMA read of
                    // `pending.staging` (writing into `pending.page`) has
                    // ended. Quarantine both for process lifetime instead of
                    // letting this pending prefetch's ordinary `Drop` free
                    // memory a transfer might still be touching -- the same
                    // rule applied to the identical hazard in
                    // `handle_pinned_refill_failure` and
                    // `upload_staged_async_inner`.
                    quarantine_in_flight_fill(Box::new((pending.page, pending.staging)));
                    return Some(Err(WeightHandleError::DeviceBinding(format!(
                        "{error}; the pending prefetch's destination page and staging source \
                         were quarantined because copy-stream completion could not be \
                         established"
                    ))));
                }
                // `Completed`: the fallback copy-stream sync proved the read
                // ended, so it is safe to let `pending`'s ordinary `Drop`
                // (still holding `page`/`staging` at this point) release both
                // the usual way.
                return Some(Err(error));
            }
        };
        // Both the destination page and the source staging buffer must agree
        // with the byte count recorded when the prefetch was issued -- a
        // mismatch here would mean a short/truncated copy went unnoticed.
        debug_assert_eq!(
            pending.bytes,
            pending.page.len() as u64,
            "pending prefetch byte count does not match its device allocation"
        );
        debug_assert_eq!(
            pending.bytes,
            pending.staging.as_slice().len() as u64,
            "pending prefetch byte count does not match its staging buffer"
        );
        // Return the staging buffer to the shared pinned-staging pool now that
        // `completed` proves the transfer stream's read of it is complete --
        // the same pool an on-demand page-in draws from, so a steady-state
        // prefetch pipeline pays the page-lock cost a handful of times, not
        // once per turn (issue #837's fix, extended to this path).
        pending.staging.retire(completed);
        GLOBAL_PREFETCH_PROMOTED.fetch_add(1, Ordering::Relaxed);
        {
            let mut inner = self.lock();
            inner.prefetch_stats.promoted += 1;
            inner.prefetch_stats.promote_wait_ns +=
                wait_elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
        }
        Some(self.admit(
            pending.key,
            pending.page,
            self.eviction_for(LazyWeightBoundary::BlockQuantizedMoe),
        ))
    }
}
