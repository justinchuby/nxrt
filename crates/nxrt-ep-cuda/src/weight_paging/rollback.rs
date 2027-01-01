use super::*;

impl CudaWeightResidency {
    pub(super) fn handle_pinned_refill_failure(
        &self,
        key: u64,
        existing: Arc<CudaWeightPage>,
        state: Arc<SlotOperationState>,
        failure: VmmFillFailure,
    ) -> WeightHandleError {
        let VmmFillFailure {
            error,
            in_flight_source,
        } = failure;
        let Some(source) = in_flight_source else {
            // NotSubmitted leaves the old destination untouched. Completed
            // carries a completion witness proving the submitted copy ended
            // normally, so the new destination contents are valid and the
            // pooled staging source was already retired by the fill closure.
            state.finish_refill();
            return error;
        };

        let mut inner = self.lock();
        // Poison while holding residency before removing the page. A concurrent
        // lookup can observe Pending before this lock is acquired, or Poisoned
        // after it, but can never observe an idle resident pointer.
        state.poison();
        // Stop every later lookup before retaining the page. Its mapped charge
        // deliberately remains live because completion is unresolved.
        inner.remove_page(key);
        drop(inner);
        quarantine_in_flight_fill(Box::new((existing, source)));
        WeightHandleError::DeviceBinding(format!(
            "{error}; pinned-page refill completion could not be established; the destination \
             mapping and staging source remain charged and quarantined"
        ))
    }

    /// Commit `len` physical bytes under the reserved VA `ptr`, evicting other
    /// resident pages as `eviction` permits, then run `fill` to copy the weight
    /// bytes into the freshly mapped granules. Returns
    /// [`SpanAdmit::Filled`] with `bypass = true` when the page could not be
    /// admitted to the resident set and is handed back transiently (a "bypass"
    /// under scan-resistant admission), `bypass = false` when it is retained.
    ///
    /// When `hybrid_zero_copy` is set (#864), the first time admission would
    /// bypass this span the method returns [`SpanAdmit::DeferToZeroCopy`]
    /// **before** evicting or filling, so the caller can bind the weight
    /// zero-copy in place. This is what keeps the hybrid's hot set static: no
    /// eviction ever runs on behalf of a cold weight, so no retained weight is
    /// evicted and re-admitted (the #886 corruption pattern).
    ///
    /// This runs entirely under the residency lock (`inner`), so page-ins —
    /// and therefore the eviction-driven `decommit` of any stable slot — are
    /// fully serialized. Whole-step CUDA graph capture is capture-once /
    /// replay-many and performs no page-ins during replay, so no `decommit` of
    /// a baked VA can occur while a replay is in flight; the engine additionally
    /// declines capture whenever a step reports a bypass or eviction (issue
    /// #716), keeping the invariant enforceable rather than advisory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn admit_committed_span<F, R>(
        &self,
        inner: &mut ResidencyInner,
        physical: &PhysicalAdmission,
        allowance: &nxrt_memory_governor::MappedAllowance,
        key: u64,
        ptr: NonNull<u8>,
        len: usize,
        eviction: WeightEvictionPolicy,
        has_stable_slot: bool,
        hybrid_zero_copy: bool,
        fill: F,
    ) -> Result<SpanAdmit, SpanAdmitError>
    where
        F: FnOnce(&CudaRuntime, CUdeviceptr) -> R,
        R: IntoVmmFillResult,
    {
        let mut fill = Some(fill);
        let max_evictions = inner.pages.len();
        let mut evictions = 0usize;
        let mut bypass = false;

        // Static hot-set pin (#837 item 3): a large-enough tensor, within the
        // pin budget and not already pinned, is retained once and never evicted
        // or re-admitted. Decided once here (independent of whether it happens
        // to fit right now) so that a qualifying tensor which fits early — before
        // the budget fills — is still protected from later churn eviction, which
        // is what keeps it out of the evict-and-re-admit corruption population.
        let pin_this = {
            use nxrt_ep_api::ResidencyPolicy as _;
            // #82 migration: this used to be an inline `pin_this` computation
            // reading `static_pin_keys`/`static_pin_config` directly. It now
            // delegates to `CudaHotSetResidencyPolicy::should_pin`, which is a
            // pure function of the same env-derived config plus an explicit
            // snapshot of live pin state — `admit_committed_span` remains the
            // sole executing authority; the policy only answers the question.
            CudaHotSetResidencyPolicy::from_env(self.scan_resistant_dense).should_pin(
                &nxrt_ep_api::AdmissionPolicyInput {
                    key,
                    len_bytes: len as u64,
                    already_pinned: inner.pinned.contains(&key),
                    pinned_bytes_used: inner.pinned_bytes,
                },
            )
        };
        loop {
            let required_owned = physical
                .allocator
                .incremental_owned_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            let required_mapped = physical
                .allocator
                .incremental_mapped_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            let global_available = physical.governor.available(Tier::Device);
            let zone_available = allowance.available();
            if committed_admission_fits(
                required_mapped,
                zone_available,
                required_owned,
                global_available,
            ) {
                allowance
                    .try_map(required_mapped)
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
                GLOBAL_WEIGHT_MAPPED_BYTES.fetch_add(required_mapped, Ordering::Relaxed);
                match physical.allocator.try_commit_span(
                    ptr,
                    len,
                    0,
                    len,
                    required_mapped,
                    global_available,
                ) {
                    Ok(commit) => {
                        let excess = required_mapped.saturating_sub(commit.newly_mapped_bytes);
                        if excess > 0 {
                            allowance.unmap(excess);
                            let _ = GLOBAL_WEIGHT_MAPPED_BYTES.try_update(
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                                |current| Some(current.saturating_sub(excess)),
                            );
                        }
                        // #888 diagnostic: optionally drain the compute stream
                        // immediately before the H2D fill so no in-flight kernel
                        // can still be reading a physical granule this span just
                        // (re)committed from the shared pool. If enabling this
                        // makes byte-aware residency correct, the corruption is a
                        // write-after-read hazard on the shared granule pool
                        // exposed by retaining (and re-committing) large tensors,
                        // not a pure aliasing/logic bug. Default OFF /
                        // byte-identical.
                        if sync_before_fill_enabled() {
                            if let Err(error) = self.runtime.drain_for_unmap() {
                                return Err(self.rollback_failed_vmm_fill(
                                    physical,
                                    allowance,
                                    ptr,
                                    len,
                                    has_stable_slot,
                                    inner.slots.get(&key).map(|slot| Arc::clone(&slot.state)),
                                    VmmFillFailure::completed(WeightHandleError::DeviceBinding(
                                        format!("sync-before-fill compute drain: {error}"),
                                    )),
                                ));
                            }
                            if let Err(error) = self.runtime.copy_stream().synchronize() {
                                return Err(self.rollback_failed_vmm_fill(
                                    physical,
                                    allowance,
                                    ptr,
                                    len,
                                    has_stable_slot,
                                    inner.slots.get(&key).map(|slot| Arc::clone(&slot.state)),
                                    VmmFillFailure::completed(WeightHandleError::DeviceBinding(
                                        format!("sync-before-fill copy drain: {error}"),
                                    )),
                                ));
                            }
                        }
                        if let Err(failure) = fill.take().expect("VMM page fill runs once")(
                            &self.runtime,
                            ptr.as_ptr() as CUdeviceptr,
                        )
                        .into_vmm_fill_result()
                        {
                            return Err(self.rollback_failed_vmm_fill(
                                physical,
                                allowance,
                                ptr,
                                len,
                                has_stable_slot,
                                inner.slots.get(&key).map(|slot| Arc::clone(&slot.state)),
                                failure,
                            ));
                        }
                        // The span is filled and (if not a bypass) about to join
                        // the resident set. Pin it now so no later admission can
                        // ever select it as an eviction victim — the whole point
                        // of the static hot set.
                        if pin_this && !bypass {
                            inner.mark_pinned(key, len as u64);
                        }
                        return Ok(SpanAdmit::Filled { bypass });
                    }
                    Err(error) => {
                        allowance.unmap(required_mapped);
                        let _ = GLOBAL_WEIGHT_MAPPED_BYTES.try_update(
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                            |current| Some(current.saturating_sub(required_mapped)),
                        );
                        if evictions >= max_evictions {
                            return Err(WeightHandleError::DeviceBinding(error.to_string()).into());
                        }
                    }
                }
            } else if eviction == WeightEvictionPolicy::StableResident {
                // Size-blind `StableResident` always bypasses here: once the
                // budget is full every distinct tensor streams transiently,
                // which biases residency toward small first-fit tensors and
                // streams the large projections every step (#837 item 3).
                //
                // Byte-aware admission instead retains the incoming page (falls
                // through to evict the *smallest* resident below) whenever it is
                // strictly larger than the smallest evictable resident, so the
                // resident set converges to the top-`B`-bytes tensors. A page no
                // larger than the smallest resident still bypasses, so a small
                // tensor never displaces a large one to become resident.
                //
                // NOTE (#837 item 3): `self.byte_aware` is EXPERIMENTAL and
                // measured UNSAFE — when this branch actually engages it
                // corrupts decode output (token-identity failure). It is
                // default-OFF and never set on the shipped path; see
                // `WEIGHT_OFFLOAD_BYTE_AWARE_ENV` for the measured evidence.
                bypass = !(pin_this
                    || self.byte_aware
                        && (has_stable_slot && retain_slotted_enabled()
                            || inner
                                .smallest_evictable()
                                .is_some_and(|(_, smallest)| (len as u64) > smallest)));
            }

            // Zero-copy hybrid (#864): the instant admission would need to evict
            // to place this weight, hand it back to be bound zero-copy in place —
            // *before* any eviction runs, for every eviction policy. This is the
            // safety hinge: no cold weight ever evicts a retained hot page, so no
            // large weight occupies a stable slot that is later evicted and
            // re-admitted (the #886 corruption). It also means a hybrid hot page
            // is only ever one that fit without eviction. `evictions` is always 0
            // here under the hybrid because the first non-fit defers immediately.
            if hybrid_zero_copy {
                return Ok(SpanAdmit::DeferToZeroCopy);
            }

            if evictions >= max_evictions {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "weight residency requires {required_mapped} incremental mapped bytes with \
                     {zone_available} bytes of weight-zone headroom and {required_owned} \
                     incremental committed bytes with {global_available} bytes of physical \
                     headroom after {evictions} eviction(s)"
                ))
                .into());
            }
            let before_owned = physical
                .allocator
                .physical_pool_stats()
                .map_or(0, |stats| stats.snapshot().total_owned_bytes);
            let before_required_owned = required_owned;
            let before_required_mapped = required_mapped;
            // Byte-aware admission evicts the smallest evictable resident so a
            // large incoming tensor displaces cheap smalls rather than another
            // large tensor; size-blind residency evicts by `evict_order_probe`,
            // which is front-of-order LRU on the shipped default path and only
            // varies under the #888 eviction-order investigation knob.
            // Byte-aware admission and a static-pin admission both evict the
            // smallest evictable resident so a large incoming tensor displaces
            // cheap smalls rather than another large tensor; size-blind
            // residency evicts by `evict_order_probe`, which is front-of-order
            // LRU on the shipped default path and only varies under the #888
            // eviction-order investigation knob. Pinned residents are excluded
            // from every selector, so eviction here never touches the hot set.
            let evicted_key = if self.byte_aware || pin_this {
                inner.smallest_evictable().map(|(key, _)| key)
            } else {
                inner.evictable_key_by_probe(self.evict_order_probe, eviction)
            };
            let Some(evicted_key) = evicted_key else {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "weight residency requires {required_mapped} incremental mapped bytes with \
                     {zone_available} bytes of weight-zone headroom and {required_owned} \
                     incremental committed bytes with {global_available} bytes of physical \
                     headroom, and no page is evictable"
                ))
                .into());
            };
            let Some(queue) = self.queue.as_ref().cloned() else {
                return Err(WeightHandleError::DeviceBinding(
                    "weight residency must evict a page, but no deferred-release queue is \
                     installed; refusing rather than leaking the page or freeing it before \
                     in-flight CUDA work completes"
                        .into(),
                )
                .into());
            };
            // Eviction used to drain both streams here, so that the evicted
            // page's VMM unmap could not race a kernel or a transfer still
            // reading it. The page's release is now handed to the deferred
            // queue, which records a completion event on each stream and only
            // then unmaps — the same ordering, without stalling the admission
            // that triggered the eviction. There is no inline fallback: the
            // guard above refuses the eviction outright when no queue is
            // installed, because releasing inline is the race this replaced.
            let evict_start = std::time::Instant::now();
            inner.remove_page_after_stream_sync(evicted_key);
            if !queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT) {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "weight eviction did not settle its deferred release within \
                     {DEFERRED_RELEASE_WAIT_TIMEOUT:?}; admission cannot claim the mapped or \
                     physical headroom yet"
                ))
                .into());
            }
            add_duration(&GLOBAL_ADMIT_SYNC_NS, evict_start.elapsed());
            evictions += 1;
            let after_owned = physical
                .allocator
                .physical_pool_stats()
                .map_or(0, |stats| stats.snapshot().total_owned_bytes);
            let after_required_owned = physical
                .allocator
                .incremental_owned_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            let after_required_mapped = physical
                .allocator
                .incremental_mapped_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            if !eviction_made_committed_progress(
                before_owned,
                after_owned,
                before_required_owned,
                after_required_owned,
                before_required_mapped,
                after_required_mapped,
            ) {
                inner.admission_no_progress = inner.admission_no_progress.saturating_add(1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rollback_failed_vmm_fill(
        &self,
        physical: &PhysicalAdmission,
        allowance: &nxrt_memory_governor::MappedAllowance,
        ptr: NonNull<u8>,
        len: usize,
        has_stable_slot: bool,
        slot_state: Option<Arc<SlotOperationState>>,
        failure: VmmFillFailure,
    ) -> SpanAdmitError {
        if let Some(source) = failure.in_flight_source {
            if let Some(state) = slot_state.as_ref() {
                state.poison();
            }
            quarantine_in_flight_fill(Box::new((
                Arc::clone(&physical.allocator),
                allowance.clone(),
                ptr.as_ptr() as usize,
                len,
                slot_state,
                source,
            )));
            return SpanAdmitError {
                error: WeightHandleError::DeviceBinding(format!(
                    "{}; VMM fill rollback: copy-stream completion could not be established; \
                     the destination mapping and staging source remain charged and quarantined",
                    failure.error
                )),
                fresh_span: FreshSpanCleanup::Consumed,
            };
        }
        let cleanup = if has_stable_slot {
            match physical
                .allocator
                .decommit_allocation_range_outcome(ptr, len, 0, len)
            {
                Ok(crate::vmm_allocator::DecommitOutcome::Complete { accounting }) => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    if accounting.quarantined_owned_bytes == 0 {
                        format!("rolled back {} mapped byte(s)", accounting.unmapped_bytes)
                    } else {
                        format!(
                            "unmapped {} byte(s), but quarantined {} byte(s) of residual physical \
                             ownership",
                            accounting.unmapped_bytes, accounting.quarantined_owned_bytes
                        )
                    }
                }
                Ok(crate::vmm_allocator::DecommitOutcome::RolledBack { reason }) => {
                    if let Some(state) = slot_state.as_ref() {
                        state.poison();
                    }
                    format!(
                        "cleanup rolled back to the partially filled mapping ({reason}); the \
                         stable slot was poisoned and remains charged"
                    )
                }
                Ok(crate::vmm_allocator::DecommitOutcome::Quarantined {
                    accounting,
                    residual,
                    reason,
                }) => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    if let Some(state) = slot_state.as_ref() {
                        state.poison();
                    }
                    format!(
                        "cleanup quarantined the stable slot ({reason}); refunded {} unmapped \
                         byte(s) and retained {} byte(s) at {:#x}",
                        accounting.unmapped_bytes, residual.retained_bytes, residual.address
                    )
                }
                Err(cleanup_error) => {
                    if let Some(state) = slot_state.as_ref() {
                        state.poison();
                    }
                    format!(
                        "cleanup was refused ({cleanup_error}); the stable slot was poisoned and \
                         remains charged"
                    )
                }
            }
        } else {
            match physical.allocator.deallocate_span_outcome(ptr) {
                nxrt_memory_api::AllocationReleaseOutcome::Complete { accounting } => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    format!(
                        "released the fresh span and refunded {} mapped byte(s)",
                        accounting.unmapped_bytes
                    )
                }
                nxrt_memory_api::AllocationReleaseOutcome::Quarantined {
                    accounting,
                    residual,
                } => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    format!(
                        "quarantined the fresh span; refunded {} unmapped byte(s) and retained {} \
                         byte(s) at {:#x}: {}",
                        accounting.unmapped_bytes,
                        residual.retained_bytes,
                        residual.address,
                        residual.reason
                    )
                }
                nxrt_memory_api::AllocationReleaseOutcome::Failed { failure } => {
                    format!(
                        "cleanup failed before a release outcome was established ({failure}); the \
                         allocator retains the span and its charge"
                    )
                }
            }
        };
        SpanAdmitError {
            error: WeightHandleError::DeviceBinding(format!(
                "{}; VMM fill rollback: {cleanup}",
                failure.error
            )),
            fresh_span: FreshSpanCleanup::Consumed,
        }
    }
}
