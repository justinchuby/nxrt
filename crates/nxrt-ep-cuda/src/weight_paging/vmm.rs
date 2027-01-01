use super::*;

impl CudaWeightResidency {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resident_vmm_with<F, R>(
        &self,
        key: u64,
        dtype: DataType,
        shape: Vec<usize>,
        len: usize,
        eviction: WeightEvictionPolicy,
        hybrid_zero_copy: bool,
        fill: F,
    ) -> Result<VmmAdmit, WeightHandleError>
    where
        F: FnOnce(&CudaRuntime, CUdeviceptr) -> R,
        R: IntoVmmFillResult,
    {
        let physical = self
            .physical
            .get()
            .expect("VMM residency helper requires physical admission");
        let mut inner = self.lock();
        if let Some(existing) = inner.pages.get(&key).cloned() {
            let slot_state = inner.slots.get(&key).map(|slot| Arc::clone(&slot.state));
            if let Some(state) = slot_state.as_ref() {
                match state.status() {
                    SlotStatus::Idle => {}
                    SlotStatus::Pending => {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} has a refill or release pending; \
                             retry after that operation terminally completes"
                        )));
                    }
                    SlotStatus::Poisoned => {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} is poisoned; its device pointer \
                             must never be returned or written again"
                        )));
                    }
                }
            }
            inner.record_hit(key);
            // #945 retained-page-staleness probes. Reached only when a probe env
            // is set; the shipped path takes the early return above unchanged.
            let is_pinned = inner.pinned.contains(&key);
            let probe_checksum =
                is_pinned && pin_checksum_keys().is_some_and(|keys| keys.contains(&key));
            let refill_every = if is_pinned { pin_refill_every() } else { None };
            if is_pinned && (probe_checksum || refill_every.is_some()) {
                let step = {
                    let counter = inner.pin_hit_step.entry(key).or_insert(0);
                    *counter += 1;
                    *counter
                };
                let baseline = if probe_checksum {
                    inner.pin_granule_hashes.get(&key).cloned()
                } else {
                    None
                };
                let refill_claim = if refill_every.is_some_and(|every| step % every == 0) {
                    let state = slot_state.ok_or_else(|| {
                        WeightHandleError::DeviceBinding(format!(
                            "pinned resident key {key} has no stable-slot refill state"
                        ))
                    })?;
                    // `existing` and `inner.pages[key]` are the refill path's
                    // two strong references. Any additional reference is a
                    // consumer handle that may still read this address, so an
                    // in-place rewrite must be skipped. The residency lock
                    // keeps eviction and lookup clones out until Pending is
                    // published; Pending then preserves exclusivity while the
                    // fill runs without the lock.
                    if Arc::strong_count(&existing) != 2 {
                        None
                    } else if !state.begin_refill() {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} could not claim its refill; \
                             another operation is pending or the slot is poisoned"
                        )));
                    } else {
                        Some(state)
                    }
                } else {
                    None
                };
                drop(inner);
                if let Some(baseline) = baseline {
                    let current = match self.hash_page_granules(existing.ptr, existing.len) {
                        Ok(current) => current,
                        Err(error) => {
                            if let Some(state) = refill_claim.as_ref() {
                                state.finish_refill();
                            }
                            return Err(error);
                        }
                    };
                    report_pin_granule_diff(key, step, &baseline, &current);
                }
                if let Some(state) = refill_claim {
                    // Re-run the admission fill against the *same* device VA,
                    // re-copying the original host source. If corruption
                    // vanishes under this, the retained device copy had gone
                    // stale (host bytes are unchanged) — the decisive control.
                    if let Err(error) = self.runtime.drain_for_unmap() {
                        state.finish_refill();
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "pin-refill compute drain: {error}"
                        )));
                    }
                    match fill(&self.runtime, existing.ptr).into_vmm_fill_result() {
                        Ok(()) => state.finish_refill(),
                        Err(failure) => {
                            return Err(
                                self.handle_pinned_refill_failure(key, existing, state, failure)
                            );
                        }
                    }
                    if state.status() != SlotStatus::Idle {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} became poisoned during refill; \
                             refusing to return its device pointer"
                        )));
                    }
                    eprintln!(
                        "weight_pin_refill[#945]: key={key} step={step} re-filled \
                         pinned page from host source"
                    );
                }
                return Ok(VmmAdmit::Page(existing));
            }
            return Ok(VmmAdmit::Page(existing));
        }
        let allowance = inner.mapped_allowance.clone().ok_or_else(|| {
            WeightHandleError::DeviceBinding(
                "VMM weight residency has no authority-scoped mapped-byte allowance; \
                     adopt the memory governor before page-in"
                    .into(),
            )
        })?;

        // Issue #716: reserve a per-key **stable virtual address** once and
        // reuse it for every page-in of this key. A captured CUDA graph bakes
        // the device pointer of each weight it reads; reusing the identical VA
        // — with physical granules mapped underneath on page-in and unmapped on
        // eviction — is what lets a captured graph replay correctly after the
        // weight is evicted and paged back in (proven in
        // `vmm_stable_va_weight_slot_gpu`). A first-seen key gets a fresh
        // throwaway reservation; whether that becomes a persistent slot is
        // decided once admission classifies the page as retained vs bypassed.
        let reused_slot = inner.slots.get(&key).cloned();
        let ptr = match reused_slot.as_ref() {
            Some(slot) => {
                // A key's byte size is fixed by the weight it names; a differing
                // length means two weights collided on one key, which would
                // corrupt the baked-pointer contract. Refuse rather than remap.
                if slot.len != len {
                    return Err(WeightHandleError::DeviceBinding(format!(
                        "stable weight slot for key {key} was reserved for {} bytes but a \
                         {len}-byte page-in requested it",
                        slot.len
                    )));
                }
                // Stable-VA semantics: this address may only be mapped again
                // once the previous page's deferred decommit has *terminally*
                // completed. Racing a page-in against a release in flight would
                // let the release unmap granules the fill just wrote, so page-in
                // fails closed instead.
                match slot.state.status() {
                    SlotStatus::Idle => {}
                    SlotStatus::Pending => {
                        let Some(queue) = self.queue.as_ref().cloned() else {
                            return Err(WeightHandleError::DeviceBinding(format!(
                                "stable weight slot for key {key} has a deferred decommit in \
                                 flight but this residency has no release queue to settle it"
                            )));
                        };
                        drop(inner);
                        if !queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT) {
                            return Err(WeightHandleError::DeviceBinding(format!(
                                "stable weight slot for key {key} did not finish its deferred \
                                 decommit within {DEFERRED_RELEASE_WAIT_TIMEOUT:?}; the address \
                                 remains unavailable rather than being remapped underneath it"
                            )));
                        }
                        inner = self.lock();
                        if let Some(existing) = inner.pages.get(&key).cloned() {
                            inner.record_hit(key);
                            return Ok(VmmAdmit::Page(existing));
                        }
                        match slot.state.status() {
                            SlotStatus::Idle => {}
                            SlotStatus::Pending => {
                                return Err(WeightHandleError::DeviceBinding(format!(
                                    "stable weight slot for key {key} remains pending after its \
                                     deferred-release queue drained"
                                )));
                            }
                            SlotStatus::Poisoned => {
                                return Err(WeightHandleError::DeviceBinding(format!(
                                    "stable weight slot for key {key} is poisoned: its previous \
                                     decommit retained ownership"
                                )));
                            }
                        }
                    }
                    SlotStatus::Poisoned => {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} is poisoned: a previous decommit \
                             did not complete and its physical ownership is retained, so this \
                             address can never be mapped again"
                        )));
                    }
                }
                NonNull::new(slot.va as *mut u8).ok_or_else(|| {
                    WeightHandleError::DeviceBinding("stable weight slot has a null VA".into())
                })?
            }
            None => physical
                .allocator
                .allocate_committed(len, WEIGHT_SLOT_ALIGN, &[])
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?,
        };

        let mut bypass = match self.admit_committed_span(
            &mut inner,
            physical,
            &allowance,
            key,
            ptr,
            len,
            eviction,
            reused_slot.is_some(),
            hybrid_zero_copy,
            fill,
        ) {
            Ok(SpanAdmit::Filled { bypass }) => bypass,
            Ok(SpanAdmit::DeferToZeroCopy) => {
                // Hybrid mode short-circuited before any eviction or fill: this
                // weight would be transiently streamed, so the caller binds it
                // zero-copy instead. A deferred weight never had a stable slot
                // (bypass keys never do), so `reused_slot` is always None here;
                // release the fresh throwaway VA and report the deferral.
                if reused_slot.is_none() {
                    let _ = physical.allocator.deallocate_span(ptr);
                }
                return Ok(VmmAdmit::DeferToZeroCopy);
            }
            Err(failure) => {
                // A reused slot's VA is persistent (its physical is already
                // decommitted); a fresh throwaway reservation must be released
                // so a failed page-in never leaks address space.
                if reused_slot.is_none() && failure.fresh_span == FreshSpanCleanup::CallerOwns {
                    let _ = physical.allocator.deallocate_span(ptr);
                }
                return Err(failure.error);
            }
        };

        // A reused slot is always persistent. A fresh page that admission
        // retained (not bypassed) becomes a persistent slot; a fresh bypassed
        // page keeps its throwaway VA and is freed outright on Drop, so two
        // concurrent bypass page-ins can never alias one physical granule.
        //
        // #888 diagnostic: a *slotted* key that admission decides to *bypass*
        // is the one place `stable_slot` (drives Drop) and residency (drives
        // hits) disagree — the page is decommitted-but-VA-kept yet never joins
        // `pages`. This case is unreachable on the shipped size-blind path
        // (slotted keys are the retained smalls, which stay resident) but
        // reachable under byte-aware, where a once-retained large tensor can be
        // squeezed below the resident set and re-enter as a bypass. Emit once so
        // its occurrence during a corrupting run is observable even though the
        // harness bails at the 3-token early-EOS.
        if reused_slot.is_some() && bypass {
            static SLOTTED_BYPASS_SEEN: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !SLOTTED_BYPASS_SEEN.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "weight_paging_diag[#888]: slotted-key bypass occurred (key={key}, \
                     len={len}) — stable_slot/residency disagreement reachable under byte-aware"
                );
            }
            // #945 control (measured INSUFFICIENT — see
            // `WEIGHT_SLOT_BYPASS_RETAIN_ENV`): keep this slotted key *resident*
            // rather than re-entering it as a transient bypass. The fill already
            // ran into the slot VA above, so joining `pages` here is consistent,
            // but it does NOT eliminate the corruption — the damaging event is
            // the earlier eviction of the slotted physical, not this
            // re-admission. Default OFF: byte-identical unless
            // `WEIGHT_SLOT_BYPASS_RETAIN_ENV` is set.
            if slot_bypass_retain_enabled() {
                bypass = false;
            }
        }
        let stable_slot = reused_slot.is_some() || !bypass;
        let slot_state = match reused_slot.as_ref() {
            Some(slot) => Some(Arc::clone(&slot.state)),
            None if stable_slot => {
                let state = Arc::new(SlotOperationState::default());
                inner.slots.insert(
                    key,
                    StableWeightSlot {
                        va: ptr.as_ptr() as CUdeviceptr,
                        len,
                        state: Arc::clone(&state),
                    },
                );
                Some(state)
            }
            None => None,
        };
        let page = Arc::new(CudaWeightPage {
            runtime: Arc::clone(&self.runtime),
            queue: self.queue.clone(),
            allocation: WeightAllocation::Vmm {
                allocator: Arc::clone(&physical.allocator),
                allowance: allowance.clone(),
                stable_slot,
                slot_state,
            },
            ptr: ptr.as_ptr() as CUdeviceptr,
            len,
            dtype,
            shape,
        });
        if bypass {
            inner.record_bypassed_page_in(key, len as u64);
        } else {
            inner.insert_page(key, Arc::clone(&page), len as u64);
        }
        // #945 experiment 2/3: snapshot the pinned probe key's device copy right
        // after its (one and only) admission fill, so every later hit can be
        // compared against the bytes that were actually written here.
        let want_baseline = !bypass
            && inner.pinned.contains(&key)
            && pin_checksum_keys().is_some_and(|keys| keys.contains(&key));
        drop(inner);
        if want_baseline {
            let hashes = self.hash_page_granules(page.ptr, page.len)?;
            eprintln!(
                "weight_pin_checksum[#945]: key={key} admitted len={} granules={} \
                 (baseline snapshot)",
                page.len,
                hashes.len()
            );
            self.lock().pin_granule_hashes.insert(key, hashes);
        }
        Ok(VmmAdmit::Page(page))
    }
}
