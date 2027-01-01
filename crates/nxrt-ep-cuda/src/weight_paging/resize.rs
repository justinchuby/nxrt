use super::*;

impl CudaWeightResidency {
    /// Execute an accepted [`nxrt_ep_api::ResidencyResizePlan`].
    ///
    /// This is the *only* place a resize plan turns into bytes actually
    /// moved: a grow calls the existing `MemoryLease::grow` path (the same
    /// one `admit_committed_span`'s over-budget handling already uses); a
    /// shrink calls the existing `ReclaimableMappedHolder::reclaim_mapped`
    /// (the same governor-driven LRU-eviction-and-wait-for-idle mechanism)
    /// when a mapped allowance is installed, or the equivalent plain-lease
    /// evict-then-shrink otherwise. Neither mechanism is reimplemented here —
    /// this method only re-validates the safe point immediately before
    /// committing (in case time passed between planning and execution) and
    /// reports what happened.
    ///
    /// Fails closed rather than shrinking without a lease: an ungoverned
    /// cache (no `lease`, no `mapped_allowance`) has nothing a shrink could
    /// safely return bytes to, mirroring `set_ungoverned_budget`'s existing
    /// refusal to shrink once nothing governs the budget.
    pub fn execute_resize(
        &self,
        plan: nxrt_ep_api::ResidencyResizePlan,
        device_count: usize,
    ) -> nxrt_ep_api::ResidencyResizeOutcome {
        use nxrt_ep_api::{ResidencyResizeOutcome, ResidencyResizePlan, ResizeRejection};

        let safe_point = self.resize_safe_point(device_count);
        let request = match plan {
            ResidencyResizePlan::Rejected { request, reason } => {
                let (before, _) = self.budget();
                return ResidencyResizeOutcome {
                    direction: request.direction,
                    requested_bytes: request.target_bytes,
                    accepted_bytes: 0,
                    before_bytes: before,
                    after_bytes: before,
                    rejection: Some(reason),
                    rollback_count: 0,
                    safe_point,
                };
            }
            ResidencyResizePlan::Accepted(request) => request,
        };

        let (before, governed) = self.budget();
        // Re-check the safe point right before committing: planning and
        // execution can be separated in time by the caller, and nothing
        // about a `ResidencyResizePlan::Accepted` promises the world hasn't
        // moved since it was built.
        if let Some(reason) = safe_point.blocking_reason() {
            return ResidencyResizeOutcome {
                direction: request.direction,
                requested_bytes: request.target_bytes,
                accepted_bytes: 0,
                before_bytes: before,
                after_bytes: before,
                rejection: Some(ResizeRejection::NotSafePoint(reason)),
                rollback_count: 0,
                safe_point,
            };
        }

        match request.direction {
            nxrt_ep_api::ResizeDirection::Grow => {
                let mut inner = self.inner.lock().expect("residency lock poisoned");
                match inner.lease.as_mut() {
                    Some(lease) => match lease.grow(request.target_bytes) {
                        Ok(()) => {
                            inner.policy.budget =
                                inner.policy.budget.saturating_add(request.target_bytes);
                            let after = inner.policy.budget;
                            replace_global_budget(before, after);
                            ResidencyResizeOutcome {
                                direction: request.direction,
                                requested_bytes: request.target_bytes,
                                accepted_bytes: request.target_bytes,
                                before_bytes: before,
                                after_bytes: after,
                                rejection: None,
                                rollback_count: 0,
                                safe_point,
                            }
                        }
                        Err(error) => ResidencyResizeOutcome {
                            direction: request.direction,
                            requested_bytes: request.target_bytes,
                            accepted_bytes: 0,
                            before_bytes: before,
                            after_bytes: before,
                            rejection: Some(ResizeRejection::ExecutionFailed(error.to_string())),
                            rollback_count: 1,
                            safe_point,
                        },
                    },
                    None => ResidencyResizeOutcome {
                        direction: request.direction,
                        requested_bytes: request.target_bytes,
                        accepted_bytes: 0,
                        before_bytes: before,
                        after_bytes: before,
                        rejection: Some(ResizeRejection::ExecutionFailed(
                            "growing an ungoverned budget has no lease to grow; adopt a governed \
                             budget first"
                                .into(),
                        )),
                        rollback_count: 0,
                        safe_point,
                    },
                }
            }
            nxrt_ep_api::ResizeDirection::Shrink => {
                if !governed {
                    // Mirrors `set_ungoverned_budget`'s existing refusal to
                    // shrink once nothing governs the budget: shrinking here
                    // would return bytes no lease is tracking.
                    return ResidencyResizeOutcome {
                        direction: request.direction,
                        requested_bytes: request.target_bytes,
                        accepted_bytes: 0,
                        before_bytes: before,
                        after_bytes: before,
                        rejection: Some(ResizeRejection::ExecutionFailed(
                            "shrinking an ungoverned budget has no lease/allowance to release \
                             into; refusing rather than silently shrinking a resident cache"
                                .into(),
                        )),
                        rollback_count: 0,
                        safe_point,
                    };
                }
                let has_mapped_allowance = self
                    .inner
                    .lock()
                    .expect("residency lock poisoned")
                    .mapped_allowance
                    .is_some();
                if has_mapped_allowance {
                    use nxrt_memory_governor::ReclaimableMappedHolder as _;
                    match self.reclaim_mapped(request.target_bytes) {
                        Ok(report) => {
                            let after = before.saturating_sub(report.reclaimed_bytes);
                            ResidencyResizeOutcome {
                                direction: request.direction,
                                requested_bytes: request.target_bytes,
                                accepted_bytes: report.reclaimed_bytes,
                                before_bytes: before,
                                after_bytes: after,
                                rejection: None,
                                rollback_count: 0,
                                safe_point,
                            }
                        }
                        Err(error) => ResidencyResizeOutcome {
                            direction: request.direction,
                            requested_bytes: request.target_bytes,
                            accepted_bytes: 0,
                            before_bytes: before,
                            after_bytes: before,
                            rejection: Some(ResizeRejection::ExecutionFailed(error.to_string())),
                            rollback_count: 1,
                            safe_point,
                        },
                    }
                } else {
                    // Governed by a plain `MemoryLease` (no mapped-allowance
                    // VMM path installed): evict LRU pages directly and shrink
                    // the lease by exactly what was freed, same population
                    // `reclaim_mapped` uses for the VMM path.
                    let mut inner = self.inner.lock().expect("residency lock poisoned");
                    let mut reclaimed = 0u64;
                    let max_attempts = inner.pages.len();
                    let mut attempts = 0usize;
                    while reclaimed < request.target_bytes && attempts < max_attempts {
                        let Some(key) = inner.next_evictable_key(WeightEvictionPolicy::Lru) else {
                            break;
                        };
                        let bytes = inner.policy.bytes_by_key.get(&key).copied().unwrap_or(0);
                        // Use the same helper every other eviction call site
                        // uses so the process-global resident-byte/eviction
                        // gauges stay in lockstep with this instance's own
                        // accounting, instead of drifting stale.
                        inner.remove_page(key);
                        reclaimed = reclaimed.saturating_add(bytes);
                        attempts += 1;
                    }
                    let returned = match inner.lease.as_mut() {
                        Some(lease) => lease.shrink(reclaimed),
                        None => 0,
                    };
                    inner.policy.budget = inner.policy.budget.saturating_sub(returned);
                    let after = inner.policy.budget;
                    drop(inner);
                    replace_global_budget(before, after);
                    ResidencyResizeOutcome {
                        direction: request.direction,
                        requested_bytes: request.target_bytes,
                        accepted_bytes: returned,
                        before_bytes: before,
                        after_bytes: after,
                        rejection: None,
                        rollback_count: 0,
                        safe_point,
                    }
                }
            }
        }
    }
}
