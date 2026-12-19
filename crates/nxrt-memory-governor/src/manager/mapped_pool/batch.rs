use super::*;
use nxrt_memory_api::MemoryError;
use std::collections::HashSet;

pub const MAX_MAPPED_BATCH_GRANULES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappedBatchItem {
    AlreadyMapped(MappedPoolOwnerId),
    Cached(MappedPoolOwnerId),
    New,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappedBatchOutcome {
    Unchanged,
    Mapped,
    Cached,
    Disposed,
    /// A planned new purchase never reached physical acquisition.
    NotAcquired,
    RetainedMapped,
    RetainedUnmapped,
    Unknown,
}

#[derive(Debug)]
pub struct MappedBatchResult {
    pub published: bool,
    pub outcomes: Vec<MappedBatchOutcome>,
    /// Fresh owners for this batch, not for unchanged pre-existing mappings.
    pub owners: Vec<Option<MappedPoolOwnerId>>,
}

impl RegisteredMappedPool {
    /// Reserve both axes from a concrete set of exact, unique pool owners.
    /// The provider pin and every host owner must be rechecked at checkout.
    pub fn prepare_batch(
        &self,
        plan: &[MappedBatchItem],
    ) -> Result<MappedPoolGrantId, AllocationTransactionError> {
        let bounds = self.batch_bounds(plan)?;
        self.check_batch_owners(&self.physical(), plan)?;
        self.prepare_inner(bounds, true, Some(plan.to_vec()))
    }

    /// Apply a prepared batch once. The provider reports one disposition per
    /// planned granule, and must not publish device work until accepted.
    ///
    /// # Safety
    /// `run` must operate only on the exact pinned plan. Already-mapped
    /// entries must remain untouched, even when the result is unknown.
    /// Every result must
    /// prove the indicated mapping and physical disposition; stale or
    /// unknowable receipts must not be reported as terminal disposal.
    pub unsafe fn checkout_batch(
        &self,
        id: MappedPoolGrantId,
        plan: &[MappedBatchItem],
        run: impl FnOnce() -> Vec<MappedBatchOutcome>,
    ) -> Result<MappedBatchResult, AllocationTransactionError> {
        let mut prepared = self.take(id)?;
        if prepared.plan.as_deref() != Some(plan) {
            return Err(fail(
                "check out batch",
                "use the exact plan pinned to this grant",
            ));
        }
        let bounds = self.batch_bounds(plan)?;
        let mut grant = prepared.grant.take().expect("checked live grant");
        if grant.requested_bytes() != bounds.mapped_bytes
            || grant.physical_capacity().remaining_bytes() != bounds.new_physical_bytes
        {
            return Err(fail(
                "check out batch",
                "the plan no longer matches its mapped and physical grant",
            ));
        }
        let _context = self.binding.context.begin_transaction()?;
        self.binding
            .binding
            .with_active_mechanism("checking out a mapped batch", || {
                let ids = plan
                    .iter()
                    .map(|_| self.next_id().map(MappedPoolOwnerId))
                    .collect::<Result<Vec<_>, _>>()?;
                {
                    let mut physical = self.physical();
                    self.check_batch_owners(&physical, plan)?;
                    let standing = physical.standing.as_mut().expect("live standing owner");
                    standing
                        ._grant
                        .as_mut()
                        .expect("standing lease")
                        .grow_from_mapped_capacity(
                            grant.physical_capacity(),
                            bounds.new_physical_bytes,
                        )?;
                    standing.refresh_pool_bytes();
                    for item in plan {
                        if let MappedBatchItem::Cached(owner) = item {
                            physical.owners.remove(owner);
                        }
                    }
                    physical.batch_active = true;
                    physical.started_checkout = true;
                }
                let outcomes = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
                    Ok(outcomes) => outcomes,
                    Err(payload) => {
                        std::mem::forget(payload);
                        Vec::new()
                    }
                };
                self.settle_batch(plan, ids, grant, outcomes)
            })?
    }

    fn batch_bounds(
        &self,
        plan: &[MappedBatchItem],
    ) -> Result<MappedGrowthBounds, AllocationTransactionError> {
        if plan.is_empty() || plan.len() > MAX_MAPPED_BATCH_GRANULES {
            return Err(fail(
                "prepare batch",
                "select between one and 64 exact pool granules",
            ));
        }
        let mut mapped = 0_u64;
        let mut purchased = 0_u64;
        for item in plan {
            if !matches!(item, MappedBatchItem::AlreadyMapped(_)) {
                mapped = mapped.checked_add(self.handle_bytes).ok_or_else(|| {
                    fail(
                        "prepare batch",
                        "mapped granule count overflows the byte extent",
                    )
                })?;
            }
            if *item == MappedBatchItem::New {
                purchased = purchased.checked_add(self.handle_bytes).ok_or_else(|| {
                    fail(
                        "prepare batch",
                        "new granule count overflows the physical byte extent",
                    )
                })?;
            }
        }
        Ok(MappedGrowthBounds::new(mapped, purchased)?)
    }

    fn check_batch_owners(
        &self,
        physical: &PhysicalPool,
        plan: &[MappedBatchItem],
    ) -> Result<(), AllocationTransactionError> {
        let mut seen = HashSet::new();
        for item in plan {
            let (owner, valid) = match *item {
                MappedBatchItem::AlreadyMapped(owner) => (
                    owner,
                    matches!(physical.owners.get(&owner), Some(Owner::Mapped(bytes)) if *bytes == self.handle_bytes),
                ),
                MappedBatchItem::Cached(owner) => (
                    owner,
                    matches!(physical.owners.get(&owner), Some(Owner::Cached)),
                ),
                MappedBatchItem::New => continue,
            };
            if !valid || !seen.insert(owner) {
                return Err(fail(
                    "check batch owners",
                    "a granule owner is foreign, duplicated, stale, or not in the planned state",
                ));
            }
        }
        Ok(())
    }

    fn settle_batch(
        &self,
        plan: &[MappedBatchItem],
        ids: Vec<MappedPoolOwnerId>,
        mut grant: MappedGrowthGrant,
        mut outcomes: Vec<MappedBatchOutcome>,
    ) -> Result<MappedBatchResult, AllocationTransactionError> {
        use MappedBatchOutcome as O;
        let valid = outcomes.len() == plan.len()
            && plan
                .iter()
                .zip(&outcomes)
                .all(|(entry, &outcome)| match entry {
                    MappedBatchItem::AlreadyMapped(_) => outcome == O::Unchanged,
                    MappedBatchItem::Cached(_) => !matches!(outcome, O::Unchanged | O::NotAcquired),
                    MappedBatchItem::New => outcome != O::Unchanged,
                });
        let published = valid
            && outcomes
                .iter()
                .all(|o| matches!(o, O::Unchanged | O::Mapped));
        if !valid {
            outcomes = plan
                .iter()
                .map(|entry| {
                    if matches!(entry, MappedBatchItem::AlreadyMapped(_)) {
                        O::Unchanged
                    } else {
                        O::Unknown
                    }
                })
                .collect();
        } else if !published {
            for outcome in &mut outcomes {
                if *outcome == O::Mapped {
                    *outcome = O::RetainedMapped;
                }
            }
        }
        let mut mapped = 0;
        let mut uncertain = 0;
        let mut disposed_new = 0;
        let mut disposed_cached = 0;
        for (entry, outcome) in plan.iter().zip(&outcomes) {
            match outcome {
                O::Mapped | O::RetainedMapped => mapped += self.handle_bytes,
                O::Unknown => uncertain += self.handle_bytes,
                O::NotAcquired | O::Disposed if *entry == MappedBatchItem::New => {
                    disposed_new += self.handle_bytes
                }
                O::Disposed => disposed_cached += self.handle_bytes,
                _ => {}
            }
        }
        let mut physical = self.physical();
        let standing = physical.standing.as_mut().expect("live standing pool");
        let lease = standing._grant.as_mut().expect("standing lease");
        let refund = (|| -> Result<Option<MemoryLease>, MemoryError> {
            lease.shrink_to_mapped_capacity(grant.physical_capacity(), disposed_new)?;
            (disposed_cached != 0)
                .then(|| lease.split_off(disposed_cached))
                .transpose()
        })();
        let refund = match refund {
            Ok(refund) => refund,
            Err(error) => {
                physical.batch_active = false;
                for (entry, id) in plan.iter().zip(ids) {
                    if !matches!(entry, MappedBatchItem::AlreadyMapped(_)) {
                        physical.owners.insert(id, Owner::Unknown);
                    }
                }
                drop(physical);
                grant.retain_unknown();
                return Err(error.into());
            }
        };
        standing.refresh_pool_bytes();
        let owners: Vec<_> = outcomes
            .iter()
            .zip(ids)
            .map(|(&outcome, id)| {
                let owner = match outcome {
                    O::Unchanged | O::Disposed | O::NotAcquired => return None,
                    O::Mapped | O::RetainedMapped => Owner::Mapped(self.handle_bytes),
                    O::RetainedUnmapped => Owner::Mapped(0),
                    O::Cached => Owner::Cached,
                    O::Unknown => Owner::Unknown,
                };
                physical.owners.insert(id, owner);
                Some(id)
            })
            .collect();
        let settlement = if published {
            grant.commit_bytes(mapped)
        } else {
            grant.settle_retained_with_unknown(mapped, uncertain)
        };
        if settlement.is_err() {
            for id in owners.iter().flatten() {
                physical.owners.insert(*id, Owner::Unknown);
            }
        }
        physical.batch_active = false;
        drop(physical);
        drop(refund);
        settlement?;
        Ok(MappedBatchResult {
            published,
            outcomes,
            owners,
        })
    }
}
