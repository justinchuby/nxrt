//! Host-side funding for one exclusive mapped-pool checkout per grant.
//! This is not a foreign ABI. A caller must own the physical pool and report
//! actual mapping and release evidence; the manager only moves its leases.

use super::{
    AllocationTransactionError, AuthorityRecord, ExternalCapacityReservation, ManagerInner,
    MemoryContextOperation, ProcessAuthorityId, ProcessMemoryManager, RegisteredMemoryAuthority,
    RegisteredMemoryHolder, ScopedMemoryBinding, validate_process_delegation,
};
use crate::{MappedAllowance, MappedGrowthBounds, MappedGrowthGrant, MemoryLease};
use nxrt_memory_api::{BindingResource, MechanismLifecycle, MemoryRole, Tier};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

mod batch;
pub use batch::{
    MAX_MAPPED_BATCH_GRANULES, MappedBatchItem, MappedBatchOutcome, MappedBatchResult,
};

/// One host-issued grant, valid only in the pool that currently holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MappedPoolGrantId {
    manager: u64,
    generation: u64,
}

/// One exclusive physical-handle generation. Returning or reusing a handle
/// issues a new generation even when its physical address stays the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MappedPoolOwnerId(MappedPoolGrantId);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappedPoolCheckout {
    New,
    Cached(MappedPoolOwnerId),
}

/// Evidence for the independent mapped and physical ownership axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappedPoolOutcome {
    Applied {
        mapped_bytes: u64,
    },
    /// No new mapping or handle remains. A cached input is reusable again.
    RolledBack,
    /// The physical handle remains charged, even when no mapping survived.
    Retained {
        mapped_bytes: u64,
    },
    /// No mapping extent or refund can be proved.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappedPoolRelease {
    /// The mapping is gone and the same handle can be checked out again.
    Cached,
    /// Both mapping and physical ownership have ended.
    Disposed,
    /// Unmapping is proven, but the handle is still owned and not reusable.
    RetainedUnmapped,
    /// No terminal release is known. Keep this generation and its charge.
    Unproven,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedPoolCompletion {
    pub outcome: MappedPoolOutcome,
    /// Also returned for a rolled-back cache hit; that handle still exists.
    pub owner: Option<MappedPoolOwnerId>,
}

enum Owner {
    Cached,
    Mapped(u64),
    ReleaseUnproven(u64),
    Unknown,
}

struct PhysicalPool {
    standing: Option<ExternalCapacityReservation>,
    owners: HashMap<MappedPoolOwnerId, Owner>,
    backing_owner: Option<Arc<dyn BindingResource>>,
    batch_active: bool,
    started_checkout: bool,
}

struct Admission {
    manager: Arc<ManagerInner>,
    authority: ProcessAuthorityId,
}

impl Drop for Admission {
    fn drop(&mut self) {
        self.manager
            .lock_state()
            .mapped_pool_admissions
            .remove(&self.authority);
    }
}

struct Prepared {
    id: MappedPoolGrantId,
    grant: Option<MappedGrowthGrant>,
    plan: Option<Vec<MappedBatchItem>>,
    // Drop the real grant (including its operation gate) before admitting
    // another checkout on this authority.
    _admission: Admission,
}

/// Host owner of a standing, manager-registered pool lease. The checkpoint
/// admits only exclusive checkouts under an existing Device quota delegation.
pub struct RegisteredMappedPool {
    binding: ScopedMemoryBinding,
    allowance: MappedAllowance,
    handle_bytes: u64,
    physical_ceiling: u64,
    pending: Mutex<Option<Prepared>>,
    physical: Mutex<PhysicalPool>,
}

impl ProcessMemoryManager {
    /// Validate the exact live host enrollment before creating provider resources.
    /// This is a preflight: registration still rechecks the owner after creation.
    pub fn validate_mapped_pool_authority(
        &self,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(authority.manager, "mapped pool authority")?;
        self.ensure_manager(holder.manager, "mapped pool holder")?;
        if holder.authority() != authority.identity() {
            return Err(AllocationTransactionError::HolderAuthorityMismatch {
                holder: holder.id(),
                holder_authority: holder.authority(),
                binding_authority: authority.identity(),
            });
        }
        if authority.device().tier != Tier::Device {
            return Err(fail(
                "enroll backing",
                "select a Device authority with an existing process quota delegation",
            ));
        }
        let state = self.inner.lock_state();
        if !state
            .authority_views
            .contains_key(&authority.binding_identity())
        {
            return Err(AllocationTransactionError::Unregistered(
                "mapped pool authority",
            ));
        }
        if !state.holders.contains_key(&holder.id()) {
            return Err(AllocationTransactionError::Unregistered(
                "mapped pool holder",
            ));
        }
        if state.lost_devices.contains(&authority.device()) {
            return Err(fail(
                "enroll backing",
                "the Device is lost; use a live registered authority",
            ));
        }
        drop(state);
        device_delegation(&authority.record, 0)?;
        Ok(())
    }
}

impl ScopedMemoryBinding {
    pub fn register_mapped_pool(
        &self,
        holder: &RegisteredMemoryHolder,
        role: MemoryRole,
        handle_bytes: u64,
    ) -> Result<RegisteredMappedPool, AllocationTransactionError> {
        let authority = RegisteredMemoryAuthority {
            manager: self.manager.id,
            record: Arc::clone(&self.authority),
        };
        if authority.device().tier != Tier::Device || handle_bytes == 0 {
            return Err(fail(
                "register pool",
                "use a Device binding and a nonzero physical handle size",
            ));
        }
        let physical_ceiling = device_delegation(&self.authority, handle_bytes)?;
        drop(self.context.begin_transaction()?);
        check_active(self)?;
        let manager = ProcessMemoryManager {
            inner: Arc::clone(&self.manager),
        };
        // The zero-byte lease establishes an owner, not a byte claim.
        // All physical growth of this owner must convert an admitted grant.
        let standing =
            manager.reserve_external_capacity(&authority, holder, Tier::Device, role, 0)?;
        let governor =
            self.authority
                .governor
                .as_ref()
                .ok_or(AllocationTransactionError::MissingGovernor(
                    self.authority.id,
                ))?;
        let allowance = governor.reserve_mapped_allowance(Tier::Device, 0, role, holder.id())?;
        let _context = self.context.begin_transaction()?;
        Ok(self
            .binding
            .with_active_mechanism("registering a mapped pool", || RegisteredMappedPool {
                binding: self.clone(),
                allowance,
                handle_bytes,
                physical_ceiling,
                pending: Mutex::new(None),
                physical: Mutex::new(PhysicalPool {
                    standing: Some(standing),
                    owners: HashMap::new(),
                    backing_owner: None,
                    batch_active: false,
                    started_checkout: false,
                }),
            })?)
    }
}

impl RegisteredMappedPool {
    /// Retain the enrolled provider's backing and code alongside the standing
    /// lease. Only an empty, unbound pool may take its first backing owner.
    /// The backing owner must not retain this pool through a strong reference.
    pub fn pin_backing_owner(
        &self,
        owner: Arc<dyn BindingResource>,
    ) -> Result<(), AllocationTransactionError> {
        let mut physical = self.physical();
        if physical.backing_owner.is_some()
            || physical.started_checkout
            || physical
                .standing
                .as_ref()
                .is_some_and(|standing| standing.bytes() != 0)
        {
            return Err(fail(
                "enroll backing",
                "bind the provider before the pool acquires physical ownership and do not replace its backing",
            ));
        }
        physical.backing_owner = Some(owner);
        Ok(())
    }

    fn next_id(&self) -> Result<MappedPoolGrantId, AllocationTransactionError> {
        Ok(MappedPoolGrantId {
            manager: self.binding.manager.id,
            generation: self.binding.manager.next()?,
        })
    }

    fn physical(&self) -> MutexGuard<'_, PhysicalPool> {
        self.physical
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn enter(&self) -> Result<MemoryContextOperation, AllocationTransactionError> {
        let operation = self.binding.context.begin_transaction()?;
        check_active(&self.binding)?;
        Ok(operation)
    }

    /// Prepare a grant before entering any provider, capture, or pool lock.
    /// Reclaim may inspect or settle existing owners, but attempting a second
    /// checkout on the same registered authority fails instead of waiting.
    pub fn prepare(
        &self,
        mapped_upper_bound: u64,
    ) -> Result<MappedPoolGrantId, AllocationTransactionError> {
        self.prepare_inner(MappedGrowthBounds::equal(mapped_upper_bound), false, None)
    }

    /// Checked funding for one registered checkout. A known cache hit needs
    /// no new purchase; `checkout` must still validate its exact cache owner.
    /// This does not change the ordinary or cold Native V1 admission path.
    pub fn prepare_with_bounds(
        &self,
        bounds: MappedGrowthBounds,
    ) -> Result<MappedPoolGrantId, AllocationTransactionError> {
        if bounds.new_physical_bytes != 0 && bounds.new_physical_bytes != self.handle_bytes {
            return Err(fail(
                "prepare grant",
                "a single pool checkout may purchase zero or one physical handle",
            ));
        }
        self.prepare_inner(bounds, true, None)
    }

    fn prepare_inner(
        &self,
        bounds: MappedGrowthBounds,
        checked: bool,
        plan: Option<Vec<MappedBatchItem>>,
    ) -> Result<MappedPoolGrantId, AllocationTransactionError> {
        let mapped_upper_bound = bounds.mapped_bytes;
        if mapped_upper_bound == 0 && !checked {
            return Err(fail(
                "prepare grant",
                "request a nonzero mapped upper bound",
            ));
        }
        drop(self.enter()?);
        let id = self.next_id()?;
        let authority = self.binding.authority.id;
        if !self
            .binding
            .manager
            .lock_state()
            .mapped_pool_admissions
            .insert(authority)
        {
            return Err(fail(
                "prepare grant",
                "this authority already has a pool checkout in progress; finish or cancel it first",
            ));
        }
        let admission = Admission {
            manager: Arc::clone(&self.binding.manager),
            authority,
        };
        if self
            .physical()
            .owners
            .values()
            .any(|owner| matches!(owner, Owner::Unknown))
        {
            return Err(fail(
                "prepare grant",
                "pool owns a checkout with unknown completion; keep the owner and resolve its context before further growth",
            ));
        }
        let governor = self
            .binding
            .authority
            .governor
            .as_ref()
            .ok_or(AllocationTransactionError::MissingGovernor(authority))?;
        device_delegation(&self.binding.authority, mapped_upper_bound)?;
        let mut grant = if checked {
            governor.prepare_mapped_growth_with_bounds(&self.allowance, bounds)?
        } else {
            governor.prepare_mapped_growth(&self.allowance, mapped_upper_bound)?
        };
        // The atomic physical conversion must obey process delegation even
        // when someone changes the underlying authority limit after prepare.
        grant.physical_capacity().physical_ceiling = self.physical_ceiling;
        if checked {
            grant.physical_capacity().check_purchase_budget()?;
        }
        let _context = self.enter()?;
        *self.pending.lock().unwrap_or_else(|p| p.into_inner()) = Some(Prepared {
            id,
            grant: Some(grant),
            plan,
            _admission: admission,
        });
        Ok(id)
    }

    fn take(&self, id: MappedPoolGrantId) -> Result<Prepared, AllocationTransactionError> {
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        match pending.as_ref() {
            Some(prepared) if prepared.id == id => Ok(pending.take().expect("checked live grant")),
            _ => Err(fail(
                "consume grant",
                "grant is foreign, stale, or already consumed; use this pool's current grant",
            )),
        }
    }

    pub fn cancel(&self, grant: MappedPoolGrantId) -> Result<(), AllocationTransactionError> {
        drop(self.take(grant)?);
        Ok(())
    }

    /// Spend only on a new handle, then run one physical checkout without
    /// holding any host lock. The grant cannot be replayed, even on failure.
    ///
    /// # Safety
    /// `provider` must act on this exact registered pool and checkout. It
    /// must only report `RolledBack` after proving no newly acquired handle
    /// survives (and returning a cached handle to the pool). It may not
    /// publish a mapping to device work before the host accepts its outcome.
    pub unsafe fn checkout(
        &self,
        id: MappedPoolGrantId,
        checkout: MappedPoolCheckout,
        provider: impl FnOnce() -> MappedPoolOutcome,
    ) -> Result<MappedPoolCompletion, AllocationTransactionError> {
        let prepared = self.take(id)?;
        if prepared.plan.is_some() {
            return Err(fail(
                "check out handle",
                "consume this grant with its prepared batch",
            ));
        }
        let _context = self.binding.context.begin_transaction()?;
        self.binding
            .binding
            .with_active_mechanism("checking out a mapped pool handle", || {
                self.checkout_active(prepared, checkout, provider)
            })?
    }

    fn checkout_active(
        &self,
        mut prepared: Prepared,
        checkout: MappedPoolCheckout,
        provider: impl FnOnce() -> MappedPoolOutcome,
    ) -> Result<MappedPoolCompletion, AllocationTransactionError> {
        let id = prepared.id;
        let mut grant = prepared.grant.take().expect("checked live grant");
        {
            let mut physical = self.physical();
            match checkout {
                MappedPoolCheckout::New => {
                    let standing = physical.standing.as_mut().expect("live standing owner");
                    standing
                        ._grant
                        .as_mut()
                        .expect("registered standing lease")
                        .grow_from_mapped_capacity(grant.physical_capacity(), self.handle_bytes)?;
                    standing.refresh_pool_bytes();
                }
                MappedPoolCheckout::Cached(owner) => match physical.owners.get(&owner) {
                    Some(Owner::Cached) => {
                        physical.owners.remove(&owner);
                    }
                    _ => {
                        return Err(fail(
                            "reuse checkout",
                            "owner is not a live cached handle of this pool; use its current cache generation",
                        ));
                    }
                },
            }
            physical.started_checkout = true;
        }
        let mut outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(provider)) {
            Ok(outcome) => outcome,
            Err(payload) => {
                std::mem::forget(payload);
                MappedPoolOutcome::Unknown
            }
        };
        let id = MappedPoolOwnerId(id);
        let owner = match outcome {
            MappedPoolOutcome::Applied { mapped_bytes }
            | MappedPoolOutcome::Retained { mapped_bytes }
                if mapped_bytes > grant.requested_bytes() || mapped_bytes > self.handle_bytes =>
            {
                outcome = MappedPoolOutcome::Unknown;
                grant.retain_unknown();
                Some(Owner::Unknown)
            }
            MappedPoolOutcome::Applied { mapped_bytes }
            | MappedPoolOutcome::Retained { mapped_bytes } => {
                // Record the physical owner even if the existing authority's
                // final attribution fails. Its lease must stay charged.
                let result = if matches!(outcome, MappedPoolOutcome::Applied { .. }) {
                    grant.commit_bytes(mapped_bytes)
                } else {
                    grant.settle_retained_bytes(mapped_bytes)
                };
                if let Err(error) = result {
                    self.physical().owners.insert(id, Owner::Unknown);
                    return Err(error.into());
                }
                Some(Owner::Mapped(mapped_bytes))
            }
            MappedPoolOutcome::RolledBack => match checkout {
                MappedPoolCheckout::New => {
                    let mut physical = self.physical();
                    let standing = physical.standing.as_mut().expect("live standing owner");
                    standing
                        ._grant
                        .as_mut()
                        .expect("registered standing lease")
                        .shrink_to_mapped_capacity(grant.physical_capacity(), self.handle_bytes)?;
                    standing.refresh_pool_bytes();
                    None
                }
                MappedPoolCheckout::Cached(_) => Some(Owner::Cached),
            },
            MappedPoolOutcome::Unknown => {
                grant.retain_unknown();
                Some(Owner::Unknown)
            }
        };
        Ok(MappedPoolCompletion {
            outcome,
            owner: owner.map(|owner| {
                self.physical().owners.insert(id, owner);
                id
            }),
        })
    }

    /// Settle one exact physical owner, including a known residual whose
    /// deferred release has now completed. Unknown growth cannot be refunded
    /// through this receipt: it has no exact mapped settlement.
    /// A cache return yields a fresh owner; an unproven release preserves its
    /// owner but prevents that generation from being checked out.
    ///
    /// # Safety
    /// The caller must attest the disposition for this exact generation after
    /// an ordered release. In particular, `Disposed` requires completed
    /// unmapping *and* confirmed physical disposal, not a queued action.
    pub unsafe fn release(
        &self,
        owner: MappedPoolOwnerId,
        release: MappedPoolRelease,
    ) -> Result<Option<MappedPoolOwnerId>, AllocationTransactionError> {
        let mut physical = self.physical();
        if physical.batch_active {
            return Err(fail(
                "settle owner",
                "a pinned batch is using the pool; retry release after it completes",
            ));
        }
        let mapped = match physical.owners.get(&owner) {
            Some(Owner::Mapped(bytes) | Owner::ReleaseUnproven(bytes)) => *bytes,
            Some(Owner::Cached) if release != MappedPoolRelease::Cached => 0,
            _ => {
                return Err(fail(
                    "settle owner",
                    "owner is foreign, stale, or has no exact release proof; keep its charge until ownership is settled",
                ));
            }
        };
        if release == MappedPoolRelease::Unproven {
            physical
                .owners
                .insert(owner, Owner::ReleaseUnproven(mapped));
            return Ok(Some(owner));
        }
        if release == MappedPoolRelease::RetainedUnmapped {
            self.allowance.unmap(mapped);
            physical.owners.insert(owner, Owner::ReleaseUnproven(0));
            return Ok(Some(owner));
        }
        let cached = (release == MappedPoolRelease::Cached)
            .then(|| self.next_id())
            .transpose()?
            .map(MappedPoolOwnerId);
        let refund: Option<MemoryLease> = if cached.is_none() {
            let standing = physical.standing.as_mut().expect("live standing owner");
            let refund = standing
                ._grant
                .as_mut()
                .expect("registered standing lease")
                .split_off(self.handle_bytes)?;
            standing.refresh_pool_bytes();
            Some(refund)
        } else {
            None
        };
        physical.owners.remove(&owner);
        self.allowance.unmap(mapped);
        if let Some(cached) = cached {
            physical.owners.insert(cached, Owner::Cached);
        }
        drop(physical);
        drop(refund);
        Ok(cached)
    }

    pub fn mapped_bytes(&self) -> u64 {
        self.allowance.mapped_bytes()
    }

    pub fn handle_bytes(&self) -> u64 {
        self.handle_bytes
    }
}

impl Drop for RegisteredMappedPool {
    fn drop(&mut self) {
        let physical = self.physical.get_mut().unwrap_or_else(|p| p.into_inner());
        if !physical.owners.is_empty()
            || physical
                .standing
                .as_ref()
                .is_some_and(|standing| standing.bytes() != 0)
        {
            // A forgotten callback or unknown outcome cannot advertise free
            // Device capacity. Keep its actual owner and context registration.
            std::mem::forget((
                physical.standing.take(),
                physical.backing_owner.take(),
                self.binding.clone(),
                self.allowance.clone(),
            ));
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "process memory: retaining mapped pool {:?} and its Device charge; no terminal release was proved for {} owner(s)",
                self.binding.identity(),
                physical.owners.len()
            );
        }
    }
}

impl ExternalCapacityReservation {
    fn refresh_pool_bytes(&mut self) {
        self.bytes = self
            ._grant
            .as_ref()
            .expect("registered standing lease")
            .bytes();
        self.manager
            .inner
            .lock_state()
            .external_capacities
            .get_mut(&self.id)
            .expect("live standing owner")
            .bytes = self.bytes;
    }
}

fn check_active(binding: &ScopedMemoryBinding) -> Result<(), AllocationTransactionError> {
    if binding.mechanism_snapshot()?.lifecycle != MechanismLifecycle::Active {
        return Err(fail(
            "pin pool",
            "the registered mechanism is no longer active; use a live Device binding",
        ));
    }
    Ok(())
}

fn device_delegation(
    authority: &AuthorityRecord,
    requested: u64,
) -> Result<u64, AllocationTransactionError> {
    let delegated =
        validate_process_delegation(authority, Tier::Device, requested)?.ok_or_else(|| {
            fail(
                "enroll backing",
                "delegate this Device authority its existing process quota before opening the pool",
            )
        })?;
    let local_extent = authority.governor.as_ref()
        .and_then(|governor| governor.configured_byte_limit(Tier::Device))
        .ok_or_else(|| fail("enroll backing", "the Device authority must expose its exact configured physical ceiling before opening a delegated pool"))?;
    if local_extent > delegated {
        return Err(AllocationTransactionError::StaleProcessDelegation {
            authority: authority.id,
            tier: Tier::Device,
            delegated,
            local_extent,
        });
    }
    Ok(delegated)
}

fn fail(stage: &'static str, reason: &'static str) -> AllocationTransactionError {
    AllocationTransactionError::Step {
        stage,
        reason: reason.into(),
    }
}
