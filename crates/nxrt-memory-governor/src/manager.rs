//! Process-scoped memory registration and allocation transaction coordination.
//!
//! [`AllocationRegistry`] is deliberately an orchestration layer. The
//! [`BindingRegistry`] remains the single registration, selection, binding, and
//! allocation-identity ledger. Governors remain the source of budget policy,
//! holders remain the only components allowed to choose what they reclaim, and
//! execution providers remain responsible for stream/copy/commit/decommit and
//! deferred-release ordering.
//!
//! # Lock order
//!
//! Registration is serialized by one manager registration gate and may then
//! enter the registry. The manager state lock is never held while entering the
//! registry. A finite process-limit transition takes the registration gate,
//! then the tier quota gate, allocation book, and allocation charge locks in
//! that order. Publication takes the quota gate before the allocation book;
//! settlement never retains a charge lock while entering either. No manager
//! lock is held while calling a governor, holder, allocator, capability, queue,
//! or fence. Pressure responders and allocation callbacks always run with every
//! manager and registry lock dropped. The registry's own rule remains stricter:
//! its registry and per-mechanism locks are never held together.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

use nxrt_memory_api::{
    AllocationIdentity, AllocationReleaseOutcome, AllocationReleaseState, AuthorityIdentity,
    BindingError, BindingIdentity, BindingRegistry, BindingResource, BoundVirtualBacking,
    DeviceAllocator, DeviceKey, MechanismIdentity, MechanismSnapshot, MemoryBinding,
    OwningAllocation, PreparedAllocationRelease, ProviderContextIdentity, ProviderContextPin,
    ProviderContextPinError, ProviderContextPinSource, QuarantineReason, RegisteredAuthority,
    RegisteredMechanism, RegisteredProviderContext, ReleaseAccounting, ResidualOwnership,
};

use crate::{
    CapacityRange, HolderId, MemoryAuthority, MemoryLease, PressureRegistration, PressureResponder,
};
use nxrt_memory_api::{MemoryError, MemoryRole, Tier};

mod context_activity;
use context_activity::{AdmissionError, ContextActivity, ContextLifecycle};

static NEXT_MANAGER_ID: AtomicU64 = AtomicU64::new(1);

/// Provider/context hook for process-wide device-loss publication.
pub trait DeviceLossListener: Send + Sync + fmt::Debug {
    fn mark_device_lost(&self, reason: &str);
}

/// Process-wide ceilings applied in addition to each authority's local budget.
///
/// The default is unbounded so adopting the manager does not silently change
/// existing admission. A finite process limit is a parent quota, not a second
/// physical-memory authority: every transaction still names exactly one local
/// authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessMemoryLimits {
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub disk_bytes: u64,
}

impl ProcessMemoryLimits {
    pub const UNLIMITED: Self = Self {
        device_bytes: u64::MAX,
        host_bytes: u64::MAX,
        disk_bytes: u64::MAX,
    };

    const fn as_array(self) -> [u64; 3] {
        [self.device_bytes, self.host_bytes, self.disk_bytes]
    }
}

impl Default for ProcessMemoryLimits {
    fn default() -> Self {
        Self::UNLIMITED
    }
}

/// Manager-local canonical identity for one physical accounting authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProcessAuthorityId {
    manager: u64,
    serial: u64,
}

/// Identity used to deduplicate shared physical ownership in snapshots.
///
/// It includes the canonical authority so aliases can never make one physical
/// allocation appear shared across independently grantable books.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedPhysicalIdentity {
    manager: u64,
    authority: ProcessAuthorityId,
    serial: u64,
}

/// How a transaction's authority charge is owned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationChargeMode {
    /// The manager obtains and retains a [`MemoryLease`] until physical release.
    Managed,
    /// The selected allocator/governor already owns the authority charge.
    ///
    /// This is the CUDA VMM mapped-growth path: the manager still coordinates
    /// process quota and observes the charge, but taking another lease would
    /// double-charge the same physical granules.
    AuthorityManaged,
    /// Compatibility allocation with no authority-visible charge.
    ///
    /// Snapshots report these bytes as unattributed rather than pretending the
    /// absence of accounting means zero residency.
    Compatibility,
}

#[derive(Debug)]
struct ProcessQuota {
    limits: [AtomicU64; 3],
    used: [AtomicU64; 3],
    gates: [Mutex<()>; 3],
}

impl ProcessQuota {
    fn new(limits: ProcessMemoryLimits) -> Arc<Self> {
        let limits = limits.as_array();
        Arc::new(Self {
            limits: std::array::from_fn(|index| AtomicU64::new(limits[index])),
            used: std::array::from_fn(|_| AtomicU64::new(0)),
            gates: std::array::from_fn(|_| Mutex::new(())),
        })
    }

    fn lock(&self, tier: Tier) -> MutexGuard<'_, ()> {
        self.gates[tier.index()]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn limit(&self, tier: Tier) -> u64 {
        self.limits[tier.index()].load(Ordering::Acquire)
    }

    fn used(&self, tier: Tier) -> u64 {
        self.used[tier.index()].load(Ordering::Acquire)
    }

    fn available(&self, tier: Tier) -> u64 {
        self.limit(tier).saturating_sub(self.used(tier))
    }

    fn reserve(
        self: &Arc<Self>,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
    ) -> Result<ProcessQuotaLease, MemoryError> {
        self.reserve_range(tier, CapacityRange::exact(bytes), role)
    }

    fn reserve_range(
        self: &Arc<Self>,
        tier: Tier,
        capacity: CapacityRange,
        role: MemoryRole,
    ) -> Result<ProcessQuotaLease, MemoryError> {
        let _gate = self.lock(tier);
        let index = tier.index();
        let used = self.used[index].load(Ordering::Acquire);
        let minimum = capacity.minimum();
        let next = used
            .checked_add(minimum)
            .ok_or(MemoryError::InvalidRequest {
                tier: tier.name(),
                requested: minimum,
                reason: "the process memory reservation overflows its byte counter",
            })?;
        let limit = self.limits[index].load(Ordering::Acquire);
        if next > limit {
            return Err(MemoryError::TierExhausted {
                tier: tier.name(),
                requested: minimum,
                used,
                limit,
                available: limit.saturating_sub(used),
                role,
            });
        }
        let bytes = capacity.preferred().min(limit - used);
        self.used[index].store(used + bytes, Ordering::Release);
        Ok(ProcessQuotaLease {
            quota: Arc::clone(self),
            tier,
            bytes,
        })
    }

    fn release(&self, tier: Tier, bytes: u64) {
        let _gate = self.lock(tier);
        let index = tier.index();
        let used = self.used[index].load(Ordering::Acquire);
        self.used[index].store(used.saturating_sub(bytes), Ordering::Release);
    }
}

#[derive(Debug)]
struct ProcessQuotaLease {
    quota: Arc<ProcessQuota>,
    tier: Tier,
    bytes: u64,
}

impl ProcessQuotaLease {
    fn shrink(&mut self, bytes: u64) -> u64 {
        let released = bytes.min(self.bytes);
        if released != 0 {
            self.quota.release(self.tier, released);
            self.bytes -= released;
        }
        released
    }
}

impl Drop for ProcessQuotaLease {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.quota.release(self.tier, self.bytes);
        }
    }
}

struct AuthorityRecord {
    id: ProcessAuthorityId,
    registered: RegisteredAuthority,
    label: Arc<str>,
    governor: Option<Arc<dyn MemoryAuthority + Send + Sync>>,
    memory_authority: Option<crate::MemoryAuthorityId>,
    process_delegations: Arc<Mutex<HashMap<Tier, ProcessQuotaLease>>>,
}

impl fmt::Debug for AuthorityRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthorityRecord")
            .field("id", &self.id)
            .field("registered", &self.registered)
            .field("label", &self.label)
            .field("memory_authority", &self.memory_authority)
            .field(
                "process_delegations",
                &self
                    .process_delegations
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
            )
            .finish_non_exhaustive()
    }
}

struct AuthorityPin {
    label: Arc<str>,
    _resource: Arc<dyn BindingResource>,
    _governor: Option<Arc<dyn MemoryAuthority + Send + Sync>>,
}

impl fmt::Debug for AuthorityPin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthorityPin")
            .field("label", &self.label)
            .field("governed", &self._governor.is_some())
            .finish_non_exhaustive()
    }
}

struct ContextRecord {
    registered: RegisteredProviderContext,
    label: Arc<str>,
    activity: ContextActivity,
}

impl fmt::Debug for ContextRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (lifecycle, active_transactions) = self.activity.snapshot();
        formatter
            .debug_struct("ContextRecord")
            .field("registered", &self.registered)
            .field("label", &self.label)
            .field("lifecycle", &lifecycle)
            .field("active_transactions", &active_transactions)
            .finish()
    }
}

impl ContextRecord {
    fn begin_transaction(
        self: &Arc<Self>,
    ) -> Result<MemoryContextOperation, AllocationTransactionError> {
        self.activity.enter().map_err(|error| match error {
            AdmissionError::Closed => {
                AllocationTransactionError::TerminatedContext(self.registered.identity())
            }
            AdmissionError::CountExhausted => AllocationTransactionError::InvalidPublication(
                "context transaction counter exhausted its addressable capacity; finish existing operations before starting more",
            ),
        })?;
        Ok(MemoryContextOperation {
            context: Arc::clone(self),
        })
    }

    fn ensure_active(&self) -> Result<(), AllocationTransactionError> {
        if self.activity.snapshot().0 != ContextLifecycle::Active {
            return Err(AllocationTransactionError::TerminatedContext(
                self.registered.identity(),
            ));
        }
        Ok(())
    }

    fn mark_retiring(&self) {
        self.activity.mark_retiring();
    }

    fn mark_lost(&self) {
        self.activity.mark_lost();
    }

    fn prepare_confirmation(&self) -> Result<bool, AllocationTransactionError> {
        match self.activity.snapshot().0 {
            ContextLifecycle::Lost => Ok(true),
            ContextLifecycle::Terminated => Ok(false),
            lifecycle => Err(AllocationTransactionError::ContextNotLost {
                context: self.registered.identity(),
                lifecycle: match lifecycle {
                    ContextLifecycle::Active => "active",
                    ContextLifecycle::Retiring => "retiring",
                    ContextLifecycle::Lost => "lost",
                    ContextLifecycle::Terminated => "terminated",
                },
            }),
        }
    }

    fn mark_terminated(&self) {
        self.activity.mark_terminated();
    }

    fn wait_quiescent(&self) {
        self.activity.wait_quiescent();
    }
}

pub struct MemoryContextOperation {
    context: Arc<ContextRecord>,
}

impl fmt::Debug for MemoryContextOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryContextOperation")
            .field("context", &self.context.registered.identity())
            .finish_non_exhaustive()
    }
}

impl Drop for MemoryContextOperation {
    fn drop(&mut self) {
        self.context.activity.leave();
    }
}

#[derive(Debug)]
struct MechanismRecord {
    registered: RegisteredMechanism,
    context: Arc<ContextRecord>,
    authority: Arc<AuthorityRecord>,
    label: Arc<str>,
}

struct HolderRecord {
    id: HolderId,
    authority: ProcessAuthorityId,
    label: Arc<str>,
    responder: Option<Weak<dyn PressureResponder>>,
    _pressure_registration: Option<PressureRegistration>,
}

impl fmt::Debug for HolderRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HolderRecord")
            .field("id", &self.id)
            .field("authority", &self.authority)
            .field("label", &self.label)
            .field(
                "has_responder",
                &(self.responder.is_some() || self._pressure_registration.is_some()),
            )
            .finish()
    }
}

#[derive(Default)]
struct ManagerState {
    /// Transaction gates only. Registration membership remains solely in
    /// `BindingRegistry`.
    contexts: HashMap<ProviderContextIdentity, Arc<ContextRecord>>,
    governed_authorities: HashMap<crate::MemoryAuthorityId, Arc<AuthorityRecord>>,
    authorities: HashMap<ProcessAuthorityId, Arc<AuthorityRecord>>,
    authority_views: HashMap<AuthorityIdentity, Arc<AuthorityRecord>>,
    holders: HashMap<HolderId, Arc<HolderRecord>>,
    device_loss_listeners: HashMap<DeviceKey, Vec<Weak<dyn DeviceLossListener>>>,
    device_loss_generation: HashMap<DeviceKey, u64>,
    lost_devices: HashSet<DeviceKey>,
    external_capacities: HashMap<u64, ExternalCapacitySnapshot>,
}

impl fmt::Debug for ManagerState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ManagerState")
            .field("context_transaction_gates", &self.contexts.len())
            .field("authorities", &self.authorities.len())
            .field("authority_views", &self.authority_views.len())
            .field("holders", &self.holders.len())
            .field("device_loss_devices", &self.device_loss_listeners.len())
            .finish()
    }
}

struct ManagerInner {
    id: u64,
    registry: BindingRegistry,
    next_identity: AtomicU64,
    registration_gate: Mutex<()>,
    state: Mutex<ManagerState>,
    book: Arc<SettlementBook>,
}

impl fmt::Debug for ManagerInner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ManagerInner")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl ManagerInner {
    fn lock_state(&self) -> MutexGuard<'_, ManagerState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn next(&self) -> Result<u64, AllocationTransactionError> {
        self.next_identity
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| AllocationTransactionError::IdentityExhausted)
    }

    fn authority(
        &self,
        id: ProcessAuthorityId,
    ) -> Result<Arc<AuthorityRecord>, AllocationTransactionError> {
        if id.manager != self.id {
            return Err(AllocationTransactionError::ForeignHandle("authority"));
        }
        self.lock_state()
            .authorities
            .get(&id)
            .cloned()
            .ok_or(AllocationTransactionError::Unregistered("authority"))
    }

    fn pressure(
        &self,
        authority: ProcessAuthorityId,
        tier: Tier,
        want: u64,
    ) -> Result<u64, MemoryError> {
        let governor = self
            .lock_state()
            .authorities
            .get(&authority)
            .and_then(|record| record.governor.clone());
        if let Some(governor) = governor
            && let Some(registry) = governor.pressure_registry(tier)
        {
            registry.validate(governor.authority_id(tier), tier)?;
            return registry.reclaim(want);
        }
        // Ungoverned/third-party authorities may expose only the process-level
        // callback. Governed shared registries never enroll a second copy here.
        let responders = {
            let state = self.lock_state();
            state
                .holders
                .values()
                .filter(|holder| holder.authority == authority)
                .filter_map(|holder| holder.responder.as_ref()?.upgrade())
                .collect::<Vec<_>>()
        };
        let mut released = 0u64;
        for responder in responders {
            if released >= want {
                break;
            }
            released = released
                .saturating_add(responder.on_pressure(tier, want.saturating_sub(released))?);
        }
        Ok(released)
    }
}

/// Process-level coordinator over one binding registry and multiple authorities.
#[derive(Clone, Debug)]
pub struct AllocationRegistry {
    inner: Arc<ManagerInner>,
}

mod registration;
mod retirement;
impl AllocationRegistry {
    pub fn new() -> Result<Self, BindingError> {
        Self::with_limits(ProcessMemoryLimits::UNLIMITED)
    }

    pub fn with_limits(limits: ProcessMemoryLimits) -> Result<Self, BindingError> {
        let id = NEXT_MANAGER_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map_err(|_| BindingError::IdentityExhausted)?;
        let quota = ProcessQuota::new(limits);
        Ok(Self {
            inner: Arc::new(ManagerInner {
                id,
                registry: BindingRegistry::new()?,
                next_identity: AtomicU64::new(1),
                registration_gate: Mutex::new(()),
                state: Mutex::new(ManagerState::default()),
                book: Arc::new(SettlementBook::new(id, quota)),
            }),
        })
    }

    pub fn set_process_limit(&self, tier: Tier, bytes: u64) -> Result<(), MemoryError> {
        // Authority delegation and a finite-limit transition both create parent
        // coverage. Serialize them so the transition sees the canonical set of
        // authorities whose allocations are already covered by a delegation.
        let _registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let authorities = {
            let state = self.inner.lock_state();
            state.authorities.values().cloned().collect::<Vec<_>>()
        };
        let delegated = authorities
            .into_iter()
            .filter_map(|authority| {
                authority
                    .process_delegations
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .contains_key(&tier)
                    .then_some(authority.id)
            })
            .collect::<HashSet<_>>();
        self.inner.book.set_process_limit(tier, bytes, &delegated)
    }

    pub fn process_limit(&self, tier: Tier) -> u64 {
        self.inner.book.quota.limit(tier)
    }

    /// Admit an externally owned payload before its backing is acquired.
    /// The returned owner must outlive that payload. These are conservative
    /// addressable-capacity allowances, not allocator/physical/RSS claims.
    /// A Host authority can also admit external Disk payloads when its
    /// governor identifies both tiers with the same physical ledger.
    pub fn reserve_external_capacity(
        &self,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        tier: Tier,
        role: MemoryRole,
        bytes: u64,
    ) -> Result<ExternalCapacityReservation, AllocationTransactionError> {
        self.reserve_external_capacity_inner(authority, holder, tier, role, bytes, false)?
            .ok_or(AllocationTransactionError::InvalidPublication(
                "required external admission returned no owner",
            ))
    }

    /// Try one exact optional external capacity without invoking pressure or
    /// reclaim. Unsupported non-reclaiming governors decline with `None`.
    /// Configuration, registration and ownership errors remain errors.
    pub fn try_reserve_external_capacity(
        &self,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        tier: Tier,
        role: MemoryRole,
        bytes: u64,
    ) -> Result<Option<ExternalCapacityReservation>, AllocationTransactionError> {
        self.reserve_external_capacity_inner(authority, holder, tier, role, bytes, true)
    }

    fn reserve_external_capacity_inner(
        &self,
        authority: &RegisteredMemoryAuthority,
        holder: &RegisteredMemoryHolder,
        tier: Tier,
        role: MemoryRole,
        bytes: u64,
        optional: bool,
    ) -> Result<Option<ExternalCapacityReservation>, AllocationTransactionError> {
        self.ensure_manager(authority.manager, "authority")?;
        self.ensure_manager(holder.manager, "holder")?;
        if holder.record.authority != authority.record.id {
            return Err(AllocationTransactionError::HolderAuthorityMismatch {
                holder: holder.record.id,
                holder_authority: holder.record.authority,
                binding_authority: authority.record.id,
            });
        }
        // Host and Disk can share one ledger. Only external capacity
        // needs no allocator, and only the same authority can fund both.
        let shared_disk = tier == Tier::Disk
            && authority.device() == DeviceKey::HOST
            && authority.record.governor.as_ref().is_some_and(|governor| {
                Some(governor.authority_id(tier)) == authority.memory_authority_id()
            });
        if tier != authority.device().tier && !shared_disk {
            return Err(AllocationTransactionError::TierMismatch {
                expected: authority.device().tier,
                actual: tier,
            });
        }
        if !self.inner.lock_state().holders.contains_key(&holder.id()) {
            return Err(AllocationTransactionError::Unregistered("holder"));
        }
        let id = self.inner.next()?;
        let mut request = AllocationRequest::managed(0, 1, tier, role, holder.clone(), bytes);
        if authority.has_process_delegation(tier) {
            request.process_reserve_bytes = 0;
        }
        validate_capacity_request(&self.inner, &authority.record, &request)?;
        let (process, grant) = if optional {
            let Some(reserved) =
                try_reserve_external_exact(&self.inner, &authority.record, &request)?
            else {
                return Ok(None);
            };
            (reserved.process, reserved.authority)
        } else {
            reserve_capacity(&self.inner, &authority.record, &request)?
        };
        let record = ExternalCapacitySnapshot {
            id,
            authority: authority.identity(),
            holder: holder.id(),
            tier,
            role,
            bytes,
            process_reserved_bytes: request.process_reserve_bytes,
        };
        // Pressure/admission callbacks above run without registration/state
        // locks. Closing a registration may win there; no backing has been
        // acquired yet because this API has not returned its owner.
        let registration = self
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let published = {
            let mut state = self.inner.lock_state();
            let closed = if !state
                .authority_views
                .contains_key(&authority.binding_identity())
            {
                Some("authority")
            } else if !state.holders.contains_key(&holder.id()) {
                Some("holder")
            } else {
                None
            };
            if let Some(registration) = closed {
                Err(AllocationTransactionError::ExternalRegistrationClosed {
                    authority: authority.identity(),
                    holder: holder.id(),
                    registration,
                })
            } else {
                state.external_capacities.insert(id, record);
                Ok(())
            }
        };
        // A rejected publication refunds both local grants after every lock
        // is released, including for reentrant governor settlement callbacks.
        drop(registration);
        published?;
        Ok(Some(ExternalCapacityReservation {
            id,
            bytes,
            _grant: grant,
            _process: process,
            _authority: authority.clone(),
            _holder: holder.clone(),
            manager: self.clone(),
        }))
    }

    pub fn process_used(&self, tier: Tier) -> u64 {
        self.inner.book.quota.used(tier)
    }

    /// Whether two handles refer to the exact same process manager instance.
    pub fn is_same_instance(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn downgrade(&self) -> WeakAllocationRegistry {
        WeakAllocationRegistry {
            inner: Arc::downgrade(&self.inner),
        }
    }

    pub fn select(
        &self,
        mechanism: &RegisteredMemoryMechanism,
    ) -> Result<(), AllocationTransactionError> {
        self.ensure_manager(mechanism.manager, "mechanism")?;
        self.inner
            .registry
            .select(mechanism.record.registered)
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn bind(
        &self,
        device: DeviceKey,
    ) -> Result<ScopedMemoryBinding, AllocationTransactionError> {
        let binding = self
            .inner
            .registry
            .bind(device)
            .map_err(AllocationTransactionError::Binding)?;
        let (authority, context) = {
            let state = self.inner.lock_state();
            (
                state
                    .authority_views
                    .get(&binding.identity().authority())
                    .cloned()
                    .ok_or(AllocationTransactionError::Unregistered("authority"))?,
                state
                    .contexts
                    .get(&binding.identity().provider_context())
                    .cloned()
                    .ok_or(AllocationTransactionError::Unregistered("provider context"))?,
            )
        };
        context.ensure_active()?;
        Ok(ScopedMemoryBinding {
            manager: Arc::clone(&self.inner),
            context,
            authority,
            binding,
        })
    }

    pub fn bind_registered(
        &self,
        mechanism: &RegisteredMemoryMechanism,
    ) -> Result<ScopedMemoryBinding, AllocationTransactionError> {
        self.ensure_manager(mechanism.manager, "mechanism")?;
        mechanism.record.context.ensure_active()?;
        let binding = self
            .inner
            .registry
            .bind_registered(mechanism.record.registered)
            .map_err(AllocationTransactionError::Binding)?;
        Ok(ScopedMemoryBinding {
            manager: Arc::clone(&self.inner),
            context: Arc::clone(&mechanism.record.context),
            authority: Arc::clone(&mechanism.record.authority),
            binding,
        })
    }

    pub fn mechanism_snapshot(
        &self,
        mechanism: &RegisteredMemoryMechanism,
    ) -> Result<MechanismSnapshot, AllocationTransactionError> {
        self.ensure_manager(mechanism.manager, "mechanism")?;
        self.inner
            .registry
            .snapshot(mechanism.record.registered)
            .map_err(AllocationTransactionError::Binding)
    }

    /// Registry ownership and cumulative device loss / unproven completion
    /// counts. Never requests a worker command or enumerates live charges.
    pub fn release_health(&self) -> Result<ReleaseHealth, BindingError> {
        let mechanisms = self.inner.registry.snapshots()?;
        let losses = self
            .inner
            .lock_state()
            .device_loss_generation
            .values()
            .copied()
            .fold(0u64, u64::saturating_add);
        let uncertain = self.inner.book.lock().completion_unknown;
        Ok(ReleaseHealth {
            mechanisms,
            device_losses: losses,
            completion_unknown: uncertain,
        })
    }

    pub fn snapshot(&self) -> Result<ProcessMemorySnapshot, AllocationTransactionError> {
        let authorities = {
            let state = self.inner.lock_state();
            state.authorities.values().cloned().collect::<Vec<_>>()
        };
        let mechanism_snapshots = self
            .inner
            .registry
            .snapshots()
            .map_err(AllocationTransactionError::Binding)?;
        let authority_snapshots = authorities
            .iter()
            .map(|authority| {
                let (used, available, oversubscribed) = match authority.governor.as_ref() {
                    Some(governor) => (
                        std::array::from_fn(|index| governor.used(Tier::ALL[index])),
                        std::array::from_fn(|index| governor.available(Tier::ALL[index])),
                        std::array::from_fn(|index| {
                            governor.oversubscribed_bytes(Tier::ALL[index])
                        }),
                    ),
                    None => ([0; 3], [0; 3], [0; 3]),
                };
                AuthorityMemorySnapshot {
                    authority: authority.id,
                    label: Arc::clone(&authority.label),
                    memory_authority: authority.memory_authority,
                    device: authority.registered.device(),
                    governed: authority.governor.is_some(),
                    used,
                    available,
                    oversubscribed,
                }
            })
            .collect::<Vec<_>>();
        let allocations = self.inner.book.snapshots();
        let mut external_capacities = self
            .inner
            .lock_state()
            .external_capacities
            .values()
            .cloned()
            .collect::<Vec<_>>();
        external_capacities.sort_by_key(|record| record.id);
        let mut physical = HashMap::<SharedPhysicalIdentity, u64>::new();
        let mut attributed_allocation_charged_bytes = 0_u64;
        let mut process_reserved_bytes = external_capacities.iter().fold(0_u64, |total, record| {
            total.saturating_add(record.process_reserved_bytes)
        });
        let mut mapped_bytes = 0_u64;
        let mut unattributed_bytes = 0_u64;
        let mut unknown_physical_allocations = 0_usize;
        for allocation in &allocations {
            attributed_allocation_charged_bytes =
                attributed_allocation_charged_bytes.saturating_add(allocation.charged_bytes);
            process_reserved_bytes =
                process_reserved_bytes.saturating_add(allocation.process_reserved_bytes);
            mapped_bytes = mapped_bytes.saturating_add(allocation.mapped_bytes.unwrap_or(0));
            unattributed_bytes = unattributed_bytes.saturating_add(allocation.unattributed_bytes);
            match allocation.physical_bytes {
                Some(bytes) => {
                    physical
                        .entry(allocation.shared_physical)
                        .and_modify(|current| *current = (*current).max(bytes))
                        .or_insert(bytes);
                }
                None => unknown_physical_allocations += 1,
            }
        }
        Ok(ProcessMemorySnapshot {
            process_limits: ProcessMemoryLimits {
                device_bytes: self.process_limit(Tier::Device),
                host_bytes: self.process_limit(Tier::Host),
                disk_bytes: self.process_limit(Tier::Disk),
            },
            process_used: [
                self.process_used(Tier::Device),
                self.process_used(Tier::Host),
                self.process_used(Tier::Disk),
            ],
            external_capacities,
            authority_count: authorities.len(),
            charged_bytes: authority_snapshots.iter().fold(0_u64, |total, authority| {
                total.saturating_add(authority.used.iter().copied().sum::<u64>())
            }),
            authority_snapshots,
            mechanism_snapshots,
            allocations,
            attributed_allocation_charged_bytes,
            process_reserved_bytes,
            known_physical_bytes: physical.values().copied().sum(),
            mapped_bytes,
            unattributed_bytes,
            unknown_physical_allocations,
        })
    }

    fn ensure_manager(
        &self,
        manager: u64,
        kind: &'static str,
    ) -> Result<(), AllocationTransactionError> {
        if manager != self.inner.id {
            return Err(AllocationTransactionError::ForeignHandle(kind));
        }
        Ok(())
    }
}

/// Non-owning manager reference used by provider-context drain callbacks.
#[derive(Clone, Debug)]
pub struct WeakAllocationRegistry {
    inner: Weak<ManagerInner>,
}

impl WeakAllocationRegistry {
    pub fn upgrade(&self) -> Option<AllocationRegistry> {
        self.inner
            .upgrade()
            .map(|inner| AllocationRegistry { inner })
    }
}

#[derive(Clone, Debug)]
pub struct RegisteredMemoryContext {
    manager: u64,
    record: Arc<ContextRecord>,
}

impl RegisteredMemoryContext {
    pub fn identity(&self) -> ProviderContextIdentity {
        self.record.registered.identity()
    }

    pub fn label(&self) -> &str {
        &self.record.label
    }

    /// The device this context's allocations belong to.
    ///
    /// Reads through to the registered record rather than caching, so it
    /// cannot drift from the registration. Callers live outside this crate —
    /// `nxrt-ep-cuda` labels its allocator mechanism with it — and
    /// those callers compile only under a backend feature, so nothing in a
    /// default build references this.
    pub fn device(&self) -> DeviceKey {
        self.record.registered.device()
    }

    /// A pin source that keeps this context from completing teardown.
    ///
    /// Handed to mechanisms that queue deferred releases — notably plugin
    /// allocators behind the nxmem ABI, which cannot depend on this crate.
    /// Each pin is one entry in the same transaction count
    /// [`AllocationRegistry::remove_provider_context`] waits on, so an
    /// outstanding release blocks teardown through the mechanism that already
    /// governs in-tree work rather than a parallel one.
    pub fn pin_source(&self) -> Arc<dyn ProviderContextPinSource> {
        Arc::new(ContextPinSource {
            record: Arc::clone(&self.record),
        })
    }
}

/// Hands out [`ContextPin`]s for one registered provider context.
#[derive(Debug)]
struct ContextPinSource {
    record: Arc<ContextRecord>,
}

impl ProviderContextPinSource for ContextPinSource {
    fn context(&self) -> ProviderContextIdentity {
        self.record.registered.identity()
    }

    fn pin(&self) -> Result<Box<dyn ProviderContextPin>, ProviderContextPinError> {
        match self.record.begin_transaction() {
            Ok(operation) => Ok(Box::new(ContextPin {
                context: self.record.registered.identity(),
                _operation: operation,
            })),
            // `begin_transaction` refuses for two reasons: the context is no
            // longer `Active`, or its counter would overflow. Both are
            // refusals to attach new work, which is what the caller needs to
            // know; neither may be reported as a successful unpinned queue.
            Err(AllocationTransactionError::TerminatedContext(identity)) => {
                Err(ProviderContextPinError::ContextUnavailable(identity))
            }
            Err(_) => Err(ProviderContextPinError::PinCountOverflow(
                self.record.registered.identity(),
            )),
        }
    }
}

/// One outstanding claim on a provider context.
#[derive(Debug)]
struct ContextPin {
    context: ProviderContextIdentity,
    /// Dropping this decrements the context's transaction count and wakes
    /// `wait_quiescent`. It is never read; the pin *is* the guard.
    _operation: MemoryContextOperation,
}

impl ProviderContextPin for ContextPin {
    fn context(&self) -> ProviderContextIdentity {
        self.context
    }
}

#[derive(Clone, Debug)]
pub struct RegisteredMemoryAuthority {
    manager: u64,
    record: Arc<AuthorityRecord>,
}

impl RegisteredMemoryAuthority {
    pub fn identity(&self) -> ProcessAuthorityId {
        self.record.id
    }

    pub fn binding_identity(&self) -> AuthorityIdentity {
        self.record.registered.identity()
    }

    pub fn memory_authority_id(&self) -> Option<crate::MemoryAuthorityId> {
        self.record.memory_authority
    }

    pub fn device(&self) -> DeviceKey {
        self.record.registered.device()
    }

    pub fn label(&self) -> &str {
        &self.record.label
    }

    /// Existing pressure capability of this exact physical authority and tier.
    /// This creates neither a holder nor an accounting domain.
    pub fn pressure_registry(&self) -> Result<Option<crate::PressureRegistry>, MemoryError> {
        let Some(governor) = self.record.governor.as_ref() else {
            return Ok(None);
        };
        let tier = self.device().tier;
        let registry = governor.pressure_registry(tier);
        if let Some(registry) = registry.as_ref() {
            registry.validate(governor.authority_id(tier), tier)?;
        }
        Ok(registry)
    }

    pub fn has_process_delegation(&self, tier: Tier) -> bool {
        self.record
            .process_delegations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(&tier)
    }
}

#[derive(Clone, Debug)]
pub struct RegisteredMemoryMechanism {
    manager: u64,
    record: Arc<MechanismRecord>,
}

impl RegisteredMemoryMechanism {
    pub fn identity(&self) -> MechanismIdentity {
        self.record.registered.identity()
    }

    pub fn device(&self) -> DeviceKey {
        self.record.registered.device()
    }

    pub fn authority(&self) -> ProcessAuthorityId {
        self.record.authority.id
    }

    pub fn label(&self) -> &str {
        &self.record.label
    }
}

#[derive(Clone)]
pub struct RegisteredMemoryHolder {
    manager: u64,
    record: Arc<HolderRecord>,
}

impl fmt::Debug for RegisteredMemoryHolder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RegisteredMemoryHolder")
            .field("id", &self.record.id)
            .field("authority", &self.record.authority)
            .field("label", &self.record.label)
            .finish()
    }
}

impl RegisteredMemoryHolder {
    pub fn id(&self) -> HolderId {
        self.record.id
    }

    pub fn authority(&self) -> ProcessAuthorityId {
        self.record.authority
    }

    pub fn label(&self) -> &str {
        &self.record.label
    }
}

/// Owned, unpublished funding. Dropping before publication refunds both books.
struct ReservedCapacity {
    process: Option<ProcessQuotaLease>,
    authority: Option<MemoryLease>,
}

/// Manager-issued binding pinned to one device/mechanism/context/authority.
#[derive(Clone, Debug)]
pub struct ScopedMemoryBinding {
    /// Dropped first so allocator teardown still observes every pin below.
    binding: MemoryBinding,
    context: Arc<ContextRecord>,
    authority: Arc<AuthorityRecord>,
    manager: Arc<ManagerInner>,
}

/// Cloneable provider-context transaction gate for non-allocation device work.
/// Normal entry/exit shares one atomic lifecycle/count gate with allocation
/// transactions; only closing-context quiescence uses its wait mutex.
#[derive(Clone, Debug)]
pub struct MemoryContextScope {
    context: Arc<ContextRecord>,
}

impl MemoryContextScope {
    pub fn enter(&self) -> Result<MemoryContextOperation, AllocationTransactionError> {
        self.context.begin_transaction()
    }
}

mod allocation;
mod workspace;
impl ScopedMemoryBinding {
    pub fn identity(&self) -> BindingIdentity {
        self.binding.identity()
    }

    pub fn authority(&self) -> ProcessAuthorityId {
        self.authority.id
    }

    pub fn context_scope(&self) -> MemoryContextScope {
        MemoryContextScope {
            context: Arc::clone(&self.context),
        }
    }

    pub fn mechanism_snapshot(&self) -> Result<MechanismSnapshot, AllocationTransactionError> {
        self.binding
            .mechanism_snapshot()
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn has_virtual_backing(&self) -> Result<bool, AllocationTransactionError> {
        self.binding
            .virtual_backing()
            .map(|capability| capability.is_some())
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn has_shared_mapping(&self) -> Result<bool, AllocationTransactionError> {
        self.binding
            .shared_mapping()
            .map(|capability| capability.is_some())
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn new_shared_physical_identity(
        &self,
    ) -> Result<SharedPhysicalIdentity, AllocationTransactionError> {
        Ok(SharedPhysicalIdentity {
            manager: self.manager.id,
            authority: self.authority.id,
            serial: self.manager.next()?,
        })
    }

    pub fn virtual_backing(
        &self,
    ) -> Result<Option<ScopedVirtualBacking>, AllocationTransactionError> {
        self.binding
            .virtual_backing()
            .map(|capability| {
                capability.map(|capability| ScopedVirtualBacking {
                    binding: self.identity(),
                    capability,
                })
            })
            .map_err(AllocationTransactionError::Binding)
    }
}

fn validate_capacity_request(
    manager: &Arc<ManagerInner>,
    authority: &Arc<AuthorityRecord>,
    request: &AllocationRequest,
) -> Result<(), AllocationTransactionError> {
    if request.holder.manager != manager.id {
        return Err(AllocationTransactionError::ForeignHandle("holder"));
    }
    if request.holder.record.authority != authority.id {
        return Err(AllocationTransactionError::HolderAuthorityMismatch {
            holder: request.holder.record.id,
            holder_authority: request.holder.record.authority,
            binding_authority: authority.id,
        });
    }
    if request.alignment == 0 || !request.alignment.is_power_of_two() {
        return Err(AllocationTransactionError::InvalidPublication(
            "allocation alignment must be a non-zero power of two",
        ));
    }
    let delegated_bytes = authority
        .process_delegations
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&request.tier)
        .map(|lease| lease.bytes);
    if let (Some(delegated), Some(governor)) = (delegated_bytes, authority.governor.as_ref()) {
        let used = governor.used(request.tier);
        let oversubscribed = governor.oversubscribed_bytes(request.tier);
        let local_extent = used.checked_add(governor.available(request.tier)).ok_or(
            MemoryError::InvalidRequest {
                tier: request.tier.name(),
                requested: request.authority_reserve_bytes,
                reason: "the local authority extent overflows its byte counter",
            },
        )?;
        if oversubscribed != 0 || local_extent > delegated {
            return Err(AllocationTransactionError::StaleProcessDelegation {
                authority: authority.id,
                tier: request.tier,
                delegated,
                local_extent: local_extent.saturating_add(oversubscribed),
            });
        }
    }
    match request.charge_mode {
        AllocationChargeMode::Managed if authority.governor.is_none() => {
            Err(AllocationTransactionError::MissingGovernor(authority.id))
        }
        AllocationChargeMode::AuthorityManaged if authority.governor.is_none() => {
            Err(AllocationTransactionError::MissingGovernor(authority.id))
        }
        AllocationChargeMode::Managed | AllocationChargeMode::AuthorityManaged
            if request.authority_reserve_bytes != 0
                && manager.book.quota.limit(request.tier) != u64::MAX
                && delegated_bytes.is_none()
                && request.process_reserve_bytes < request.authority_reserve_bytes =>
        {
            Err(AllocationTransactionError::InsufficientProcessCoverage {
                authority: authority.id,
                tier: request.tier,
                required: request.authority_reserve_bytes,
                reserved: request.process_reserve_bytes,
            })
        }
        AllocationChargeMode::Compatibility if request.authority_reserve_bytes != 0 => {
            Err(AllocationTransactionError::InvalidPublication(
                "compatibility transactions cannot claim authority-charged bytes",
            ))
        }
        _ => Ok(()),
    }
}

// One pressure/admission implementation for allocator transactions and
// external payload owners. The latter reserve capacity but never claim an
// allocator or measured resident-page identity.
fn reserve_capacity(
    manager: &Arc<ManagerInner>,
    authority: &Arc<AuthorityRecord>,
    request: &AllocationRequest,
) -> Result<(Option<ProcessQuotaLease>, Option<MemoryLease>), AllocationTransactionError> {
    let authority = manager.authority(authority.id)?;
    let authority_handles_pressure = authority
        .governor
        .as_ref()
        .and_then(|governor| governor.pressure_registry(request.tier))
        .is_some();
    let mut pressured = false;
    loop {
        // A pressure-capable governor owns its physical admission round;
        // do not pre-drive it or repeat it after its bounded refusal.
        let authority_shortfall = if request.charge_mode == AllocationChargeMode::Managed
            && !authority_handles_pressure
        {
            authority.governor.as_ref().map_or(0, |governor| {
                request
                    .authority_reserve_bytes
                    .saturating_sub(governor.available(request.tier))
            })
        } else {
            0
        };
        let process_possible =
            request.process_reserve_bytes <= manager.book.quota.limit(request.tier);
        let process_shortfall = request
            .process_reserve_bytes
            .saturating_sub(manager.book.quota.available(request.tier));
        if !pressured && process_possible && (authority_shortfall != 0 || process_shortfall != 0) {
            manager
                .pressure(
                    authority.id,
                    request.tier,
                    authority_shortfall.max(process_shortfall),
                )
                .map_err(AllocationTransactionError::Memory)?;
            pressured = true;
        }

        let process_lease = if request.process_reserve_bytes == 0 {
            None
        } else {
            match manager.book.quota.reserve(
                request.tier,
                request.process_reserve_bytes,
                request.role,
            ) {
                Ok(lease) => Some(lease),
                Err(error) if !pressured && process_possible && is_capacity_error(&error) => {
                    let shortfall = request
                        .process_reserve_bytes
                        .saturating_sub(manager.book.quota.available(request.tier));
                    manager
                        .pressure(authority.id, request.tier, shortfall)
                        .map_err(AllocationTransactionError::Memory)?;
                    pressured = true;
                    continue;
                }
                Err(error) => return Err(AllocationTransactionError::Memory(error)),
            }
        };

        let authority_lease = match request.charge_mode {
            AllocationChargeMode::Managed => {
                let governor = authority
                    .governor
                    .as_ref()
                    .ok_or(AllocationTransactionError::MissingGovernor(authority.id))?;
                match governor.reserve(
                    request.tier,
                    request.authority_reserve_bytes,
                    request.role,
                    request.holder.record.id,
                ) {
                    Ok(lease) => Some(lease),
                    Err(error)
                        if !pressured
                            && !authority_handles_pressure
                            && is_capacity_error(&error) =>
                    {
                        drop(process_lease);
                        manager
                            .pressure(
                                authority.id,
                                request.tier,
                                request
                                    .authority_reserve_bytes
                                    .saturating_sub(governor.available(request.tier)),
                            )
                            .map_err(AllocationTransactionError::Memory)?;
                        pressured = true;
                        continue;
                    }
                    Err(error) => {
                        drop(process_lease);
                        return Err(AllocationTransactionError::Memory(error));
                    }
                }
            }
            AllocationChargeMode::AuthorityManaged | AllocationChargeMode::Compatibility => None,
        };
        return Ok((process_lease, authority_lease));
    }
}

/// Optional native arenas admit one backend-rounded size. Do not negotiate
/// intermediate byte counts that the backend has not certified as allocatable.
fn try_reserve_external_exact(
    manager: &ManagerInner,
    authority: &AuthorityRecord,
    request: &AllocationRequest,
) -> Result<Option<ReservedCapacity>, AllocationTransactionError> {
    let process = if request.process_reserve_bytes == 0 {
        None
    } else {
        match manager.book.quota.reserve_range(
            request.tier,
            CapacityRange::exact(request.process_reserve_bytes),
            request.role,
        ) {
            Ok(lease) => Some(lease),
            Err(error) if is_capacity_error(&error) => return Ok(None),
            Err(error) => return Err(error.into()),
        }
    };
    let governor = authority
        .governor
        .as_ref()
        .ok_or(AllocationTransactionError::MissingGovernor(authority.id))?;
    let grant = match governor.try_reserve_range(
        request.tier,
        CapacityRange::exact(request.authority_reserve_bytes),
        request.role,
        request.holder.id(),
    ) {
        Ok(Some(grant)) => grant,
        Ok(None) => return Ok(None),
        Err(error) if is_capacity_error(&error) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if grant.bytes() != request.authority_reserve_bytes
        || grant.tier() != request.tier
        || grant.role() != request.role
        || grant.holder() != request.holder.id()
        || grant.authority_id() != Some(governor.authority_id(request.tier))
    {
        return Err(AllocationTransactionError::Step {
            stage: "optional external capacity admission",
            reason: Arc::from(format!(
                "governor returned {} bytes on {:?} for {:?}, holder {:?}, authority {:?}; expected {} bytes on {:?} for {:?}, holder {:?}, authority {:?}; fix its exact non-reclaiming range admission",
                grant.bytes(),
                grant.tier(),
                grant.role(),
                grant.holder(),
                grant.authority_id(),
                request.authority_reserve_bytes,
                request.tier,
                request.role,
                request.holder.id(),
                governor.authority_id(request.tier),
            )),
        });
    }
    Ok(Some(ReservedCapacity {
        process,
        authority: Some(grant),
    }))
}

fn is_capacity_error(error: &MemoryError) -> bool {
    matches!(
        error,
        MemoryError::TierExhausted { .. } | MemoryError::CapacityUnavailable { .. }
    )
}

/// Transaction request. Reservations are maxima; publication records exact axes.
#[derive(Clone, Debug)]
pub struct AllocationRequest {
    pub allocation_bytes: usize,
    pub alignment: usize,
    pub tier: Tier,
    pub role: MemoryRole,
    pub holder: RegisteredMemoryHolder,
    pub charge_mode: AllocationChargeMode,
    pub authority_reserve_bytes: u64,
    pub process_reserve_bytes: u64,
}

impl AllocationRequest {
    pub fn managed(
        allocation_bytes: usize,
        alignment: usize,
        tier: Tier,
        role: MemoryRole,
        holder: RegisteredMemoryHolder,
        reserve_bytes: u64,
    ) -> Self {
        Self {
            allocation_bytes,
            alignment,
            tier,
            role,
            holder,
            charge_mode: AllocationChargeMode::Managed,
            authority_reserve_bytes: reserve_bytes,
            process_reserve_bytes: reserve_bytes,
        }
    }

    pub fn authority_managed(
        allocation_bytes: usize,
        alignment: usize,
        tier: Tier,
        role: MemoryRole,
        holder: RegisteredMemoryHolder,
        reserve_bytes: u64,
    ) -> Self {
        Self {
            allocation_bytes,
            alignment,
            tier,
            role,
            holder,
            charge_mode: AllocationChargeMode::AuthorityManaged,
            authority_reserve_bytes: reserve_bytes,
            // The delegated authority owns the physical charge lifetime (for
            // example a VMM physical-handle pool may outlive one allocation).
            // A transaction-scoped process lease would refund too early when the
            // authority pools those bytes. Callers may opt into a process
            // reservation only when they can prove the lifetimes coincide.
            process_reserve_bytes: 0,
        }
    }

    pub fn compatibility(
        allocation_bytes: usize,
        alignment: usize,
        tier: Tier,
        role: MemoryRole,
        holder: RegisteredMemoryHolder,
    ) -> Self {
        Self {
            allocation_bytes,
            alignment,
            tier,
            role,
            holder,
            charge_mode: AllocationChargeMode::Compatibility,
            authority_reserve_bytes: 0,
            process_reserve_bytes: 0,
        }
    }

    pub fn with_process_reservation(mut self, bytes: u64) -> Self {
        self.process_reserve_bytes = bytes;
        self
    }
}

/// Exact facts published after provider commit/map succeeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationPublication {
    pub charged_bytes: u64,
    pub process_reserved_bytes: u64,
    pub physical_bytes: Option<u64>,
    pub mapped_bytes: Option<u64>,
    pub unattributed_bytes: u64,
    pub shared_physical: Option<SharedPhysicalIdentity>,
}

impl AllocationPublication {
    pub const fn exclusive(charged_bytes: u64, physical_bytes: u64, mapped_bytes: u64) -> Self {
        Self {
            charged_bytes,
            process_reserved_bytes: charged_bytes,
            physical_bytes: Some(physical_bytes),
            mapped_bytes: Some(mapped_bytes),
            unattributed_bytes: 0,
            shared_physical: None,
        }
    }

    pub const fn compatibility(physical_bytes: u64, mapped_bytes: u64) -> Self {
        Self {
            charged_bytes: 0,
            process_reserved_bytes: 0,
            physical_bytes: Some(physical_bytes),
            mapped_bytes: Some(mapped_bytes),
            unattributed_bytes: physical_bytes,
            shared_physical: None,
        }
    }

    pub const fn with_shared_physical(mut self, shared: SharedPhysicalIdentity) -> Self {
        self.shared_physical = Some(shared);
        self
    }
}

/// Error returned by an allocator/provider transaction callback.
#[derive(Debug)]
pub struct AllocationStepError {
    reason: Arc<str>,
    retain_reservations: bool,
    memory_cause: Option<MemoryError>,
}

impl AllocationStepError {
    pub fn new(reason: impl Into<Arc<str>>) -> Self {
        Self {
            reason: reason.into(),
            retain_reservations: false,
            memory_cause: None,
        }
    }

    /// Report physical ownership whose completion or release is unproven.
    ///
    /// During allocation, no owner may have been published, so the manager pins
    /// provisional reservations and the mechanism. During commit, the known
    /// owner is quarantined without invoking physical release. Neither path
    /// manufactures a refund for bytes the provider may still use.
    pub fn retained(reason: impl Into<Arc<str>>) -> Self {
        Self {
            reason: reason.into(),
            retain_reservations: true,
            memory_cause: None,
        }
    }
}

impl fmt::Display for AllocationStepError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.reason)
    }
}

impl std::error::Error for AllocationStepError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.memory_cause.as_ref().map(|cause| cause as _)
    }
}

impl From<BindingError> for AllocationStepError {
    fn from(error: BindingError) -> Self {
        match error {
            BindingError::Memory(error) => error.into(),
            other => Self::new(other.to_string()),
        }
    }
}

impl From<MemoryError> for AllocationStepError {
    fn from(error: MemoryError) -> Self {
        Self {
            reason: Arc::from(error.to_string()),
            retain_reservations: matches!(error, MemoryError::AllocationOwnershipRetained { .. }),
            memory_cause: Some(error),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AllocationTransactionError {
    #[error("process memory manager identity space is exhausted")]
    IdentityExhausted,
    #[error("the {0} belongs to another process memory manager")]
    ForeignHandle(&'static str),
    #[error("the {0} is not registered with this process memory manager")]
    Unregistered(&'static str),
    #[error("provider context {0:?} is terminal and accepts no new memory transaction")]
    TerminatedContext(ProviderContextIdentity),
    #[error("provider context {context:?} is {lifecycle}, not device-lost")]
    ContextNotLost {
        context: ProviderContextIdentity,
        lifecycle: &'static str,
    },
    #[error(
        "device {device:?} was lost while provider registration expected generation \
         {expected_generation} (current {actual_generation})"
    )]
    DeviceRegistrationLost {
        device: DeviceKey,
        expected_generation: u64,
        actual_generation: u64,
    },
    #[error("{0} still owns a manager-published allocation")]
    HolderInUse(HolderId),
    #[error(
        "cannot publish external capacity for authority {authority:?}, holder {holder}: {registration} registration closed during admission; keep registrations live through payload acquisition or register again and retry"
    )]
    ExternalRegistrationClosed {
        authority: ProcessAuthorityId,
        holder: HolderId,
        registration: &'static str,
    },
    #[error("authority is registered for {actual:?}, not {expected:?}")]
    AuthorityDeviceMismatch {
        expected: DeviceKey,
        actual: DeviceKey,
    },
    #[error(
        "{holder} belongs to authority {holder_authority:?}, but the binding uses \
         {binding_authority:?}"
    )]
    HolderAuthorityMismatch {
        holder: HolderId,
        holder_authority: ProcessAuthorityId,
        binding_authority: ProcessAuthorityId,
    },
    #[error("binding serves {expected:?}, but the transaction requested {actual:?}")]
    TierMismatch { expected: Tier, actual: Tier },
    #[error("authority {0:?} has no governor; use compatibility accounting")]
    MissingGovernor(ProcessAuthorityId),
    #[error(
        "allocation for {authority:?} on {tier:?} reserves {reserved} process bytes for \
         {required} authority bytes without a fixed authority delegation"
    )]
    InsufficientProcessCoverage {
        authority: ProcessAuthorityId,
        tier: Tier,
        required: u64,
        reserved: u64,
    },
    #[error(
        "allocation for {authority:?} on {tier:?} publishes {charged} charged bytes but only \
         {process_reserved} process bytes without a fixed authority delegation"
    )]
    InsufficientProcessPublication {
        authority: ProcessAuthorityId,
        tier: Tier,
        charged: u64,
        process_reserved: u64,
    },
    #[error(
        "cannot delegate {delegated} bytes of {tier:?} process quota to {authority:?}: its local \
         capacity is {local_capacity} bytes"
    )]
    DelegationTooSmall {
        authority: ProcessAuthorityId,
        tier: Tier,
        delegated: u64,
        local_capacity: u64,
    },
    #[error("{authority:?} already has a process-quota delegation for {tier:?}")]
    DelegationAlreadyExists {
        authority: ProcessAuthorityId,
        tier: Tier,
    },
    #[error(
        "authority {authority:?} on {tier:?} has local extent {local_extent} bytes beyond its \
         {delegated}-byte process delegation; resize the delegation before granting more memory"
    )]
    StaleProcessDelegation {
        authority: ProcessAuthorityId,
        tier: Tier,
        delegated: u64,
        local_extent: u64,
    },
    #[error("invalid allocation publication: {0}")]
    InvalidPublication(&'static str),
    #[error("{stage} failed before publication: {reason}")]
    Step {
        stage: &'static str,
        reason: Arc<str>,
    },
    #[error(
        "{stage} failed before an allocation identity could be published ({reason}); provisional \
         reservations remain charged because the provider retained physical ownership"
    )]
    UnidentifiedOwnershipRetained {
        stage: &'static str,
        reason: Arc<str>,
    },
    #[error(
        "{stage} failed ({reason}); rollback retained ownership in state {}",
        outcome.state()
    )]
    RollbackQuarantined {
        stage: &'static str,
        reason: Arc<str>,
        outcome: AllocationReleaseOutcome,
    },
    #[error("{stage} failed ({reason}); rollback could not be prepared: {rollback}")]
    RollbackPreparation {
        stage: &'static str,
        reason: Arc<str>,
        rollback: Arc<str>,
    },
    #[error(transparent)]
    Binding(#[from] BindingError),
    #[error("backing allocation failed: {source}")]
    AllocationMemory {
        #[source]
        source: MemoryError,
    },
    #[error("memory capacity admission failed: {0}")]
    Memory(#[from] MemoryError),
}

/// Restricted allocation surface supplied only inside a manager transaction.
pub struct ScopedAllocationContext<'a> {
    binding: &'a MemoryBinding,
    bytes: usize,
    align: usize,
}

impl ScopedAllocationContext<'_> {
    pub fn allocate_owning(&self) -> Result<OwningAllocation, AllocationStepError> {
        self.binding
            .allocate_owning(self.bytes, self.align)
            .map_err(Into::into)
    }

    pub fn allocate_committed(
        &self,
        committed_ranges: &[std::ops::Range<usize>],
    ) -> Result<OwningAllocation, AllocationStepError> {
        let capability = self
            .binding
            .virtual_backing()?
            .ok_or_else(|| AllocationStepError::new("selected mechanism has no virtual backing"))?;
        capability
            .allocate_committed(self.bytes, self.align, committed_ranges)
            .map(OwningAllocation::new)
            .map_err(Into::into)
    }

    /// Adopt a provider-specific allocation from this binding's own mechanism.
    ///
    /// # Safety
    ///
    /// The same requirements as [`MemoryBinding::adopt_allocation`] apply.
    pub unsafe fn adopt_allocation(
        &self,
        ptr: NonNull<u8>,
    ) -> Result<OwningAllocation, AllocationStepError> {
        // SAFETY: delegated to this method's contract.
        unsafe {
            self.binding
                .adopt_allocation(ptr, self.bytes, self.align)
                .map_err(Into::into)
        }
    }
}

/// Non-allocating virtual-backing operations scoped to one binding.
#[derive(Clone, Debug)]
pub struct ScopedVirtualBacking {
    binding: BindingIdentity,
    capability: BoundVirtualBacking,
}

impl ScopedVirtualBacking {
    fn validate_owner(&self, owner: &OwningAllocation) -> Result<(), AllocationTransactionError> {
        if owner.identity().binding() != self.binding {
            return Err(AllocationTransactionError::InvalidPublication(
                "allocation belongs to another scoped binding",
            ));
        }
        Ok(())
    }

    pub fn commit_allocation_range(
        &self,
        owner: &OwningAllocation,
        offset: usize,
        bytes: usize,
    ) -> Result<(), AllocationTransactionError> {
        self.validate_owner(owner)?;
        self.capability
            .commit_allocation_range(owner.bound(), offset, bytes)
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn commit_allocation_ranges(
        &self,
        ranges: &[(&OwningAllocation, usize, usize)],
    ) -> Result<(), AllocationTransactionError> {
        for (owner, _, _) in ranges {
            self.validate_owner(owner)?;
        }
        let raw = ranges
            .iter()
            .map(|(owner, offset, bytes)| (owner.bound(), *offset, *bytes))
            .collect::<Vec<_>>();
        self.capability
            .commit_allocation_ranges(&raw)
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn mapped_bytes_for_allocation(
        &self,
        bytes: usize,
        align: usize,
    ) -> Result<u64, AllocationTransactionError> {
        self.capability
            .mapped_bytes_for_allocation(bytes, align)
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn allocation_committed_bytes(
        &self,
        owner: &OwningAllocation,
    ) -> Result<usize, AllocationTransactionError> {
        self.validate_owner(owner)?;
        self.capability
            .allocation_committed_bytes(owner.bound())
            .map_err(AllocationTransactionError::Binding)
    }

    pub fn decommit_allocation_range(
        &self,
        owner: &OwningAllocation,
        offset: usize,
        bytes: usize,
    ) -> Result<u64, AllocationTransactionError> {
        self.validate_owner(owner)?;
        self.capability
            .decommit_allocation_range(owner.bound(), offset, bytes)
            .map_err(AllocationTransactionError::Binding)
    }
}

/// Allocation state reported by process snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManagedAllocationState {
    Provisional,
    Live,
    Queued,
    Settling,
    Quarantined,
    DeviceLost,
    Released,
    ContextTerminated,
}

#[derive(Debug)]
struct ChargeState {
    identity: AllocationIdentity,
    authority: ProcessAuthorityId,
    authority_label: Arc<str>,
    memory_authority: Option<crate::MemoryAuthorityId>,
    holder_label: Arc<str>,
    tier: Tier,
    mode: AllocationChargeMode,
    state: ManagedAllocationState,
    process_lease: Option<ProcessQuotaLease>,
    authority_lease: Option<MemoryLease>,
    charged_bytes: u64,
    process_reserved_bytes: u64,
    physical_bytes: Option<u64>,
    mapped_bytes: Option<u64>,
    unattributed_bytes: u64,
    shared_physical: SharedPhysicalIdentity,
}

#[derive(Debug)]
struct ChargeCell {
    // Admission fixes ownership attribution for the allocation's full lifetime.
    // Settlement changes quantities/state, never the holder or resource role.
    holder: HolderId,
    role: MemoryRole,
    state: Mutex<ChargeState>,
    wake: Condvar,
    settlement_tokens: AtomicUsize,
    terminal: AtomicBool,
}

mod settlement;
pub use settlement::*;

/// Owning allocation plus its exact-once accounting settlement.
#[derive(Debug)]
pub struct ManagedAllocation {
    owner: Option<OwningAllocation>,
    settlement: AllocationSettlementToken,
}

/// Result of waiting for one allocation's structured release settlement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocationSettlementStatus {
    Pending,
    Released,
    Retained(ManagedAllocationState),
}

/// Cloneable, allocation-specific settlement waiter.
#[derive(Clone, Debug)]
pub struct AllocationSettlementWait {
    charge: Arc<ChargeCell>,
}

impl AllocationSettlementWait {
    pub fn identity(&self) -> AllocationIdentity {
        self.charge.snapshot().identity
    }

    /// Current authority charge, for a cold pressure round to record before
    /// retiring this owner. Only Released status proves that charge was refunded.
    pub fn charged_bytes(&self) -> u64 {
        self.charge.snapshot().charged_bytes
    }

    pub fn status(&self) -> AllocationSettlementStatus {
        ChargeCell::settlement_status(self.charge.snapshot().state)
    }

    pub fn wait(&self, timeout: std::time::Duration) -> AllocationSettlementStatus {
        self.charge.wait_for_settlement(timeout)
    }
}

impl ManagedAllocation {
    fn owner(&self) -> &OwningAllocation {
        self.owner
            .as_ref()
            .expect("managed allocation owns its allocation until consumed")
    }

    pub(crate) fn holder_and_role(&self) -> (HolderId, MemoryRole) {
        (self.settlement.charge.holder, self.settlement.charge.role)
    }

    pub fn identity(&self) -> AllocationIdentity {
        self.owner().identity()
    }

    pub fn as_ptr(&self) -> NonNull<u8> {
        self.owner().as_ptr()
    }

    pub fn len(&self) -> usize {
        self.owner().len()
    }

    pub fn is_empty(&self) -> bool {
        self.owner().is_empty()
    }

    pub fn alignment(&self) -> usize {
        self.owner().alignment()
    }

    pub fn owner_ref(&self) -> &OwningAllocation {
        self.owner()
    }

    /// Allocation-specific settlement observation for replacement admission.
    pub fn settlement_wait(&self) -> AllocationSettlementWait {
        AllocationSettlementWait {
            charge: Arc::clone(&self.settlement.charge),
        }
    }

    pub fn view(
        &self,
        offset: usize,
        bytes: usize,
    ) -> Result<nxrt_memory_api::OwnedView, BindingError> {
        self.owner().view(offset, bytes)
    }

    pub fn prepare_release(mut self) -> Result<ManagedPreparedRelease, ManagedReleaseError> {
        let owner = self
            .owner
            .take()
            .expect("managed allocation owns its allocation until consumed");
        match owner.prepare_release() {
            Ok(request) => {
                self.settlement.mark_queued();
                Ok(ManagedPreparedRelease {
                    request: Some(request),
                    settlement: Some(self.settlement.clone()),
                })
            }
            Err(error) => {
                let (error, owner) = error.into_parts();
                self.owner = Some(owner);
                Err(ManagedReleaseError {
                    error,
                    allocation: Box::new(self),
                })
            }
        }
    }

    pub fn release_now(self) -> Result<AllocationReleaseOutcome, ManagedReleaseError> {
        let prepared = self.prepare_release()?;
        Ok(prepared.execute())
    }
}

impl Drop for ManagedAllocation {
    fn drop(&mut self) {
        let Some(owner) = self.owner.take() else {
            return;
        };
        let bytes = owner.len() as u64;
        let address = owner.as_ptr().as_ptr() as usize;
        let align = owner.alignment();
        match owner.prepare_release() {
            Ok(request) => {
                let outcome = request.quarantine(QuarantineReason::OwnerDropped);
                self.settlement.settle_verified(&outcome);
            }
            Err(error) => {
                let (binding_error, owner) = error.into_parts();
                let state = if matches!(binding_error, BindingError::DeviceLost { .. }) {
                    AllocationReleaseState::DeviceLost
                } else {
                    AllocationReleaseState::Quarantined
                };
                let outcome = AllocationReleaseOutcome::quarantined(
                    ReleaseAccounting::new(bytes, 0),
                    ResidualOwnership {
                        state,
                        reason: if state == AllocationReleaseState::DeviceLost {
                            QuarantineReason::DeviceLost
                        } else {
                            QuarantineReason::OwnerDropped
                        },
                        retained_bytes: bytes,
                        address,
                        align,
                    },
                );
                self.settlement.settle_verified(&outcome);
                drop(owner);
            }
        }
    }
}

/// Prepared Phase-4 release paired with the manager settlement token.
#[derive(Debug)]
pub struct ManagedPreparedRelease {
    request: Option<PreparedAllocationRelease>,
    settlement: Option<AllocationSettlementToken>,
}

impl ManagedPreparedRelease {
    pub fn identity(&self) -> AllocationIdentity {
        self.request
            .as_ref()
            .expect("prepared managed release owns its request")
            .identity()
    }

    pub fn execute(mut self) -> AllocationReleaseOutcome {
        let request = self
            .request
            .take()
            .expect("prepared managed release owns its request");
        let outcome = request.execute();
        if let Some(settlement) = self.settlement.take() {
            settlement.settle_verified(&outcome);
        }
        outcome
    }

    pub fn quarantine(mut self, reason: QuarantineReason) -> AllocationReleaseOutcome {
        let request = self
            .request
            .take()
            .expect("prepared managed release owns its request");
        let outcome = request.quarantine(reason);
        if let Some(settlement) = self.settlement.take() {
            settlement.settle_verified(&outcome);
        }
        outcome
    }

    /// Split this pair for a provider-owned deferred queue.
    ///
    /// # Safety
    ///
    /// The caller must keep the pair associated through every terminal path and
    /// settle only from the returned request's exact structured outcome.
    #[doc(hidden)]
    pub unsafe fn into_parts(mut self) -> (PreparedAllocationRelease, AllocationSettlementToken) {
        (
            self.request
                .take()
                .expect("prepared managed release owns its request"),
            self.settlement
                .take()
                .expect("prepared managed release owns its settlement token"),
        )
    }
}

impl Drop for ManagedPreparedRelease {
    fn drop(&mut self) {
        let (Some(request), Some(settlement)) = (self.request.take(), self.settlement.take())
        else {
            return;
        };
        let outcome = request.quarantine(QuarantineReason::AbandonedRequest);
        settlement.settle_verified(&outcome);
    }
}

#[derive(Debug)]
pub struct ManagedReleaseError {
    error: BindingError,
    allocation: Box<ManagedAllocation>,
}

impl ManagedReleaseError {
    pub fn error(&self) -> &BindingError {
        &self.error
    }

    pub fn allocation(&self) -> &ManagedAllocation {
        &self.allocation
    }

    pub fn into_parts(self) -> (BindingError, ManagedAllocation) {
        (self.error, *self.allocation)
    }
}

impl fmt::Display for ManagedReleaseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.error, formatter)
    }
}

impl std::error::Error for ManagedReleaseError {}

/// Per-allocation observability. Accounting axes are intentionally independent.
#[derive(Clone, Debug)]
pub struct ManagedAllocationSnapshot {
    pub identity: AllocationIdentity,
    pub binding: BindingIdentity,
    pub authority: ProcessAuthorityId,
    pub authority_label: Arc<str>,
    pub memory_authority: Option<crate::MemoryAuthorityId>,
    pub holder: HolderId,
    pub holder_label: Arc<str>,
    pub tier: Tier,
    pub role: MemoryRole,
    pub charge_mode: AllocationChargeMode,
    pub state: ManagedAllocationState,
    pub charged_bytes: u64,
    pub process_reserved_bytes: u64,
    pub physical_bytes: Option<u64>,
    pub mapped_bytes: Option<u64>,
    pub unattributed_bytes: u64,
    pub shared_physical: SharedPhysicalIdentity,
}

/// Canonical authority accounting, independent of allocation residency.
#[derive(Clone, Debug)]
pub struct AuthorityMemorySnapshot {
    pub authority: ProcessAuthorityId,
    pub label: Arc<str>,
    pub memory_authority: Option<crate::MemoryAuthorityId>,
    pub device: DeviceKey,
    pub governed: bool,
    /// Device, host, disk charged bytes.
    pub used: [u64; 3],
    /// Device, host, disk locally grantable bytes.
    pub available: [u64; 3],
    /// Device, host, disk usage above the local ceiling.
    pub oversubscribed: [u64; 3],
}

/// A conservative allowance for backing acquired outside registered allocators.
#[derive(Clone, Debug)]
pub struct ExternalCapacitySnapshot {
    pub process_reserved_bytes: u64,
    pub id: u64,
    pub authority: ProcessAuthorityId,
    pub holder: HolderId,
    pub tier: Tier,
    pub role: MemoryRole,
    pub bytes: u64,
}
/// Owns both actual authority and process-policy reservations until payload drop.
pub struct ExternalCapacityReservation {
    id: u64,
    bytes: u64,
    _grant: Option<MemoryLease>,
    _process: Option<ProcessQuotaLease>,
    _authority: RegisteredMemoryAuthority,
    _holder: RegisteredMemoryHolder,
    // Last: registrations remain live while every reservation settles.
    manager: AllocationRegistry,
}
impl ExternalCapacityReservation {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Transfer a pre-admitted share without claiming or refunding Host or
    /// process capacity. Each returned owner settles only its own remaining
    /// bytes. A rejected split leaves the original owner and both ledgers intact.
    pub fn split_off(&mut self, bytes: u64) -> Result<Self, AllocationTransactionError> {
        let invalid = |reason: String| AllocationTransactionError::Step {
            stage: "split existing external capacity",
            reason: Arc::from(reason),
        };
        if bytes > self.bytes {
            return Err(invalid(format!(
                "requested {bytes} bytes from an owner of {} bytes; split no more than the remaining reservation",
                self.bytes
            )));
        }
        if self
            ._grant
            .as_ref()
            .is_some_and(|lease| lease.bytes() < bytes)
            || self
                ._process
                .as_ref()
                .is_some_and(|lease| lease.bytes < bytes)
        {
            return Err(invalid(
                "the retained authority/process grant is smaller than the requested share; keep the original reservation and repair its funding invariant".into(),
            ));
        }
        let manager = self.manager.clone();
        let id = manager.inner.next()?;
        let registration = manager
            .inner
            .registration_gate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut state = manager.inner.lock_state();
        let closed = if !state
            .authority_views
            .contains_key(&self._authority.binding_identity())
        {
            Some("authority")
        } else if !state.holders.contains_key(&self._holder.id()) {
            Some("holder")
        } else {
            None
        };
        if let Some(registration) = closed {
            return Err(AllocationTransactionError::ExternalRegistrationClosed {
                authority: self._authority.identity(),
                holder: self._holder.id(),
                registration,
            });
        }
        state.external_capacities.try_reserve(1).map_err(|error| invalid(format!(
            "cannot reserve one reservation record: {error}; release bookkeeping capacity and retry without discarding the original owner"
        )))?;
        let mut record = state.external_capacities.get(&self.id).cloned().ok_or_else(|| invalid(
            "the original reservation record is missing; keep its owner alive and report the inconsistent manager state".into()
        ))?;
        let process_bytes = self._process.as_ref().map_or(0, |_| bytes);
        if record.bytes != self.bytes || record.process_reserved_bytes < process_bytes {
            return Err(invalid(
                "the original record disagrees with its capacity owner; keep the owner and report the inconsistent ledger".into(),
            ));
        }
        // MemoryLease::split_off only transfers credit; it never invokes an
        // admission/refund callback. All fallible checks precede either split.
        let grant = self
            ._grant
            .as_mut()
            .map(|lease| lease.split_off(bytes))
            .transpose()?;
        let process = self._process.as_mut().map(|lease| {
            lease.bytes -= bytes;
            ProcessQuotaLease {
                quota: Arc::clone(&lease.quota),
                tier: lease.tier,
                bytes,
            }
        });
        self.bytes -= bytes;
        let original = state
            .external_capacities
            .get_mut(&self.id)
            .expect("the exclusively borrowed reservation remains registered while splitting");
        original.bytes = self.bytes;
        original.process_reserved_bytes -= process_bytes;
        record.id = id;
        record.bytes = bytes;
        record.process_reserved_bytes = process_bytes;
        state.external_capacities.insert(id, record);
        drop(state);
        drop(registration);
        Ok(Self {
            id,
            bytes,
            _grant: grant,
            _process: process,
            _authority: self._authority.clone(),
            _holder: self._holder.clone(),
            manager,
        })
    }

    /// Return unused capacity after the corresponding backing has been freed,
    /// retaining the rest of this already-admitted owner without a new claim.
    /// Returns the amount actually returned, capped at this owner's capacity.
    /// This does not resize backing; callers must retain enough allowance for
    /// every allocation that still relies on this reservation.
    pub fn shrink(&mut self, bytes: u64) -> u64 {
        let returned = bytes.min(self.bytes);
        if returned == 0 {
            return 0;
        }
        let process_refund = self
            ._process
            .as_ref()
            .map_or(0, |lease| returned.min(lease.bytes));
        self.bytes -= returned;
        {
            let mut state = self.manager.inner.lock_state();
            let record = state
                .external_capacities
                .get_mut(&self.id)
                .expect("live external capacity owner remains registered until its drop");
            record.bytes = self.bytes;
            record.process_reserved_bytes -= process_refund;
        }
        // A delegated authority has no local process lease to refund: its
        // parent's process allowance remains owned by the delegation. Keep
        // even a zero-byte external record until Drop pins registrations.
        // Governor settlement can reenter the manager; release every manager
        // state/registration lock before either quota or authority callback.
        if let Some(lease) = self._process.as_mut() {
            lease.shrink(process_refund);
        }
        if let Some(lease) = self._grant.as_mut() {
            lease.shrink(returned);
        }
        returned
    }
}
impl fmt::Debug for ExternalCapacityReservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalCapacityReservation")
            .field("id", &self.id)
            .field("bytes", &self.bytes)
            .finish()
    }
}
impl Drop for ExternalCapacityReservation {
    fn drop(&mut self) {
        self.manager
            .inner
            .lock_state()
            .external_capacities
            .remove(&self.id);
    }
}

/// Low-cost release telemetry. The counters are cumulative for this manager.
#[derive(Debug)]
pub struct ReleaseHealth {
    pub mechanisms: Vec<MechanismSnapshot>,
    pub device_losses: u64,
    pub completion_unknown: u64,
}

/// Process snapshot. `charged`, `physical`, and `mapped` are separate axes.
#[derive(Clone, Debug)]
pub struct ProcessMemorySnapshot {
    pub process_limits: ProcessMemoryLimits,
    /// Device, host, disk process reservations.
    pub process_used: [u64; 3],
    pub authority_count: usize,
    pub authority_snapshots: Vec<AuthorityMemorySnapshot>,
    pub mechanism_snapshots: Vec<MechanismSnapshot>,
    pub allocations: Vec<ManagedAllocationSnapshot>,
    /// Capacity allowances held by externally owned payloads, not physical RSS.
    pub external_capacities: Vec<ExternalCapacitySnapshot>,
    /// Sum of canonical authority usage; never inferred from residency.
    pub charged_bytes: u64,
    /// Charges attributable to currently manager-published allocations. This can
    /// be lower than `charged_bytes` when an authority owns retained pools.
    pub attributed_allocation_charged_bytes: u64,
    pub process_reserved_bytes: u64,
    pub known_physical_bytes: u64,
    pub mapped_bytes: u64,
    pub unattributed_bytes: u64,
    pub unknown_physical_allocations: usize,
}

#[cfg(test)]
mod retained_error_tests {
    use super::*;
    #[test]
    fn retained_backing_errors_keep_reservations_through_binding_error_conversion() {
        let retained = MemoryError::AllocationOwnershipRetained {
            tier: Tier::Device.name(),
            requested: 64,
            reason: "unpublished backing rollback did not prove release".into(),
            outcome: Box::new(AllocationReleaseOutcome::completion_unknown(0, 64, 16)),
        };
        let step = AllocationStepError::from(BindingError::Memory(retained));
        assert!(step.retain_reservations);
        assert!(matches!(
            step.memory_cause,
            Some(MemoryError::AllocationOwnershipRetained { .. })
        ));
        let refused = AllocationStepError::from(MemoryError::BackingAllocationRefused {
            tier: Tier::Device.name(),
            requested: 64,
            reason: "no ownership was created".into(),
        });
        assert!(!refused.retain_reservations);
    }
}
