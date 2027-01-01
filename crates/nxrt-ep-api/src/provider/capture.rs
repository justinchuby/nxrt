use super::*;

/// Scheduling role within one executor's graph namespace. A role selects
/// the decode or verification geometry. Only a provider-issued installation
/// token identifies a live graph for replay, continuation or retirement.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum DeviceGraphSlot {
    /// The shape-invariant M=1 decode graph (the only slot before MTP).
    #[default]
    Primary,
    /// The fixed-width `M = k+1` speculative verify graph.
    Verify,
}

impl DeviceGraphSlot {
    /// Stable role number used by the provider ABI.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            DeviceGraphSlot::Primary => 0,
            DeviceGraphSlot::Verify => 1,
        }
    }

    /// Reconstruct a slot from its wire/array index (`0` = `Primary`, `1` = `Verify`).
    #[inline]
    pub const fn from_index(index: u32) -> Option<Self> {
        match index {
            0 => Some(DeviceGraphSlot::Primary),
            1 => Some(DeviceGraphSlot::Verify),
            _ => None,
        }
    }
}

/// Immutable identity of one executor's device-graph namespace.
///
/// A provider may be shared by several sessions. The owner prevents one
/// executor's `Primary` or `Verify` graph from naming another executor's slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceGraphOwner(u64);

impl DeviceGraphOwner {
    /// Mint a process-unique owner identity. Identities are never reused.
    pub fn new() -> Self {
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT_OWNER
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .unwrap_or_else(|_| {
                panic!(
                    "device validation owner identity space exhausted; refusing to wrap and \
                     create an ABA collision"
                )
            });
        Self(owner)
    }

    /// Stable process-local numeric identity.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Reconstruct a non-zero owner identity across FFI.
    pub const fn from_raw(raw: u64) -> Option<Self> {
        if raw == 0 { None } else { Some(Self(raw)) }
    }
}

impl Default for DeviceGraphOwner {
    fn default() -> Self {
        Self::new()
    }
}

/// Immutable identity of one executor's deferred-validation namespace.
///
/// A provider may be shared by several sessions. Only the executor that opened
/// a validation generation, or an output binding carrying its exact token, may
/// consume that generation's result.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceValidationOwner(u64);

impl DeviceValidationOwner {
    /// Mint a process-unique owner identity. Identities are never reused.
    pub fn new() -> Self {
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT_OWNER
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .unwrap_or_else(|_| {
                panic!(
                    "device validation owner identity space exhausted; refusing to wrap and \
                     create an ABA collision"
                )
            });
        Self(owner)
    }

    /// Stable process-local numeric identity.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for DeviceValidationOwner {
    fn default() -> Self {
        Self::new()
    }
}

/// Setup-time proof that one deferred-validation owner is registered with an EP.
///
/// The provider-specific state is allocated only here. Submission paths borrow
/// this proof, so they neither look up an owner in a map nor clone a reference-
/// counted handle.
pub struct DeviceValidationRegistration {
    pub(super) owner: DeviceValidationOwner,
    pub(super) state: Box<dyn Any + Send + Sync>,
}

/// Opaque lease proving provider-owned executor artifacts are safe to use.
///
/// Providers with mutable reservation-backed artifacts return a lease that
/// remains live from the final health check through the last kernel or graph
/// launch. This closes the check-then-launch race with boundary-time artifact
/// transitions. Providers without mutable artifact state return `None`.
pub trait ExecutorArtifactUseGuard: Send + Sync {}

/// Provider-owned state retained by the session after it privately validates a
/// `Required` artifact report. The session stores the returned `Arc` in its
/// private executor state and in every baked graph requirement; there is no
/// public constructor, issuer, binder, proof resolver, or finalization path.
pub trait ExecutorArtifactRequirementState: Send + Sync {
    fn acquire_use(&self) -> Result<Box<dyn ExecutorArtifactUseGuard>>;
}

impl DeviceValidationRegistration {
    /// Construct a registration carrying provider-specific state.
    pub fn new<T>(owner: DeviceValidationOwner, state: T) -> Self
    where
        T: Any + Send + Sync,
    {
        Self {
            owner,
            state: Box::new(state),
        }
    }

    /// Registered owner identity.
    pub const fn owner(&self) -> DeviceValidationOwner {
        self.owner
    }

    /// Terminal retirement by the provider that registered this slot.
    /// A failed unregister can leave a live recipient on a device stream.
    /// Keep the exact slot and the provider that owns its code together.
    pub fn retire(self, provider: &Arc<dyn ExecutionProvider>) -> Result<()> {
        self.retire_with(
            provider,
            ExecutionProvider::unregister_device_validation_owner,
        )
    }

    /// For provider-internal registrations owned by a runtime directly.
    /// A successful callback certifies that no outstanding generation still
    /// needs this slot. Call only at final teardown, after any retry policy.
    pub fn retire_with<C: ?Sized + 'static>(
        self,
        context: &Arc<C>,
        unregister: impl FnOnce(&C, &mut Self) -> Result<()>,
    ) -> Result<()> {
        // No caller can retry terminal retirement. Neither the registration
        // destructor nor provider teardown is safe after a failed unregister.
        self.retire_into(context, unregister, std::mem::forget)
    }

    pub(super) fn retire_into<C: ?Sized + 'static>(
        mut self,
        context: &Arc<C>,
        unregister: impl FnOnce(&C, &mut Self) -> Result<()>,
        quarantine: impl FnOnce((Self, Arc<C>)),
    ) -> Result<()> {
        let owner = self.owner.get();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            unregister(context, &mut self)
        }));
        let source = match outcome {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(error)) => error,
            Err(payload) => {
                let reason = if let Some(text) = payload.downcast_ref::<String>() {
                    text.as_str()
                } else if let Some(text) = payload.downcast_ref::<&str>() {
                    *text
                } else {
                    // An unknown payload can itself panic on drop.
                    let _poisoned_payload = std::mem::ManuallyDrop::new(payload);
                    "non-string panic payload"
                };
                EpError::KernelFailed(format!("provider panicked during unregister: {reason}"))
            }
        };
        quarantine((self, Arc::clone(context)));
        Err(EpError::Backend {
            operation: "unregister device validation owner",
            source: Box::new(ValidationRetirementError { owner, source }),
        })
    }

    /// Borrow provider-specific registration state.
    #[doc(hidden)]
    pub fn state<T: Any>(&self) -> Option<&T> {
        self.state.downcast_ref()
    }

    /// Mutably borrow provider-specific registration state during teardown.
    #[doc(hidden)]
    pub fn state_mut<T: Any>(&mut self) -> Option<&mut T> {
        self.state.downcast_mut()
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "validation owner {owner} and its provider context are quarantined until process exit, restart the provider process before retrying: {source}"
)]
pub(super) struct ValidationRetirementError {
    pub(super) owner: u64,
    #[source]
    pub(super) source: EpError,
}

impl std::fmt::Debug for DeviceValidationRegistration {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeviceValidationRegistration")
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}

/// Exact identity of one submitted deferred-validation generation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceValidationToken {
    pub(super) owner: DeviceValidationOwner,
    pub(super) generation: u64,
}

impl DeviceValidationToken {
    /// Construct a provider-issued validation token.
    pub const fn new(owner: DeviceValidationOwner, generation: u64) -> Self {
        Self { owner, generation }
    }

    pub const fn owner(self) -> DeviceValidationOwner {
        self.owner
    }

    pub const fn generation(self) -> u64 {
        self.generation
    }
}

/// Host-only observation of one exact validation generation. Completion proves
/// all workspace users in that submission have finished, including helper-stream
/// dependencies. Nonzero flags are a completed failure, never reusable clean work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceValidationCompletion {
    /// The provider offers no nonblocking completion proof.
    Unavailable,
    Pending,
    Complete {
        flags: u32,
    },
}

/// Exact identity of one installed device-graph generation.
///
/// Recording, sealing and retirement use this identity. After sealing,
/// Native replay and liveness checks use the retained executable.
/// Re-capture mints a new generation even for the same executor and slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DeviceGraphToken {
    pub(super) owner: DeviceGraphOwner,
    pub(super) slot: DeviceGraphSlot,
    pub(super) generation: u64,
}

/// An executable for one sealed device graph installation on its originating
/// provider context. The caller must validate bindings and open any required
/// validation submission before replay. Retirement revokes this executable;
/// it must never replay a replacement installation.
/// A fixed sequence keeps its executable on the recording thread. Only
/// [SharedDeviceGraphExecutable] can travel with a session across threads.
pub trait DeviceGraphExecutable {
    fn is_live(&self) -> bool;
    fn segment_count(&self) -> usize;
    fn replay_segment(&self, index: usize) -> Result<()>;
}

/// A provider that shares a recording across threads must prove both
/// thread-safety bounds. A thread-local stream never needs this conversion.
pub type SharedDeviceGraphExecutable = Arc<dyn DeviceGraphExecutable + Send + Sync>;

impl DeviceGraphToken {
    /// Construct a provider-issued installation token.
    pub const fn new(owner: DeviceGraphOwner, slot: DeviceGraphSlot, generation: u64) -> Self {
        Self {
            owner,
            slot,
            generation,
        }
    }

    pub const fn owner(self) -> DeviceGraphOwner {
        self.owner
    }

    pub const fn slot(self) -> DeviceGraphSlot {
        self.slot
    }

    pub const fn generation(self) -> u64 {
        self.generation
    }
}
