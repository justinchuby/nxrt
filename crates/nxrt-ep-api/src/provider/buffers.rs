use super::*;

/// One-way retirement intent. It requests actual backing release, never proves
/// completion or permits bypassing device fences and structured quarantine.
#[derive(Clone, Copy, Debug, Default)]
pub struct BufferRetirement {
    pub(super) require_backing_release: bool,
}

impl BufferRetirement {
    /// Restore an escaped intent without allowing a stricter owner to become
    /// reusable. Raw ownership adapters must carry this with their owner.
    pub fn restore(self, buffer: &mut DeviceBuffer) {
        buffer.retirement.require_backing_release |= self.require_backing_release;
    }
    pub fn requires_backing_release(self) -> bool {
        self.require_backing_release
    }
}

/// An owning handle to a single device allocation.
///
/// # Ownership & lifetime
///
/// A `DeviceBuffer` is the **sole owner** of the allocation it names. It is
/// produced only by [`ExecutionProvider::allocate`] and released only by
/// [`ExecutionProvider::deallocate`], which consumes it *by value*. The owning
/// EP is both allocator and deallocator: the buffer records the [`DeviceId`]
/// (hence which EP instance) that may free it, so a buffer must never be handed
/// to a different EP. Ownership is unique — no two `DeviceBuffer`s ever alias
/// the same allocation.
///
/// # Owning representations
///
/// * **Raw owning** ([`DeviceBuffer::from_raw_parts`]) — an address plus size
///   and alignment. The EP is trusted to pair it with exactly one free. This is
///   what the CPU EP and adapter/plugin paths use.
/// * **Bound owning** ([`DeviceBuffer::from_owning_allocation`]) — the exact
///   [`OwningAllocation`] that minted the address, carrying its binding identity
///   and allocation generation. Final release goes back through that owner, so
///   a stale handle over a reused address cannot free anything, and a release
///   can never be attributed to the wrong mechanism.
/// * **Managed owning** ([`DeviceBuffer::from_managed_allocation`]) — the boxed
///   process-manager owner, retaining its physical allocation and settlement
///   token together. Reusable workspace loans carry the same box through this
///   handle and recover it with [`DeviceBuffer::into_bound_ownership`].
///
/// A bound buffer is still non-`Clone` and still has no `Drop`: the generation
/// is what makes the release safe, and the owner's own `Drop` quarantines
/// rather than frees.
///
/// # No `Drop`
///
/// `DeviceBuffer` deliberately does **not** implement [`Drop`]. Freeing device
/// memory generally needs the EP's context/stream (a CUDA context, an MLX
/// queue, an allocator arena) that this bare handle does not carry, so a silent
/// drop could not free correctly. Consequences:
/// * Dropping a `DeviceBuffer` without passing it to `deallocate` **leaks** the
///   allocation (a bound buffer instead quarantines it, so the bytes stay
///   accounted for). It can never *double-free*, which is the memory-safety
///   property we prioritize.
/// * The session layer owns the discipline of pairing every `allocate` with
///   exactly one `deallocate`. Higher layers may wrap this handle in an
///   RAII/`Arc` type that calls back into the EP; that policy lives above the
///   EP contract, not here.
///
/// # Access
///
/// The base address is reachable only through [`DeviceBuffer::as_ptr`]
/// (shared) and [`DeviceBuffer::as_mut_ptr`] (unique). Obtaining a pointer is
/// safe; *dereferencing* it is `unsafe` and valid only on host-accessible
/// devices ([`DeviceType::is_host_accessible`]) within the owning EP's context.
///
/// # Thread-safety
///
/// See the `Send`/`Sync` impls below for the exact invariant.
#[derive(Debug)]
pub struct DeviceBuffer {
    pub(super) retirement: BufferRetirement,
    pub(super) device: DeviceId,
    pub(super) size: usize,
    pub(super) align: usize,
    /// Non-null base address of the allocation. For CPU and MLX unified memory
    /// this is a dereferenceable host pointer; for CUDA/ROCm it is an opaque
    /// device address only meaningful inside the owning EP's context.
    pub(super) ptr: NonNull<c_void>,
    /// Whether this handle *owns* the pointed-to allocation.
    ///
    /// [`BufferOwner::Owned`] (the default for [`DeviceBuffer::from_raw_parts`])
    /// is the original contract: the owning EP must free it exactly once in
    /// `deallocate`. [`BufferOwner::Bound`] carries the generation-checked
    /// owner instead of trusting the raw triple. Borrowed handles alias memory
    /// owned by *someone else*. Read-only aliases come from
    /// [`DeviceBuffer::from_borrowed_parts`]; exclusive writable aliases come
    /// from [`DeviceBuffer::from_borrowed_mut_parts`]. `deallocate` must **not**
    /// free either borrowed kind.
    pub(super) owner: BufferOwner,
}

/// Provider proof that one exact allocation keeps the same physical backing
/// until its owning buffer is released. This borrows metadata; it neither owns
/// the allocation nor grants read/write access. A persistent consumer must also
/// retain the original allocation owner and obey invocation completion rules.
#[derive(Debug)]
pub struct StableInputBacking<'a> {
    pub(super) buffer: &'a DeviceBuffer,
}

impl<'a> StableInputBacking<'a> {
    /// Certify the exact allocation selected by the provider.
    ///
    /// # Safety
    /// The provider must guarantee that the entire buffer's physical backing
    /// cannot be decommitted, remapped, or replaced until that buffer's actual
    /// owner releases it. This promise outlives this temporary proof. A stable
    /// virtual address or a fully committed snapshot is not sufficient.
    pub unsafe fn new(buffer: &'a DeviceBuffer) -> Self {
        Self { buffer }
    }

    /// Exact allocation descriptor covered by the provider's guarantee.
    pub fn buffer(&self) -> &'a DeviceBuffer {
        self.buffer
    }
}

/// Whether a [`DeviceBuffer`] owns the allocation it names, or merely borrows
/// (aliases) memory owned elsewhere.
#[derive(Debug)]
pub(super) enum BufferOwner {
    /// This handle is the sole owner; the owning EP frees it in `deallocate`.
    Owned,
    /// This handle is the sole owner *and* carries the binding-issued owner
    /// that minted the address. Release consumes that owner, so it is validated
    /// against the binding identity and the allocation generation.
    Bound(Box<OwningAllocation>),
    /// Binding-issued ownership whose authority/process charges remain pinned
    /// until the Phase-4 structured release outcome settles.
    Managed(Box<ManagedAllocation>),
    /// This handle aliases foreign memory (e.g. an mmap). `deallocate` must be
    /// a no-op free; the real owner must outlive the buffer and every use of it.
    Borrowed,
    /// This handle has temporary exclusive write access to an allocation owned
    /// elsewhere. Deallocation remains a no-op.
    BorrowedMut,
}

impl DeviceBuffer {
    /// Wrap a raw device allocation in an owning handle.
    ///
    /// # Safety
    ///
    /// The caller (the owning EP) must guarantee all of:
    /// * `ptr` is non-null and points to the start of an allocation of at least
    ///   `size` bytes on `device`, aligned to at least `align` bytes.
    /// * The allocation was produced by `device`'s EP and will be freed exactly
    ///   once, only by returning this handle to that EP's `deallocate` (or via
    ///   an equivalent raw free of the pointer obtained from
    ///   [`DeviceBuffer::into_raw`]).
    /// * No other live `DeviceBuffer` aliases the same allocation.
    ///
    /// `align` must be a power of two (checked in debug builds).
    pub unsafe fn from_raw_parts(
        ptr: *mut c_void,
        device: DeviceId,
        size: usize,
        align: usize,
    ) -> Self {
        debug_assert!(align.is_power_of_two(), "alignment must be a power of two");
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr).expect("DeviceBuffer::from_raw_parts: null pointer"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Owned,
        }
    }

    /// Wrap **foreign, borrowed** memory in a non-owning `DeviceBuffer`.
    ///
    /// Unlike [`DeviceBuffer::from_raw_parts`], the returned handle does **not**
    /// own the allocation: it aliases memory owned by someone else (for example
    /// a `memmap2::Mmap` over an on-disk weight file). This lets an EP reference
    /// initializer bytes zero-copy instead of allocating + copying them into
    /// fresh RAM.
    ///
    /// [`is_borrowed`](DeviceBuffer::is_borrowed) returns `true`, and the owning
    /// EP's `deallocate` must treat it as a **no-op free** (the guard checks
    /// `is_borrowed()`). [`into_raw`](DeviceBuffer::into_raw) still yields the
    /// raw pointer, but the caller must **not** free it.
    ///
    /// # Safety
    ///
    /// The caller must guarantee all of:
    /// * `ptr` is non-null and points to the start of a readable region of at
    ///   least `size` bytes on `device`, aligned to at least `align` bytes.
    /// * The memory is owned by another object (e.g. an mmap) that **outlives
    ///   this buffer and every use of it** (read via `as_ptr`). Nothing else may
    ///   free or unmap it while this handle or any alias derived from it lives.
    /// * The buffer is treated as **read-only**: it is never written through
    ///   (`as_mut_ptr` must not be used to mutate borrowed memory) and is never
    ///   passed to an EP's `deallocate` expecting a free — `deallocate` skips
    ///   the free for borrowed buffers.
    ///
    /// `align` must be a power of two (checked in debug builds).
    pub unsafe fn from_borrowed_parts(
        ptr: *mut c_void,
        device: DeviceId,
        size: usize,
        align: usize,
    ) -> Self {
        debug_assert!(align.is_power_of_two(), "alignment must be a power of two");
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr).expect("DeviceBuffer::from_borrowed_parts: null pointer"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Borrowed,
        }
    }

    /// Wrap foreign memory in a non-owning, exclusively writable buffer handle.
    ///
    /// This is intended for persistent external output bindings: the real owner
    /// retains the allocation while an executor temporarily writes through this
    /// alias.
    ///
    /// # Safety
    ///
    /// The caller must guarantee all of:
    /// * `ptr` names a non-null writable allocation of at least `size` bytes on
    ///   `device`, aligned to at least `align` bytes.
    /// * The real owner outlives this handle and every operation using it.
    /// * No other writer accesses the allocation while this handle is live.
    /// * This handle is never used to free the allocation; `deallocate` treats
    ///   it as borrowed.
    pub unsafe fn from_borrowed_mut_parts(
        ptr: *mut c_void,
        device: DeviceId,
        size: usize,
        align: usize,
    ) -> Option<Self> {
        debug_assert!(align.is_power_of_two(), "alignment must be a power of two");
        Some(Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr)?,
            retirement: BufferRetirement::default(),
            owner: BufferOwner::BorrowedMut,
        })
    }

    /// Forbid retaining this allocation in an idle reuse cache on retirement.
    /// This is monotonic and does not authorize releasing borrowed memory or
    /// skipping pending-work barriers. Forward the original buffer to its EP.
    pub fn require_backing_release(&mut self) {
        self.retirement.require_backing_release = true;
    }
    pub fn requires_backing_release(&self) -> bool {
        self.retirement.requires_backing_release()
    }

    /// Whether this handle merely *borrows* (aliases) foreign memory rather than
    /// owning it. A borrowed buffer must never be freed by `deallocate`.
    pub fn is_borrowed(&self) -> bool {
        matches!(self.owner, BufferOwner::Borrowed | BufferOwner::BorrowedMut)
    }

    /// The span certified readable by [`Self::from_borrowed_parts`]. Writable
    /// external bindings certify capacity, not that any bytes were written.
    #[doc(hidden)]
    pub fn readable_alias_len(&self) -> Option<usize> {
        matches!(self.owner, BufferOwner::Borrowed).then_some(self.size)
    }

    /// Wrap a **binding-issued owning allocation** in a `DeviceBuffer`.
    ///
    /// The buffer's address, size, and alignment are taken from `owner`, so a
    /// bound buffer can never describe a different region than the owner it
    /// carries. Final release consumes that owner
    /// ([`into_bound_ownership`](Self::into_bound_ownership)), which matches the binding
    /// identity and the allocation generation before anything is freed: a stale
    /// handle over a reused device address is refused instead of freeing a live
    /// allocation.
    ///
    /// This is safe to call — the safety obligations were discharged when the
    /// binding issued (or adopted) the allocation.
    pub fn from_owning_allocation(owner: OwningAllocation, device: DeviceId) -> Self {
        let ptr = owner.as_ptr();
        let size = owner.len();
        let align = owner.alignment().max(1);
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr.as_ptr().cast::<c_void>())
                .expect("an owning allocation holds a non-null address"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Bound(Box::new(owner)),
        }
    }

    /// Wrap a process-manager transaction result in a device buffer.
    ///
    /// The manager settlement token stays inseparable from physical ownership;
    /// consuming release must use [`into_bound_ownership`](Self::into_bound_ownership).
    /// Keep the existing box intact so reusable execution lanes do not allocate
    /// an ownership wrapper on every checkout.
    pub fn from_managed_allocation(owner: Box<ManagedAllocation>, device: DeviceId) -> Self {
        let ptr = owner.as_ptr();
        let size = owner.len();
        let align = owner.alignment().max(1);
        Self {
            device,
            size,
            align,
            ptr: NonNull::new(ptr.as_ptr().cast::<c_void>())
                .expect("a managed allocation holds a non-null address"),
            retirement: BufferRetirement::default(),
            owner: BufferOwner::Managed(owner),
        }
    }

    /// Whether this handle carries a binding-issued owner whose release is
    /// generation-validated.
    pub fn is_bound(&self) -> bool {
        matches!(self.owner, BufferOwner::Bound(_) | BufferOwner::Managed(_))
    }

    /// Borrow the binding-issued owner, for a bound capability call (commit,
    /// decommit, mapped-byte queries) that must be validated against the
    /// allocation generation.
    ///
    /// Returns `None` for raw-owning and borrowed buffers, which is how a
    /// generation-checked path fails closed on foreign memory.
    pub fn bound_owner(&self) -> Option<&OwningAllocation> {
        match &self.owner {
            BufferOwner::Bound(owner) => Some(owner),
            BufferOwner::Managed(owner) => Some(owner.owner_ref()),
            _ => None,
        }
    }

    /// Borrow process-manager ownership when this buffer carries it.
    pub fn managed_owner(&self) -> Option<&ManagedAllocation> {
        match &self.owner {
            BufferOwner::Managed(owner) => Some(owner),
            _ => None,
        }
    }

    /// Allocation-specific release settlement when this buffer is manager-owned.
    pub fn managed_settlement_wait(
        &self,
    ) -> Option<nxrt_memory_governor::AllocationSettlementWait> {
        self.managed_owner().map(ManagedAllocation::settlement_wait)
    }

    /// Consume the handle and recover its complete binding-issued ownership.
    /// Providers must read retirement intent before this final-release boundary.
    /// An adapter reconstructing a buffer must preserve that intent; the raw
    /// escape below returns it explicitly alongside the owner.
    ///
    /// This is the only way a bound buffer's ownership leaves the handle, and it
    /// is what a provider's `deallocate` calls before preparing or deferring the
    /// physical release. `Err` hands the buffer back untouched when it is not
    /// bound, so a caller that requires generation-checked release can refuse
    /// foreign memory without losing it.
    pub fn into_bound_ownership(self) -> std::result::Result<BoundBufferOwnership, Self> {
        match self.owner {
            BufferOwner::Bound(owner) => Ok(BoundBufferOwnership::Binding(owner)),
            BufferOwner::Managed(owner) => Ok(BoundBufferOwnership::Managed(owner)),
            owner => Err(Self { owner, ..self }),
        }
    }

    /// The device this allocation lives on (and whose EP must free it).
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Allocation size in bytes.
    pub fn len(&self) -> usize {
        self.size
    }

    /// Whether the allocation is zero-length.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Alignment (bytes) the base pointer was allocated to.
    pub fn alignment(&self) -> usize {
        self.align
    }

    /// Shared base pointer. Safe to obtain; dereferencing is `unsafe` and only
    /// sound on host-accessible devices within the owning EP's context.
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr()
    }

    /// Unique mutable base pointer. Requires `&mut self` so the borrow checker
    /// forbids two writers sharing one buffer — this is what makes the `Sync`
    /// impl sound (a shared `&DeviceBuffer` can never hand out a writable
    /// pointer through safe code).
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    /// Copy a prefix between buffers on the same host-visible device, allowing overlap.
    ///
    /// # Safety
    /// If a nonzero copy passes validation, both pointers must have provenance
    /// over the full copied ranges, with pending device work ordered before the
    /// copy. The source must be readable and the destination writable, without
    /// conflicting access during the copy. Rejected and zero-byte calls do not
    /// dereference either pointer.
    pub unsafe fn copy_from_host_buffer(
        &mut self,
        device: DeviceId,
        source: &Self,
        bytes: usize,
    ) -> Result<()> {
        if !device.is_host_accessible() || source.device() != device || self.device() != device {
            return Err(EpError::KernelFailed(format!(
                "host buffer copy on {device:?} cannot access {:?} -> {:?}; use the owning provider's device transfer",
                source.device(),
                self.device()
            )));
        }
        if bytes > source.len() || bytes > self.len() {
            return Err(EpError::KernelFailed(format!(
                "host buffer copy of {bytes} bytes exceeds src {} or dst {}; use a prefix within both buffers",
                source.len(),
                self.len()
            )));
        }
        if bytes == 0 {
            return Ok(());
        }
        if matches!(self.owner, BufferOwner::Borrowed) {
            return Err(EpError::KernelFailed(
                "host buffer copy destination is read-only; bind a writable buffer instead".into(),
            ));
        }
        // SAFETY: The caller supplies ordered, accessible storage; the length
        // and destination owner were checked above. Raw ranges may overlap.
        unsafe {
            std::ptr::copy(
                source.as_ptr().cast::<u8>(),
                self.as_mut_ptr().cast(),
                bytes,
            )
        };
        Ok(())
    }

    /// Consume the handle, returning the raw pointer *without* freeing it. For
    /// an owned buffer the caller assumes the single-free obligation from
    /// [`DeviceBuffer::from_raw_parts`]. For a **borrowed** buffer (see
    /// [`DeviceBuffer::from_borrowed_parts`]) the pointer must **not** be freed;
    /// check [`is_borrowed`](DeviceBuffer::is_borrowed) first if the caller
    /// intends to free. This pointer-only escape is for final raw release;
    /// reconstruction must use `into_raw_with_bound_ownership` to retain the
    /// one-way retirement intent too.
    ///
    /// # Panics
    ///
    /// For a **bound** buffer ([`DeviceBuffer::from_owning_allocation`]) this
    /// panics rather than silently downgrading generation-checked ownership to
    /// a bare address. Handing out the raw pointer alone would let a caller free
    /// it without matching the binding identity or the allocation generation —
    /// exactly the stale-pointer free the binding exists to prevent — while the
    /// owner it left behind would quarantine the same bytes. Use
    /// [`into_raw_with_bound_ownership`](Self::into_raw_with_bound_ownership) when the raw address
    /// *and* the owner are both wanted, or
    /// [`into_bound_ownership`](Self::into_bound_ownership) to take ownership back.
    pub fn into_raw(self) -> *mut c_void {
        assert!(
            !self.is_bound(),
            "DeviceBuffer::into_raw: this buffer carries a binding-issued owning allocation, so \
             returning the raw pointer alone would bypass binding-identity and allocation-\
             generation validation on release. Use into_raw_with_bound_ownership or into_bound_ownership."
        );
        self.ptr.as_ptr()
    }

    /// Consume the handle, returning the raw pointer **together with** the
    /// binding-issued owner when there is one.
    ///
    /// This is the explicit escape hatch [`into_raw`](Self::into_raw) refuses to
    /// be: the caller receives the address and the generation-checked ownership
    /// in the same step, so the release obligation travels with the pointer
    /// instead of being dropped on the floor. `None` means the buffer was raw
    /// owning or borrowed and the raw contract applies. The returned retirement
    /// intent must be restored if the caller reconstructs a buffer.
    pub fn into_raw_with_bound_ownership(
        self,
    ) -> (*mut c_void, Option<BoundBufferOwnership>, BufferRetirement) {
        let ptr = self.ptr.as_ptr();
        match self.owner {
            BufferOwner::Bound(owner) => (
                ptr,
                Some(BoundBufferOwnership::Binding(owner)),
                self.retirement,
            ),
            BufferOwner::Managed(owner) => (
                ptr,
                Some(BoundBufferOwnership::Managed(owner)),
                self.retirement,
            ),
            _ => (ptr, None, self.retirement),
        }
    }
}

/// Complete binding-issued ownership carried by a [`DeviceBuffer`].
#[derive(Debug)]
pub enum BoundBufferOwnership {
    Binding(Box<OwningAllocation>),
    /// Existing ownership wrapper, preserved across reusable execution loans.
    Managed(Box<ManagedAllocation>),
}

impl BoundBufferOwnership {
    pub fn owner(&self) -> &OwningAllocation {
        match self {
            Self::Binding(owner) => owner,
            Self::Managed(owner) => owner.owner_ref(),
        }
    }
}
