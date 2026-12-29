//! Immutable, owned host output storage. Retained owners cross runtime bridges
//! without a payload copy; no constructor accepts a run-scoped byte borrow.
use std::{fmt, ops::Deref, sync::Arc};

#[derive(Clone)]
enum Storage {
    Bytes(Vec<u8>),
    Provider(Arc<HostAllocation>),
    Retained(Arc<dyn AsRef<[u8]> + Send + Sync>),
}

struct RetainedBytes<T> {
    owner: T,
    pointer: *const u8,
    len: usize,
}
// SAFETY: the immutable slice was obtained from the final Arc-owned object.
// Shared access cannot invalidate that slice without violating Rust's aliasing
// rules. Its owner is Send + Sync and lives until the last snapshot is dropped.
unsafe impl<T: Send + Sync> Send for RetainedBytes<T> {}
unsafe impl<T: Send + Sync> Sync for RetainedBytes<T> {}
impl<T> AsRef<[u8]> for RetainedBytes<T> {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: retain initializes this snapshot at its final Arc address;
        // this borrow cannot outlive the owner stored in the same allocation.
        unsafe { std::slice::from_raw_parts(self.pointer, self.len) }
    }
}

/// Proof that ordinary Host output allocations can move between facades
/// of one live allocator context. Issuer and context are both pinned.
pub struct HostOutputDomain {
    issuer: Arc<dyn crate::ExecutionProvider>,
    context: Arc<dyn std::any::Any + Send + Sync>,
}

impl HostOutputDomain {
    /// # Safety
    /// All issuers certifying this exact context and device must be able to
    /// use and release each other's ordinary Host outputs interchangeably.
    /// Keep the allocation, accounting and retirement policy fixed throughout
    /// the issuer's lifetime. A device ordinal or a raw allocator is insufficient.
    pub unsafe fn new(
        issuer: Arc<dyn crate::ExecutionProvider>,
        context: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        Self { issuer, context }
    }

    fn compatible(
        a: &Arc<dyn crate::ExecutionProvider>,
        b: &Arc<dyn crate::ExecutionProvider>,
    ) -> bool {
        if Arc::ptr_eq(a, b) {
            return true;
        }
        let Some(source) = a.clone().host_output_domain() else {
            return false;
        };
        let Some(target) = b.clone().host_output_domain() else {
            return false;
        };
        Arc::ptr_eq(a, &source.issuer)
            && Arc::ptr_eq(b, &target.issuer)
            && a.device_id() == b.device_id()
            && Arc::ptr_eq(&source.context, &target.context)
    }
}

pub(crate) struct HostAllocation {
    ep: Arc<dyn crate::ExecutionProvider>,
    buffer: Option<crate::DeviceBuffer>,
    // A reservation is provisional until the caller adopts the allocation.
    release_unclaimed: bool,
}

#[cfg(feature = "ort-bridge")]
impl HostAllocation {
    pub(crate) fn new(ep: &Arc<dyn crate::ExecutionProvider>, len: usize) -> crate::Result<Self> {
        let alignment = nxrt_ir::TensorLayout::contiguous().alignment;
        if len > isize::MAX as usize {
            return Err(crate::EpError::KernelFailed(format!(
                "dynamic output needs {len} bytes, exceeding the Host addressable slice limit; reduce the output dimensions"
            )));
        }
        let mut buffer = ep.allocate(len, alignment)?;
        if buffer.device() != ep.device_id()
            || !buffer.device().is_host_accessible()
            || buffer.is_borrowed()
            || buffer.len() != len
            || buffer.alignment() < alignment
        {
            ep.deallocate(buffer)?;
            return Err(crate::EpError::KernelFailed(format!(
                "provider '{}' returned incompatible storage for {len} dynamic output bytes; supply exact owned Host storage aligned to {alignment}",
                ep.name()
            )));
        }
        // SAFETY: unique host allocation of exactly len bytes. Preserve the
        // initialized contents guaranteed by the vector-backed ABI path.
        unsafe { buffer.as_mut_ptr().cast::<u8>().write_bytes(0, len) };
        Ok(Self {
            ep: ep.clone(),
            buffer: Some(buffer),
            release_unclaimed: false,
        })
    }

    pub(crate) fn reserve(
        ep: &Arc<dyn crate::ExecutionProvider>,
        len: usize,
    ) -> crate::Result<Self> {
        let mut allocation = Self::new(ep, len)?;
        allocation.release_unclaimed = true;
        Ok(allocation)
    }

    /// Explicit retirement can surface a provider failure. Never retry an
    /// ambiguous release, including during unwinding.
    pub(crate) fn release(mut self) -> crate::Result<()> {
        self.release_buffer()
    }

    pub(crate) fn provider(&self) -> &Arc<dyn crate::ExecutionProvider> {
        &self.ep
    }

    pub(crate) fn into_buffer(mut self) -> crate::DeviceBuffer {
        self.buffer.take().expect("live Host output")
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void {
        self.buffer.as_mut().expect("live Host output").as_mut_ptr()
    }
}

impl HostAllocation {
    fn release_buffer(&mut self) -> crate::Result<()> {
        if let Some(mut buffer) = self.buffer.take() {
            if self.release_unclaimed {
                buffer.require_backing_release();
            }
            self.ep.deallocate(buffer)?;
        }
        Ok(())
    }

    pub(crate) fn buffer(&self) -> &crate::DeviceBuffer {
        self.buffer.as_ref().expect("live Host output")
    }
}

impl AsRef<[u8]> for HostAllocation {
    fn as_ref(&self) -> &[u8] {
        let buf = self.buffer();
        // SAFETY: initialized above, borrowed only while the owner is live.
        unsafe { std::slice::from_raw_parts(buf.as_ptr().cast(), buf.len()) }
    }
}

impl Drop for HostAllocation {
    fn drop(&mut self) {
        if let Err(error) = self.release_buffer() {
            eprintln!(
                "Host output retirement failed through '{}': {error}. Inspect provider allocation ownership before retrying execution.",
                self.ep.name()
            );
        }
    }
}

/// Immutable host output with a stable owner.
#[derive(Clone)]
pub struct HostOutputBytes(Storage);
impl HostOutputBytes {
    pub(crate) fn from_allocation(owner: HostAllocation) -> Self {
        Self(Storage::Provider(Arc::new(owner)))
    }

    /// Retain an initialized, independently owned Host output without copying.
    ///
    /// # Safety
    /// The complete buffer must be initialized, contiguous, aligned, readable
    /// on Host and exclusively owned by the supplied provider. It must be an
    /// ordinary writable output with no additional lifetime or release guard.
    #[doc(hidden)]
    pub unsafe fn from_owned_buffer(
        ep: Arc<dyn crate::ExecutionProvider>,
        buffer: crate::DeviceBuffer,
    ) -> Self {
        Self::from_allocation(HostAllocation {
            ep,
            buffer: Some(buffer),
            release_unclaimed: false,
        })
    }

    /// Move only unique backing issued in the destination's allocation
    /// domain. Shared snapshots and foreign allocations retain their owner.
    pub fn take_allocation(
        &mut self,
        ep: &Arc<dyn crate::ExecutionProvider>,
    ) -> Option<crate::DeviceBuffer> {
        let Storage::Provider(owner) = &mut self.0 else {
            return None;
        };
        let owner = Arc::get_mut(owner)?;
        if !HostOutputDomain::compatible(&owner.ep, ep) {
            return None;
        }
        let buffer = owner.buffer.take();
        self.0 = Storage::Bytes(Vec::new());
        buffer
    }
}

impl HostOutputBytes {
    pub fn retain(owner: impl AsRef<[u8]> + Send + Sync + 'static) -> Self {
        Self::retain_slice(owner, ..).expect("the full slice is always in bounds")
    }

    /// Pin a byte range of a completed, immutable Host allocation without
    /// copying. The original owner (including its release protocol) stays
    /// alive through the last reader. A rejected range drops it immediately.
    pub fn retain_slice(
        owner: impl AsRef<[u8]> + Send + Sync + 'static,
        range: impl std::slice::SliceIndex<[u8], Output = [u8]> + fmt::Debug + Clone,
    ) -> crate::Result<Self> {
        let mut snapshot = Arc::new(RetainedBytes {
            owner,
            pointer: std::ptr::null(),
            len: 0,
        });
        // Snapshot once, after placing the owner at its final address. An AsRef
        // implementation may choose different valid slices on different calls;
        // payload validation and publication must see the identical snapshot.
        let snapshot_mut = Arc::get_mut(&mut snapshot).expect("new output owner is unique");
        let bytes = snapshot_mut.owner.as_ref();
        let len = bytes.len();
        let bytes = bytes.get(range.clone()).ok_or_else(|| crate::EpError::InvalidTensorView {
            reason: format!("retained Host byte range {range:?} is outside its {len}-byte owner. Select an ordered range within the initialized payload"),
        })?;
        snapshot_mut.pointer = bytes.as_ptr();
        snapshot_mut.len = bytes.len();
        Ok(Self(Storage::Retained(snapshot)))
    }

    /// Recover a vector without copying. A retained owner is returned intact.
    pub fn try_into_vec(self) -> Result<Vec<u8>, Self> {
        match self.0 {
            Storage::Bytes(bytes) => Ok(bytes),
            _ => Err(self),
        }
    }
}
impl From<Vec<u8>> for HostOutputBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(Storage::Bytes(bytes))
    }
}
impl FromIterator<u8> for HostOutputBytes {
    fn from_iter<T: IntoIterator<Item = u8>>(iter: T) -> Self {
        Vec::from_iter(iter).into()
    }
}
impl AsRef<[u8]> for HostOutputBytes {
    fn as_ref(&self) -> &[u8] {
        match &self.0 {
            Storage::Bytes(bytes) => bytes,
            Storage::Provider(owner) => owner.as_ref().as_ref(),
            Storage::Retained(bytes) => bytes.as_ref().as_ref(),
        }
    }
}
impl Deref for HostOutputBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_ref()
    }
}
impl fmt::Debug for HostOutputBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_ref().fmt(f)
    }
}
impl PartialEq for HostOutputBytes {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}
impl Eq for HostOutputBytes {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct InlineOwner {
        bytes: [u8; 4],
        drops: Arc<AtomicUsize>,
    }
    impl AsRef<[u8]> for InlineOwner {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }
    impl Drop for InlineOwner {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn retained_inline_storage_and_clones_keep_the_owner_at_its_final_address() {
        let drops = Arc::new(AtomicUsize::new(0));
        let payload = HostOutputBytes::retain(InlineOwner {
            bytes: [1, 2, 3, 4],
            drops: drops.clone(),
        });
        let pointer = payload.as_ptr();
        let cloned = payload.clone();
        assert_eq!(cloned.as_ptr(), pointer);
        assert_eq!(payload.as_ref(), [1, 2, 3, 4]);
        let payload = payload.try_into_vec().unwrap_err();
        drop(payload);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(cloned.as_ref(), [1, 2, 3, 4]);
        drop(cloned);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn retained_output_snapshots_one_slice_even_if_owner_selects_different_slices() {
        struct Alternating(AtomicUsize);
        impl AsRef<[u8]> for Alternating {
            fn as_ref(&self) -> &[u8] {
                if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                    &[1, 2, 3]
                } else {
                    &[9]
                }
            }
        }
        let payload = HostOutputBytes::retain(Alternating(AtomicUsize::new(0)));
        assert_eq!(payload.as_ref(), [1, 2, 3]);
        assert_eq!(payload.as_ref(), [1, 2, 3]);
        assert_eq!(payload.clone().as_ref(), [1, 2, 3]);
    }

    #[test]
    fn vector_output_moves_back_without_copying_and_retained_payloads_are_validated() {
        let bytes = vec![1, 2, 3, 4];
        let pointer = bytes.as_ptr();
        let bytes = HostOutputBytes::from(bytes).try_into_vec().unwrap();
        assert_eq!(pointer, bytes.as_ptr());
        let output = crate::KernelSizedOutput {
            shape: vec![2],
            dtype: nxrt_ir::DataType::Float32,
            bytes: HostOutputBytes::retain(bytes),
        };
        let error = crate::kernel::validate_kernel_sized_outputs(
            &[Some(output)],
            &[true],
            &[nxrt_ir::DataType::Float32],
            "retained test",
        )
        .unwrap_err();
        assert!(error.contains("4") && error.contains("8"), "{error}");
        assert!(HostOutputBytes::retain(Vec::<u8>::new()).is_empty());
    }
}
