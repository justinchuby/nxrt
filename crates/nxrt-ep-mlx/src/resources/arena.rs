//! NXRT arena protocol. Each activation owns a loan on the base arena.
//! Only idle Metal buffers return to the base, so a loan cannot retain itself.
use crate::sys::{mlx, ort};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex, OnceLock};

const INVALID: i32 = ort::NxrtArenaStatus_NXRT_ARENA_INVALID as i32;
const UNSUPPORTED: i32 = ort::NxrtArenaStatus_NXRT_ARENA_UNSUPPORTED as i32;
const ALLOCATION: i32 = ort::NxrtArenaStatus_NXRT_ARENA_ALLOCATION_FAILED as i32;
const EXECUTION: i32 = ort::NxrtArenaStatus_NXRT_ARENA_EXECUTION_FAILED as i32;
const HOST: u32 = ort::NxrtFundingTier_NXRT_FUNDING_HOST;

struct Object(NonNull<c_void>);
// Retained Metal heaps are thread-safe. Buffer ownership moves through the
// arena mutex and returns to MLX only after the previous allocation is free.
unsafe impl Send for Object {}
unsafe impl Sync for Object {}
impl Drop for Object {
    fn drop(&mut self) {
        unsafe { mlx::nxrt_mlx_release_object(self.0.as_ptr()) }
    }
}
struct Arena {
    heap: Object,
    idle: Mutex<HashMap<usize, Vec<Object>>>,
}
struct Owner(*mut c_void, unsafe extern "C" fn(*mut c_void));
impl Drop for Owner {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0) }
    }
}
struct Loan {
    arena: Arc<Arena>,
    _owner: Owner,
}

unsafe extern "C" fn allocate(state: *mut c_void, bytes: usize) -> *mut c_void {
    if bytes == 0 {
        return ptr::null_mut();
    }
    catch_unwind(|| {
        let arena = &unsafe { &*state.cast::<Loan>() }.arena;
        let mut idle = arena.idle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = idle.get_mut(&bytes).and_then(Vec::pop) {
            let raw = buffer.0.as_ptr();
            std::mem::forget(buffer);
            return raw;
        }
        let new = || unsafe { mlx::nxrt_mlx_buffer(arena.heap.0.as_ptr(), bytes) };
        let buf = new();
        if !buf.is_null() {
            return buf;
        }
        idle.clear();
        new()
    })
    .unwrap_or(ptr::null_mut())
}
unsafe extern "C" fn recycle(state: *mut c_void, buffer: *mut c_void) {
    let _ = catch_unwind(|| {
        let Some(raw) = NonNull::new(buffer) else {
            return;
        };
        let owned = Object(raw);
        let arena = &unsafe { &*state.cast::<Loan>() }.arena;
        let bytes = unsafe { mlx::nxrt_mlx_buffer_size(buffer) };
        let mut idle = arena.idle.lock().unwrap_or_else(|e| e.into_inner());
        if idle.try_reserve(1).is_ok() {
            let entries = idle.entry(bytes).or_default();
            if entries.try_reserve(1).is_ok() {
                entries.push(owned)
            }
        }
    });
}
unsafe extern "C" fn drop_loan(state: *mut c_void) {
    let _ = catch_unwind(|| drop(unsafe { Box::from_raw(state.cast::<Loan>()) }));
}

fn guard(
    error: *mut c_char,
    n: usize,
    body: impl FnOnce() -> Result<i32, (i32, &'static CStr)>,
) -> i32 {
    let (status, text) = match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(code)) => return code,
        Ok(Err(e)) => e,
        Err(_) => (
            EXECUTION,
            c"MLX arena callback panicked, check the active allocator and ownership contract",
        ),
    };
    if n > 0 && !error.is_null() {
        let count = text.to_bytes().len().min(n - 1);
        unsafe {
            ptr::copy_nonoverlapping(text.as_ptr(), error, count);
            *error.add(count) = 0;
        }
    }
    status
}
fn page_size() -> Option<usize> {
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .ok()
        .filter(|&n| n != 0)
}
fn rounded(bytes: usize) -> Result<usize, (i32, &'static CStr)> {
    if bytes == 0 {
        return Err((INVALID, c"request a nonzero Metal arena capacity"));
    }
    let (mut size, mut align) = (0, 0);
    if unsafe { mlx::nxrt_mlx_heap_layout(bytes, &mut size, &mut align) } != 0 {
        return Err((
            UNSUPPORTED,
            c"scoped Metal heap requires a unified-memory device",
        ));
    }
    let align = align.max(page_size().ok_or((UNSUPPORTED, c"cannot query host page size"))?);
    size.checked_next_multiple_of(align)
        .filter(|&n| n >= bytes)
        .ok_or((INVALID, c"native arena rounded capacity overflows"))
}
unsafe extern "C" fn capacity(
    _: *mut c_void,
    bytes: u64,
    out: *mut u64,
    error: *mut c_char,
    n: usize,
) -> i32 {
    guard(error, n, || {
        if out.is_null() {
            return Err((INVALID, c"provide a writable Metal capacity output"));
        }
        unsafe {
            *out = 0;
            *out = rounded(bytes as usize)? as u64;
        }
        Ok(0)
    })
}
unsafe extern "C" fn create(
    _: *mut c_void,
    bytes: u64,
    funding: *mut c_void,
    release: ort::NxrtReleaseOwner,
    out: *mut *mut c_void,
    error: *mut c_char,
    n: usize,
) -> i32 {
    guard(error, n, || {
        if !out.is_null() {
            unsafe { *out = ptr::null_mut() }
        }
        let Some(drop) = release.filter(|_| !funding.is_null()) else {
            return Err((
                INVALID,
                c"native arena requires a transferred funding/release pair",
            ));
        };
        let owner = Owner(funding, drop);
        if out.is_null() || rounded(bytes as usize)? != bytes as usize {
            return Err((
                INVALID,
                c"admit the queried rounded capacity before native arena creation",
            ));
        }
        std::mem::forget(owner);
        let heap = unsafe { mlx::nxrt_mlx_heap(bytes as usize, funding, release, error, n) };
        let Some(heap) = NonNull::new(heap) else {
            return Ok(ALLOCATION);
        };
        let arena = Arc::new(Arena {
            heap: Object(heap),
            idle: Mutex::new(HashMap::new()),
        });
        unsafe { *out = Box::into_raw(Box::new(arena)).cast() }
        Ok(0)
    })
}
unsafe extern "C" fn destroy(arena: *mut c_void) {
    if !arena.is_null() {
        let _ = catch_unwind(|| drop(unsafe { Box::from_raw(arena.cast::<Arc<Arena>>()) }));
    }
}
unsafe extern "C" fn activate(
    arena: *mut c_void,
    owned: *mut c_void,
    release: ort::NxrtReleaseOwner,
    call: ort::NxrtArenaCall,
    data: *mut c_void,
    error: *mut c_char,
    n: usize,
) -> i32 {
    guard(error, n, || {
        let Some(drop) = release.filter(|_| !owned.is_null()) else {
            return Err((
                INVALID,
                c"native allocator activation requires a live transferred scope owner",
            ));
        };
        let owner = Owner(owned, drop);
        if arena.is_null() || call.is_none() {
            return Err((
                INVALID,
                c"native allocator activation requires arena and callback",
            ));
        }
        let arena = unsafe { &*arena.cast::<Arc<Arena>>() }.clone();
        let loan = Box::new(Loan {
            arena,
            _owner: owner,
        });
        let api = mlx::NxrtMlxAllocator {
            state: Box::into_raw(loan).cast(),
            release: Some(drop_loan),
            allocate: Some(allocate),
            recycle: Some(recycle),
        };
        Ok(unsafe { mlx::nxrt_mlx_scope(api, call, data, error, n) })
    })
}
struct Factory(ort::NxrtNativeArenaFactory);
// The immutable table has a null context and only static callbacks.
unsafe impl Send for Factory {}
unsafe impl Sync for Factory {}
pub(crate) unsafe fn factory(
    version: u32,
    out: *mut *const ort::NxrtNativeArenaFactory,
    error: *mut c_char,
    n: usize,
) -> i32 {
    static TABLE: OnceLock<Factory> = OnceLock::new();
    guard(error, n, || {
        if !out.is_null() {
            unsafe { *out = ptr::null() }
        }
        if out.is_null() || version != ort::NXRT_NATIVE_ARENA_VERSION {
            return Err((
                UNSUPPORTED,
                c"request native arena factory version 1 with a writable output",
            ));
        }
        let table = TABLE.get_or_init(|| {
            let mut binding = [0; 16];
            binding[..8].copy_from_slice(b"MLXAREN\x01");
            binding[8..].copy_from_slice(&ptr::addr_of!(TABLE).addr().to_ne_bytes());
            Factory(ort::NxrtNativeArenaFactory {
                struct_size: size_of::<ort::NxrtNativeArenaFactory>() as u32,
                version,
                binding,
                device_kind: ort::NxrtDeviceKind_NXRT_DEVICE_MLX,
                device_index: 0,
                custom_device_id: 0,
                funding_tier: HOST,
                funding_index: 0,
                supported_classes: 0xf,
                context: ptr::null_mut(),
                capacity: Some(capacity),
                create: Some(create),
                destroy: Some(destroy),
                activate: Some(activate),
            })
        });
        unsafe { *out = &table.0 }
        Ok(0)
    })
}

pub(super) enum Backing<'a> {
    Source(&'a ort::NxrtSourceInfo),
    Input(&'a ort::NxrtInputBackingInfo),
}
impl Backing<'_> {
    pub(super) fn checked_range(
        self,
    ) -> Result<(*const c_void, u64, u64, u64), (i32, &'static CStr)> {
        let (base, total, offset, bytes) = match self {
            Self::Source(s) => {
                if s.struct_size < size_of::<ort::NxrtSourceInfo>() as u32
                    || s.present != 1
                    || s.identity == 0
                    || s.funding_tier != HOST
                    || s.funded_bytes != s.backing_bytes
                {
                    return Err((
                        INVALID,
                        c"immutable import requires an actual complete funded Host source",
                    ));
                }
                (s.base, s.backing_bytes, s.view_offset, s.view_bytes)
            }
            Self::Input(i) => {
                if i.struct_size < size_of::<ort::NxrtInputBackingInfo>() as u32
                    || i.present != 1
                    || i.range_offset != i.origin_offset
                    || !matches!(
                        i.device_kind,
                        ort::NxrtDeviceKind_NXRT_DEVICE_CPU
                            | ort::NxrtDeviceKind_NXRT_DEVICE_COREML
                            | ort::NxrtDeviceKind_NXRT_DEVICE_MLX
                    )
                {
                    return Err((INVALID,c"input import requires checked contiguous host-accessible original backing"));
                }
                (i.base, i.backing_bytes, i.origin_offset, i.range_bytes)
            }
        };
        if base.is_null() || offset > total || bytes > total - offset {
            return Err((
                INVALID,
                c"borrowed import requires an in-bounds original backing",
            ));
        }
        Ok((base, total, offset, bytes))
    }

    /// The host owns the full backing until release. Never round past it.
    pub unsafe fn import(
        self,
        array: &crate::mlx::Array,
        owned: *mut c_void,
        release: unsafe extern "C" fn(*mut c_void),
        error: &mut [c_char],
    ) -> i32 {
        guard(error.as_mut_ptr(), error.len(), || {
            let owner = Owner(owned, release);
            let (base, total, offset, bytes) = self.checked_range()?;
            if array.size().checked_mul(array.itemsize()) != Some(bytes as usize) {
                return Err((
                    INVALID,
                    c"borrowed import shape/dtype byte size differs from its checked input view",
                ));
            }
            let Some(page) = page_size() else {
                return Ok(UNSUPPORTED);
            };
            let start = offset as usize / page * page;
            let end = ((offset + bytes) as usize)
                .checked_next_multiple_of(page)
                .ok_or((INVALID, c"borrowed import page rounding overflows"))?;
            let relative = offset as usize - start;
            if bytes == 0
                || !base.addr().is_multiple_of(page)
                || end > total as usize
                || !relative.is_multiple_of(array.itemsize())
            {
                return Ok(UNSUPPORTED);
            }
            std::mem::forget(owner);
            Ok(unsafe {
                mlx::nxrt_mlx_borrow(
                    array.as_raw(),
                    base.cast_mut().wrapping_byte_add(start),
                    end - start,
                    relative / array.itemsize(),
                    owned,
                    Some(release),
                    error.as_mut_ptr(),
                    error.len(),
                )
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    unsafe extern "C" fn released(p: *mut c_void) {
        unsafe { &*p.cast::<AtomicUsize>() }.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn rejected_operations_release_transferred_owners_once() {
        let mut releases = AtomicUsize::new(0);
        let owner = ptr::from_mut(&mut releases).cast();
        let mut error = [0; 128];
        let mut out = ptr::dangling_mut::<u8>().cast();
        let status = unsafe {
            create(
                ptr::null_mut(),
                0,
                owner,
                Some(released),
                &mut out,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(status, INVALID);
        assert!(out.is_null());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert!(
            unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .contains("nonzero")
        );
        let status = unsafe {
            activate(
                ptr::null_mut(),
                owner,
                Some(released),
                None,
                ptr::null_mut(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(status, INVALID);
        assert_eq!(releases.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn arena_reuses_buffers_without_holding_the_loan() {
        let mut funding = AtomicUsize::new(0);
        let mut released_loan = AtomicUsize::new(0);
        let mut heap = ptr::null_mut();
        let mut error = [0; 128];
        let capacity = rounded(1 << 20).unwrap();
        let status = unsafe {
            create(
                ptr::null_mut(),
                capacity as u64,
                ptr::from_mut(&mut funding).cast(),
                Some(released),
                &mut heap,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(status, 0, "{:?}", unsafe { CStr::from_ptr(error.as_ptr()) });
        let mut loan = Loan {
            arena: unsafe { &*heap.cast::<Arc<Arena>>() }.clone(),
            _owner: Owner(ptr::from_mut(&mut released_loan).cast(), released),
        };
        let state = ptr::from_mut(&mut loan).cast();
        unsafe {
            let first = allocate(state, 4096);
            assert!(!first.is_null());
            recycle(state, first);
            let reused = allocate(state, 4096);
            assert_eq!(reused, first);
            recycle(state, reused);
        }
        drop(loan);
        assert_eq!(released_loan.load(Ordering::SeqCst), 1);
        assert_eq!(funding.load(Ordering::SeqCst), 0);
        unsafe { destroy(heap) };
        assert_eq!(funding.load(Ordering::SeqCst), 1);
    }
}
