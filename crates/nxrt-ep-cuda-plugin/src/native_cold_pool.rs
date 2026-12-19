//! Native-only bootstrap. A cold pool owns virtual space before enrollment,
//! but only a funded checkout callback can acquire its physical granule.

use nxrt_cuda_memory::virtual_memory::{ColdPoolOutcome, NativeColdCudaPool};
mod batch;
use nxrt_ep_api::abi::native_mapped_checkout::{
    CHECKOUT_APPLIED, CHECKOUT_RETAINED, CHECKOUT_ROLLED_BACK, CHECKOUT_UNKNOWN,
    CHECKOUT_UNSUPPORTED, CudaColdPoolBootstrapV1, NATIVE_MAPPED_CHECKOUT_V1_VERSION,
    NativeMappedCheckoutApiV1, NativeMappedCompletionV1, NativeMappedRequestV1,
    NativeMappedScopeV1, NativeMappedSnapshotV1, OWNER_RELEASE_PENDING,
};
use std::{
    collections::HashMap,
    ffi::c_void,
    io::Write,
    mem::size_of,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

struct Factory {
    scope: NativeMappedScopeV1,
    request: NativeMappedRequestV1,
    granules: usize,
    compute: Option<ComputeFactory>,
    state: Mutex<State>,
}

struct ComputeFactory {
    identity: usize,
    runtime: std::sync::Weak<nxrt_ep_cuda::runtime::CudaRuntime>,
}

struct State {
    pool: Option<NativeColdCudaPool>,
    enrolled: bool,
    snapshot: u64,
    pin: u64,
    consumed: bool,
    owner: u64,
    batch: batch::Batch,
}

impl State {
    fn snapshot_nonce(&mut self) -> Option<u64> {
        if self.snapshot == 0 {
            self.snapshot = generation()?;
        }
        Some(self.snapshot)
    }
}

const REJECTED: i32 = -1;

fn registry() -> &'static Mutex<HashMap<usize, Arc<Factory>>> {
    static LIVE: OnceLock<Mutex<HashMap<usize, Arc<Factory>>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup(context: *mut c_void) -> Option<Arc<Factory>> {
    registry().lock().ok()?.get(&(context as usize)).cloned()
}

fn compute_runtime(
    factory: *mut nxrt_ep_plugin::nxrt_ort_sys::OrtEpFactory,
) -> Option<super::RegisteredFactory> {
    super::FACTORY_EPS
        .lock()
        .ok()?
        .get(&(factory as usize))
        .cloned()
}

fn generation() -> Option<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .ok()
}

fn ffi(call: impl FnOnce() -> i32) -> i32 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(status) => status,
        Err(payload) => {
            std::mem::forget(payload);
            REJECTED
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_create_cuda_cold_pool_v1(
    ordinal: u32,
    authority_generation: u64,
    out: *mut CudaColdPoolBootstrapV1,
) -> i32 {
    ffi(|| {
        if out.is_null() || !out.is_aligned() {
            return REJECTED;
        }
        if unsafe { std::ptr::addr_of!((*out).struct_size).read() }
            != size_of::<CudaColdPoolBootstrapV1>() as u32
            || unsafe { std::ptr::addr_of!((*out).version).read() }
                != NATIVE_MAPPED_CHECKOUT_V1_VERSION
        {
            return CHECKOUT_UNSUPPORTED;
        }
        let granules = unsafe { std::ptr::addr_of!((*out).granules).read() };
        let compute_factory = unsafe { std::ptr::addr_of!((*out).compute_factory).read() };
        unsafe { out.write(CudaColdPoolBootstrapV1::query()) };
        if authority_generation == 0 || !(1..=batch::MAX).contains(&granules) {
            return REJECTED;
        }
        let (
            Some(factory_generation),
            Some(pool_generation),
            Some(context_generation),
            Some(allocation),
            Some(allocation_generation),
        ) = (
            generation(),
            generation(),
            generation(),
            generation(),
            generation(),
        )
        else {
            return REJECTED;
        };
        let runtime = if compute_factory.is_null() {
            None
        } else {
            let Some(registered) = compute_runtime(compute_factory) else {
                return REJECTED;
            };
            let runtime = registered.capture_runtime;
            if granules < 2 || runtime.cuda_context().ordinal() != ordinal as usize {
                return REJECTED;
            }
            Some(runtime)
        };
        // The host's NativeCodePin covers deferred teardown.
        let reservation = unsafe {
            match &runtime {
                Some(runtime) => {
                    NativeColdCudaPool::reserve_for_compute(runtime.cuda_context(), granules)
                }
                None => NativeColdCudaPool::reserve_granules(ordinal, granules),
            }
        };
        let pool = match reservation {
            Ok(pool) => pool,
            Err(error) => {
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "Native CUDA cold reservation failed: {error}"
                );
                return REJECTED;
            }
        };
        let compute = runtime.as_ref().map(|runtime| ComputeFactory {
            identity: compute_factory as usize,
            runtime: Arc::downgrade(runtime),
        });
        let scope = NativeMappedScopeV1 {
            factory_generation,
            pool_generation,
            context_generation,
            authority_generation,
        };
        let request = NativeMappedRequestV1 {
            allocation,
            allocation_generation,
            offset: 0,
            bytes: pool.handle_bytes(),
        };
        let factory = Arc::new(Factory {
            scope,
            request,
            granules,
            compute,
            state: Mutex::new(State {
                pool: Some(pool),
                enrolled: false,
                snapshot: 0,
                pin: 0,
                consumed: false,
                owner: 0,
                batch: batch::Batch::default(),
            }),
        });
        let handle = Arc::as_ptr(&factory).cast_mut().cast::<c_void>();
        let Ok(mut live) = registry().lock() else {
            return REJECTED;
        };
        live.insert(handle as usize, factory);
        unsafe {
            out.write(CudaColdPoolBootstrapV1 {
                factory: handle,
                scope,
                request,
                granules,
                compute_factory,
                ..CudaColdPoolBootstrapV1::query()
            })
        };
        0
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_enroll_cuda_cold_pool_v1(
    context: *mut c_void,
    scope: *const NativeMappedScopeV1,
) -> i32 {
    ffi(|| {
        let (Some(factory), Some(scope)) = (lookup(context), unsafe { scope.as_ref() }) else {
            return REJECTED;
        };
        let Ok(mut state) = factory.state.lock() else {
            return REJECTED;
        };
        if *scope != factory.scope
            || state.enrolled
            || !state
                .pool
                .as_ref()
                .is_some_and(NativeColdCudaPool::is_empty)
        {
            return REJECTED;
        }
        state.enrolled = true;
        0
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_release_cuda_cold_pool_v1(
    context: *mut c_void,
    scope: *const NativeMappedScopeV1,
) {
    ffi(|| {
        let Some(scope) = (unsafe { scope.as_ref() }) else {
            return REJECTED;
        };
        let removed = {
            let Ok(mut live) = registry().lock() else {
                return REJECTED;
            };
            let Some(factory) = live
                .get(&(context as usize))
                .filter(|factory| factory.scope == *scope)
            else {
                return REJECTED;
            };
            {
                let Ok(mut state) = factory.state.lock() else {
                    return REJECTED;
                };
                if state.batch.has_dense_pins() {
                    return REJECTED;
                }
                state.enrolled = false;
            }
            live.remove(&(context as usize))
        };
        drop(removed);
        0
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_native_mapped_checkout_v1(
    context: *mut c_void,
    out: *mut NativeMappedCheckoutApiV1,
) -> i32 {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return CHECKOUT_UNSUPPORTED;
        };
        if out.is_null() || !out.is_aligned() {
            return REJECTED;
        }
        if unsafe { std::ptr::addr_of!((*out).struct_size).read() }
            != size_of::<NativeMappedCheckoutApiV1>() as u32
            || unsafe { std::ptr::addr_of!((*out).version).read() }
                != NATIVE_MAPPED_CHECKOUT_V1_VERSION
        {
            return CHECKOUT_UNSUPPORTED;
        }
        let Ok(state) = factory.state.lock() else {
            return REJECTED;
        };
        if !state.enrolled {
            return CHECKOUT_UNSUPPORTED;
        }
        unsafe {
            out.write(NativeMappedCheckoutApiV1 {
                scope: factory.scope,
                context,
                snapshot: Some(snapshot),
                claim: Some(claim),
                run: Some(run),
                unpin: Some(unpin),
                dispose: Some(dispose),
                dense: if factory.compute.is_some() {
                    batch::dense_api()
                } else {
                    Default::default()
                },
                batch: if factory.granules > 1 {
                    batch::api()
                } else {
                    Default::default()
                },
                ..NativeMappedCheckoutApiV1::query()
            })
        };
        0
    })
}

unsafe extern "C" fn snapshot(
    context: *mut c_void,
    request: *const NativeMappedRequestV1,
    out: *mut NativeMappedSnapshotV1,
) -> i32 {
    ffi(|| {
        let (Some(factory), Some(request)) = (lookup(context), unsafe { request.as_ref() }) else {
            return REJECTED;
        };
        if factory.granules != 1 {
            return REJECTED;
        }
        if out.is_null() || !out.is_aligned() {
            return REJECTED;
        }
        let mut state = match factory.state.lock() {
            Ok(state) => state,
            Err(_) => return REJECTED,
        };
        if !state.enrolled
            || state.pin != 0
            || state.owner != 0
            || !state
                .pool
                .as_ref()
                .is_some_and(NativeColdCudaPool::is_empty)
            || request.allocation != factory.request.allocation
            || request.allocation_generation != factory.request.allocation_generation
            || request.offset != 0
            || request.bytes != factory.request.bytes
        {
            return REJECTED;
        }
        let Some(nonce) = state.snapshot_nonce() else {
            return REJECTED;
        };
        unsafe {
            out.write(NativeMappedSnapshotV1 {
                scope: factory.scope,
                nonce,
                mapped_upper_bound: factory.request.bytes,
            });
        }
        0
    })
}

unsafe extern "C" fn claim(
    context: *mut c_void,
    snapshot: *const NativeMappedSnapshotV1,
    out: *mut u64,
) -> i32 {
    ffi(|| {
        let (Some(factory), Some(snapshot)) = (lookup(context), unsafe { snapshot.as_ref() })
        else {
            return REJECTED;
        };
        if out.is_null() || !out.is_aligned() {
            return REJECTED;
        }
        unsafe { out.write(0) };
        if factory.granules != 1 {
            return REJECTED;
        }
        let Ok(mut state) = factory.state.lock() else {
            return REJECTED;
        };
        if !state.enrolled
            || state.pin != 0
            || state.owner != 0
            || !state
                .pool
                .as_ref()
                .is_some_and(NativeColdCudaPool::is_empty)
            || snapshot.scope != factory.scope
            || snapshot.nonce == 0
            || snapshot.nonce != state.snapshot
            || snapshot.mapped_upper_bound != factory.request.bytes
        {
            return REJECTED;
        }
        state.snapshot = 0;
        state.pin = snapshot.nonce;
        state.consumed = false;
        unsafe { out.write(state.pin) };
        0
    })
}

unsafe extern "C" fn run(
    context: *mut c_void,
    pin: u64,
    out: *mut NativeMappedCompletionV1,
) -> i32 {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return REJECTED;
        };
        if factory.granules != 1 || out.is_null() || !out.is_aligned() {
            return REJECTED;
        }
        let mut pool = {
            let Ok(mut state) = factory.state.lock() else {
                return REJECTED;
            };
            if !state.enrolled || pin == 0 || pin != state.pin || state.consumed {
                return REJECTED;
            }
            let Some(pool) = state.pool.take() else {
                return REJECTED;
            };
            state.consumed = true;
            pool
        };
        // The Native host spent the enrolled standing lease before invoking
        // this sole run callback; the backend cannot reserve a second lease.
        let (outcome, mapped_bytes) = match unsafe { pool.commit_funded() } {
            ColdPoolOutcome::Applied { mapped_bytes } => (CHECKOUT_APPLIED, mapped_bytes),
            ColdPoolOutcome::RolledBack(failure) => {
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "Native CUDA cold checkout rolled back: {failure}"
                );
                (CHECKOUT_ROLLED_BACK, 0)
            }
            ColdPoolOutcome::Retained {
                mapped_bytes,
                failure,
            } => {
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "Native CUDA cold checkout retained ownership: {failure}"
                );
                (CHECKOUT_RETAINED, mapped_bytes)
            }
            ColdPoolOutcome::Unknown => (CHECKOUT_UNKNOWN, 0),
        };
        let mut state = factory.state.lock().unwrap_or_else(|p| p.into_inner());
        state.pool = Some(pool);
        state.owner = if outcome == CHECKOUT_ROLLED_BACK {
            0
        } else {
            pin
        };
        unsafe {
            out.write(NativeMappedCompletionV1 {
                outcome,
                mapped_bytes,
                physical_receipt: state.owner,
                reserved: 0,
            });
        }
        0
    })
}

unsafe extern "C" fn unpin(context: *mut c_void, pin: u64) {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return REJECTED;
        };
        let Ok(mut state) = factory.state.lock() else {
            return REJECTED;
        };
        if state.pin == pin {
            state.pin = 0;
            state.batch.plan = None;
        }
        0
    });
}

unsafe extern "C" fn dispose(context: *mut c_void, owner: u64) -> i32 {
    ffi(|| {
        let Some(factory) = lookup(context) else {
            return REJECTED;
        };
        if factory.granules > 1 {
            return batch::settle(&factory, owner, None);
        }
        let mut pool = {
            let Ok(mut state) = factory.state.lock() else {
                return REJECTED;
            };
            if owner == 0 || owner != state.owner || state.pin != 0 {
                return REJECTED;
            }

            let Some(pool) = state.pool.take() else {
                return OWNER_RELEASE_PENDING;
            };
            pool
        };
        let disposed = pool.try_dispose();
        let mut state = factory.state.lock().unwrap_or_else(|p| p.into_inner());
        state.pool = Some(pool);
        if disposed {
            state.owner = 0;
            0
        } else {
            OWNER_RELEASE_PENDING
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_pool_observations_do_not_invalidate_an_unconsumed_snapshot() {
        let mut state = State {
            pool: None,
            enrolled: true,
            snapshot: 0,
            pin: 0,
            consumed: false,
            owner: 0,
            batch: batch::Batch::default(),
        };
        let nonce = state.snapshot_nonce().unwrap();
        assert_eq!(state.snapshot_nonce(), Some(nonce));
        state.snapshot = 0; // a successful claim consumes this snapshot
        assert_ne!(state.snapshot_nonce(), Some(nonce));
    }

    #[test]
    fn cold_pool_rejects_bad_bootstrap_and_does_not_query_ordinary_factories() {
        let mut bootstrap = CudaColdPoolBootstrapV1::query();
        assert_eq!(
            unsafe { nxrt_ep_create_cuda_cold_pool_v1(0, 0, &mut bootstrap) },
            REJECTED
        );
        assert!(bootstrap.factory.is_null());
        bootstrap.version += 1;
        assert_eq!(
            unsafe { nxrt_ep_create_cuda_cold_pool_v1(0, 1, &mut bootstrap) },
            CHECKOUT_UNSUPPORTED
        );
        let mut ordinary = 0_u8;
        let ordinary = (&mut ordinary as *mut u8).cast();
        let mut table = NativeMappedCheckoutApiV1::query();
        assert_eq!(
            unsafe { nxrt_ep_query_native_mapped_checkout_v1(ordinary, &mut table) },
            CHECKOUT_UNSUPPORTED
        );
        assert!(table.run.is_none());
    }
}
