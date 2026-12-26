//! Fan-outs for kernels that can be reached from inside an explicit Rayon pool.
//!
//! The rule is the one [`crate::kernels::in_explicit_rayon_pool`]
//! already encodes for most kernels: a caller running on a Rayon worker it
//! installed (a bounded decode pool, a NUMA node pool, or a test pinning its
//! width) already owns the threads, so the fan-out joins that pool rather than
//! waking a second one beside it. Every other caller uses
//! [`crate::task_runtime`], which also hands the work to ORT's intra-op pool
//! inside a plugin compute call.
//!
//! Task-runtime tasks run under [`task_runtime::StandardFpModeGuard`], the
//! floating-point mode Rayon's own workers always have. ORT's pool threads can
//! carry FTZ/DAZ (`SetGlobalDenormalAsZero`), and moving a fan-out off Rayon
//! must not change its arithmetic by landing on them.

use crate::task_runtime::{self, Backend};

/// Which executor served a fan-out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// The caller's explicit Rayon pool.
    ExplicitRayon,
    /// [`crate::task_runtime`], with the backend it chose.
    TaskRuntime(Backend),
}

/// Runs `body(task)` for every `task` in `0..count` and blocks until all have
/// finished.
pub(crate) fn index_tasks<F>(count: usize, body: F) -> Route
where
    F: Fn(usize) + Sync + Send,
{
    if crate::kernels::in_explicit_rayon_pool() {
        use rayon::prelude::*;
        (0..count).into_par_iter().for_each(body);
        return Route::ExplicitRayon;
    }
    Route::TaskRuntime(task_runtime::for_each_range(count, 1, |start, end| {
        let _fp = task_runtime::StandardFpModeGuard::enter();
        for task in start..end {
            body(task);
        }
    }))
}

/// Runs `body(chunk_index, chunk)` over `data.chunks_mut(chunk)` and blocks
/// until every chunk has been visited exactly once.
///
/// `min_chunks_per_task` bounds the task runtime's partition from below; an
/// explicit Rayon pool keeps Rayon's own adaptive split.
///
/// # Panics
///
/// Panics if `chunk` is zero.
pub(crate) fn chunks_mut<T, F>(
    data: &mut [T],
    chunk: usize,
    min_chunks_per_task: usize,
    body: F,
) -> Route
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    chunks_mut_init(
        data,
        chunk,
        min_chunks_per_task,
        || (),
        |_, index, piece| body(index, piece),
    )
}

/// [`chunks_mut`] with per-task state: `init()` runs once per task (once per
/// Rayon job on an explicit pool) and `body` borrows its result, for setup too
/// costly to repeat per chunk, such as a trace span.
///
/// # Panics
///
/// Panics if `chunk` is zero.
pub(crate) fn chunks_mut_init<T, S, I, F>(
    data: &mut [T],
    chunk: usize,
    min_chunks_per_task: usize,
    init: I,
    body: F,
) -> Route
where
    T: Send,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut [T]) + Sync + Send,
{
    assert!(chunk > 0, "fan-out chunk size must be greater than zero");
    if crate::kernels::in_explicit_rayon_pool() {
        use rayon::prelude::*;
        data.par_chunks_mut(chunk)
            .enumerate()
            .for_each_init(init, |state, (index, piece)| body(state, index, piece));
        return Route::ExplicitRayon;
    }
    Route::TaskRuntime(task_runtime::chunk_runs_mut(
        data,
        chunk,
        min_chunks_per_task,
        |first, run| {
            let _fp = task_runtime::StandardFpModeGuard::enter();
            let mut state = init();
            for (offset, piece) in run.chunks_mut(chunk).enumerate() {
                body(&mut state, first + offset, piece);
            }
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn index_tasks_visits_every_task_once_on_both_routes() {
        let explicit = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for in_pool in [false, true] {
            let hits: Vec<AtomicUsize> = (0..97).map(|_| AtomicUsize::new(0)).collect();
            let run = || {
                index_tasks(hits.len(), |task| {
                    hits[task].fetch_add(1, Ordering::Relaxed);
                })
            };
            let route = if in_pool {
                explicit.install(run)
            } else {
                run()
            };
            assert_eq!(
                matches!(route, Route::ExplicitRayon),
                in_pool,
                "route {route:?} for in_pool={in_pool}"
            );
            assert!(hits.iter().all(|hit| hit.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn chunks_mut_covers_a_ragged_tail_on_both_routes() {
        let explicit = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for in_pool in [false, true] {
            let mut data = vec![0usize; 1003];
            let run = |data: &mut [usize]| {
                chunks_mut(data, 10, 1, |index, piece| {
                    for (offset, value) in piece.iter_mut().enumerate() {
                        *value += index * 10 + offset + 1;
                    }
                })
            };
            let route = if in_pool {
                explicit.install(|| run(&mut data))
            } else {
                run(&mut data)
            };
            assert_eq!(matches!(route, Route::ExplicitRayon), in_pool);
            assert!(
                data.iter().enumerate().all(|(i, &v)| v == i + 1),
                "every element written once with its global index"
            );
        }
    }

    /// Sets flush-to-zero (and, on x86_64, denormals-are-zero) on the calling
    /// thread, as ORT does to its pool threads under `SetGlobalDenormalAsZero`.
    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn flush_denormals_on_this_thread() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: reads and writes only this thread's MXCSR control bits.
        unsafe {
            let mut mxcsr = 0u32;
            std::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack, preserves_flags));
            let flushing = mxcsr | (1 << 15) | (1 << 6);
            std::arch::asm!("ldmxcsr [{}]", in(reg) &flushing, options(nostack, preserves_flags));
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: reads and writes only this thread's FPCR control bits.
        unsafe {
            let fpcr: u64;
            std::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
            let flushing = fpcr | (1 << 24);
            std::arch::asm!("msr fpcr, {}", in(reg) flushing, options(nomem, nostack, preserves_flags));
        }
    }

    /// Stands in for an ORT pool whose threads flush denormals: two fresh
    /// threads with flushing enabled run every index.
    ///
    /// # Safety
    ///
    /// Ignores `host`, so any pointer is valid for it.
    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    unsafe fn flushing_host(
        _host: *mut std::ffi::c_void,
        total: usize,
        body: &(dyn Fn(usize) + Sync),
    ) {
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    flush_denormals_on_this_thread();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= total {
                            break;
                        }
                        body(index);
                    }
                });
            }
        });
    }

    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    #[test]
    fn host_tasks_keep_subnormals_on_denormal_flushing_threads() {
        use nxrt_ep_api::host_parallel::{self, HostParallel};

        // SAFETY: `flushing_host` never dereferences `host`; a null probe
        // selects the host without probing it.
        let host =
            unsafe { HostParallel::new(std::ptr::null_mut(), flushing_host, std::ptr::null()) };
        let subnormal = f32::from_bits(1);
        let mut rows = vec![f32::NAN; 4099];
        let flushing_tasks = AtomicUsize::new(0);
        let note_mode = || {
            if !task_runtime::caller_has_standard_fp_mode() {
                flushing_tasks.fetch_add(1, Ordering::Relaxed);
            }
        };
        let (row_route, index_route) = host_parallel::scope(host, || {
            let row_route = chunks_mut(&mut rows, 16, 1, |_, piece| {
                note_mode();
                for value in piece {
                    *value = std::hint::black_box(subnormal) + 0.0;
                }
            });
            let index_route = index_tasks(64, |_| note_mode());
            (row_route, index_route)
        });

        let multi_core = std::thread::available_parallelism().map_or(1, |n| n.get()) > 1;
        let expected = Route::TaskRuntime(if multi_core {
            Backend::Host
        } else {
            Backend::Serial
        });
        assert_eq!((row_route, index_route), (expected, expected));
        assert_eq!(
            flushing_tasks.load(Ordering::Relaxed),
            0,
            "a task ran with the host thread's flush-to-zero mode"
        );
        assert!(
            rows.iter().all(|value| value.to_bits() == 1),
            "every row is written, and subnormal arithmetic is exact"
        );
    }
}
