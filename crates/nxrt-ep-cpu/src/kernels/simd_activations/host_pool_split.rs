use super::*;
use nxrt_ep_api::HostParallel;
use nxrt_ep_api::host_parallel;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

thread_local! {
    /// Indices dispatched through the fake host from *this* thread since
    /// the last reset.
    ///
    /// Thread-local rather than a global atomic for the same reason
    /// `PARALLEL_DISPATCHES` is: the test binary runs these tests
    /// concurrently, and a global counter would let them bump each
    /// other's. The increment happens on whichever thread called
    /// `threaded_host`, which is also the thread that reads it back --
    /// including inside a task, which is what makes the nesting test
    /// work.
    static HOST_INDICES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn dispatched() -> usize {
    HOST_INDICES.with(std::cell::Cell::get)
}

fn reset_dispatched() {
    HOST_INDICES.with(|c| c.set(0));
}

/// Stands in for ORT: runs the indices on four real threads.
///
/// Genuinely concurrent on purpose. A serial stand-in would still prove
/// the arithmetic but not that the ranges are disjoint, which is the part
/// that would corrupt an output tensor if it were wrong.
///
/// # Safety
///
/// Ignores `host`, so any pointer is valid for it.
unsafe fn threaded_host(_host: *mut c_void, total: usize, body: &(dyn Fn(usize) + Sync)) {
    HOST_INDICES.with(|c| c.set(c.get() + total));
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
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

/// A host pool that has been seen running our chunks on its own threads.
static HELPED: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(host_parallel::HOST_HELPED);

/// A host pool that never has, past its opening burst of probes: the
/// kernels should keep the work on their own pool.
static NEVER_HELPED: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new((host_parallel::PROBE_MIN << 16) | host_parallel::PROBE_MIN);

fn fake_host() -> HostParallel {
    // SAFETY: `threaded_host` never dereferences its `host` argument, and
    // the probe cell is a `static`.
    unsafe {
        HostParallel::new(
            core::ptr::null_mut(),
            threaded_host,
            core::ptr::from_ref(&HELPED),
        )
    }
}

/// The same host, but one that has never been seen to help.
fn unhelpful_host() -> HostParallel {
    // SAFETY: as `fake_host`.
    unsafe {
        HostParallel::new(
            core::ptr::null_mut(),
            threaded_host,
            core::ptr::from_ref(&NEVER_HELPED),
        )
    }
}

/// Long enough to be split, and deliberately not a multiple of the chunk
/// size, so the final chunk is short.
const N: usize = 5 * HOST_MIN_LEN + 37;

fn probe(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (i as f32 / 991.0).sin() * 24.0 + (i % 7) as f32 * 1e-7 - 3.0)
        .collect()
}

/// Asserts the host split computes exactly what one call would.
fn assert_same(name: &str, run: impl Fn(&[f32], &mut [f32]) + Sync) {
    let x = probe(N);
    let mut want = vec![0.0f32; N];
    serial_scope(|| run(&x, &mut want));

    reset_dispatched();
    let mut got = vec![0.0f32; N];
    host_parallel::scope(fake_host(), || run(&x, &mut got));
    assert!(
        dispatched() > 1,
        "{name}: the host pool was never asked to split anything"
    );

    for (i, (&w, &g)) in want.iter().zip(&got).enumerate() {
        assert_eq!(
            w.to_bits(),
            g.to_bits(),
            "{name}: element {i} differs (whole {w:e}, host-split {g:e})"
        );
    }
}

#[test]
fn unary_kernels_match_the_unsplit_result() {
    assert_same("native_silu", super::super::activations::silu_f32_slice);
    assert_same("tanh", tanh_f32_slice);
    assert_same("sqrt", sqrt_f32_slice);
    assert_same("sigmoid", sigmoid_f32_slice);
    assert_same("exp", exp_f32_slice);
    assert_same("erf", erf_f32_slice);
    assert_same("erf_gelu", erf_gelu_f32_slice);
    assert_same("tanh_gelu", tanh_gelu_f32_slice);
    assert_same("quick_gelu", |x, y| quick_gelu_f32_slice(x, y, 1.702));
}

#[test]
fn bias_kernels_match_the_unsplit_result() {
    for width in [1usize, 3, 11, 4096, 4099] {
        let bias: Vec<f32> = (0..width).map(|i| (i as f32) * 0.013 - 0.4).collect();
        assert_same("tanh_gelu_bias", |x, y| {
            tanh_gelu_bias_f32_slice(x, &bias, width, y)
        });
        assert_same("erf_gelu_bias", |x, y| {
            erf_gelu_bias_f32_slice(x, &bias, width, y)
        });
    }
}

/// The point of the whole change: with a host pool installed we must not
/// also start our own.
#[test]
fn the_rayon_pool_is_not_used_when_a_host_is_installed() {
    if rayon::current_num_threads() < 2 {
        eprintln!("skipped: single-threaded rayon pool cannot show the difference");
        return;
    }
    let x = probe(N);
    let mut y = vec![0.0f32; N];

    reset_dispatched();
    host_parallel::scope(fake_host(), || tanh_f32_slice(&x, &mut y));
    let host_indices = dispatched();

    assert!(host_indices > 1, "the host pool was not used");
    assert_eq!(
        host_indices,
        host_chunk_len(N).expect("N is long enough to split").1,
        "every chunk should have been dispatched exactly once"
    );
}

/// `write_f32_staged_in_place` must equal one whole-slice out-of-place
/// call bit for bit, serially, on the host pool, and at Rayon scale.
#[test]
fn staged_in_place_writer_matches_out_of_place() {
    let sizes = [
        1usize,
        SIMD_MIN_LEN - 1,
        STAGE_CHUNK + SIMD_MIN_LEN - 1,
        // Two stages: the second reads source after the first writeback.
        STAGE_CHUNK + SIMD_MIN_LEN,
        HOST_MIN_LEN + 1,
        PAR_MIN_LEN + 37,
    ];
    // Miri perturbs transcendental results randomly, so it checks the
    // pointer protocol with an exact kernel instead.
    let kernel: fn(&[f32], &mut [f32]) = if cfg!(miri) {
        |x, y| {
            for (y, x) in y.iter_mut().zip(x) {
                *y = x * 0.5 - 1.0;
            }
        }
    } else {
        tanh_f32_slice
    };
    for n in sizes {
        if cfg!(miri) && n > STAGE_CHUNK + SIMD_MIN_LEN {
            continue;
        }
        let x = probe(n);
        let mut want = vec![0.0f32; n];
        serial_scope(|| kernel(&x, &mut want));
        let mut got = x.clone();
        // SAFETY: `got` holds `n` initialized f32s and is not borrowed.
        unsafe { write_f32_staged_in_place(got.as_mut_ptr(), n, kernel) };
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "in-place tanh n={n}"
        );
        #[cfg(not(miri))]
        if n >= HOST_MIN_LEN {
            let mut got = x.clone();
            reset_dispatched();
            host_parallel::scope(fake_host(), || {
                // SAFETY: as above.
                unsafe { write_f32_staged_in_place(got.as_mut_ptr(), n, kernel) };
            });
            assert!(dispatched() > 1, "in-place n={n} must use the host pool");
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(g, w)| g.to_bits() == w.to_bits()),
                "host-pool in-place tanh n={n}"
            );
        }
    }
}

/// Staged uninitialized writers (`write_f32_staged_uninit` and
/// `write_mapped_rows!`) must preserve the host-pool 64K split, merge
/// undersized `< SIMD_MIN_LEN` trailing tasks before dispatch, and remain
/// bit-identical to `serial_scope` at both host and Rayon scales.
#[test]
#[cfg(not(miri))]
fn staged_uninit_writers_use_host_pool_and_merge_short_tails() {
    // 1. Flat staged writer at `HOST_MIN_LEN + 1` (1-element remainder) on host pool.
    let n_flat = HOST_MIN_LEN + 1;
    let mut x_flat = probe(n_flat);
    x_flat[n_flat - 1] = -20.0;
    let mut want_flat = vec![0.0f32; n_flat];
    serial_scope(|| sigmoid_f32_slice(&x_flat, &mut want_flat));

    let mut got_flat = vec![std::mem::MaybeUninit::<f32>::uninit(); n_flat];
    reset_dispatched();
    host_parallel::scope(fake_host(), || {
        write_f32_staged_uninit(&x_flat, &mut got_flat, sigmoid_f32_slice);
    });
    assert!(
        dispatched() > 1,
        "flat staged writer must use host pool at 64K+"
    );
    let got_flat: Vec<f32> = got_flat
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    for (i, (&g, &w)) in got_flat.iter().zip(&want_flat).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "flat host mismatch at {i}");
    }

    // 2. Row staged writer (`width = 4096, 64 rows` -> 262,144 elements) on host pool.
    let width_big = 4096usize;
    let n_big = width_big * 64;
    let x_big = probe(n_big);
    let bias_big: Vec<f32> = (0..width_big).map(|i| (i as f32) * 0.001 - 0.5).collect();
    let mut want_big = vec![0.0f32; n_big];
    serial_scope(|| erf_gelu_bias_f32_slice(&x_big, &bias_big, width_big, &mut want_big));

    let mut got_big = vec![std::mem::MaybeUninit::<f32>::uninit(); n_big];
    let shape_big = [64, width_big];
    let strides_big = [width_big as i64, 1];
    let mut view_big = TensorMut::new(
        nxrt_ep_api::DevicePtrMut(got_big.as_mut_ptr().cast()),
        nxrt_ir::DataType::Float32,
        &shape_big,
        &strides_big,
        nxrt_ir::DeviceId::cpu(),
    );
    reset_dispatched();
    host_parallel::scope(fake_host(), || {
        write_mapped_rows!(
            "BiasGelu",
            &mut view_big,
            &x_big,
            width_big,
            &[crate::dtype::slice_byte_range(&bias_big)],
            |s, d| erf_gelu_bias_f32_slice(s, &bias_big, width_big, d),
        )
        .unwrap();
    });
    assert!(
        dispatched() > 1,
        "row staged writer must use host pool at 256K"
    );
    let got_big: Vec<f32> = got_big
        .into_iter()
        .map(|s| unsafe { s.assume_init() })
        .collect();
    for (i, (&g, &w)) in got_big.iter().zip(&want_big).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "row host mismatch at {i}");
    }

    // 3. `StagedRanges` never leaves an undersized `< SIMD_MIN_LEN` tail
    //    at parallel scale for flat (`1_048_577`) or narrow rows (`width = 7`, `1_048_607`).
    let flat_ranges = StagedRanges::new(PAR_MIN_LEN + 1, PAR_MIN_CHUNK);
    let flat_items: Vec<_> = (0..flat_ranges.count)
        .map(|i| flat_ranges.range(i))
        .collect();
    assert!(flat_items.iter().all(|&(_, len)| len >= SIMD_MIN_LEN));
    assert_eq!(
        flat_items.iter().map(|&(_, len)| len).sum::<usize>(),
        PAR_MIN_LEN + 1
    );

    let width_narrow = 7usize;
    let n_narrow = 1_048_607usize; // 149_801 * 7, leaves 7-elem tail without merge
    assert_eq!(n_narrow % width_narrow, 0);
    let row_chunk = par_chunk_len_rows(n_narrow, width_narrow, 4).unwrap();
    let row_ranges = StagedRanges::new(n_narrow, row_chunk);
    let row_items: Vec<_> = (0..row_ranges.count).map(|i| row_ranges.range(i)).collect();
    assert!(row_items.iter().all(|&(start, len)| {
        len >= SIMD_MIN_LEN && start % width_narrow == 0 && len % width_narrow == 0
    }));
    assert_eq!(
        row_items.iter().map(|&(_, len)| len).sum::<usize>(),
        n_narrow
    );
}

/// A kernel reached from inside a host task is already on a host thread.
/// Splitting again would nest a pool inside the pool we were handed.
#[test]
fn a_nested_split_stays_serial() {
    // Long enough for the *rayon* path to fire, which is the one the
    // `in_host_task` guard exists to stop: a shorter slice would stay
    // serial with the guard deleted and the test could not fail.
    const NESTED: usize = PAR_MIN_LEN + 4099;
    let x = probe(NESTED);
    let mut y = vec![0.0f32; NESTED];
    host_parallel::scope(fake_host(), || {
        fake_host().run(2, &|_| {
            assert!(host_parallel::in_host_task());
            let before = dispatched();
            let rayon_before = parallel_dispatches();
            let mut inner = vec![0.0f32; NESTED];
            tanh_f32_slice(&x, &mut inner);
            assert_eq!(
                dispatched(),
                before,
                "a kernel inside a host task dispatched to the host again"
            );
            assert_eq!(
                parallel_dispatches(),
                rayon_before,
                "a kernel inside a host task dispatched to rayon"
            );
        });
        tanh_f32_slice(&x, &mut y);
    });
}

/// Below the gate the slice stays whole even with a host installed: the
/// dispatch would cost more than the work it hands out.
#[test]
fn a_short_slice_is_not_dispatched() {
    let n = HOST_MIN_LEN - 8;
    let x = probe(n);
    let mut y = vec![0.0f32; n];
    reset_dispatched();
    host_parallel::scope(fake_host(), || tanh_f32_slice(&x, &mut y));
    assert_eq!(dispatched(), 0, "{n} elements should have stayed whole");

    let mut want = vec![0.0f32; n];
    serial_scope(|| tanh_f32_slice(&x, &mut want));
    assert!(want.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// A host pool that has never been seen doing our work is not using the
/// machine, so ours may. Borrowing a single ORT thread instead measured
/// 2-9x slower over 1-4 Mi at `intra_op = 1`, so this is worth asserting.
#[test]
fn an_unhelpful_host_is_not_borrowed() {
    if rayon::current_num_threads() < 2 {
        eprintln!("skipped: single-threaded rayon pool cannot show the difference");
        return;
    }
    let n = 2 * PAR_MIN_LEN;
    let x = probe(n);
    let mut y = vec![0.0f32; n];
    reset_dispatched();
    let before = parallel_dispatches();
    // Past the opening burst with nothing to show for it, which is the
    // steady state for a session whose host pool has no workers.
    NEVER_HELPED.store(
        (host_parallel::PROBE_MIN << 16) | host_parallel::PROBE_MIN,
        std::sync::atomic::Ordering::Relaxed,
    );
    host_parallel::scope(unhelpful_host(), || tanh_f32_slice(&x, &mut y));
    assert_eq!(
        dispatched(),
        0,
        "an unhelpful host pool was borrowed anyway"
    );
    assert_eq!(
        parallel_dispatches() - before,
        1,
        "the work should have gone to our own pool instead"
    );

    let mut want = vec![0.0f32; n];
    serial_scope(|| tanh_f32_slice(&x, &mut want));
    assert!(want.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// `serial_scope` has to keep suppressing the split on the host path too,
/// or the f16/bf16 sandwich picks its measured regression back up.
#[test]
fn serial_scope_still_suppresses_the_split() {
    let x = probe(N);
    let mut y = vec![0.0f32; N];
    reset_dispatched();
    host_parallel::scope(fake_host(), || {
        serial_scope(|| tanh_f32_slice(&x, &mut y));
    });
    assert_eq!(dispatched(), 0);
}

/// The host chunk policy is pure, so sweep it over lengths and widths this
/// machine's memory could not hold, and assert the invariants the kernels
/// depend on: whole vectors, never below the vector threshold, and — for
/// the bias kernels — never a cut through the middle of a row.
#[test]
fn host_chunk_policy_holds_across_lengths() {
    for len in [
        0,
        1,
        8,
        HOST_MIN_CHUNK - 1,
        HOST_MIN_CHUNK,
        HOST_MIN_CHUNK + 1,
        HOST_MIN_LEN - 1,
        HOST_MIN_LEN,
        HOST_MIN_LEN + 1,
        PAR_MIN_CHUNK,
        PAR_MIN_LEN,
        N,
        1 << 26,
        (1 << 26) + 13,
        usize::MAX / 2,
    ] {
        if let Some((chunk, count)) = host_chunk_len(len) {
            assert!(chunk < len, "chunk {chunk} !< len {len}");
            assert_eq!(chunk % 8, 0, "chunk {chunk} is not a whole vector");
            assert!(len >= HOST_MIN_LEN, "split below the gate");
            assert!(chunk >= HOST_MIN_CHUNK, "chunk {chunk} is too short");
            assert!(chunk >= SIMD_MIN_LEN, "chunk {chunk} would go scalar");
            assert_eq!(count, len.div_ceil(chunk));
            assert!(
                (count - 1) * chunk < len,
                "chunk {chunk} x {count} would dispatch an empty range"
            );
            assert!(count <= MAX_HOST_CHUNKS, "{count} chunks is past the cap");
        }
        for width in [1usize, 3, 8, 64, 4099, PAR_MIN_LEN] {
            if let Some((chunk, count)) = host_chunk_len_rows(len, width) {
                assert!(chunk < len, "rows: chunk {chunk} !< len {len}");
                assert_eq!(chunk % width, 0, "rows: chunk {chunk} cuts width {width}");
                assert!(len >= HOST_MIN_LEN, "rows: split below the gate");
                assert!(
                    chunk >= HOST_MIN_CHUNK.min(len),
                    "rows: chunk {chunk} short"
                );
                assert_eq!(count, len.div_ceil(chunk));
                assert!((count - 1) * chunk < len, "rows: empty final range");
            }
        }
        assert_eq!(host_chunk_len_rows(len, 0), None, "width 0 must not split");
        if len < HOST_MIN_LEN {
            assert_eq!(host_chunk_len(len), None, "{len} is below the gate");
        }
    }
}
