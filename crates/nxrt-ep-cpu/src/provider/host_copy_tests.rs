use super::{
    HOST_COPY_PARALLEL_MIN_BYTES, PARALLEL_HOST_COPIES, TEST_HOST_COPY_THRESHOLD, copy_host_bytes,
    host_copy_parallel_min_bytes, host_copy_workers,
};
use nxrt_ep_api::{DeviceType, ExecutionProvider};

fn ramp(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i.wrapping_mul(31) ^ (i >> 5)) as u8)
        .collect()
}

/// Force the threshold for this thread only, restoring it afterwards even
/// on panic. Deliberately not the environment variable: `cargo test` runs
/// these on parallel threads, and `set_var` racing another thread's
/// `getenv` is a data race under Rust 2024 as well as a flake source.
fn with_threshold<R>(bytes: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_HOST_COPY_THRESHOLD.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TEST_HOST_COPY_THRESHOLD.with(std::cell::Cell::get));
    TEST_HOST_COPY_THRESHOLD.with(|c| c.set(Some(bytes)));
    f()
}

fn parallel_copies_on_this_thread() -> usize {
    PARALLEL_HOST_COPIES.with(std::cell::Cell::get)
}

/// The whole point: whichever side of the threshold a copy lands on, the
/// destination bytes are identical. A chunking bug that dropped, doubled or
/// misordered a boundary chunk would show here.
#[test]
fn the_parallel_and_serial_copies_produce_identical_bytes() {
    // Sizes that straddle the chunk split awkwardly: primes, one byte over
    // a chunk boundary, and a size that is not a multiple of the worker
    // count.
    for &len in &[
        1usize,
        7,
        4095,
        4096,
        4097,
        1 << 20,
        (1 << 20) + 13,
        3 * (1 << 20) + 1,
    ] {
        let src = ramp(len);
        let mut serial = vec![0u8; len];
        let mut parallel = vec![0u8; len];

        // Both paths are exercised explicitly by moving the threshold, not
        // by hoping `len` lands on either side of it.
        with_threshold(0, || copy_host_bytes(&src, &mut serial));
        let before = parallel_copies_on_this_thread();
        with_threshold(1, || copy_host_bytes(&src, &mut parallel));
        let took_parallel = parallel_copies_on_this_thread() > before;

        // On a single-worker pool the "parallel" arm is the serial path and
        // proves nothing; say so rather than passing vacuously.
        if host_copy_workers() >= 2 {
            assert!(
                took_parallel,
                "threshold 1 did not reach the parallel path at len {len}"
            );
        }
        assert_eq!(serial, src, "serial copy is not the source at len {len}");
        assert_eq!(
            parallel, src,
            "parallel copy diverges from the source at len {len}"
        );
    }
}

/// A falsifier for the calibration, not a restatement of the constant. The
/// in-session ladder (see the constant's docs) measured 2 MiB inputs 3.7x
/// *slower* with threads and 4 MiB inputs 1.4x faster, so the threshold has
/// to land strictly between them. Retuning inside that band is fine;
/// moving outside it has to fail the build.
///
/// This is a compile-time check on purpose: a mis-tuned constant should
/// never get as far as a test run.
const _CALIBRATION_BAND: () = {
    assert!(
        HOST_COPY_PARALLEL_MIN_BYTES > 2 << 20,
        "2 MiB inputs were 3.7x slower parallel in-session; the threshold must exclude them"
    );
    assert!(
        HOST_COPY_PARALLEL_MIN_BYTES <= 4 << 20,
        "4 MiB inputs were 1.4x faster parallel in-session; the threshold must admit them"
    );
};

/// The override parser has to accept what the sweep passes it and reject
/// what it does not, or the ladder that produced the table above measured
/// nothing. Tested on the parser rather than through the environment so it
/// cannot race a concurrently running test.
/// A forced threshold has to actually reach `copy_host_bytes`, or every
/// other test here is measuring the default and proving nothing.
#[test]
fn a_forced_threshold_replaces_the_calibrated_one() {
    with_threshold(12345, || {
        assert_eq!(host_copy_parallel_min_bytes(), 12345);
    });
    assert_eq!(host_copy_parallel_min_bytes(), HOST_COPY_PARALLEL_MIN_BYTES);
}

/// The fan-out is capped at the width the ladder was measured with,
/// regardless of how wide the Rayon pool is.
#[test]
fn the_worker_count_is_capped_at_the_measured_optimum() {
    let workers = host_copy_workers();
    assert!(
        (1..=8).contains(&workers),
        "host copy fan-out {workers} left the measured 1..=8 range"
    );
}

/// A below-threshold copy must decide using size alone.
///
/// `host_copy_workers` calls `rayon::current_num_threads()`, which
/// initialises the global Rayon pool. If the worker query ran before the
/// size gate, every process that binds a graph input would spawn a thread
/// pool - including ones that never run a parallel kernel. CI caught
/// exactly that: a session test binary that had never used Rayon started
/// one, and Miri then reported crossbeam-epoch's teardown as UB.
///
/// This asserts only the observable half of that property: with the
/// threshold at its calibrated value, a small copy is correct and stays
/// serial. It is named for what it observes, not for the ordering - it
/// would still pass with the gates swapped back, because the size gate
/// returns first either way. The
/// ordering itself is enforced by the Miri job, which is the real falsifier
/// and fails if the query moves back above the gate - `cargo test` gives no
/// ordering guarantee, so a process-global "was the pool started" assertion
/// would be answered by whichever other test ran first.
#[test]
fn a_small_copy_stays_serial() {
    let src = ramp(4096);
    let mut dst = vec![0u8; 4096];
    with_threshold(HOST_COPY_PARALLEL_MIN_BYTES, || {
        let before = parallel_copies_on_this_thread();
        copy_host_bytes(&src, &mut dst);
        assert_eq!(
            parallel_copies_on_this_thread(),
            before,
            "a 4 KiB copy took the parallel path"
        );
    });
    assert_eq!(dst, src);
}

/// End-to-end through the EP: a real upload larger than the threshold must
/// land every byte in the destination buffer.
#[test]
fn a_large_upload_through_the_provider_lands_every_byte() {
    let ep = super::CpuExecutionProvider::new().unwrap();
    assert_eq!(ep.device_type(), DeviceType::Cpu);
    let len = (HOST_COPY_PARALLEL_MIN_BYTES) + 4097;
    let src = ramp(len);
    let mut buf = ep.allocate(len, 64).expect("allocate");
    ep.copy_from_host(&src, &mut buf).expect("upload");
    // SAFETY: `buf` is a live host allocation of `len` bytes from this EP.
    let got = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len) };
    assert_eq!(got, &src[..]);
    ep.deallocate(buf).expect("free");
}

/// An upload smaller than the destination must not touch the tail, and one
/// larger than the destination must be rejected rather than overrun it.
#[test]
fn a_short_upload_leaves_the_tail_alone_and_an_oversized_one_is_rejected() {
    let ep = super::CpuExecutionProvider::new().unwrap();
    let cap = 1 << 12;
    let mut buf = ep.allocate(cap, 64).expect("allocate");
    // SAFETY: `buf` is a live host allocation of `cap` bytes.
    unsafe { std::ptr::write_bytes(buf.as_mut_ptr().cast::<u8>(), 0xAB, cap) };
    let src = ramp(cap / 2);
    ep.copy_from_host(&src, &mut buf).expect("short upload");
    // SAFETY: as above.
    let got = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), cap) };
    assert_eq!(&got[..cap / 2], &src[..]);
    assert!(
        got[cap / 2..].iter().all(|&b| b == 0xAB),
        "a short upload overwrote bytes past its own length"
    );
    assert!(ep.copy_from_host(&ramp(cap + 1), &mut buf).is_err());
    ep.deallocate(buf).expect("free");
}
