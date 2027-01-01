use super::*;

// Test helper used only by MLAS/aarch64-gated tests; unused in the default
// (non-mlas) build, so suppress dead_code there rather than duplicating the
// callers' cfg matrix on the helper.

pub(super) const SPMD_PARITY_CHILD_ENV: &str = "NXRT_SPMD_PARITY_CHILD";

pub(super) const SPMD_PARITY_MARKER: &str = "NXRT_SPMD_PARITY_BYTES=";

pub(super) fn real_int4_decode_fixture_bytes() -> Vec<u8> {
    let (n, k, block_size) = (1024usize, 1024usize, 32usize);
    let blocks = k / block_size;
    let packed = PackedInt4Weight {
        values: (0..n * blocks * (block_size / 2))
            .map(|index| {
                let low = ((index * 13 + 3) & 0xf) as u8;
                let high = ((index * 7 + 11) & 0xf) as u8;
                low | (high << 4)
            })
            .collect(),
        scales: (0..n * blocks)
            .map(|index| 0.000_5 + (index % 29) as f32 * 0.000_031_25)
            .collect(),
    };
    let mut activation: Vec<f32> = (0..k)
        .map(|index| ((index * 37 % 257) as f32 - 128.0) * 0.007_812_5)
        .collect();
    let dot_kernel = selected_dot_kernel();
    let mut bytes = Vec::with_capacity(6 * n * std::mem::size_of::<f32>());

    with_decode_pool_scope(true, || {
        for op in 0..6usize {
            let mut output = vec![0.0f32; n];
            int4_matmul_m1(
                &activation,
                &packed,
                &mut output,
                k,
                n,
                block_size,
                dot_kernel,
            );
            for value in &output {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            for (index, value) in activation.iter_mut().enumerate() {
                *value =
                    output[index] * 0.125 + ((op * 17 + index * 5) % 31) as f32 * 0.000_976_562_5;
            }
        }
    });
    bytes
}

pub(super) fn compact_nbits_decode_fixture_bytes() -> Vec<u8> {
    let (k, n, block) = (33usize, 17usize, 16usize);
    let blocks = k.div_ceil(block);
    let mut kernel = test_kernel(k, n, block);
    kernel.bits = 2;
    kernel.set_constant_inputs(&[false, true, true]);
    let a = Owned::f32(&[1, k], &vec![0.25; k]);
    let b = Owned::u8(&[n, blocks, block / 4], &vec![0x39; n * blocks * block / 4]);
    let scales = Owned::f32(&[n, blocks], &vec![0.125; n * blocks]);
    let mut output = Owned::zeros_f32(&[1, n]);
    with_decode_pool_scope(true, || {
        let placement = spmd_decode_active().is_some() || numa_decode_active().is_some();
        let before = SPMD_TEST_DISPATCHES.load(Ordering::Relaxed);
        let persistent = spmd_decode_active().is_some();
        kernel
            .execute_prepared(
                &[a.view(), b.view(), scales.view()],
                &mut [output.view_mut()],
            )
            .unwrap();
        assert_eq!(
            kernel.native_packs.packed_nbits_weight.get().is_some(),
            placement
        );
        assert_eq!(
            SPMD_TEST_DISPATCHES.load(Ordering::Relaxed) - before,
            usize::from(persistent)
        );
        if placement {
            let cached = kernel.native_packs.packed_nbits_weight.get().unwrap();
            assert_ne!(cached.weight.values.as_ptr(), b.view().data_ptr::<u8>());
        }
    });
    output.bytes
}

pub(super) fn refused_dense_decode_fixture_bytes() -> Vec<u8> {
    let (k, n, block) = (33usize, 17usize, 16usize);
    let blocks = k.div_ceil(block);
    let (_, resources) = governed_dense_resources(0, k * n * 4);
    let mut kernel =
        MatMulNBitsFactory::new(resources, crate::backend::CpuBackend::from_env().unwrap())
            .create(&governed_dense_node(k, n, 4, block), &[])
            .unwrap();
    kernel.set_constant_inputs(&[false, true, true, true, true]);
    let a = Owned::f32(&[1, k], &vec![0.25; k]);
    let b = Owned::u8(&[n, blocks, block / 2], &vec![0x3c; n * blocks * block / 2]);
    let scales = Owned::f32(&[n, blocks], &vec![0.0625; n * blocks]);
    let groups = Owned::i32(&[k], &vec![0; k]);
    let mut output = Owned::zeros_f32(&[1, n]);
    let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
    with_decode_pool_scope(true, || {
        let persistent = spmd_decode_active().is_some();
        let before = SPMD_TEST_DISPATCHES.load(Ordering::Relaxed);
        concrete
            .execute_prepared(
                &[
                    a.view(),
                    b.view(),
                    scales.view(),
                    TensorView::absent(DataType::Uint8),
                    groups.view(),
                ],
                &mut [output.view_mut()],
            )
            .unwrap();
        assert_eq!(
            SPMD_TEST_DISPATCHES.load(Ordering::Relaxed) - before,
            usize::from(persistent),
            "a refused dense grant must use the active decode scheduler, not the ambient Rayon pool"
        );
    });
    let concrete = kernel.as_any().downcast_ref::<MatMulNBitsKernel>().unwrap();
    assert_eq!(
        concrete.dense_weights.activity().1,
        0,
        "refused fixture must not build the dense weight"
    );
    output.bytes
}

/// Portable, deterministic decode-worker count for the SPMD parity children.
///
/// The invariant this test exercises is that persistent-SPMD row-sharding is
/// byte-identical to the flat path across an **odd** worker count (an uneven
/// remainder split), for every sequential int4 op. The worker count itself is
/// otherwise semantically irrelevant, so it must be chosen to keep that
/// invariant true on *every* platform while never oversubscribing the host:
///
/// * **Odd** and `>= 3` on any host with `>= 3` logical CPUs, so the uneven
///   sharding path (`worker_row_segments` remainder) is always covered.
/// * **Never greater than the host's logical CPU count**, so the children do
///   not spawn more busy-waiting decode/rayon threads than there are cores.
///   The previous hard-coded `31` grossly oversubscribed constrained CI
///   runners; on the native Windows ARM64 runner that intermittently faulted
///   the whole test binary with `STATUS_ACCESS_VIOLATION` (0xC0000005) — a
///   flaky, environment-level crash (ThreadSanitizer finds no data race, and
///   macOS arm64 / Windows x64 / Linux never reproduce it).
/// * **Capped at 15** so even a many-core host keeps the thread pressure
///   bounded and the sub-second parity run fast.
///
/// Because the value never exceeds `available_parallelism()`, the pool's
/// worker count is *not* clamped down (unlike the old `min(31, cores)`, whose
/// effective parity depended on the runner's core-count parity), so the
/// odd-worker coverage is deterministic per host instead of luck-of-the-draw.
pub(super) fn parity_worker_count() -> usize {
    let available = available_parallelism().max(1);
    // Largest odd count that does not exceed the host core count.
    let host_odd = if available.is_multiple_of(2) {
        available.saturating_sub(1)
    } else {
        available
    };
    host_odd.clamp(1, 15)
}

pub(super) fn parity_child_output(persistent: bool) -> Vec<u8> {
    parity_child_output_mode(if persistent {
        SpmdParityMode::On
    } else {
        SpmdParityMode::Off
    })
}

/// Prefix of the stage breadcrumb a pool-building child leaves behind.
///
/// A #1745 report says the child faulted and nothing else. The child's
/// stdout carries a result marker, so the log distinguishes "finished" from
/// "did not finish" -- but between process start and that one line the
/// child builds a pool, runs a kernel, encodes bytes and then tears the
/// pool down, and a fault anywhere in that span produces the same report.
/// "Crashed doing the work" and "crashed at exit after the work" are
/// different bugs with different fixes, and today's output cannot separate
/// them.
///
/// It is worth being explicit that the missing detail was never *printed
/// and lost*, because that is the natural suspicion when a child dies on a
/// pipe. It is not what happens: Rust's stdout is a `LineWriter` on every
/// platform, so a newline-terminated `println!` has already reached the
/// pipe before the fault. Checked rather than assumed -- a child that
/// writes one newline-terminated line, one unterminated `print!` and one
/// flushed stderr line and then `abort()`s under `Command::output()`
/// delivers the first and the third and loses only the unterminated
/// fragment. So the gap is that nothing is emitted between "started" and
/// "produced the result", which is what these breadcrumbs fill.
///
/// They go to **stderr**, and that is deliberate rather than stylistic.
/// Both readers of these children key on stdout *by content*:
/// [`is_environmental_access_violation_crash`] treats the result marker's
/// presence as "the child produced its result", and
/// [`parity_child_output_mode`] scans stdout lines for the parity payload.
/// Extra stdout lines are therefore a change to two lanes' red/green
/// semantics; extra stderr lines are not, provided they never contain
/// `panicked at` or `assertion`, which are the only two strings that
/// classifier reads out of stderr. That constraint is asserted in
/// [`a_stage_breadcrumb_is_invisible_to_the_crash_classifier`].
pub(super) const CHILD_STAGE_MARKER: &str = "NXRT_CHILD_STAGE:";

/// Record how far a pool-building child got, so the next fault says where.
///
/// Best-effort by construction, like [`record_environmental_retry`]: a
/// diagnostic must never be the thing that fails a test, so the write and
/// the flush both discard their errors.
pub(super) fn record_child_stage(site: &str, stage: &str) {
    use std::io::Write;
    let mut err = std::io::stderr();
    let _ = writeln!(err, "{}", child_stage_line(site, stage));
    let _ = err.flush();
}

/// The exact text [`record_child_stage`] writes.
///
/// Split out so the wording can be asserted against the crash classifier
/// without spawning anything: what matters about a breadcrumb is not only
/// that it is emitted but that emitting it does not reclassify the fault it
/// is describing.
pub(super) fn child_stage_line(site: &str, stage: &str) -> String {
    format!("{CHILD_STAGE_MARKER} site={site} stage={stage}")
}

/// Stop and join the process-wide decode pool before a child process exits.
///
/// The pool lives in a module-level `static`, which Rust never `Drop`s, so
/// without this the child's workers are still spinning or parked on
/// `Arc<SharedState>` while the process tears itself down. On Windows that
/// is a genuine hazard rather than a tidiness point: `ExitProcess`
/// terminates every other thread at an arbitrary instruction, including one
/// holding a CRT or heap lock that exit-time cleanup then takes.
///
/// This is not a new theory. [`affinity_defer_routing_child`] already ends
/// this way and its comment names the same `STATUS_ACCESS_VIOLATION` on
/// native Windows ARM64 as the reason. The two other children that build
/// the same pool -- the parity child and the realized-width child -- never
/// got the same treatment, and #1745 is reported against exactly those.
/// Applying the existing remedy to them is the cheapest way to find out
/// whether it is the same bug.
///
/// A no-op for a child that built no pool, so the `off` parity arm pays
/// nothing.
///
/// **Where to call it.** In the two children that never had a teardown it
/// goes *after* the result marker, so that a crash inside our own teardown
/// is reported rather than retried away -- a bug in this code is not a
/// flaky runner. That ordering is only load-bearing for the realized-width
/// child, whose parent runs
/// [`is_environmental_access_violation_crash`] and retries: with the marker
/// already on stdout the crash reads as non-environmental and spends no
/// retries. [`parity_child_output_mode`] has no retry at all -- it asserts
/// `status.success()` directly -- so its teardown crashes were always going
/// to be reported; the same ordering is used there for consistency rather
/// than because it changes the verdict.
/// [`affinity_defer_routing_child`] keeps its existing marker-last order:
/// flipping it would change the red/green semantics of a lane that is
/// currently green, on a platform this workspace cannot execute, to test a
/// hypothesis that is not yet confirmed. Its `pools-stopped` breadcrumb
/// answers the same question without touching the verdict.
pub(super) fn quiesce_pools_for_child_exit(site: &str) {
    crate::decode_spmd::shutdown_pools();
    record_child_stage(site, "pools-stopped");
}
