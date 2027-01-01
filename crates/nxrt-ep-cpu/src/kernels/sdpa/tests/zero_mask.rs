use super::*;

#[test]
fn identity_hook_specialization_matches_the_general_epilogue() {
    // (batch, heads, kv_heads, q_seq, kv_seq, head_size, v_head_size)
    let shapes = [
        (2usize, 8usize, 8usize, 5usize, 37usize, 64usize, 64usize),
        (1, 12, 4, 128, 128, 64, 64),
        (3, 6, 3, 7, 71, 33, 17),
        (1, 4, 1, 1, 129, 80, 80),
    ];
    for (si, &(batch, heads, kv_heads, q_seq, kv_seq, dh, dv)) in shapes.iter().enumerate() {
        let q = deterministic_values(batch * heads * q_seq * dh, 0x00A1_0000 + si as u64, 0.8);
        let k = deterministic_values(batch * kv_heads * kv_seq * dh, 0x00A1_1000 + si as u64, 0.8);
        let v = deterministic_values(batch * kv_heads * kv_seq * dv, 0x00A1_2000 + si as u64, 0.8);
        let tensors = SdpaTensors {
            q: &q,
            k: &k,
            v: &v,
            batch,
            num_heads: heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq,
            head_size: dh,
            v_head_size: dv,
        };
        for causal in [false, true] {
            let cfg = SdpaConfig {
                scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
                softcap: None,
                causal,
                past_seq: kv_seq.saturating_sub(q_seq),
                causal_fill: f32::MIN,
            };
            // Prefilled with NaN rather than zero. A dropped write is then
            // unambiguous: it survives as a NaN, and NaN != NaN makes the
            // comparison below fail loudly at the offending element. With
            // zero prefill an unwritten element is indistinguishable from a
            // legitimate `0.0`, and a hole that lands in the same place in
            // both runs cancels out and passes silently — which is how
            // #1685 stayed invisible here while it was live.
            let mut fast = vec![f32::NAN; batch * heads * q_seq * dv];
            let mut general = vec![f32::NAN; batch * heads * q_seq * dv];
            sdpa_f32(&tensors, &cfg, &NoBias, &NoMask, &mut fast, None);
            sdpa_f32(
                &tensors,
                &cfg,
                &OpaqueZeroBias,
                &OpaqueZeroMask,
                &mut general,
                None,
            );
            for (route, out) in [("identity-specialized", &fast), ("general", &general)] {
                if let Some(idx) = out.iter().position(|x| x.is_nan()) {
                    let unwritten = out.iter().filter(|x| x.is_nan()).count();
                    let tile = idx / (q_seq * dv);
                    let row = (idx % (q_seq * dv)) / dv;
                    panic!(
                        "shape {si} causal={causal}: the {route} route left {unwritten} of \
                             {} output elements unwritten; first at index {idx} = \
                             (tile {tile}, row {row}, column {}). Contiguous runs of \
                             `v_head_size` starting on a row boundary mean a dropped GEMM row \
                             partition (see #1685).",
                        out.len(),
                        idx % dv,
                    );
                }
            }
            assert_eq!(
                fast, general,
                "shape {si} causal={causal}: identity specialization diverged"
            );
        }
    }
}

#[test]
fn fully_masked_rows_stay_zero_when_the_fill_is_negative_infinity() {
    // A row that is entirely `-inf` has no defined softmax; the kernel's
    // convention (shared with the scalar oracle and ORT) is to emit zeros.
    // The optimized route has no such convention, so this exercises the guarded fallback.
    struct MaskEverySecondRow;
    impl KeyMask for MaskEverySecondRow {
        fn at(&self, _b: usize, i: usize, _j: usize) -> f32 {
            if i % 2 == 1 { f32::NEG_INFINITY } else { 0.0 }
        }
    }

    let (batch, heads, q_seq, kv_seq, dh) = (2usize, 4usize, 6usize, 13usize, 32usize);
    let q = deterministic_values(batch * heads * q_seq * dh, 0x00B2_0000, 0.7);
    let k = deterministic_values(batch * heads * kv_seq * dh, 0x00B2_1000, 0.7);
    let v = deterministic_values(batch * heads * kv_seq * dh, 0x00B2_2000, 0.7);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads: heads,
        num_kv_heads: heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dh,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(1.0 / (dh as f32).sqrt()),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    let mut y = vec![f32::NAN; batch * heads * q_seq * dh];
    sdpa_f32(&tensors, &cfg, &NoBias, &MaskEverySecondRow, &mut y, None);
    for b in 0..batch {
        for h in 0..heads {
            for i in 0..q_seq {
                let row = &y[(((b * heads + h) * q_seq) + i) * dh..][..dh];
                assert!(
                    row.iter().all(|x| x.is_finite()),
                    "b{b} h{h} row {i} not finite"
                );
                if i % 2 == 1 {
                    assert!(
                        row.iter().all(|x| *x == 0.0),
                        "b{b} h{h} row {i} should be zeroed, got {row:?}"
                    );
                }
            }
        }
    }
}

/// Grain policy is pure and thread-free by design, so its edge cases are
/// checked here rather than inferred from timings.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn sdpa_grain_policy_refuses_splits_that_cannot_pay_for_themselves() {
    // One row is not a threshold judgement: a task is a whole number of
    // rows, so a single row is indivisible however much work it carries.
    assert_eq!(sdpa_rows_per_task(1, usize::MAX / 2), None);
    assert_eq!(sdpa_rows_per_task(0, 4096), None);
    // A degenerate shape (kv_seq == 0) must not divide by zero.
    assert_eq!(sdpa_rows_per_task(1024, 0), None);
    // Enough rows, but the total is below the fan-out floor.
    assert_eq!(sdpa_rows_per_task(8, 64), None);
    const { assert!(MIN_PARALLEL_SDPA_WORK > 8 * 64) };
    // The two cells that regressed on the production grid before the floor
    // was raised: 32 heads x 1 query x 128 keys x 128+128, and 12 heads x
    // 1 query x 1024 keys x 64+64. Both must now stay serial.
    assert_eq!(sdpa_rows_per_task(32, 128 * 256), None);
    assert_eq!(sdpa_rows_per_task(12, 1024 * 128), None);
    // The smallest cell that won: 32 heads x 1 query x 1024 keys.
    assert!(sdpa_rows_per_task(32, 1024 * 256).is_some());
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn sdpa_grain_policy_splits_decode_and_prefill_attention_shapes() {
    // Decode, 32 heads x 1 query against a 2048-deep KV cache at
    // head_size 128: 32 rows, each 2048 * 256 work. Comfortably parallel.
    let per_task = sdpa_rows_per_task(32, 2048 * 256).expect("decode shape should fan out");
    assert_eq!(per_task, 1, "a row this heavy is already a full task");
    // Prefill, 8 heads x 256 queries against 256 keys at head_size 64:
    // many light rows, so the grain has to coarsen.
    let per_task = sdpa_rows_per_task(8 * 256, 256 * 128).expect("prefill shape should fan out");
    assert!(per_task > 1, "light rows must be batched, got {per_task}");
    assert!(
        2048 / per_task >= 2,
        "grain {per_task} leaves fewer than two tasks"
    );
}

/// The policy must not build the native pool, or a decode-scope forward --
/// which routes to the decode pool instead -- would spin up a second one.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn sdpa_grain_policy_answers_the_same_under_forced_serial() {
    // `force_serial` makes `task_runtime::width()` report 1. If the policy
    // consulted it, this would change the answer.
    let free = sdpa_rows_per_task(32, 2048 * 256);
    let forced = {
        let _forced = crate::task_runtime::testing::force_serial();
        sdpa_rows_per_task(32, 2048 * 256)
    };
    assert_eq!(free, forced, "grain policy must not depend on pool width");
    assert!(free.is_some());
}

/// The fan-out repartitions rows but does not reassociate any arithmetic, so
/// it must reproduce the serial result *exactly* -- not within a tolerance.
///
/// A tolerance test would pass just as happily if the split silently
/// corrupted one row in a way that stayed small, and would also pass if the
/// parallel path never ran at all; the counter assertion below closes the
/// second hole.
///
/// Scope, deliberately stated because it is narrower than it looks: the
/// serial control runs the *same* per-row function, so this test falsifies
/// partitioning bugs (overlap, gaps, misordered runs, scratch shared across
/// tasks) and not row-addressing bugs, which would move both arms together.
/// Addressing is covered against an independent oracle by the scalar
/// comparison at the end of each case, and by
/// `sdpa_dispatch_matches_scalar_oracle_across_shapes`. Both falsifiers were
/// checked by hand: disabling the fan-out trips the counter assertion, and
/// corrupting the head decomposition trips the scalar comparison.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn parallel_sdpa_is_bit_identical_to_serial_across_shapes() {
    use std::sync::atomic::Ordering;

    let _serialise = sdpa_fanout_test_guard();
    struct Case {
        name: &'static str,
        batch: usize,
        num_heads: usize,
        num_kv_heads: usize,
        q_seq: usize,
        kv_seq: usize,
        head_size: usize,
        v_head_size: usize,
        cfg: SdpaConfig,
        use_bias: bool,
        use_mask: bool,
    }

    let base = SdpaConfig {
        scale: ScaleMode::PostDot(0.125),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    let cases = [
        Case {
            name: "decode: 32 heads, one query, deep cache",
            batch: 1,
            num_heads: 32,
            num_kv_heads: 32,
            q_seq: 1,
            kv_seq: 1024,
            head_size: 96,
            v_head_size: 96,
            cfg: SdpaConfig {
                causal: true,
                past_seq: 1023,
                ..base
            },
            use_bias: false,
            use_mask: false,
        },
        Case {
            name: "gqa decode: 28 heads over 4 kv heads",
            batch: 1,
            num_heads: 28,
            num_kv_heads: 4,
            q_seq: 1,
            kv_seq: 1536,
            head_size: 64,
            v_head_size: 64,
            cfg: SdpaConfig {
                causal: true,
                past_seq: 1535,
                ..base
            },
            use_bias: false,
            use_mask: true,
        },
        Case {
            name: "prefill: causal, many light rows",
            batch: 2,
            num_heads: 8,
            num_kv_heads: 8,
            q_seq: 96,
            kv_seq: 96,
            head_size: 64,
            v_head_size: 64,
            cfg: SdpaConfig {
                causal: true,
                past_seq: 0,
                ..base
            },
            use_bias: true,
            use_mask: false,
        },
        Case {
            name: "odd heads and tails: 7 heads, prime q_seq/kv_seq, Dv != Dk",
            batch: 3,
            num_heads: 7,
            num_kv_heads: 7,
            q_seq: 29,
            kv_seq: 131,
            head_size: 65,
            v_head_size: 17,
            cfg: SdpaConfig {
                softcap: Some(30.0),
                ..base
            },
            use_bias: true,
            use_mask: true,
        },
        Case {
            name: "split-sqrt scale with bias and mask",
            batch: 2,
            num_heads: 12,
            num_kv_heads: 2,
            q_seq: 9,
            kv_seq: 383,
            head_size: 32,
            v_head_size: 48,
            cfg: SdpaConfig {
                scale: ScaleMode::SplitSqrt(0.0625),
                causal: true,
                past_seq: 5,
                causal_fill: -1.0e30,
                ..base
            },
            use_bias: true,
            use_mask: true,
        },
    ];

    let mut fanned_out = 0usize;
    for case in cases {
        let q_len = case.batch * case.num_heads * case.q_seq * case.head_size;
        let k_len = case.batch * case.num_kv_heads * case.kv_seq * case.head_size;
        let v_len = case.batch * case.num_kv_heads * case.kv_seq * case.v_head_size;
        let y_len = case.batch * case.num_heads * case.q_seq * case.v_head_size;
        let q = deterministic_values(q_len, 0x5D00 + q_len as u64, 1.5);
        let k = deterministic_values(k_len, 0x5E00 + k_len as u64, 1.5);
        let v = deterministic_values(v_len, 0x5F00 + v_len as u64, 0.75);
        let tensors = SdpaTensors {
            q: &q,
            k: &k,
            v: &v,
            batch: case.batch,
            num_heads: case.num_heads,
            num_kv_heads: case.num_kv_heads,
            q_seq: case.q_seq,
            kv_seq: case.kv_seq,
            head_size: case.head_size,
            v_head_size: case.v_head_size,
        };
        let bias = PatternBias {
            q_seq: case.q_seq,
            kv_seq: case.kv_seq,
        };
        let mask = PatternMask {
            q_seq: case.q_seq,
            kv_seq: case.kv_seq,
            fully_masked_query: Some(0),
        };
        let bias_ref: &dyn AttnBias = if case.use_bias { &bias } else { &NoBias };
        let mask_ref: &dyn KeyMask = if case.use_mask { &mask } else { &NoMask };

        let mut serial = vec![f32::NAN; y_len];
        {
            let _forced = crate::task_runtime::testing::force_serial();
            sdpa_f32_simd(&tensors, &case.cfg, bias_ref, mask_ref, &mut serial);
        }

        let before = SDPA_SIMD_TEST_DISPATCHES.load(Ordering::Relaxed);
        let mut parallel = vec![f32::NAN; y_len];
        sdpa_f32_simd(&tensors, &case.cfg, bias_ref, mask_ref, &mut parallel);
        if SDPA_SIMD_TEST_DISPATCHES.load(Ordering::Relaxed) != before {
            fanned_out += 1;
        }

        for (index, (&got, &want)) in parallel.iter().zip(&serial).enumerate() {
            assert!(
                got.to_bits() == want.to_bits(),
                "{}: element {index} differs, parallel {got:?} vs serial {want:?}",
                case.name
            );
        }

        // Independent oracle, because the two arms above share a row body
        // and so agree about any addressing mistake. The scalar route
        // computes the same rows in a different order, so it does not.
        let mut oracle = vec![f32::NAN; y_len];
        sdpa_f32_scalar(&tensors, &case.cfg, bias_ref, mask_ref, &mut oracle, None);
        for (index, (&got, &want)) in parallel.iter().zip(&oracle).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "{}: element {index} disagrees with the scalar oracle, \
                     got {got:?} want {want:?}",
                case.name
            );
        }
    }

    if crate::task_runtime::width() >= 2 {
        assert_eq!(
            fanned_out, 5,
            "only {fanned_out} of 5 shapes fanned out; every case is sized \
                 above the work floor on purpose, so the parity above would be \
                 vacuous for the ones that did not"
        );
    }
}

/// The decode branch of the router is a *different* dispatch from the task
/// runtime one, and no other test enters a decode scope, so without this
/// case the route #1718 is actually about ships untested.
///
/// The shape is chosen so `rows != v_head_size` while `rows * v_head_size`
/// still equals `y.len()`. `decode_parallel_output_row_blocks` guards itself
/// with `debug_assert_eq!(result.len(), row_len * num_rows)`, which is
/// symmetric in its two arguments -- so a `v_head_size <-> rows` swap at the
/// call site would compile *and* pass that assert. Only comparing the values
/// against a serial run catches it.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn parallel_sdpa_under_an_active_decode_scope_matches_serial() {
    use std::sync::atomic::Ordering;

    let _serialise = sdpa_fanout_test_guard();
    // rows = 7 * 37 = 259, v_head_size = 48: distinct, neither a multiple of
    // the other. Work is 259 * 257 * (64 + 48) = 7.45 Mi MACs, above the
    // fan-out floor, so this genuinely dispatches.
    let (batch, heads, kv_heads, q_seq, kv_seq, dh, dv) =
        (1usize, 7usize, 7usize, 37usize, 257usize, 64usize, 48usize);
    let rows = batch * heads * q_seq;
    assert_ne!(rows, dv, "the swap falsifier needs asymmetric extents");

    let q = deterministic_values(batch * heads * q_seq * dh, 0x8100, 0.55);
    let k = deterministic_values(batch * kv_heads * kv_seq * dh, 0x8200, 0.45);
    let v = deterministic_values(batch * kv_heads * kv_seq * dv, 0x8300, 0.35);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads: heads,
        num_kv_heads: kv_heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dv,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(0.125),
        softcap: None,
        causal: true,
        past_seq: kv_seq - q_seq,
        causal_fill: f32::NEG_INFINITY,
    };

    let mut serial = vec![0.0f32; rows * dv];
    {
        let _forced = crate::task_runtime::testing::force_serial();
        sdpa_f32_simd(&tensors, &cfg, &NoBias, &NoMask, &mut serial);
    }

    let before = SDPA_SIMD_DECODE_TEST_DISPATCHES.load(Ordering::Relaxed);
    let (routed_to_decode, decoded) =
        crate::kernels::matmul_nbits::with_decode_pool_scope(true, || {
            let active = crate::kernels::matmul_nbits::decode_pool_active();
            let mut y = vec![0.0f32; rows * dv];
            sdpa_f32_simd(&tensors, &cfg, &NoBias, &NoMask, &mut y);
            (active, y)
        });

    assert_eq!(
        decoded, serial,
        "decode-pool fan-out must be bit-identical to serial"
    );

    // A host too small to build the decode pool falls through to the task
    // runtime; say so rather than passing quietly, because a silent skip
    // here is how the branch stayed uncovered in the first place.
    assert!(
        routed_to_decode,
        "with_decode_pool_scope(true) did not activate a decode pool, so the \
             decode branch was not exercised on this host"
    );
    assert_eq!(
        SDPA_SIMD_DECODE_TEST_DISPATCHES.load(Ordering::Relaxed),
        before + 1,
        "the decode scope must route through decode_parallel_output_row_blocks"
    );
}

/// The score scratch is thread-local, so the process holds one per worker
/// that ever ran this kernel. This drives it from four threads so the xN
/// multiplier is actually observable -- a single-instantiation test cannot
/// see it, which is how the factor goes unmeasured.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn retained_row_scores_are_bounded_per_thread_and_so_bound_the_process() {
    const THREADS: usize = 4;

    fn retained_after(kv_seq: usize) -> usize {
        let (batch, heads, q_seq, dh, dv) = (1usize, 2usize, 3usize, 8usize, 8usize);
        let q = deterministic_values(batch * heads * q_seq * dh, 0x9100, 0.5);
        let k = deterministic_values(batch * heads * kv_seq * dh, 0x9200, 0.5);
        let v = deterministic_values(batch * heads * kv_seq * dv, 0x9300, 0.5);
        let tensors = SdpaTensors {
            q: &q,
            k: &k,
            v: &v,
            batch,
            num_heads: heads,
            num_kv_heads: heads,
            q_seq,
            kv_seq,
            head_size: dh,
            v_head_size: dv,
        };
        let cfg = SdpaConfig {
            scale: ScaleMode::PostDot(0.125),
            softcap: None,
            causal: false,
            past_seq: 0,
            causal_fill: f32::NEG_INFINITY,
        };
        // Drive `row_body` directly rather than through the router: the
        // router would fan these rows onto *other* threads, and then this
        // thread's slot would report nothing.
        let mut y = vec![0.0f32; batch * heads * q_seq * dv];
        for (row, y_row) in y.chunks_mut(dv).enumerate() {
            with_row_scores(|scores| {
                sdpa_simd_row::<false>(
                    row,
                    &tensors,
                    &cfg,
                    &NoBias,
                    &NoMask,
                    0.125,
                    1,
                    scores,
                    y_row,
                    &[],
                );
            });
        }
        retained_row_scores()
    }

    // Under the cap: every thread retains its own buffer, so the process
    // exposure really is per-thread x threads and not one shared buffer.
    let under = MAX_RETAINED_ROW_SCORES / 2;
    let held: Vec<usize> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| scope.spawn(move || retained_after(under)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(held.len(), THREADS);
    for slot in &held {
        assert!(
            *slot >= under,
            "a thread under the cap should retain its scratch, got {slot}"
        );
        assert!(*slot <= MAX_RETAINED_ROW_SCORES, "retained {slot} elements");
    }
    // The multiplier is the point: N threads hold N buffers, not one.
    assert!(held.iter().sum::<usize>() >= THREADS * under);

    // Over the cap: dropped rather than retained, so the ceiling holds
    // however long the context gets.
    let over = MAX_RETAINED_ROW_SCORES + 1024;
    let held_over: Vec<usize> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..THREADS)
            .map(|_| scope.spawn(move || retained_after(over)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for slot in &held_over {
        assert_eq!(*slot, 0, "over-cap scratch must not be retained");
    }

    // The bound this PR actually promises, stated as bytes.
    let ceiling_bytes = THREADS * MAX_RETAINED_ROW_SCORES * size_of::<f32>();
    assert_eq!(ceiling_bytes, THREADS * 32 * 1024);
    let worst = held.iter().chain(held_over.iter()).copied().max().unwrap();
    assert!(worst * size_of::<f32>() * THREADS <= ceiling_bytes);
}

/// A zero-width value head is degenerate but reachable: this route has no
/// non-empty precondition. It must stay the no-op it was, and in particular
/// must not reach `chunk_runs_mut`, which asserts a non-zero chunk.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn zero_width_value_head_is_a_no_op_at_any_size() {
    // Sized well above the fan-out floor on the Q.K side, so only the
    // explicit guard keeps it off the parallel route.
    let (batch, heads, q_seq, kv_seq, dh) = (1usize, 32usize, 1usize, 4096usize, 128usize);
    let q = deterministic_values(batch * heads * q_seq * dh, 0x7100, 0.7);
    let k = deterministic_values(batch * heads * kv_seq * dh, 0x7200, 0.7);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &[],
        batch,
        num_heads: heads,
        num_kv_heads: heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: 0,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(0.25),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    let mut y: Vec<f32> = Vec::new();
    sdpa_f32_simd(&tensors, &cfg, &NoBias, &NoMask, &mut y);
    assert!(y.is_empty());
}

/// Below the grain floor the kernel must stay on the calling thread, so a
/// tiny attention op does not pay a pool wake.
#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn tiny_sdpa_shapes_stay_serial() {
    use std::sync::atomic::Ordering;

    let _serialise = sdpa_fanout_test_guard();
    let (batch, heads, q_seq, kv_seq, dh) = (1usize, 2usize, 1usize, 8usize, 16usize);
    let q = deterministic_values(batch * heads * q_seq * dh, 0x6100, 0.7);
    let k = deterministic_values(batch * heads * kv_seq * dh, 0x6200, 0.7);
    let v = deterministic_values(batch * heads * kv_seq * dh, 0x6300, 0.7);
    let tensors = SdpaTensors {
        q: &q,
        k: &k,
        v: &v,
        batch,
        num_heads: heads,
        num_kv_heads: heads,
        q_seq,
        kv_seq,
        head_size: dh,
        v_head_size: dh,
    };
    let cfg = SdpaConfig {
        scale: ScaleMode::PostDot(0.25),
        softcap: None,
        causal: false,
        past_seq: 0,
        causal_fill: f32::NEG_INFINITY,
    };
    let mut y = vec![f32::NAN; batch * heads * q_seq * dh];
    let before = SDPA_SIMD_TEST_DISPATCHES.load(Ordering::Relaxed);
    sdpa_f32_simd(&tensors, &cfg, &NoBias, &NoMask, &mut y);
    assert_eq!(
        SDPA_SIMD_TEST_DISPATCHES.load(Ordering::Relaxed),
        before,
        "a {kv_seq}-key, {heads}-head shape must not wake a pool"
    );
    assert!(y.iter().all(|value| value.is_finite()));
}
