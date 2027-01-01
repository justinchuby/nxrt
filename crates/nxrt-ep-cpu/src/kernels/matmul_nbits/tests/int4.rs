use super::*;

/// The `m > 1` nibble driver is production-reachable (the gate admits
/// `m <= INT4_NIBBLE_MAX_ROWS`), but every route test above uses `m = 1`,
/// and the pre-existing multi-row tests all have `k_blocks <= 3` -- so the
/// four-block tile, the nested column split and zero points were never
/// exercised together off the single-row path. This case does all three at
/// once: `k_blocks = 8` (two full tiles), asymmetric zero points, and `n`
/// wide enough to make the column split reachable.
///
/// It asserts bit-identity with the same rows run one at a time through the
/// `m = 1` path, which is the stronger claim available here: both call
/// `int4_nibble_row`, and `parallel_columns` only partitions the output
/// range, so any per-output difference would be a real defect rather than a
/// reassociation. The `m = 1` path is itself pinned against the `f64`
/// oracle by `the_packed_nibble_route_stays_inside_the_accuracy_4_envelope`.
///
/// The *route* half is derived from the dispatch predicate rather than
/// pinned to the nibble route, because `uses_vnni_int4_direct()` refuses
/// that route on a VNNI host and GitHub's x86 pools mix generations. The
/// bit-identity half is not gated: both drivers resolve the same route as
/// each other on any host, so the comparison is meaningful everywhere and
/// skipping it would delete the numeric check on the newest hardware.
///
/// Scope, stated because bit-identity tests invite overclaiming: comparing
/// the two drivers is blind to any defect in the code they share, so this
/// covers row dispatch, chunking and the column split *only*. Mutating the
/// tile's `hadd` tree (swapping two lanes, so block dots meet the wrong
/// scales) leaves it green and is caught by the `f64` envelope test
/// instead. Mutating the row chunking (every row reading row 0's
/// activation) is caught here and by nothing else.
#[test]
fn the_packed_nibble_route_agrees_row_by_row_above_one_row() {
    let _probe = lock_dispatch_probe();
    if !int4_nibble::supported(32) {
        return;
    }
    let (m, k, n, block_size) = (4usize, 256usize, 96usize, 32usize);
    let blocks = k / block_size;
    let packed: Vec<u8> = (0..n * blocks * (block_size / 2))
        .map(|i| ((i * 2654435761usize) % 251) as u8)
        .collect();
    let scales: Vec<f32> = (0..n * blocks)
        .map(|i| 0.01 + ((i * 40503usize) % 97) as f32 / 4000.0)
        .collect();
    let zero_points: Vec<u8> = (0..n * blocks.div_ceil(2))
        .map(|i| ((i * 2246822519usize) % 253) as u8)
        .collect();
    let activations: Vec<f32> = (0..m * k)
        .map(|i| ((i * 22695477usize) % 1000) as f32 / 500.0 - 1.0)
        .collect();

    let expected: Vec<f32> = (0..m)
        .flat_map(|row| {
            run_decode_case_zp(
                &activations[row * k..(row + 1) * k],
                &packed,
                &scales,
                &zero_points,
                n,
                block_size,
                Some(4),
            )
        })
        .collect();

    let zero_point_shape = [n * blocks.div_ceil(2)];
    let (mut graph, node) = model_node(
        &[m, k],
        &[n, blocks, block_size / 2],
        &[n, blocks],
        Some(&zero_point_shape),
        &[m, n],
        k,
        n,
        block_size,
    );
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("accuracy_level".into(), Attribute::Int(4));
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let a = Owned::f32(&[m, k], &activations);
    let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
    let s = Owned::f32(&[n, blocks], &scales);
    let z = Owned::u8(&zero_point_shape, &zero_points);
    let mut y = Owned::zeros_f32(&[m, n]);
    reset_int4_routes();
    kernel
        .execute_prepared(
            &[a.view(), b.view(), s.view(), z.view()],
            &mut [y.view_mut()],
        )
        .unwrap();
    // Derived, not pinned. The nibble branch is gated on
    // `!dot_kernel.uses_vnni_int4_direct()`, so a VNNI host refuses it and
    // falls to the expanded-int8 route. Asserting `1` unconditionally made
    // this test pass or fail on the *generation of the runner* that picked
    // up the job -- see the `half_prefill_gebp` case for the same defect.
    //
    // The int4-direct branch is not the alternative here: this fixture has
    // zero points, and `supports_int4_direct` is false whenever
    // `has_zero_points`. So both this `m > 1` driver and the `m = 1` rows
    // it is compared against take the *same* route as each other on any
    // host, and the bit-identity assertion below stays meaningful
    // everywhere. Only the route identity varies, so only it is derived.
    let expects_nibble = !selected_dot_kernel().uses_vnni_int4_direct();
    let (nibble, _) = int4_routes();
    assert_eq!(
        nibble,
        usize::from(expects_nibble),
        "the m = {m} case took {nibble} packed-nibble run(s); this host \
             (VNNI int4-direct: {}) should take {}",
        !expects_nibble,
        usize::from(expects_nibble)
    );
    assert_eq!(
        y.to_f32(),
        expected,
        "the multi-row driver must agree bit-for-bit with the same rows run singly"
    );
}

#[test]
fn matmulnbits_accuracy4_block32_partial_k_m1_matches_fp32_reference() {
    let _probe = lock_dispatch_probe();
    run_accuracy4_case(1, 45, 9, 32);
}

#[test]
fn matmulnbits_accuracy4_block128_partial_k_batched_matches_fp32_reference() {
    let _probe = lock_dispatch_probe();
    run_accuracy4_case(3, 141, 7, 128);
}

/// Regression for the shared zero-copy activation descriptor:
/// a contiguous host `f32` activation is passed straight through to the GEMV /
/// MLAS kernels without the old per-call `to_dense_compute_f32` copy. A
/// strided (non-contiguous) `f32` view of the *same* logical values still
/// takes the admitted workspace conversion path. The kernel output MUST be
/// byte-for-byte identical between the borrowed and copied activation for both
/// the `m == 1` decode and `m > 1` batched/prefill routes; otherwise the
/// borrow shortcut changed numerics.
#[test]
fn matmulnbits_activation_borrow_matches_strided_copy_bit_exact() {
    let _probe = lock_dispatch_probe();
    for &(m, k, n, block_size) in &[(1usize, 128usize, 16usize, 32usize), (4, 96, 8, 32)] {
        let a_values: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
            .collect();
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
            .collect();
        let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
        let (graph, node) = accuracy4_model(m, k, n, block_size);
        let model = Model::new(&graph);
        let blocks = k.div_ceil(block_size);
        let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
        let scales_t = Owned::f32(&[n, blocks], &scales);

        // Contiguous f32 activation -> zero-copy borrow path.
        let a_contig = Owned::f32(&[m, k], &a_values);
        let kernel = CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 1)
            .unwrap();
        let mut y_borrow = Owned::zeros_f32(&[m, n]);
        kernel
            .execute_prepared(
                &[a_contig.view(), b.view(), scales_t.view()],
                &mut [y_borrow.view_mut()],
            )
            .unwrap();

        // Same values exposed as a NON-contiguous view (padded row stride) ->
        // forces conversion into the admitted activation region.
        let pad = 3usize;
        let mut padded = vec![0.0f32; m * (k + pad)];
        for r in 0..m {
            padded[r * (k + pad)..r * (k + pad) + k].copy_from_slice(&a_values[r * k..r * k + k]);
        }
        let a_strided =
            Owned::f32(&[m, k + pad], &padded).with_view(&[m, k], &[(k + pad) as i64, 1]);
        assert!(
            !a_strided.view().is_contiguous(),
            "strided activation must be non-contiguous to exercise the copy path"
        );
        let kernel = CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 1)
            .unwrap();
        let mut y_copy = Owned::zeros_f32(&[m, n]);
        kernel
            .execute_prepared(
                &[a_strided.view(), b.view(), scales_t.view()],
                &mut [y_copy.view_mut()],
            )
            .unwrap();

        assert_eq!(
            y_borrow.bytes, y_copy.bytes,
            "borrowed vs copied activation diverged (m={m}, k={k}, n={n}, block={block_size})"
        );
    }
}

#[test]
fn matmulnbits_accuracy4_m1_asymmetric_matches_fp32_reference() {
    let _probe = lock_dispatch_probe();
    for &(k, n, block_size) in &[(256usize, 96usize, 32usize), (256, 64, 64), (128, 8, 128)] {
        let m = 1;
        let a_values: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
            .collect();
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
            .collect();
        let (packed, scales, zps, _) = quantize(&weights, n, k, block_size, true);
        let zps = zps.expect("asymmetric quantization must emit zero points");
        let dequantized = dequantize_reference(&packed, &scales, Some(&zps), n, k, block_size);
        let expected = reference(&a_values, &dequantized, m, k, n);

        let blocks = k.div_ceil(block_size);
        let (mut graph, node) = model_node(
            &[m, k],
            &[n, blocks, block_size / 2],
            &[n, blocks],
            Some(&[n, blocks.div_ceil(2)]),
            &[m, n],
            k,
            n,
            block_size,
        );
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("accuracy_level".into(), Attribute::Int(4));
        let model = Model::new(&graph);
        let kernel = CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 1)
            .unwrap();
        let a = Owned::f32(&[m, k], &a_values);
        let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
        let scales_owned = Owned::f32(&[n, blocks], &scales);
        let zero_points = Owned::u8(&[n, blocks.div_ceil(2)], &zps);
        let mut y = Owned::zeros_f32(&[m, n]);
        kernel
            .execute_prepared(
                &[a.view(), b.view(), scales_owned.view(), zero_points.view()],
                &mut [y.view_mut()],
            )
            .unwrap();
        assert_int8_close(&y.to_f32(), &expected);
    }
}

#[test]
fn matmulnbits_fp32_activation_is_more_accurate_than_accuracy4() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (16, 2, 16);
    let mut weights_nk = vec![0i8; n * k];
    weights_nk[0] = 1;
    weights_nk[1] = 7;
    weights_nk[2] = -6;
    weights_nk[k] = 1;
    let mut packed = vec![0x88u8; n * block_size / 2];
    for (output, weights) in weights_nk.chunks_exact(k).enumerate() {
        for (depth, &weight) in weights.iter().enumerate() {
            let q = (weight + 8) as u8;
            let byte = &mut packed[output * block_size / 2 + depth / 2];
            if depth.is_multiple_of(2) {
                *byte = (*byte & 0xf0) | q;
            } else {
                *byte = (*byte & 0x0f) | (q << 4);
            }
        }
    }
    let scales = vec![1.0; n];
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);

    // max_abs=127 makes the accuracy-4 activation scale exactly 1.0. Thus
    // 0.49 rounds to 0 and 0.51 rounds to 1: the exact margin
    // 7*0.49 - 6*0.51 = +0.37 becomes -6 after activation quantization.
    let mut activations = vec![0.0; k];
    activations[..3].copy_from_slice(&[127.0, 0.49, 0.51]);
    let expected = reference(&activations, &dequantized, 1, k, n);
    let absent = run_decode_case(&activations, &packed, &scales, n, block_size, None);
    let level1 = run_decode_case(&activations, &packed, &scales, n, block_size, Some(1));
    let level4 = run_decode_case(&activations, &packed, &scales, n, block_size, Some(4));

    assert_close(&absent, &expected);
    assert_close(&level1, &expected);
    assert!(absent[0].total_cmp(&absent[1]).is_gt());
    assert!(level1[0].total_cmp(&level1[1]).is_gt());
    assert!(level4[1].total_cmp(&level4[0]).is_gt());
    let fp32_error = absent
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f32::max);
    let accuracy4_error = level4
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f32::max);
    assert!(
        accuracy4_error > fp32_error + 1.0,
        "accuracy-4 error {accuracy4_error} must materially exceed fp32 error {fp32_error}"
    );

    let mut on_grid = vec![0.0; k];
    on_grid[..3].copy_from_slice(&[127.0, 1.0, 1.0]);
    let on_grid_expected = reference(&on_grid, &dequantized, 1, k, n);
    assert_close(
        &run_decode_case(&on_grid, &packed, &scales, n, block_size, Some(4)),
        &on_grid_expected,
    );
}

/// The packed-nibble kernel reduces activation precision, so it is gated on
/// `accuracy_level = 4` and must be **structurally** unreachable below it.
///
/// `accuracy_level` 0 and 1 mean "the implementation's choice" and "fp32"
/// respectively; ONNX defines neither as licence to quantize activations to
/// int8. This asserts the route counter, not a tolerance, because a
/// tolerance would pass for a route that merely happened to be accurate on
/// one fixture.
///
/// Mutation check: widening the route's `self.accuracy_level == 4` to
/// `>= 0`, or deleting the term, fails every `accuracy_level` row here.
#[test]
fn the_packed_nibble_route_is_unreachable_below_accuracy_4() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (128, 8, 32);
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 37) as f32 - 18.0) / 9.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 13 % 41) as f32 - 20.0) / 11.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    for level in [None, Some(0), Some(1), Some(2), Some(3)] {
        reset_int4_routes();
        let _ = run_decode_case(&activations, &packed, &scales, n, block_size, level);
        assert_eq!(
            int4_routes(),
            (0, 0),
            "accuracy_level={level:?} reached an accuracy-4 int4 route"
        );
    }
}

/// The route the packed-nibble kernel is supposed to take, taken -- and the
/// expanded-`i8` route it replaces, not taken.
///
/// Skipped where the host has a direct int4 kernel (VNNI/SDOT), which keeps
/// priority and is a different route entirely.
///
/// Mutation check: disabling the branch fails the first assertion. Note
/// that the route's `int4_nibble::supported(..)` term is *not* mutation-
/// testable from here: node validation already rejects a `block_size` that
/// is not a power of two or is below 16, so at the route that term is
/// load-bearing only for the runtime AVX2 detection, which an AVX2 host
/// cannot exercise negatively. The block-size half of `supported` is
/// covered directly by `int4_nibble::unsupported_block_sizes_are_refused`.
#[test]
fn accuracy4_decode_takes_the_packed_nibble_route() {
    let _probe = lock_dispatch_probe();
    if selected_dot_kernel().supports_int4_direct(32, false) || !int4_nibble::supported(32) {
        return;
    }
    let n = 8;
    for (k, block_size) in [(128usize, 16usize), (128, 32), (256, 64), (256, 128)] {
        let activations: Vec<f32> = (0..k)
            .map(|i| ((i * 11 % 37) as f32 - 18.0) / 9.0)
            .collect();
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i * 13 % 41) as f32 - 20.0) / 11.0)
            .collect();
        let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
        reset_int4_routes();
        let _ = run_decode_case(&activations, &packed, &scales, n, block_size, Some(4));
        assert_eq!(
            int4_routes(),
            (1, 0),
            "k={k} block_size={block_size} did not take the packed-nibble route"
        );
    }
}

/// Steady-state decode must not repack per `Run`, and concurrent sessions
/// sharing one constant weight must fill the cache exactly once.
///
/// The route counters are thread-local, so each session asserts its own
/// dispatches: every one of its runs took the packed-nibble route and none
/// fell through to the expanded-`i8` one. The cache pointer is compared
/// across sessions, which is what "packed once" actually means.
///
/// Mutation check: taking the `owned_weight` arm unconditionally (i.e.
/// prepacking per call rather than through the `OnceLock`) leaves the cache
/// empty and fails the pointer assertion.
#[test]
fn concurrent_decode_sessions_share_one_packed_nibble_prepack() {
    let _probe = lock_dispatch_probe();
    if selected_dot_kernel().supports_int4_direct(32, false) || !int4_nibble::supported(32) {
        return;
    }
    // With the `mlas` feature and no native int8 dot, MLAS SQNBit CompInt8
    // takes accuracy-4 decode for a *constant* weight before this route is
    // reached -- the same precedence
    // `matmulnbits_accuracy4_prepack_reuses_selected_weight_format`
    // documents. The shipped artifact is MLAS-free
    // (`default_artifacts_are_mlas_free`), so the route under test is the
    // one production takes; here it simply is not the route being run.

    const RUNS: usize = 8;
    let (k, n, block_size) = (256usize, 16usize, 32usize);
    let blocks = k / block_size;
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 37) as f32 - 18.0) / 9.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 13 % 41) as f32 - 20.0) / 11.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let a = &Owned::f32(&[1, k], &activations);
    let b = &Owned::u8(&[n, blocks, block_size / 2], &packed);
    // Half scales require a prepared f32 copy. Contiguous f32 wire inputs
    // deliberately borrow instead and need not populate a cache; their
    // pointer/ownership guards live in the compact_nbits_wire_* tests.
    let scales = &Owned::f16(&[n, blocks], &scales);

    let mut reference = accuracy4_kernel(k, n, block_size);
    reference.set_constant_inputs(&[false, true, true]);
    let mut y = Owned::zeros_f32(&[1, n]);
    reference
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    let expected = y.to_f32();

    for sessions in [1usize, 2, 4] {
        let mut kernel = accuracy4_kernel(k, n, block_size);
        kernel.set_constant_inputs(&[false, true, true]);
        let kernel = &kernel;
        let observed: Vec<(usize, Vec<f32>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..sessions)
                .map(|_| {
                    scope.spawn(move || {
                        reset_int4_routes();
                        let mut seen = 0usize;
                        let mut out = Vec::new();
                        for _ in 0..RUNS {
                            let mut y = Owned::zeros_f32(&[1, n]);
                            kernel
                                .execute_prepared(
                                    &[a.view(), b.view(), scales.view()],
                                    &mut [y.view_mut()],
                                )
                                .unwrap();
                            out = y.to_f32();
                            seen = prepack_cache_ptr(kernel)
                                .expect("a decode run must leave the weight cache populated")
                                as usize;
                        }
                        assert_eq!(
                            int4_routes(),
                            (RUNS, 0),
                            "sessions={sessions}: a session did not take the \
                                 packed-nibble route on every run"
                        );
                        (seen, out)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a decode session must not panic"))
                .collect()
        });
        let settled =
            prepack_cache_ptr(kernel).expect("the weight cache must be populated") as usize;
        for (seen, out) in &observed {
            assert_eq!(
                *seen, settled,
                "sessions={sessions}: a session decoded against a different prepack"
            );
            assert_eq!(
                out, &expected,
                "sessions={sessions}: concurrent decode changed the result"
            );
        }
        assert!(
            kernel.native_packs.int8_weight.get().is_none(),
            "sessions={sessions}: the expanded-i8 weight was built as well"
        );
        assert!(
            cached_dense_weight(kernel).is_none(),
            "sessions={sessions}: the f32 expansion was built as well"
        );
    }
}

/// The packed-nibble route must land within the same accuracy envelope the
/// route it replaces does, at every block size and with and without an
/// explicit zero-point tensor.
///
/// The bound is against the **fp32** dequantized reference, not against the
/// other int8 route, because the two quantize the activation differently
/// (signed vs the `+128` offset spelling) and are not expected to agree bit
/// for bit. What must hold is that neither is worse than int8 activation
/// quantization allows.
#[test]
fn the_packed_nibble_route_stays_inside_the_accuracy_4_envelope() {
    let _probe = lock_dispatch_probe();
    if !int4_nibble::supported(32) {
        return;
    }
    let n = 8;
    for (k, block_size) in [
        (128usize, 16usize),
        (128, 32),
        (256, 64),
        (256, 128),
        (100, 32),
    ] {
        for asymmetric in [false, true] {
            let activations: Vec<f32> = (0..k)
                .map(|i| ((i * 7 % 53) as f32 - 26.0) / 13.0)
                .collect();
            let weights: Vec<f32> = (0..n * k)
                .map(|i| ((i * 13 % 41) as f32 - 20.0) / 11.0)
                .collect();
            let (packed, scales, zero_points, dequantized) =
                quantize(&weights, n, k, block_size, asymmetric);
            let expected = reference(&activations, &dequantized, 1, k, n);
            let got = match &zero_points {
                Some(points) => run_decode_case_zp(
                    &activations,
                    &packed,
                    &scales,
                    points,
                    n,
                    block_size,
                    Some(4),
                ),
                None => run_decode_case(&activations, &packed, &scales, n, block_size, Some(4)),
            };
            let magnitude = expected.iter().fold(0.0f32, |a, b| a.max(b.abs()));
            for (index, (got, want)) in got.iter().zip(&expected).enumerate() {
                let tolerance = magnitude * 0.05 + 1.0e-2;
                assert!(
                    (got - want).abs() <= tolerance,
                    "k={k} block_size={block_size} asymmetric={asymmetric} \
                         output={index} got={got} want={want} tolerance={tolerance}"
                );
            }
        }
    }
}

#[test]
fn matmulnbits_accuracy4_prepack_reuses_selected_weight_format() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (45, 5, 32);
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 37) as f32 - 18.0) / 9.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 13 % 41) as f32 - 20.0) / 11.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let mut kernel = accuracy4_kernel(k, n, block_size);
    kernel.set_constant_inputs(&[false, true, true]);
    let a = Owned::f32(&[1, k], &activations);
    let b = Owned::u8(&[n, 2, 16], &packed);
    let scales = Owned::f16(&[n, 2], &scales);
    let mut y = Owned::zeros_f32(&[1, n]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    let direct_int4 = selected_dot_kernel().supports_int4_direct(block_size, false);
    let cached =
        prepack_cache_ptr(&kernel).expect("selected accuracy-4 weight cache must be populated");
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    let reused =
        prepack_cache_ptr(&kernel).expect("selected accuracy-4 weight cache must be reused");
    assert_eq!(reused, cached);
    assert!(cached_dense_weight(&kernel).is_none());
    // On a host whose hand int8 decode has no native dot product, MLAS
    // SQNBit CompInt8 owns accuracy-4 decode instead (see
    // `hand_int8_decode_has_native_dot`). The invariant under test -- one
    // weight format, chosen once and reused, never the f32 expansion --
    // holds either way; only *which* cache holds it differs.

    assert_eq!(
        kernel.native_packs.packed_int4_weight.get().is_some()
            || kernel.native_packs.packed_kai_qsi4_weight.get().is_some(),
        direct_int4
    );
    // Without a direct int4 kernel the fallback is one of two formats, and
    // which one is a property of the host: where the packed-nibble AVX2
    // kernel applies it keeps the wire layout at 0.5 B/weight, and only
    // otherwise is the weight expanded to a whole `i8` each. Exactly one
    // must be built -- building both would mean the route was decided twice.
    let nibble = int4_nibble::supported(block_size);
    assert_eq!(
        kernel.native_packs.packed_nbits_weight.get().is_some(),
        !direct_int4 && nibble,
        "the packed-nibble cache must be populated exactly when its route runs"
    );
    assert_eq!(
        kernel.native_packs.int8_weight.get().is_some(),
        !direct_int4 && !nibble,
        "the expanded int8 weight must only be built when nothing cheaper applies"
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn matmulnbits_arm64_kai_qsi4_block128_qwen_shapes_match_reference() {
    let _probe = lock_dispatch_probe();

    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let block_size = 128usize;
    // Dispatch selects the KAI SDOT route only where production enables it:
    // `arm64_kai_sdot_direct_enabled` is off on macOS/iOS. Assert the
    // documented policy rather than unconditional support. The kernel
    // numerics below are exercised by *direct* calls, not by dispatch, so
    // they still run everywhere `dotprod` is present.
    assert_eq!(
        selected_dot_kernel().supports_int4_direct(block_size, false),
        DotKernel::arm64_kai_sdot_direct_enabled(),
        "int4-direct dispatch support must follow the documented per-OS KAI policy"
    );
    for &(k, n) in &[
        (1000usize, 257usize), // K and N tails.
        (1024, 1024),          // attention/output projection.
        (1024, 3072),          // gate/up projection.
        (2048, 1024),          // grouped attention projection.
        (3072, 1024),          // FFN down projection.
    ] {
        let activations: Vec<f32> = (0..k)
            .map(|i| ((i * 17 % 127) as f32 - 63.0) / 50.0)
            .collect();
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i * 31 % 251) as f32 - 125.0) / 50.0)
            .collect();
        let (packed, scales, _, dequantized) = quantize(&weights, n, k, block_size, false);
        let kai_weight =
            prepack_kai_sdot_from_bytes(&packed, scales.clone(), None, n, k, 4, block_size);
        let mut scalar = vec![0.0f32; n];
        let mut dot = vec![0.0f32; n];
        kai_sdot_matmul_m1(
            &activations,
            &kai_weight,
            &mut scalar,
            k,
            n,
            block_size,
            DotKernel::Scalar,
        );
        kai_sdot_matmul_m1(
            &activations,
            &kai_weight,
            &mut dot,
            k,
            n,
            block_size,
            selected_dot_kernel(),
        );
        assert_close(&dot, &scalar);
        let expected = reference(&activations, &dequantized, 1, k, n);
        assert_qai8dxp_close(&dot, &expected);

        let blocks = k.div_ceil(block_size);
        let mut kernel = accuracy4_kernel(k, n, block_size);
        kernel.set_constant_inputs(&[false, true, true]);
        let a = Owned::f32(&[1, k], &activations);
        let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
        let scales = Owned::f32(&[n, blocks], &scales);
        let mut y = Owned::zeros_f32(&[1, n]);
        kernel
            .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
            .unwrap();
        let used_kai = kernel.native_packs.packed_kai_qsi4_weight.get().is_some();

        // Whether a fast int4 route exists at all is per-OS policy:
        // production disables KAI SDOT on macOS/iOS
        // (`arm64_kai_sdot_direct_enabled`). Only demand one where the
        // policy provides one; the kernel numerics above are direct calls
        // and ran regardless.
        let kai_dispatch_enabled = DotKernel::arm64_kai_sdot_direct_enabled();
        assert!(
            used_kai || false || !kai_dispatch_enabled,
            "aarch64 bits=4/block128 decode reached neither MLAS QNBit nor KAI SDOT for K={k} N={n}",
        );
        assert!(
            kernel.native_packs.int8_weight.get().is_none() || !kai_dispatch_enabled,
            "block-128 direct int4 path must bypass the int8 prepack fallback"
        );
        if used_kai {
            assert_close(&y.to_f32(), &dot);
        } else {
            // No fast route by policy (macOS/iOS). Whatever generic
            // accuracy_level = 4 path runs must still track the f32 oracle
            // to CompInt8 tolerance.
            assert_qai8dxp_close(&y.to_f32(), &expected);
        }
    }
}

#[test]
fn n16_sdot_int4_block128_asymmetric_matches_int8_and_f32_reference() {
    let _probe = lock_dispatch_probe();
    for &(k, n) in &[
        (1024usize, 1024usize),
        (1024, 3072),
        (1000, 257), // K and N tails.
    ] {
        let block_size = 128usize;
        let blocks = k.div_ceil(block_size);
        let blob = block_size / 2;
        let mut packed = vec![0u8; n * blocks * blob];
        let mut scales = vec![0.0f32; n * blocks];
        let mut zero_points = vec![0u8; n * blocks.div_ceil(2)];
        for output in 0..n {
            for packed_block in 0..blocks.div_ceil(2) {
                zero_points[output * blocks.div_ceil(2) + packed_block] =
                    if (output + packed_block).is_multiple_of(2) {
                        39
                    } else {
                        217
                    };
            }
            for block in 0..blocks {
                scales[output * blocks + block] =
                    0.003 + ((output * 17 + block * 13) % 19) as f32 * 0.0007;
                for offset in 0..block_size {
                    let byte = &mut packed[(output * blocks + block) * blob + offset / 2];
                    let q = ((output * 31 + block * 17 + offset * 7) & 0x0f) as u8;
                    if offset.is_multiple_of(2) {
                        *byte = (*byte & 0xf0) | q;
                    } else {
                        *byte = (*byte & 0x0f) | (q << 4);
                    }
                }
            }
        }
        assert!(
            zero_points.contains(&39) && zero_points.contains(&217),
            "fixture must cover real Qwen-style packed qzero bytes 39..217"
        );
        let activations: Vec<f32> = (0..k)
            .map(|i| ((i * 19 % 251) as f32 - 125.0) / 80.0)
            .collect();
        let n16 = prepack_n16_sdot_from_bytes(
            &packed,
            scales.clone(),
            Some(&zero_points),
            n,
            k,
            4,
            block_size,
        );
        let mut n16_out = vec![0.0f32; n];
        let before_n16 = N16_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed);
        n16_sdot_matmul_m1(
            &activations,
            &n16,
            &mut n16_out,
            k,
            n,
            block_size,
            DotKernel::Scalar,
        );

        let kernel = accuracy4_kernel(k, n, block_size);
        let b = Owned::u8(&[n, blocks, blob], &packed);
        let scales_t = Owned::f32(&[n, blocks], &scales);
        let zps_t = Owned::u8(&[n, blocks.div_ceil(2)], &zero_points);
        let int8_weight = kernel
            .prepack_int8_weight(&b.view(), &scales_t.view(), Some(&zps_t.view()))
            .unwrap();
        let mut int8_out = vec![0.0f32; n];
        int8_matmul(
            &activations,
            &int8_weight,
            &mut int8_out,
            1,
            k,
            n,
            block_size,
            DotKernel::Scalar,
        );
        assert_close(&n16_out, &int8_out);
        // Positive proof the counter is wired, which the dispatch-side
        // equality in the route test cannot give on a lane where the
        // route is excluded.
        assert!(
            N16_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed) > before_n16,
            "n16_sdot_matmul_m1 must increment its own counter when it runs"
        );

        let dequantized =
            dequantize_reference(&packed, &scales, Some(&zero_points), n, k, block_size);
        let f32_reference = reference(&activations, &dequantized, 1, k, n);
        assert_int8_close(&n16_out, &f32_reference);
    }
}

#[test]
fn kai_sdot_qsi4_block128_asymmetric_qwen_shapes_match_reference() {
    let _probe = lock_dispatch_probe();
    for &(k, n) in &[
        (1024usize, 1024usize),
        (1024, 3072),
        (1000, 257), // K and N tails.
    ] {
        let block_size = 128usize;
        let blocks = k.div_ceil(block_size);
        let blob = block_size / 2;
        let mut packed = vec![0u8; n * blocks * blob];
        let mut scales = vec![0.0f32; n * blocks];
        let mut zero_points = vec![0u8; n * blocks.div_ceil(2)];
        let mut dequantized = vec![0.0f32; n * k];
        for output in 0..n {
            for packed_block in 0..blocks.div_ceil(2) {
                zero_points[output * blocks.div_ceil(2) + packed_block] =
                    if (output + packed_block).is_multiple_of(2) {
                        39
                    } else {
                        217
                    };
            }
            for block in 0..blocks {
                scales[output * blocks + block] =
                    0.003 + ((output * 17 + block * 13) % 19) as f32 * 0.0007;
                let zp_byte = zero_points[output * blocks.div_ceil(2) + block / 2];
                let zp = if block.is_multiple_of(2) {
                    zp_byte & 0x0f
                } else {
                    zp_byte >> 4
                };
                for offset in 0..block_size {
                    let byte = &mut packed[(output * blocks + block) * blob + offset / 2];
                    let q = ((output * 31 + block * 17 + offset * 7) & 0x0f) as u8;
                    if offset.is_multiple_of(2) {
                        *byte = (*byte & 0xf0) | q;
                    } else {
                        *byte = (*byte & 0x0f) | (q << 4);
                    }
                    let depth = block * block_size + offset;
                    if depth < k {
                        dequantized[output * k + depth] =
                            (q as f32 - zp as f32) * scales[output * blocks + block];
                    }
                }
            }
        }
        assert!(zero_points.contains(&39) && zero_points.contains(&217));
        let activations: Vec<f32> = (0..k)
            .map(|i| ((i * 19 % 251) as f32 - 125.0) / 80.0)
            .collect();
        let kai = prepack_kai_sdot_from_bytes(
            &packed,
            scales.clone(),
            Some(&zero_points),
            n,
            k,
            4,
            block_size,
        );
        let mut scalar = vec![0.0f32; n];
        let mut selected = vec![0.0f32; n];
        kai_sdot_matmul_m1(
            &activations,
            &kai,
            &mut scalar,
            k,
            n,
            block_size,
            DotKernel::Scalar,
        );
        kai_sdot_matmul_m1(
            &activations,
            &kai,
            &mut selected,
            k,
            n,
            block_size,
            selected_dot_kernel(),
        );
        assert_close(&selected, &scalar);
        let expected = reference(&activations, &dequantized, 1, k, n);
        assert_qai8dxp_close(&selected, &expected);
    }
}

/// Check that dispatch reaches the plain int4 kernel only when eligible
/// and never selects the test-only N16 reference.
#[test]
fn int4_direct_m1_counters_track_their_dispatch_predicates() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (128usize, 16usize, 32usize);
    let blocks = k.div_ceil(block_size);
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 127) as f32 - 63.0) / 50.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 31 % 251) as f32 - 125.0) / 50.0)
        .collect();
    // Symmetric: the x86_64 int4-direct route refuses zero points.
    let (packed, scales_values, zero_points, dequantized) =
        quantize(&weights, n, k, block_size, false);
    assert!(
        zero_points.is_none(),
        "symmetric quantization must not emit zero points"
    );
    let expected = reference(&activations, &dequantized, 1, k, n);

    let dot = selected_dot_kernel();
    let direct = dot.supports_int4_direct(block_size, false);
    let expect_kai = direct && dot.uses_kai_sdot_direct(4, block_size);
    let expect_plain = direct && !expect_kai;

    let kernel = accuracy4_kernel(k, n, block_size);
    let a = Owned::f32(&[1, k], &activations);
    let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
    let scales = Owned::f32(&[n, blocks], &scales_values);
    let mut y = Owned::zeros_f32(&[1, n]);

    let before_plain = INT4_DIRECT_M1_TEST_CALLS.load(Ordering::Relaxed);
    let before_n16 = N16_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    let reached_plain = INT4_DIRECT_M1_TEST_CALLS.load(Ordering::Relaxed) > before_plain;
    let reached_n16 = N16_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed) > before_n16;

    assert_eq!(
        reached_plain, expect_plain,
        "int4_matmul_m1 must run exactly when the int4-direct chain falls \
             through to it (direct={direct} kai={expect_kai})"
    );
    assert!(
        !reached_n16,
        "N16 is only used in direct kernel comparisons"
    );

    // Whichever arm ran, the answer is the same one. `accuracy_level = 4`
    // quantizes the activation to int8, so this is the tolerance the rest
    // of that path's tests use, not an fp32 one.
    assert_qai8dxp_close(&y.to_f32(), &expected);

    // On a lane where the route is excluded, both equalities above are
    // `false == false`, which cannot tell "route correctly excluded" apart
    // from "counter never wired". Call the kernel directly to prove the
    // instrumentation actually fires -- that is the difference between a
    // reachability test and a comment.
    let mut direct_result = vec![0.0f32; n];
    let weight = PackedInt4Weight {
        values: packed.clone(),
        scales: scales_values.clone(),
    };
    let before_direct = INT4_DIRECT_M1_TEST_CALLS.load(Ordering::Relaxed);
    int4_matmul_m1(
        &activations,
        &weight,
        &mut direct_result,
        k,
        n,
        block_size,
        dot,
    );
    assert!(
        INT4_DIRECT_M1_TEST_CALLS.load(Ordering::Relaxed) > before_direct,
        "int4_matmul_m1 must increment its own counter when it runs"
    );
    assert_qai8dxp_close(&direct_result, &expected);
}
