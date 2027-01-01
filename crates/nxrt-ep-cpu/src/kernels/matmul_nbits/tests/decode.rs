use super::*;

#[test]
fn matmulnbits_asymmetric_block16_batched_non_square() {
    let _probe = lock_dispatch_probe();
    let (m, k, n, block_size) = (6, 48, 5, 16);
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
        .collect();
    let (packed, scales, zero_points, dequantized) = quantize(&weights, n, k, block_size, true);
    let zero_points = zero_points.unwrap();
    let kernel = test_kernel(k, n, block_size);
    let a = Owned::f32(&[2, 3, k], &a);
    let b = Owned::u8(&[n, 3, 8], &packed);
    let scales = Owned::f32(&[n * 3], &scales);
    let zero_points = Owned::u8(&[n, 2], &zero_points);
    let mut y = Owned::zeros_f32(&[2, 3, n]);
    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales.view(), zero_points.view()],
            &mut [y.view_mut()],
        )
        .unwrap();
    assert_close(&y.to_f32(), &reference(&a.to_f32(), &dequantized, m, k, n));
    assert!(
        cached_dense_weight(&kernel).is_none(),
        "batched asymmetric INT4 must not expand the weight to f32"
    );
}

/// The 8-bit prefill GEBP must equal the dequantized-f32 reference and must
/// actually be the route that ran.
///
/// The route it replaces computes the same `(q - zp) * scale` in the same
/// depth order, so values alone cannot distinguish them -- hence the
/// counter. Covers symmetric and asymmetric, a `k` that is not a multiple
/// of `block_size` (partial trailing block, stored full width), an `n` that
/// is not a multiple of `NR = 16` (zero-padded panel), and row counts on
/// both sides of one `MR = 6` A panel.
#[test]
#[cfg(target_arch = "x86_64")]
fn matmulnbits_int8_prefill_gebp_matches_reference_and_ran() {
    let _probe = lock_dispatch_probe();
    if !crate::backend::require_simd_x86("matmulnbits_int8_prefill_gebp_matches_reference_and_ran")
    {
        return;
    }
    for &(k, n, block_size) in &[(96usize, 20usize, 32usize), (100, 7, 32), (128, 16, 128)] {
        let blocks = k.div_ceil(block_size);
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
            .collect();
        for &asymmetric in &[false, true] {
            let (packed, scales, zero_points, dequantized) =
                quantize_8bit(&weights, n, k, block_size, asymmetric);
            let zp_shape = [n, blocks];
            for &m in &[2usize, 3, 5, 8, 37] {
                let activations: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
                    .collect();
                let (graph, node) = model_node(
                    &[m, k],
                    &[n, blocks, block_size],
                    &[n, blocks],
                    zero_points.as_ref().map(|_| &zp_shape[..]),
                    &[m, n],
                    k,
                    n,
                    block_size,
                );
                let mut graph = graph;
                graph
                    .node_mut(node)
                    .attributes_mut()
                    .insert("bits".into(), Attribute::Int(8));
                let model = Model::new(&graph);
                let kernel = CpuExecutionProvider::new()
                    .unwrap()
                    .get_kernel(model.graph.node(node), &[], 1)
                    .expect("bits=8 kernel must build");
                let a = Owned::f32(&[m, k], &activations);
                let b = Owned::u8(&[n, blocks, block_size], &packed);
                let scales_tensor = Owned::f32(&[n, blocks], &scales);
                let zp_owned = zero_points
                    .as_ref()
                    .map(|zp| Owned::u8(&[n, blocks], zp.as_slice()));
                let mut inputs = vec![a.view(), b.view(), scales_tensor.view()];
                if let Some(zp) = zp_owned.as_ref() {
                    inputs.push(zp.view());
                }
                let mut y = Owned::zeros_f32(&[m, n]);
                let before = INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed);
                kernel
                    .execute_prepared(&inputs, &mut [y.view_mut()])
                    .unwrap();
                assert_eq!(
                    INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed),
                    before + 1,
                    "k={k} n={n} m={m} asymmetric={asymmetric}: the fused 8-bit GEBP \
                         must be the route that ran"
                );
                // Scaled tolerance rather than `assert_close`'s fixed
                // 1e-5: the packed microkernel reduces in panel order, so
                // it differs from the reference in the last f32 ulps.
                let got = y.to_f32();
                let expect = reference(&activations, &dequantized, m, k, n);
                for (index, (&got, &expect)) in got.iter().zip(&expect).enumerate() {
                    let tol = 1e-5 * (1.0 + expect.abs());
                    assert!(
                        (got - expect).abs() <= tol,
                        "k={k} n={n} m={m} asymmetric={asymmetric} index {index}: \
                             got={got}, expect={expect}"
                    );
                }
            }
        }
    }
}

/// Decode is not diverted to the GEBP.
///
/// This is routing, not a threshold: `m == 1` is claimed by the 8-bit
/// decode GEMV before the prefill fallback is reached at all, so the
/// assertion is that the *outer* branch keeps decode, independently of
/// [`INT8_PREFILL_GEBP_MIN_ROWS`]. The row gate itself is exercised
/// directly in
/// [`matmulnbits_int8_gebp_row_gate_is_the_kernels_own_lower_bound`],
/// because no reachable prefill can trip it.
#[test]
#[cfg(target_arch = "x86_64")]
fn matmulnbits_int8_gebp_leaves_decode_on_the_gemv() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size, m) = (96usize, 20usize, 32usize, 1usize);
    let blocks = k.div_ceil(block_size);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
        .collect();
    let (packed, scales, _, _) = quantize_8bit(&weights, n, k, block_size, false);
    let activations: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
        .collect();
    let (graph, node) = model_node(
        &[m, k],
        &[n, blocks, block_size],
        &[n, blocks],
        None,
        &[m, n],
        k,
        n,
        block_size,
    );
    let mut graph = graph;
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("bits".into(), Attribute::Int(8));
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .expect("bits=8 kernel must build");
    let a = Owned::f32(&[m, k], &activations);
    let b = Owned::u8(&[n, blocks, block_size], &packed);
    let scales_tensor = Owned::f32(&[n, blocks], &scales);
    let mut y = Owned::zeros_f32(&[m, n]);
    let before = INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales_tensor.view()],
            &mut [y.view_mut()],
        )
        .unwrap();
    assert_eq!(
        INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed),
        before,
        "decode must stay on the GEMV, whose Nk weight is cached"
    );
}

/// The row gate is the GEBP's own lower bound, and it is unreachable.
///
/// `try_int8_prefill_gebp` is only consulted from the `m > 1` fallback, so
/// no prefill the dispatch can deliver is ever rejected by
/// [`INT8_PREFILL_GEBP_MIN_ROWS`]. Calling it directly is the only way to
/// show the guard is a guard and not a tuned threshold -- and to keep it
/// honest if the dispatch above it ever changes.
#[test]
#[cfg(target_arch = "x86_64")]
fn matmulnbits_int8_gebp_row_gate_is_the_kernels_own_lower_bound() {
    let _probe = lock_dispatch_probe();
    if !crate::backend::require_simd_x86(
        "matmulnbits_int8_gebp_row_gate_is_the_kernels_own_lower_bound",
    ) {
        return;
    }
    assert_eq!(
        INT8_PREFILL_GEBP_MIN_ROWS, 2,
        "m == 1 is the decode GEMV's, so 2 is the smallest row count this \
             route can be offered"
    );
    let (k, n, block_size) = (96usize, 20usize, 32usize);
    let blocks = k.div_ceil(block_size);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
        .collect();
    let (packed, scales, _, _) = quantize_8bit(&weights, n, k, block_size, false);
    let kernel = test_kernel_8bit(k, n, block_size);
    let b = Owned::u8(&[n, blocks, block_size], &packed);
    let scales_tensor = Owned::f32(&[n, blocks], &scales);
    for (m, expected) in [(1usize, false), (2, true)] {
        let activations: Vec<f32> = (0..m.max(1) * k)
            .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
            .collect();
        let mut result = vec![0.0f32; m * n];
        let a_tensor = Owned::f32(&[m, k], &activations);
        let inputs = [a_tensor.view(), b.view(), scales_tensor.view()];
        let plan = gebp_workspace::QuantWorkspace::new(&kernel, &inputs, m, None).unwrap();
        let mut storage = vec![0.0f32; plan.as_ref().map_or(0, |p| p.region().size() / 4)];
        let mut scratch =
            super::super::super::decoded_projection::ProjectionScratch::test_binding(&mut storage);
        assert_eq!(
            kernel
                .try_int8_prefill_gebp(plan.as_ref(), &mut scratch, &activations, &mut result)
                .unwrap(),
            expected,
            "m={m}: the row gate must accept exactly m >= {INT8_PREFILL_GEBP_MIN_ROWS}"
        );
    }
}

/// The fused route is **bit-identical** to the one it replaces, including
/// when `k` does not fill its last block.
///
/// Both routes dequantize to the same f32 values and hand them to the same
/// packed microkernel in the same depth order, so "close" is the wrong
/// assertion -- anything short of equality would mean one of them reordered
/// the reduction. The partial trailing block is the case where the two
/// index the packed bytes most differently, so it is the one worth pinning.
#[test]
#[cfg(target_arch = "x86_64")]
fn matmulnbits_int8_gebp_is_bit_identical_to_the_dequant_route() {
    let _probe = lock_dispatch_probe();
    if !crate::backend::require_simd_x86(
        "matmulnbits_int8_gebp_is_bit_identical_to_the_dequant_route",
    ) {
        return;
    }
    // k = 100 leaves a 4-wide trailing block; n = 7 leaves a partial NR=16
    // panel.
    for &(k, n, block_size) in &[(100usize, 7usize, 32usize), (96, 20, 32), (130, 33, 128)] {
        let blocks = k.div_ceil(block_size);
        let weights: Vec<f32> = (0..n * k)
            .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
            .collect();
        for &asymmetric in &[false, true] {
            let (packed, scales, zero_points, dequantized) =
                quantize_8bit(&weights, n, k, block_size, asymmetric);
            let zp_shape = [n, blocks];
            for &m in &[2usize, 7, 19] {
                let activations: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
                    .collect();
                let (graph, node) = model_node(
                    &[m, k],
                    &[n, blocks, block_size],
                    &[n, blocks],
                    zero_points.as_ref().map(|_| &zp_shape[..]),
                    &[m, n],
                    k,
                    n,
                    block_size,
                );
                let mut graph = graph;
                graph
                    .node_mut(node)
                    .attributes_mut()
                    .insert("bits".into(), Attribute::Int(8));
                let model = Model::new(&graph);
                let kernel = CpuExecutionProvider::new()
                    .unwrap()
                    .get_kernel(model.graph.node(node), &[], 1)
                    .expect("bits=8 kernel must build");
                let a = Owned::f32(&[m, k], &activations);
                let b = Owned::u8(&[n, blocks, block_size], &packed);
                let scales_tensor = Owned::f32(&[n, blocks], &scales);
                let zp_tensor = zero_points
                    .as_ref()
                    .map(|zp| Owned::u8(&[n, blocks], zp.as_slice()));
                let mut inputs = vec![a.view(), b.view(), scales_tensor.view()];
                if let Some(zp) = zp_tensor.as_ref() {
                    inputs.push(zp.view());
                }

                let mut fused = Owned::zeros_f32(&[m, n]);
                let before = INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed);
                kernel
                    .execute_prepared(&inputs, &mut [fused.view_mut()])
                    .unwrap();
                assert_eq!(
                    INT8_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed),
                    before + 1,
                    "k={k} n={n} m={m}: prefill must take the fused GEBP route"
                );
                let mut dequant = vec![0.0f32; m * n];
                crate::kernels::matmul::x86_sgemm::sgemm_simd_nt(
                    &activations,
                    &dequantized,
                    &mut dequant,
                    m,
                    k,
                    n,
                );
                assert_eq!(
                    fused.to_f32(),
                    dequant,
                    "k={k} n={n} m={m} asymmetric={asymmetric}: the fused pack must \
                         reproduce the packed f32 SGEMM over dequantized weights bit-for-bit"
                );
            }
        }
    }
}

/// Prefill wide enough to reach the fused-dequant GEBP route (#1117) must
/// still equal the dequantized-f32 reference, for both symmetric and
/// asymmetric int4 -- and must still leave the weight borrowed, because the
/// whole point of fusing the dequant into the pack step is to buy GEMM
/// arithmetic intensity *without* the resident f32 cache #979 removed.
#[test]
fn matmulnbits_int4_prefill_gebp_matches_reference_and_stays_borrowed() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (96usize, 20usize, 32usize);
    let blocks = k.div_ceil(block_size);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
        .collect();
    for &asymmetric in &[false, true] {
        let (packed, scales, zero_points, dequantized) =
            quantize(&weights, n, k, block_size, asymmetric);
        // The dispatch threshold for this weight is
        // `INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT` -- 960 packed bytes is
        // far inside L2 -- so the GEBP route starts at 6, and the smaller
        // `m` here cover the routes below it. The counter assertion is what
        // keeps that statement honest across retunes.
        for &m in &[4usize, 5, 8, 16, 37] {
            let activations: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
                .collect();
            let kernel = test_kernel(k, n, block_size);
            let a = Owned::f32(&[m, k], &activations);
            let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
            let scales_tensor = Owned::f32(&[n * blocks], &scales);
            let zp_owned = zero_points
                .as_ref()
                .map(|zp| Owned::u8(&[n, blocks.div_ceil(2)], zp));
            let mut inputs = vec![a.view(), b.view(), scales_tensor.view()];
            if let Some(zp) = zp_owned.as_ref() {
                inputs.push(zp.view());
            }
            let mut y = Owned::zeros_f32(&[m, n]);
            // The counter and the threshold are both x86_64-only; this test
            // is not, so the routing assertion has to be gated even though
            // the numeric one below runs everywhere.
            #[cfg(target_arch = "x86_64")]
            let before = INT4_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed);
            kernel
                .execute_prepared(&inputs, &mut [y.view_mut()])
                .unwrap();
            #[cfg(target_arch = "x86_64")]
            let took_gebp = INT4_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed) > before;
            // Scaled tolerance, not `assert_close`'s fixed 1e-5: the GEBP
            // route reduces in the packed microkernel's order, so it
            // differs from the row-serial order in the last f32 ulps, and
            // at these magnitudes one ulp already exceeds 1e-5.
            let got = y.to_f32();
            let expect = reference(&activations, &dequantized, m, k, n);
            for (index, (&got, &expect)) in got.iter().zip(&expect).enumerate() {
                let tol = 1e-5 * (1.0 + expect.abs());
                assert!(
                    (got - expect).abs() <= tol,
                    "asymmetric={asymmetric} m={m} index {index}: got={got}, expect={expect}"
                );
            }
            assert!(
                cached_dense_weight(&kernel).is_none(),
                "asymmetric={asymmetric} m={m}: the GEBP prefill must keep the \
                     weight borrowed, not materialize the f32 cache"
            );
            // What keeps the comment above honest across retunes: this
            // weight is L2-resident, so the threshold it routes on is
            // `INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT`, and the sweep
            // straddles it. Without this the test passes whichever route
            // ran, which is how it came to name a threshold of 4.
            #[cfg(target_arch = "x86_64")]
            assert_eq!(
                took_gebp,
                crate::backend::detected_simd_x86() && m >= INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT,
                "asymmetric={asymmetric} m={m}: an L2-resident weight must take \
                     the GEBP prefill exactly when AVX2+FMA is available and m >= \
                     INT4_PREFILL_GEBP_MIN_ROWS_L2_RESIDENT"
            );
        }
    }
}

/// A 16-element block reaches the GEBP prefill through
/// [`INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED`], a branch neither this test's
/// 32-element sibling nor any other numeric test used to cover: with the
/// threshold at 4 the rows it now owns (`m = 1, 2, 3`) went to the
/// per-block dot instead. `m = 1` is decode, so this is also the only
/// numeric coverage of a decode row through the packed microkernel. The
/// block size also exercises a panel whose block boundary falls twice
/// inside one `DEQUANT_GROUP`-stepped run.
#[cfg(target_arch = "x86_64")]
#[test]
fn matmulnbits_int4_prefill_gebp_covers_the_unblocked_block_size() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (96usize, 20usize, 16usize);
    let blocks = k.div_ceil(block_size);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 37) as f32 - 9.0) / 10.0)
        .collect();
    for &asymmetric in &[false, true] {
        let (packed, scales, zero_points, dequantized) =
            quantize(&weights, n, k, block_size, asymmetric);
        for &m in &[1usize, 2, 3, 4, 8] {
            let activations: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7 % 23) as f32 - 5.0) / 8.0)
                .collect();
            let kernel = test_kernel(k, n, block_size);
            let a = Owned::f32(&[m, k], &activations);
            let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
            let scales_tensor = Owned::f32(&[n * blocks], &scales);
            let zp_owned = zero_points
                .as_ref()
                .map(|zp| Owned::u8(&[n, blocks.div_ceil(2)], zp));
            let mut inputs = vec![a.view(), b.view(), scales_tensor.view()];
            if let Some(zp) = zp_owned.as_ref() {
                inputs.push(zp.view());
            }
            let mut y = Owned::zeros_f32(&[m, n]);
            let before = INT4_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed);
            kernel
                .execute_prepared(&inputs, &mut [y.view_mut()])
                .unwrap();
            let took_gebp = INT4_PREFILL_GEBP_TEST_CALLS.load(Ordering::Relaxed) > before;

            // Same scaled tolerance as the 32-element case, and for the
            // same reason: the packed microkernel reduces in a different
            // order from the per-block dot.
            let got = y.to_f32();
            let expect = reference(&activations, &dequantized, m, k, n);
            for (index, (&got, &expect)) in got.iter().zip(&expect).enumerate() {
                let tol = 1e-5 * (1.0 + expect.abs());
                assert!(
                    (got - expect).abs() <= tol,
                    "asymmetric={asymmetric} m={m} index {index}: got={got}, expect={expect}"
                );
            }
            // Positive proof the retune actually re-pointed these rows, and
            // that it left decode where it was.
            assert_eq!(
                took_gebp,
                crate::backend::detected_simd_x86() && m >= INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED,
                "asymmetric={asymmetric} m={m}: block_size=16 must take the \
                     GEBP prefill exactly when AVX2+FMA is available and m >= \
                     INT4_PREFILL_GEBP_MIN_ROWS_UNBLOCKED"
            );
            assert!(
                cached_dense_weight(&kernel).is_none(),
                "asymmetric={asymmetric} m={m}: must keep the weight borrowed"
            );
        }
    }
}

#[test]
fn matmulnbits_bf16_asymmetric_decode_keeps_int4_packed() {
    let _probe = lock_dispatch_probe();
    let (m, k, n, block_size) = (1, 64, 7, 32);
    let a_values: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 41) as f32 - 20.0) / 13.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 37) as f32 - 18.0) / 11.0)
        .collect();
    let (packed, scales, zero_points, _) = quantize(&weights, n, k, block_size, true);
    let zero_points = zero_points.unwrap();
    let rounded_scales: Vec<f32> = scales
        .iter()
        .map(|&value| half::bf16::from_f32(value).to_f32())
        .collect();
    let dequantized = dequantize_reference(
        &packed,
        &rounded_scales,
        Some(&zero_points),
        n,
        k,
        block_size,
    );
    let kernel = test_kernel(k, n, block_size);
    let a = Owned::bf16(&[m, k], &a_values);
    let b = Owned::u8(&[n, 2, 16], &packed);
    let scales = Owned::bf16(&[n, 2], &rounded_scales);
    let zero_points = Owned::u8(&[n, 1], &zero_points);
    let mut y = Owned::zeros(DataType::BFloat16, &[m, n]);
    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales.view(), zero_points.view()],
            &mut [y.view_mut()],
        )
        .unwrap();
    assert!(
        cached_dense_weight(&kernel).is_none(),
        "Muse-style decode must not expand the INT4 initializer to f32"
    );
    let rounded_a: Vec<f32> = a_values
        .iter()
        .map(|&value| half::bf16::from_f32(value).to_f32())
        .collect();
    let expected = reference(&rounded_a, &dequantized, m, k, n);
    let actual = y.to_bf16_as_f32();
    for (index, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 0.02_f32.max(0.02 * expected.abs()),
            "index {index}: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn matmulnbits_m1_block32_symmetric_borrows_weight_for_new_activations() {
    let _probe = lock_dispatch_probe();
    let _guard = CACHE_FLAG_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // Post-#979: symmetric int4 (constant B) never expands the weight into
    // the resident f32 cache. Whichever low-copy route serves it (borrowed
    // zero-copy, or MLAS SQNBit CompFp32 with its int4-sized packed buffer),
    // the per-activation correctness invariant must hold: a second call with
    // different activations must recompute rather than reuse the first
    // result.
    let (k, n, block_size) = (35, 7, 32);
    let a1_values: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 41) as f32 - 20.0) / 13.0)
        .collect();
    let a2_values: Vec<f32> = a1_values
        .iter()
        .enumerate()
        .map(|(i, &value)| value * -0.5 + i as f32 / 17.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 11 % 41) as f32 - 20.0) / 13.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
    let mut kernel = test_kernel(k, n, block_size);
    kernel.set_constant_inputs(&[false, true, true]);

    let b = Owned::u8(&[n, 2, 16], &packed);
    let scales = Owned::f32(&[n, 2], &scales);
    let a1 = Owned::f32(&[1, k], &a1_values);
    let mut y1 = Owned::zeros_f32(&[1, n]);
    let probe = Int4Acc0RouteProbe::start();
    kernel
        .execute_prepared(&[a1.view(), b.view(), scales.view()], &mut [y1.view_mut()])
        .unwrap();
    assert_close(&y1.to_f32(), &reference(&a1_values, &dequantized, 1, k, n));
    probe.assert_fast_route(&kernel, true);

    let cached_ptr = prepack_cache_ptr(&kernel);
    let a2 = Owned::f32(&[1, k], &a2_values);
    let mut y2 = Owned::zeros_f32(&[1, n]);
    kernel
        .execute_prepared(&[a2.view(), b.view(), scales.view()], &mut [y2.view_mut()])
        .unwrap();
    assert_eq!(
        prepack_cache_ptr(&kernel),
        cached_ptr,
        "the second activation must reuse the first call's routing decision and cache identity, not build a new one"
    );
    assert!(
        cached_dense_weight(&kernel).is_none(),
        "symmetric decode must never expand the weight to f32 across activations (#979)"
    );
    assert_close(&y2.to_f32(), &reference(&a2_values, &dequantized, 1, k, n));
    assert_ne!(y1.to_f32(), y2.to_f32());
}

#[test]
fn matmulnbits_borrowed_m1_block128_explicit_zp_partial_block_matches_reference() {
    let _probe = lock_dispatch_probe();
    let _guard = CACHE_FLAG_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (k, n, block_size) = (141, 7, 128);
    let a_values: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 41) as f32 - 20.0) / 13.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 23 % 47) as f32 - 19.0) / 12.0)
        .collect();
    let (packed, scales, zero_points, _) = quantize(&weights, n, k, block_size, true);
    let zero_points = zero_points.unwrap();
    let dequantized = dequantize_reference(&packed, &scales, Some(&zero_points), n, k, block_size);
    let mut kernel = test_kernel(k, n, block_size);
    kernel.set_constant_inputs(&[false, true, true, true]);

    let a = Owned::f32(&[1, k], &a_values);
    let b = Owned::u8(&[n, 2, 64], &packed);
    let scales = Owned::f32(&[n, 2], &scales);
    let zero_points = Owned::u8(&[n, 1], &zero_points);
    let mut y = Owned::zeros_f32(&[1, n]);
    let probe = Int4Acc0RouteProbe::start();
    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales.view(), zero_points.view()],
            &mut [y.view_mut()],
        )
        .unwrap();

    assert_close(&y.to_f32(), &reference(&a_values, &dequantized, 1, k, n));
    probe.assert_fast_route(&kernel, false);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn borrowed_int4_block_dot_x86_matches_scalar_reference() {
    // The x86 SIMD borrowed int4 block dot (#994) must reproduce the scalar
    // `sum(activation[j] * nibble[j])` reference within f32 rounding for the
    // block sizes the borrowed path feeds it (32 and multiples). Single-chunk
    // (32) and multi-chunk (64/128) both exercise the accumulator loop.
    fn scalar_dot(activation: &[f32], packed: &[u8]) -> f32 {
        let mut dot = 0.0f32;
        for (byte_index, &byte) in packed.iter().enumerate() {
            dot += activation[2 * byte_index] * (byte & 0x0f) as f32;
            dot += activation[2 * byte_index + 1] * (byte >> 4) as f32;
        }
        dot
    }
    let kernel = selected_dot_kernel();
    if matches!(kernel, DotKernel::Scalar) {
        return; // Host has no AVX2; the borrowed path uses the scalar loop.
    }
    for &len in &[32usize, 64, 128] {
        let activation: Vec<f32> = (0..len)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 7.0)
            .collect();
        let packed: Vec<u8> = (0..len / 2)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(5))
            .collect();
        let simd = borrowed_int4_block_dot_x86(&activation, &packed, kernel)
            .expect("non-scalar kernel returns Some");
        let scalar = scalar_dot(&activation, &packed);
        let tol = scalar.abs() * 1e-5 + 1e-4;
        assert!(
            (simd - scalar).abs() <= tol,
            "len={len} kernel={kernel:?} simd={simd} scalar={scalar}"
        );
    }
    // Scalar dispatch declines so the caller keeps the scalar reference.
    assert!(borrowed_int4_block_dot_x86(&[0.0f32; 32], &[0u8; 16], DotKernel::Scalar).is_none());
}

#[test]
fn matmulnbits_symmetric_m1_borrows_instead_of_building_f32_cache() {
    let _probe = lock_dispatch_probe();
    let _guard = CACHE_FLAG_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // Regression for #979: symmetric int4 (no zero_points input) must take
    // the zero-copy borrowed decode path using the implicit midpoint 8, and
    // must NOT fall through to the resident f32 `weight_nk` cache (~8x the
    // file size in RAM). With constant B/scales, the pre-#979 code populated
    // `weight_nk`; the borrowed path returns before any cache is built, so
    // `!prepack_cache_populated` is a *positive* proof the branch changed.
    let (k, n, block_size) = (128, 7, 32);
    let a_values: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 41) as f32 - 20.0) / 13.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 23 % 47) as f32 - 19.0) / 12.0)
        .collect();
    let (packed, scales, zero_points, _) = quantize(&weights, n, k, block_size, false);
    assert!(
        zero_points.is_none(),
        "symmetric quantize must omit the zero_points tensor"
    );
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
    let mut kernel = test_kernel(k, n, block_size);
    kernel.set_constant_inputs(&[false, true, true]);

    let a = Owned::f32(&[1, k], &a_values);
    let b = Owned::u8(&[n, 4, 16], &packed);
    let scales = Owned::f32(&[n, 4], &scales);
    let mut y = Owned::zeros_f32(&[1, n]);
    let probe = Int4Acc0RouteProbe::start();
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();

    assert_close(&y.to_f32(), &reference(&a_values, &dequantized, 1, k, n));
    // Positive proof the intended fast branch ran (borrowed zero-copy, or
    // MLAS SQNBit CompFp32 when the vendored MLAS has a kernel), plus
    // negative proof no resident f32 `weight_nk` expansion was ever built.
    probe.assert_fast_route(&kernel, true);
}

#[test]
fn matmulnbits_m1_dynamic_b_falls_back_without_populating_prepack_cache() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (35, 5, 32);
    let a_values: Vec<f32> = (0..k).map(|i| ((i * 5 % 29) as f32 - 14.0) / 9.0).collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 7 % 31) as f32 - 15.0) / 10.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
    let mut kernel = test_kernel(k, n, block_size);
    kernel.set_constant_inputs(&[false, false, true]);

    let a = Owned::f32(&[1, k], &a_values);
    let b = Owned::u8(&[n, 2, 16], &packed);
    let scales = Owned::f32(&[n, 2], &scales);
    let mut y = Owned::zeros_f32(&[1, n]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();

    assert_close(&y.to_f32(), &reference(&a_values, &dequantized, 1, k, n));
    assert!(
        cached_dense_weight(&kernel).is_none(),
        "dynamic B must use the fallback rather than populate the prepack cache"
    );
}

/// Dynamic (non-constant) `B` must stay on the borrowed zero-copy path even
/// when the vendored MLAS *does* have a SQNBit kernel for the shape: MLAS
/// would have to repack the weight on every single call, and there is no
/// session-lifetime cache to amortize it against. This is the explicit
/// decline half of the dispatch policy; the win half is covered by
/// [`Int4Acc0RouteProbe::assert_fast_route`] on constant weights.
#[test]
fn matmulnbits_int4_acc0_dynamic_weight_keeps_borrowed_path() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (128, 16, 32);
    let a_values: Vec<f32> = (0..k)
        .map(|i| ((i * 11 % 41) as f32 - 20.0) / 13.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 23 % 47) as f32 - 19.0) / 12.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
    let mut kernel = test_kernel(k, n, block_size);
    // B is *not* a graph constant: `can_prepack` is false.
    kernel.set_constant_inputs(&[false, false, true]);

    let a = Owned::f32(&[1, k], &a_values);
    let b = Owned::u8(&[n, 4, 16], &packed);
    let scales = Owned::f32(&[n, 4], &scales);
    let mut y = Owned::zeros_f32(&[1, n]);
    let sym_before = BORROWED_INT4_SYMMETRIC_TEST_CALLS.load(Ordering::Relaxed);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();

    assert_close(&y.to_f32(), &reference(&a_values, &dequantized, 1, k, n));
    assert!(
        BORROWED_INT4_SYMMETRIC_TEST_CALLS.load(Ordering::Relaxed) > sym_before,
        "dynamic-weight int4 accuracy_level=0 must keep the borrowed zero-copy path (MLAS would repack every call)"
    );
    assert!(
        !prepack_cache_populated(&kernel),
        "dynamic-weight int4 must not build any per-call weight cache"
    );
}

/// The decode-pool deferral is gated on `m == 1`, and that gate is what
/// makes it provable rather than hopeful.
///
/// At `m == 1` every kernel reachable from the borrowed int4 closure
/// (`borrowed_affine_int4_matmul_nblock`, `borrowed_affine_int4_matmul`)
/// parallelises solely through `parallel_output_rows_repeated`, which
/// installs the pool on demand. At `m >= 2` the closure can reach
/// `borrowed_affine_int4_matmul_prefill`, which drives `par_chunks_mut`
/// directly and would silently land on the *global* pool instead of the
/// bounded, pinned decode pool. So prefill must keep installing eagerly.
#[test]
fn only_the_decode_shaped_borrowed_int4_path_defers_the_pool() {
    // Reads a process-global counter delta, so it must not be handed
    // another test's dispatch.
    let _probe = lock_dispatch_probe();
    let (n, k, block_size) = (64usize, 128usize, 32usize);
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 23 % 47) as f32 - 19.0) / 12.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
    let blocks = k / block_size;

    for m in [1usize, 4usize] {
        let a_values: Vec<f32> = (0..m * k)
            .map(|i| ((i * 11 % 41) as f32 - 20.0) / 13.0)
            .collect();
        let mut kernel = test_kernel(k, n, block_size);
        kernel.set_constant_inputs(&[false, false, true]);
        let a = Owned::f32(&[m, k], &a_values);
        let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
        let scale_view = Owned::f32(&[n, blocks], &scales);
        let mut y = Owned::zeros_f32(&[m, n]);

        let deferred_before = DEFERRED_DECODE_TEST_CALLS.load(Ordering::Relaxed);
        kernel
            .execute_prepared(
                &[a.view(), b.view(), scale_view.view()],
                &mut [y.view_mut()],
            )
            .unwrap();
        let deferred = DEFERRED_DECODE_TEST_CALLS.load(Ordering::Relaxed) - deferred_before;

        assert_close(&y.to_f32(), &reference(&a_values, &dequantized, m, k, n));
        if m == 1 {
            assert_eq!(
                deferred, 1,
                "decode-shaped borrowed int4 must defer building the decode pool"
            );
        } else {
            assert_eq!(
                deferred, 0,
                "prefill can reach a kernel that drives Rayon directly, so it must \
                     keep installing the decode pool eagerly"
            );
        }
    }
}

/// `accuracy_level = 0` means fp32 compute, on every architecture.
///
/// Regression guard for the aarch64 dispatch bug: with `dotprod` present,
/// `borrowed_affine_int4_matmul` diverted `m == 1, block_size == 32` into an
/// `m1_neon_dot` kernel that quantized the activations to int8 via
/// `quantize_activation_signed`. That is CompInt8 accuracy delivered where
/// CompFp32 was requested: it moved results by ~1e-3 relative, far outside
/// f32 reassociation. Keep the production precision gate under test.
/// The 8-bit sibling of this invariant is covered by
/// [`matmulnbits_8bit_block128_execute_matches_dequant_f32_oracle`], whose
/// SDOT routes are now gated on `accuracy_level == 4`.
///
/// This test is deliberately architecture-independent: it states the
/// invariant ("acc0 reconstructs the f32 dequantize-then-GEMM oracle") and
/// so fails on any host whose acc0 route silently quantizes, rather than
/// encoding which kernel happens to be selected here.
#[test]
fn matmulnbits_acc0_m1_block32_matches_fp32_oracle_on_every_arch() {
    let _probe = lock_dispatch_probe();
    for &(k, n) in &[(32usize, 8usize), (35, 7), (256, 48), (129, 33)] {
        let block_size = 32usize;
        let activations: Vec<f32> = (0..k)
            .map(|i| (i as f32 * 0.019 + 0.11).cos() * 1.7)
            .collect();
        let weights: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 * 0.0131).sin() * 1.3 + (i as f32 * 0.0007).cos() * 0.4)
            .collect();
        let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
        let dequantized = dequantize_reference(&packed, &scales, None, n, k, block_size);
        let expected = reference(&activations, &dequantized, 1, k, n);

        let mut kernel = test_kernel(k, n, block_size);
        kernel.set_constant_inputs(&[false, true, true]);
        let block_count = k.div_ceil(block_size);
        let b = Owned::u8(&[n, block_count, block_size / 2], &packed);
        let scale_tensor = Owned::f32(&[n, block_count], &scales);
        let a = Owned::f32(&[1, k], &activations);
        let mut y = Owned::zeros_f32(&[1, n]);
        kernel
            .execute_prepared(
                &[a.view(), b.view(), scale_tensor.view()],
                &mut [y.view_mut()],
            )
            .unwrap();

        // Bound the f32 dot product itself (gamma_k ~ k * EPSILON) instead of
        // a flat epsilon, so the assertion stays valid for any legitimate
        // SIMD reassociation while still rejecting int8 activation
        // quantization, which is ~1e-3 relative -- orders of magnitude larger.
        for (index, (&actual, &want)) in y.to_f32().iter().zip(&expected).enumerate() {
            let magnitude: f32 = (0..k)
                .map(|j| (activations[j] * dequantized[index * k + j]).abs())
                .sum();
            let tolerance = (k as f32) * f32::EPSILON * magnitude.max(1.0);
            assert!(
                (actual - want).abs() <= tolerance,
                "k={k} n={n} index={index}: acc0 must be fp32-exact, \
                     actual={actual} want={want} tolerance={tolerance}"
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn kai_direct_dispatch_respects_platform_and_layout() {
    let dot = DotKernel::NeonDot;
    let enabled = !cfg!(any(target_os = "macos", target_os = "ios"));
    for bits in [4, 8] {
        assert_eq!(dot.uses_kai_sdot_direct(bits, 128), enabled);
        assert!(!dot.uses_kai_sdot_direct(bits, 16));
    }
    assert!(!dot.uses_kai_sdot_direct(2, 128));
}

#[test]
fn matmulnbits_unpacks_low_nibble_before_high_nibble() {
    let _probe = lock_dispatch_probe();
    let k = 16;
    let (graph, node) = model_node(&[1, k], &[1, 1, 8], &[1], None, &[1, 1], k, 1, 16);
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let mut activation = vec![0.0; k];
    activation[0] = 1.0;
    activation[1] = 10.0;
    let mut packed = vec![0x88; 8];
    packed[0] = 0xe1;
    let a = Owned::f32(&[1, k], &activation);
    let b = Owned::u8(&[1, 1, 8], &packed);
    let scales = Owned::f32(&[1], &[1.0]);
    let mut y = Owned::zeros_f32(&[1, 1]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    assert_eq!(y.to_f32(), vec![53.0]); // (1-8)*1 + (14-8)*10
}

#[test]
fn matmulnbits_honors_non_contiguous_group_indices() {
    let _probe = lock_dispatch_probe();
    let k = 32;
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let a_value = graph.create_named_value("A", DataType::Float32, static_shape([1, k]));
    let b_value = graph.create_named_value("B", DataType::Uint8, static_shape([1, 2, 8]));
    let scales_value = graph.create_named_value("scales", DataType::Float32, static_shape([1, 2]));
    let g_idx_value = graph.create_named_value("g_idx", DataType::Int32, static_shape([k]));
    for value in [a_value, b_value, scales_value, g_idx_value] {
        graph.add_input(value);
    }
    let output = graph.create_named_value("Y", DataType::Float32, static_shape([1, 1]));
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![
            Some(a_value),
            Some(b_value),
            Some(scales_value),
            None,
            Some(g_idx_value),
        ],
        vec![output],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    node.attributes.insert("K".into(), Attribute::Int(k as i64));
    node.attributes.insert("N".into(), Attribute::Int(1));
    node.attributes.insert("bits".into(), Attribute::Int(4));
    node.attributes
        .insert("block_size".into(), Attribute::Int(16));
    let node = graph.insert_node(node);
    graph.add_output(output);

    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .unwrap();
    let mut activation = vec![1.0; k];
    activation[16..].fill(2.0);
    let a = Owned::f32(&[1, k], &activation);
    let b = Owned::u8(&[1, 2, 8], &[0x99; 16]);
    let scales = Owned::f32(&[1, 2], &[1.0, 2.0]);
    let groups: Vec<i32> = (0..k).map(|i| if i < 16 { 1 } else { 0 }).collect();
    let groups = Owned::i32(&[k], &groups);
    let absent_zp = TensorView::absent(DataType::Uint8);
    let mut y = Owned::zeros_f32(&[1, 1]);
    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales.view(), absent_zp, groups.view()],
            &mut [y.view_mut()],
        )
        .unwrap();
    assert_eq!(y.to_f32(), vec![64.0]);
}

#[test]
fn matmulnbits_rejects_unsupported_bit_width() {
    let (graph, node) = model_node(&[1, 16], &[1, 1, 8], &[1], None, &[1, 1], 16, 1, 16);
    let mut graph = graph;
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("bits".into(), Attribute::Int(3));
    let model = Model::new(&graph);
    let error = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .err()
        .expect("bits=3 must be rejected");
    assert!(format!("{error}").contains("supports bits in {2, 4, 8}"));
}

#[test]
fn matmulnbits_factory_accepts_bits8() {
    let (graph, node) = model_node(&[1, 16], &[1, 1, 16], &[1], None, &[1, 1], 16, 1, 16);
    let mut graph = graph;
    graph
        .node_mut(node)
        .attributes_mut()
        .insert("bits".into(), Attribute::Int(8));
    let model = Model::new(&graph);
    CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .expect("bits=8 must be accepted");
}

#[test]
fn matmulnbits_defaults_missing_bits_to_int4() {
    let _probe = lock_dispatch_probe();
    let k = 16;
    let (graph, node) = model_node(&[1, k], &[1, 1, 8], &[1], None, &[1, 1], k, 1, 16);
    let mut graph = graph;
    graph.node_mut(node).attributes_mut().remove("bits");
    let model = Model::new(&graph);
    let kernel = CpuExecutionProvider::new()
        .unwrap()
        .get_kernel(model.graph.node(node), &[], 1)
        .expect("missing bits must default to 4");
    let mut activation = vec![0.0; k];
    activation[0] = 1.0;
    activation[1] = 10.0;
    let mut packed = vec![0x88; 8];
    packed[0] = 0xe1;
    let a = Owned::f32(&[1, k], &activation);
    let b = Owned::u8(&[1, 1, 8], &packed);
    let scales = Owned::f32(&[1], &[1.0]);
    let mut y = Owned::zeros_f32(&[1, 1]);
    kernel
        .execute_prepared(&[a.view(), b.view(), scales.view()], &mut [y.view_mut()])
        .unwrap();
    assert_eq!(y.to_f32(), vec![53.0]);
}
