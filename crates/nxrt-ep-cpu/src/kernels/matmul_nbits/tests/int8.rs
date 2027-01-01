use super::*;

#[test]
fn n16_sdot_bits8_block128_asymmetric_matches_i16_and_f32_reference() {
    let _probe = lock_dispatch_probe();
    for &(k, n) in &[
        (1024usize, 1024usize),
        (1024, 3072),
        (1000, 257), // K and N tails.
    ] {
        let block_size = 128usize;
        let weights_nk: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 * 0.011).sin() * 0.9 + (i as f32 * 0.0003).cos() * 0.25)
            .collect();
        let activations: Vec<f32> = (0..k)
            .map(|i| (i as f32 * 0.019 + 0.4).cos() * 0.7)
            .collect();
        let (mut packed, scales, mut zero_points, mut dequantized) =
            quantize_8bit(&weights_nk, n, k, block_size, true);
        let zero_points = zero_points.as_mut().expect("asymmetric bits8 emits qzeros");
        let blocks = k.div_ceil(block_size);
        for output in 0..n {
            for block in 0..blocks {
                zero_points[output * blocks + block] = if (output + block).is_multiple_of(2) {
                    39
                } else {
                    217
                };
                for offset in 0..block_size {
                    let q = ((output * 37 + block * 19 + offset * 11) & 0xff) as u8;
                    packed[(output * blocks + block) * block_size + offset] = q;
                    let depth = block * block_size + offset;
                    if depth < k {
                        dequantized[output * k + depth] = (q as f32
                            - zero_points[output * blocks + block] as f32)
                            * scales[output * blocks + block];
                    }
                }
            }
        }
        assert!(zero_points.contains(&39) && zero_points.contains(&217));
        let n16 = prepack_n16_sdot_from_bytes(
            &packed,
            scales.clone(),
            Some(zero_points),
            n,
            k,
            8,
            block_size,
        );
        let mut n16_out = vec![0.0f32; n];
        n16_sdot_u8_i16_matmul_m1(
            &activations,
            &n16,
            &mut n16_out,
            k,
            n,
            block_size,
            DotKernel::Scalar,
        );
        let i16_reference = bits8_n16_i16_reference(
            &activations,
            &packed,
            &scales,
            Some(zero_points),
            n,
            k,
            block_size,
        );
        assert_close(&n16_out, &i16_reference);

        let f32_reference = reference(&activations, &dequantized, 1, k, n);
        assert_int8_close(&n16_out, &f32_reference);
    }
}

#[test]
fn kai_sdot_qsi8_block128_asymmetric_qwen_shapes_match_reference() {
    let _probe = lock_dispatch_probe();
    for &(k, n) in &[
        (1024usize, 1024usize),
        (1024, 3072),
        (1000, 257), // K and N tails.
    ] {
        let block_size = 128usize;
        let weights_nk: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 * 0.011).sin() * 0.9 + (i as f32 * 0.0003).cos() * 0.25)
            .collect();
        let activations: Vec<f32> = (0..k)
            .map(|i| (i as f32 * 0.019 + 0.4).cos() * 0.7)
            .collect();
        let (mut packed, scales, mut zero_points, mut dequantized) =
            quantize_8bit(&weights_nk, n, k, block_size, true);
        let zero_points = zero_points.as_mut().expect("asymmetric bits8 emits qzeros");
        let blocks = k.div_ceil(block_size);
        for output in 0..n {
            for block in 0..blocks {
                zero_points[output * blocks + block] = if (output + block).is_multiple_of(2) {
                    39
                } else {
                    217
                };
                for offset in 0..block_size {
                    let q = ((output * 37 + block * 19 + offset * 11) & 0xff) as u8;
                    packed[(output * blocks + block) * block_size + offset] = q;
                    let depth = block * block_size + offset;
                    if depth < k {
                        dequantized[output * k + depth] = (q as f32
                            - zero_points[output * blocks + block] as f32)
                            * scales[output * blocks + block];
                    }
                }
            }
        }
        assert!(zero_points.contains(&39) && zero_points.contains(&217));
        let kai = prepack_kai_sdot_from_bytes(
            &packed,
            scales.clone(),
            Some(zero_points),
            n,
            k,
            8,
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

/// The KleidiAI SDOT int8 route must be reachable for the real Qwen
/// bits=8/block128/asymmetric decode shape -- but only at
/// `accuracy_level = 4`.
///
/// `kai_sdot_matmul_m1` quantizes the activations via
/// `quantize_activation_qai8dxp`, i.e. it is ONNX CompInt8. This test used
/// to build the node with no `accuracy_level` attribute (so 0 == CompFp32)
/// and assert the int8 route was taken anyway, with the loose
/// `assert_qai8dxp_close` tolerance -- encoding the precision bug as an
/// expectation. It now asserts both halves of the real contract: acc4
/// reaches KAI, and acc0 does *not*.
#[cfg(target_arch = "aarch64")]
#[test]
fn matmulnbits_arm64_kai_qsi8_asymmetric_qwen_shape_is_reachable() {
    let _probe = lock_dispatch_probe();
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let (k, n, block_size) = (1024usize, 1024usize, 128usize);
    let blocks = k.div_ceil(block_size);
    let activations: Vec<f32> = (0..k)
        .map(|i| (i as f32 * 0.017 + 0.2).sin() * 0.8)
        .collect();
    let weights_nk: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.013).cos() * 1.1).collect();
    let (packed, scales, zero_points, dequantized) =
        quantize_8bit(&weights_nk, n, k, block_size, true);
    let zero_points = zero_points.expect("asymmetric bits8 emits qzeros");
    let expected = reference(&activations, &dequantized, 1, k, n);

    let run = |accuracy_level: i64| -> (Vec<f32>, bool) {
        let (mut graph, node) = model_node(
            &[1, k],
            &[n, blocks, block_size],
            &[n, blocks],
            Some(&[n, blocks]),
            &[1, n],
            k,
            n,
            block_size,
        );
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("bits".into(), Attribute::Int(8));
        graph
            .node_mut(node)
            .attributes_mut()
            .insert("accuracy_level".into(), Attribute::Int(accuracy_level));
        let model = Model::new(&graph);
        let kernel = CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 1)
            .unwrap();
        let a = Owned::f32(&[1, k], &activations);
        let b = Owned::u8(&[n, blocks, block_size], &packed);
        let scales = Owned::f32(&[n, blocks], &scales);
        let zps = Owned::u8(&[n, blocks], &zero_points);
        let mut y = Owned::zeros_f32(&[1, n]);
        let before = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed);
        kernel
            .execute_prepared(
                &[a.view(), b.view(), scales.view(), zps.view()],
                &mut [y.view_mut()],
            )
            .unwrap();
        let reached_kai = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed) > before;
        (y.to_f32(), reached_kai)
    };

    // accuracy_level = 4 (CompInt8): the int8 route is licensed, so it must
    // be reached wherever production enables it. `arm64_kai_sdot_direct_enabled`
    // is off on macOS/iOS, so reachability is asserted against that policy
    // rather than unconditionally.
    let kai_enabled = DotKernel::arm64_kai_sdot_direct_enabled();
    let (acc4, acc4_reached_kai) = run(4);
    assert_eq!(
        acc4_reached_kai, kai_enabled,
        "accuracy_level=4 KAI SDOT reachability must follow the documented per-OS policy \
             (enabled={kai_enabled})"
    );
    if kai_enabled {
        // Downcast to the concrete kernel type is not available through the
        // EP trait object; the counter above is the dispatch proof.
        assert_qai8dxp_close(&acc4, &expected);
    }

    // accuracy_level = 0 (CompFp32): the int8 route must be declined, and
    // the fp32 fallback must hold the tight oracle tolerance. This half is
    // the precision regression guard and runs on *every* aarch64 host,
    // including Apple silicon. Before the gate this shape ran CompInt8 on
    // non-Apple aarch64, where `arm64_kai_sdot_direct_enabled` defaults on.
    let (acc0, acc0_reached_kai) = run(0);
    assert!(
        !acc0_reached_kai,
        "accuracy_level=0 is CompFp32 and must not reach the activation-quantizing KAI SDOT route"
    );
    // `assert_close`'s absolute 1e-5 does not scale with K, and this shape
    // accumulates K=1024 products, so compare relative RMSE against the
    // oracle instead. fp32 reassociation lands around 1e-6 relative; the
    // int8 route lands around 1e-3, so 1e-5 cleanly separates them.
    let oracle_rms = rmse(&expected, &vec![0.0; expected.len()]).max(1e-6);
    let acc0_rel = rmse(&acc0, &expected) / oracle_rms;
    let acc4_rel = rmse(&acc4, &expected) / oracle_rms;
    assert!(
        acc0_rel <= 1e-5,
        "accuracy_level=0 must reconstruct the fp32 oracle: relative RMSE {acc0_rel} exceeds 1e-5"
    );
    if kai_enabled {
        // Self-calibrating: whatever this host's absolute error happens to
        // be, the CompFp32 route must be strictly more accurate than the
        // CompInt8 one. Only meaningful where acc4 actually took CompInt8.
        assert!(
            acc0_rel < acc4_rel,
            "accuracy_level=0 (relative RMSE {acc0_rel}) must be more accurate than accuracy_level=4 (relative RMSE {acc4_rel})"
        );
    }
}

/// `accuracy_level` 0/1 mean fp32 compute, so the 8-bit M=1 decode GEMV may
/// not quantize the activation -- not to int8, and not to int16 either.
///
/// This is a *precision* regression test, and it is built to fail if the
/// gate is removed: the same input at `accuracy_level = 2` (fp16 compute
/// permitted) is asserted to be at least 20x less accurate, which both
/// proves the int16 path is genuinely reachable for this shape -- so the
/// fp32 assertion is not passing vacuously on a shape that never had a fast
/// path -- and pins the size of what the gate is holding back.
///
/// Measured against ONNX Runtime 1.27 on the A/B harness at K=N=3584, the
/// ungated int16 path deviated by 6.0e-3 where ORT itself deviates 1.2e-4
/// from a float64 oracle, i.e. ~50x worse, while buying 12%.
#[test]
fn eight_bit_decode_keeps_fp32_activations_unless_the_model_allows_less() {
    let _probe = lock_dispatch_probe();
    let (n, k, block_size) = (32usize, 2048usize, 128usize);
    let fp32_error = bits8_m1_max_abs_error_at(0, n, k, block_size);
    let level1_error = bits8_m1_max_abs_error_at(1, n, k, block_size);
    let reduced_error = bits8_m1_max_abs_error_at(2, n, k, block_size);

    // The weights are 8-bit quantized, so even an exact reduction carries
    // the weight quantization error; what must NOT appear on top of it is
    // activation quantization. Scale the bound to the operand magnitudes
    // rather than hard-coding a constant that a future shape change would
    // silently loosen.
    // Tight enough to catch the int16 path itself, not just the falsifier
    // below: at this shape fp32 lands ~5e-4 and int16 ~9.4e-3, so a bound
    // between them makes the end-to-end assertion the real guard. Scaled by
    // sqrt(k) because the reduction's own f32 error grows that way, so a
    // future K change loosens it honestly rather than silently.
    let bound = 6e-5 * (k as f32).sqrt();
    assert!(
        fp32_error <= bound,
        "accuracy_level=0 must reduce in fp32: max abs error {fp32_error} > {bound}"
    );
    assert!(
        level1_error <= bound,
        "accuracy_level=1 must reduce in fp32: max abs error {level1_error} > {bound}"
    );
    assert!(
        !reduced_precision_activation_allowed(0),
        "accuracy_level 0 (unset) means fp32 compute"
    );
    assert!(
        !reduced_precision_activation_allowed(1),
        "accuracy_level 1 means fp32 compute"
    );
    for level in [2, 3, 4] {
        assert!(
            reduced_precision_activation_allowed(level),
            "accuracy_level {level} permits a reduced-precision compute type"
        );
    }
    // Falsifier: if this ever stops holding, the int16 path is no longer
    // reachable here and the assertions above have gone vacuous.
    assert!(
        reduced_error >= fp32_error * 20.0,
        "int16 activation path is not being exercised at accuracy_level=2 \
             (fp32 error {fp32_error}, reduced-precision error {reduced_error}): \
             the fp32 assertions above are now vacuous"
    );
}

/// Qwen3-0.6B CPU int8/block-128 regression: the production `execute` path
/// for 8-bit weights (symmetric default zero point and explicit asymmetric
/// uint8 zero points; decode M=1 and prefill M=5) must reconstruct the same
/// values as a from-scratch dequantize-to-f32 GEMM and, for every output
/// row, select the same greedy argmax. Divergence here is exactly the
/// native-vs-ORT token mismatch this path is meant to prevent.
#[test]
fn matmulnbits_8bit_block128_execute_matches_dequant_f32_oracle() {
    let _probe = lock_dispatch_probe();
    let (n, k, block_size) = (48usize, 256usize, 128usize);
    let weights_nk: Vec<f32> = (0..n * k)
        .map(|i| (i as f32 * 0.013).sin() * 1.3 + (i as f32 * 0.0007).cos() * 0.4)
        .collect();
    for &asymmetric in &[false, true] {
        for &m in &[1usize, 5] {
            let activations: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 * 0.021 + 0.3).cos() * 0.9)
                .collect();
            let (out, oracle) =
                run_8bit_execute(n, k, block_size, m, asymmetric, &activations, &weights_nk);
            let oracle_rms = rmse(&oracle, &vec![0.0; oracle.len()]).max(1e-6);
            let rel = rmse(&out, &oracle) / oracle_rms;
            // `model_node` sets no `accuracy_level` attribute, so this runs
            // at the default 0 == CompFp32. The int8-activation SDOT routes
            // are gated off there, so the fp32 tolerance must hold on every
            // architecture -- including aarch64, where
            // `arm64_kai_sdot_direct_enabled` is on by default and used to
            // drag this case to ~1e-3.
            let tolerance = if m == 1 && bits8_int8_activation_active_for_test(0, block_size) {
                1e-3
            } else {
                1e-5
            };
            assert!(
                rel <= tolerance,
                "asymmetric={asymmetric} m={m}: 8-bit execute relative RMSE {rel} exceeds tolerance {tolerance}",
            );
            for row in 0..m {
                let winner = |v: &[f32]| {
                    (0..n)
                        .max_by(|&a, &b| v[row * n + a].total_cmp(&v[row * n + b]))
                        .unwrap()
                };
                assert_eq!(
                    winner(&out),
                    winner(&oracle),
                    "asymmetric={asymmetric} m={m} row={row}: 8-bit execute argmax != f32 oracle",
                );
            }
        }
    }
}

/// Batched prefill regression for the 8-bit `execute` path across realistic
/// prompt lengths (`m` = 16/32/100). On the MLAS backend these `m > 1` calls
/// take the cache-tiled `Nk` + `sgemm(trans_b)` prefill route added to close
/// the ~10x native-vs-ORT prefill gap (previously a strided-`Kn` transpose
/// dequant plus dense GEMM). It must reconstruct the same values as an
/// independent dequantize-to-f32 GEMM to float precision AND pick the same
/// greedy argmax in every row, so a future kernel/layout regression that
/// silently changes prefill outputs is caught here.
#[test]
fn matmulnbits_8bit_prefill_batched_matches_dequant_f32_oracle() {
    let _probe = lock_dispatch_probe();
    let (n, k, block_size) = (96usize, 384usize, 128usize);
    let weights_nk: Vec<f32> = (0..n * k)
        .map(|i| (i as f32 * 0.011).sin() * 1.1 + (i as f32 * 0.0005).cos() * 0.5)
        .collect();
    for &asymmetric in &[false, true] {
        for &m in &[16usize, 32, 100] {
            let activations: Vec<f32> = (0..m * k)
                .map(|i| (i as f32 * 0.017 + 0.2).cos() * 0.8)
                .collect();
            let (out, oracle) =
                run_8bit_execute(n, k, block_size, m, asymmetric, &activations, &weights_nk);
            let oracle_rms = rmse(&oracle, &vec![0.0; oracle.len()]).max(1e-6);
            let rel = rmse(&out, &oracle) / oracle_rms;
            assert!(
                rel <= 1e-5,
                "asymmetric={asymmetric} m={m}: 8-bit prefill relative RMSE {rel} exceeds 1e-5",
            );
            for row in 0..m {
                let winner = |v: &[f32]| {
                    (0..n)
                        .max_by(|&a, &b| v[row * n + a].total_cmp(&v[row * n + b]))
                        .unwrap()
                };
                assert_eq!(
                    winner(&out),
                    winner(&oracle),
                    "asymmetric={asymmetric} m={m} row={row}: 8-bit prefill argmax != f32 oracle",
                );
            }
        }
    }
}

/// The 8-bit block-128 `execute` path must pick the SAME greedy winner as the
/// dequantized-f32 oracle even when two output columns are a genuine near tie
/// -- the regime where a token id actually flips. A deterministic seed sweep
/// finds real near-ties (relative margin in a narrow window) and asserts the
/// production kernel never reverses the oracle's argmax.
#[test]
fn matmulnbits_8bit_block128_argmax_matches_dequant_f32_oracle_at_near_tie() {
    let _probe = lock_dispatch_probe();
    let (n, k, block_size) = (2usize, 128usize, 128usize);
    let mut checked = 0usize;
    for seed in 1..=400u32 {
        let s = seed as f32;
        let activations: Vec<f32> = (0..k)
            .map(|i| (i as f32 * 0.017 + s * 0.013).sin() * 0.8)
            .collect();
        let weights_nk: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 * 0.011 + s * 0.019).cos())
            .collect();
        let (out, oracle) = run_8bit_execute(n, k, block_size, 1, false, &activations, &weights_nk);
        let oracle_rms = rmse(&oracle, &vec![0.0; n]).max(1e-6);
        let margin_rel = (oracle[1] - oracle[0]).abs() / oracle_rms;
        if !(0.001..=0.02).contains(&margin_rel) {
            continue;
        }
        checked += 1;
        assert_eq!(
            usize::from(out[1] > out[0]),
            usize::from(oracle[1] > oracle[0]),
            "seed {seed}: 8-bit execute argmax != f32 oracle (margin_rel {margin_rel}, out {out:?}, oracle {oracle:?})",
        );
    }
    assert!(
        checked >= 5,
        "deterministic search must exercise several 8-bit near-tie cases (got {checked})",
    );
}

/// `dot_u8_f32` (the vectorized `u8`-weight x `f32`-activation multiply-add
/// that backs the 8-bit decode GEMV) must equal a plain serial `f32`
/// reduction, including a non-multiple-of-16 tail.
#[test]
fn dot_u8_f32_matches_serial_reference() {
    for len in [0usize, 1, 7, 16, 17, 31, 128, 129] {
        let weight: Vec<u8> = (0..len).map(|i| ((i * 37 + 5) % 256) as u8).collect();
        let activation: Vec<f32> = (0..len)
            .map(|i| (i as f32 * 0.031 - 0.4).sin() * 1.7)
            .collect();
        let expected: f32 = weight
            .iter()
            .zip(&activation)
            .map(|(&w, &a)| w as f32 * a)
            .sum();
        let got = dot_u8_f32(&weight, &activation);
        assert!(
            (got - expected).abs() <= 1e-3 * expected.abs().max(1.0),
            "len={len}: dot_u8_f32={got} != serial reference {expected}",
        );
    }
}

/// The 8-bit decode GEMV ([`gemv_nk_u8`]) must reconstruct the same result as
/// a from-scratch dequantize-to-f32 GEMV for both symmetric and asymmetric
/// zero points and for a partial trailing K block. This pins the on-the-fly
/// u8 dequant path independently of the `execute` dispatch harness.
#[test]
fn gemv_nk_u8_matches_dequant_f32_reference() {
    let (n, k, block_size) = (40usize, 200usize, 128usize);
    let k_blocks = k.div_ceil(block_size);
    let weights_nk: Vec<f32> = (0..n * k)
        .map(|i| (i as f32 * 0.017).sin() * 1.1 + (i as f32 * 0.0009).cos() * 0.5)
        .collect();
    let activation: Vec<f32> = (0..k)
        .map(|i| (i as f32 * 0.023 + 0.2).cos() * 0.8)
        .collect();
    for &asymmetric in &[false, true] {
        let (packed, scales, zps, dequantized) =
            quantize_8bit(&weights_nk, n, k, block_size, asymmetric);
        // Prepack into the dense [N, K] u8 layout gemv_nk_u8 consumes.
        let mut values = vec![0u8; n * k];
        let mut scaled_zero_points = vec![0.0f32; n * k_blocks];
        for output in 0..n {
            for block in 0..k_blocks {
                let start = block * block_size;
                let valid = k.saturating_sub(start).min(block_size);
                let zp = zps.as_ref().map_or(128u8, |z| z[output * k_blocks + block]);
                scaled_zero_points[output * k_blocks + block] =
                    scales[output * k_blocks + block] * zp as f32;
                for offset in 0..valid {
                    values[output * k + start + offset] =
                        packed[(output * k_blocks + block) * block_size + offset];
                }
            }
        }
        let mut out = vec![0.0f32; n];
        gemv_nk_u8(
            &activation,
            &values,
            &scales,
            &scaled_zero_points,
            &mut out,
            k,
            n,
            block_size,
        );
        let oracle = reference(&activation, &dequantized, 1, k, n);
        let oracle_rms = rmse(&oracle, &vec![0.0; n]).max(1e-6);
        let rel = rmse(&out, &oracle) / oracle_rms;
        assert!(
            rel <= 1e-5,
            "asymmetric={asymmetric}: gemv_nk_u8 relative RMSE {rel} exceeds 1e-5",
        );
    }
}

/// The grouped `block_dot_u8_i16` and, on x86_64, its scalar SIMD-tail helper
/// must agree with an independent reference, including a non-multiple-of-16 tail.
#[test]
fn dot_u8_i16_matches_serial_reference() {
    for len in [0usize, 1, 7, 15, 16, 17, 31, 128, 130] {
        let weight: Vec<u8> = (0..len).map(|i| ((i * 53 + 11) % 256) as u8).collect();
        let activation: Vec<i16> = (0..len)
            .map(|i| (((i * 1103) % 65535) as i32 - 32767) as i16)
            .collect();
        let expected: i32 = weight
            .iter()
            .zip(&activation)
            .map(|(&w, &a)| w as i32 * a as i32)
            .sum();
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            dot_u8_i16_scalar(&weight, &activation),
            expected,
            "len={len}: dot_u8_i16_scalar mismatch",
        );
        // Single group covering the whole slice, scale 1 -> block_dot == dot.
        let got = block_dot_u8_i16(&weight, &activation, &[1.0], len.max(1));
        assert!(
            (got - expected as f32).abs() <= 1.0 + expected.unsigned_abs() as f32 * 1e-6,
            "len={len}: block_dot_u8_i16={got} != reference {expected}",
        );
    }
}

/// The grouped block dot must apply a distinct per-group activation scale and
/// still reduce once, matching a scalar per-group reference.
#[test]
fn block_dot_u8_i16_applies_per_group_scales() {
    let group = 16usize;
    let len = 3 * group + 5; // three full groups + a partial tail group
    let weight: Vec<u8> = (0..len).map(|i| ((i * 17 + 3) % 256) as u8).collect();
    let activation: Vec<i16> = (0..len)
        .map(|i| ((i as i32 * 211) % 4001 - 2000) as i16)
        .collect();
    let n_groups = len.div_ceil(group);
    let group_scales: Vec<f32> = (0..n_groups).map(|g| 0.01 * (g as f32 + 1.0)).collect();
    let expected: f32 = (0..n_groups)
        .map(|g| {
            let start = g * group;
            let end = (start + group).min(len);
            let dot: i32 = (start..end)
                .map(|i| weight[i] as i32 * activation[i] as i32)
                .sum();
            group_scales[g] * dot as f32
        })
        .sum();
    let got = block_dot_u8_i16(&weight, &activation, &group_scales, group);
    assert!(
        (got - expected).abs() <= 1e-3 * expected.abs().max(1.0),
        "block_dot_u8_i16={got} != per-group reference {expected}",
    );
}

/// The int16-activation 8-bit GEMV ([`gemv_nk_u8_i16`]) must reconstruct the
/// dequantize-to-f32 result for symmetric and asymmetric zero points and a
/// partial trailing K block. int16 activations keep the product accurate to
/// well under a greedy token's margin, so a tight relative RMSE bound holds.
#[test]
fn gemv_nk_u8_i16_matches_dequant_f32_reference() {
    let (n, k, block_size) = (40usize, 200usize, 128usize);
    let k_blocks = k.div_ceil(block_size);
    let weights_nk: Vec<f32> = (0..n * k)
        .map(|i| (i as f32 * 0.017).sin() * 1.1 + (i as f32 * 0.0009).cos() * 0.5)
        .collect();
    let activation: Vec<f32> = (0..k)
        .map(|i| (i as f32 * 0.023 + 0.2).cos() * 0.8)
        .collect();
    for &asymmetric in &[false, true] {
        let (packed, scales, zps, dequantized) =
            quantize_8bit(&weights_nk, n, k, block_size, asymmetric);
        let mut values = vec![0u8; n * k];
        let mut scaled_zero_points = vec![0.0f32; n * k_blocks];
        for output in 0..n {
            for block in 0..k_blocks {
                let start = block * block_size;
                let valid = k.saturating_sub(start).min(block_size);
                let zp = zps.as_ref().map_or(128u8, |z| z[output * k_blocks + block]);
                scaled_zero_points[output * k_blocks + block] =
                    scales[output * k_blocks + block] * zp as f32;
                for offset in 0..valid {
                    values[output * k + start + offset] =
                        packed[(output * k_blocks + block) * block_size + offset];
                }
            }
        }
        let mut out = vec![0.0f32; n];
        gemv_nk_u8_i16(
            &activation,
            &values,
            &scales,
            &scaled_zero_points,
            &mut out,
            k,
            n,
            block_size,
        );
        let oracle = reference(&activation, &dequantized, 1, k, n);
        let oracle_rms = rmse(&oracle, &vec![0.0; n]).max(1e-6);
        let rel = rmse(&out, &oracle) / oracle_rms;
        assert!(
            rel <= 1e-3,
            "asymmetric={asymmetric}: gemv_nk_u8_i16 relative RMSE {rel} exceeds 1e-3",
        );
    }
}

/// Regression for the qwen3 "massive activation channel" failure mode: a
/// near-tie between two output rows decided by many small activation
/// channels, alongside one huge channel. int8-activation quantization
/// (ORT's `accuracy_level=4`) crushes the small channels to zero and FLIPS
/// the argmax; the int16-activation path must keep the fp32 winner.
#[test]
fn gemv_nk_u8_i16_preserves_argmax_on_massive_activation_channel() {
    let (n, k, block_size) = (2usize, 128usize, 128usize);
    // Symmetric weights, scale 1, zero-point 128 -> effective w = value - 128.
    // Row0: massive-channel weight 0, small channels +4. Row1: massive 1, 0.
    let mut values = vec![128u8; n * k];
    for value in values.iter_mut().take(k).skip(1) {
        *value = 132; // row0 small channels -> +4
    }
    values[k] = 129; // row1 massive channel -> +1
    let scales = vec![1.0f32; n]; // one block per row
    let scaled_zero_points = vec![128.0f32; n]; // scale * zp
    // Massive channel 0 = 300, all others = 1.
    let mut activation = vec![1.0f32; k];
    activation[0] = 300.0;

    // fp32 oracle from the same effective (dequantized) weights.
    let dequantized: Vec<f32> = values.iter().map(|&v| v as f32 - 128.0).collect();
    let oracle = reference(&activation, &dequantized, 1, k, n);
    let oracle_argmax = argmax(&oracle);

    // int8-activation simulation (per-block symmetric) MUST flip the argmax,
    // proving this case actually exercises the real failure mode.
    let amax = activation.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let i8_scale = amax / 127.0;
    let a_int8: Vec<f32> = activation
        .iter()
        .map(|&v| (v / i8_scale).round().clamp(-127.0, 127.0) * i8_scale)
        .collect();
    let int8_out = reference(&a_int8, &dequantized, 1, k, n);
    assert_ne!(
        argmax(&int8_out),
        oracle_argmax,
        "test is vacuous: int8-activation did not flip the argmax",
    );

    // int16-activation path must match the fp32 oracle argmax.
    let mut out = vec![0.0f32; n];
    gemv_nk_u8_i16(
        &activation,
        &values,
        &scales,
        &scaled_zero_points,
        &mut out,
        k,
        n,
        block_size,
    );
    assert_eq!(
        argmax(&out),
        oracle_argmax,
        "int16-activation flipped the argmax (oracle={oracle:?}, got={out:?})",
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
#[ignore]
fn avx512_microbench() {
    use std::time::Instant;
    if !have_avx512bw() {
        eprintln!("avx512 not available; skipping");
        return;
    }
    let median3 = |mut f: Box<dyn FnMut() -> u64>| -> u64 {
        let mut runs = [f(), f(), f()];
        runs.sort_unstable();
        runs[1]
    };

    // int4: 4096 blocks (K=131072), many rows worth of work.
    let blocks = 4096usize;
    let activation: Vec<i8> = (0..blocks * 32)
        .map(|i| (((i * 37 + 11) % 255) as i32 - 127) as i8)
        .collect();
    let packed: Vec<u8> = (0..blocks * 16)
        .map(|i| ((i * 53 + 7) % 256) as u8)
        .collect();
    // SIMD int4 kernels consume the deinterleaved activation layout.
    let activation_deint = deinterleave_activation_int4(&activation);
    let act_sum8 = activation_block_sums8(&activation_deint, blocks);
    let scales: Vec<f32> = (0..blocks).map(|i| ((i % 17) + 1) as f32 / 100.0).collect();
    let ascales: Vec<f32> = (0..blocks).map(|i| ((i % 11) + 1) as f32 / 50.0).collect();
    let iters = 2000u32;
    let int4_256 = median3(Box::new(|| {
        let t = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            // SAFETY: avxvnni present (implied by avx512vnni box) or 256 path.
            acc += unsafe { int4_dot_row_avxvnni(&activation_deint, &packed, &scales, &ascales) };
        }
        std::hint::black_box(acc);
        t.elapsed().as_nanos() as u64
    }));
    let int4_512 = median3(Box::new(|| {
        let t = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            // SAFETY: avx512 features confirmed above.
            acc += unsafe {
                int4_dot_row_avx512vnni(&activation_deint, &packed, &scales, &ascales, &act_sum8)
            };
        }
        std::hint::black_box(acc);
        t.elapsed().as_nanos() as u64
    }));

    // int16: one big block, group=32 (activation_quant_group), K=65536.
    let k16 = 65536usize;
    let group = 32usize;
    let w16: Vec<u8> = (0..k16).map(|i| ((i * 53 + 11) % 256) as u8).collect();
    let a16: Vec<i16> = (0..k16)
        .map(|i| (((i * 1103) % 65535) as i32 - 32767) as i16)
        .collect();
    let gs: Vec<f32> = (0..k16.div_ceil(group))
        .map(|g| 0.001 * (g % 7 + 1) as f32)
        .collect();
    let iters16 = 2000u32;
    let int16_256 = median3(Box::new(|| {
        let t = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters16 {
            // SAFETY: avx2 present.
            acc += unsafe { block_dot_u8_i16_avx2(&w16, &a16, &gs, group) };
        }
        std::hint::black_box(acc);
        t.elapsed().as_nanos() as u64
    }));
    let int16_512 = median3(Box::new(|| {
        let t = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters16 {
            // SAFETY: avx512bw confirmed above.
            acc += unsafe { block_dot_u8_i16_avx512bw(&w16, &a16, &gs, group) };
        }
        std::hint::black_box(acc);
        t.elapsed().as_nanos() as u64
    }));

    eprintln!(
        "MICROBENCH (median-of-3, {iters} iters):\n\
             int4  256-bit avxvnni : {:>10.3} ms\n\
             int4  512-bit avx512  : {:>10.3} ms  ({:.2}x)\n\
             int16 256-bit avx2    : {:>10.3} ms\n\
             int16 512-bit avx512bw: {:>10.3} ms  ({:.2}x)",
        int4_256 as f64 / 1e6,
        int4_512 as f64 / 1e6,
        int4_256 as f64 / int4_512 as f64,
        int16_256 as f64 / 1e6,
        int16_512 as f64 / 1e6,
        int16_256 as f64 / int16_512 as f64,
    );
}
