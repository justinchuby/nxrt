use super::*;

#[cfg(target_arch = "aarch64")]
#[test]
fn matmulnbits_arm64_asymmetric_decode_respects_route_policy() {
    let _probe = lock_dispatch_probe();
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let (k, n, block_size) = (1024usize, 1024usize, 128usize);
    // A compiled reference is not a routing capability. Apple policy
    // disables KAI/MLAS QNBit decode by default; those hosts must still
    // execute the correct native int8 fallback, without an f32 expansion.
    let direct = selected_dot_kernel().supports_int4_direct(block_size, true);
    assert_eq!(
        direct,
        DotKernel::arm64_kai_sdot_direct_enabled(),
        "int4-direct dispatch support must follow the per-OS KAI policy"
    );
    let blocks = k.div_ceil(block_size);
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 17 % 127) as f32 - 63.0) / 50.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 31 % 251) as f32 - 125.0) / 50.0)
        .collect();
    let (packed, scales, zero_points, dequantized) = quantize(&weights, n, k, block_size, true);
    let zero_points = zero_points.expect("asymmetric quantization emits qzeros");
    let expected = reference(&activations, &dequantized, 1, k, n);
    let mut kernel = accuracy4_kernel(k, n, block_size);
    kernel.set_constant_inputs(&[false, true, true, true]);
    let a = Owned::f32(&[1, k], &activations);
    let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
    let scales = Owned::f32(&[n, blocks], &scales);
    let zps = Owned::u8(&[n, blocks.div_ceil(2)], &zero_points);
    let mut y = Owned::zeros_f32(&[1, n]);
    let before = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed);

    kernel
        .execute_prepared(
            &[a.view(), b.view(), scales.view(), zps.view()],
            &mut [y.view_mut()],
        )
        .unwrap();
    let reached_kai = KAI_SDOT_M1_TEST_CALLS.load(Ordering::Relaxed) > before;

    if direct {
        assert!(
            reached_kai || false,
            "a supported direct int4 route must reach KAI or MLAS QNBit"
        );
    } else {
        assert!(
            !reached_kai,
            "KAI executed despite the resolved platform policy"
        );
    }
    if reached_kai {
        assert!(kernel.native_packs.packed_kai_qsi4_weight.get().is_some());
        assert!(kernel.native_packs.int8_weight.get().is_none());
    } else {
        assert!(!direct);
        assert!(
            kernel.native_packs.int8_weight.get().is_some(),
            "a disabled direct route must use the native int8 representation"
        );
    }
    assert!(
        cached_dense_weight(&kernel).is_none(),
        "accuracy-4 decode must not fall through to a full f32 expansion"
    );
    assert_qai8dxp_close(&y.to_f32(), &expected);
}

#[test]
fn matmulnbits_accuracy4_vnni_matches_scalar_when_available() {
    let activation: Vec<u8> = (0..128).map(|i| ((i * 29 + 7) % 255) as u8).collect();
    let weight: Vec<i8> = (0..128).map(|i| ((i * 17 % 31) as i8) - 15).collect();
    let scalar = dot_u8_i8(&activation, &weight, DotKernel::Scalar);
    let selected = selected_dot_kernel();
    #[cfg(target_arch = "x86_64")]
    if crate::isa::avx_vnni() || crate::isa::avx512_vnni() {
        assert_ne!(
            selected,
            DotKernel::Scalar,
            "a VNNI CPU must select the VNNI path"
        );
    }
    assert_eq!(dot_u8_i8(&activation, &weight, selected), scalar);

    // Any AVX2 host (VNNI or not) must select a real SIMD kernel, never
    // Scalar, and the forced Avx2 dot must stay bit-exact vs Scalar.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        assert_ne!(
            selected,
            DotKernel::Scalar,
            "an AVX2 CPU must not select Scalar"
        );
        assert_eq!(dot_u8_i8(&activation, &weight, DotKernel::Avx2), scalar);
    }

    let activations: Vec<f32> = (0..256)
        .map(|i| ((i * 23 % 53) as f32 - 26.0) / 17.0)
        .collect();
    let values: Vec<i8> = (0..384).map(|i| ((i * 11 % 16) as i8) - 8).collect();
    let block_sums = values
        .as_chunks::<128>()
        .0
        .iter()
        .map(|block| block.iter().map(|&value| value as i32).sum())
        .collect();
    let prepacked = Int8Weight {
        values,
        scales: vec![0.01, 0.02, 0.03],
        block_sums,
    };
    let mut scalar_output = vec![0.0; 6];
    let mut selected_output = vec![0.0; 6];
    int8_matmul(
        &activations,
        &prepacked,
        &mut scalar_output,
        2,
        128,
        3,
        128,
        DotKernel::Scalar,
    );
    int8_matmul(
        &activations,
        &prepacked,
        &mut selected_output,
        2,
        128,
        3,
        128,
        selected,
    );
    assert_close(&selected_output, &scalar_output);
}

/// End-to-end forced-AMX parity: drive the int4 `accuracy_level=4` CompInt8
/// prefill (`M > 1`) through the AMX INT8 tile GEMM and confirm it is
/// **bit-identical** to the `DotKernel::Scalar` reference across block sizes
/// (32/64/128) and tile-unaligned `M`/`N`/`K` tails. AMX `tdpbusd` performs
/// exact `u8 x i8 -> i32` tile MACs and the per-block `f32` scaling is
/// applied in the same order as the scalar path, so the outputs must match
/// exactly (not merely `assert_close`). Mirrors the forced-Avx2/Neon dot
/// parity tests. Skipped on hosts without AMX (e.g. pre-Sapphire-Rapids CI).
#[cfg(target_arch = "x86_64")]
#[test]
fn int8_matmul_amx_matches_scalar_prefill() {
    if !crate::isa::amx_int8() {
        eprintln!("skipping: AMX-INT8 not available on this host");
        return;
    }

    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // (m, k, n, block_size): full tiles, M/N tails, K tails within a block,
    // multi-sub-tile blocks (128), and a large multi-tile shape.
    let cases = [
        (16usize, 64usize, 16usize, 32usize),
        (17, 128, 20, 32),
        (33, 96, 7, 32),
        (64, 256, 64, 64),
        (128, 512, 100, 128),
        (200, 100, 48, 32),
        (16, 33, 16, 32),
        (48, 130, 40, 64),
    ];

    for &(m, k, n, block_size) in &cases {
        assert!(amx::amx_block_size_supported(block_size));
        let k_blocks = k.div_ceil(block_size);
        let padded_k = k_blocks * block_size;

        let activations: Vec<f32> = (0..m * k)
            .map(|_| ((next() % 4000) as f32 - 2000.0) / 173.0)
            .collect();
        // Weight values: random int8 in the valid K range, zero in the
        // per-row padded tail (exactly how `prepack_int8_weight` fills it).
        let values: Vec<i8> = (0..n * padded_k)
            .map(|index| {
                let col = index % padded_k;
                if col >= k {
                    0
                } else {
                    ((next() % 15) as i8) - 7
                }
            })
            .collect();
        let scales: Vec<f32> = (0..n * k_blocks)
            .map(|_| (next() % 100) as f32 / 5000.0 + 0.001)
            .collect();
        let block_sums: Vec<i32> = (0..n * k_blocks)
            .map(|index| {
                let start = index * block_size;
                values[start..start + block_size]
                    .iter()
                    .map(|&w| w as i32)
                    .sum()
            })
            .collect();
        let weight = Int8Weight {
            values,
            scales,
            block_sums,
        };

        let mut scalar_out = vec![0.0f32; m * n];
        int8_matmul(
            &activations,
            &weight,
            &mut scalar_out,
            m,
            k,
            n,
            block_size,
            DotKernel::Scalar,
        );

        let mut amx_out = vec![0.0f32; m * n];
        amx::int8_matmul_amx(&activations, &weight, &mut amx_out, m, k, n, block_size);

        assert_eq!(
            amx_out, scalar_out,
            "AMX prefill diverged from scalar for m={m} k={k} n={n} block_size={block_size}"
        );
    }
}

#[test]
fn matmulnbits_direct_int4_gemv_matches_int8_reference() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (77usize, 9usize, 32usize);
    let blocks = k.div_ceil(block_size);
    let padded_k = blocks * block_size;
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i * 23 % 53) as f32 - 26.0) / 17.0)
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 12.0)
        .collect();
    let (packed, scales, _, _) = quantize(&weights, n, k, block_size, false);
    let packed_weight = PackedInt4Weight {
        values: packed.clone(),
        scales: scales.clone(),
    };
    let kernel = accuracy4_kernel(k, n, block_size);
    let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
    let scales_tensor = Owned::f32(&[n, blocks], &scales);
    let int8_weight = kernel
        .prepack_int8_weight(&b.view(), &scales_tensor.view(), None)
        .unwrap();
    let mut expected = vec![0.0; n];
    let mut scalar = vec![0.0; n];
    let mut actual = vec![0.0; n];
    int8_matmul(
        &activations,
        &int8_weight,
        &mut expected,
        1,
        k,
        n,
        block_size,
        DotKernel::Scalar,
    );
    int4_matmul_m1(
        &activations,
        &packed_weight,
        &mut scalar,
        k,
        n,
        block_size,
        DotKernel::Scalar,
    );
    int4_matmul_m1(
        &activations,
        &packed_weight,
        &mut actual,
        k,
        n,
        block_size,
        selected_dot_kernel(),
    );
    assert_eq!(
        padded_k,
        activations.len().div_ceil(block_size) * block_size
    );
    for (index, ((&actual, &scalar), &expected)) in
        actual.iter().zip(&scalar).zip(&expected).enumerate()
    {
        let tolerance = 1e-4 + 1e-5 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: direct int4={actual}, int8 reference={expected}, tolerance={tolerance}"
        );
        assert!(
            (scalar - expected).abs() <= tolerance,
            "index {index}: scalar int4={scalar}, int8 reference={expected}, tolerance={tolerance}"
        );
    }
}

/// Root-cause regression: cross-K-block magnitude spread is exactly what
/// broke the old single-scale (per-row) CompInt8 quant -- the largest block
/// set one row scale that crushed every smaller block's int8 codes, leaving
/// native ~2.6x less accurate than ORT. Per-block activation scaling
/// (ORT/MLAS `QuantizeARow_CompInt8`) must keep BOTH accuracy-level-4 hand
/// paths (int4 GEMV and the int4->int8 GEMM) within ORT-class error of the
/// dequantized-f32 oracle, and must be materially better than per-row.
#[test]
fn matmulnbits_compint8_per_block_activation_tracks_dequant_f32_oracle() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (256usize, 8usize, 32usize);
    let blocks = k.div_ceil(block_size);

    // Anti-correlated magnitudes: block 0 has a large activation amplitude but
    // tiny weights, while every other block has a small activation amplitude
    // paired with large weights. A per-row scale is pinned by block 0 and
    // crushes the small-activation blocks to a handful of int8 levels -- yet
    // those blocks carry most of the output signal (large weights), so the
    // per-row error is large. Per-block scaling keeps each block at full
    // int8 resolution. This mirrors the real Qwen/Phi CompInt8 divergence.
    let amp_a = |block: usize| if block == 0 { 2.5 } else { 0.06 };
    let amp_w = |block: usize| if block == 0 { 0.05 } else { 1.5 };
    let activations: Vec<f32> = (0..k)
        .map(|i| ((i as f32 * 0.37).sin()) * amp_a(i / block_size))
        .collect();
    let weights: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32 * 0.11).cos()) * amp_w((i % k) / block_size))
        .collect();
    let (packed, scales, _, dequantized) = quantize(&weights, n, k, block_size, false);
    let oracle = reference(&activations, &dequantized, 1, k, n);
    let oracle_rms = rmse(&oracle, &vec![0.0; n]);

    let packed_weight = PackedInt4Weight {
        values: packed.clone(),
        scales: scales.clone(),
    };
    let mut int4_out = vec![0.0; n];
    int4_matmul_m1(
        &activations,
        &packed_weight,
        &mut int4_out,
        k,
        n,
        block_size,
        DotKernel::Scalar,
    );

    let kernel = accuracy4_kernel(k, n, block_size);
    let b = Owned::u8(&[n, blocks, block_size / 2], &packed);
    let scales_tensor = Owned::f32(&[n, blocks], &scales);
    let int8_weight = kernel
        .prepack_int8_weight(&b.view(), &scales_tensor.view(), None)
        .unwrap();
    let mut int8_out = vec![0.0; n];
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

    // ORT-class accuracy is a small *relative* error vs the f32 oracle.
    let int4_rel = rmse(&int4_out, &oracle) / oracle_rms;
    let int8_rel = rmse(&int8_out, &oracle) / oracle_rms;
    assert!(
        int4_rel <= 5e-3,
        "per-block int4 CompInt8 relative RMSE {int4_rel} exceeds ORT-class 5e-3",
    );
    assert!(
        int8_rel <= 5e-3,
        "per-block int8 CompInt8 relative RMSE {int8_rel} exceeds ORT-class 5e-3",
    );

    let per_row_rel = rmse(
        &activation_quant_oracle(&activations, &dequantized, k, n, block_size, false),
        &oracle,
    ) / oracle_rms;
    let per_block_rel = rmse(
        &activation_quant_oracle(&activations, &dequantized, k, n, block_size, true),
        &oracle,
    ) / oracle_rms;
    assert!(
        per_block_rel < per_row_rel * 0.25,
        "per-block activation quant ({per_block_rel}) must be far better than per-row ({per_row_rel})",
    );
}

/// Fixed-form of the CompInt8 argmax-reversal characterization (the bug seen
/// at Qwen2.5-Coder-7B decode index 23 and Phi-3.5-mini index 2): at a near
/// tie the native accuracy-level-4 path must pick the SAME greedy winner as
/// the dequantized-f32 oracle. Activations carry cross-block magnitude spread
/// so the old per-row scale is exercised. The near-tie window is kept
/// comfortably above 2x the ORT-class per-output error (measured relative to
/// the output magnitude) so a passing argmax is a real accuracy result.
#[test]
fn matmulnbits_compint8_argmax_matches_dequant_f32_oracle_at_near_tie() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (128usize, 2usize, 32usize);
    let mut checked = 0usize;
    for seed in 1..=400u32 {
        let s = seed as f32;
        let activations: Vec<f32> = (0..k)
            .map(|i| {
                let block = (i / block_size) as f32;
                ((i as f32 * 0.017 + s * 0.013).sin()) * (0.05 + 0.45 * block)
            })
            .collect();
        let weights: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 * 0.011 + s * 0.019).cos())
            .collect();
        let (packed, scales, _, dequantized) = quantize(&weights, n, k, block_size, false);
        let oracle = reference(&activations, &dequantized, 1, k, n);
        let oracle_rms = rmse(&oracle, &vec![0.0; n]).max(1e-6);
        let margin_rel = (oracle[1] - oracle[0]).abs() / oracle_rms;
        // Genuine relative near-ties only, but wide enough that ORT-class
        // error (< 0.5% relative) cannot legitimately flip the winner.
        if !(0.02..=0.08).contains(&margin_rel) {
            continue;
        }
        checked += 1;
        let packed_weight = PackedInt4Weight {
            values: packed.clone(),
            scales: scales.clone(),
        };
        let mut native = vec![0.0; n];
        int4_matmul_m1(
            &activations,
            &packed_weight,
            &mut native,
            k,
            n,
            block_size,
            selected_dot_kernel(),
        );
        let case_rel = rmse(&native, &oracle) / oracle_rms;
        assert!(
            case_rel <= 5e-3,
            "seed {seed}: native CompInt8 relative RMSE {case_rel} exceeds ORT-class 5e-3",
        );
        assert_eq!(
            usize::from(native[1] > native[0]),
            usize::from(oracle[1] > oracle[0]),
            "seed {seed}: native CompInt8 argmax != f32 oracle (margin_rel {margin_rel}, native {native:?}, oracle {oracle:?})",
        );
    }
    assert!(
        checked >= 5,
        "deterministic search must exercise several near-tie cases (got {checked})",
    );
}

/// Divergence-class guard for the Phi-3.5-mini int4 (block-32, acc-level-4)
/// native-vs-ORT greedy split at decode index 65 (native picks token 263, ORT
/// picks 6455). An independent fp32/fp16/bf16 oracle (the same `model.onnx`
/// run through ONNX Runtime with every `MatMulNBits` `accuracy_level`
/// rewritten to 1/2/3) selects 263 by a +0.0128 logit margin (~0.02% of the
/// ~59.7 logit); ONLY `accuracy_level=4` (int8 *activation* quantization)
/// flips the winner to 6455. Native matches the high-precision oracle, so per
/// project policy native is KEPT as the more-accurate backend.
///
/// The end-to-end flip is a whole-graph accumulation effect, but its root
/// mechanism is int8 activation quantization tipping a razor-thin logit race
/// -- the same class Ridley proved on qwen3-0.6b. This pins that mechanism at
/// the kernel level, model-independently: on genuine near-ties, the loose
/// per-ROW int8 activation scale (one cross-block outlier crushes the smaller
/// blocks' int8 codes) reverses the fp32-reference argmax, while native's
/// decode kernel -- which quantizes activations per BLOCK -- must preserve the
/// fp32-reference winner on EVERY near-tie. A regression that reverted native
/// to a per-row (or otherwise looser) activation scale would reintroduce
/// exactly this greedy-token divergence, and this test would catch it.
#[test]
fn int4_decode_preserves_f32_argmax_where_per_row_int8_activation_flips() {
    let _probe = lock_dispatch_probe();
    let (k, n, block_size) = (128usize, 2usize, 32usize);
    let mut near_ties = 0usize;
    let mut per_row_flips = 0usize;
    for seed in 1..=4000u32 {
        let s = seed as f32;
        // Anti-correlated magnitude spread: block 0 pairs a large activation
        // outlier with tiny weights (it pins any per-row activation scale and
        // crushes every other block to a few int8 codes) while the remaining
        // blocks pair small activations with large weights (they carry the
        // output signal). This is the CompInt8 failure geometry from the real
        // Qwen/Phi divergences.
        let activations: Vec<f32> = (0..k)
            .map(|i| {
                let amp = if i / block_size == 0 { 3.0 } else { 0.05 };
                (i as f32 * 0.017 + s * 0.013).sin() * amp
            })
            .collect();
        let weights: Vec<f32> = (0..n * k)
            .map(|i| {
                let amp = if (i % k) / block_size == 0 { 0.03 } else { 1.5 };
                (i as f32 * 0.011 + s * 0.019).cos() * amp
            })
            .collect();
        let (packed, scales, _, dequantized) = quantize(&weights, n, k, block_size, false);
        let oracle = reference(&activations, &dequantized, 1, k, n);
        let oracle_rms = rmse(&oracle, &vec![0.0; n]).max(1e-6);
        let margin_rel = (oracle[1] - oracle[0]).abs() / oracle_rms;
        // Genuine near-ties only. The upper bound keeps the race tight; the
        // lower bound stays above native's per-block int8 error so a passing
        // argmax is a real accuracy result, not luck.
        if !(0.005..=0.08).contains(&margin_rel) {
            continue;
        }
        near_ties += 1;
        let oracle_argmax = usize::from(oracle[1] > oracle[0]);

        // The loose per-row int8 activation scale (the failure mode): it may
        // flip the greedy winner. We only *witness* that it happens on this
        // family; native must never do the same.
        let per_row = activation_quant_oracle(&activations, &dequantized, k, n, block_size, false);
        if usize::from(per_row[1] > per_row[0]) != oracle_argmax {
            per_row_flips += 1;
        }

        // Native's real int4 block-32 decode kernel (per-block int8
        // activation). It must keep the fp32-reference argmax on every
        // near-tie -- both scalar and the host-selected SIMD kernel.
        let packed_weight = PackedInt4Weight {
            values: packed.clone(),
            scales: scales.clone(),
        };
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut kernels = vec![DotKernel::Scalar, selected_dot_kernel()];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            kernels.push(DotKernel::Avx2);
        }
        for kernel in kernels {
            let mut native = vec![0.0; n];
            int4_matmul_m1(
                &activations,
                &packed_weight,
                &mut native,
                k,
                n,
                block_size,
                kernel,
            );
            assert_eq!(
                usize::from(native[1] > native[0]),
                oracle_argmax,
                "seed {seed} ({kernel:?}): native per-block int4 decode flipped the fp32 \
                     argmax at a near-tie (margin_rel {margin_rel}, native {native:?}, \
                     oracle {oracle:?}) -- this is the Phi-3.5 index-65 divergence class",
            );
        }
    }
    assert!(
        near_ties >= 20,
        "deterministic search must exercise many near-ties (got {near_ties})",
    );
    assert!(
        per_row_flips >= 3,
        "the per-row int8 activation failure mode must actually flip some near-ties \
             (got {per_row_flips}); otherwise this test does not witness the divergence class",
    );
}
