use super::*;

#[test]
fn graph_projection_resolves_dynamic_prefix_without_activations() {
    let (graph, node) = model_node("mxfp4", &[1, 32], &[5, 1, 17], &[1, 5], 32, 5, false);
    let kernel = kernel(&graph, node);
    for rows in [0, 1, 7] {
        let shape = [2, rows, 32];
        assert_eq!(
            kernel
                .resolve_output_shapes(&[TensorMetadata::new(DataType::Float32, &shape, true)])
                .unwrap(),
            Some(vec![vec![2, rows, 5]])
        );
    }
    assert!(
        kernel
            .resolve_output_shapes(&[TensorMetadata::new(DataType::Float32, &[2, 31], true)])
            .is_err()
    );
}

#[test]
fn execution_refinement_selects_current_pool_and_consumes_plan() {
    use std::num::NonZeroUsize;
    const R: usize = 3;
    const K: usize = 32;
    const N: usize = 64;
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut kernel = one.install(|| BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: K,
        n: N,
        format: BlockFormat::Mxfp4,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::with_limit(0)),
    });
    let mut packed = Vec::new();
    for _ in 0..N {
        packed.push(127);
        packed.extend([0x22; 16]);
    }
    let x = Owned::f32(&[R, K], &[1.; R * K]);
    let w = Owned::u8(&[N, 1, 17], &packed);
    let mut y = Owned::zeros_f32(&[R, N]);
    for target in [&four, &one, &four] {
        let width = target.current_num_threads();
        let kernel = &mut kernel;
        let (x, w, y) = (&x, &w, &mut y);
        target.install(move || {
            let inputs = [x.view(), w.view()];
            let metadata = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect::<Vec<_>>();
            let cached = kernel.workspace_requirement(&metadata, &[]).unwrap();
            assert!(matches!(
                cached,
                nxrt_ep_api::WorkspacePreparation::Deferred
            ));
            let req = kernel
                .workspace_requirement_for_execution(&inputs, &[], &metadata, &[], Some(cached))
                .unwrap()
                .initial_requirement()
                .unwrap();
            let tile = if super::super::super::matmul::serial_projection_is_portable() {
                4
            } else {
                1
            };
            let expected = (2 * R * N + width * tile * K) * 4;
            assert_eq!(req.capacity.minimum(), expected as u64);
            let mut scratch = vec![f32::NAN; expected / 4 + 7];
            scratch[expected / 4..].fill(83.);
            let view = WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(scratch.as_mut_ptr().cast()),
                expected,
            );
            for preparation in [Some(cached), None] {
                let queries_before = WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get);
                assert_eq!(
                    kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[y.view_mut()],
                            &metadata,
                            &[],
                            preparation
                        )
                        .unwrap()
                        .initial_requirement()
                        .unwrap(),
                    req
                );
                assert_eq!(
                    WORKSPACE_METADATA_QUERIES.with(std::cell::Cell::get) - queries_before,
                    0,
                    "live refinement must not issue a metadata query"
                );
                let selected = kernel
                    .prepared_projection
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .projection;
                let explicit = super::super::super::decoded_projection::DecodedProjectionPlan::new(
                    NonZeroUsize::new(width).unwrap(),
                    NonZeroUsize::new(tile).unwrap(),
                );
                assert_eq!(
                    selected.layout(R, K, N).unwrap().bytes(),
                    explicit.layout(R, K, N).unwrap().bytes()
                );
                kernel
                    .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view))
                    .unwrap();
                assert!(y.to_f32().iter().all(|v| *v == K as f32));
                assert!(scratch[expected / 4..].iter().all(|v| *v == 83.));
                let unchanged = y.bytes.clone();
                assert!(
                    kernel
                        .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view))
                        .unwrap_err()
                        .to_string()
                        .contains("absent or consumed")
                );
                kernel
                    .workspace_requirement_for_execution(
                        &inputs,
                        &[y.view_mut()],
                        &metadata,
                        &[],
                        None,
                    )
                    .unwrap();
                let mut invalid = metadata.clone();
                invalid[0].present = false;
                assert!(
                    kernel
                        .workspace_requirement_for_execution(
                            &inputs,
                            &[y.view_mut()],
                            &invalid,
                            &[],
                            None
                        )
                        .is_err()
                );
                assert!(
                    kernel
                        .execute_admitted_with_workspace(&inputs, &mut [y.view_mut()], Some(view))
                        .unwrap_err()
                        .to_string()
                        .contains("absent or consumed")
                );
                assert_eq!(y.bytes, unchanged);
            }
        });
    }
}

#[test]
fn prepared_projection_fills_caller_destination_and_preserves_separate_previous_output() {
    for format in [BlockFormat::Mxfp4, BlockFormat::Q8_0] {
        for (rows, k, n) in [
            (0, 32, 13),
            (1, 32, 13),
            (3, 35, 13),
            (3, 32, 1),
            (3, 0, 13),
            (3, 32, 0),
        ] {
            let packed = packed_for_format(format, 1, n, k);
            let input: Vec<_> = (0..rows * k).map(|i| (i % 19) as f32 / 100.).collect();
            let bias: Vec<_> = (0..n).map(|i| i as f32 / 10.).collect();
            let expected =
                linear_packed_grouped(format, &packed, &input, rows, k, n, Some(&bias)).unwrap();
            let plan = projection_plan();
            let mut scratch = vec![f32::NAN; plan.layout(rows, k, n).unwrap().bytes() / 4];
            let mut actual = vec![f32::NAN; rows * n];
            linear_packed_prepared(
                format,
                &packed,
                &input,
                rows,
                k,
                n,
                Some(&bias),
                plan,
                &mut ProjectionScratch::test_binding(&mut scratch),
                &mut actual,
            )
            .unwrap();
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{format:?} rows={rows} K={k} N={n}"
            );
            scratch.fill(f32::NEG_INFINITY);
            let mut next = vec![f32::NEG_INFINITY; rows * n];
            linear_packed_prepared(
                format,
                &packed,
                &input,
                rows,
                k,
                n,
                Some(&bias),
                plan,
                &mut ProjectionScratch::test_binding(&mut scratch),
                &mut next,
            )
            .unwrap();
            assert_eq!(
                actual, next,
                "later projection overwrites scratch without modifying previous owned output"
            );
        }
    }
}

#[test]
fn prepared_projection_bounds_caller_target_and_rejects_invalid_extents_before_writes() {
    let (rows, k, n) = (3, 35, 13);
    let format = BlockFormat::Mxfp4;
    let packed = packed_for_format(format, 1, n, k);
    let input = vec![0.125; rows * k];
    let bias = vec![0.5; n];
    let expected = linear_packed_grouped(format, &packed, &input, rows, k, n, Some(&bias)).unwrap();
    let plan = projection_plan();
    let scratch_len = plan.layout(rows, k, n).unwrap().bytes() / 4;
    let mut scratch = vec![f32::NAN; scratch_len];
    let guard = 123.5f32;
    let elements = rows * n;
    let mut backing = vec![guard; elements + 2];
    linear_packed_prepared(
        format,
        &packed,
        &input,
        rows,
        k,
        n,
        Some(&bias),
        plan,
        &mut ProjectionScratch::test_binding(&mut scratch),
        &mut backing[1..1 + elements],
    )
    .unwrap();
    assert_eq!(backing[0], guard);
    assert_eq!(backing[elements + 1], guard);
    assert_eq!(&backing[1..1 + elements], expected);
    for (packed_len, input_len, output_len, workspace_len, extra_bias) in [
        (packed.len() - 1, input.len(), elements, scratch_len, false),
        (packed.len(), input.len() - 1, elements, scratch_len, false),
        (packed.len(), input.len(), elements, scratch_len, true),
        (packed.len(), input.len(), 0, scratch_len, false),
        (packed.len(), input.len(), elements - 1, scratch_len, false),
        (packed.len(), input.len(), elements + 1, scratch_len, false),
        (packed.len(), input.len(), elements, 0, false),
        (packed.len(), input.len(), elements, scratch_len - 1, false),
    ] {
        let mut output = vec![guard; output_len];
        let bias = vec![0.5; n + usize::from(extra_bias)];
        let error = linear_packed_prepared(
            format,
            &packed[..packed_len],
            &input[..input_len],
            rows,
            k,
            n,
            Some(&bias),
            plan,
            &mut ProjectionScratch::test_binding(&mut scratch[..workspace_len]),
            &mut output,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("geometry mismatch")
                || error.contains("disagree with plan")
                || error.contains("initialized scratch"),
            "{error}"
        );
        assert!(
            output
                .iter()
                .all(|value| value.to_bits() == guard.to_bits()),
            "invalid geometry modified caller staging: {error}"
        );
    }
}

#[test]
fn mxfp4_known_block_matches_ocp_e2m1_and_llama_layout() {
    let mut packed = vec![127u8];
    packed.extend((0u8..16).map(|code| code | (code << 4)));
    let view = Owned::u8(&[1, 1, 17], &packed);
    let kernel = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: 32,
        n: 1,
        format: BlockFormat::Mxfp4,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = kernel.dequantize_weight_kn(&view.view()).unwrap();
    let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut expected = Vec::with_capacity(32);
    expected.extend(values);
    expected.extend(values.map(|value| -value));
    expected.extend(values);
    expected.extend(values.map(|value| -value));
    assert_eq!(actual, expected);
}

#[test]
fn e8m0_decode_covers_subnormal_extremes_and_nan() {
    assert_eq!((e8m0_half_scale(0) * 2.0).to_bits(), 0x0040_0000);
    assert_eq!((e8m0_half_scale(1) * 2.0).to_bits(), 0x0080_0000);
    assert_eq!(e8m0_half_scale(127), 0.5);
    assert_eq!(e8m0_half_scale(128), 1.0);
    assert_eq!((e8m0_half_scale(254) * 2.0).to_bits(), 0x7f00_0000);
    assert!(e8m0_half_scale(255).is_nan());
}

#[test]
fn simd_nibble_decoders_match_scalar_bit_exact_for_all_exponents_and_scales() {
    // Exhaustively verify MXFP4 across all 256 E8M0 exponents (including 0, 1,
    // 253, 254, and 255 where zero nibbles must decode to +0.0 rather than NaN).
    let mxfp4_simd = BlockFormat::Mxfp4.decoder();
    let mxfp4_scalar = BlockFormat::Mxfp4.scalar_decoder();
    let mut mxfp4_block = [0u8; MXFP4_BLOCK_BYTES];
    for j in 0..16 {
        mxfp4_block[1 + j] = (j as u8) | (((15 - j) as u8) << 4);
    }
    for exp in 0u8..=255 {
        mxfp4_block[0] = exp;
        let mut got = [0.0f32; MXFP4_QK];
        let mut want = [0.0f32; MXFP4_QK];
        mxfp4_simd(&mxfp4_block, &mut got);
        mxfp4_scalar(&mxfp4_block, &mut want);
        for (lane, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                "Mxfp4 exp={exp} lane={lane}: got={g:?} ({:#x}), want={w:?} ({:#x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    // Verify IQ4_NL and IQ4_XS across normal, negative, zero, subnormal, Inf, and NaN FP16 scales.
    let fp16_scales: [u16; 8] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest subnormal
        0x3c00, // 1.0
        0xbc00, // -1.0
        0x7bff, // max finite
        0x7c00, // +Inf
        0x7e00, // NaN
    ];
    let iq4_nl_simd = BlockFormat::Iq4Nl.decoder();
    let iq4_nl_scalar = BlockFormat::Iq4Nl.scalar_decoder();
    let mut iq4_nl_block = [0u8; IQ4_NL_BLOCK_BYTES];
    for j in 0..16 {
        iq4_nl_block[2 + j] = (j as u8) | (((j * 5 + 3) as u8 & 0x0f) << 4);
    }
    for scale_bits in fp16_scales {
        iq4_nl_block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        let mut got = [0.0f32; IQ4_NL_QK];
        let mut want = [0.0f32; IQ4_NL_QK];
        iq4_nl_simd(&iq4_nl_block, &mut got);
        iq4_nl_scalar(&iq4_nl_block, &mut want);
        for (lane, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                "Iq4Nl scale={scale_bits:#06x} lane={lane}: got={g:?}, want={w:?}"
            );
        }
    }

    let iq4_xs_simd = BlockFormat::Iq4Xs.decoder();
    let iq4_xs_scalar = BlockFormat::Iq4Xs.scalar_decoder();
    let mut iq4_xs_block = [0u8; IQ4_XS_BLOCK_BYTES];
    iq4_xs_block[2..4].copy_from_slice(&0b11_10_01_00_11_10_01_00u16.to_le_bytes());
    iq4_xs_block[4..8].copy_from_slice(&[0x1f, 0x37, 0x82, 0xe4]);
    for (i, byte) in iq4_xs_block[8..].iter_mut().enumerate() {
        *byte = ((i * 37 + 11) & 0xff) as u8;
    }
    for scale_bits in fp16_scales {
        iq4_xs_block[..2].copy_from_slice(&scale_bits.to_le_bytes());
        let mut got = [0.0f32; IQ_SUPER_QK];
        let mut want = [0.0f32; IQ_SUPER_QK];
        iq4_xs_simd(&iq4_xs_block, &mut got);
        iq4_xs_scalar(&iq4_xs_block, &mut want);
        for (lane, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                "Iq4Xs scale={scale_bits:#06x} lane={lane}: got={g:?}, want={w:?}"
            );
        }
    }
}

#[test]
fn glm52_k_quant_and_q8_known_blocks_match_ggml_layouts() {
    let mut q2 = vec![0u8; Q2_K_BLOCK_BYTES];
    q2[0] = 0x32;
    q2[80..82].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    q2[82..84].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());

    let mut q3 = vec![0u8; Q3_K_BLOCK_BYTES];
    q3[108..110].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());

    let mut q5 = vec![0u8; Q5_K_BLOCK_BYTES];
    q5[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    q5[2..4].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
    q5[4] = 2;
    q5[8] = 3;

    let mut q6 = vec![0u8; Q6_K_BLOCK_BYTES];
    q6[192] = 2;
    q6[208..210].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());

    let mut q8 = vec![0u8; Q8_0_BLOCK_BYTES];
    q8[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    q8[2] = (-4i8) as u8;

    for (format, block, expected) in [
        (BlockFormat::Q2K, q2, -0.75),
        (BlockFormat::Q3K, q3, 64.0),
        (BlockFormat::Q5K, q5, -0.75),
        (BlockFormat::Q6K, q6, -32.0),
        (BlockFormat::Q8_0, q8, -2.0),
    ] {
        let mut output = vec![0.0; format.qk()];
        format.scalar_decoder()(&block, &mut output);
        assert_eq!(output[0], expected, "{format:?}");
    }
}

#[test]
fn mxfp4_batched_matmul_with_partial_block_and_bias_matches_reference() {
    let (m, k, n): (usize, usize, usize) = (2, 45, 2);
    let blocks = k.div_ceil(32);
    let mut packed = vec![0u8; n * blocks * MXFP4_BLOCK_BYTES];
    let mut weight_nk = vec![0.0f32; n * k];
    for output in 0..n {
        for block in 0..blocks {
            let start = (output * blocks + block) * MXFP4_BLOCK_BYTES;
            packed[start] = 127 + output as u8;
            for j in 0..16 {
                let low = ((j + block + output) % 16) as u8;
                let high = ((15 + output - (j % 2)) % 16) as u8;
                packed[start + 1 + j] = low | (high << 4);
            }
            let mut decoded = [0.0; 32];
            decode_mxfp4_block(&packed[start..start + MXFP4_BLOCK_BYTES], &mut decoded);
            for offset in 0..(k - block * 32).min(32) {
                weight_nk[output * k + block * 32 + offset] = decoded[offset];
            }
        }
    }
    let activations: Vec<f32> = (0..m * k)
        .map(|index| ((index * 7 % 19) as f32 - 9.0) / 8.0)
        .collect();
    let bias = [0.25, -0.5];
    let mut expected = vec![0.0; m * n];
    for row in 0..m {
        for output in 0..n {
            expected[row * n + output] = bias[output]
                + (0..k)
                    .map(|inner| activations[row * k + inner] * weight_nk[output * k + inner])
                    .sum::<f32>();
        }
    }

    let (graph, node) = model_node("mxfp4", &[m, k], &[n, blocks, 17], &[m, n], k, n, true);
    let kernel = kernel(&graph, node);
    let a = Owned::f32(&[m, k], &activations);
    let b = Owned::u8(&[n, blocks, 17], &packed);
    let bias = Owned::f32(&[n], &bias);
    let mut y = Owned::zeros_f32(&[m, n]);
    kernel
        .execute_prepared(&[a.view(), b.view(), bias.view()], &mut [y.view_mut()])
        .unwrap();
    for (actual, expected) in y.to_f32().iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
    }
}

#[test]
fn block_quantized_matmul_manifest_counter_proves_dense_f32_dequant_dispatch() {
    let before =
        BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    let (graph, node) = model_node("mxfp4", &[1, 32], &[1, 1, 17], &[1, 1], 32, 1, false);
    let kernel = kernel(&graph, node);
    let mut packed = vec![127u8];
    packed.extend([0u8; 16]);
    let a = Owned::f32(&[1, 32], &[1.0; 32]);
    let b = Owned::u8(&[1, 1, 17], &packed);
    let mut y = Owned::zeros_f32(&[1, 1]);

    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
        .unwrap();

    let after =
        BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        after > before,
        "dispatch manifest counter must prove BlockQuantizedMatMul ran the dense-f32 dequant path"
    );
    assert_eq!(y.to_f32(), vec![0.0]);
}

#[test]
fn mxfp4_bfloat16_decode_and_prefill_match_widened_reference() {
    let (k, n) = (32, 2);
    let mut packed = vec![0u8; n * MXFP4_BLOCK_BYTES];
    for output in 0..n {
        let start = output * MXFP4_BLOCK_BYTES;
        packed[start] = 127 + output as u8;
        for index in 0..16 {
            let low = ((index + output) % 16) as u8;
            let high = ((15 + output - index % 2) % 16) as u8;
            packed[start + 1 + index] = low | (high << 4);
        }
    }
    let packed_weight = Owned::u8(&[n, 1, MXFP4_BLOCK_BYTES], &packed);
    let kernel = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k,
        n,
        format: BlockFormat::Mxfp4,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let weight = kernel.dequantize_weight_kn(&packed_weight.view()).unwrap();

    for rows in [1, 4] {
        let activation_values: Vec<f32> = (0..rows * k)
            .map(|index| ((index * 13 % 31) as f32 - 15.0) * 0.0625)
            .collect();
        let activation = Owned::bf16(&[rows, k], &activation_values);
        let bias = Owned::bf16(&[n], &[0.375, -0.625]);
        let mut output = Owned::zeros(DataType::BFloat16, &[rows, n]);
        kernel
            .execute_prepared(
                &[activation.view(), packed_weight.view(), bias.view()],
                &mut [output.view_mut()],
            )
            .unwrap();

        let widened_activation = activation.to_bf16_as_f32();
        let widened_bias = bias.to_bf16_as_f32();
        let mut expected = vec![0.0; rows * n];
        for row in 0..rows {
            for column in 0..n {
                expected[row * n + column] = widened_bias[column]
                    + (0..k)
                        .map(|inner| {
                            widened_activation[row * k + inner] * weight[inner * n + column]
                        })
                        .sum::<f32>();
            }
        }
        for (index, (actual, expected)) in output
            .to_bf16_as_f32()
            .into_iter()
            .zip(expected)
            .enumerate()
        {
            let tolerance = 5e-3 + 1e-2 * expected.abs();
            assert!(
                (actual - expected).abs() <= tolerance,
                "rows {rows}, element {index}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn iq4_nl_uses_llama_codebook_and_fp16_scale() {
    let mut packed = half::f16::from_f32(0.5).to_le_bytes().to_vec();
    packed.extend((0u8..16).map(|code| code | ((15 - code) << 4)));
    let view = Owned::u8(&[1, 1, IQ4_NL_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: 32,
        n: 1,
        format: BlockFormat::Iq4Nl,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let expected: Vec<f32> = IQ4_NL_CODEBOOK
        .iter()
        .chain(IQ4_NL_CODEBOOK.iter().rev())
        .map(|value| *value as f32 * 0.5)
        .collect();
    assert_eq!(actual, expected);

    let activation: Vec<f32> = (1..=32).map(|value| value as f32 / 16.0).collect();
    let reference = activation
        .iter()
        .zip(&expected)
        .map(|(a, b)| a * b)
        .sum::<f32>();
    let (graph, node) = model_node("iq4_nl", &[1, 32], &[1, 1, 18], &[1, 1], 32, 1, false);
    let kernel = kernel(&graph, node);
    let a = Owned::f32(&[1, 32], &activation);
    let b = Owned::u8(&[1, 1, 18], &packed);
    let mut y = Owned::zeros_f32(&[1, 1]);
    kernel
        .execute_prepared(&[a.view(), b.view()], &mut [y.view_mut()])
        .unwrap();
    assert!((y.to_f32()[0] - reference).abs() <= 1e-5);
}

#[test]
fn iq4_xs_decodes_six_bit_subscales_and_iq4_nl_values() {
    let mut packed = half::f16::from_f32(0.5).to_le_bytes().to_vec();
    packed.extend(0xaaaau16.to_le_bytes());
    packed.extend([0x55; 4]);
    packed.extend([0x98; 128]);
    let view = Owned::u8(&[1, 1, IQ4_XS_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq4Xs,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let mut expected = Vec::with_capacity(IQ_SUPER_QK);
    for _ in 0..8 {
        expected.extend([2.5; 16]);
        expected.extend([32.5; 16]);
    }
    // First sub-block: ls = 0b10_0101 = 37, dl = 0.5*(37-32) = 2.5.
    // Byte 0x98 therefore gives 2.5*codebook[8] = 2.5 at y[0] and
    // 2.5*codebook[9] = 32.5 at y[16].
    assert_eq!(actual, expected);
}

#[test]
fn iq3_s_dispatch_matches_scalar_for_all_signs_and_grid_indices() {
    let decode = BlockFormat::Iq3S.decoder();
    for byte in 0..=255u8 {
        for high in [0, 255, byte] {
            let mut block = [byte; IQ3_S_BLOCK_BYTES];
            block[66..74].fill(high);
            block[..2].copy_from_slice(&[byte, [0, 128, 60, 188][usize::from(high % 4)]]);
            let mut got = [0.; IQ_SUPER_QK];
            let mut expected = got;
            decode(&block, &mut got);
            decode_iq3_s_block::<true>(&block, &mut expected);
            assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

#[test]
fn iq3_s_decodes_grid_high_bits_signs_and_odd_subscales() {
    let mut packed = vec![0u8; IQ3_S_BLOCK_BYTES];
    packed[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    packed[66] = 0x01;
    packed[74] = 0x81;
    packed[106..110].fill(0x10);
    let view = Owned::u8(&[1, 1, IQ3_S_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq3S,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let mut expected = vec![0.0; IQ_SUPER_QK];
    for group64 in 0..4 {
        expected[group64 * 64..group64 * 64 + 32].fill(0.5);
        expected[group64 * 64 + 32..group64 * 64 + 64].fill(1.5);
    }
    expected[0..4].copy_from_slice(&[-3.5, 2.5, 4.5, 2.5]);
    expected[7] = -0.5;
    // qh bit zero raises the first index to 256, whose grid is {7,5,9,5};
    // the paired zero index is {1,1,1,1}. Scale byte 0x10 gives db1=0.5
    // and db2=1.5. signs[0]=0x81 negates weights zero and seven.
    assert_eq!(actual, expected);
}

#[test]
fn iq3_xxs_decodes_two_grids_packed_signs_and_scale() {
    let mut packed = vec![0u8; IQ3_XXS_BLOCK_BYTES];
    packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    let metadata = 2u32 << 28 | 3u32 << 21 | 2u32 << 14 | 1u32 << 7;
    for group32 in 0..8 {
        packed[2 + group32 * 8..2 + group32 * 8 + 8]
            .copy_from_slice(&[0, 255, 1, 254, 2, 253, 3, 252]);
        packed[66 + group32 * 4..66 + group32 * 4 + 4].copy_from_slice(&metadata.to_le_bytes());
    }
    let view = Owned::u8(&[1, 1, IQ3_XXS_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq3Xxs,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let group = [
        10.0, 10.0, 10.0, 10.0, 10.0, 70.0, 130.0, 155.0, -50.0, 10.0, 10.0, 10.0, 90.0, 50.0,
        110.0, -155.0, 90.0, -10.0, 10.0, 10.0, 50.0, 10.0, 110.0, -155.0, -30.0, -30.0, 10.0,
        10.0, 10.0, 10.0, 110.0, 155.0,
    ];
    let expected: Vec<f32> = group.into_iter().cycle().take(IQ_SUPER_QK).collect();
    // scale4=2 gives db=2*(0.5+2)*0.5=2.5. The first pair uses
    // grids 0={4,4,4,4} and 255={4,28,52,62}; sign index zero is positive.
    // Sign indices 1,2,3 then apply masks 0x81, 0x82, and 0x03.
    assert_eq!(actual, expected);
}

#[test]
fn iq2_s_decodes_ten_bit_grids_explicit_signs_and_nibble_scales() {
    let mut packed = vec![0u8; IQ2_S_BLOCK_BYTES];
    packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    for group32 in 0..8 {
        packed[2 + group32 * 4..2 + group32 * 4 + 4].copy_from_slice(&[0, 0, 0, 255]);
        packed[34 + group32 * 4..34 + group32 * 4 + 4].copy_from_slice(&[0x00, 0x81, 0x82, 0x03]);
        packed[66 + group32] = 0xe4;
        packed[74 + group32] = 0x21;
    }
    let view = Owned::u8(&[1, 1, IQ2_S_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq2S,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let group = [
        6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, -18.75, 18.75, 18.75, 18.75, 18.75, 6.0, 18.75,
        -6.0, 31.25, -31.25, 53.75, 10.0, 31.25, 10.0, 10.0, -31.25, -53.75, -53.75, 53.75, 53.75,
        53.75, 53.75, 53.75, 53.75,
    ];
    let expected: Vec<f32> = group.into_iter().cycle().take(IQ_SUPER_QK).collect();
    // qh=0xe4 combines low indices {0,0,0,255} into {0,256,512,1023}.
    // Scale byte 0x21 gives db={0.75,1.25}; signs are explicit per vector.
    assert_eq!(actual, expected);
}

#[test]
fn iq2_xs_decodes_nine_bit_grids_sign_table_and_nibble_scales() {
    let mut packed = vec![0u8; IQ2_XS_BLOCK_BYTES];
    packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    let grids = [0u16, 511, 1, 510];
    for group32 in 0..8 {
        for (vector, grid) in grids.into_iter().enumerate() {
            let quant = grid | ((vector as u16) << 9);
            let base = 2 + group32 * 8 + vector * 2;
            packed[base..base + 2].copy_from_slice(&quant.to_le_bytes());
        }
        packed[66 + group32] = 0x21;
    }
    let view = Owned::u8(&[1, 1, IQ2_XS_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq2Xs,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let group = [
        6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, -32.25, 32.25, 32.25, 32.25, 32.25, 32.25, 32.25,
        -32.25, 53.75, -10.0, 10.0, 10.0, 10.0, 10.0, 10.0, -10.0, -31.25, -10.0, 31.25, 53.75,
        53.75, 53.75, 53.75, 53.75,
    ];
    let expected: Vec<f32> = group.into_iter().cycle().take(IQ_SUPER_QK).collect();
    // Scale byte 0x21 gives db={0.75,1.25}. Grid 511 is all 43s,
    // while grid 510 is {25,8,25,43,43,43,43,43}; sign indices 0..3
    // select masks 0x00, 0x81, 0x82, and 0x03.
    assert_eq!(actual, expected);
}

#[test]
fn iq2_xxs_decodes_packed_grid_sign_and_scale_metadata() {
    let mut packed = vec![0u8; IQ2_XXS_BLOCK_BYTES];
    packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    let metadata = 2u32 << 28 | 3u32 << 21 | 2u32 << 14 | 1u32 << 7;
    for group32 in 0..8 {
        let base = 2 + group32 * 8;
        packed[base..base + 4].copy_from_slice(&[0, 1, 254, 255]);
        packed[base + 4..base + 8].copy_from_slice(&metadata.to_le_bytes());
    }
    let view = Owned::u8(&[1, 1, IQ2_XXS_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq2Xxs,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let sign_masks = [0u8, 129, 130, 3];
    let grids = [
        [8, 8, 8, 8, 8, 8, 8, 8],
        [43, 8, 8, 8, 8, 8, 8, 8],
        [8, 8, 25, 25, 8, 43, 43, 43],
        [8, 25, 8, 8, 25, 43, 43, 43],
    ];
    let mut expected = Vec::with_capacity(IQ_SUPER_QK);
    for _ in 0..8 {
        for (sign_mask, grid) in sign_masks.into_iter().zip(grids) {
            for (j, magnitude) in grid.into_iter().enumerate() {
                let value = magnitude as f32 * 1.25;
                expected.push(if sign_mask & (1 << j) != 0 {
                    -value
                } else {
                    value
                });
            }
        }
    }
    // scale4=2 gives db=2*(0.5+2)*0.25=1.25. Grid indices 0,1,254,255
    // begin {8,...}, {43,8,...}, {8,8,25,...}, and {8,25,8,...}.
    // Sign indices 0,1,2,3 map to 0x00,0x81,0x82,0x03.
    assert_eq!(actual, expected);
}

#[test]
fn iq1_s_decodes_eleven_bit_grids_odd_scale_and_delta() {
    let mut packed = vec![0u8; IQ1_S_BLOCK_BYTES];
    packed[..2].copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
    packed[4] = 0xff;
    packed[34..36].copy_from_slice(&0xa1c0u16.to_le_bytes());
    let view = Owned::u8(&[1, 1, IQ1_S_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq1S,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let mut expected = vec![-1.75; IQ_SUPER_QK];
    expected[..32].fill(-11.25);
    expected[16..24].fill(8.75);
    // qh=0xa1c0 gives odd scale 5, negative delta, and index 2047
    // for vector two. With d=2, grid 0=-1 and grid 2047=+1:
    // 10*(-1-0.125)=-11.25 and 10*(1-0.125)=8.75.
    assert_eq!(actual, expected);
}

#[test]
fn iq1_m_decodes_bitsliced_fp16_two_odd_scales_and_vector_deltas() {
    let mut packed = vec![0u8; IQ1_M_BLOCK_BYTES];
    packed[1] = 0xff;
    packed[2] = 0xff;
    packed[32] = 0xf0;
    packed[33] = 0x8f;
    packed[48..56].copy_from_slice(&[0x1a, 0, 0, 0, 0, 0, 0, 0x40]);
    let view = Owned::u8(&[1, 1, IQ1_M_BLOCK_BYTES], &packed);
    let decoder = BlockQuantizedMatMulKernel {
        backend: crate::backend::CpuBackend::from_env().unwrap(),
        arithmetic: ActivationArithmetic::Float32,
        k: IQ_SUPER_QK,
        n: 1,
        format: BlockFormat::Iq1M,
        packed_b_constant: false,
        prepared_projection: std::cell::RefCell::new(None),
        node_state: BlockNodeState::new(WeightCache::default()),
    };
    let actual = decoder.dequantize_weight_kn(&view.view()).unwrap();
    let mut expected = vec![-1.75; IQ_SUPER_QK];
    expected[..8].fill(-8.75);
    expected[8..16].fill(8.75);
    expected[16..24].fill(12.25);
    expected[24..32].fill(-15.75);
    // Scale high nibbles reconstruct fp16 0x4000 (2.0). sc[0]=0x001a
    // gives odd multipliers 5 and 7. qh selects grids 0,2047,2047,0
    // with deltas +,-,-,-, producing -8.75,8.75,12.25,-15.75.
    assert_eq!(actual, expected);
}

#[test]
fn vendored_iq_grid_fingerprints_match_llama_cpp() {
    fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
        bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    assert_eq!(fnv1a(IQ2XS_SIGNS), 0xf19b_a8f8_c329_2ba5);
    assert_eq!(
        fnv1a(IQ2XXS_GRID.into_iter().flat_map(u64::to_le_bytes)),
        0xbb4e_e025_b5ac_6e8e
    );
    assert_eq!(
        fnv1a(IQ3S_GRID.into_iter().flat_map(u32::to_le_bytes)),
        0xfa37_020c_25b4_4829
    );
    assert_eq!(
        fnv1a(IQ2XS_GRID.into_iter().flat_map(u64::to_le_bytes)),
        0xc9b1_ee61_e799_09bd
    );
    assert_eq!(
        fnv1a(IQ2S_GRID.into_iter().flat_map(u64::to_le_bytes)),
        0x123e_dd38_a3b6_2b90
    );
    assert_eq!(
        fnv1a(IQ3XXS_GRID.into_iter().flat_map(u32::to_le_bytes)),
        0xdfa5_dc83_d6a1_55d5
    );
    assert_eq!(
        fnv1a(IQ1S_GRID.into_iter().flat_map(u64::to_le_bytes)),
        0x6703_ed86_3501_ae2e
    );
}
