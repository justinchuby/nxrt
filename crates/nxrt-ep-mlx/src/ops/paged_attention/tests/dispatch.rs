use super::*;

#[test]
fn int8_decode_metal3_matches_fp32_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    for (nq, past, seed) in [(1, 260, 201), (7, 252, 202)] {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0"))]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = Int8Case::new(nq, past, seed);
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect("metal3 int8 decode");
        assert!(!scattered, "Metal 3.x decode must not claim GPU scatter");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert_matches_oracle(&actual, &expected, 2e-2, &format!("metal3_decode_nq{nq}"));
    }
}

#[test]
fn int8_nax_scatter_rejects_shared_destinations_before_writing() {
    let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None)]);
    mlx_wrap::install_error_handler();
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let mut plan = Plan::new(Vec::new());
    let mut ctx = make_gpu_ctx(&mut plan, &stream);
    if !require_nax_or_skip(&ctx) {
        return;
    }
    let case = Int8Case::new(1, 8, 303);
    let arrays = case.build_arrays(&mut ctx);
    let mut overlapping = arrays;
    let mut backing = case.keys.clone();
    backing.extend_from_slice(&case.values[..(INT8_BLOCK * INT8_KV_HEADS * INT8_HEAD) as usize]);
    let storage = i8_array(
        &mut ctx,
        &backing,
        &[case.num_blocks + 1, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
    );
    // Two individually valid aligned views, shifted by one physical page.
    for offset in [0, 1] {
        overlapping[1 + offset as usize] = ctx
            .slice(
                storage,
                &[offset, 0, 0, 0],
                &[
                    case.num_blocks + offset,
                    INT8_BLOCK,
                    INT8_KV_HEADS,
                    INT8_HEAD,
                ],
            )
            .unwrap();
    }
    let run = |ctx: &mut TranslationContext, inputs: &[mlx::mlx_array; 9]| {
        let (out, scattered) =
            int8_attention(ctx, inputs, case.nq, case.past + case.nq, case.scale, true).unwrap();
        assert!(scattered);
        let mut results = VectorArray::new();
        results.append(out);
        mlx_wrap::eval(&results)
    };
    let error = run(&mut ctx, &overlapping).unwrap_err();
    assert!(error.contains("overlaps input"), "{error}");
    // SAFETY: this evaluated INT8 array owns the full cache and is
    // retained by ctx. No write was submitted for the rejected pair.
    let cache =
        unsafe { std::slice::from_raw_parts(mlx::mlx_array_data_int8(storage), backing.len()) };
    assert_eq!(cache, backing);
    run(&mut ctx, &arrays).unwrap();
    verify_inplace_scatter(&case, arrays[1], arrays[2]);
}

#[test]
fn int8_decode_nax_matches_fp32_oracle_and_scatters_inplace() {
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let mut plan = Plan::new(Vec::new());
    let mut ctx = make_gpu_ctx(&mut plan, &stream);
    if !require_nax_or_skip(&ctx) {
        return;
    }
    for (nq, past, scatter_inplace, seed) in [
        (1, 0, false, 301),
        (5, 253, false, 302),
        (8, 252, true, 303),
    ] {
        let case = Int8Case::new(nq, past, seed);
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            scatter_inplace,
        )
        .expect("nax int8 decode");
        assert_eq!(scattered, scatter_inplace);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert_matches_oracle(
            &actual,
            &expected,
            2e-2,
            &format!("nax_decode_nq{nq}_past{past}_scatter{scatter_inplace}"),
        );
        if scatter_inplace {
            verify_inplace_scatter(&case, arrays[1], arrays[2]);
        }
    }
}

#[test]
fn int8_prefill_nax_matches_fp32_oracle_and_scatters_inplace() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
    }
    for (mode_env, nq, past, scatter_inplace, seed) in [
        (None, 12, 2044, true, 401),
        (Some("half"), 40, 2020, false, 402),
    ] {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", mode_env)]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = Int8Case::new(nq, past, seed);
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            scatter_inplace,
        )
        .expect("nax int8 prefill");
        assert_eq!(scattered, scatter_inplace);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert_matches_oracle(
            &actual,
            &expected,
            2.5e-2,
            &format!(
                "nax_prefill_{}_nq{nq}_scatter{scatter_inplace}",
                mode_env.unwrap_or("default")
            ),
        );
        if scatter_inplace {
            verify_inplace_scatter(&case, arrays[1], arrays[2]);
        }
    }
}

#[test]
fn int8_gather_prefill_large_scales_use_fp32_fallback() {
    let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("0"))]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    for (nq, past, seed) in [(16, 250, 501), (12, 2044, 502)] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, seed);
        // 127 * 600 = 76200 > 65504 (FP16 max), which would overflow to +/-inf without FP32 fallback.
        case.key_scales.fill(600.0);
        case.value_scales.fill(0.01);
        // Keep queries small so dot products stay well-conditioned for softmax while K*scale overflows FP16.
        for q in &mut case.query_f32 {
            *q *= 1e-4;
        }
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("fp32 gather fallback");
        assert!(!scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert_matches_oracle(
            &actual,
            &expected,
            2e-2,
            &format!("int8_gather_fp32_fallback_nq{nq}_past{past}"),
        );
    }
}

#[test]
fn int8_nax_extreme_key_scales_preserve_precision() {
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
    }
    for (ks_val, q_mul, label) in [
        (5000.0f32, 1e-4f32, "huge_scale"),
        (1e-6f32, 1e3f32, "tiny_scale"),
    ] {
        for (nq, past, seed) in [(4, 260, 601), (12, 2044, 602)] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, seed);
            // Without per-row FP32 prescale normalization, q*ks*scale would overflow FP16
            // (`huge_scale`) or underflow to FP16 zero (`tiny_scale`).
            case.key_scales.fill(ks_val);
            for q in &mut case.query_f32 {
                *q *= q_mul;
            }
            let arrays = case.build_arrays(&mut ctx);
            let (out, _) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("nax extreme key scales");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp32();
            assert_matches_oracle(
                &actual,
                &expected,
                3e-2,
                &format!("nax_extreme_{label}_nq{nq}_past{past}"),
            );
        }
    }
}

#[test]
fn int8_nax_attention_sink_avoids_fp16_prob_underflow() {
    // Pin `DEC_PARTS=1` so the decode kernel scans all subsequent tiles inside the same
    // partition that saw the token-0 attention sink, exercising tile-local `ldexp` rescaling.
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
    }
    // Token 0 (in tile 0, pos 0..127) is an attention sink with score 17.1875 (~24.8 log2 units
    // above tail tokens: exp(-17.1875) = 3.43e-8 < FP16 min subnormal 5.96e-8). Subsequent
    // tiles (pos 128..past) carry V = 127 * 400 = 50800 -> expected tail output ~3.35.
    // Without tile-local `ldexp`, every subsequent tile flushes FP16 probs to 0.0 (error ~3.35).
    for (nq, past) in [(1, 2048), (12, 2048)] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let mut case = Int8Case::new(nq, past, 701);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        case.value_scales.fill(400.0);
        // Exact FP16 value: 2.75 * 100 / sqrt(256) = 17.1875 (~24.8 log2 units).
        let q0 = 2.75f32;
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = q0;
            }
        }
        // Token 0 (tile 0): K[..., 0] = 100, V = 0 (attention sink).
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            case.keys[((page0 * blk) * kv + kh) * d] = 100;
        }
        // Tokens in subsequent BK=128 tiles (128..past): K = 0, V[..., 1] = 127.
        for tok in 128..past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                case.values[((page * blk + off) * kv + kh) * d + 1] = 127;
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_value[(r * kv + kh) * d + 1] = 127;
            }
        }
        let arrays = case.build_arrays(&mut ctx);
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("nax attention sink");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert!(
            expected[1] > 3.0,
            "test setup expected strong tail signal (>3.0), got {}",
            expected[1]
        );
        assert_matches_oracle(
            &actual,
            &expected,
            5e-2,
            &format!("nax_attention_sink_nq{nq}_past{past}"),
        );
    }
}

#[test]
fn int8_nax_mixed_extreme_key_scales_fall_back_to_fp32() {
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (nq, past, seed) in [(4, 260, 801), (16, 2040, 802)] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, seed);
        // Channels 0..1 have 1e6x larger scale than channels 2..255 with canceling K values
        // (+1 / -1), which would crush channels 2..255 to FP16 zero in NAX prescaling.
        for kh in 0..kv {
            case.key_scales[kh * d] = 1e6;
            case.key_scales[kh * d + 1] = 1e6;
            for c in 2..d {
                case.key_scales[kh * d + c] = 1.0;
            }
        }
        case.query_f32.fill(1.0);
        for tok in 0..past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                case.keys[base] = 1;
                case.keys[base + 1] = -1;
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                let base = (r * kv + kh) * d;
                case.new_key[base] = 1;
                case.new_key[base + 1] = -1;
            }
        }
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect("mixed extreme key scales fallback");
        assert!(
            !scattered,
            "mixed extreme key scales must fall back off NAX inplace scatter"
        );
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert_matches_oracle(
            &actual,
            &expected,
            2e-2,
            &format!("mixed_extreme_key_scales_nq{nq}_past{past}"),
        );
    }
}

#[test]
fn int8_nax_intratile_attention_sink_preserves_fp32_pv() {
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
    }
    // Token 0 is an attention sink inside tile 0 (pos 0..127), and tail tokens 1..127 share
    // the SAME BK=128 tile (~24.8 log2 units lower, below FP16 min subnormal). Tile-local
    // FP32 PV promotion keeps their weighted value contribution intact.
    for (nq, past, scatter) in [(4, 256, true), (16, 2040, false)] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let mut case = Int8Case::new(nq, past, 901);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        case.value_scales.fill(400.0);
        let q0 = 2.75f32;
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = q0;
            }
        }
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            case.keys[((page0 * blk) * kv + kh) * d] = 100;
        }
        for tok in 1..128usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                case.values[((page * blk + off) * kv + kh) * d + 1] = 127;
            }
        }
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            scatter,
        )
        .expect("nax intratile attention sink");
        assert_eq!(scattered, scatter);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp32();
        assert!(
            expected[1] > 0.2,
            "test setup expected visible intratile tail signal (>0.2), got {}",
            expected[1]
        );
        assert_matches_oracle(
            &actual,
            &expected,
            2e-2,
            &format!("nax_intratile_sink_nq{nq}_past{past}"),
        );
    }
}

#[test]
fn int8_gather_tiny_scales_fall_back_to_fp32() {
    let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather"))]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let mut plan = Plan::new(Vec::new());
    let mut ctx = make_gpu_ctx(&mut plan, &stream);
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    let mut case = Int8Case::new(16, 250, 951);
    // 28 * 1e-9 = 2.8e-8 < 0.5 * FP16 min subnormal (2.98e-8): FP16 gather flushes every K
    // entry to exact 0.0 (producing output 0.0), whereas FP32 gather preserves exact scores
    // (~+/-0.0269) and separates the positive/negative V halves (~+0.268).
    case.key_scales.fill(1e-9);
    case.value_scales.fill(0.1);
    case.query_f32.fill(60000.0);
    for tok in 0..case.past as usize {
        let page = case.table[tok / blk] as usize;
        let off = tok % blk;
        let sign: i8 = if tok < 125 { 1 } else { -1 };
        for kh in 0..kv {
            let base = ((page * blk + off) * kv + kh) * d;
            case.keys[base..base + d].fill(28 * sign);
            case.values[base..base + d].fill(100 * sign);
        }
    }
    case.new_key.fill(0);
    case.new_value.fill(0);
    let arrays = case.build_arrays(&mut ctx);
    let (out, scattered) = int8_attention(
        &mut ctx,
        &arrays,
        case.nq,
        case.past + case.nq,
        case.scale,
        false,
    )
    .expect("tiny scale fp32 gather fallback");
    assert!(!scattered);
    let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
    let expected = case.reference_fp32();
    assert!(
        expected[0] > 0.2,
        "test setup expected clear separation (>0.2), got {}",
        expected[0]
    );
    assert_matches_oracle(&actual, &expected, 2e-2, "int8_gather_tiny_scales_fp32");
}

#[test]
fn int8_nax_extreme_query_dynamic_range_uses_fp32_qk() {
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
        ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
    }
    // Uniform key_scales=256.0 passes host-side scale checks, while Q[0]=65504 vs
    // Q[1..65]=2^-16 has 2^32 query dynamic range so FP16 prescaling flushes Q[1..65]
    // to 0.0. The prescale sentinel must route QK to FP32 and preserve the ~0.96 signal.
    for (nq, past, scatter) in [(4, 260, true), (16, 2040, false)] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let mut case = Int8Case::new(nq, past, 961);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(256.0);
        case.value_scales.fill(0.01);
        let q_small = 1.0f32 / 65536.0;
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let base = (hi * nq as usize + r) * d;
                case.query_f32[base] = 65504.0;
                for j in 1..65 {
                    case.query_f32[base + j] = q_small;
                }
            }
        }
        for tok in 0..past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            let sign: i8 = if tok % 2 == 0 { 1 } else { -1 };
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                for j in 1..65 {
                    case.keys[base + j] = 127 * sign;
                }
                case.values[base + 1] = 100 * sign;
            }
        }
        let arrays = case.build_arrays(&mut ctx);
        assert_eq!(
            super::super::int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
            super::super::Int8NaxScaleMode::Fast,
            "uniform key_scales=256.0 must enter NAX and rely on the GPU prescale sentinel"
        );
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            scatter,
        )
        .expect("extreme query dynamic range nax");
        assert_eq!(scattered, scatter);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp64();
        assert!(
            expected[1] > 0.8,
            "test setup expected strong signal (>0.8), got {}",
            expected[1]
        );
        assert_matches_oracle(
            &actual,
            &expected,
            2e-2,
            &format!("extreme_q_range_nq{nq}_past{past}"),
        );
    }
}

#[test]
fn int8_deep_attention_sink_with_large_value_scales_matches_fp64_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let has_nax = {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        require_nax_or_skip(&ctx)
    };
    // Score gap ~130.18 log2 units (2^-130.18 ~ 6.48e-40 < FP32 min normal 1.18e-38) with
    // value_scales = 2.5e38 so tail tokens produce an O(1) output (~2.06) that vanishes
    // under naive exp2/FP32 scaling or overflows if value_scales is multiplied early.
    let build_case = |nq: i32, past: i32, sink_tok: usize, tail_start: usize, tail_end: usize| {
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let mut case = Int8Case::new(nq, past, 971);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        case.value_scales.fill(2.5e38);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = 14.4375;
            }
        }
        let sp = case.table[sink_tok / blk] as usize;
        let so = sink_tok % blk;
        for kh in 0..kv {
            case.keys[((sp * blk + so) * kv + kh) * d] = 100;
        }
        for tok in tail_start..tail_end {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                case.values[((page * blk + off) * kv + kh) * d + 1] = 1;
            }
        }
        case
    };

    // 1. Portable Metal 3.x decode (multi-partition).
    {
        let label = "portable_interleaved";
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", None),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = build_case(4, 260, 0, 1, 101);
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect(label);
        assert!(!scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp64();
        assert!(
            expected[1] > 1.0,
            "{label} expected >1.0, got {}",
            expected[1]
        );
        assert_matches_oracle(&actual, &expected, 3e-2, label);
    }

    if !has_nax {
        return;
    }
    // 2. NAX decode (intratile, intertile sink-first, intertile sink-second, multi-partition)
    //    and NAX prefill (intratile, intertile sink-first, intertile sink-second).
    for (label, nq, past, sink, t0, t1, parts, scatter) in [
        ("nax_dec_intratile", 4, 260, 0, 1, 101, "1", true),
        ("nax_dec_sink_first", 4, 260, 0, 130, 230, "1", true),
        ("nax_dec_sink_second", 4, 260, 130, 0, 100, "1", true),
        ("nax_dec_multipart", 4, 520, 0, 260, 360, "4", false),
        ("nax_pref_intratile", 16, 2040, 0, 1, 101, "1", false),
        ("nax_pref_sink_first", 16, 2040, 0, 130, 230, "1", false),
        ("nax_pref_sink_second", 16, 2040, 130, 0, 100, "1", false),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some(parts)),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = build_case(nq, past, sink, t0, t1);
        let arrays = case.build_arrays(&mut ctx);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            scatter,
        )
        .expect(label);
        assert_eq!(scattered, scatter, "{label} expected NAX path");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp64();
        assert!(
            expected[1] > 1.0,
            "{label} expected >1.0, got {}",
            expected[1]
        );
        assert_matches_oracle(&actual, &expected, 3e-2, label);
    }
}
