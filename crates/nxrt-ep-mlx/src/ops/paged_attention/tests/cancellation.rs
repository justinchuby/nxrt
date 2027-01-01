use super::*;

#[test]
fn int8_qk_catastrophic_cancellation_matches_fp64() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (label, nq, past, dec_nax, pref_nax) in [
        ("qk_cancel_portable_dec", 2, 300, Some("0"), None),
        ("qk_cancel_nax_dec", 2, 300, None, None),
        ("qk_cancel_nax_pref", 12, 2048, None, None),
        ("qk_cancel_gather_guard", 12, 300, Some("0"), Some("gather")),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, 1101);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        // Large cancelling channels (d=0,1: +/- 1e6 * 127 * scale) plus small signal at d=2.
        case.key_scales.fill(1.0);
        for kh in 0..kv {
            case.key_scales[kh * d] = 1e6;
            case.key_scales[kh * d + 1] = 1e6;
            case.key_scales[kh * d + 2] = 1.0;
        }
        case.value_scales.fill(1.0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                case.query_f32[off] = 1.0;
                case.query_f32[off + 1] = -1.0;
                case.query_f32[off + 2] = 1.0;
            }
        }
        // Token 0: +1e6*127 - 1e6*127 + 64*scale = +4.0, V[0] = +100
        // Token 1: +1e6*127 - 1e6*127 - 64*scale = -4.0, V[0] = -100
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            let off0 = ((page0 * blk) * kv + kh) * d;
            case.keys[off0] = 127;
            case.keys[off0 + 1] = 127;
            case.keys[off0 + 2] = 64;
            case.values[off0] = 100;

            let off1 = ((page0 * blk + 1) * kv + kh) * d;
            case.keys[off1] = 127;
            case.keys[off1 + 1] = 127;
            case.keys[off1 + 2] = -64;
            case.values[off1] = -100;
        }
        let expected = case.reference_fp64();
        let arrays = case.build_arrays(&mut ctx);
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect(label);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_matches_oracle(&actual, &expected, 2e-2, label);
    }
}

#[test]
fn int8_pv_catastrophic_cancellation_matches_fp64() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (label, nq, past, dec_nax, pref_nax) in [
        ("pv_cancel_portable_dec", 2, 512, Some("0"), None),
        ("pv_cancel_nax_dec", 2, 512, None, None),
        ("pv_cancel_nax_pref", 12, 2048, None, None),
        ("pv_cancel_gather_guard", 12, 512, Some("0"), Some("gather")),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, 1102);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        // Large value_scale amplifies FP32 PV cancellation across opposite-signed tokens:
        // token 0 (score 12.0, V = +127), token 1 (score 12.0, V = -127) cancel exactly,
        // leaving token 2 (score 0.0, V = +127, weight ~ 3.07e-6) * value_scale(1e6) ~ 390.
        case.value_scales.fill(1e6);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = 2.0;
            }
        }
        let page0 = case.table[0] as usize;
        let page1 = case.table[1] as usize;
        for kh in 0..kv {
            let off0 = ((page0 * blk) * kv + kh) * d;
            case.keys[off0] = 96; // 2.0 * 96 / 16 = 12.0
            case.values[off0] = 127;

            // Put the cancelling token in another block/partition to test cross-partition lo.
            let off1 = ((page1 * blk) * kv + kh) * d;
            case.keys[off1] = 96;
            case.values[off1] = -127;

            let off2 = ((page0 * blk + 2) * kv + kh) * d;
            case.keys[off2] = 0; // score = 0.0
            case.values[off2] = 127;
        }
        let expected = case.reference_fp64();
        let arrays = case.build_arrays(&mut ctx);
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect(label);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        // Output magnitude is ~390 in FP16 (ULP = 0.25); allow 1.0 abs error.
        assert_matches_oracle(&actual, &expected, 1.0, label);
    }
}

#[test]
fn int8_infinite_value_scales_follow_ieee_zero_times_inf() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (label, nq, past, dec_nax, pref_nax) in [
        ("inf_vs_portable_dec", 2, 300, Some("0"), None),
        ("inf_vs_nax_dec", 2, 300, None, None),
        ("inf_vs_nax_pref", 12, 2048, None, None),
        ("inf_vs_gather_guard", 12, 300, Some("0"), Some("gather")),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, 1103);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(1);
        case.new_key.fill(0);
        case.new_value.fill(1);
        case.key_scales.fill(1.0);
        case.value_scales.fill(1.0);
        for kh in 0..kv {
            // d=0: +inf scale with all V=+1 -> +inf
            case.value_scales[kh * d] = f32::INFINITY;
            // d=1: +inf scale with one V=0 -> 0 * inf = NaN
            case.value_scales[kh * d + 1] = f32::INFINITY;
            // d=2: +inf scale with both V=+1 and V=-1 -> (+inf) + (-inf) = NaN
            case.value_scales[kh * d + 2] = f32::INFINITY;
        }
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            let off0 = ((page0 * blk) * kv + kh) * d;
            case.values[off0 + 1] = 0;
            case.values[off0 + 2] = -1;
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
        .expect(label);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert!(
            actual[0].is_infinite() && actual[0].is_sign_positive(),
            "{label}: d=0 expected +inf, got {}",
            actual[0]
        );
        assert!(
            actual[1].is_nan(),
            "{label}: d=1 expected NaN (0 * inf), got {}",
            actual[1]
        );
        assert!(
            actual[2].is_nan(),
            "{label}: d=2 expected NaN (+inf + -inf), got {}",
            actual[2]
        );
    }
}

#[test]
fn int8_gather_fallback_handles_extreme_scales_and_deep_sink() {
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
        ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // 1. Key scales 1e38 * scale 1e-38 (overflows raw `int8 * key_scale` in INT8_GATHER).
    {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(16, 260, 1104);
        case.scale = 1e-38 * (1.0 / (INT8_HEAD as f32).sqrt());
        case.key_scales.fill(1e38);
        case.value_scales.fill(0.05);
        let expected = case.reference_fp64();
        let arrays = case.build_arrays(&mut ctx);
        assert!(!int8_gather_sdpa_safe(
            &ctx, arrays[0], arrays[7], arrays[8], case.scale
        ));
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("gather fallback extreme 1e38 key_scales");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_matches_oracle(&actual, &expected, 2e-2, "gather_fallback_ks_1e38");
    }

    // 2. Deep attention sink with large value_scales=400.0 (underflows FP16/FP32 SDPA path).
    {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(12, 600, 1105);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        case.value_scales.fill(400.0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                case.query_f32[(hi * case.nq as usize + r) * d] = 2.75;
            }
        }
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            case.keys[((page0 * blk) * kv + kh) * d] = 100;
        }
        for tok in 128..case.past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                case.values[((page * blk + off) * kv + kh) * d + 1] = 127;
            }
        }
        let expected = case.reference_fp64();
        let arrays = case.build_arrays(&mut ctx);
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("gather fallback deep sink");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_matches_oracle(&actual, &expected, 3e-2, "gather_fallback_deep_sink");
    }
}

#[test]
fn int8_decode_portable_qk_cancellation_matches_fp64() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (nax_env, label) in [(Some("0"), "portable"), (None, "nax")] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", nax_env),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if nax_env.is_none() && !require_nax_or_skip(&ctx) {
            continue;
        }
        let mut case = Int8Case::new(4, 260, 1201);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(128.0);
        case.value_scales.fill(0.1);
        // 8 channels of +32768 (lane 0: +2.66e8, FP32 ULP = 32) followed by channel 8
        // (+/-8.0, 1/4 ULP) and 8 channels of -32768 (lane 2: -2.66e8). Plain FP32 dot
        // products (sequential, SIMD butterfly, or 16-wide MMA) erase channel 8 completely.
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                let base = (hi * case.nq as usize + r) * d;
                for c in 0..8 {
                    case.query_f32[base + c] = 32768.0;
                    case.query_f32[base + 16 + c] = -32768.0;
                }
                case.query_f32[base + 8] = 1.0;
            }
        }
        for (tok, k8, v0) in [(0usize, 1i8, 100i8), (1usize, -1i8, -100i8)] {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                for c in 0..8 {
                    case.keys[base + c] = 127;
                    case.keys[base + 16 + c] = 127;
                }
                case.keys[base + 8] = k8;
                case.values[base] = v0;
            }
        }
        let expected = case.reference_fp64();
        assert!(
            expected[0] > 7.0,
            "{label}: expected strong QK cancellation signal (>7.0), got {}",
            expected[0]
        );
        let arrays = case.build_arrays(&mut ctx);
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("qk cancellation decode");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_matches_oracle(&actual, &expected, 2e-2, &format!("qk_cancel_{label}"));
    }
}

#[test]
fn int8_gather_post_cancelling_query_materialized_and_lazy() {
    let _guard = EnvGuard::set(&[
        ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
        ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
    ]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for materialize in [true, false] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(9, 260, 1202);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(128.0);
        case.value_scales.fill(0.1);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                let base = (hi * case.nq as usize + r) * d;
                for c in 0..8 {
                    case.query_f32[base + c] = 32768.0;
                    case.query_f32[base + 16 + c] = -32768.0;
                }
                case.query_f32[base + 8] = 1.0;
            }
        }
        for (tok, k8, v0) in [(0usize, 1i8, 100i8), (1usize, -1i8, -100i8)] {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                for c in 0..8 {
                    case.keys[base + c] = 127;
                    case.keys[base + 16 + c] = 127;
                }
                case.keys[base + 8] = k8;
                case.values[base] = v0;
            }
        }
        let expected = case.reference_fp64();
        assert!(expected[0] > 7.0);
        let mut arrays = case.build_arrays(&mut ctx);
        if materialize {
            assert_eq!(unsafe { mlx::mlx_array_eval(arrays[0]) }, 0);
            assert!(
                !int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                "materialized cancelling query must bypass gather+SDPA"
            );
        } else {
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            let zero16 = ctx
                .astype(zero, mlx::mlx_dtype__MLX_FLOAT16)
                .expect("cast zero");
            arrays[0] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[0], zero16, st) })
                .expect("lazy query");
            assert!(
                int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                "lazy query with safe scales enters gather+SDPA+post guard"
            );
        }
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("nq=9 cancelling query");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_matches_oracle(
            &actual,
            &expected,
            2e-2,
            if materialize {
                "nq9_cancel_materialized"
            } else {
                "nq9_cancel_lazy_post"
            },
        );
    }
}

#[test]
fn int8_large_score_df_preserves_sub_ulp_differences() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    let configs = [
        ("portable_strided", Some("0"), Some("gather"), 4, 512),
        ("gather_post_lazy", Some("0"), Some("gather"), 12, 512),
        ("nax_decode", None, None, 4, 512),
        ("nax_prefill", None, None, 16, 2040),
    ];
    for (label, dec_nax, pref_nax, nq, past) in configs {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if dec_nax.is_none() && !require_nax_or_skip(&ctx) {
            continue;
        }
        let mut case = Int8Case::new(nq, past, 1203);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(16.0);
        case.value_scales.fill(0.1);
        // 17 * 4096 * 127 = 8,843,264 (> 2^23, where FP32 ULP = 1.0).
        // Token 0 has score 8,843,264.0 (v=-100); token 257 (in a different partition/tile)
        // has score 8,843,264.25 (v=+100). Dropping score `lo` collapses output from +1.24 to 0.
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                let base = (hi * case.nq as usize + r) * d;
                for c in 0..17 {
                    case.query_f32[base + c] = 4096.0;
                }
                case.query_f32[base + 17] = 0.25;
            }
        }
        for (tok, k17, v0) in [(0usize, 0i8, -100i8), (257usize, 1i8, 100i8)] {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                for c in 0..17 {
                    case.keys[base + c] = 127;
                }
                case.keys[base + 17] = k17;
                case.values[base] = v0;
            }
        }
        let expected = case.reference_fp64();
        assert!(
            expected[0] > 1.2,
            "{label}: expected sub-ULP DF signal (>1.2), got {}",
            expected[0]
        );
        let arrays = case.build_arrays(&mut ctx);
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("large score DF");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_matches_oracle(&actual, &expected, 2e-2, &format!("large_score_df_{label}"));
    }
}

#[test]
fn int8_biased_ldexp_deep_sink_transition_matches_fp64() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    let configs = [
        ("portable_decode", Some("0"), Some("gather"), 1, 256),
        ("nax_decode_exact", None, None, 1, 1026),
        ("nax_prefill_exact", None, None, 16, 2040),
    ];
    for (label, dec_nax, pref_nax, nq, past) in configs {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if dec_nax.is_none() && !require_nax_or_skip(&ctx) {
            continue;
        }
        let mut case = Int8Case::new(nq, past, 1204);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        case.value_scales.fill(3e38);
        // Token 0: score 0.0; tokens 1..mid: score 50.0 (activates bias=80, out ~ 2^87..2^97);
        // token mid: score 154.25 (d_exp = -150.4 < -150, requiring normalized frexp+ldexp).
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                let base = (hi * case.nq as usize + r) * d;
                case.query_f32[base] = 100.0;
                case.query_f32[base + 1] = 17.0;
            }
        }
        let mid = (past as usize).min(1025) - 1;
        for tok in 1..mid {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                case.keys[base] = 8;
                case.values[base] = 127;
            }
        }
        {
            let page = case.table[mid / blk] as usize;
            let off = mid % blk;
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                case.keys[base] = 24;
                case.keys[base + 1] = 4;
            }
        }
        let expected = if dec_nax == Some("0") {
            case.reference_fp64_f32_query()
        } else {
            case.reference_fp64()
        };
        assert!(
            expected[0] > 4e-3,
            "{label}: expected non-zero biased ldexp output (>4e-3), got {}",
            expected[0]
        );
        let mut arrays = case.build_arrays(&mut ctx);
        if dec_nax == Some("0") {
            // Keep FP32 output on the smaller 256-token single-partition case so the ~5.1e-3
            // signal is verified well above FP16 rounding.
            arrays[0] = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
        }
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("biased ldexp deep sink");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert!(
            actual[0] > expected[0] * 0.9 && actual[0] < expected[0] * 1.1,
            "{label}: biased ldexp flushed or drifted: actual={} expected={}",
            actual[0],
            expected[0]
        );
    }
}
