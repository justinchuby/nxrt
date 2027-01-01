use super::*;

#[test]
fn int8_infinite_value_scale_underflow_returns_nan() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    let configs = [
        ("portable_strided", Some("0"), Some("gather"), 4, 512),
        ("portable_short", Some("0"), Some("gather"), 1, 10),
        ("gather_fallback", Some("0"), Some("gather"), 12, 512),
        ("default_nax_fallback", None, None, 4, 512),
    ];
    for (label, dec_nax, pref_nax, nq, past) in configs {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, 1205);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(10);
        case.new_key.fill(0);
        case.new_value.fill(10);
        case.key_scales.fill(1.0);
        case.value_scales.fill(0.1);
        for kh in 0..kv {
            case.value_scales[kh * d] = f32::INFINITY;
        }
        // Token 0 has score -2000 (FP64 softmax weight underflows to exact 0.0 -> 0 * inf = NaN);
        // all remaining tokens have score 0.0 and strictly positive V=+10 (no sign cancellation).
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                case.query_f32[(hi * case.nq as usize + r) * d] = 256.0;
            }
        }
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            case.keys[(page0 * blk * kv + kh) * d] = -125;
        }
        let expected = case.reference_fp64();
        assert!(
            expected[0].is_nan(),
            "{label}: FP64 oracle must produce NaN on d=0"
        );
        assert!(
            (expected[1] - 1.0).abs() < 1e-3,
            "{label}: FP64 oracle expected ~1.0 on d=1, got {}",
            expected[1]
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
        .expect("infinite value_scales underflow");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert!(
            actual[0].is_nan(),
            "{label}: expected NaN (0 * inf) on d=0, got {}",
            actual[0]
        );
        assert!(
            (actual[1] - 1.0).abs() < 2e-2,
            "{label}: expected ~1.0 on d=1, got {}",
            actual[1]
        );
    }
}

#[test]
fn int8_huge_finite_qk_logits_above_flt_max_preserve_softmax() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    let configs = [
        (
            "portable_strided_fast",
            Some("0"),
            Some("gather"),
            4,
            512,
            0.05f32,
            false,
        ),
        ("nax_dec_fast", None, None, 4, 512, 0.05f32, true),
        ("nax_dec_exact_pv", None, None, 4, 512, 4.0f32, true),
        ("nax_pref_fast", None, None, 12, 2048, 0.05f32, true),
        ("nax_pref_exact_pv", None, None, 12, 2048, 4.0f32, true),
    ];
    for (label, dec_nax, pref_nax, nq, past, vs_val, need_nax) in configs {
        for sign_neg in [false, true] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if need_nax && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1301 + u64::from(sign_neg));
            // q=4.0, ks=1e20, scale=1e19, k=±127 -> |logit| = 5.08e41 > FLT_MAX (3.4e38).
            case.scale = 1e19;
            case.query_f32.fill(0.0);
            case.key_scales.fill(1e20);
            case.value_scales.fill(vs_val);
            let bg_k = if sign_neg { -127i8 } else { 126i8 };
            let top_k = if sign_neg { -126i8 } else { 127i8 };
            case.keys.fill(bg_k);
            case.new_key.fill(bg_k);
            case.values.fill(-120);
            case.new_value.fill(-120);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    case.query_f32[(hi * case.nq as usize + r) * d] = 4.0;
                }
            }
            // Tie two max-logit tokens across distinct pages/partitions (tok 0 and tok 300).
            for (tok, v_fill) in [(0usize, 80i8), (300usize, 40i8)] {
                let page = case.table[tok / blk] as usize;
                let slot = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + slot) * kv + kh) * d;
                    case.keys[base] = top_k;
                    for j in 0..d {
                        case.values[base + j] = v_fill;
                    }
                }
            }
            let expected = case.reference_fp64();
            assert!(
                (expected[0] - 60.0 * vs_val).abs() < 1e-2,
                "{label} (neg={sign_neg}): oracle mismatch {}",
                expected[0]
            );
            let arrays = case.build_arrays(&mut ctx);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                need_nax,
            )
            .expect("huge finite QK logits");
            if need_nax {
                assert!(scattered, "{label}: expected NAX path");
            }
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(
                &actual,
                &expected,
                (60.0 * vs_val * 2e-3).max(2e-2),
                &format!("{label}_neg_{sign_neg}"),
            );
        }
    }
}

#[test]
fn int8_severe_pv_cancellation_across_value_scale_regimes() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (mode_label, nq, past) in [("nax_decode", 4, 512), ("nax_prefill", 12, 2048)] {
        for vs_val in [0.08f32, 0.5f32, 0.95f32, 16.0f32] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let mut case = Int8Case::new(nq, past, 1309);
            case.scale = 0.008;
            case.query_f32.fill(0.0);
            case.keys.fill(-127);
            case.new_key.fill(-127);
            case.values.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(vs_val);
            // Tokens 0 and 300 have scores 0.100 and 0.099 (diff -0.001, exp(-0.001) non-dyadic
            // in FP16) with opposite V=+127 and V=-127 across partitions.
            for hi in 0..INT8_HEADS as usize {
                for r in 0..case.nq as usize {
                    case.query_f32[(hi * case.nq as usize + r) * d] = 0.125;
                }
            }
            for (tok, k0, v_fill) in [(0usize, 100i8, 127i8), (300usize, 99i8, -127i8)] {
                let page = case.table[tok / blk] as usize;
                let slot = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + slot) * kv + kh) * d;
                    case.keys[base] = k0;
                    for j in 0..d {
                        case.values[base + j] = v_fill;
                    }
                }
            }
            let expected = case.reference_fp64();
            let arrays = case.build_arrays(&mut ctx);
            let expected_mode = if vs_val <= 1.0 {
                Int8NaxScaleMode::Fast
            } else {
                Int8NaxScaleMode::ExactPv
            };
            assert_eq!(
                int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                expected_mode,
                "{mode_label} vs={vs_val}: unexpected scale mode"
            );
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect("severe PV cancellation");
            assert!(scattered, "{mode_label} vs={vs_val}: expected NAX path");
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            assert_matches_oracle(
                &actual,
                &expected,
                5e-3,
                &format!("{mode_label}_vs_{vs_val}"),
            );
        }
    }
}

#[test]
fn int8_lazy_value_scales_nax_conditional_overlay_and_inplace_scatter() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (mode_label, nq, past) in [("nax_decode", 4, 512), ("nax_prefill", 12, 2048)] {
        for (kind, vs_val, inf_d0) in [
            ("normal_0p5", 0.5f32, false),
            ("cancel_16p0", 16.0f32, false),
            ("inf_d0", 0.1f32, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return;
            }
            let mut case = Int8Case::new(nq, past, 1321);
            case.query_f32.fill(0.0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(vs_val);
            if inf_d0 {
                case.keys.fill(0);
                case.new_key.fill(0);
                case.values.fill(10);
                case.new_value.fill(10);
                for kh in 0..kv {
                    case.value_scales[kh * d] = f32::INFINITY;
                }
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..case.nq as usize {
                        case.query_f32[(hi * case.nq as usize + r) * d] = 256.0;
                    }
                }
                let page0 = case.table[0] as usize;
                for kh in 0..kv {
                    case.keys[(page0 * blk * kv + kh) * d] = -125;
                }
            } else {
                case.scale = 0.008;
                case.keys.fill(-127);
                case.new_key.fill(-127);
                case.values.fill(0);
                case.new_value.fill(0);
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..case.nq as usize {
                        case.query_f32[(hi * case.nq as usize + r) * d] = 0.125;
                    }
                }
                for (tok, k0, v_fill) in [(0usize, 100i8, 127i8), (300usize, 99i8, -127i8)] {
                    let page = case.table[tok / blk] as usize;
                    let slot = tok % blk;
                    for kh in 0..kv {
                        let base = ((page * blk + slot) * kv + kh) * d;
                        case.keys[base] = k0;
                        for j in 0..d {
                            case.values[base + j] = v_fill;
                        }
                    }
                }
            }
            let expected = case.reference_fp64();
            let mut arrays = case.build_arrays(&mut ctx);
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[8] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[8], zero, st) })
                .expect("lazy value_scales");
            assert_eq!(
                int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                Int8NaxScaleMode::FastConditional,
                "{mode_label}/{kind}: expected FastConditional for lazy value_scales"
            );
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect("lazy value_scales NAX conditional overlay");
            assert!(
                scattered,
                "{mode_label}/{kind}: expected in-place NAX scatter"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            verify_inplace_scatter(&case, arrays[1], arrays[2]);
            if inf_d0 {
                assert!(
                    actual[0].is_nan(),
                    "{mode_label}/{kind}: expected NaN on d=0, got {}",
                    actual[0]
                );
                assert!(
                    (actual[1] - 1.0).abs() < 2e-2,
                    "{mode_label}/{kind}: expected ~1.0 on d=1, got {}",
                    actual[1]
                );
            } else {
                assert_matches_oracle(&actual, &expected, 5e-3, &format!("{mode_label}_{kind}"));
            }
        }
    }
}

#[test]
fn int8_infinite_value_scale_empty_and_underflow_partitions() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    let configs = [
        ("portable_strided", Some("0"), false),
        ("nax_exact_pv", None, true),
        ("nax_lazy_overlay", None, true),
    ];
    // Case A: empty partitions (past=0, nq=1, parts=4) with vs[d=0]=+inf and positive V -> +inf, not NaN.
    for (label, dec_nax, need_nax) in configs {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("4")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if need_nax && !require_nax_or_skip(&ctx) {
            continue;
        }
        let mut case = Int8Case::new(1, 0, 1341);
        case.query_f32.fill(0.0);
        case.new_key.fill(0);
        case.new_value.fill(10);
        case.key_scales.fill(1.0);
        case.value_scales.fill(0.1);
        for kh in 0..kv {
            case.value_scales[kh * d] = f32::INFINITY;
        }
        let mut arrays = case.build_arrays(&mut ctx);
        if label == "nax_lazy_overlay" {
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[8] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[8], zero, st) })
                .expect("lazy vs");
        }
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("empty partitions with +inf vs");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert!(
            actual[0].is_infinite() && actual[0].is_sign_positive(),
            "{label} (empty parts): expected +inf on d=0, got {}",
            actual[0]
        );
        assert!(
            (actual[1] - 1.0).abs() < 2e-2,
            "{label} (empty parts): expected ~1.0 on d=1, got {}",
            actual[1]
        );
    }

    // Case B: whole second partition underflows relative to partition 0 (score -2000 vs 0)
    // with vs[d=0]=+inf -> IEEE 0 * inf = NaN on d=0, ~1.0 on d=1.
    for (label, dec_nax, need_nax) in configs {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if need_nax && !require_nax_or_skip(&ctx) {
            continue;
        }
        let mut case = Int8Case::new(4, 512, 1347);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.new_key.fill(-125);
        case.values.fill(10);
        case.new_value.fill(10);
        case.key_scales.fill(1.0);
        case.value_scales.fill(0.1);
        for kh in 0..kv {
            case.value_scales[kh * d] = f32::INFINITY;
        }
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                case.query_f32[(hi * case.nq as usize + r) * d] = 256.0;
            }
        }
        for tok in 256..512 {
            let page = case.table[tok / blk] as usize;
            let slot = tok % blk;
            for kh in 0..kv {
                case.keys[((page * blk + slot) * kv + kh) * d] = -125;
            }
        }
        let mut arrays = case.build_arrays(&mut ctx);
        if label == "nax_lazy_overlay" {
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[8] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[8], zero, st) })
                .expect("lazy vs");
        }
        let (out, _) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("underflowed partition with +inf vs");
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert!(
            actual[0].is_nan(),
            "{label} (underflow part): expected NaN on d=0, got {}",
            actual[0]
        );
        assert!(
            (actual[1] - 1.0).abs() < 2e-2,
            "{label} (underflow part): expected ~1.0 on d=1, got {}",
            actual[1]
        );
    }
}

#[test]
fn int8_qk_extreme_cancellation_kulisch_matches_exact_softmax() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    for (label, nq, past, dec_nax, pref_nax, route_kind) in [
        ("kulisch_portable_dec", 2, 300, Some("0"), None, "portable"),
        ("kulisch_nax_dec", 2, 300, None, None, "nax"),
        ("kulisch_nax_pref", 12, 2048, None, None, "nax"),
        (
            "kulisch_gather_guard",
            12,
            300,
            Some("0"),
            Some("gather"),
            "gather_post",
        ),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if route_kind == "nax" && !require_nax_or_skip(&ctx) {
            continue;
        }
        let mut case = Int8Case::new(nq, past, 1399);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        case.value_scales.fill(if route_kind == "gather_post" {
            0.5
        } else {
            1.0
        });
        if route_kind == "gather_post" {
            // Keep key_scales/value_scales safe and put +/-1e30 in a lazy FP32 query so
            // `int8_gather_sdpa_safe` returns true and `INT8_SDPA_POST` runs its GPU Kulisch guard.
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 1e30;
                    case.query_f32[off + 64] = 1.0;
                    case.query_f32[off + 255] = -1e30;
                }
            }
        } else {
            // Put +1e30 at d=0 (lane 0), small signal at d=64 (lane 8), and
            // -1e30 at d=255 (lane 31) so both single-thread and cross-lane
            // reductions span ~100 bits beyond double-float precision.
            for kh in 0..kv {
                case.key_scales[kh * d] = 1e30;
                case.key_scales[kh * d + 64] = 1.0;
                case.key_scales[kh * d + 255] = 1e30;
            }
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 1.0;
                    case.query_f32[off + 64] = 1.0;
                    case.query_f32[off + 255] = -1.0;
                }
            }
        }
        // Token 0: +1e30*127 + 64*1.0 - 1e30*127 => exact +64 * scale (+4.0), V[0] = +100
        // Token 1: +1e30*127 - 128*1.0 - 1e30*127 => exact -128 * scale (-8.0), V[0] = -100
        // Exercises both positive and negative finalized Kulisch sums and int8 -128.
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            let off0 = ((page0 * blk) * kv + kh) * d;
            case.keys[off0] = 127;
            case.keys[off0 + 64] = 64;
            case.keys[off0 + 255] = 127;
            case.values[off0] = 100;

            let off1 = ((page0 * blk + 1) * kv + kh) * d;
            case.keys[off1] = 127;
            case.keys[off1 + 64] = -128;
            case.keys[off1 + 255] = 127;
            case.values[off1] = -100;
        }
        let mut arrays = case.build_arrays(&mut ctx);
        let scatter = route_kind == "nax";
        if route_kind == "nax" {
            // Lazy key_scales forces FastConditional so the NAX GPU prescale sentinel and
            // NAX Kulisch fallback execute instead of host-side Unsafe routing.
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[7] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[7], zero, st) })
                .expect("lazy key_scales");
            assert_eq!(
                int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                Int8NaxScaleMode::FastConditional,
                "{label}: expected NAX FastConditional route"
            );
        } else if route_kind == "gather_post" {
            let q32 = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[0] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                .expect("lazy fp32 query");
            assert!(
                int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                "{label}: expected INT8_GATHER + INT8_SDPA_POST route"
            );
        }
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            scatter,
        )
        .expect(label);
        assert_eq!(
            scattered, scatter,
            "{label}: unexpected NAX scatter dispatch state"
        );
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let s0 = 64.0f64 * f64::from(case.scale);
        let s1 = -128.0f64 * f64::from(case.scale);
        let vs0 = f64::from(case.value_scales[0]);
        for r in 0..nq as usize {
            let total = (past as usize) + r + 1;
            let w0 = s0.exp();
            let w1 = s1.exp();
            let w_rest = (total - 2) as f64;
            let expected_d0 = (((w0 * 100.0 - w1 * 100.0) / (w0 + w1 + w_rest)) * vs0) as f32;
            for hi in 0..INT8_HEADS as usize {
                let got = actual[(r * INT8_HEADS as usize + hi) * d];
                assert!(
                    (got - expected_d0).abs() < 2e-2,
                    "{label} row={r} head={hi}: got {got}, expected {expected_d0}"
                );
            }
        }
    }
}
