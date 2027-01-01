use super::*;

#[test]
fn int8_nax_architecture_gate_excludes_non_nax_metal4_gpus() {
    let check = |arch: &str| mlx_wrap::primitive::architecture_supports_nax(arch.as_bytes());
    assert!(!check(""));
    for non_nax in [
        "applegpu_g13g",
        "applegpu_g14s",
        "applegpu_g15c",
        "applegpu_g16g",
        "applegpu_g16s",
        "applegpu_g16c",
        "applegpu_g16d",
        "applegpu_g17p",
        "applegpu_g17P",
        "",
        "applegpu",
        "applegpu_g17",
        "applegpu_gs",
        "applegpu_g16s1",
        "bug99s",
    ] {
        assert!(
            !check(non_nax),
            "architecture {non_nax:?} must not enable Metal 4 NAX"
        );
    }
    for nax in [
        "applegpu_g17g",
        "applegpu_g17s",
        "applegpu_g17c",
        "applegpu_g17d",
        "applegpu_g18p",
        "applegpu_g18P",
        "applegpu_g18s",
        "applegpu_g100s",
        "g17s",
    ] {
        assert!(check(nax), "architecture {nax:?} must enable Metal 4 NAX");
    }
}

#[test]
fn int8_nax_available_when_required() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let mut plan = Plan::new(Vec::new());
    let ctx = make_gpu_ctx(&mut plan, &stream);
    let _ = require_nax_or_skip(&ctx);
}

#[test]
fn int8_nax_prescale_cancellation_and_real_scale_fast_path() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // 1. Small-residual score cancellation repro:
    //    q = [16, 1, 2^-7, 0...], key_scales = [1, 1.0078405, 1, ...], scale = 0.0625,
    //    value_scales = 1.0.
    //    k[0]=[0,0,0] (v=+127), k[1]=[-8,127,1] (v=-127), k[2]=[0,0,0] (v=0),
    //    all remaining tokens have k[0]=-127 (score=-127, negligible weight).
    //    Single-half prescaling rounds 1.0078405/16 to 1.0078125/16, yielding 0.0 instead
    //    of the true ~-0.009415. Two-term split-half NAX QK preserves the exact residual.
    let make_cancel_case = |nq: i32, past: i32| {
        let mut case = Int8Case::new(nq, past, 3001);
        case.scale = 0.0625;
        case.key_scales.fill(1.0);
        case.value_scales.fill(1.0);
        for kh in 0..kv {
            case.key_scales[kh * d + 1] = 1.0078405;
        }
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                case.query_f32[off] = 16.0;
                case.query_f32[off + 1] = 1.0;
                case.query_f32[off + 2] = 2.0f32.powi(-7);
            }
        }
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.values[off] = 127;
                } else if t == 1 {
                    case.keys[off] = -8;
                    case.keys[off + 1] = 127;
                    case.keys[off + 2] = 1;
                    case.values[off] = -127;
                } else if t == 2 {
                    // score = 0, v = 0
                } else {
                    case.keys[off] = -127;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                let off = (r * kv + kh) * d;
                case.new_key[off] = -127;
            }
        }
        case
    };

    for (label, nq, past, lazy_vs, is_prefill) in [
        ("dec_nax_full_fast", 1, 128, false, false),
        ("dec_nax_full_fast_cond", 1, 128, true, false),
        ("dec_nax_partial_fast", 1, 4, false, false),
        ("pref_nax_fast", 16, 2048, false, true),
        ("pref_nax_fast_cond", 16, 2048, true, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let case = make_cancel_case(nq, past);
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let mut arrays = case.build_arrays(&mut ctx);
        if lazy_vs {
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            let vs = arrays[8];
            arrays[8] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, vs, zero, st) })
                .expect("lazy value_scales");
        }
        let before = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        let after = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
        assert_matches_oracle(&actual, &expected, 1e-4, label);
        assert!(
            expected[0] < -0.008 && actual[0] < -0.008,
            "{label}: cancellation residual lost (actual={}, expected={})",
            actual[0],
            expected[0]
        );
    }

    // 2. Residual below 2-term split-half ULP (2^-19 under e_hi=8) where 2-term q_hi+q_lo
    //    drops the residue (error ~1.30): exact 3-term radix-512 NAX QK represents it
    //    with zero residue and stays on the NAX fast path (need_exact_row == 0).
    for (label, nq, past, is_prefill) in [
        ("adv_below_2term_dec_nax", 1, 128, false),
        ("adv_below_2term_pref_nax", 16, 2048, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut case = Int8Case::new(nq, past, 3007);
        case.scale = 0.0625;
        case.key_scales.fill(1.0 + 2.0f32.powi(-15));
        for kh in 0..kv {
            case.key_scales[kh * d] = 1.0;
        }
        case.value_scales.fill(0.99);
        case.query_f32.fill(1.0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = 128.0;
            }
        }
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.values[off] = 127;
                } else if t == 1 {
                    // -127 * 128 + 128 * 127 * (1 + 2^-15) = +0.49609375 (score = +0.031006).
                    case.keys[off] = -127;
                    for c in 1..=128 {
                        case.keys[off + c] = 127;
                    }
                    case.values[off] = -127;
                } else if t == 2 {
                    // score = 0, v = 0
                } else {
                    case.keys[off] = -127;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d] = -127;
            }
        }
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let arrays = case.build_arrays(&mut ctx);
        let before = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        let after = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
        assert_matches_oracle(&actual, &expected, 1e-3, label);
        assert!(
            expected[0] < -1.0 && actual[0] < -1.0,
            "{label}: 3-term radix residual lost (actual={}, expected={})",
            actual[0],
            expected[0]
        );
    }

    // 3. Real Qwen3.8-27B calibrated INT8 KV scale spread (ks in [0.0002, 0.18],
    //    vs in [0.007, 0.92]) on NAX decode and prefill Fast paths.
    for (label, nq, past, is_prefill) in [
        ("qwen_calibrated_dec_nax", 8, 512, false),
        ("qwen_calibrated_pref_nax", 16, 2048, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut case = Int8Case::new(nq, past, 3011);
        case.scale = 0.0625;
        for kh in 0..kv {
            for c in 0..d {
                let frac = (c as f32) / ((d - 1) as f32);
                case.key_scales[kh * d + c] = 0.0002 * (900.0f32).powf(frac);
                case.value_scales[kh * d + c] = 0.0075 * (120.0f32).powf(frac);
            }
        }
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let arrays = case.build_arrays(&mut ctx);
        let before = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        let after = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
        assert_matches_oracle(&actual, &expected, 3e-3, label);
    }

    // 4. Swapped-halves equal-logit invariance on the NAX fast path:
    //    Non-associative FP32 accumulation in 2-term NAX matmul2d drifts by ~3-4e-3 when
    //    two mathematically equal logits have opposite halves swapped (v = +127 vs -127).
    //    Exact 3-term radix-512 integer NAX QK stays on the fast path (need_exact_row == 0)
    //    and must be order-invariant (exact 0.0).
    for (label, nq, past, is_prefill) in [
        ("swapped_halves_dec_nax", 1, 128, false),
        ("swapped_halves_dec_nax_multipart", 1, 600, false),
        ("swapped_halves_pref_nax", 16, 2048, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut case = Int8Case::new(nq, past, 3017);
        case.scale = 0.0625;
        case.value_scales.fill(1.0);
        for kh in 0..kv {
            for c in 0..128 {
                let ks = 1.0 + 2.0f32.powi(-10) + ((c & 7) as f32) * 2.0f32.powi(-14);
                case.key_scales[kh * d + c] = ks;
                case.key_scales[kh * d + 128 + c] = ks;
            }
        }
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                for c in 0..128 {
                    let qv = if c % 4 == 0 {
                        16.0
                    } else if c % 4 == 1 {
                        1.0
                    } else if c % 4 == 2 {
                        0.125
                    } else {
                        1.0 + 2.0f32.powi(-6)
                    };
                    case.query_f32[off + c] = qv;
                    case.query_f32[off + 128 + c] = qv;
                }
            }
        }
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        let t1 = if past > 256 { past as usize / 2 } else { 1 };
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    for c in 0..128 {
                        case.keys[off + c] = 127;
                        case.keys[off + 128 + c] = -127;
                    }
                    case.values[off] = 127;
                } else if t == t1 {
                    for c in 0..128 {
                        case.keys[off + c] = -127;
                        case.keys[off + 128 + c] = 127;
                    }
                    case.values[off] = -127;
                } else {
                    for c in 0..d {
                        case.keys[off + c] = -127;
                    }
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                let off = (r * kv + kh) * d;
                for c in 0..d {
                    case.new_key[off + c] = -127;
                }
            }
        }
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let arrays = case.build_arrays(&mut ctx);
        let before = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        let after = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
        assert_matches_oracle(&actual, &expected, 1e-5, label);
    }

    // 5. Large-magnitude close-logit difference below single-float score ULP:
    //    score_0 ~ +32391.9375 (ulp = 2^-8 = 0.00390625), score_1 = score_0 - 2^-11 (~0.000488).
    //    Single-float score rounding collapses score_0 == score_1 (output 0.0 instead of ~0.031).
    //    Direct DfScore from exact 3-term NAX (d_hi, d_lo) preserves the sub-ULP gap.
    for (label, nq, past, is_prefill) in [
        ("large_score_sub_ulp_dec_nax", 1, 128, false),
        ("large_score_sub_ulp_dec_nax_multipart", 1, 600, false),
        ("large_score_sub_ulp_pref_nax", 16, 2048, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut case = Int8Case::new(nq, past, 3023);
        case.scale = 0.0625;
        case.key_scales.fill(1.0 + 2.0f32.powi(-12));
        case.value_scales.fill(1.0);
        case.query_f32.fill(16.0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d + (d - 1)] = 2.0f32.powi(-7);
            }
        }
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        let t1 = if past > 256 { past as usize / 2 } else { 1 };
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    for c in 0..d {
                        case.keys[off + c] = 127;
                    }
                    case.values[off] = 127;
                } else if t == t1 {
                    for c in 0..d {
                        case.keys[off + c] = 127;
                    }
                    case.keys[off + (d - 1)] = 126;
                    case.values[off] = -127;
                } else {
                    for c in 0..d {
                        case.keys[off + c] = -127;
                    }
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                let off = (r * kv + kh) * d;
                for c in 0..d {
                    case.new_key[off + c] = -127;
                }
            }
        }
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let arrays = case.build_arrays(&mut ctx);
        let before = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        let after = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
        assert_matches_oracle(&actual, &expected, 1e-3, label);
        assert!(
            expected[0] > 0.025 && actual[0] > 0.025,
            "{label}: sub-ULP score bias collapsed (actual={}, expected={})",
            actual[0],
            expected[0]
        );
    }

    // 6. Adversarial residual strictly below 3-term radix-512 precision (2^-20 under e_hi=9):
    //    verifies need_fp32_qk -> safe_qk_dot_df fallback on GPU for decode and prefill.
    for (label, nq, past, is_prefill) in [
        ("adv_below_3term_dec_nax", 1, 128, false),
        ("adv_below_3term_pref_nax", 16, 2048, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut case = Int8Case::new(nq, past, 3029);
        case.scale = 0.0625;
        case.key_scales.fill(1.0 + 2.0f32.powi(-20));
        for kh in 0..kv {
            case.key_scales[kh * d] = 1.0;
        }
        case.value_scales.fill(0.99);
        case.query_f32.fill(1.0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = 255.0;
            }
        }
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.values[off] = 127;
                } else if t == 1 {
                    // -127 * 255 + 255 * 127 * (1 + 2^-20) = +0.030884 (score = +0.001930).
                    case.keys[off] = -127;
                    for c in 1..256 {
                        case.keys[off + c] = 127;
                    }
                    case.values[off] = -127;
                } else {
                    case.keys[off] = -127;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d] = -127;
            }
        }
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let arrays = case.build_arrays(&mut ctx);
        let before = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        let after = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_prescale_exact_fallback(&mut ctx, &arrays, case.nq, case.scale, is_prefill, label);
        assert_matches_oracle(&actual, &expected, 1e-3, label);
        assert!(
            expected[0] < -0.05 && actual[0] < -0.05,
            "{label}: sub-3-term residual lost (actual={}, expected={})",
            actual[0],
            expected[0]
        );
    }
}
