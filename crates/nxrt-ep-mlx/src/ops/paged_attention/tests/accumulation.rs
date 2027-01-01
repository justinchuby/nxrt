use super::*;

#[test]
fn int8_pv_over_60bit_cancellation_kulisch_all_routes() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // Build a deterministic >60-bit PV cancellation fixture with exact analytical oracle:
    //   q[0]=1, q[1]=1; key_scales[0]=80*ln(2), key_scales[1]=30*ln(2)
    //   - t_pos:    k=(+1,+1) -> logit +110*ln(2) (w = 1),       v[0]=+100, v[1]=+100, v[2]=+100
    //   - t_res80:  k=( 0,+1) -> logit  +30*ln(2) (w = 2^-80),   v[0]= +64
    //   - t_res110: k=( 0, 0) -> logit    0       (w = 2^-110),  v[1]= -64
    //   - t_neg:    k=(+1,+1) -> logit +110*ln(2) (w = 1),       v[0]=-100, v[1]=-100, v[2]=-100
    //   - others:   k=(-1,-1) -> logit -110*ln(2) (w = 2^-220),  v=0
    // Softmax sum = 2 + 2^-80 + 2^-110 + O(2^-220), so with vs[0]=2^75, vs[1]=2^105, vs[2]=2^105:
    //   out[0] = (+64 * 2^-80 / 2) * 2^75  = +1.0  (80-bit cancellation; DF yields 0.0)
    //   out[1] = (-64 * 2^-110 / 2) * 2^105 = -1.0 (110-bit cancellation; DF yields 0.0)
    //   out[2] = 0.0 (exact cancellation control)
    let make_case =
        |nq: i32, past: i32, t_pos: usize, t_r80: usize, t_r110: usize, t_neg: usize| {
            let mut case = Int8Case::new(nq, past, 1597);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            for kh in 0..kv {
                case.key_scales[kh * d] = 80.0 * std::f32::consts::LN_2;
                case.key_scales[kh * d + 1] = 30.0 * std::f32::consts::LN_2;
                case.value_scales[kh * d] = 2.0f32.powi(75);
                case.value_scales[kh * d + 1] = 2.0f32.powi(105);
                case.value_scales[kh * d + 2] = 2.0f32.powi(105);
            }
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 1.0;
                    case.query_f32[off + 1] = 1.0;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == t_pos {
                        case.keys[off] = 1;
                        case.keys[off + 1] = 1;
                        case.values[off] = 100;
                        case.values[off + 1] = 100;
                        case.values[off + 2] = 100;
                    } else if t == t_r80 {
                        case.keys[off] = 0;
                        case.keys[off + 1] = 1;
                        case.values[off] = 64;
                    } else if t == t_r110 {
                        case.keys[off] = 0;
                        case.keys[off + 1] = 0;
                        case.values[off + 1] = -64;
                    } else if t == t_neg {
                        case.keys[off] = 1;
                        case.keys[off + 1] = 1;
                        case.values[off] = -100;
                        case.values[off + 1] = -100;
                        case.values[off + 2] = -100;
                    } else {
                        case.keys[off] = -1;
                        case.keys[off + 1] = -1;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let off = (r * kv + kh) * d;
                    case.new_key[off] = -1;
                    case.new_key[off + 1] = -1;
                }
            }
            case
        };

    let check_outputs = |actual: &[f32], nq: i32, label: &str| {
        for r in 0..nq as usize {
            for hi in 0..INT8_HEADS as usize {
                let base = (r * INT8_HEADS as usize + hi) * d;
                let g0 = actual[base];
                let g1 = actual[base + 1];
                let g2 = actual[base + 2];
                assert!(
                    (g0 - 1.0).abs() < 1e-2,
                    "{label} row {r} head {hi} d=0 (80-bit cancel): got {g0:e}, expected 1.0"
                );
                assert!(
                    (g1 + 1.0).abs() < 1e-2,
                    "{label} row {r} head {hi} d=1 (110-bit cancel): got {g1:e}, expected -1.0"
                );
                assert_eq!(
                    g2, 0.0,
                    "{label} row {r} head {hi} d=2 (exact cancel): got {g2:e}, expected 0.0"
                );
            }
        }
    };

    // 1. Portable decode: within-partition (FP16 + FP32) and cross-partition (FP16 + FP32).
    for (label, past, t_pos, t_r80, t_r110, t_neg, fp32_query) in [
        ("portable_decode_f16_within_part", 200, 0, 1, 2, 3, false),
        ("portable_decode_f16_cross_part", 600, 0, 1, 2, 400, false),
        ("portable_decode_f32_cross_part", 600, 0, 1, 2, 400, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("0")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = make_case(4, past, t_pos, t_r80, t_r110, t_neg);
        let mut arrays = case.build_arrays(&mut ctx);
        if fp32_query {
            arrays[0] = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
        }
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
        check_outputs(&actual, case.nq, label);
    }

    // 2. Portable prefill / gather + INT8_SDPA_POST (OVERLAY_MODE = 0) with safe
    //    value_scales = 0.5 and lazy FP32 query (row_l1 > 2048 triggers exact overlay;
    //    80-bit and 110-bit residuals +2^-76 and -2^-106 remain normal FP32 values).
    {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = make_case(12, 8, 0, 1, 2, 3);
        case.key_scales.fill(1.0);
        case.value_scales.fill(0.5);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case.nq as usize {
                let off = (hi * case.nq as usize + r) * d;
                case.query_f32[off] = 80.0 * std::f32::consts::LN_2;
                case.query_f32[off + 1] = 30.0 * std::f32::consts::LN_2;
                case.query_f32[off + 2] = 2000.0;
            }
        }
        let mut arrays = case.build_arrays(&mut ctx);
        let q32 = f32_array(
            &mut ctx,
            &case.query_f32,
            &[1, INT8_HEADS, case.nq, INT8_HEAD],
        );
        let zero = f32_array(&mut ctx, &[0.0], &[1]);
        arrays[0] = ctx
            .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
            .expect("lazy fp32 query");
        let gather_before = TEST_INT8_GATHER_DISPATCHES.with(Cell::get);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect("portable_sdpa_post");
        assert!(!scattered);
        assert_eq!(
            TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
            gather_before + 1,
            "expected gather+SDPA-post route dispatch"
        );
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let exp0 = 2.0f32.powi(-76);
        let exp1 = -2.0f32.powi(-106);
        for r in 0..case.nq as usize {
            for hi in 0..INT8_HEADS as usize {
                let base = (r * INT8_HEADS as usize + hi) * d;
                let g0 = actual[base];
                let g1 = actual[base + 1];
                let g2 = actual[base + 2];
                assert!(
                    ((g0 - exp0) / exp0).abs() < 1e-2,
                    "portable_sdpa_post row {r} head {hi} d=0: got {g0:e}, expected {exp0:e}"
                );
                assert!(
                    ((g1 - exp1) / exp1).abs() < 1e-2,
                    "portable_sdpa_post row {r} head {hi} d=1: got {g1:e}, expected {exp1:e}"
                );
                assert_eq!(
                    g2, 0.0,
                    "portable_sdpa_post row {r} head {hi} d=2: got {g2:e}, expected 0.0"
                );
            }
        }
    }

    // 3. NAX decode (ExactPv within-part, ExactPv cross-part, FastConditional lazy vs) and
    //    NAX prefill (ExactPv).
    for (label, nq, past, t_pos, t_r80, t_r110, t_neg, lazy_vs, is_prefill) in [
        (
            "nax_dec_exact_within_part",
            4,
            600,
            0,
            1,
            2,
            3,
            false,
            false,
        ),
        (
            "nax_dec_exact_cross_part",
            4,
            600,
            0,
            1,
            2,
            400,
            false,
            false,
        ),
        (
            "nax_dec_fast_cond_cross_part",
            4,
            600,
            0,
            1,
            2,
            400,
            true,
            false,
        ),
        ("nax_pref_exact", 16, 2040, 0, 1, 2, 1000, false, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            continue;
        }
        let case = make_case(nq, past, t_pos, t_r80, t_r110, t_neg);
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
        assert_eq!(after, before + 1, "{label}: expected NAX route dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        check_outputs(&actual, case.nq, label);
    }
}

#[test]
fn int8_pv_kulisch_edge_cancellation_all_routes() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // Case A: 2-term zero-sum cancellation with tiny diff (2^-125) and equal-score exact zero.
    //   scores: t_a = 0, t_b = -2^-125, t_c = 0, t_d = 0; others = -254 (weight ~ 2^-366).
    //   d=0: v=(+1, -1, 0, 0), vs=2^125 -> (2^-125 / 4) * 2^125 = +0.25
    //   d=1: v=(+3, 0, -1, -2), vs=2^125 -> 0.0 (exact)
    let make_case_a = |nq: i32, past: i32, t_a: usize, t_b: usize, t_c: usize, t_d: usize| {
        let mut case = Int8Case::new(nq, past, 2029);
        case.scale = 1.0;
        case.key_scales.fill(1.0);
        case.value_scales.fill(1.0);
        for kh in 0..kv {
            case.key_scales[kh * d] = 2.0;
            case.key_scales[kh * d + 1] = 2.0f32.powi(-125);
            case.value_scales[kh * d] = 2.0f32.powi(125);
            case.value_scales[kh * d + 1] = 2.0f32.powi(125);
        }
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                case.query_f32[off] = 1.0;
                case.query_f32[off + 1] = 1.0;
            }
        }
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == t_a {
                    case.values[off] = 1;
                    case.values[off + 1] = 3;
                } else if t == t_b {
                    case.keys[off + 1] = -1;
                    case.values[off] = -1;
                } else if t == t_c {
                    case.values[off + 1] = -1;
                } else if t == t_d {
                    case.values[off + 1] = -2;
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

    // Case B: sub-DF close logit difference away from max (-1 vs -1 - 2^-60) AND
    //   equal non-max score exact cancellation (3*exp(-1) - 1*exp(-1) - 2*exp(-1) == 0).
    //   scores: t_a=0, t_b=-1, t_c=-1-2^-60, t_d=-1, t_e=-1; others = -254.
    //   sum = 1 + 4*exp(-1) - 2^-60*exp(-1)
    //   d=0: v=(0, +1, -1, 0, 0), vs=2^60 -> exp(-1) / (1 + 4*exp(-1))
    //   d=1: v=(0, +3, 0, -1, -2), vs=2^125 -> 0.0 (exact, even with non-trivial exp(-1) limbs)
    let make_case_b =
        |nq: i32, past: i32, t_a: usize, t_b: usize, t_c: usize, t_d: usize, t_e: usize| {
            let mut case = Int8Case::new(nq, past, 2039);
            case.scale = 1.0;
            case.key_scales.fill(1.0);
            case.value_scales.fill(1.0);
            for kh in 0..kv {
                case.key_scales[kh * d] = 2.0;
                case.key_scales[kh * d + 1] = 1.0;
                case.key_scales[kh * d + 2] = 2.0f32.powi(-60);
                case.value_scales[kh * d] = 2.0f32.powi(60);
                case.value_scales[kh * d + 1] = 2.0f32.powi(125);
            }
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 1.0;
                    case.query_f32[off + 1] = 1.0;
                    case.query_f32[off + 2] = 1.0;
                }
            }
            for t in 0..past as usize {
                let page = case.table[t / blk] as usize;
                let off_tok = t % blk;
                for kh in 0..kv {
                    let off = ((page * blk + off_tok) * kv + kh) * d;
                    if t == t_a {
                        // logit = 0, v = 0
                    } else if t == t_b {
                        case.keys[off + 1] = -1;
                        case.values[off] = 1;
                        case.values[off + 1] = 3;
                    } else if t == t_c {
                        case.keys[off + 1] = -1;
                        case.keys[off + 2] = -1;
                        case.values[off] = -1;
                    } else if t == t_d {
                        case.keys[off + 1] = -1;
                        case.values[off + 1] = -1;
                    } else if t == t_e {
                        case.keys[off + 1] = -1;
                        case.values[off + 1] = -2;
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

    let exp_b0 = ((-1.0f64).exp() / (1.0 + 4.0 * (-1.0f64).exp())) as f32;
    let check_pair = |actual: &[f32], nq: i32, expected_d0: f32, label: &str| {
        for r in 0..nq as usize {
            for hi in 0..INT8_HEADS as usize {
                let base = (r * INT8_HEADS as usize + hi) * d;
                let g0 = actual[base];
                let g1 = actual[base + 1];
                assert!(
                    (g0 - expected_d0).abs() < 2e-3,
                    "{label} row {r} head {hi} d=0: got {g0:e}, expected {expected_d0:e}"
                );
                assert_eq!(
                    g1, 0.0,
                    "{label} row {r} head {hi} d=1 (exact 3-1-2 cancel): got {g1:e}, expected 0.0"
                );
            }
        }
    };

    // Portable decode (FP16 within-part, FP16 cross-part, FP32 cross-part)
    for (label, past, cross, fp32_query) in [
        ("portable_f16_within_part", 200, false, false),
        ("portable_f16_cross_part", 600, true, false),
        ("portable_f32_cross_part", 600, true, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("0")),
        ]);
        let (t_c, t_d, t_e) = if cross { (400, 401, 402) } else { (2, 3, 4) };
        for (kind, case, expected_d0) in [
            ("case_a", make_case_a(4, past, 0, 1, t_c, t_d), 0.25f32),
            ("case_b", make_case_b(4, past, 0, 1, t_c, t_d, t_e), exp_b0),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut arrays = case.build_arrays(&mut ctx);
            if fp32_query {
                arrays[0] = f32_array(
                    &mut ctx,
                    &case.query_f32,
                    &[1, INT8_HEADS, case.nq, INT8_HEAD],
                );
            }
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
            check_pair(&actual, case.nq, expected_d0, &format!("{label}/{kind}"));
        }
    }

    // Portable gather + INT8_SDPA_POST (value_scales = 0.5, lazy FP32 query with
    // row_l1 > 2048 to exercise the exact Kulisch replay path on normal FP32 outputs).
    {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
        ]);
        // Case A scaled to 2^-120 via lazy FP32 query (key_scales=1.0 satisfies
        // MAX_HEAD_SCALE_RATIO) so (2^-120 / 4) * 0.5 = 2^-123 stays normal FP32.
        let mut case_a = make_case_a(12, 8, 0, 1, 2, 3);
        case_a.key_scales.fill(1.0);
        case_a.value_scales.fill(0.5);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case_a.nq as usize {
                let off = (hi * case_a.nq as usize + r) * d;
                case_a.query_f32[off] = 2.0;
                case_a.query_f32[off + 1] = 2.0f32.powi(-120);
                case_a.query_f32[off + 3] = 2049.0;
            }
        }
        let mut case_b = make_case_b(12, 8, 0, 1, 2, 3, 4);
        case_b.key_scales.fill(1.0);
        case_b.value_scales.fill(0.5);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..case_b.nq as usize {
                let off = (hi * case_b.nq as usize + r) * d;
                case_b.query_f32[off] = 2.0;
                case_b.query_f32[off + 1] = 1.0;
                case_b.query_f32[off + 2] = 2.0f32.powi(-60);
                case_b.query_f32[off + 3] = 2049.0;
            }
        }
        let exp_a0 = 2.0f32.powi(-123);
        let exp_b0_post = (exp_b0 as f64 * 2.0f64.powi(-61)) as f32;
        for (kind, case, expected_d0) in
            [("case_a", case_a, exp_a0), ("case_b", case_b, exp_b0_post)]
        {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut arrays = case.build_arrays(&mut ctx);
            let q32 = f32_array(
                &mut ctx,
                &case.query_f32,
                &[1, INT8_HEADS, case.nq, INT8_HEAD],
            );
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[0] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                .expect("lazy fp32 query");
            let gather_before = TEST_INT8_GATHER_DISPATCHES.with(Cell::get);
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                false,
            )
            .expect("portable_sdpa_post");
            assert!(!scattered);
            assert_eq!(
                TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
                gather_before + 1,
                "portable_sdpa_post/{kind}: expected gather+SDPA-post route dispatch"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            for r in 0..case.nq as usize {
                for hi in 0..INT8_HEADS as usize {
                    let base = (r * INT8_HEADS as usize + hi) * d;
                    let g0 = actual[base];
                    let g1 = actual[base + 1];
                    assert!(
                        ((g0 - expected_d0) / expected_d0).abs() < 1e-2,
                        "portable_sdpa_post/{kind} row {r} head {hi} d=0: got {g0:e}, expected {expected_d0:e}"
                    );
                    assert_eq!(
                        g1, 0.0,
                        "portable_sdpa_post/{kind} row {r} head {hi} d=1: got {g1:e}, expected 0.0"
                    );
                }
            }
        }
    }

    // NAX decode (ExactPv within-part, ExactPv cross-part, FastConditional) and NAX prefill.
    for (label, nq, past, cross, lazy_vs, is_prefill) in [
        ("nax_dec_exact_within_part", 4, 600, false, false, false),
        ("nax_dec_exact_cross_part", 4, 600, true, false, false),
        ("nax_dec_fast_cond_cross_part", 4, 600, true, true, false),
        ("nax_pref_exact", 16, 2040, true, false, true),
        ("nax_pref_fast_cond", 16, 2040, true, true, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let (t_c, t_d, t_e) = if cross {
            (
                past as usize / 2,
                past as usize / 2 + 1,
                past as usize / 2 + 2,
            )
        } else {
            (2, 3, 4)
        };
        for (kind, case, expected_d0) in [
            ("case_a", make_case_a(nq, past, 0, 1, t_c, t_d), 0.25f32),
            ("case_b", make_case_b(nq, past, 0, 1, t_c, t_d, t_e), exp_b0),
        ] {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut arrays = case.build_arrays(&mut ctx);
            // Keep key_scales lazy so host inspection does not reject 2^-125 / 2^-60 as
            // Unsafe and instead exercises NAX ExactPv / FastConditional on GPU.
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            let ks = arrays[7];
            arrays[7] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, ks, zero, st) })
                .expect("lazy key_scales");
            if lazy_vs {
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
            assert_eq!(
                after,
                before + 1,
                "{label}/{kind}: expected NAX route dispatch"
            );
            assert!(scattered);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            check_pair(&actual, case.nq, expected_d0, &format!("{label}/{kind}"));
        }
    }
}
