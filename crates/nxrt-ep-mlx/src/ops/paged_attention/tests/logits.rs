use super::*;

#[test]
fn int8_large_logit_exact_diff_all_routes() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    // Two competing tokens with S_0 = 2^E and S_1 = 2^E + 1 (E in {50, 100}),
    // where 48-bit DfScore/OrtScore loses the +1 difference completely.
    // Test both single-partition (tok 0 vs tok 1) and cross-partition (tok 0 vs tok 300).
    for logit_exp in [50i32, 100i32] {
        let big = 2.0f32.powi(logit_exp);
        for (label, nq, past, tok_a, tok_b, dec_nax, pref_nax, route_kind) in [
            (
                "portable_dec_single",
                1,
                2,
                0usize,
                1usize,
                Some("0"),
                None,
                "portable",
            ),
            (
                "portable_dec_multi",
                2,
                512,
                0usize,
                300usize,
                Some("0"),
                None,
                "portable",
            ),
            ("nax_dec_single", 1, 2, 0usize, 1usize, None, None, "nax"),
            ("nax_dec_multi", 2, 512, 0usize, 300usize, None, None, "nax"),
            (
                "nax_pref_multi",
                12,
                2048,
                0usize,
                300usize,
                None,
                None,
                "nax",
            ),
            (
                "gather_post_single",
                12,
                2,
                0usize,
                1usize,
                Some("0"),
                Some("gather"),
                "gather_post",
            ),
            (
                "gather_post_multi",
                12,
                512,
                0usize,
                300usize,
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
            let mut case = Int8Case::new(nq, past, 1423);
            case.scale = 1.0;
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(0.5);
            if route_kind == "gather_post" {
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = big;
                        case.query_f32[off + 64] = 1.0;
                    }
                }
            } else {
                for kh in 0..kv {
                    case.key_scales[kh * d] = big;
                    case.key_scales[kh * d + 64] = 1.0;
                }
                for hi in 0..INT8_HEADS as usize {
                    for r in 0..nq as usize {
                        let off = (hi * nq as usize + r) * d;
                        case.query_f32[off] = 1.0;
                        case.query_f32[off + 64] = 1.0;
                    }
                }
            }
            for (tok, k64, val) in [(tok_a, 0i8, -100i8), (tok_b, 1i8, 100i8)] {
                let page = case.table[tok / blk] as usize;
                let slot = tok % blk;
                for kh in 0..kv {
                    let off = ((page * blk + slot) * kv + kh) * d;
                    case.keys[off] = 1;
                    case.keys[off + 64] = k64;
                    case.values[off] = val;
                }
            }
            let mut arrays = case.build_arrays(&mut ctx);
            let scatter = route_kind == "nax";
            if route_kind == "nax" {
                let zero = f32_array(&mut ctx, &[0.0], &[1]);
                arrays[7] = ctx
                    .emit(|res, st| unsafe { mlx::mlx_add(res, arrays[7], zero, st) })
                    .expect("lazy key_scales");
                assert_eq!(
                    int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                    Int8NaxScaleMode::FastConditional,
                    "{label}/2^{logit_exp}: expected NAX FastConditional"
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
                    "{label}/2^{logit_exp}: expected INT8_GATHER + INT8_SDPA_POST"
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
                "{label}/2^{logit_exp}: unexpected scatter state"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            // S_b - S_a = +1.0 => p_b = e / (1 + e), p_a = 1 / (1 + e), all other tokens have weight 0.
            let e = 1.0f64.exp();
            let expected_d0 = (((e - 1.0) / (e + 1.0)) * 100.0 * 0.5) as f32;
            for r in 0..nq as usize {
                for hi in 0..INT8_HEADS as usize {
                    let got = actual[(r * INT8_HEADS as usize + hi) * d];
                    assert!(
                        (got - expected_d0).abs() < 5e-2,
                        "{label}/2^{logit_exp} row={r} head={hi}: got {got}, expected {expected_d0}"
                    );
                }
            }
        }
    }
}

#[test]
fn int8_subnormal_fp32_scales_and_outputs_all_routes() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;
    let sub_2m127 = f32::from_bits(0x0040_0000); // exact 2^-127 (subnormal FP32)
    let huge_2p127 = f32::from_bits(0x7F00_0000); // exact 2^+127
    assert!(sub_2m127.is_subnormal());

    // 1. Subnormal scale * huge key_scales = 1.0 and subnormal key_scales * huge scale = 1.0
    //    across portable paged, NAX decode, and NAX prefill.
    for (sub_label, scale_val, ks_val) in [
        ("subnormal_scale", sub_2m127, huge_2p127),
        ("subnormal_ks", huge_2p127, sub_2m127),
    ] {
        for (route_label, nq, past, dec_nax, pref_nax, is_nax) in [
            ("portable_dec", 2, 300, Some("0"), None, false),
            ("nax_dec", 2, 300, None, None, true),
            ("nax_pref", 12, 2048, None, None, true),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if is_nax && !require_nax_or_skip(&ctx) {
                continue;
            }
            let mut case = Int8Case::new(nq, past, 1451);
            case.scale = scale_val;
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(ks_val);
            case.value_scales.fill(0.5);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 1.0;
                }
            }
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                let off0 = ((page0 * blk) * kv + kh) * d;
                case.keys[off0] = 8;
                case.values[off0] = 100;
                let off1 = ((page0 * blk + 1) * kv + kh) * d;
                case.keys[off1] = -8;
                case.values[off1] = -100;
            }
            let mut arrays = case.build_arrays(&mut ctx);
            if is_nax {
                // Use bitwise UINT32 view round-trip to make key_scales lazy without
                // running an FP32 GPU op that would flush subnormal bits to 0 under FTZ.
                let ks_u32 = ctx
                    .emit(|res, st| unsafe {
                        mlx::mlx_view(res, arrays[7], mlx::mlx_dtype__MLX_UINT32, st)
                    })
                    .expect("u32 view key_scales");
                arrays[7] = ctx
                    .emit(|res, st| unsafe {
                        mlx::mlx_view(res, ks_u32, mlx::mlx_dtype__MLX_FLOAT32, st)
                    })
                    .expect("lazy f32 view key_scales");
                assert_eq!(
                    int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
                    Int8NaxScaleMode::FastConditional,
                    "{sub_label}/{route_label}: expected NAX FastConditional"
                );
            }
            let (out, scattered) = int8_attention(
                &mut ctx,
                &arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                is_nax,
            )
            .expect(route_label);
            assert_eq!(
                scattered, is_nax,
                "{sub_label}/{route_label}: unexpected scatter state"
            );
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let w0 = 8.0f64.exp();
            let w1 = (-8.0f64).exp();
            for r in 0..nq as usize {
                let total = (past as usize) + r + 1;
                let w_rest = (total - 2) as f64;
                let expected_d0 = (((w0 * 100.0 - w1 * 100.0) / (w0 + w1 + w_rest)) * 0.5) as f32;
                for hi in 0..INT8_HEADS as usize {
                    let got = actual[(r * INT8_HEADS as usize + hi) * d];
                    assert!(
                        (got - expected_d0).abs() < 5e-2,
                        "{sub_label}/{route_label} row={r} head={hi}: got {got}, expected {expected_d0}"
                    );
                }
            }
        }
    }

    // 2. Subnormal FP32 value_scales output preservation (must NOT flush to 0.0 under Metal FTZ).
    for (route_label, nq, past, route_kind) in [
        ("portable_dec_sub_out", 2, 300, "portable"),
        ("gather_post_sub_out", 12, 2, "gather_post"),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, 1471);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(1);
        case.new_key.fill(0);
        case.new_value.fill(1);
        case.key_scales.fill(1.0);
        let expected_bits: u32 = if route_kind == "gather_post" {
            // Use normal value_scale = 2^-99 (~1.58e-30 >= 1e-30) and a lazy FP32 query with
            // S_0 = 0, S_1 = 28*ln(2) so token 0 contributes weight ~2^-28 * v=1 * 2^-99 = 2^-127
            // (subnormal FP32!) while triggering INT8_SDPA_POST's slow path via row_l1 > 2048.
            case.scale = 1.0;
            case.value_scales.fill(2.0f32.powi(-99));
            case.values.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 28.0 * std::f32::consts::LN_2;
                    case.query_f32[off + 1] = 2000.0; // pushes row_l1 > 2048 with k[1] = 0
                }
            }
            let page0 = case.table[0] as usize;
            for kh in 0..kv {
                let off0 = ((page0 * blk) * kv + kh) * d;
                case.keys[off0] = 0;
                case.values[off0] = 1;
                let off1 = ((page0 * blk + 1) * kv + kh) * d;
                case.keys[off1] = 1;
                case.values[off1] = 0;
            }
            sub_2m127.to_bits()
        } else {
            case.value_scales.fill(sub_2m127);
            sub_2m127.to_bits()
        };
        let mut arrays = case.build_arrays(&mut ctx);
        let q32 = f32_array(
            &mut ctx,
            &case.query_f32,
            &[1, INT8_HEADS, case.nq, INT8_HEAD],
        );
        if route_kind == "gather_post" {
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            arrays[0] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, q32, zero, st) })
                .expect("lazy fp32 query");
            assert!(
                int8_gather_sdpa_safe(&ctx, arrays[0], arrays[7], arrays[8], case.scale),
                "{route_label}: expected INT8_GATHER + INT8_SDPA_POST"
            );
        } else {
            arrays[0] = q32;
        }
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect(route_label);
        assert!(!scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let got = actual[0];
        assert!(
            got.is_subnormal(),
            "{route_label}: expected non-zero subnormal FP32 output, got {got:e} (bits=0x{:08x})",
            got.to_bits()
        );
        let expected_f = f32::from_bits(expected_bits);
        let rel_err = ((got - expected_f) / expected_f).abs();
        assert!(
            rel_err < 1e-2,
            "{route_label}: subnormal output {got:e} (0x{:08x}) vs expected {expected_f:e} (0x{expected_bits:08x})",
            got.to_bits()
        );
    }
}

#[test]
fn int8_nax_fast_mode_flagged_row_cancellation_matches_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    for (label, nq, past, is_prefill) in [
        ("nax_fast_decode", 4, 260, false),
        ("nax_fast_prefill", 16, 2040, true),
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
        let mut case = Int8Case::new(nq, past, 1511);
        case.scale = 1.0;
        case.key_scales.fill(1.0);
        case.value_scales.fill(1.0);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);

        // Row 0 is flagged (row_l1 > 2048) with 2^-13 score separation and cancelling
        // v = (+127, -127); FP16 PV rounds exp(-2^-13) to 1.0h and yields 0.0 instead of
        // 127 * tanh(2^-14) ~= 0.007751. Row 1 stays unflagged to verify mixed rows.
        let delta = 2.0f32.powi(-13);
        for hi in 0..INT8_HEADS as usize {
            let r0 = (hi * nq as usize) * d;
            case.query_f32[r0] = delta;
            case.query_f32[r0 + 1] = 2048.0;
            case.query_f32[r0 + 2] = 2048.0;

            let r1 = (hi * nq as usize + 1) * d;
            case.query_f32[r1] = 1.0;
        }
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.keys[off] = 1;
                    case.keys[off + 1] = 1;
                    case.keys[off + 2] = -1;
                    case.values[off] = 127;
                } else if t == 1 {
                    case.keys[off] = 0;
                    case.keys[off + 1] = 1;
                    case.keys[off + 2] = -1;
                    case.values[off] = -127;
                } else {
                    case.keys[off + 1] = -1;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                let off = (r * kv + kh) * d;
                case.new_key[off + 1] = -1;
            }
        }

        let arrays = case.build_arrays(&mut ctx);
        assert_eq!(
            int8_scales_nax_mode(&ctx, arrays[7], arrays[8], case.scale),
            Int8NaxScaleMode::Fast,
            "{label}: expected Int8NaxScaleMode::Fast (pv_mode == 0)"
        );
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
        assert!(scattered, "{label}: expected in-place NAX scatter");

        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp64();
        let expected_r0 = (127.0f64 * (f64::from(delta) * 0.5).tanh()) as f32;
        for hi in 0..INT8_HEADS as usize {
            let got0 = actual[hi * d];
            assert!(
                (got0 - expected_r0).abs() < 2e-4,
                "{label} row=0 head={hi}: got {got0}, expected {expected_r0} (FP16 PV bug returns 0.0)"
            );
            let got1 = actual[(INT8_HEADS as usize + hi) * d];
            let exp1 = expected[(INT8_HEADS as usize + hi) * d];
            assert!(
                (got1 - exp1).abs() < 5e-2,
                "{label} row=1 head={hi}: got {got1}, expected {exp1}"
            );
        }
    }
}

#[test]
fn int8_close_probability_cancellation_matches_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // 1. Metal 3.x decode, NAX decode, and NAX prefill:
    //    scores (2^-30, 0), v = (+1, -1), value_scales = 2^30 -> expected ~0.5.
    //    FP32 exp2(-2^-30 * LOG2E) rounds to 1.0f and cancels to 0.0.
    for (label, nq, past, dec_nax, pref_nax, route) in [
        ("portable_dec", 2, 300, Some("0"), None, "portable"),
        ("nax_dec", 4, 260, Some("1"), None, "nax_dec"),
        ("nax_pref", 16, 2040, None, Some("1"), "nax_pref"),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let is_nax = route != "portable";
        if is_nax && !require_nax_or_skip(&ctx) {
            continue;
        }
        let mut case = Int8Case::new(nq, past, 1523);
        case.scale = 1.0;
        case.key_scales.fill(1.0);
        case.value_scales.fill(2.0f32.powi(30));
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);

        for kh in 0..kv {
            case.key_scales[kh * d] = 2.0f32.powi(-16);
        }
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                case.query_f32[off] = 2.0f32.powi(-14); // exact FP16; * ks[0] = 2^-30
                case.query_f32[off + 1] = 100.0;
            }
        }
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.keys[off] = 1;
                    case.values[off] = 1;
                } else if t == 1 {
                    case.values[off] = -1;
                } else {
                    case.keys[off + 1] = -1;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d + 1] = -1;
            }
        }

        let mut arrays = case.build_arrays(&mut ctx);
        if is_nax {
            // Keep key_scales lazy so 1.0 / 2^-16 (> MAX_HEAD_SCALE_RATIO) exercises the
            // GPU NAX ExactPv route rather than being rejected on the host as Unsafe.
            let zero = f32_array(&mut ctx, &[0.0], &[1]);
            let ks = arrays[7];
            arrays[7] = ctx
                .emit(|res, st| unsafe { mlx::mlx_add(res, ks, zero, st) })
                .expect("lazy key_scales");
        }
        let dec_before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
        let pref_before = TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            is_nax,
        )
        .expect(label);
        assert_eq!(scattered, is_nax, "{label}: unexpected scatter flag");
        if route == "nax_dec" {
            assert_eq!(
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get),
                dec_before + 1,
                "{label}: expected NAX decode dispatch"
            );
        } else if route == "nax_pref" {
            assert_eq!(
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get),
                pref_before + 1,
                "{label}: expected NAX prefill dispatch"
            );
        }
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected_d0 = (2.0f64.powi(30) * (2.0f64.powi(-31)).tanh()) as f32;
        for hi in 0..INT8_HEADS as usize {
            let got = actual[hi * d];
            assert!(
                (got - expected_d0).abs() < 2e-3,
                "{label} head={hi}: got {got}, expected {expected_d0}"
            );
        }
    }

    // 2. Gather + INT8_SDPA_POST slow path with lazy FP32 query (vs = 0.5 satisfies
    //    int8_gather_sdpa_safe; row_l1 > 2048 triggers INT8_SDPA_POST exact DF path).
    {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let nq = 12;
        let past = 4;
        let mut case = Int8Case::new(nq, past, 1531);
        case.scale = 1.0;
        case.key_scales.fill(1.0);
        case.value_scales.fill(0.5);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                case.query_f32[off] = 2.0f32.powi(-30);
                case.query_f32[off + 1] = 2000.0;
            }
        }
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.keys[off] = 1;
                    case.values[off] = 1;
                } else if t == 1 {
                    case.values[off] = -1;
                } else {
                    case.keys[off + 1] = -1;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d + 1] = -1;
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
        .expect("gather_post close prob");
        assert!(!scattered);
        assert_eq!(
            TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
            gather_before + 1,
            "expected gather+SDPA-post route dispatch"
        );
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected_d0 = (0.5f64 * (2.0f64.powi(-31)).tanh()) as f32;
        let got = actual[0];
        let rel_err = ((got - expected_d0) / expected_d0).abs();
        assert!(
            rel_err < 1e-3,
            "gather_post close prob: got {got:e}, expected {expected_d0:e}"
        );
    }
}
