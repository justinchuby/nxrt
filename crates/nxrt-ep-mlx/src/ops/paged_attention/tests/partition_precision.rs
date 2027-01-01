use super::*;

#[test]
fn int8_deep_sink_ftz_and_cross_partition_cancellation_match_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // 1. Metal 3.x decode:
    //    (a) single-partition deep-sink diff = -208*ln(2) (below old bias-80 FTZ -206),
    //        vs = 2^125 -> normal FP32 ~1.313e-23;
    //    (b) cross-partition deep-sink diff = -261*ln(2) (below old -260 cutoff),
    //        vs = 2^127 -> subnormal FP32 ~5.83e-39.
    for (sub_label, past, live_tok, shift_bits, vs_exp, expect_subnormal) in [
        ("single_part_ftz", 300, 128usize, 208.0f32, 125, false),
        ("cross_part_261", 600, 257usize, 261.0f32, 127, true),
    ] {
        let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0"))]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(1, past, 1543);
        case.scale = 1.0;
        case.key_scales.fill(1.0);
        case.value_scales.fill(2.0f32.powi(vs_exp));
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            case.query_f32[hi * d] = shift_bits * std::f32::consts::LN_2;
        }
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.keys[off] = 1;
                } else if t == live_tok {
                    case.values[off] = 127;
                } else {
                    case.keys[off] = -1;
                }
            }
        }
        for kh in 0..kv {
            case.new_key[kh * d] = -1;
        }
        let mut arrays = case.build_arrays(&mut ctx);
        arrays[0] = f32_array(
            &mut ctx,
            &case.query_f32,
            &[1, INT8_HEADS, case.nq, INT8_HEAD],
        );
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect(sub_label);
        assert!(!scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = (127.0f64 * 2.0f64.powi(vs_exp - (shift_bits as i32))) as f32;
        let got = actual[0];
        if expect_subnormal {
            assert!(
                got.is_subnormal(),
                "{sub_label}: expected subnormal output, got {got:e} (0x{:08x})",
                got.to_bits()
            );
        }
        let rel_err = ((got - expected) / expected).abs();
        assert!(
            rel_err < 1e-2,
            "{sub_label}: got {got:e}, expected {expected:e}"
        );
    }

    // 2. Gather + INT8_SDPA_POST deep-sink subnormal (diff = -135*ln(2), vs = 0.5).
    {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let nq = 12;
        let past = 4;
        let mut case = Int8Case::new(nq, past, 1553);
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
                case.query_f32[off] = 135.0 * std::f32::consts::LN_2;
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
                } else if t == 1 {
                    case.values[off] = 127;
                } else {
                    case.keys[off] = -1;
                    case.keys[off + 1] = -1;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d] = -1;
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
        .expect("gather_post deep sink");
        assert!(!scattered);
        assert_eq!(
            TEST_INT8_GATHER_DISPATCHES.with(Cell::get),
            gather_before + 1,
            "expected gather+SDPA-post route dispatch"
        );
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = (127.0f64 * 2.0f64.powi(-136)) as f32;
        let got = actual[0];
        assert!(
            got.is_subnormal(),
            "gather_post deep sink: expected subnormal output, got {got:e}"
        );
        let rel_err = ((got - expected) / expected).abs();
        assert!(
            rel_err < 1e-2,
            "gather_post deep sink: got {got:e}, expected {expected:e}"
        );
    }

    // 3. NAX decode (cross-partition) & NAX prefill deep-sink diff = -140*ln(2), vs = 2^127
    //    -> normal FP16 output 127 * 2^-13 ~= 0.015503.
    for (label, nq, past, is_prefill) in [
        ("nax_dec_deep_sink", 4, 600, false),
        ("nax_pref_deep_sink", 16, 2040, true),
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
        let mut case = Int8Case::new(nq, past, 1559);
        case.scale = 1.0;
        case.key_scales.fill(1.0);
        for kh in 0..kv {
            case.key_scales[kh * d] = 140.0 * std::f32::consts::LN_2;
        }
        case.value_scales.fill(2.0f32.powi(127));
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = 1.0;
            }
        }
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.keys[off] = 1;
                } else if t == 257 {
                    case.values[off] = 127;
                } else {
                    case.keys[off] = -1;
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d] = -1;
            }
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
        assert_eq!(after, before + 1, "{label}: expected NAX route dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = (127.0f64 * 2.0f64.powi(-13)) as f32;
        let got = actual[0];
        let rel_err = ((got - expected) / expected).abs();
        assert!(
            rel_err < 1e-2,
            "{label}: got {got:e}, expected {expected:e}"
        );
    }
}

#[test]
fn int8_fp32_query_rejects_nax_and_preserves_precision() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    for (label, nq, past, is_prefill) in [
        ("fp32_query_decode", 4, 260, false),
        ("fp32_query_prefill", 16, 2040, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, 1571);
        case.scale = 1e-5;
        case.key_scales.fill(1.0);
        case.value_scales.fill(0.5);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        // 1e5 exceeds FP16 max (65504); if wrongly cast to FP16 NAX, QK saturates to +-inf/NaN.
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                case.query_f32[(hi * nq as usize + r) * d] = 1e5;
            }
        }
        let page0 = case.table[0] as usize;
        for kh in 0..kv {
            let off0 = ((page0 * blk) * kv + kh) * d;
            case.keys[off0] = 2;
            case.values[off0] = 100;
            let off1 = ((page0 * blk + 1) * kv + kh) * d;
            case.keys[off1] = -2;
            case.values[off1] = -100;
        }
        let mut arrays = case.build_arrays(&mut ctx);
        arrays[0] = f32_array(
            &mut ctx,
            &case.query_f32,
            &[1, INT8_HEADS, case.nq, INT8_HEAD],
        );
        let dec_before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
        let pref_before = TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            false,
        )
        .expect(label);
        assert_eq!(
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get),
            dec_before,
            "{label}: FP32 query must not dispatch NAX decode"
        );
        assert_eq!(
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get),
            pref_before,
            "{label}: FP32 query must not dispatch NAX prefill"
        );
        assert!(
            !scattered,
            "{label}: FP32 query fallback must not scatter in-place"
        );
        assert_eq!(
            ctx.dtype_of(out),
            mlx::mlx_dtype__MLX_FLOAT32,
            "{label}: expected FP32 output dtype"
        );
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp64_f32_query();
        assert!(
            expected[0] > 0.1,
            "{label}: expected non-trivial output (>0.1), got {}",
            expected[0]
        );
        // Decode runs exact DF (`1e-5`); prefill runs MLX fused FP32 SDPA, which uses TF32
        // (`relaxed_precision=true` on M5 NAX, ~1e-3 tolerance vs NaN/inf if cast to FP16).
        let tol = if is_prefill { 1e-3 } else { 1e-5 };
        assert_matches_oracle(&actual, &expected, tol, label);

        // Sanity-check that the same geometry with FP16 query DOES dispatch NAX on Metal 4.
        if require_nax_or_skip(&ctx) {
            case.query_f32.fill(0.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 1.0;
                }
            }
            let f16_arrays = case.build_arrays(&mut ctx);
            let before = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            let (_out16, scattered16) = int8_attention(
                &mut ctx,
                &f16_arrays,
                case.nq,
                case.past + case.nq,
                case.scale,
                true,
            )
            .expect("fp16 nax control");
            let after = if is_prefill {
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
            } else {
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
            };
            assert!(scattered16);
            assert_eq!(after, before + 1, "{label}: FP16 control must dispatch NAX");
        }
    }
}
