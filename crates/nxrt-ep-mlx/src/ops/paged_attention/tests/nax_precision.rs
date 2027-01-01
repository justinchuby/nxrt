use super::*;

#[test]
fn int8_decode_portable_and_nax_canceling_large_value_scales_avoid_nan() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let has_nax = {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        require_nax_or_skip(&ctx)
    };
    // Partition-level values sum to +/-large, then cancel to 0 across partitions.
    // Multiplying by value_scales = 2.5e38 before reduction produces +inf + (-inf) = NaN.
    let build_case = |nq: i32, past: i32| {
        let kv = INT8_KV_HEADS as usize;
        let d = INT8_HEAD as usize;
        let blk = INT8_BLOCK as usize;
        let mut case = Int8Case::new(nq, past, 981);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        case.key_scales.fill(1.0);
        case.value_scales.fill(2.5e38);
        // Half pages +127, half pages -127 so each 256-token contiguous partition has huge
        // same-sign magnitude while the total cancels cleanly to 0.
        let half = past as usize / 2;
        for tok in 0..past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            let sign: i8 = if tok < half { 1 } else { -1 };
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                case.values[base..base + d].fill(127 * sign);
            }
        }
        case
    };

    for (label, nq, past, dec_nax, pref_nax, parts) in [
        ("portable_interleaved_cancel", 4, 256, Some("0"), None, None),
        ("nax_decode_cancel", 4, 512, None, None, Some("4")),
        ("nax_prefill_cancel", 16, 2048, None, None, None),
        (
            "gather_prefill_cancel",
            16,
            256,
            Some("0"),
            Some("gather"),
            None,
        ),
    ] {
        if dec_nax.is_none() && !has_nax {
            continue;
        }
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = build_case(nq, past);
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
        for (idx, &v) in actual.iter().enumerate() {
            assert!(
                v.is_finite() && v.abs() < 1e-3,
                "{label}[{idx}] expected finite ~0.0, got {v}"
            );
        }
    }
}

#[test]
fn int8_nax_misaligned_sliced_inputs_match_oracle() {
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
    for (label, nq, past, scatter, seed) in [
        ("nax_dec_misaligned", 4, 260, true, 991),
        ("nax_pref_misaligned", 16, 2040, false, 992),
    ] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = Int8Case::new(nq, past, seed);

        // Build lazy misaligned sliced views for query (2B offset), new_key (3B), new_value (5B),
        // table (4B), and position (4B), plus evaluated misaligned slices for key/value scales (4B).
        let mut q_pad = vec![0.0f32; 1 + case.query_f32.len()];
        q_pad[1..].copy_from_slice(&case.query_f32);
        let q_pad_f32 = f32_array(&mut ctx, &q_pad, &[q_pad.len() as i32]);
        let q_pad_f16 = ctx
            .astype(q_pad_f32, mlx::mlx_dtype__MLX_FLOAT16)
            .expect("cast padded q");
        let q_slice = ctx
            .slice(q_pad_f16, &[1], &[q_pad.len() as i32])
            .expect("slice q");
        let q16 = ctx
            .reshape(q_slice, &[1, INT8_HEADS, case.nq, INT8_HEAD])
            .expect("reshape q");

        let keys = i8_array(
            &mut ctx,
            &case.keys,
            &[case.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
        );
        let values = i8_array(
            &mut ctx,
            &case.values,
            &[case.num_blocks, INT8_BLOCK, INT8_KV_HEADS, INT8_HEAD],
        );

        let mut tab_pad = vec![777i32; 1 + case.table.len()];
        tab_pad[1..].copy_from_slice(&case.table);
        let tab_raw = i32_array(&mut ctx, &tab_pad, &[tab_pad.len() as i32]);
        let tab_slice = ctx
            .slice(tab_raw, &[1], &[tab_pad.len() as i32])
            .expect("slice table");
        let table = ctx
            .reshape(tab_slice, &[1, case.num_blocks])
            .expect("reshape table");

        let mut nk_pad = vec![42i8; 3 + case.new_key.len()];
        nk_pad[3..].copy_from_slice(&case.new_key);
        let nk_raw = i8_array(&mut ctx, &nk_pad, &[nk_pad.len() as i32]);
        let nk_slice = ctx
            .slice(nk_raw, &[3], &[nk_pad.len() as i32])
            .expect("slice new_key");
        let new_key = ctx
            .reshape(nk_slice, &[case.nq, 1, INT8_KV_HEADS, INT8_HEAD])
            .expect("reshape new_key");

        let mut nv_pad = vec![-17i8; 5 + case.new_value.len()];
        nv_pad[5..].copy_from_slice(&case.new_value);
        let nv_raw = i8_array(&mut ctx, &nv_pad, &[nv_pad.len() as i32]);
        let nv_slice = ctx
            .slice(nv_raw, &[5], &[nv_pad.len() as i32])
            .expect("slice new_value");
        let new_value = ctx
            .reshape(nv_slice, &[case.nq, 1, INT8_KV_HEADS, INT8_HEAD])
            .expect("reshape new_value");

        let pos_raw = i32_array(&mut ctx, &[999, case.past, 0], &[3]);
        let position = ctx.slice(pos_raw, &[1], &[3]).expect("slice position");

        let mut ks_pad = vec![0.0f32; 1 + case.key_scales.len()];
        ks_pad[1..].copy_from_slice(&case.key_scales);
        let ks_raw = f32_array(&mut ctx, &ks_pad, &[ks_pad.len() as i32]);
        let ks_slice = ctx
            .slice(ks_raw, &[1], &[ks_pad.len() as i32])
            .expect("slice key_scales");
        let ks = ctx
            .reshape(ks_slice, &[1, 1, INT8_KV_HEADS, INT8_HEAD])
            .expect("reshape key_scales");

        let mut vs_pad = vec![0.0f32; 1 + case.value_scales.len()];
        vs_pad[1..].copy_from_slice(&case.value_scales);
        let vs_raw = f32_array(&mut ctx, &vs_pad, &[vs_pad.len() as i32]);
        let vs_slice = ctx
            .slice(vs_raw, &[1], &[vs_pad.len() as i32])
            .expect("slice value_scales");
        let vs = ctx
            .reshape(vs_slice, &[1, 1, INT8_KV_HEADS, INT8_HEAD])
            .expect("reshape value_scales");

        // Materialize only the misaligned scale views so `int8_scales_nax_mode` sees them
        // while keeping query, table, new_key, new_value, and position lazy & misaligned.
        let mut scale_eval = VectorArray::new();
        scale_eval.append(ks);
        scale_eval.append(vs);
        mlx_wrap::eval(&scale_eval).expect("eval misaligned scale views");

        let arrays = [
            q16, keys, values, table, new_key, new_value, position, ks, vs,
        ];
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
        let expected = case.reference_fp32();
        assert_matches_oracle(&actual, &expected, 2.5e-2, label);
        if scatter {
            verify_inplace_scatter(&case, keys, values);
        }
    }
}

#[test]
fn int8_nax_large_value_scales_preserve_qk_and_pv_precision() {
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
    let kv = INT8_KV_HEADS as usize;
    let d = INT8_HEAD as usize;
    let blk = INT8_BLOCK as usize;

    for (nq, past, scatter) in [(4, 260, true), (16, 2040, false)] {
        // Subtest A: QK FP16 prescale rounding amplified by value_scales = 400.0 even when
        // raw tot_score_bound (~0.00039) is well below 0.02. Channels 0..50 (+127) and
        // 50..100 (-127) differ by 2^-12 in key_scales so FP16 prescale rounds both to 1.0
        // (collapsing the ~+4.92 output to 0.0) unless the max_vs bound routes QK to FP32.
        {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1001);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(0.001);
            for kh in 0..kv {
                case.key_scales[kh * d..kh * d + 50].fill(0.001_000_244);
            }
            case.value_scales.fill(400.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let base = (hi * nq as usize + r) * d;
                    case.query_f32[base..base + 100].fill(1.0);
                }
            }
            for tok in 0..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                let sign: i8 = if tok % 2 == 0 { 1 } else { -1 };
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    case.keys[base..base + 50].fill(127 * sign);
                    case.keys[base + 50..base + 100].fill(-127 * sign);
                    case.values[base + 1] = 127 * sign;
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
            .expect("nax large vs qk precision");
            assert_eq!(scattered, scatter);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert!(
                expected[1] > 4.0,
                "test setup expected strong QK signal (>4.0), got {}",
                expected[1]
            );
            assert_matches_oracle(
                &actual,
                &expected,
                0.15,
                &format!("nax_large_vs_qk_nq{nq}_past{past}"),
            );
        }

        // Subtest B: Exact power-of-two QK score difference 1/4096 where FP16 probability
        // rounding turns exp(-1/4096)=0.999756 into 1.0, collapsing the ~+6.20 signal to 0.0
        // unless high value_scales promotes PV accumulation to FP32.
        {
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1002);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1.0);
            case.value_scales.fill(400.0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let base = (hi * nq as usize + r) * d;
                    case.query_f32[base] = 1.0 / 256.0;
                    case.query_f32[base + 2] = 64.0;
                }
            }
            for tok in 0..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    if tok == 0 {
                        case.keys[base] = 1;
                        case.values[base + 1] = 127;
                    } else if tok == 1 {
                        case.keys[base] = 0;
                        case.values[base + 1] = -127;
                    } else {
                        case.keys[base + 2] = -10;
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d + 2] = -10;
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
            .expect("nax large vs pv precision");
            assert_eq!(scattered, scatter);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert!(
                expected[1] > 5.0,
                "test setup expected strong PV signal (>5.0), got {}",
                expected[1]
            );
            assert_matches_oracle(
                &actual,
                &expected,
                0.2,
                &format!("nax_large_vs_pv_nq{nq}_past{past}"),
            );
        }
    }
}

#[test]
fn int8_gather_subnormal_fp16_scales_preserve_fp32_precision() {
    let _guard = EnvGuard::set(&[("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("gather"))]);
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let mut plan = Plan::new(Vec::new());
    let mut ctx = make_gpu_ctx(&mut plan, &stream);
    let kv = INT8_KV_HEADS as usize;
    let d = INT8_HEAD as usize;
    let blk = INT8_BLOCK as usize;
    let mut case = Int8Case::new(16, 250, 1011);
    case.query_f32.fill(0.0);
    case.keys.fill(0);
    case.values.fill(0);
    case.new_key.fill(0);
    case.new_value.fill(0);
    case.scale = 4.0;
    case.value_scales.fill(0.1);
    // Both 8.3e-7 and 8.1e-7 satisfy 127 * ks > 1e-4 (so an FP16-safe heuristic would run
    // FP16 gather), yet for k = +/-1 both quantize to identical FP16 subnormal 14 * 2^-24,
    // collapsing the ~+5.47 signal to 0.0. Always-FP32 gather preserves full exponent range.
    for kh in 0..kv {
        for j in 0..d {
            case.key_scales[kh * d + j] = if j % 2 == 0 { 8.3e-7 } else { 8.1e-7 };
        }
    }
    for hi in 0..INT8_HEADS as usize {
        for r in 0..case.nq as usize {
            let base = (hi * case.nq as usize + r) * d;
            case.query_f32[base..base + d].fill(60_000.0);
        }
    }
    for tok in 0..case.past as usize {
        let page = case.table[tok / blk] as usize;
        let off = tok % blk;
        let sign: i8 = if tok % 2 == 0 { 1 } else { -1 };
        for kh in 0..kv {
            let base = ((page * blk + off) * kv + kh) * d;
            for j in 0..d {
                case.keys[base + j] = if j % 2 == 0 { sign } else { -sign };
            }
            case.values[base + 1] = 100 * sign;
        }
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
    .expect("gather fp32 subnormal scale precision");
    assert!(!scattered);
    let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
    let expected = case.reference_fp64();
    assert!(
        expected[1] > 4.0,
        "test setup expected strong signal (>4.0), got {}",
        expected[1]
    );
    assert_matches_oracle(&actual, &expected, 0.25, "gather_subnormal_fp16_scales");
}

#[test]
fn int8_overflowing_key_scale_times_scale_avoids_nan() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let has_nax = {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        require_nax_or_skip(&ctx)
    };
    let kv = INT8_KV_HEADS as usize;
    let d = INT8_HEAD as usize;
    let blk = INT8_BLOCK as usize;

    let build_case = |nq: i32, past: i32| {
        let mut case = Int8Case::new(nq, past, 1021);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        // key_scales * scale = 1e40 overflows FP32 to +inf; channel 0 has K=0 so naive
        // prescaling produces (+inf) * 0 = NaN while channel 1 selects token 0 cleanly.
        case.key_scales.fill(1e20);
        case.scale = 1e20;
        case.value_scales.fill(0.01);
        let q_sub = 1.0f32 / 16_777_216.0; // exact FP16 subnormal 2^-24
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let base = (hi * nq as usize + r) * d;
                case.query_f32[base] = 1.0;
                case.query_f32[base + 1] = q_sub;
            }
        }
        for tok in 0..past as usize {
            let page = case.table[tok / blk] as usize;
            let off = tok % blk;
            for kh in 0..kv {
                let base = ((page * blk + off) * kv + kh) * d;
                if tok == 0 {
                    case.keys[base + 1] = 1;
                    case.values[base] = 100;
                } else {
                    case.values[base] = -100;
                }
            }
        }
        case
    };

    for (label, nq, past, dec_nax, pref_nax, parts) in [
        ("portable_interleaved_ovf", 4, 260, Some("0"), None, None),
        ("nax_decode_ovf", 4, 520, None, None, Some("4")),
        ("nax_prefill_ovf", 16, 2040, None, None, None),
        (
            "gather_prefill_ovf",
            16,
            250,
            Some("0"),
            Some("gather"),
            None,
        ),
    ] {
        if dec_nax.is_none() && !has_nax {
            continue;
        }
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let case = build_case(nq, past);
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
        let expected = case.reference_fp64();
        assert!(
            (expected[0] - 1.0).abs() < 1e-3,
            "{label} expected +1.0, got {}",
            expected[0]
        );
        assert_matches_oracle(&actual, &expected, 2e-2, label);
    }
}

#[test]
fn int8_extreme_natural_log_scores_avoid_log2e_overflow() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let has_nax = {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        require_nax_or_skip(&ctx)
    };
    let kv = INT8_KV_HEADS as usize;
    let d = INT8_HEAD as usize;
    let blk = INT8_BLOCK as usize;

    // Score = 2.0 * 1 * 1e20 * 1.2e18 = 2.4e38 (finite FP32), whereas 2.4e38 * LOG2E = 3.46e38
    // overflows FP32 to +inf and makes (+inf) - (+inf) = NaN unless scores stay in natural log.
    for mixed_signs in [false, true] {
        for (label, nq, past, dec_nax, parts) in [
            ("portable_interleaved_nat", 4, 256, Some("0"), None),
            ("nax_decode_nat", 4, 512, None, Some("4")),
            ("nax_prefill_nat", 16, 2048, None, None),
        ] {
            if dec_nax.is_none() && !has_nax {
                continue;
            }
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", None),
                ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1031);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            case.key_scales.fill(1e20);
            case.scale = 1.2e18;
            case.value_scales.fill(0.01);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    case.query_f32[(hi * nq as usize + r) * d] = 2.0;
                }
            }
            for tok in 0..past as usize {
                let page = case.table[tok / blk] as usize;
                let off = tok % blk;
                for kh in 0..kv {
                    let base = ((page * blk + off) * kv + kh) * d;
                    if mixed_signs {
                        case.keys[base] = if tok == 0 { 1 } else { -1 };
                        case.values[base] = if tok == 0 { 100 } else { -100 };
                    } else {
                        case.keys[base] = 1;
                        case.values[base] = if tok % 2 == 0 { 100 } else { 0 };
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    let base = (r * kv + kh) * d;
                    if mixed_signs {
                        case.new_key[base] = -1;
                        case.new_value[base] = -100;
                    } else {
                        case.new_key[base] = 1;
                        case.new_value[base] = if (past as usize + r).is_multiple_of(2) {
                            100
                        } else {
                            0
                        };
                    }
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
            .expect(label);
            let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
            let expected = case.reference_fp64();
            assert_matches_oracle(
                &actual,
                &expected,
                2e-2,
                &format!("{label}_mixed{mixed_signs}"),
            );
        }
    }
}

#[test]
fn int8_nan_inputs_propagate_to_output() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let has_nax = {
        let mut plan = Plan::new(Vec::new());
        let ctx = make_gpu_ctx(&mut plan, &stream);
        require_nax_or_skip(&ctx)
    };

    // 1. NaN in query propagates across portable decode, NAX decode, NAX prefill, and gather.
    for (label, nq, past, dec_nax, pref_nax, parts) in [
        ("nan_q_portable_interleaved", 4, 260, Some("0"), None, None),
        ("nan_q_nax_decode", 4, 520, None, None, Some("4")),
        ("nan_q_nax_prefill", 16, 2040, None, None, None),
        ("nan_q_gather", 16, 250, Some("0"), Some("gather"), None),
    ] {
        if dec_nax.is_none() && !has_nax {
            continue;
        }
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", dec_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", parts),
        ]);
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, 1041);
        case.query_f32[0] = f32::NAN;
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
            actual[0].is_nan(),
            "{label}: expected NaN at row 0 head 0 dim 0, got {}",
            actual[0]
        );
    }

    // 2. NaN in key_scales or value_scales propagates across portable decode and gather.
    for nan_on_key in [true, false] {
        for (label, nq, past, pref_nax) in [
            ("nan_scale_portable_interleaved", 4, 260, None),
            ("nan_scale_gather", 16, 250, Some("gather")),
        ] {
            let _guard = EnvGuard::set(&[
                ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("0")),
                ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", pref_nax),
            ]);
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            let mut case = Int8Case::new(nq, past, 1042);
            if nan_on_key {
                case.key_scales[0] = f32::NAN;
            } else {
                case.value_scales[0] = f32::NAN;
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
                actual[0].is_nan(),
                "{label} (nan_on_key={nan_on_key}): expected NaN at output[0], got {}",
                actual[0]
            );
        }
    }
}
