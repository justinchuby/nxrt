use super::*;

/// Regression for separating integer exponent bias (`new_bias = 80`, `bias_shift = -80`)
/// from float log2 score differences before `exp2` in `dec_nax`, `pref_nax`, and
/// `dec_reduce_any`:
/// Adding `80.0f` before `exp2` rounds away a `2^-19` logit difference (since
/// `1 ulp(80.0f) = 2^-17`), turning cancelling `+127 / -127` values with a third `-127`
/// logit from `~+1.21e-4` into `0.0`.
#[test]
fn int8_nax_bias80_close_logit_difference_preserves_precision() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // Helper: q[0]=16.0 (ks=1.0) -> 1.0 per k[0]; q[1]=2^-14 (ks=0.5) -> 2^-19 per k[1]
    // (exact 3-term prescale decomposition with zero quantization error).
    let make_base = |nq: i32, past: i32, seed: u64| {
        let mut case = Int8Case::new(nq, past, seed);
        case.scale = 0.0625;
        case.key_scales.fill(1.0);
        case.key_scales[1] = 0.5;
        case.value_scales.fill(1.0);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                case.query_f32[off] = 16.0;
                case.query_f32[off + 1] = 1.0 / 16384.0;
            }
        }
        case
    };

    let run_case = |label: &str,
                    case: &Int8Case,
                    dec_parts: Option<&str>,
                    is_prefill: bool,
                    min_expected_abs: f32| {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
        ]);
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return false;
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
        assert_matches_oracle(&actual, &expected, 2e-5, label);
        assert!(
            expected[0].abs() >= min_expected_abs && actual[0].abs() >= min_expected_abs,
            "{label}: close-logit 2^-19 difference rounded away under bias=80 \
                 (actual={}, expected={})",
            actual[0],
            expected[0]
        );
        true
    };

    // Case 1: Same-tile bias == 80 (`pv_val` path) — logits 0.0 (+127), -2^-19 (-127), -127 (0).
    for (label, nq, past, dec_parts, is_prefill) in [
        ("bias80_same_tile_dec_1p", 1, 256, Some("1"), false),
        ("bias80_same_tile_dec_mp", 1, 511, Some("2"), false),
        ("bias80_same_tile_pref", 16, 2048, None, true),
    ] {
        let mut case = make_base(nq, past, 3061);
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.values[off] = 127;
                } else if t == 1 {
                    case.keys[off + 1] = -1; // logit = -2^-19
                    case.values[off] = -127;
                } else {
                    case.keys[off] = -127; // triggers new_bias = 80
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d] = -127;
            }
        }
        if !run_case(label, &case, dec_parts, is_prefill, 1.0e-4) {
            return;
        }
    }

    // Case 2: Inter-tile transition old_bias=0 -> new_bias=80 with 2^-19 peak step (`pre`/`pre_k`).
    for (label, nq, past, dec_parts, is_prefill) in [
        ("bias80_tile_flip_dec_1p", 1, 256, Some("1"), false),
        ("bias80_tile_flip_pref", 16, 2048, None, true),
    ] {
        let mut case = make_base(nq, past, 3067);
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    // Tile 0 stays unbiased (span 30 <= NAT_SPAN_64), pk = -2^-19
                    case.keys[off + 1] = -1;
                    case.values[off] = -127;
                } else if t < 64 {
                    case.keys[off] = -30;
                } else if t == 64 {
                    // Tile 1 raises peak by +2^-19 AND flips new_bias = 80 via t >= 65
                    case.values[off] = 127;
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
        if !run_case(label, &case, dec_parts, is_prefill, 1.0e-4) {
            return;
        }
    }

    // Case 3: Cross-partition `dec_reduce_any` where Partition 0 is biased (bias=80,
    //   mx = -2^-19, v = -127) and Partition 1 is unbiased (mx = 0.0, v = +127).
    //   past = 511, nq = 1, parts = 2 -> total = 512 -> 2 pages -> part_stride = 256,
    //   putting t = 0 strictly in Partition 0 and t = 256 strictly in Partition 1.
    {
        let mut case = make_base(1, 511, 3079);
        let stride = int8_nax_decode_part_stride(case.past, case.nq, 2);
        assert_eq!(
            stride, 256,
            "expected part_stride=256 so t=0 is in Partition 0 and t=256 is in Partition 1"
        );
        assert_eq!(
            256 / stride,
            1,
            "t=256 must be in Partition 1 (stride={stride})"
        );
        for t in 0..511usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.keys[off + 1] = -1; // Partition 0 peak = -2^-19
                    case.values[off] = -127;
                } else if t < 256 {
                    case.keys[off] = -127; // Partition 0 biased (bias=80)
                } else if t == 256 {
                    case.values[off] = 127; // Partition 1 peak = 0.0
                } else {
                    case.keys[off] = -30; // Partition 1 unbiased
                }
            }
        }
        for kh in 0..kv {
            case.new_key[kh * d] = -30;
        }
        let _ = run_case("bias80_cross_part_reduce", &case, Some("2"), false, 1.0e-4);
    }
}

/// Regression for preserving 48-bit `(partials, partials_lo)` and `(sums, sums_lo)` across
/// decode partition boundaries into `ort_mlx_int8_dec_reduce_any`:
/// Partition 0 holds `+127` (logit `0.0`) plus `-127 * exp(-18)` (`< 0.5 ulp(127.0)`),
/// and Partition 1 cancels `+127` with `-127` (logit `0.0`). Collapsing `out + out_lo`
/// before `dec_reduce_any` returns `0.0` instead of `~-9.67e-7`.
#[test]
fn int8_nax_decode_cross_partition_pv_cancellation_matches_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    for (label, bg_key, large_cluster) in [
        ("dec_xpart_cancel_fast_exact_1tok", -40i8, false),
        ("dec_xpart_cancel_biased_1tok", -127i8, false),
        ("dec_xpart_cancel_fast_cluster", -40i8, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("2")),
        ]);
        // past = 511, nq = 1, parts = 2 -> total = 512 -> 2 pages -> part_stride = 256:
        // Partition 0 owns [0, 256) and Partition 1 owns [256, 512).
        let mut case = Int8Case::new(1, 511, 3083);
        let stride = int8_nax_decode_part_stride(case.past, case.nq, 2);
        assert_eq!(stride, 256, "{label}: expected part_stride=256");
        assert_eq!(191 / stride, 0, "{label}: t=191 must be in Partition 0");
        assert_eq!(256 / stride, 1, "{label}: t=256 must be in Partition 1");
        assert_eq!(319 / stride, 1, "{label}: t=319 must be in Partition 1");
        case.scale = 0.0625;
        case.key_scales.fill(1.0);
        case.value_scales.fill(1.0);
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            case.query_f32[hi * d] = 16.0;
        }
        for t in 0..511usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if !large_cluster {
                    if t == 0 {
                        case.values[off] = 127;
                    } else if t == 1 {
                        case.keys[off] = -18;
                        case.values[off] = -127;
                    } else if t == 256 {
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = bg_key;
                    }
                } else if t < 64 {
                    // Partition 0 dominant sum: 64 * 127 = +8128 (0.5 ulp = 2.44e-4)
                    case.values[off] = 127;
                } else if t < 192 {
                    // 128 tiny tokens each -127 * exp(-14) = -1.056e-4 < 0.5 ulp(8128)
                    case.keys[off] = -14;
                    case.values[off] = -127;
                } else if (256..320).contains(&t) {
                    // Partition 1 cancels +8128 with -8128
                    case.values[off] = -127;
                } else {
                    case.keys[off] = bg_key;
                }
            }
        }
        for kh in 0..kv {
            case.new_key[kh * d] = bg_key;
        }
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return;
        }
        let arrays = case.build_arrays(&mut ctx);
        let before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        let after = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
        assert_eq!(after, before + 1, "{label}: expected NAX decode dispatch");
        assert!(scattered);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        assert_prescale_fast_path(&mut ctx, &arrays, case.nq, case.scale, false, label);
        assert_matches_oracle(&actual, &expected, 2e-6, label);
        let min_neg = if large_cluster { -9.0e-5 } else { -8.0e-7 };
        assert!(
            expected[0] < min_neg && actual[0] < min_neg,
            "{label}: cross-partition out_lo lost (actual={}, expected={})",
            actual[0],
            expected[0]
        );
    }
}

/// Regression for sub-FP32 close-logit residual (`delta = -2^-25`) in Fast NAX mode across
/// `dec_nax` (2-pass NAX `pv.run`, partial-tile scalar PV, biased same-tile & inter-tile),
/// `dec_reduce_any` (cross-partition unbiased & biased), and `pref_nax` (pure 2-pass NAX
/// `pv.run` & biased inter-tile).
///
/// FP32 `exp2(-2^-25 * LOG2E)` rounds to `1.0f`, cancelling `+127` and `-127` to exact `0.0`
/// even though `vs = 1.0` (within Fast NAX `max_vs <= 1.0`, `need_exact_row == 0`) produces a
/// true FP16 output of `~1.8e-6` (~30 FP16 ULPs above `0.0`). Splitting `exp(d)` into
/// double-float `(p_hi, p_lo)` preserves the exact `-2^-25` tail on the Fast NAX path.
#[test]
fn int8_nax_close_logit_2m25_residual_matches_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    let make_base = |nq: i32, past: i32, seed: u64| {
        let mut case = Int8Case::new(nq, past, seed);
        case.scale = 0.0625;
        case.key_scales.fill(1.0);
        case.key_scales[1] = 1.0 / 128.0; // 2^-7
        case.value_scales.fill(1.0); // max_vs <= 1.0 -> stays on Fast NAX path (`need_exact_row == 0`)
        case.query_f32.fill(0.0);
        case.keys.fill(0);
        case.values.fill(0);
        case.new_key.fill(0);
        case.new_value.fill(0);
        for hi in 0..INT8_HEADS as usize {
            for r in 0..nq as usize {
                let off = (hi * nq as usize + r) * d;
                case.query_f32[off] = 16.0; // * 1.0 * 0.0625 = 1.0 per k[0]
                // 2^-14 is exact in FP16; * 2^-7 * 2^-4 = 2^-25 per k[1]
                case.query_f32[off + 1] = 1.0 / 16384.0;
            }
        }
        case
    };

    let run_case = |label: &str,
                    case: &Int8Case,
                    dec_parts: Option<&str>,
                    scatter_inplace: bool,
                    is_prefill: bool,
                    expect_pure_nax_2pass: bool,
                    expect_nonzero_scalar: bool|
     -> bool {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
        ]);
        let expected = case.reference_fp64();
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        if !require_nax_or_skip(&ctx) {
            return false;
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
            scatter_inplace,
        )
        .expect(label);
        let after = if is_prefill {
            TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get)
        } else {
            TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get)
        };
        assert_eq!(after, before + 1, "{label}: expected NAX dispatch");
        assert_eq!(scattered, scatter_inplace);
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);

        let probe_arrays = case.build_arrays(&mut ctx);
        let parts = if is_prefill {
            1
        } else {
            int8_nax_decode_parts(case.past + case.nq)
        };
        let (probe_out, pv_stats) = probe_nax_pv_stats(
            &mut ctx,
            &probe_arrays,
            case.nq,
            case.scale,
            parts,
            scatter_inplace,
            is_prefill,
        );
        assert_eq!(
            pv_stats.need_exact_rows, 0,
            "{label}: expected Fast NAX path (need_exact_rows == 0, got {pv_stats:?})"
        );
        assert_eq!(
            pv_stats.nax_1pass_tiles, 0,
            "{label}: expected zero 1-pass tiles at vs=1.0 ({pv_stats:?})"
        );
        if expect_pure_nax_2pass {
            assert_eq!(
                pv_stats.scalar_tiles, 0,
                "{label}: expected pure 2-pass NAX pv.run ({pv_stats:?})"
            );
            assert!(
                pv_stats.nax_2pass_tiles > 0,
                "{label}: expected positive 2-pass NAX tiles ({pv_stats:?})"
            );
        }
        if expect_nonzero_scalar {
            assert!(
                pv_stats.scalar_tiles > 0,
                "{label}: expected scalar PV tiles ({pv_stats:?})"
            );
        }
        assert_eq!(
            probe_out, actual,
            "{label}: pv_stats probe output diverged from production output"
        );
        assert_matches_oracle(&actual, &expected, 1e-7, label);
        assert!(
            expected[0] > 1.5e-6 && actual[0] > 1.5e-6,
            "{label}: -2^-25 close-logit residual lost (actual={}, expected={})",
            actual[0],
            expected[0]
        );
        true
    };

    // 1. Decode 1-part pure 2-pass NAX pv.run (`scatter_inplace = true`, bg -9 -> pv >= 2^-14).
    {
        let mut case = make_base(1, 255, 3089);
        for t in 0..255usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.values[off] = 127;
                } else if t == 1 {
                    case.keys[off + 1] = -1; // logit = -2^-25
                    case.values[off] = -127;
                } else {
                    case.keys[off] = -9;
                }
            }
        }
        for kh in 0..kv {
            case.new_key[kh * d] = -9;
        }
        if !run_case(
            "close2m25_dec_nax_2pass",
            &case,
            Some("1"),
            true,
            false,
            true,
            false,
        ) {
            return;
        }
    }

    // 2. Decode partial-tile scalar PV (`scatter_inplace = false`, new_key at t = 255 carries -2^-25).
    {
        let mut case = make_base(1, 255, 3109);
        for t in 0..255usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 254 {
                    case.values[off] = 127;
                } else {
                    case.keys[off] = -9;
                }
            }
        }
        for kh in 0..kv {
            case.new_key[kh * d + 1] = -1; // logit = -2^-25 in partial tail tile
            case.new_value[kh * d] = -127;
        }
        if !run_case(
            "close2m25_dec_partial_scalar",
            &case,
            Some("1"),
            false,
            false,
            false,
            true,
        ) {
            return;
        }
    }

    // 3. Decode & Prefill biased (`new_bias = 80`) inter-tile (`carry_lo_tg`) and same-tile (`sp_tg.fprob.lo`).
    for (label, nq, past, dec_parts, is_prefill, same_tile) in [
        (
            "close2m25_dec_biased_intertile",
            1,
            255,
            Some("1"),
            false,
            false,
        ),
        (
            "close2m25_pref_biased_intertile",
            16,
            2048,
            None,
            true,
            false,
        ),
        (
            "close2m25_dec_biased_sametile",
            1,
            255,
            Some("1"),
            false,
            true,
        ),
        ("close2m25_pref_biased_sametile", 16, 2048, None, true, true),
    ] {
        let mut case = make_base(nq, past, 3119);
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if same_tile {
                    if t == 0 {
                        case.values[off] = 127; // Tile 0 peak = 0.0, bias = 80
                    } else if t == 1 {
                        case.keys[off + 1] = -1; // Tile 0 sp_tg.fprob.lo carries -2^-25 * 2^80
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = -127;
                    }
                } else if t == 0 {
                    case.keys[off + 1] = -1; // Tile 0 peak = -2^-25 (unbiased)
                    case.values[off] = -127;
                } else if t < 64 {
                    case.keys[off] = -9;
                } else if t == 64 {
                    case.values[off] = 127; // Tile 1 peak = 0.0 & flips bias = 80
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
        if !run_case(label, &case, dec_parts, true, is_prefill, false, true) {
            return;
        }
    }

    // 4. Decode cross-partition `dec_reduce_any` (unbiased & biased Partition 0 -> `fac_lo_tg`).
    for (label, p0_bg, expect_pure_nax, expect_scalar) in [
        ("close2m25_dec_xpart_unbiased", -9i8, true, false),
        ("close2m25_dec_xpart_biased", -127i8, false, true),
    ] {
        let mut case = make_base(1, 511, 3121);
        let stride = int8_nax_decode_part_stride(case.past, case.nq, 2);
        assert_eq!(stride, 256, "{label}: expected part_stride=256");
        assert_eq!(256 / stride, 1, "{label}: t=256 must be in Partition 1");
        for t in 0..511usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.keys[off + 1] = -1; // Partition 0 peak = -2^-25
                    case.values[off] = -127;
                } else if t < 256 {
                    case.keys[off] = p0_bg;
                } else if t == 256 {
                    case.values[off] = 127; // Partition 1 peak = 0.0
                } else {
                    case.keys[off] = -9;
                }
            }
        }
        for kh in 0..kv {
            case.new_key[kh * d] = -9;
        }
        if !run_case(
            label,
            &case,
            Some("2"),
            true,
            false,
            expect_pure_nax,
            expect_scalar,
        ) {
            return;
        }
    }

    // 5. Prefill pure 2-pass NAX `pv.run` (`nq = 16, past = 2048, scatter_inplace = true`).
    {
        let mut case = make_base(16, 2048, 3137);
        for t in 0..2048usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    case.values[off] = 127;
                } else if t == 1 {
                    case.keys[off + 1] = -1; // logit = -2^-25
                    case.values[off] = -127;
                } else {
                    case.keys[off] = -9;
                }
            }
        }
        for r in 0..16usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d] = -9;
            }
        }
        let _ = run_case(
            "close2m25_pref_nax_2pass",
            &case,
            None,
            true,
            true,
            true,
            false,
        );
    }
}

#[test]
fn int8_nax_qwen_scale_regime_matches_fp64_oracle() {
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
    let kv = INT8_KV_HEADS as usize;
    let d = INT8_HEAD as usize;
    for (label, nq, past, seed) in [
        ("qwen_regime_dec_1", 1, 520, 2001),
        ("qwen_regime_dec_8", 8, 1040, 2002),
        ("qwen_regime_pref_16", 16, 2048, 2003),
        ("qwen_regime_pref_52", 52, 2048, 2004),
    ] {
        let mut plan = Plan::new(Vec::new());
        let mut ctx = make_gpu_ctx(&mut plan, &stream);
        let mut case = Int8Case::new(nq, past, seed);
        // Match measured Qwen3.8-27B INT8 KV scale regime:
        // key_scales in [0.0003, 0.18] (per-head ratio <= 600 < 1024),
        // value_scales in [0.007, 0.91] (<= 1.0).
        for kh in 0..kv {
            for c in 0..d {
                let t = (c as f32) / ((d - 1) as f32);
                case.key_scales[kh * d + c] = 0.0003 + 0.1797 * t * t;
                case.value_scales[kh * d + c] = 0.007 + 0.903 * (1.0 - t);
            }
        }
        let arrays = case.build_arrays(&mut ctx);
        let dec_before = TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get);
        let pref_before = TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get);
        let (out, scattered) = int8_attention(
            &mut ctx,
            &arrays,
            case.nq,
            case.past + case.nq,
            case.scale,
            true,
        )
        .expect(label);
        assert!(scattered, "{label}: expected Metal 4 NAX in-place scatter");
        if nq > 8 {
            assert_eq!(
                TEST_INT8_NAX_PREFILL_DISPATCHES.with(Cell::get),
                pref_before + 1,
                "{label}: expected NAX prefill dispatch"
            );
        } else {
            assert_eq!(
                TEST_INT8_NAX_DECODE_DISPATCHES.with(Cell::get),
                dec_before + 1,
                "{label}: expected NAX decode dispatch"
            );
        }
        let actual = eval_output_row_major_f32(&mut ctx, out, case.nq);
        let expected = case.reference_fp64();
        assert_matches_oracle(&actual, &expected, 2.5e-2, label);
        verify_inplace_scatter(&case, arrays[1], arrays[2]);
    }
}
