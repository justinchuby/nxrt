use super::*;

#[test]
fn int8_nax_pv_cancelling_tiny_weights_matches_oracle() {
    let Some(stream) = require_gpu_stream_or_skip() else {
        return;
    };
    let d = INT8_HEAD as usize;
    let kv = INT8_KV_HEADS as usize;
    let blk = INT8_BLOCK as usize;

    // Regime A: past = 32768 cancelling +127/-127 pair with 510 middle tiles containing
    //   logit -6.625 (keeps pk - row_max < NAT_SHIFT_10 so post_k == 0) and 63 tokens at
    //   logit -18.6875 (~ -27 ln(2), r_fp32 == true) with v = -127.
    //   Naive FP32 PV accumulation loses every -9.4e-7 contribution inside +127 (0.5 ulp ~
    //   3.81e-6), returning 0.0 instead of ~-0.01156. Tile-wise 48-bit (out, out_lo)
    //   preserves the exact residual on the NAX fast path (need_exact_row == 0).
    let build_mixed_scalar_cancel = |nq: i32, past: i32| {
        let mut case = Int8Case::new(nq, past, 3037);
        case.scale = 0.0625;
        case.key_scales.fill(1.0);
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
                case.query_f32[off + 1] = 1.0;
            }
        }
        let last_tile_start = (past as usize) - 64;
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    // logit 0.0, v = +127
                    case.values[off] = 127;
                } else if t == last_tile_start {
                    // logit 0.0, v = -127 (cancels t == 0)
                    case.values[off] = -127;
                } else if t >= 64 && t < last_tile_start {
                    if t % 64 == 0 {
                        // logit -6.625, v = 0
                        case.keys[off] = -6;
                        case.keys[off + 1] = -10;
                    } else {
                        // logit -18.6875 (~ -26.96 * ln 2), v = -127
                        case.keys[off] = -18;
                        case.keys[off + 1] = -11;
                        case.values[off] = -127;
                    }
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
        let mid_tiles = ((past as usize) / 64 - 2) as f64;
        let w_mid = (-6.625f64).exp();
        let w_lo = (-18.6875f64).exp();
        let denom = 2.0 + mid_tiles * w_mid + (mid_tiles * 63.0) * w_lo;
        let expected_d0 = ((mid_tiles * 63.0) * w_lo * (-127.0) / denom) as f32;
        (case, expected_d0)
    };

    // Cross-check closed-form oracle against full reference_fp64() on past = 2048.
    {
        let (small_case, expected_d0) = build_mixed_scalar_cancel(1, 2048);
        let ref_out = small_case.reference_fp64();
        assert!(
            (ref_out[0] - expected_d0).abs() < 1e-6,
            "closed-form oracle mismatch: ref={} vs closed={}",
            ref_out[0],
            expected_d0
        );
    }

    for (label, nq, past, dec_parts, is_prefill) in [
        ("pv_scalar_cancel_dec_1part", 1, 32768, Some("1"), false),
        ("pv_scalar_cancel_dec_multipart", 1, 32768, None, false),
        ("pv_scalar_cancel_pref_32k", 16, 32768, None, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
        ]);
        let (case, expected_d0) = build_mixed_scalar_cancel(nq, past);
        let mut expected = vec![0.0f32; (nq * INT8_HEADS * INT8_HEAD) as usize];
        for r in 0..nq as usize {
            for hi in 0..INT8_HEADS as usize {
                expected[(r * INT8_HEADS as usize + hi) * d] = expected_d0;
            }
        }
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
        assert_matches_oracle(&actual, &expected, 1e-4, label);
        assert!(
            expected_d0 < -0.010 && actual[0] < -0.010,
            "{label}: tiny-weight PV residual lost (actual={}, expected={})",
            actual[0],
            expected_d0
        );
    }

    // Regime B: 100% pure NAX pv.run fast-path cancellation (new_bias == 0 and
    //   r_fp32 == false on EVERY single past tile):
    //   All tokens stay within [0.0, -18.0] (span 18.0 <= NAT_SPAN_64 = 44.36 -> bias == 0).
    //   - Tile 0: t = 0 at logit -5.5 (v = 0, anchors pk = -5.5), t = 1..63 at -12.0
    //     (p = exp(-6.5) = 1.5e-3 >= 2^-14 -> pure NAX pv.run).
    //   - Tile 1: t = 64 at logit 0.0 (v = +127, p = exp(5.5) = 244.69, out[0] = +31076,
    //     0.5 ulp = 9.77e-4), t = 65..127 at -8.0 (p = exp(-2.5) = 0.0821 >= 2^-14).
    //   - 509 middle tiles: ALL 64 tokens at logit -18.0 -> post_k = -18 shifts every
    //     token to pv_val = 0.9769 >= 2^-14 (pure NAX pv.run); two tokens per tile have
    //     v = -127 so each tile contributes -9.47e-4 < 0.5 ulp of out[0] (dropped to 0
    //     by naive FP32 inter-tile accumulation).
    //   - Last tile: t = 32704 at logit 0.0 (v = -127, cancels t = 64), rest at -8.0.
    //   - new_key: logit -8.0 (v = 0).
    let build_nax_pv_cancel = |nq: i32, past: i32| {
        let mut case = Int8Case::new(nq, past, 3041);
        case.scale = 0.0625;
        case.key_scales.fill(1.0);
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
                case.query_f32[off + 1] = 1.0;
            }
        }
        let last_tile_start = (past as usize) - 64;
        for t in 0..past as usize {
            let page = case.table[t / blk] as usize;
            let off_tok = t % blk;
            for kh in 0..kv {
                let off = ((page * blk + off_tok) * kv + kh) * d;
                if t == 0 {
                    // logit -5.5, v = 0 -> anchors pk = -5.5
                    case.keys[off] = -5;
                    case.keys[off + 1] = -8;
                } else if t < 64 {
                    // logit -12.0, v = 0 -> pv_val = exp(-6.5) >= 2^-14
                    case.keys[off] = -12;
                } else if t == 64 {
                    // logit 0.0, v = +127
                    case.values[off] = 127;
                } else if t < 128 {
                    // logit -8.0, v = 0 -> pv_val = exp(-2.5) >= 2^-14
                    case.keys[off] = -8;
                } else if t == last_tile_start {
                    // logit 0.0, v = -127 (cancels t == 64)
                    case.values[off] = -127;
                } else if t > last_tile_start {
                    // logit -8.0, v = 0 -> pv_val = exp(-2.5) >= 2^-14
                    case.keys[off] = -8;
                } else {
                    // Middle tiles: all 64 tokens at logit -18.0 -> post_k = -18 shifts
                    // every token to pv_val = 0.9769 >= 2^-14 (pure NAX pv.run).
                    case.keys[off] = -18;
                    if t % 64 < 2 {
                        case.values[off] = -127;
                    }
                }
            }
        }
        for r in 0..nq as usize {
            for kh in 0..kv {
                case.new_key[(r * kv + kh) * d] = -8;
            }
        }
        // Verify every single past tile stays strictly on the pure NAX pv.run branch:
        // new_bias == 0 (span <= NAT_SPAN_64) and every token's pv_val >= 2^-14.
        const NAT_SPAN_64: f64 = 44.3614195558365;
        const NAT_SHIFT_8: f64 = 8.0 * std::f64::consts::LN_2;
        const NAT_SHIFT_10: f64 = 10.0 * std::f64::consts::LN_2;
        let mut pk = f64::NEG_INFINITY;
        let mut true_max = f64::NEG_INFINITY;
        let mut min_pk = f64::INFINITY;
        for tile in 0..(past as usize / 64) {
            let mut row_max = f64::NEG_INFINITY;
            let mut row_min = f64::INFINITY;
            let mut tile_logits = [0.0f64; 64];
            for (col, slot) in tile_logits.iter_mut().enumerate() {
                let t = tile * 64 + col;
                let page = case.table[t / blk] as usize;
                let off = ((page * blk + (t % blk)) * kv) * d;
                let logit = f64::from(case.keys[off]) + f64::from(case.keys[off + 1]) * 0.0625;
                *slot = logit;
                row_max = row_max.max(logit);
                row_min = row_min.min(logit);
            }
            true_max = true_max.max(row_max);
            min_pk = min_pk.min(row_min);
            assert!(
                true_max - min_pk <= NAT_SPAN_64,
                "Regime B tile {tile} tripped new_bias=80 (span={})",
                true_max - min_pk
            );
            let new_pk = if !pk.is_finite() || (row_max - pk) > NAT_SHIFT_8 {
                row_max
            } else {
                pk
            };
            let shift_l2_int = if pk.is_finite() && (pk - row_max) > NAT_SHIFT_10 {
                ((pk - row_max) * std::f64::consts::LOG2_E)
                    .min(64.0)
                    .floor() as i32
            } else {
                0
            };
            for (col, &logit) in tile_logits.iter().enumerate() {
                let raw_diff = (logit - new_pk) * std::f64::consts::LOG2_E;
                let pv_val = (raw_diff + f64::from(shift_l2_int)).exp2();
                assert!(
                    pv_val >= 6.103515625e-5,
                    "Regime B tile {tile} col {col} tripped scalar PV (pv_val={pv_val})"
                );
            }
            pk = new_pk;
        }
        let mid_tiles = ((past as usize) / 64 - 3) as f64;
        let base_denom = 2.0
            + (-5.5f64).exp()
            + 63.0 * (-12.0f64).exp()
            + 126.0 * (-8.0f64).exp()
            + (mid_tiles * 64.0) * (-18.0f64).exp();
        let numer = (mid_tiles * 2.0) * (-18.0f64).exp() * (-127.0);
        let expected_per_row: Vec<f32> = (0..nq as usize)
            .map(|r| {
                let denom = base_denom + ((r + 1) as f64) * (-8.0f64).exp();
                (numer / denom) as f32
            })
            .collect();
        (case, expected_per_row)
    };

    // Cross-check Regime B closed-form oracle against full reference_fp64() on past = 2048.
    {
        let (small_case, expected_rows) = build_nax_pv_cancel(4, 2048);
        let ref_out = small_case.reference_fp64();
        for (r, &exp_d0) in expected_rows.iter().enumerate() {
            let actual_ref = ref_out[(r * INT8_HEADS as usize) * d];
            assert!(
                (actual_ref - exp_d0).abs() < 1e-6,
                "Regime B closed-form oracle mismatch at row {r}: ref={actual_ref} vs closed={exp_d0}"
            );
        }
    }

    for (label, nq, past, dec_parts, is_prefill) in [
        ("pv_nax_run_cancel_dec_1part", 1, 32768, Some("1"), false),
        ("pv_nax_run_cancel_dec_multipart", 1, 32768, None, false),
        ("pv_nax_run_cancel_pref_32k", 16, 32768, None, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", dec_parts),
        ]);
        let (case, expected_rows) = build_nax_pv_cancel(nq, past);
        let mut expected = vec![0.0f32; (nq * INT8_HEADS * INT8_HEAD) as usize];
        for r in 0..nq as usize {
            for hi in 0..INT8_HEADS as usize {
                expected[(r * INT8_HEADS as usize + hi) * d] = expected_rows[r];
            }
        }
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
        // Direct on-GPU proof via hardware PV branch counters that EVERY tile executed
        // 2-pass NAX pv.run with zero scalar PV tiles and zero exact-overlay rows.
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
            true,
            is_prefill,
        );
        let expected_tiles = if is_prefill {
            let q_blocks = ((case.nq + 7) / 8) as u64;
            let tiles_per_qb = ((case.past + case.nq + 63) / 64) as u64;
            q_blocks * (INT8_KV_HEADS as u64) * tiles_per_qb
        } else {
            ((case.past + case.nq + 63) / 64) as u64 * (INT8_KV_HEADS as u64)
        };
        assert_eq!(
            pv_stats.need_exact_rows, 0,
            "{label}: expected zero exact-overlay rows on GPU (stats={pv_stats:?})"
        );
        assert_eq!(
            pv_stats.nax_1pass_tiles, 0,
            "{label}: expected zero 1-pass NAX PV tiles on GPU (stats={pv_stats:?})"
        );
        assert_eq!(
            pv_stats.scalar_tiles, 0,
            "{label}: expected zero scalar PV fallback tiles on GPU (stats={pv_stats:?})"
        );
        assert_eq!(
            pv_stats.nax_2pass_tiles, expected_tiles,
            "{label}: expected every tile to execute 2-pass NAX pv.run on GPU \
                 (stats={pv_stats:?}, expected={expected_tiles})"
        );
        assert_eq!(
            probe_out, actual,
            "{label}: pv_stats probe output diverged from production NAX output"
        );
        assert_matches_oracle(&actual, &expected, 2e-5, label);
        assert!(
            expected_rows[0] < -9.0e-4 && actual[0] < -9.0e-4,
            "{label}: pure NAX pv.run inter-tile residual lost (actual={}, expected={})",
            actual[0],
            expected_rows[0]
        );
    }

    // Regime C: high_vs boundary (0.004 single-pass half t_prob vs 0.005 2-pass t_prob_lo)
    //   verified against full reference_fp64() AND proved directly on GPU via FP16 prob
    //   quantization: with logits 0.0 (v=+127) and -24*2^-15 = -0.000732421875 (v=-127),
    //   single-pass pv.run rounds exp(-0.000732421875)=0.99926785 to half(0.99951172),
    //   producing ~1.24e-4 (vs true FP32 / 2-pass pv.run ~1.86e-4). Observing that exact
    //   shift proves GPU execution stayed on NAX pv.run rather than falling back to scalar PV.
    for (label, nq, past, is_prefill) in [
        ("pv_nax_branch_proof_dec", 1, 256, false),
        ("pv_nax_branch_proof_pref", 16, 2048, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_DEC_PARTS", Some("1")),
        ]);
        let run_branch_probe = |vs_val: f32| {
            let mut case = Int8Case::new(nq, past, 3047);
            case.scale = 0.0625;
            case.key_scales.fill(1.0);
            case.key_scales[1] = 0.5;
            case.value_scales.fill(vs_val);
            case.query_f32.fill(0.0);
            case.keys.fill(0);
            case.values.fill(0);
            case.new_key.fill(0);
            case.new_value.fill(0);
            for hi in 0..INT8_HEADS as usize {
                for r in 0..nq as usize {
                    let off = (hi * nq as usize + r) * d;
                    case.query_f32[off] = 16.0;
                    case.query_f32[off + 1] = 1.0 / 1024.0; // * 0.5 * 0.0625 = 2^-15 per k[1]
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
                        case.keys[off + 1] = -24; // logit = -24 * 2^-15 = -0.000732421875
                        case.values[off] = -127;
                    } else {
                        case.keys[off] = -9; // pv_val = exp(-9) = 1.23e-4 >= 2^-14
                    }
                }
            }
            for r in 0..nq as usize {
                for kh in 0..kv {
                    case.new_key[(r * kv + kh) * d] = -9;
                }
            }
            let expected = case.reference_fp64();
            let mut plan = Plan::new(Vec::new());
            let mut ctx = make_gpu_ctx(&mut plan, &stream);
            if !require_nax_or_skip(&ctx) {
                return None;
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
            let probe_arrays = case.build_arrays(&mut ctx);
            let (probe_out, pv_stats) = probe_nax_pv_stats(
                &mut ctx,
                &probe_arrays,
                case.nq,
                case.scale,
                1,
                true,
                is_prefill,
            );
            let expected_tiles = if is_prefill {
                let q_blocks = ((case.nq + 7) / 8) as u64;
                let tiles_per_qb = ((case.past + case.nq + 63) / 64) as u64;
                q_blocks * (INT8_KV_HEADS as u64) * tiles_per_qb
            } else {
                ((case.past + case.nq + 63) / 64) as u64 * (INT8_KV_HEADS as u64)
            };
            assert_eq!(
                pv_stats.need_exact_rows, 0,
                "{label} (vs={vs_val}): expected zero exact-overlay rows ({pv_stats:?})"
            );
            assert_eq!(
                pv_stats.scalar_tiles, 0,
                "{label} (vs={vs_val}): expected zero scalar PV tiles ({pv_stats:?})"
            );
            if vs_val <= 0.0045 {
                assert_eq!(
                    pv_stats.nax_1pass_tiles, expected_tiles,
                    "{label} (vs={vs_val}): expected 1-pass NAX pv.run ({pv_stats:?})"
                );
                assert_eq!(
                    pv_stats.nax_2pass_tiles, 0,
                    "{label} (vs={vs_val}): expected zero 2-pass NAX pv.run ({pv_stats:?})"
                );
            } else {
                assert_eq!(
                    pv_stats.nax_1pass_tiles, 0,
                    "{label} (vs={vs_val}): expected zero 1-pass NAX pv.run ({pv_stats:?})"
                );
                assert_eq!(
                    pv_stats.nax_2pass_tiles, expected_tiles,
                    "{label} (vs={vs_val}): expected 2-pass NAX pv.run ({pv_stats:?})"
                );
            }
            assert_eq!(
                probe_out, actual,
                "{label} (vs={vs_val}): pv_stats probe output diverged"
            );
            Some((actual, expected))
        };
        let Some((act_004, exp_004)) = run_branch_probe(0.004) else {
            return;
        };
        let Some((act_005, exp_005)) = run_branch_probe(0.005) else {
            return;
        };
        assert_matches_oracle(&act_004, &exp_004, 1e-4, label);
        assert_matches_oracle(&act_005, &exp_005, 5e-6, label);
        // Single-pass pv.run (vs=0.004) uses half(p) -> ~2/3 of true FP64 value;
        // 2-pass pv.run (vs=0.005) uses t_prob_lo -> matches FP64 (~1.00x).
        let ratio_004 = act_004[0] / exp_004[0];
        let ratio_005 = (act_005[0] * (0.004 / 0.005)) / exp_004[0];
        assert!(
            ratio_004 < 0.75 && ratio_005 > 0.98,
            "{label}: expected single-pass half pv.run vs 2-pass t_prob_lo separation \
                 (act_004={}, exp_004={}, ratio_004={}, ratio_005={})",
            act_004[0],
            exp_004[0],
            ratio_004,
            ratio_005
        );
    }

    for (label, nq, past, vs_val, is_prefill) in [
        ("pv_vs_boundary_004_dec", 4, 512, 0.004f32, false),
        ("pv_vs_boundary_005_dec", 4, 512, 0.005f32, false),
        ("pv_vs_boundary_004_pref", 16, 2048, 0.004f32, true),
        ("pv_vs_boundary_005_pref", 16, 2048, 0.005f32, true),
    ] {
        let _guard = EnvGuard::set(&[
            ("ONNXRUNTIME_EP_MLX_INT8_DECODE_NAX", Some("1")),
            ("ONNXRUNTIME_EP_MLX_INT8_PREFILL_NAX", Some("1")),
        ]);
        let mut case = Int8Case::new(nq, past, 3049);
        case.scale = 0.0625;
        case.key_scales.fill(0.125);
        case.value_scales.fill(vs_val);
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
        assert_matches_oracle(&actual, &expected, 5e-4, label);
    }
}
