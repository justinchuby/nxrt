use super::*;

#[test]
fn standalone_gated_convolution_preserves_piece_order_and_state() {
    const H: usize = 67;
    for (seq, taps, dilation) in [
        (1, 3, 1),
        (2, 4, 2),
        (257, 7, 1),
        (5, 1, 1),
        (31, 5, 4),
        (19, 6, 3),
    ] {
        let pad = (taps - 1) * dilation;
        let node = make_node(
            OP_GATED,
            BTreeMap::from([
                ("H".into(), Attribute::Int(H as i64)),
                ("conv_kernel".into(), Attribute::Int(taps as i64)),
                ("dilation".into(), Attribute::Int(dilation as i64)),
                ("piece_order".into(), Attribute::Ints(vec![1, 2, 0])),
            ]),
        );
        let kernel = GatedConvFactory.create(&node, &[]).unwrap();
        let x: Vec<_> = (0..2 * seq * 3 * H)
            .map(|i| ((i % 47) as f32 - 23.) / 29.)
            .collect();
        let w: Vec<_> = (0..H * taps).map(|i| (i % 11) as f32 / 17.).collect();
        let past: Vec<_> = (0..2 * H * pad).map(|i| -(i as f32) / 43.).collect();
        let bias: Vec<_> = (0..H).map(|i| i as f32 / 13.).collect();
        let mut y = vec![f32::NAN; 2 * seq * H];
        let mut state = vec![f32::NAN; 2 * H * pad];
        let past_shape = [2, H, pad];
        let past_strides = [(H * pad) as i64, pad as i64, 1];
        kernel
            .execute(
                &[
                    view_f32(
                        &x,
                        &[2, seq, 3 * H],
                        &[(seq * 3 * H) as i64, (3 * H) as i64, 1],
                    ),
                    view_f32(&w, &[H, taps], &[taps as i64, 1]),
                    view_f32(&bias, &[H], &[1]),
                    view_f32(&past, &past_shape, &past_strides),
                ],
                &mut [
                    test_mut(&mut y, &[2, seq, H]),
                    test_mut(&mut state, &past_shape),
                ],
            )
            .unwrap();
        for b in 0..2 {
            for c in 0..H {
                let start = (b * H + c) * pad;
                let mut history = past[start..start + pad].to_vec();
                for t in 0..seq {
                    let row = b * seq + t;
                    let col = row * 3 * H + c;
                    history.push(x[col + H] * x[col + 2 * H]);
                    let mut expected = bias[c];
                    for j in 0..taps {
                        expected += w[c * taps + j] * history[t + j * dilation];
                    }
                    assert_eq!(y[row * H + c].to_bits(), (x[col] * expected).to_bits());
                }
                assert_eq!(&state[start..start + pad], &history[seq..]);
            }
        }
    }
}

#[test]
fn shortconv_integer_banks_keep_float32_conv_and_quantize_gated_intermediate() {
    let k = 512usize;
    let h = 64usize;
    let three_h = 3 * h;
    let n_out = 40usize;
    let k_conv = 3usize;
    let pad = k_conv - 1;
    let fmt_in = BlockFormat::Onnx(Format::Q4K);
    let fmt_out = BlockFormat::Q8_0;
    let node = |banks: &[&str], has_out: bool| {
        let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, banks);
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert("H".into(), Attribute::Int(h as i64));
        attrs.insert(
            "N_out".into(),
            Attribute::Int(if has_out { n_out } else { h } as i64),
        );
        attrs.insert("conv_kernel".into(), Attribute::Int(k_conv as i64));
        attrs.insert("has_out_proj".into(), Attribute::Int(i64::from(has_out)));
        let formats = if has_out {
            vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]
        } else {
            vec![b"gguf:q4_k".to_vec()]
        };
        attrs.insert("formats".into(), Attribute::Strings(formats));
        make_node(OP_SHORTCONV, attrs)
    };
    // q8_k cannot drive the Q8_0 out bank.
    let refused = node(&["q8_k", "q8_k"], true);
    let reason = BlockQuantizedShortConvFactory::default()
        .unsupported_reason(&refused, 21, &[], &[])
        .expect("q8_k on a Q8_0 out bank must fail closed");
    assert!(
        reason.contains("bank 1") && reason.contains("q8_k"),
        "{reason}"
    );

    let full_node = node(&["q8_k", "q8_0"], true);
    assert_eq!(
        BlockQuantizedShortConvFactory::default().unsupported_reason(&full_node, 21, &[], &[]),
        None
    );
    let full = BlockQuantizedShortConvFactory::default()
        .build(&full_node)
        .unwrap();
    let gated_only = BlockQuantizedShortConvFactory::default()
        .create(&node(&["q8_k"], false), &[])
        .unwrap();
    // Constant weights: the q8_k Q4_K in bank uses its persistent rows8 repack.
    let mut gated_rows8 = BlockQuantizedShortConvFactory::default()
        .create(&node(&["q8_k"], false), &[])
        .unwrap();
    gated_rows8.set_constant_inputs(&[false, true, true]);

    let w_in = rand_packed_finite(fmt_in, k, three_h, 1901);
    let w_out = rand_packed_finite(fmt_out, h, n_out, 1902);
    let conv_w = rand_f32(h * k_conv, 1903);
    let s_win = [three_h, k.div_ceil(fmt_in.qk()), fmt_in.block_bytes()];
    let s_wout = [n_out, h.div_ceil(fmt_out.qk()), fmt_out.block_bytes()];
    let s_cw = [h, 1, k_conv];
    let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
    let (st_win, st_wout) = (st_w(&s_win), st_w(&s_wout));
    let st_cw = [k_conv as i64, k_conv as i64, 1];

    // The gated intermediate is cubic in x (C * conv(B * x) of three K=512
    // Q4_K projections), so unscaled rand_f32 inputs (|x| < 2) push its q8_0
    // block scale past f16::MAX. The out bank must fail closed on that.
    {
        let seq = 1usize;
        let x = rand_f32(seq * k, 2000 + seq as u64);
        let (x_shape, st_x) = ([1, seq, k], [(seq * k) as i64, k as i64, 1]);
        let (y_s, p_s) = ([1, seq, n_out], [1, h, pad]);
        let mut y = vec![0.0f32; seq * n_out];
        let mut state = vec![0.0f32; h * pad];
        let inputs = [
            test_view(&x, &x_shape, &st_x),
            test_view(&w_in, &s_win, &st_win),
            test_view(&conv_w, &s_cw, &st_cw),
            TensorView::absent(DataType::Float32),
            test_view(&w_out, &s_wout, &st_wout),
        ];
        let mut outputs = [test_mut(&mut y, &y_s), test_mut(&mut state, &p_s)];
        let err = full
            .execute(&inputs, &mut outputs)
            .expect_err("an unrepresentable q8_0 activation scale must fail closed");
        assert!(
            format!("{err:?}").contains("cannot be stored as finite f16"),
            "{err:?}"
        );
    }

    // Representability bound for the parity runs below. rand_packed Q4_K
    // weights satisfy |w| <= d*63*15 + dmin*63 < 123 (d < 0.125,
    // dmin < 0.0625), so with |x| < 2a every in-projection output is
    // bounded by B = 512 * 123 * 2a, and |gated| <= B * (3 * 2) * B^2 = 6B^3
    // (|conv_w| < 2, k_conv = 3). An f16-finite q8_0 scale needs
    // 6B^3 / 127 <= 65504, i.e. a <= 8.8e-4; a = 2^-11 leaves ~6x margin
    // and, being a power of two, rescales the inputs exactly.
    const X_SCALE: f32 = 1.0 / 2048.0;
    for &seq in &[1usize, 5] {
        let x: Vec<f32> = rand_f32(seq * k, 2000 + seq as u64)
            .into_iter()
            .map(|v| v * X_SCALE)
            .collect();
        let x_shape = [1, seq, k];
        let st_x = [(seq * k) as i64, k as i64, 1];
        let p_s = [1, h, pad];

        // Reference: integer in-projection, then the float32 conv in kernel order.
        let bcx = ref_project_arithmetic(
            ActivationArithmetic::Q8K,
            fmt_in,
            &w_in,
            &x,
            seq,
            k,
            three_h,
            None,
        );
        let mut gated_ref = vec![0.0f32; seq * h];
        for c in 0..h {
            let bx: Vec<f32> = (0..seq)
                .map(|t| bcx[t * three_h + c] * bcx[t * three_h + 2 * h + c])
                .collect();
            for t in 0..seq {
                let mut acc = 0.0f32;
                for k_i in 0..k_conv {
                    let pos = t + k_i;
                    let val = if pos < pad { 0.0 } else { bx[pos - pad] };
                    acc += conv_w[c * k_conv + k_i] * val;
                }
                gated_ref[t * h + c] = bcx[t * three_h + h + c] * acc;
            }
        }

        let mut gated = vec![0.0f32; seq * h];
        let mut state_a = vec![0.0f32; h * pad];
        {
            let inputs = [
                test_view(&x, &x_shape, &st_x),
                test_view(&w_in, &s_win, &st_win),
                test_view(&conv_w, &s_cw, &st_cw),
            ];
            let y_s = [1, seq, h];
            let mut outputs = [test_mut(&mut gated, &y_s), test_mut(&mut state_a, &p_s)];
            gated_only.execute(&inputs, &mut outputs).unwrap();
        }
        for (idx, (&e, &g)) in gated_ref.iter().zip(&gated).enumerate() {
            assert_eq!(e.to_bits(), g.to_bits(), "gated seq={seq} idx={idx}");
        }
        // Keep this fixture away from both scale overflow and underflow
        // so every block exercises a nonzero dot scale.
        for (block, values) in gated.chunks(32).enumerate() {
            let scale = values.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            let stored = half::f16::from_f32(scale);
            assert!(
                stored.is_finite() && stored != half::f16::ZERO,
                "seq={seq} gated block {block} q8_0 scale {scale} is not a finite nonzero f16; \
                     re-derive X_SCALE"
            );
        }
        assert!(
            state_a.iter().any(|&v| v != 0.0),
            "seq={seq} retained conv state must be nonzero"
        );
        {
            let mut repacked = vec![f32::NAN; seq * h];
            let mut state_r = vec![f32::NAN; h * pad];
            let inputs = [
                test_view(&x, &x_shape, &st_x),
                test_view(&w_in, &s_win, &st_win),
                test_view(&conv_w, &s_cw, &st_cw),
            ];
            let y_s = [1, seq, h];
            let mut outputs = [test_mut(&mut repacked, &y_s), test_mut(&mut state_r, &p_s)];
            gated_rows8.execute(&inputs, &mut outputs).unwrap();
            assert_eq!(
                repacked.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                gated.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "rows8 gated seq={seq}"
            );
            assert_eq!(
                state_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                state_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "rows8 state seq={seq}"
            );
        }

        // The out bank quantizes the freshly gated intermediate.
        let expected = ref_project_arithmetic(
            ActivationArithmetic::Q8_0,
            fmt_out,
            &w_out,
            &gated,
            seq,
            h,
            n_out,
            None,
        );
        let mut actual = vec![0.0f32; seq * n_out];
        let mut state_b = vec![0.0f32; h * pad];
        {
            let inputs = [
                test_view(&x, &x_shape, &st_x),
                test_view(&w_in, &s_win, &st_win),
                test_view(&conv_w, &s_cw, &st_cw),
                TensorView::absent(DataType::Float32),
                test_view(&w_out, &s_wout, &st_wout),
            ];
            let y_s = [1, seq, n_out];
            let mut outputs = [test_mut(&mut actual, &y_s), test_mut(&mut state_b, &p_s)];
            full.execute(&inputs, &mut outputs).unwrap();
        }
        for (idx, (&e, &g)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(e.to_bits(), g.to_bits(), "out seq={seq} idx={idx}");
        }
        // Exact bound workspace: bcx/gated regions plus the quantized region
        // reused for x and then the gated intermediate; outputs and state
        // must match the owned-scratch run bit for bit.
        let owned: Vec<u32> = actual.iter().chain(&state_b).map(|v| v.to_bits()).collect();
        let layout = full.workspace_for_batch_seq(1, seq).unwrap();
        assert_exact_workspace_and_short_refusal(
            &format!("ShortConv seq={seq}"),
            layout.bytes(),
            &owned,
            |view| {
                let mut y = vec![f32::NAN; seq * n_out];
                let mut state = vec![f32::NAN; h * pad];
                {
                    let inputs = [
                        test_view(&x, &x_shape, &st_x),
                        test_view(&w_in, &s_win, &st_win),
                        test_view(&conv_w, &s_cw, &st_cw),
                        TensorView::absent(DataType::Float32),
                        test_view(&w_out, &s_wout, &st_wout),
                    ];
                    let y_s = [1, seq, n_out];
                    let mut outputs = [test_mut(&mut y, &y_s), test_mut(&mut state, &p_s)];
                    full.execute_impl(&inputs, &mut outputs, Some(view))?;
                }
                Ok(y.iter().chain(&state).map(|v| v.to_bits()).collect())
            },
        );
        // Recurrent state stays float32 and independent of the out bank.
        assert_eq!(state_a, state_b);
    }
}

#[test]
fn shortconv_chunked_equals_autoregressive_step_by_step_and_handles_aliased_state() {
    let b = 2usize;
    let k = 256usize;
    let h = 64usize;
    let n_out = 64usize;
    let k_conv = 7usize;
    let pad = k_conv - 1;
    let fmt_in = BlockFormat::Onnx(Format::Q4K);
    let fmt_out = BlockFormat::Q8_0;

    let mut attrs = BTreeMap::new();
    attrs.insert("K".into(), Attribute::Int(k as i64));
    attrs.insert("H".into(), Attribute::Int(h as i64));
    attrs.insert("N_out".into(), Attribute::Int(n_out as i64));
    attrs.insert("conv_kernel".into(), Attribute::Int(k_conv as i64));
    attrs.insert("dilation".into(), Attribute::Int(1));
    attrs.insert("has_out_proj".into(), Attribute::Int(1));
    attrs.insert("piece_order".into(), Attribute::Ints(vec![0, 2, 1]));
    attrs.insert(
        "formats".into(),
        Attribute::Strings(vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]),
    );
    attrs.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"float32".to_vec()),
    );
    attrs.insert("block_layout_version".into(), Attribute::Int(1));
    let kernel = BlockQuantizedShortConvFactory::default()
        .create(&make_node(OP_SHORTCONV, attrs), &[])
        .unwrap();

    let w_in = rand_packed(fmt_in, k, 3 * h, 901);
    let w_out = rand_packed(fmt_out, h, n_out, 902);
    let conv_w = rand_f32(h * k_conv, 903);
    let seq_total = 9usize;
    let x_all = rand_f32(b * seq_total * k, 904);

    // Run full 9-token prefill in one chunk.
    let s_win = [3 * h, k.div_ceil(fmt_in.qk()), fmt_in.block_bytes()];
    let s_wout = [n_out, h.div_ceil(fmt_out.qk()), fmt_out.block_bytes()];
    let s_cw = [h, 1, k_conv];
    let st_win = [(s_win[1] * s_win[2]) as i64, s_win[2] as i64, 1];
    let st_wout = [(s_wout[1] * s_wout[2]) as i64, s_wout[2] as i64, 1];
    let st_cw = [k_conv as i64, k_conv as i64, 1];

    let x_chunk_shape = [b, seq_total, k];
    let st_x_chunk = [(seq_total * k) as i64, k as i64, 1];
    let mut y_chunk = vec![0.0f32; b * seq_total * n_out];
    let mut state_chunk = vec![0.0f32; b * h * pad];
    {
        let inputs = [
            view_f32(&x_all, &x_chunk_shape, &st_x_chunk),
            view_u8(&w_in, &s_win, &st_win),
            view_f32(&conv_w, &s_cw, &st_cw),
            TensorView::absent(DataType::Float32),
            view_u8(&w_out, &s_wout, &st_wout),
        ];
        let y_s = [b, seq_total, n_out];
        let st_yc = [(seq_total * n_out) as i64, n_out as i64, 1];
        let p_s = [b, h, pad];
        let st_pc = [(h * pad) as i64, pad as i64, 1];
        let mut outputs = [
            mut_f32(&mut y_chunk, &y_s, &st_yc),
            mut_f32(&mut state_chunk, &p_s, &st_pc),
        ];
        use crate::kernels::testutil::PreparedTestKernel;
        (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();
    }

    // Run step-by-step (`S = 1`) WITH in-place aliased `past_state` == `present_state` buffer!
    let mut rolling_state = vec![0.0f32; b * h * pad];
    let mut y_steps = vec![0.0f32; b * seq_total * n_out];
    let state_shape = [b, h, pad];
    let st_state = [(h * pad) as i64, pad as i64, 1];
    for step in 0..seq_total {
        let mut x_step = vec![0.0f32; b * k];
        for bi in 0..b {
            x_step[bi * k..(bi + 1) * k].copy_from_slice(
                &x_all[(bi * seq_total + step) * k..(bi * seq_total + step + 1) * k],
            );
        }
        let x_s = [b, 1, k];
        let st_x = [k as i64, k as i64, 1];
        let mut y_one = vec![0.0f32; b * n_out];
        let y_s = [b, 1, n_out];
        let st_y = [n_out as i64, n_out as i64, 1];

        // Intentionally alias `past_view` and `present_mut` onto `rolling_state`
        // just like persistent `DeviceIoBinding` does during decode!
        let state_ptr = rolling_state.as_mut_ptr();
        let past_view = TensorView::new(
            nxrt_ep_api::DevicePtr(state_ptr.cast()),
            DataType::Float32,
            &state_shape,
            &st_state,
            nxrt_ep_api::DeviceId::cpu(),
        );
        let present_mut = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(state_ptr.cast()),
            DataType::Float32,
            &state_shape,
            &st_state,
            nxrt_ep_api::DeviceId::cpu(),
        );
        let inputs = [
            view_f32(&x_step, &x_s, &st_x),
            view_u8(&w_in, &s_win, &st_win),
            view_f32(&conv_w, &s_cw, &st_cw),
            past_view,
            view_u8(&w_out, &s_wout, &st_wout),
        ];
        let mut outputs = [mut_f32(&mut y_one, &y_s, &st_y), present_mut];
        use crate::kernels::testutil::PreparedTestKernel;
        (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();

        for bi in 0..b {
            y_steps[(bi * seq_total + step) * n_out..(bi * seq_total + step + 1) * n_out]
                .copy_from_slice(&y_one[bi * n_out..(bi + 1) * n_out]);
        }
    }

    // For `rows == 1` vs `rows == 18` (`B=2, S=9`), `Q4_K`/`Q8_0` accumulation order is
    // identical to within <= 1e-6 (in fact 0 ULP because both use `4x8` 32-wide K reduction!).
    for (idx, (&yc, &ys)) in y_chunk.iter().zip(&y_steps).enumerate() {
        assert!(yc.is_finite(), "ShortConv nonfinite output at {idx}: {yc}");
        assert_eq!(
            yc.to_bits(),
            ys.to_bits(),
            "ShortConv output bit mismatch at {idx}: chunk={yc} step={ys}"
        );
    }
    for (idx, (&sc, &ss)) in state_chunk.iter().zip(&rolling_state).enumerate() {
        assert_eq!(
            sc.to_bits(),
            ss.to_bits(),
            "ShortConv rolling state bit mismatch at {idx}: chunk={sc} step={ss}"
        );
    }
}

#[test]
fn multi_matmul_f16_and_bf16_match_unfused_block_quantized_matmul_bits() {
    use crate::kernels::testutil::{Owned, PreparedTestKernel};

    let k = 256usize;
    let ns = [96usize, 32usize, 32usize];
    let fmt_names: [&[u8]; 3] = [b"gguf:q4_k", b"gguf:q6_k", b"gguf:q8_0"];
    let fmts = [
        BlockFormat::Onnx(Format::Q4K),
        BlockFormat::Q6K,
        BlockFormat::Q8_0,
    ];

    let mut multi_attrs = BTreeMap::new();
    multi_attrs.insert("K".into(), Attribute::Int(k as i64));
    multi_attrs.insert(
        "ns".into(),
        Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
    );
    multi_attrs.insert(
        "formats".into(),
        Attribute::Strings(fmt_names.iter().map(|f| f.to_vec()).collect()),
    );
    multi_attrs.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"float32".to_vec()),
    );
    multi_attrs.insert("block_layout_version".into(), Attribute::Int(1));
    multi_attrs.insert(
        nxrt_optimizer::quantized_matmul::STREAM_DECODED_ROWS.into(),
        Attribute::Int(1),
    );
    let multi_kernel = BlockQuantizedMultiMatMulFactory::default()
        .create(&make_node(OP_MULTI, multi_attrs), &[])
        .unwrap();

    let reg = crate::kernels::build_cpu_registry().unwrap();
    let bqmm_factory = reg
        .lookup("BlockQuantizedMatMul", RUNTIME_DOMAIN, 1)
        .expect("BlockQuantizedMatMul factory registered");
    let standalone_kernels: Vec<_> = (0..3)
        .map(|bi| {
            let mut attrs = BTreeMap::new();
            attrs.insert("K".into(), Attribute::Int(k as i64));
            attrs.insert("N".into(), Attribute::Int(ns[bi] as i64));
            attrs.insert("format".into(), Attribute::String(fmt_names[bi].to_vec()));
            attrs.insert(
                "activation_arithmetic".into(),
                Attribute::String(b"float32".to_vec()),
            );
            attrs.insert("block_layout_version".into(), Attribute::Int(1));
            attrs.insert(
                nxrt_optimizer::quantized_matmul::STREAM_DECODED_ROWS.into(),
                Attribute::Int(1),
            );
            bqmm_factory
                .create(&make_node("BlockQuantizedMatMul", attrs), &[])
                .unwrap()
        })
        .collect();

    let w0 = rand_packed(fmts[0], k, ns[0], 1101);
    let w1 = rand_packed(fmts[1], k, ns[1], 1102);
    let w2 = rand_packed(fmts[2], k, ns[2], 1103);
    let b0_f32 = rand_f32(ns[0], 1104);
    let b2_f32 = rand_f32(ns[2], 1105);

    let s_w0 = [ns[0], k.div_ceil(fmts[0].qk()), fmts[0].block_bytes()];
    let s_w1 = [ns[1], k.div_ceil(fmts[1].qk()), fmts[1].block_bytes()];
    let s_w2 = [ns[2], k.div_ceil(fmts[2].qk()), fmts[2].block_bytes()];
    let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
    let sw0 = st_w(&s_w0);
    let sw1 = st_w(&s_w1);
    let sw2 = st_w(&s_w2);

    for dtype in [DataType::Float16, DataType::BFloat16] {
        let b0 = match dtype {
            DataType::Float16 => Owned::f16(&[ns[0]], &b0_f32),
            DataType::BFloat16 => Owned::bf16(&[ns[0]], &b0_f32),
            _ => unreachable!(),
        };
        let b2 = match dtype {
            DataType::Float16 => Owned::f16(&[ns[2]], &b2_f32),
            DataType::BFloat16 => Owned::bf16(&[ns[2]], &b2_f32),
            _ => unreachable!(),
        };
        for &rows in &[1usize, 2usize, 17usize] {
            let x_f32 = rand_f32(rows * k, 1200 + rows as u64);
            let x = match dtype {
                DataType::Float16 => Owned::f16(&[rows, k], &x_f32),
                DataType::BFloat16 => Owned::bf16(&[rows, k], &x_f32),
                _ => unreachable!(),
            };

            let mut want0 = Owned::zeros(dtype, &[rows, ns[0]]);
            let mut want1 = Owned::zeros(dtype, &[rows, ns[1]]);
            let mut want2 = Owned::zeros(dtype, &[rows, ns[2]]);
            (*standalone_kernels[0])
                .execute_prepared(
                    &[x.view(), view_u8(&w0, &s_w0, &sw0), b0.view()],
                    &mut [want0.view_mut()],
                )
                .unwrap();
            (*standalone_kernels[1])
                .execute_prepared(
                    &[x.view(), view_u8(&w1, &s_w1, &sw1)],
                    &mut [want1.view_mut()],
                )
                .unwrap();
            (*standalone_kernels[2])
                .execute_prepared(
                    &[x.view(), view_u8(&w2, &s_w2, &sw2), b2.view()],
                    &mut [want2.view_mut()],
                )
                .unwrap();

            let mut got0 = Owned::zeros(dtype, &[rows, ns[0]]);
            let mut got1 = Owned::zeros(dtype, &[rows, ns[1]]);
            let mut got2 = Owned::zeros(dtype, &[rows, ns[2]]);
            let inputs = [
                x.view(),
                view_u8(&w0, &s_w0, &sw0),
                b0.view(),
                view_u8(&w1, &s_w1, &sw1),
                TensorView::absent(dtype),
                view_u8(&w2, &s_w2, &sw2),
                b2.view(),
            ];
            let mut outputs = [got0.view_mut(), got1.view_mut(), got2.view_mut()];
            (*multi_kernel)
                .execute_prepared(&inputs, &mut outputs)
                .unwrap();

            for (bi, want) in [&want0, &want1, &want2].into_iter().enumerate() {
                for pair in want.bytes.chunks_exact(2) {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    let finite = match dtype {
                        DataType::Float16 => (bits & 0x7C00) != 0x7C00,
                        DataType::BFloat16 => (bits & 0x7F80) != 0x7F80,
                        _ => unreachable!(),
                    };
                    assert!(
                        finite,
                        "{dtype:?} rows={rows} bank{bi} produced nonfinite reference bits 0x{bits:04x}"
                    );
                }
            }
            assert_eq!(
                got0.bytes, want0.bytes,
                "{dtype:?} rows={rows} bank0 bit mismatch"
            );
            assert_eq!(
                got1.bytes, want1.bytes,
                "{dtype:?} rows={rows} bank1 bit mismatch"
            );
            assert_eq!(
                got2.bytes, want2.bytes,
                "{dtype:?} rows={rows} bank2 bit mismatch"
            );
        }
    }
}
