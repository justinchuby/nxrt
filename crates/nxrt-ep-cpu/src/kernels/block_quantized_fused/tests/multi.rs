use super::*;

#[test]
fn canonical_arithmetic_admission_rejects_integer_modes_fail_closed() {
    let mut attrs = BTreeMap::new();
    attrs.insert("K".into(), Attribute::Int(256));
    attrs.insert("ns".into(), Attribute::Ints(vec![64, 64]));
    attrs.insert(
        "formats".into(),
        Attribute::Strings(vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]),
    );
    attrs.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"q8_0".to_vec()),
    );
    attrs.insert("block_layout_version".into(), Attribute::Int(2));
    let q8_node = make_node(OP_MULTI, attrs);
    let reason = BlockQuantizedMultiMatMulFactory::default()
        .unsupported_reason(&q8_node, 21, &[], &[])
        .expect("q8_0 activations do not implement the Q4_K bank");
    assert!(
        reason.contains("bank 0") && reason.contains("q8_0"),
        "unexpected reason: {reason}"
    );
    assert!(
        BlockQuantizedMultiMatMulFactory::default()
            .create(&q8_node, &[])
            .is_err()
    );

    // Composite per-bank `bank_arithmetics` pairing `q8_0` with K-quant weights fails closed.
    let mut comp_attrs = BTreeMap::new();
    comp_attrs.insert("K".into(), Attribute::Int(256));
    comp_attrs.insert("N_ff".into(), Attribute::Int(128));
    comp_attrs.insert("N".into(), Attribute::Int(64));
    comp_attrs.insert("has_down".into(), Attribute::Int(1));
    comp_attrs.insert(
        "formats".into(),
        Attribute::Strings(vec![
            b"gguf:q4_k".to_vec(),
            b"gguf:q4_k".to_vec(),
            b"gguf:q6_k".to_vec(),
        ]),
    );
    comp_attrs.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"float32".to_vec()),
    );
    comp_attrs.insert("block_layout_version".into(), Attribute::Int(1));
    comp_attrs.insert(
        BANK_ARITHMETICS_ATTR.into(),
        Attribute::Strings(vec![b"q8_k".to_vec(), b"q8_0".to_vec(), b"q8_k".to_vec()]),
    );
    let comp_node = make_node(OP_SWIGLU, comp_attrs);
    let comp_reason = BlockQuantizedSwiGluFactory::default()
        .unsupported_reason(&comp_node, 21, &[], &[])
        .expect("q8_0 on a Q4_K up bank must fail closed");
    assert!(
        comp_reason.contains("bank 1") && comp_reason.contains("q8_0"),
        "unexpected reason: {comp_reason}"
    );
}

#[test]
fn multi_matmul_matches_standalone_banks_to_zero_ulp() {
    let k = 256usize;
    let ns = [96usize, 32usize, 32usize, 96usize];
    let fmts = [
        BlockFormat::Onnx(Format::Q4K),
        BlockFormat::Q6K,
        BlockFormat::Q8_0,
        BlockFormat::Onnx(Format::Q4K),
    ];
    let mut attrs = BTreeMap::new();
    attrs.insert("K".into(), Attribute::Int(k as i64));
    attrs.insert(
        "ns".into(),
        Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
    );
    attrs.insert(
        "formats".into(),
        Attribute::Strings(vec![
            b"gguf:q4_k".to_vec(),
            b"gguf:q6_k".to_vec(),
            b"gguf:q8_0".to_vec(),
            b"gguf:q4_k".to_vec(),
        ]),
    );
    attrs.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"float32".to_vec()),
    );
    attrs.insert("block_layout_version".into(), Attribute::Int(1));
    let kernel = BlockQuantizedMultiMatMulFactory::default()
        .create(&make_node(OP_MULTI, attrs), &[])
        .unwrap();
    assert_eq!(
        kernel
            .resolve_output_shapes(&[TensorMetadata::new(DataType::Float32, &[2, 3, k], true)])
            .unwrap(),
        Some(ns.iter().map(|&width| vec![2, 3, width]).collect())
    );
    assert!(
        kernel
            .resolve_output_shapes(&[TensorMetadata::new(DataType::Float32, &[k - 1], true)])
            .is_err()
    );
    assert_eq!(kernel.resolve_output_shapes(&[]).unwrap(), None);

    let w0 = rand_packed(fmts[0], k, ns[0], 11);
    let w1 = rand_packed(fmts[1], k, ns[1], 22);
    let w2 = rand_packed(fmts[2], k, ns[2], 33);
    let w3 = rand_packed(fmts[3], k, ns[3], 44);
    let b0 = rand_f32(ns[0], 55);
    let b2 = rand_f32(ns[2], 66);

    for &rows in &[1usize, 2usize, 17usize] {
        let x = rand_f32(rows * k, 100 + rows as u64);
        let exp0 = ref_standalone_float32_bank(fmts[0], &w0, &x, rows, k, ns[0], Some(&b0));
        let exp1 = ref_standalone_float32_bank(fmts[1], &w1, &x, rows, k, ns[1], None);
        let exp2 = ref_standalone_float32_bank(fmts[2], &w2, &x, rows, k, ns[2], Some(&b2));
        let exp3 = ref_standalone_float32_bank(fmts[3], &w3, &x, rows, k, ns[3], None);

        let x_shape = [rows, k];
        let s_w0 = [ns[0], k.div_ceil(fmts[0].qk()), fmts[0].block_bytes()];
        let s_w1 = [ns[1], k.div_ceil(fmts[1].qk()), fmts[1].block_bytes()];
        let s_w2 = [ns[2], k.div_ceil(fmts[2].qk()), fmts[2].block_bytes()];
        let s_w3 = [ns[3], k.div_ceil(fmts[3].qk()), fmts[3].block_bytes()];
        let s_b0 = [ns[0]];
        let s_b2 = [ns[2]];
        let strides_x = [k as i64, 1];
        let strides_b = [1i64];
        let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
        let sw0 = st_w(&s_w0);
        let sw1 = st_w(&s_w1);
        let sw2 = st_w(&s_w2);
        let sw3 = st_w(&s_w3);

        let inputs = [
            view_f32(&x, &x_shape, &strides_x),
            view_u8(&w0, &s_w0, &sw0),
            view_f32(&b0, &s_b0, &strides_b),
            view_u8(&w1, &s_w1, &sw1),
            TensorView::absent(DataType::Float32),
            view_u8(&w2, &s_w2, &sw2),
            view_f32(&b2, &s_b2, &strides_b),
            view_u8(&w3, &s_w3, &sw3),
        ];

        let mut out0 = vec![0.0f32; rows * ns[0]];
        let mut out1 = vec![0.0f32; rows * ns[1]];
        let mut out2 = vec![0.0f32; rows * ns[2]];
        let mut out3 = vec![0.0f32; rows * ns[3]];
        let y0_s = [rows, ns[0]];
        let y1_s = [rows, ns[1]];
        let y2_s = [rows, ns[2]];
        let y3_s = [rows, ns[3]];
        let st_y0 = [ns[0] as i64, 1];
        let st_y1 = [ns[1] as i64, 1];
        let st_y2 = [ns[2] as i64, 1];
        let st_y3 = [ns[3] as i64, 1];
        let mut outputs = [
            mut_f32(&mut out0, &y0_s, &st_y0),
            mut_f32(&mut out1, &y1_s, &st_y1),
            mut_f32(&mut out2, &y2_s, &st_y2),
            mut_f32(&mut out3, &y3_s, &st_y3),
        ];
        use crate::kernels::testutil::PreparedTestKernel;
        (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();

        for (exp, got) in [
            (&exp0, &out0),
            (&exp1, &out1),
            (&exp2, &out2),
            (&exp3, &out3),
        ] {
            for (&e, &g) in exp.iter().zip(got.iter()) {
                assert!(e.is_finite(), "rows={rows}: nonfinite reference value {e}");
                assert_eq!(e.to_bits(), g.to_bits(), "rows={rows}: 0-ULP mismatch");
            }
        }
    }
}

#[test]
fn multi_matmul_integer_banks_match_standalone_projections_and_fail_closed() {
    let k = 512usize;
    let ns = [48usize, 32, 40, 24];
    let fmts = [
        BlockFormat::Onnx(Format::Q4K),
        BlockFormat::Q6K,
        BlockFormat::Q8_0,
        BlockFormat::Onnx(Format::Q4K),
    ];
    let arithmetics = [
        ActivationArithmetic::Q8K,
        ActivationArithmetic::Q8K,
        ActivationArithmetic::Q8_0,
        ActivationArithmetic::Float32,
    ];
    let attrs = |bank: &[&str]| {
        let mut attrs = BTreeMap::new();
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert(
            "ns".into(),
            Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
        );
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![
                b"gguf:q4_k".to_vec(),
                b"gguf:q6_k".to_vec(),
                b"gguf:q8_0".to_vec(),
                b"gguf:q4_k".to_vec(),
            ]),
        );
        attrs.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"float32".to_vec()),
        );
        attrs.insert("block_layout_version".into(), Attribute::Int(1));
        attrs.insert(
            BANK_ARITHMETICS_ATTR.into(),
            Attribute::Strings(bank.iter().map(|m| m.as_bytes().to_vec()).collect()),
        );
        make_node(OP_MULTI, attrs)
    };
    // A q8_k bank on Q8_0 weights is not an implemented pairing.
    let refused = attrs(&["q8_k", "q8_k", "q8_k", "float32"]);
    let reason = BlockQuantizedMultiMatMulFactory::default()
        .unsupported_reason(&refused, 21, &[], &[])
        .expect("q8_k on Q8_0 weights must fail closed");
    assert!(
        reason.contains("bank 2") && reason.contains("q8_k"),
        "{reason}"
    );
    assert!(
        BlockQuantizedMultiMatMulFactory::default()
            .create(&refused, &[])
            .is_err()
    );

    let node = attrs(&["q8_k", "q8_k", "q8_0", "float32"]);
    assert_eq!(
        BlockQuantizedMultiMatMulFactory::default().unsupported_reason(&node, 21, &[], &[]),
        None
    );
    let kernel = BlockQuantizedMultiMatMulFactory::default()
        .create(&node, &[])
        .unwrap();
    let weights: Vec<Vec<u8>> = fmts
        .iter()
        .zip(&ns)
        .enumerate()
        .map(|(b, (&fmt, &n))| {
            let mut packed = rand_packed(fmt, k, n, 900 + b as u64);
            if fmt == BlockFormat::Q6K {
                // Q6_K keeps its f16 super-block scale in the last two bytes.
                for block in packed.chunks_exact_mut(fmt.block_bytes()) {
                    let tail = block.len() - 2;
                    block[tail..].copy_from_slice(&0x2c00u16.to_le_bytes());
                }
            }
            packed
        })
        .collect();
    let bias0 = rand_f32(ns[0], 77);
    let bias2 = rand_f32(ns[2], 78);
    let biases = [Some(&bias0[..]), None, Some(&bias2[..]), None];

    for &rows in &[1usize, 3, 17] {
        let x = rand_f32(rows * k, 1000 + rows as u64);
        let shapes: Vec<[usize; 3]> = fmts
            .iter()
            .zip(&ns)
            .map(|(&fmt, &n)| [n, k.div_ceil(fmt.qk()), fmt.block_bytes()])
            .collect();
        let strides: Vec<[i64; 3]> = shapes
            .iter()
            .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
            .collect();
        let x_shape = [rows, k];
        let x_strides = [k as i64, 1];
        let bias_shapes = [[ns[0]], [ns[2]]];
        let bias_strides = [1i64];
        let mut inputs = vec![test_view(&x, &x_shape, &x_strides)];
        for b in 0..ns.len() {
            inputs.push(test_view(&weights[b], &shapes[b], &strides[b]));
            inputs.push(match b {
                0 => test_view(&bias0, &bias_shapes[0], &bias_strides),
                2 => test_view(&bias2, &bias_shapes[1], &bias_strides),
                _ => TensorView::absent(DataType::Float32),
            });
        }
        inputs.pop();
        let mut outs: Vec<Vec<f32>> = ns.iter().map(|&n| vec![f32::NAN; rows * n]).collect();
        let out_shapes: Vec<[usize; 2]> = ns.iter().map(|&n| [rows, n]).collect();
        {
            let mut outputs: Vec<TensorMut> = outs
                .iter_mut()
                .zip(&out_shapes)
                .map(|(out, shape)| test_mut(out, shape))
                .collect();
            kernel.execute(&inputs, &mut outputs).unwrap();
        }
        for b in 0..ns.len() {
            let expected = ref_project_arithmetic(
                arithmetics[b],
                fmts[b],
                &weights[b],
                &x,
                rows,
                k,
                ns[b],
                biases[b],
            );
            for (idx, (e, g)) in expected.iter().zip(&outs[b]).enumerate() {
                assert_eq!(
                    e.to_bits(),
                    g.to_bits(),
                    "rows={rows} bank={b} ({}) idx={idx}: expected {e} got {g}",
                    arithmetics[b].name()
                );
            }
        }
    }
}
