use super::*;

#[test]
fn swiglu_matches_unfused_five_op_chain_to_zero_ulp() {
    let k = 256usize;
    let n_ff = 144usize;
    let n = 80usize;
    let fmt_g = BlockFormat::Onnx(Format::Q4K);
    let fmt_u = BlockFormat::Onnx(Format::Q4K);
    let fmt_d = BlockFormat::Q6K;

    let mut attrs = BTreeMap::new();
    attrs.insert("K".into(), Attribute::Int(k as i64));
    attrs.insert("N_ff".into(), Attribute::Int(n_ff as i64));
    attrs.insert("N".into(), Attribute::Int(n as i64));
    attrs.insert("has_down".into(), Attribute::Int(1));
    attrs.insert(
        "formats".into(),
        Attribute::Strings(vec![
            b"gguf:q4_k".to_vec(),
            b"gguf:q4_k".to_vec(),
            b"gguf:q6_k".to_vec(),
        ]),
    );
    attrs.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"float32".to_vec()),
    );
    attrs.insert("block_layout_version".into(), Attribute::Int(1));
    let kernel = BlockQuantizedSwiGluFactory::default()
        .create(&make_node(OP_SWIGLU, attrs), &[])
        .unwrap();
    assert_eq!(
        kernel
            .resolve_output_shapes(&[TensorMetadata::new(DataType::Float32, &[2, 3, k], true)])
            .unwrap(),
        Some(vec![vec![2, 3, n]])
    );
    assert!(
        kernel
            .resolve_output_shapes(&[TensorMetadata::new(DataType::Float32, &[k - 1], true)])
            .is_err()
    );
    assert_eq!(kernel.resolve_output_shapes(&[]).unwrap(), None);

    let wg = rand_packed(fmt_g, k, n_ff, 701);
    let wu = rand_packed(fmt_u, k, n_ff, 702);
    let wd = rand_packed(fmt_d, n_ff, n, 703);

    for &rows in &[1usize, 2usize, 17usize, 18usize] {
        let x = rand_f32(rows * k, 800 + rows as u64);
        let gate = ref_project(fmt_g, &wg, &x, rows, k, n_ff, None);
        let up = ref_project(fmt_u, &wu, &x, rows, k, n_ff, None);
        let mut silu = vec![0.0f32; gate.len()];
        silu_f32_slice(&gate, &mut silu);
        let hidden: Vec<f32> = silu.iter().zip(&up).map(|(&s, &u)| s * u).collect();
        let expected = ref_project(fmt_d, &wd, &hidden, rows, n_ff, n, None);

        let x_shape = [rows, k];
        let s_wg = [n_ff, k.div_ceil(fmt_g.qk()), fmt_g.block_bytes()];
        let s_wu = [n_ff, k.div_ceil(fmt_u.qk()), fmt_u.block_bytes()];
        let s_wd = [n, n_ff.div_ceil(fmt_d.qk()), fmt_d.block_bytes()];
        let st_x = [k as i64, 1];
        let st_wg = [(s_wg[1] * s_wg[2]) as i64, s_wg[2] as i64, 1];
        let st_wu = [(s_wu[1] * s_wu[2]) as i64, s_wu[2] as i64, 1];
        let st_wd = [(s_wd[1] * s_wd[2]) as i64, s_wd[2] as i64, 1];

        let inputs = [
            view_f32(&x, &x_shape, &st_x),
            view_u8(&wg, &s_wg, &st_wg),
            view_u8(&wu, &s_wu, &st_wu),
            view_u8(&wd, &s_wd, &st_wd),
        ];
        let mut actual = vec![0.0f32; rows * n];
        let y_shape = [rows, n];
        let st_y = [n as i64, 1];
        let mut outputs = [mut_f32(&mut actual, &y_shape, &st_y)];
        use crate::kernels::testutil::PreparedTestKernel;
        (*kernel).execute_prepared(&inputs, &mut outputs).unwrap();

        for (idx, (&e, &g)) in expected.iter().zip(&actual).enumerate() {
            assert!(
                e.is_finite(),
                "SwiGLU rows={rows} idx={idx}: nonfinite expected {e}"
            );
            assert_eq!(
                e.to_bits(),
                g.to_bits(),
                "SwiGLU rows={rows} idx={idx}: expected {e} got {g}"
            );
        }
    }
}

#[test]
fn integer_strip_tiles_match_row_dots_on_unaligned_features_and_row_tails() {
    let k = 512usize;
    // features 1..14: three q8_k 4-feature tiles plus a one-feature tail.
    let n = 14usize;
    let rows = 7usize;
    for (arithmetic, fmt) in [
        (ActivationArithmetic::Q8K, BlockFormat::Onnx(Format::Q4K)),
        (ActivationArithmetic::Q8K, BlockFormat::Q6K),
        (ActivationArithmetic::Q8_0, BlockFormat::Q8_0),
    ] {
        let dot = IntegerRowDot::new(arithmetic, fmt).unwrap().unwrap();
        let packed = rand_packed_finite(fmt, k, n, 2100);
        let row_bytes = k.div_ceil(fmt.qk()) * fmt.block_bytes();
        let x = rand_f32(rows * k, 2101);
        let (acts, stride) = quantize_rows("test", dot, &x, rows, k).unwrap();
        let mut seen = vec![None; rows * n];
        dot.strip(
            &packed,
            row_bytes,
            &acts,
            stride,
            rows,
            1..n,
            |row, feature, v| {
                assert!(seen[row * n + feature].replace(v).is_none());
            },
        )
        .unwrap();
        for row in 0..rows {
            assert!(seen[row * n].is_none());
            for feature in 1..n {
                let expected = dot
                    .dot(
                        feature,
                        &packed[feature * row_bytes..][..row_bytes],
                        &acts[row * stride..][..stride],
                    )
                    .unwrap();
                assert_eq!(
                    seen[row * n + feature].map(f32::to_bits),
                    Some(expected.to_bits()),
                    "{arithmetic:?} {fmt:?} row={row} feature={feature}"
                );
            }
        }
    }
}

#[test]
fn integer_strip_rows8_matches_original_layout_strip_on_unaligned_groups() {
    let k = 512usize;
    // Two full rows8 groups plus a five-feature original-layout tail.
    let n = 21usize;
    // 7 rows stay on AVX-512 VNNI; on AMX hosts 17 adds a one-row VNNI
    // tail and 73 a partial second 64-row strip.
    let q4k = BlockFormat::Onnx(Format::Q4K);
    for (fmt, seed) in [
        (q4k, 2200),
        (BlockFormat::Q5K, 2300),
        (BlockFormat::Q6K, 2400),
    ] {
        for rows in [7usize, 17, 73] {
            integer_strip_rows8_matches_original_layout_strip(fmt, k, n, rows, seed);
        }
    }
}

/// Constant q8_k Q4_K MultiMatMul banks retain one governed persistent
/// rows8 repack each and stay bit-identical to original-layout tiles;
/// a governed budget one byte short declines with identical bits.
#[test]
fn multi_q8k_constant_q4k_banks_use_governed_rows8_repack_with_identical_bits() {
    use crate::kernels::packed_projection::q8_k_rows8;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    let k = 512usize;
    let ns = [24usize, 13, 40];
    let q4k = BlockFormat::Onnx(Format::Q4K);
    let formats = [q4k, BlockFormat::Q6K, q4k];
    let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, &["q8_k", "q8_k", "q8_k"]);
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
            b"gguf:q4_k".to_vec(),
        ]),
    );
    let node = make_node(OP_MULTI, attrs);
    let weights: Vec<Vec<u8>> = formats
        .iter()
        .zip(ns)
        .enumerate()
        .map(|(b, (&fmt, n))| rand_packed_finite(fmt, k, n, 2300 + b as u64))
        .collect();
    let shapes: Vec<[usize; 3]> = formats
        .iter()
        .zip(ns)
        .map(|(&fmt, n)| [n, k.div_ceil(fmt.qk()), fmt.block_bytes()])
        .collect();
    let strides: Vec<[i64; 3]> = shapes
        .iter()
        .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
        .collect();
    let rows8_total: usize = (0..ns.len())
        .map(|b| q8_k_rows8::bytes(formats[b], k, ns[b]).unwrap())
        .sum();
    assert!(q8_k_rows8::bytes(BlockFormat::Q6K, k, 7).is_none());

    for rows in [1usize, 6] {
        let x = rand_f32(rows * k, 2310 + rows as u64);
        let x_shape = [rows, k];
        let x_strides = [k as i64, 1];
        let mut inputs = vec![test_view(&x, &x_shape, &x_strides)];
        for b in 0..ns.len() {
            inputs.push(test_view(&weights[b], &shapes[b], &strides[b]));
            inputs.push(TensorView::absent(DataType::Float32));
        }
        inputs.pop();
        let constant = vec![true; inputs.len()];
        let run = |kernel: &BlockQuantizedMultiMatMulKernel| -> Vec<Vec<u32>> {
            let mut outs: Vec<Vec<f32>> = ns.iter().map(|&n| vec![f32::NAN; rows * n]).collect();
            let out_shapes: Vec<[usize; 2]> = ns.iter().map(|&n| [rows, n]).collect();
            {
                let mut outputs: Vec<TensorMut> = outs
                    .iter_mut()
                    .zip(&out_shapes)
                    .map(|(out, shape)| test_mut(out, shape))
                    .collect();
                kernel.execute_impl(&inputs, &mut outputs, None).unwrap();
            }
            outs.iter()
                .map(|o| o.iter().map(|v| v.to_bits()).collect())
                .collect()
        };

        // Non-constant weights never build a repack.
        let streamed_kernel = BlockQuantizedMultiMatMulFactory::default()
            .build(&node)
            .unwrap();
        let streamed = run(&streamed_kernel);
        for (b, bits) in streamed.iter().enumerate() {
            let reference = ref_project_arithmetic(
                ActivationArithmetic::Q8K,
                formats[b],
                &weights[b],
                &x,
                rows,
                k,
                ns[b],
                None,
            );
            let reference: Vec<u32> = reference.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, &reference, "bank {b} rows={rows}");
        }
        for b in 0..ns.len() {
            assert_eq!(streamed_kernel.rows8[b].as_ref().unwrap().stats(), (0, 0));
        }

        // Exact governed budget: build once per eligible bank, then reuse.
        let exact = MemoryLedger::new(LeaseLedger::new(0, rows8_total as u64, 0));
        {
            let memory = crate::DerivedWeightMemory::governed(&exact, HolderId::new(21)).unwrap();
            let mut kernel = BlockQuantizedMultiMatMulFactory::new(memory)
                .build(&node)
                .unwrap();
            kernel.set_constant_inputs(&constant);
            assert_eq!(run(&kernel), streamed, "rows={rows}");
            assert_eq!(run(&kernel), streamed, "rows={rows}");
            for b in 0..ns.len() {
                let bank = kernel.rows8[b].as_ref().unwrap();
                assert_eq!(
                    bank.stats(),
                    (1, q8_k_rows8::bytes(formats[b], k, ns[b]).unwrap())
                );
                assert_eq!(bank.activity(), (1, 1));
            }
            assert_eq!(exact.used(Tier::Host), rows8_total as u64);
        }
        assert_eq!(exact.used(Tier::Host), 0);

        // One byte short: the final eligible bank declines before
        // building; it falls back to original-layout tiles, same bits.
        let short = MemoryLedger::new(LeaseLedger::new(0, rows8_total as u64 - 1, 0));
        let memory = crate::DerivedWeightMemory::governed(&short, HolderId::new(22)).unwrap();
        let mut kernel = BlockQuantizedMultiMatMulFactory::new(memory)
            .build(&node)
            .unwrap();
        kernel.set_constant_inputs(&constant);
        assert_eq!(run(&kernel), streamed, "rows={rows}");
        assert!(short.used(Tier::Host) < rows8_total as u64);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn swiglu_lends_only_direct_output_staging_to_wide_banks() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let format = BlockFormat::Onnx(Format::Q4_0);
    let bytes = format.block_bytes();
    // Isolate gate/up and down. Include a partial column and row tile.
    for (k, ff) in [(1056usize, 64usize), (64, 1056)] {
        let n = 257;
        let mut attrs = integer_node_attrs(ActivationArithmetic::Float32, &["float32"; 3]);
        attrs.insert("K".into(), Attribute::Int(k as i64));
        attrs.insert("N_ff".into(), Attribute::Int(ff as i64));
        attrs.insert("N".into(), Attribute::Int(n as i64));
        attrs.insert(
            "formats".into(),
            Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 3]),
        );
        let kernel = BlockQuantizedSwiGluFactory::default()
            .build(&make_node(OP_SWIGLU, attrs))
            .unwrap();
        let gate = rand_packed(format, k, ff, 72);
        let up = rand_packed(format, k, ff, 73);
        let down = rand_packed(format, ff, n, 74);
        let shape = |k: usize, n| [n, k.div_ceil(format.qk()), bytes];
        let stride = |s: [usize; 3]| [(s[1] * bytes) as i64, bytes as i64, 1];
        let gs = shape(k, ff);
        let ds = shape(ff, n);
        let gstr = stride(gs);
        let dstr = stride(ds);
        pool.install(|| {
            for rows in [16, 17, 33] {
                let x = rand_f32(rows * k, 75);
                let xs = [rows, k];
                let xstr = [k as i64, 1];
                let inputs = [
                    test_view(&x, &xs, &xstr),
                    test_view(&gate, &gs, &gstr),
                    test_view(&up, &gs, &gstr),
                    test_view(&down, &ds, &dstr),
                ];
                let run = |workspace, pad: usize| {
                    let mut y = vec![42.; rows * (n + pad)];
                    kernel
                        .execute_impl(
                            &inputs,
                            &mut [mut_f32(&mut y, &[rows, n], &[(n + pad) as i64, 1])],
                            workspace,
                        )
                        .unwrap();
                    y.chunks_exact(n + pad)
                        .flat_map(|row| {
                            assert!(row[n..].iter().all(|&v| v == 42.));
                            row[..n].iter().map(|v| v.to_bits())
                        })
                        .collect::<Vec<_>>()
                };
                let len = kernel.workspace_for_rows(rows).unwrap().bytes();
                let mut backing = vec![f32::NAN; len.div_ceil(4) + 1];
                let ws =
                    WorkspaceView::new(nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()), len);
                let expected = run(None, 0);
                assert_eq!(expected, run(Some(ws), 0));
                let staging = &backing[rows * ff..];
                let width = 4 * k.max(ff);
                let borrowed = (rows * n / width).min(2) * width;
                assert!(staging[..borrowed].iter().all(|v| v.is_finite()));
                assert!(staging[borrowed..].iter().all(|v| v.is_nan()));
                if borrowed == 2 * width {
                    assert!(staging[..borrowed].iter().any(|&v| v != 0.));
                }
                assert_eq!(expected, run(Some(ws), 1));
                assert!(backing.last().unwrap().is_nan());
            }
        });
    }
}
