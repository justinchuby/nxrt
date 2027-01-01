use super::*;

#[cfg(target_arch = "aarch64")]
#[test]
fn wide_projection_borrows_only_unused_staging() {
    // Two shards need 8*K floats. The second output has a padded stride
    // and keeps its staging even when the direct bank lends its space.
    let k = 1025usize;
    let mut attrs = integer_node_attrs(ActivationArithmetic::Float32, &["float32"; 2]);
    attrs.insert("K".into(), Attribute::Int(k as i64));
    attrs.insert("ns".into(), Attribute::Ints(vec![128, 7]));
    attrs.insert(
        "formats".into(),
        Attribute::Strings(vec![b"gguf:q4_0".to_vec(); 2]),
    );
    let kernel = BlockQuantizedMultiMatMulFactory::default()
        .build(&make_node(OP_MULTI, attrs))
        .unwrap();
    let format = BlockFormat::Onnx(Format::Q4_0);
    let a = rand_packed(format, k, 128, 97);
    let b = rand_packed(format, k, 7, 98);
    let bias = rand_f32(128, 99);
    let blocks = k.div_ceil(format.qk());
    let bytes = format.block_bytes();
    let strides = [(blocks * bytes) as i64, bytes as i64, 1];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        for rows in [32, 64, 65] {
            let x = rand_f32(rows * k, 123);
            let shape = [rows, k];
            let x_strides = [k as i64, 1];
            let a_shape = [128, blocks, bytes];
            let b_shape = [7, blocks, bytes];
            let inputs = [
                test_view(&x, &shape, &x_strides),
                test_view(&a, &a_shape, &strides),
                test_view(&bias, &[128], &[1]),
                test_view(&b, &b_shape, &strides),
            ];
            let run = |workspace| {
                let mut direct = vec![f32::NAN; rows * 128];
                let mut padded = vec![42.0; rows * 8];
                kernel
                    .execute_impl(
                        &inputs,
                        &mut [
                            mut_f32(&mut direct, &[rows, 128], &[128, 1]),
                            mut_f32(&mut padded, &[rows, 7], &[8, 1]),
                        ],
                        workspace,
                    )
                    .unwrap();
                assert!(padded.chunks_exact(8).all(|r| r[7] == 42.));
                direct
                    .into_iter()
                    .chain(padded)
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            let bytes = kernel.workspace_for_rows(rows).unwrap().bytes();
            let mut backing = vec![f32::NAN; bytes.div_ceil(4)];
            let ws = WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                bytes,
            );
            assert_eq!(run(None), run(Some(ws)));
            let spare = &backing[rows * 7..];
            let borrowed = (rows * 128 / (4 * k)).min(2) * 4 * k;
            assert!(spare[..borrowed].iter().all(|v| v.is_finite()));
            assert!(spare[borrowed..].iter().all(|v| v.is_nan()));
            if borrowed == 8 * k {
                // A decoded tile must have replaced the zero initialization.
                assert!(spare[..borrowed].iter().any(|&v| v != 0.0));
            }
        }
    });
}

/// Quantized activations live in the declared workspace region: a bound
/// exact-size workspace gives the same bits as the owned fallback, and a
/// present one-byte-short workspace is refused.
#[test]
fn multi_integer_quantized_activations_use_declared_workspace() {
    let k = 512usize;
    let ns = [32usize, 32];
    let rows = 5usize;
    let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, &["q8_k", "q8_0"]);
    attrs.insert("K".into(), Attribute::Int(k as i64));
    attrs.insert(
        "ns".into(),
        Attribute::Ints(ns.iter().map(|&n| n as i64).collect()),
    );
    attrs.insert(
        "formats".into(),
        Attribute::Strings(vec![b"gguf:q4_k".to_vec(), b"gguf:q8_0".to_vec()]),
    );
    let node = make_node(OP_MULTI, attrs);
    let kernel = BlockQuantizedMultiMatMulFactory::default()
        .build(&node)
        .unwrap();
    let declared = quantized_bytes(OP_MULTI, &kernel.integer, rows, k).unwrap();
    let q8k = kernel.integer[0].unwrap();
    let q80 = kernel.integer[1].unwrap();
    assert_eq!(
        declared,
        quantized_geometry("test", q8k, rows, k).unwrap().1
            + quantized_geometry("test", q80, rows, k).unwrap().1
    );
    let layout = kernel.workspace_for_rows(rows).unwrap();
    assert!(layout.bytes() >= rows * (ns[0] + ns[1]) * 4 + declared);

    let formats = [BlockFormat::Onnx(Format::Q4K), BlockFormat::Q8_0];
    let weights: Vec<Vec<u8>> = (0..2)
        .map(|b| rand_packed_finite(formats[b], k, ns[b], 2400 + b as u64))
        .collect();
    let shapes: Vec<[usize; 3]> = (0..2)
        .map(|b| [ns[b], k.div_ceil(formats[b].qk()), formats[b].block_bytes()])
        .collect();
    let strides: Vec<[i64; 3]> = shapes
        .iter()
        .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
        .collect();
    let x = rand_f32(rows * k, 2410);
    let x_shape = [rows, k];
    let x_strides = [k as i64, 1];
    let inputs = [
        test_view(&x, &x_shape, &x_strides),
        test_view(&weights[0], &shapes[0], &strides[0]),
        TensorView::absent(DataType::Float32),
        test_view(&weights[1], &shapes[1], &strides[1]),
    ];
    let out_shape = [rows, 32usize];
    let run = |workspace: Option<WorkspaceView>| -> Result<Vec<u32>> {
        let mut a = vec![f32::NAN; rows * ns[0]];
        let mut b = vec![f32::NAN; rows * ns[1]];
        {
            let mut outputs = [test_mut(&mut a, &out_shape), test_mut(&mut b, &out_shape)];
            kernel.execute_impl(&inputs, &mut outputs, workspace)?;
        }
        Ok(a.iter().chain(&b).map(|v| v.to_bits()).collect())
    };
    let owned = run(None).unwrap();
    assert_exact_workspace_and_short_refusal("multi", layout.bytes(), &owned, |view| {
        run(Some(view))
    });
    assert!(owned.iter().all(|&v| f32::from_bits(v).is_finite()));
}

/// Real import route: `DequantizePacked -> Transpose -> MatMul` with
/// per-projection source arithmetic declarations, lowered by the CPU
/// compute pipeline. The selected MultiMatMul must keep each source
/// projection's arithmetic as its bank arithmetic and execute the integer
/// arms bit-identically to standalone projections; an unimplemented
/// declaration stays a standalone projection.
#[test]
fn cpu_pipeline_fuses_declared_integer_projections_with_per_bank_arithmetic() {
    use nxrt_ir::graph_rewrite::PassContext;
    use nxrt_ir::{Graph, NodeId, TensorData, WeightRef, static_shape};

    let k = 512usize;
    let rows = 3usize;
    let banks = [
        (
            "gguf:q4_k",
            BlockFormat::Onnx(Format::Q4K),
            48usize,
            ActivationArithmetic::Q8K,
        ),
        ("gguf:q6_k", BlockFormat::Q6K, 32, ActivationArithmetic::Q8K),
        (
            "gguf:q8_0",
            BlockFormat::Q8_0,
            40,
            ActivationArithmetic::Q8_0,
        ),
        (
            "gguf:q4_k",
            BlockFormat::Onnx(Format::Q4K),
            24,
            ActivationArithmetic::Float32,
        ),
    ];
    // q8_0 does not implement Q4_K: never fused, left for the factory to refuse.
    let refused = (
        "gguf:q4_k",
        BlockFormat::Onnx(Format::Q4K),
        16usize,
        ActivationArithmetic::Q8_0,
    );

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([rows, k]));
    graph.add_input(x);
    let mut projections = Vec::new();
    for (idx, &(format, fmt, n, arithmetic)) in banks.iter().chain([&refused]).enumerate() {
        let packed = rand_packed_finite(fmt, k, n, 4100 + idx as u64);
        let weight = graph.create_named_value(
            format!("w{idx}"),
            DataType::Uint8,
            static_shape([packed.len()]),
        );
        graph.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint8, vec![packed.len()], packed.clone()).into(),
            ),
        );
        let decoded = graph.create_value(DataType::Float32, static_shape([n, k]));
        let rhs = graph.create_value(DataType::Float32, static_shape([k, n]));
        let y = graph.create_named_value(
            format!("y{idx}"),
            DataType::Float32,
            static_shape([rows, n]),
        );
        graph.add_output(y);
        let mut dq = Node::new(
            NodeId(0),
            "DequantizePacked",
            vec![Some(weight)],
            vec![decoded],
        );
        dq.attributes.insert(
            "format".into(),
            Attribute::String(format.as_bytes().to_vec()),
        );
        dq.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        dq.attributes.insert(
            "activation_arithmetic".into(),
            Attribute::String(arithmetic.name().as_bytes().to_vec()),
        );
        if arithmetic != ActivationArithmetic::Float32 {
            dq.attributes.insert(
                "block_layout_version".into(),
                Attribute::Int(arithmetic.layout_version()),
            );
        }
        graph.insert_node(dq);
        let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(decoded)], vec![rhs]);
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        graph.insert_node(transpose);
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(rhs)],
            vec![y],
        ));
        projections.push((y, fmt, n, arithmetic, packed));
    }

    let ctx = PassContext::new();
    for pass in crate::optimizer::cpu_compute_optimization_passes(true) {
        pass.run(&mut graph, &ctx)
            .unwrap_or_else(|e| panic!("{} failed: {e}", pass.name()));
    }

    let multi: Vec<&Node> = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == OP_MULTI)
        .collect();
    assert_eq!(multi.len(), 1, "expected one fused MultiMatMul");
    let multi = multi[0];
    let standalone: Vec<&Node> = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "BlockQuantizedMatMul")
        .collect();
    assert_eq!(standalone.len(), 1);
    assert_eq!(standalone[0].outputs(), vec![Some(projections[4].0)]);
    assert_eq!(
        ActivationArithmetic::from_node(standalone[0]).unwrap(),
        ActivationArithmetic::Q8_0
    );

    let bank_of: Vec<usize> = multi
        .outputs()
        .iter()
        .map(|y| projections.iter().position(|p| Some(p.0) == *y).unwrap())
        .collect();
    let mut sorted = bank_of.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, [0, 1, 2, 3]);
    let Some(Attribute::Strings(declared)) = multi.attr(BANK_ARITHMETICS_ATTR) else {
        panic!("mixed banks must carry explicit {BANK_ARITHMETICS_ATTR}");
    };
    let declared: Vec<&str> = declared
        .iter()
        .map(|b| std::str::from_utf8(b).unwrap())
        .collect();
    let expected: Vec<&str> = bank_of.iter().map(|&p| projections[p].3.name()).collect();
    assert_eq!(declared, expected);
    assert_eq!(
        ActivationArithmetic::from_node(multi).unwrap(),
        ActivationArithmetic::Float32
    );
    assert!(multi.attr("_nxrt_stream_decoded_rows").is_none());

    let factory = BlockQuantizedMultiMatMulFactory::default();
    assert_eq!(factory.unsupported_reason(multi, 21, &[], &[]), None);
    let kernel = factory.create(multi, &[]).unwrap();
    let x_values = rand_f32(rows * k, 4200);
    let x_shape = [rows, k];
    let x_strides = [k as i64, 1];
    let shapes: Vec<[usize; 3]> = bank_of
        .iter()
        .map(|&p| {
            let fmt = projections[p].1;
            [projections[p].2, k.div_ceil(fmt.qk()), fmt.block_bytes()]
        })
        .collect();
    let strides: Vec<[i64; 3]> = shapes
        .iter()
        .map(|s| [(s[1] * s[2]) as i64, s[2] as i64, 1])
        .collect();
    let mut inputs = vec![test_view(&x_values, &x_shape, &x_strides)];
    for (b, &p) in bank_of.iter().enumerate() {
        inputs.push(test_view(&projections[p].4, &shapes[b], &strides[b]));
        inputs.push(TensorView::absent(DataType::Float32));
    }
    inputs.pop();
    let mut outs: Vec<Vec<f32>> = bank_of
        .iter()
        .map(|&p| vec![f32::NAN; rows * projections[p].2])
        .collect();
    let out_shapes: Vec<[usize; 2]> = bank_of.iter().map(|&p| [rows, projections[p].2]).collect();
    {
        let mut outputs: Vec<TensorMut> = outs
            .iter_mut()
            .zip(&out_shapes)
            .map(|(out, shape)| test_mut(out, shape))
            .collect();
        kernel.execute(&inputs, &mut outputs).unwrap();
    }
    for (b, &p) in bank_of.iter().enumerate() {
        let (_, fmt, n, arithmetic, ref packed) = projections[p];
        let reference =
            ref_project_arithmetic(arithmetic, fmt, packed, &x_values, rows, k, n, None);
        for (idx, (e, g)) in reference.iter().zip(&outs[b]).enumerate() {
            assert_eq!(
                e.to_bits(),
                g.to_bits(),
                "bank {b} ({}) idx={idx}: expected {e} got {g}",
                arithmetic.name()
            );
        }
    }
}

#[test]
fn swiglu_integer_banks_match_standalone_chain_with_float32_precedence() {
    use crate::kernels::packed_projection::q8_k_rows8;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};

    let k = 512usize;
    let n_ff = 256usize;
    let n = 48usize;
    let fmt_g = BlockFormat::Onnx(Format::Q4K);
    let fmt_u = BlockFormat::Onnx(Format::Q4K);
    let fmt_d = BlockFormat::Q6K;
    // Node default q8_k with an explicit float32 `up` bank override.
    let mut attrs = integer_node_attrs(ActivationArithmetic::Q8K, &["q8_k", "float32", "q8_k"]);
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
    let node = make_node(OP_SWIGLU, attrs);
    assert_eq!(
        BlockQuantizedSwiGluFactory::default().unsupported_reason(&node, 21, &[], &[]),
        None
    );
    let kernel = BlockQuantizedSwiGluFactory::default().build(&node).unwrap();
    // Constant weights: the q8_k Q4_K gate bank uses its persistent rows8
    // repack (float32 up and Q6_K down stay on their own paths).
    let repack_bytes = q8_k_rows8::bytes(fmt_g, k, n_ff).unwrap() as u64;
    let books = MemoryLedger::new(LeaseLedger::new(0, repack_bytes, 0));
    let memory = crate::DerivedWeightMemory::governed(&books, HolderId::new(43)).unwrap();
    let factory = BlockQuantizedSwiGluFactory { memory };
    let mut state = None;

    let wg = rand_packed_finite(fmt_g, k, n_ff, 1701);
    let wu = rand_packed_finite(fmt_u, k, n_ff, 1702);
    let wd = rand_packed_finite(fmt_d, n_ff, n, 1703);
    let b_gate = rand_f32(n_ff, 1704);
    let b_down = rand_f32(n, 1705);

    for &rows in &[1usize, 3, 17] {
        let mut rows8_kernel = factory.create(&node, &[vec![rows, k]]).unwrap();
        if let Some(previous) = state.take() {
            assert!(
                rows8_kernel
                    .adopt_shareable_constant_state(previous)
                    .unwrap()
            );
        }
        rows8_kernel.set_constant_inputs(&[false, true, true, true, true, false, true]);
        let x = rand_f32(rows * k, 1800 + rows as u64);
        let gate = ref_project_arithmetic(
            ActivationArithmetic::Q8K,
            fmt_g,
            &wg,
            &x,
            rows,
            k,
            n_ff,
            Some(&b_gate),
        );
        let up = ref_project(fmt_u, &wu, &x, rows, k, n_ff, None);
        let mut silu = vec![0.0f32; gate.len()];
        silu_f32_slice(&gate, &mut silu);
        let hidden: Vec<f32> = silu.iter().zip(&up).map(|(&s, &u)| s * u).collect();
        // The down bank quantizes the freshly produced hidden intermediate.
        let expected = ref_project_arithmetic(
            ActivationArithmetic::Q8K,
            fmt_d,
            &wd,
            &hidden,
            rows,
            n_ff,
            n,
            Some(&b_down),
        );

        let x_shape = [rows, k];
        let s_wg = [n_ff, k.div_ceil(fmt_g.qk()), fmt_g.block_bytes()];
        let s_wu = [n_ff, k.div_ceil(fmt_u.qk()), fmt_u.block_bytes()];
        let s_wd = [n, n_ff.div_ceil(fmt_d.qk()), fmt_d.block_bytes()];
        let st_x = [k as i64, 1];
        let st_w = |s: &[usize; 3]| [(s[1] * s[2]) as i64, s[2] as i64, 1i64];
        let (st_wg, st_wu, st_wd) = (st_w(&s_wg), st_w(&s_wu), st_w(&s_wd));
        let s_bg = [n_ff];
        let s_bd = [n];
        let st_b = [1i64];
        let inputs = [
            test_view(&x, &x_shape, &st_x),
            test_view(&wg, &s_wg, &st_wg),
            test_view(&wu, &s_wu, &st_wu),
            test_view(&wd, &s_wd, &st_wd),
            test_view(&b_gate, &s_bg, &st_b),
            TensorView::absent(DataType::Float32),
            test_view(&b_down, &s_bd, &st_b),
        ];
        let mut actual = vec![0.0f32; rows * n];
        let y_shape = [rows, n];
        let mut outputs = [test_mut(&mut actual, &y_shape)];
        kernel.execute(&inputs, &mut outputs).unwrap();
        for (idx, (&e, &g)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(
                e.to_bits(),
                g.to_bits(),
                "integer SwiGLU rows={rows} idx={idx}: expected {e} got {g}"
            );
        }
        let mut repacked = vec![f32::NAN; rows * n];
        let mut outputs = [test_mut(&mut repacked, &y_shape)];
        rows8_kernel.execute(&inputs, &mut outputs).unwrap();
        assert_eq!(
            repacked.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "rows8 SwiGLU rows={rows}"
        );
        state = Some(
            rows8_kernel
                .shareable_constant_state()
                .expect("integer repacks must survive retirement of a shape variant"),
        );
        let banks = state
            .as_ref()
            .unwrap()
            .downcast_ref::<Vec<Option<Rows8Bank>>>()
            .unwrap();
        assert_eq!(banks[0].as_ref().unwrap().activity().1, 1);
        assert_eq!(books.used(Tier::Host), repack_bytes);
        // Exact bound workspace: hidden + sequentially reused quantized region.
        let owned: Vec<u32> = actual.iter().map(|v| v.to_bits()).collect();
        let layout = kernel.workspace_for_rows(rows).unwrap();
        assert_exact_workspace_and_short_refusal(
            &format!("SwiGLU rows={rows}"),
            layout.bytes(),
            &owned,
            |view| {
                let mut y = vec![f32::NAN; rows * n];
                {
                    let mut outputs = [test_mut(&mut y, &y_shape)];
                    kernel.execute_impl(&inputs, &mut outputs, Some(view))?;
                }
                Ok(y.iter().map(|v| v.to_bits()).collect())
            },
        );
    }
    let foreign_memory = crate::DerivedWeightMemory::governed(&books, HolderId::new(44)).unwrap();
    let mut foreign = BlockQuantizedSwiGluFactory {
        memory: foreign_memory,
    }
    .create(&node, &[])
    .unwrap();
    let state = state.unwrap();
    let mut different_geometry = node.clone();
    different_geometry
        .attributes
        .insert("K".into(), Attribute::Int((k * 2) as i64));
    let mut different = factory.create(&different_geometry, &[]).unwrap();
    assert!(
        !different
            .adopt_shareable_constant_state(state.clone())
            .unwrap()
    );
    assert!(
        foreign
            .adopt_shareable_constant_state(state.clone())
            .unwrap_err()
            .to_string()
            .contains("different derived-weight grant source")
    );
    drop(state);
    assert_eq!(books.used(Tier::Host), 0);
}
