use super::*;

#[test]
fn admits_source_allows_verified_gguf_model_functions_and_rejects_shadowed_primitives() {
    use nxrt_ir::{
        DataType, Graph, ModelFunction, ModelFunctionKey, Node, NodeId, onnx::FunctionProto,
        static_shape,
    };

    // Unused model_functions entry must not cause admits_source to reject a valid graph.
    let mut graph = Graph::new();
    graph.ensure_opset_import("", 24);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 4]));
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let unused_decl = FunctionProto {
        domain: "example.unused".into(),
        name: "Helper".into(),
        ..Default::default()
    };
    graph.model_functions.insert(
        ModelFunctionKey::from_function(&unused_decl),
        ModelFunction {
            declaration: unused_decl,
            body: Graph::new(),
        },
    );
    assert!(
        crate::drift::graph::admits_source(&graph),
        "unused model_functions should not fail admits_source"
    );

    // Shadowing a called primitive (Relu) in model_functions must fail closed.
    let shadow_decl = FunctionProto {
        domain: String::new(),
        name: "Relu".into(),
        ..Default::default()
    };
    graph.model_functions.insert(
        ModelFunctionKey::from_function(&shadow_decl),
        ModelFunction {
            declaration: shadow_decl,
            body: Graph::new(),
        },
    );
    assert!(
        !crate::drift::graph::admits_source(&graph),
        "shadowing a called primitive in model_functions must fail closed"
    );
}

#[test]
fn k_quant_gemm_uses_one_packed_dispatch_for_multiple_rows() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, dequantize_packed::Format, static_shape};

    for format in [
        Format::Q1_0,
        Format::Q4K,
        Format::Q5K,
        Format::Q6K,
        Format::Iq4Xs,
        Format::Iq3S,
    ] {
        for rows in [1, 2, 9, 64] {
            let mut g = ir();
            g.set_opset_import("", 29);
            let (n, k) = (16, 2048);
            let (block, bytes) = format.block();
            let x = g.create_value(DataType::Float32, static_shape([rows, k]));
            let w = g.create_value(DataType::Uint8, static_shape([n * (k / block) * bytes]));
            let decoded = g.create_value(DataType::Float32, static_shape([n, k]));
            let y = g.create_value(DataType::Float32, static_shape([rows, n]));
            g.set_inputs(vec![x, w]);
            g.add_output(y);
            let mut unpack = Node::new(NodeId(0), "DequantizePacked", vec![Some(w)], vec![decoded]);
            unpack
                .attributes
                .insert("format".into(), Attribute::String(format.name().into()));
            unpack
                .attributes
                .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
            g.insert_node(unpack);
            let mut gemm = Node::new(NodeId(1), "Gemm", vec![Some(x), Some(decoded)], vec![y]);
            gemm.attributes.insert("transB".into(), Attribute::Int(1));
            g.insert_node(gemm);
            if format == Format::Iq3S {
                let ports = super::super::record_shader_ports(|api| {
                    let device = super::super::Device::open_device(api, 0)?;
                    crate::drift::graph::compile(&device, &g)?;
                    Ok(())
                })?;
                // Activation, packed weights and the graph-local dictionary.
                assert_eq!(ports, [(3, 1)]);
            } else {
                super::super::assert_single_shader(&g)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_k_quant_simdgroup_projections_match_cpu_reference() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef,
        dequantize_packed::Format, static_shape,
    };

    let (_, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    let backend = std::sync::Arc::new(backend);
    let cpu = DeviceId::cpu();

    for rows in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, 33] {
        for fmt in [
            Format::Q1_0,
            Format::Q4K,
            Format::Q5K,
            Format::Q6K,
            Format::Iq3S,
            Format::Iq4Xs,
        ] {
            let fmt_name = fmt.name();
            let (block, blk_bytes) = fmt.block();
            // Odd counts of 18-byte blocks require even N for word-aligned
            // whole-graph inputs. Both 13 and 14 exercise tail columns.
            let (n, k) = match (fmt, rows) {
                (Format::Q1_0, 1) => (13usize, 2048usize),
                (Format::Q1_0, 2) => (14, 128),
                (Format::Q1_0, _) => (14, 384),
                _ => (13, 512),
            };
            let x_f32: Vec<f32> = (0..rows * k)
                .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
                .collect();

            let blocks_per_row = k / block;
            let row_bytes = blocks_per_row * blk_bytes;
            let mut w_bytes = vec![0u8; n * row_bytes];
            for row in 0..n {
                for b in 0..blocks_per_row {
                    let off = row * row_bytes + b * blk_bytes;
                    if fmt == Format::Q1_0 {
                        let scale = half::f16::from_f32(((row + b) % 7) as f32 * 0.015625);
                        w_bytes[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                        for i in 2..blk_bytes {
                            w_bytes[off + i] = (row * 31 + b * 19 + i * 13) as u8;
                        }
                    } else if matches!(fmt, Format::Iq3S | Format::Iq4Xs) {
                        w_bytes[off..off + 2]
                            .copy_from_slice(&half::f16::from_f32(0.0001).to_le_bytes());
                        for i in 2..blk_bytes {
                            w_bytes[off + i] = (row * 29 + b * 19 + i * 13) as u8;
                        }
                    } else if matches!(fmt, Format::Q4K | Format::Q5K) {
                        // Valid positive FP16 d and dmin + varied scales & qs.
                        let d =
                            half::f16::from_f32(0.05 + 0.01 * ((row + b) % 5) as f32).to_le_bytes();
                        let dmin = half::f16::from_f32(0.01 * ((row + 1) % 3) as f32).to_le_bytes();
                        w_bytes[off..off + 2].copy_from_slice(&d);
                        w_bytes[off + 2..off + 4].copy_from_slice(&dmin);
                        for i in 4..blk_bytes {
                            w_bytes[off + i] = ((row * 31 + b * 17 + i * 13) & 0xff) as u8;
                        }
                    } else {
                        // Q6_K: ql[128], qh[64], scales[16], d[2] at offset 208.
                        for i in 0..208 {
                            w_bytes[off + i] = ((row * 29 + b * 19 + i * 7) & 0xff) as u8;
                        }
                        let d = half::f16::from_f32(0.02 + 0.005 * ((row + b) % 4) as f32)
                            .to_le_bytes();
                        w_bytes[off + 208..off + 210].copy_from_slice(&d);
                    }
                }
            }

            let mut graph = Graph::new();
            graph.ensure_opset_import("", 29);
            graph.ensure_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            let x_id = graph.create_named_value("x", DataType::Float32, static_shape([1, rows, k]));
            let w_id =
                graph.create_named_value("w", DataType::Uint8, static_shape([n * row_bytes]));
            let y_id = graph.create_named_value("y", DataType::Float32, static_shape([1, rows, n]));
            graph.add_input(x_id);
            graph.set_initializer(
                w_id,
                WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    vec![n * row_bytes],
                    w_bytes.clone(),
                ))),
            );
            graph.add_output(y_id);
            let mut node = Node::new(
                NodeId(0),
                nxrt_ir::packed_matmul::OP,
                vec![Some(x_id), Some(w_id)],
                vec![y_id],
            );
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes.insert(
                "format".into(),
                Attribute::String(fmt.name().as_bytes().to_vec()),
            );
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
            let standalone = crate::packed_matmul::prepare(&node, backend.clone())?;
            graph.insert_node(node);

            assert!(
                crate::drift::graph::admits_source(&graph),
                "{fmt_name} whole-graph projection must be admitted"
            );
            let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
            let mut actual = vec![f32::NAN; n * rows];
            kernel.execute(
                &[TensorView::new(
                    DevicePtr(x_f32.as_ptr().cast()),
                    DataType::Float32,
                    &[1, rows, k],
                    &[(rows * k) as i64, k as i64, 1],
                    cpu,
                )],
                &mut [TensorMut::new(
                    DevicePtrMut(actual.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[1, rows, n],
                    &[(rows * n) as i64, n as i64, 1],
                    cpu,
                )],
            )?;

            let mut separate = vec![f32::NAN; n * rows];
            standalone.execute(
                &[
                    TensorView::new(
                        DevicePtr(x_f32.as_ptr().cast()),
                        DataType::Float32,
                        &[1, rows, k],
                        &[(rows * k) as i64, k as i64, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(w_bytes.as_ptr().cast()),
                        DataType::Uint8,
                        &[w_bytes.len()],
                        &[1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(separate.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[1, rows, n],
                    &[(rows * n) as i64, n as i64, 1],
                    cpu,
                )],
            )?;
            let mut weights = vec![0.0; n * k];
            if fmt == Format::Q1_0 {
                for (block, dst) in w_bytes.chunks_exact(18).zip(weights.chunks_exact_mut(128)) {
                    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                    for (i, w) in dst.iter_mut().enumerate() {
                        *w = if block[2 + i / 8] & (1 << (i % 8)) == 0 {
                            -scale
                        } else {
                            scale
                        };
                    }
                }
            } else if matches!(fmt, Format::Iq3S | Format::Iq4Xs) {
                // Independent scalar wire oracle for IQ formats absent from
                // the shared K-quant row decoder.
                for (block, dst) in w_bytes
                    .chunks_exact(blk_bytes)
                    .zip(weights.chunks_exact_mut(256))
                {
                    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                    for (i, out) in dst.iter_mut().enumerate() {
                        let g = i / 32;
                        *out = if fmt == Format::Iq3S {
                            let sc = (block[106 + g / 2] >> (4 * (g % 2))) & 15;
                            let bit = (block[66 + g] >> (i / 4 % 8)) & 1;
                            let index = usize::from(block[2 + i / 4]) + usize::from(bit) * 256;
                            let magnitude =
                                nxrt_quantization::IQ3S_GRID[index].to_le_bytes()[i % 4];
                            let sign = if block[74 + i / 8] & (1 << (i % 8)) != 0 {
                                -1.
                            } else {
                                1.
                            };
                            d * f32::from(1 + 2 * sc) * f32::from(magnitude) * sign
                        } else {
                            let high = (block[2 + g / 4] >> (2 * (g % 4))) & 3;
                            let low = (block[4 + g / 2] >> (4 * (g % 2))) & 15;
                            let q = (block[8 + 16 * g + i % 16] >> (4 * (i / 16 % 2))) & 15;
                            d * (f32::from(low + 16 * high) - 32.)
                                * f32::from(nxrt_quantization::IQ4_NL_CODEBOOK[usize::from(q)])
                        };
                    }
                }
            } else {
                nxrt_quantization::dequantize_gguf_rows(fmt, &w_bytes, n, k, &mut weights)?;
            }
            // Keep the existing Q4_K and Q6_K decode comparisons. All
            // formats and row counts also check FP64 accumulation below.
            if rows == 1 && matches!(fmt, Format::Q4K | Format::Q6K) {
                let mut cpu_session = nxrt_session::InferenceSession::builder()
                    .model_graph_with_keyed_weights(graph, Vec::new())
                    .device(nxrt_session::DevicePreference::Cpu)
                    .build()?;
                let x_tensor = nxrt_session::Tensor::from_f32(&[1, 1, k], &x_f32)?;
                let cpu_out = cpu_session.run(&[("x", &x_tensor)])?;
                let expected = cpu_out[0].to_vec_f32();
                assert_eq!(expected.len(), actual.len());
                for (&device, host) in actual.iter().zip(expected) {
                    assert!(
                        (device - host).abs() < 1e-3,
                        "{fmt_name} decode: {device} vs {host}"
                    );
                }
            }
            for (idx, &device) in actual.iter().enumerate() {
                let r = idx / n;
                let col = idx % n;
                let dot = x_f32[r * k..][..k]
                    .iter()
                    .zip(&weights[col * k..][..k])
                    .map(|(&x, &w)| f64::from(x) * f64::from(w))
                    .sum::<f64>();
                for value in [device, separate[idx]] {
                    assert!(
                        (f64::from(value) - dot).abs() < 1e-3,
                        "{fmt_name} {rows} rows at {idx}: {value} vs {dot}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_whole_graph_rotary_gelu_layernorm_and_grouped_conv_match_cpu_reference()
-> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{
        Attribute, DataType, DeviceId, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    let (_, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    let cpu = DeviceId::cpu();

    // 1. Whole-graph RotaryEmbedding (interleaved=0) -> LayerNormalization -> Gelu.
    let seq = 3usize;
    let heads = 2usize;
    let hd = 8usize;
    let x_vals: Vec<f32> = (0..seq * heads * hd)
        .map(|i| ((i as f32 * 0.13).cos()) * 0.7)
        .collect();
    let cos_vals: Vec<f32> = (0..seq * (hd / 2))
        .map(|i| (i as f32 * 0.21).cos())
        .collect();
    let sin_vals: Vec<f32> = (0..seq * (hd / 2))
        .map(|i| (i as f32 * 0.21).sin())
        .collect();
    let gamma: Vec<f32> = (0..hd).map(|i| 0.8 + 0.05 * i as f32).collect();
    let beta: Vec<f32> = (0..hd).map(|i| -0.1 + 0.03 * i as f32).collect();

    let mut graph = Graph::new();
    graph.ensure_opset_import("", 24);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, heads, seq, hd]));
    let cos = graph.create_named_value("cos", DataType::Float32, static_shape([1, seq, hd / 2]));
    let sin = graph.create_named_value("sin", DataType::Float32, static_shape([1, seq, hd / 2]));
    let g_id = graph.create_named_value("gamma", DataType::Float32, static_shape([hd]));
    let b_id = graph.create_named_value("beta", DataType::Float32, static_shape([hd]));
    let rot_y = graph.create_value(DataType::Float32, static_shape([1, heads, seq, hd]));
    let ln_y = graph.create_value(DataType::Float32, static_shape([1, heads, seq, hd]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1, heads, seq, hd]));
    graph.add_input(x);
    graph.add_input(cos);
    graph.add_input(sin);
    graph.set_initializer(
        g_id,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![hd],
            gamma.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    graph.set_initializer(
        b_id,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![hd],
            beta.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    graph.add_output(out);
    let mut rot = Node::new(
        NodeId(0),
        "RotaryEmbedding",
        vec![Some(x), Some(cos), Some(sin)],
        vec![rot_y],
    );
    rot.attributes
        .insert("interleaved".into(), Attribute::Int(0));
    graph.insert_node(rot);
    let mut ln = Node::new(
        NodeId(1),
        "LayerNormalization",
        vec![Some(rot_y), Some(g_id), Some(b_id)],
        vec![ln_y],
    );
    ln.attributes.insert("axis".into(), Attribute::Int(-1));
    ln.attributes
        .insert("epsilon".into(), Attribute::Float(1e-5));
    graph.insert_node(ln);
    let mut gelu = Node::new(NodeId(2), "Gelu", vec![Some(ln_y)], vec![out]);
    gelu.attributes
        .insert("approximate".into(), Attribute::String(b"none".to_vec()));
    graph.insert_node(gelu);

    assert!(crate::drift::graph::admits_source(&graph));
    let kernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &graph)?;
    let mut actual = vec![f32::NAN; x_vals.len()];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(x_vals.as_ptr().cast()),
                DataType::Float32,
                &[1, heads, seq, hd],
                &[(heads * seq * hd) as i64, (seq * hd) as i64, hd as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(cos_vals.as_ptr().cast()),
                DataType::Float32,
                &[1, seq, hd / 2],
                &[(seq * hd / 2) as i64, (hd / 2) as i64, 1],
                cpu,
            ),
            TensorView::new(
                DevicePtr(sin_vals.as_ptr().cast()),
                DataType::Float32,
                &[1, seq, hd / 2],
                &[(seq * hd / 2) as i64, (hd / 2) as i64, 1],
                cpu,
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(actual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, heads, seq, hd],
            &[(heads * seq * hd) as i64, (seq * hd) as i64, hd as i64, 1],
            cpu,
        )],
    )?;

    // Scalar reference for RotaryEmbedding -> LayerNormalization -> Gelu.
    let mut expected = vec![0.0f32; x_vals.len()];
    for h in 0..heads {
        for s in 0..seq {
            let base = (h * seq + s) * hd;
            let mut r = vec![0.0f32; hd];
            for d in 0..hd / 2 {
                let c = cos_vals[s * (hd / 2) + d];
                let sn = sin_vals[s * (hd / 2) + d];
                let x0 = x_vals[base + d];
                let x1 = x_vals[base + hd / 2 + d];
                r[d] = x0 * c - x1 * sn;
                r[hd / 2 + d] = x0 * sn + x1 * c;
            }
            let mean: f32 = r.iter().sum::<f32>() / hd as f32;
            let var: f32 = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hd as f32;
            let inv = 1.0 / (var + 1e-5f32).sqrt();
            for d in 0..hd {
                let z = (r[d] - mean) * inv * gamma[d] + beta[d];
                let erf_arg = f64::from(z) / std::f64::consts::SQRT_2;
                // Abramowitz & Stegun erf approximation (error < 1.5e-7).
                let sign = erf_arg.signum();
                let ax = erf_arg.abs();
                let t = 1.0 / (1.0 + 0.3275911 * ax);
                let poly = t
                    * (0.254829592
                        + t * (-0.284496736
                            + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
                let erf = (sign * (1.0 - poly * (-ax * ax).exp())) as f32;
                expected[base + d] = 0.5 * z * (1.0 + erf);
            }
        }
    }
    let max_err = actual
        .iter()
        .zip(&expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        actual.iter().all(|v| v.is_finite()) && max_err < 1e-3,
        "RotaryEmbedding+LayerNorm+Gelu mismatch: max_err={max_err}"
    );

    // 2. Grouped 2D Conv (group=2, depthwise-style 4ch -> 4ch, 3x3).
    let (cin, cout, grp, h, w, kh, kw) = (4usize, 4usize, 2usize, 5usize, 6usize, 3usize, 3usize);
    let conv_x: Vec<f32> = (0..cin * h * w)
        .map(|i| ((i as f32 * 0.19).sin()) * 0.5)
        .collect();
    let conv_w: Vec<f32> = (0..cout * (cin / grp) * kh * kw)
        .map(|i| ((i as f32 * 0.23).cos()) * 0.4)
        .collect();
    let conv_b: Vec<f32> = vec![0.1, -0.2, 0.3, -0.05];
    let mut cg = Graph::new();
    cg.ensure_opset_import("", 24);
    let cx = cg.create_named_value("cx", DataType::Float32, static_shape([1, cin, h, w]));
    let cw = cg.create_named_value(
        "cw",
        DataType::Float32,
        static_shape([cout, cin / grp, kh, kw]),
    );
    let cb = cg.create_named_value("cb", DataType::Float32, static_shape([cout]));
    let cy = cg.create_named_value("cy", DataType::Float32, static_shape([1, cout, h, w]));
    cg.add_input(cx);
    cg.set_initializer(
        cw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![cout, cin / grp, kh, kw],
            conv_w.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    cg.set_initializer(
        cb,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![cout],
            conv_b.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    cg.add_output(cy);
    let mut cnode = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(cx), Some(cw), Some(cb)],
        vec![cy],
    );
    cnode
        .attributes
        .insert("group".into(), Attribute::Int(grp as i64));
    cnode
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    cg.insert_node(cnode);
    assert!(crate::drift::graph::admits_source(&cg));
    let ckernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &cg)?;
    let mut cactual = vec![f32::NAN; cout * h * w];
    ckernel.execute(
        &[TensorView::new(
            DevicePtr(conv_x.as_ptr().cast()),
            DataType::Float32,
            &[1, cin, h, w],
            &[(cin * h * w) as i64, (h * w) as i64, w as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(cactual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, cout, h, w],
            &[(cout * h * w) as i64, (h * w) as i64, w as i64, 1],
            cpu,
        )],
    )?;

    let mut cexpected = vec![0.0f32; cout * h * w];
    let cin_g = cin / grp;
    let cout_g = cout / grp;
    for oc in 0..cout {
        let g = oc / cout_g;
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = conv_b[oc];
                for ic_l in 0..cin_g {
                    let ic = g * cin_g + ic_l;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let iy = oy as isize + ky as isize - 1;
                            let ix = ox as isize + kx as isize - 1;
                            if iy >= 0 && iy < h as isize && ix >= 0 && ix < w as isize {
                                let xv = conv_x[(ic * h + iy as usize) * w + ix as usize];
                                let wv = conv_w[((oc * cin_g + ic_l) * kh + ky) * kw + kx];
                                acc += xv * wv;
                            }
                        }
                    }
                }
                cexpected[(oc * h + oy) * w + ox] = acc;
            }
        }
    }
    let cmax_err = cactual
        .iter()
        .zip(&cexpected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        cactual.iter().all(|v| v.is_finite()) && cmax_err < 1e-4,
        "grouped Conv2d mismatch: max_err={cmax_err}"
    );

    // 3. Whole-graph Gelu(-inf) must return 0.0 (never NaN) for both modes.
    for approx in ["none", "tanh"] {
        let mut gg = Graph::new();
        gg.ensure_opset_import("", 24);
        let gx = gg.create_named_value("gx", DataType::Float32, static_shape([1, 4]));
        let gy = gg.create_named_value("gy", DataType::Float32, static_shape([1, 4]));
        gg.add_input(gx);
        gg.add_output(gy);
        let mut gnode = Node::new(NodeId(0), "Gelu", vec![Some(gx)], vec![gy]);
        gnode.attributes.insert(
            "approximate".into(),
            Attribute::String(approx.as_bytes().to_vec()),
        );
        gg.insert_node(gnode);
        let gkernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &gg)?;
        let g_in = [f32::NEG_INFINITY, -1.0f32, 0.0, 2.0];
        let mut g_out = [f32::NAN; 4];
        gkernel.execute(
            &[TensorView::new(
                DevicePtr(g_in.as_ptr().cast()),
                DataType::Float32,
                &[1, 4],
                &[4, 1],
                cpu,
            )],
            &mut [TensorMut::new(
                DevicePtrMut(g_out.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 4],
                &[4, 1],
                cpu,
            )],
        )?;
        assert_eq!(
            g_out[0], 0.0,
            "Gelu(approximate={approx})(-inf) must return 0.0, got {}",
            g_out[0]
        );
        assert!(g_out.iter().all(|v| v.is_finite()));
    }

    // 4. Horizontally padded BF16 Conv2d (pads=[1,1,1,1], kw=3, width=40) exercises
    //    the simdgroup_bfloat8x8 MMA fast path with zero-clamped InRow loads AND
    //    verifies IEEE-754 border repair when an Inf weight sits on a padded tap.
    let (pic, poc, ph, pw, pkh, pkw) = (32usize, 32usize, 4usize, 40usize, 3usize, 3usize);
    let px: Vec<f32> = (0..pic * ph * pw)
        .map(|i| ((i as f32 * 0.11).sin()) * 0.5)
        .collect();
    let pw_f32: Vec<f32> = (0..poc * pic * pkh * pkw)
        .map(|i| ((i as f32 * 0.17).cos()) * 0.25)
        .collect();
    let pw_bf16: Vec<u16> = pw_f32
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_bits())
        .collect();
    let pb_bf16: Vec<u16> = (0..poc)
        .map(|i| half::bf16::from_f32((i as f32 - 16.0) * 0.02).to_bits())
        .collect();
    let mut pg = Graph::new();
    pg.ensure_opset_import("", 24);
    let px_id = pg.create_named_value("px", DataType::Float32, static_shape([1, pic, ph, pw]));
    let pw_raw = pg.create_named_value(
        "pw_raw",
        DataType::BFloat16,
        static_shape([poc, pic, pkh, pkw]),
    );
    let pw_f32_id = pg.create_value(DataType::Float32, static_shape([poc, pic, pkh, pkw]));
    let pb_raw = pg.create_named_value("pb_raw", DataType::BFloat16, static_shape([poc]));
    let pb_f32_id = pg.create_value(DataType::Float32, static_shape([poc]));
    let py_id = pg.create_named_value("py", DataType::Float32, static_shape([1, poc, ph, pw]));
    pg.add_input(px_id);
    pg.set_initializer(
        pw_raw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::BFloat16,
            vec![poc, pic, pkh, pkw],
            pw_bf16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    pg.set_initializer(
        pb_raw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::BFloat16,
            vec![poc],
            pb_bf16.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    pg.add_output(py_id);
    let mut cast_w = Node::new(NodeId(0), "Cast", vec![Some(pw_raw)], vec![pw_f32_id]);
    cast_w.attributes.insert("to".into(), Attribute::Int(1));
    pg.insert_node(cast_w);
    let mut cast_b = Node::new(NodeId(1), "Cast", vec![Some(pb_raw)], vec![pb_f32_id]);
    cast_b.attributes.insert("to".into(), Attribute::Int(1));
    pg.insert_node(cast_b);
    let mut pconv = Node::new(
        NodeId(2),
        "Conv",
        vec![Some(px_id), Some(pw_f32_id), Some(pb_f32_id)],
        vec![py_id],
    );
    pconv
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    pg.insert_node(pconv);
    assert!(crate::drift::graph::admits_source(&pg));
    let pkernel = crate::drift::graph::prepare(backend.primitive_api.clone(), &pg)?;
    let mut pactual = vec![f32::NAN; poc * ph * pw];
    pkernel.execute(
        &[TensorView::new(
            DevicePtr(px.as_ptr().cast()),
            DataType::Float32,
            &[1, pic, ph, pw],
            &[(pic * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(pactual.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, poc, ph, pw],
            &[(poc * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
    )?;
    let mut pexpected = vec![0.0f32; poc * ph * pw];
    for oc in 0..poc {
        let bv = half::bf16::from_bits(pb_bf16[oc]).to_f32();
        for oy in 0..ph {
            for ox in 0..pw {
                let mut acc = bv;
                for ic in 0..pic {
                    for ky in 0..pkh {
                        let iy = oy as isize + ky as isize - 1;
                        if iy < 0 || iy >= ph as isize {
                            continue;
                        }
                        for kx in 0..pkw {
                            let ix = ox as isize + kx as isize - 1;
                            if ix < 0 || ix >= pw as isize {
                                continue;
                            }
                            let xv = px[(ic * ph + iy as usize) * pw + ix as usize];
                            let wv = half::bf16::from_bits(
                                pw_bf16[((oc * pic + ic) * pkh + ky) * pkw + kx],
                            )
                            .to_f32();
                            acc += xv * wv;
                        }
                    }
                }
                pexpected[(oc * ph + oy) * pw + ox] = acc;
            }
        }
    }
    let pmax_err = pactual
        .iter()
        .zip(&pexpected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    assert!(
        pactual.iter().all(|v| v.is_finite()) && pmax_err < 2e-2,
        "horizontally padded BF16 simdgroup Conv2d mismatch: max_err={pmax_err}"
    );

    // Verify padded-border IEEE-754 repair when an Inf weight sits on a skipped
    // left-pad tap (kx=0 at ox=0) while interior weights remain finite.
    let mut pw_inf = vec![half::bf16::from_f32(0.0).to_bits(); poc * pic * pkh * pkw];
    // At oc=0, ic=0, ky=1, kx=0 put +Inf (skipped at ox=0); at kx=1 put 2.0 (hits ox=0).
    pw_inf[pkw] = half::bf16::INFINITY.to_bits();
    pw_inf[pkw + 1] = half::bf16::from_f32(2.0).to_bits();
    let mut pg_inf = Graph::new();
    pg_inf.ensure_opset_import("", 24);
    let ix_id = pg_inf.create_named_value("ix", DataType::Float32, static_shape([1, pic, ph, pw]));
    let iw_raw = pg_inf.create_named_value(
        "iw_raw",
        DataType::BFloat16,
        static_shape([poc, pic, pkh, pkw]),
    );
    let iw_f32 = pg_inf.create_value(DataType::Float32, static_shape([poc, pic, pkh, pkw]));
    let iy_id = pg_inf.create_named_value("iy", DataType::Float32, static_shape([1, poc, ph, pw]));
    pg_inf.add_input(ix_id);
    pg_inf.set_initializer(
        iw_raw,
        WeightRef::Inline(std::sync::Arc::new(TensorData::from_raw(
            DataType::BFloat16,
            vec![poc, pic, pkh, pkw],
            pw_inf.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ))),
    );
    pg_inf.add_output(iy_id);
    let mut cw_inf = Node::new(NodeId(0), "Cast", vec![Some(iw_raw)], vec![iw_f32]);
    cw_inf.attributes.insert("to".into(), Attribute::Int(1));
    pg_inf.insert_node(cw_inf);
    let mut c_inf = Node::new(
        NodeId(1),
        "Conv",
        vec![Some(ix_id), Some(iw_f32)],
        vec![iy_id],
    );
    c_inf
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![1, 1, 1, 1]));
    pg_inf.insert_node(c_inf);
    let k_inf = crate::drift::graph::prepare(backend.primitive_api.clone(), &pg_inf)?;
    let mut px_inf = vec![0.0f32; pic * ph * pw];
    px_inf[0] = 3.5; // ic=0, y=0, x=0
    let mut py_inf = vec![f32::NAN; poc * ph * pw];
    k_inf.execute(
        &[TensorView::new(
            DevicePtr(px_inf.as_ptr().cast()),
            DataType::Float32,
            &[1, pic, ph, pw],
            &[(pic * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
        &mut [TensorMut::new(
            DevicePtrMut(py_inf.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, poc, ph, pw],
            &[(poc * ph * pw) as i64, (ph * pw) as i64, pw as i64, 1],
            cpu,
        )],
    )?;
    assert!(
        (py_inf[0] - 7.0).abs() < 1e-3,
        "padded border tap with Inf weight must skip 0*Inf and yield 7.0, got {}",
        py_inf[0]
    );
    Ok(())
}
