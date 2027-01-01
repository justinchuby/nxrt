use super::*;

#[test]
fn one_row_per_batch_stays_in_the_compiled_graph() {
    let g = row_gather_graph(true);
    assert!(admits_source(&g), "{}", diagnose_source_rejection(&g));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_flat_gather_checks_logical_index_bounds() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let f = DataType::Float32;
    for batched in [false, true] {
        let g = row_gather_graph(batched);
        let shape = logical_shape(&g, g.inputs()[0])?;
        let ids = logical_shape(&g, g.inputs()[1])?;
        let strides = nxrt_ir::compute_contiguous_strides(&shape).unwrap();
        let steps = nxrt_ir::compute_contiguous_strides(&ids).unwrap();
        let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        let kernel = prepare(backend.primitive_api.clone(), &g)?;
        let table: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|i| i as f32)
            .collect();
        let cpu = DeviceId::cpu();
        for indices in [
            [-1i64, 5],
            [19, 1],
            [-20, 0],
            [0, 19],
            [0, 1i64 << 32],
            [0, 18],
        ] {
            let mut result = [f32::NAN; 24];
            let r = kernel.execute(
                &[
                    TensorView::new(DevicePtr(table.as_ptr().cast()), f, &shape, &strides, cpu),
                    TensorView::new(
                        DevicePtr(indices.as_ptr().cast()),
                        DataType::Int64,
                        &ids,
                        &steps,
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(result.as_mut_ptr().cast()),
                    f,
                    &[2, 12],
                    &[12, 1],
                    cpu,
                )],
            );
            if indices.iter().any(|i| !(-19..19).contains(i)) {
                assert!(
                    matches!(r, Err(nxrt_ep_api::EpError::InvalidTensorData { .. })),
                    "{r:?}"
                );
                assert!(result.iter().all(|v| v.is_nan()));
                continue;
            }
            r?;
            for (batch, (v, i)) in result.chunks_exact(12).zip(indices).enumerate() {
                let row = i.rem_euclid(19) as usize + if batched { batch * 19 } else { 0 };
                assert_eq!(v, &table[row * 12..row * 12 + 12]);
            }
        }
    }
    Ok(())
}

pub(super) fn filter_view_graph(transposed: bool, batch: usize, oc: usize) -> (Graph, NodeId) {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let (op, filter, perm, h, w) = if transposed {
        ("ConvTranspose", [5, oc, 2, 3], vec![3, 0, 1, 2], 5, 11)
    } else {
        ("Conv", [oc, 5, 2, 3], vec![0, 3, 1, 2], 3, 7)
    };
    let [x, raw, view, y] = [[batch, 5, 4, 9], [oc, 2, 3, 5], filter, [batch, oc, h, w]]
        .map(|s| g.create_value(DataType::Float32, static_shape(s)));
    g.set_inputs(vec![x, raw]);
    g.set_outputs(vec![y]);
    let mut t = Node::new(NodeId(0), "Transpose", vec![Some(raw)], vec![view]);
    t.attributes.insert("perm".into(), Attribute::Ints(perm));
    g.insert_node(t);
    let id = g.insert_node(Node::new(NodeId(0), op, vec![Some(x), Some(view)], vec![y]));
    (g, id)
}

#[test]
fn channels_last_filter_requires_private_view() {
    for transposed in [true, false] {
        let (mut g, id) = filter_view_graph(transposed, 2, 9);
        let view = g.node(id).inputs()[1].unwrap();
        let src = g.inputs()[1];
        assert_eq!(
            channels_last_filter(&g, g.node(id)),
            Some((g.value(view).producer().unwrap(), src))
        );
        g.set_outputs(vec![g.outputs()[0], view]);
        assert_eq!(channels_last_filter(&g, g.node(id)), None);
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_channels_last_filter_matches_reference() -> anyhow::Result<()> {
    for (transposed, batch, oc) in [(false, 2, 3), (false, 1, 9), (true, 1, 3), (true, 2, 3)] {
        let (g, id) = filter_view_graph(transposed, batch, oc);
        assert!(channels_last_filter(&g, g.node(id)).is_some());
        let x: Vec<_> = (0..batch * 5 * 4 * 9)
            .map(|i| ((i * 7 % 17) as f32 - 8.) / 4.)
            .collect();
        let w: Vec<_> = (0..oc * 2 * 3 * 5)
            .map(|i| ((i * 13 % 19) as f32 - 9.) / 8.)
            .collect();
        #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
        let g = crate::drift::graph::replay::planned(g, "Filter")?;
        let actual = run_static_metal(&g, &[&x, &w])?;
        let (oh, ow) = if transposed { (5, 11) } else { (3, 7) };
        let mut expected = vec![0f32; batch * oc * oh * ow];
        for b in 0..batch {
            for o in 0..oc {
                for y in 0..if transposed { 4 } else { 3 } {
                    for x0 in 0..if transposed { 9 } else { 7 } {
                        for ky in 0..2 {
                            for kx in 0..3 {
                                let (iy, ix, oy, ox) = if transposed {
                                    (y, x0, y + ky, x0 + kx)
                                } else {
                                    (y + ky, x0 + kx, y, x0)
                                };
                                for c in 0..5 {
                                    expected[((b * oc + o) * oh + oy) * ow + ox] += x
                                        [((b * 5 + c) * 4 + iy) * 9 + ix]
                                        * w[((o * 2 + ky) * 3 + kx) * 5 + c];
                                }
                            }
                        }
                    }
                }
            }
        }
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a, e,
                "transposed={transposed} batch={batch} oc={oc} index={i}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_gelu_tanh_saturates_without_overflow() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    let data = [-100., -14., -10.2, -3., 0., 1., 3., 10., 10.2, 14., 100.];
    let up = [-2.; 11];
    for kind in ["Gelu", "GeGLU"] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let mut inputs = vec![&data[..]];
        if kind == "GeGLU" {
            inputs.push(&up[..]);
        }
        let ids: Vec<_> = inputs
            .iter()
            .map(|_| g.create_value(DataType::Float32, static_shape([1, 11])))
            .collect();
        let y = g.create_value(DataType::Float32, static_shape([1, 11]));
        let mut node = Node::new(
            NodeId(0),
            kind,
            ids.iter().copied().map(Some).collect(),
            vec![y],
        );
        node.attributes
            .insert("approximate".into(), Attribute::String(b"tanh".to_vec()));
        g.set_inputs(ids);
        g.set_outputs(vec![y]);
        g.insert_node(node);
        let actual = run_static_metal(&g, &inputs)?;
        assert_eq!(actual.len(), data.len());
        for (&x, y) in data.iter().zip(actual) {
            let expected = 0.5
                * x
                * (1. + (0.7978846 * (x + 0.044715 * x.powi(3))).tanh())
                * if kind == "GeGLU" { -2. } else { 1. };
            assert!(
                (y - expected).abs() < 2e-5,
                "{kind}({x}) = {y}, expected {expected}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_native_glu_matches_ordered_gate_and_up() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    let gate = [-3.0_f32, -0.7, 0., 0.2, 2.];
    let up = [1.5_f32, -2., 1., -1., 3.];
    for (kind, attr) in [
        ("SwiGLU", Some(("alpha", Attribute::Float(1.702)))),
        (
            "GeGLU",
            Some(("approximate", Attribute::String(b"tanh".to_vec()))),
        ),
        ("GeGLU", None),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [a, b, y] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 5])));
        g.set_inputs(vec![a, b]);
        g.set_outputs(vec![y]);
        let mut n = Node::new(NodeId(0), kind, vec![Some(a), Some(b)], vec![y]);
        let tanh = attr.is_some();
        if let Some((key, value)) = attr {
            n.attributes.insert(key.into(), value);
        }
        g.insert_node(n);
        let actual = run_static_metal(&g, &[&gate, &up])?;
        for (i, &x) in gate.iter().enumerate() {
            let activated = if kind == "SwiGLU" {
                x / (1. + (-1.702 * x).exp())
            } else if tanh {
                0.5 * x * (1. + (0.7978846 * (x + 0.044715 * x * x * x)).tanh())
            } else {
                [-0.004049694, -0.16937456, 0., 0.11585194, 1.9544997][i]
            };
            assert!(
                (actual[i] - activated * up[i]).abs() < 2e-5,
                "{kind} at {i}: {}",
                actual[i]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_transposed_activation_gemm_reads_both_weight_orders() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    for trans_b in [false, true] {
        for n in [1, 5] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let a = g.create_value(DataType::Float32, static_shape([2, 3, 3, 5]));
            let b = g.create_value(
                DataType::Float32,
                static_shape(if trans_b { [n, 3] } else { [3, n] }),
            );
            let bias = g.create_value(DataType::Float32, static_shape([n]));
            let out = g.create_value(DataType::Float32, static_shape([2, 3, 5, n]));
            let mut node = Node::new(
                NodeId(0),
                "Gemm",
                vec![Some(a), Some(b), Some(bias)],
                vec![out],
            );
            node.attributes.insert("transA".into(), Attribute::Int(1));
            node.attributes
                .insert("transB".into(), Attribute::Int(trans_b.into()));
            g.insert_node(node);
            g.set_inputs(vec![a, b, bias]);
            g.set_outputs(vec![out]);
            let x = (0..90).map(|i| i as f32 - 45.).collect::<Vec<_>>();
            let w = (0..3 * n).map(|i| i as f32 - 3.).collect::<Vec<_>>();
            let result = run_static_metal(&g, &[&x, &w, &vec![0.5; n]])?;
            assert_eq!(result.len(), 30 * n);
            for (i, &v) in result.iter().enumerate() {
                let expected = 0.5
                    + (0..3)
                        .map(|k| {
                            x[i / n / 5 * 15 + k * 5 + i / n % 5]
                                * w[if trans_b {
                                    i % n * 3 + k
                                } else {
                                    k * n + i % n
                                }]
                        })
                        .sum::<f32>();
                assert_eq!(v, expected, "lane {i}, n={n}, transB={trans_b}");
            }
        }
    }
    Ok(())
}

pub(super) fn batched_affine(trans_b: bool, bias_width: usize, version: u64) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", version);
    let x = g.create_value(DataType::Float32, static_shape([2, 3, 4]));
    let w = g.create_value(
        DataType::Float32,
        static_shape(if trans_b { [5, 4] } else { [4, 5] }),
    );
    let c = g.create_value(DataType::Float32, static_shape([bias_width]));
    let y = g.create_value(DataType::Float32, static_shape([2, 3, 5]));
    g.set_inputs(vec![x, w, c]);
    g.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(w), Some(c)], vec![y]);
    node.attributes
        .insert("transB".into(), Attribute::Int(i64::from(trans_b)));
    g.insert_node(node);
    g
}

#[test]
fn batched_affine_requires_nd_gemm_and_compatible_bias() {
    for trans in [false, true] {
        assert!(admits_source(&batched_affine(trans, 5, 29)));
        assert!(!admits_source(&batched_affine(trans, 4, 29)));
        assert!(!admits_source(&batched_affine(trans, 5, 28)));
        let mut g = batched_affine(trans, 5, 29);
        let x = g.inputs()[0];
        let y = g.outputs()[0];
        let batch = nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0));
        let dim = nxrt_ir::Dim::Static;
        g.value_mut(x).set_shape(vec![batch, dim(3), dim(4)]);
        g.value_mut(y).set_shape(vec![batch, dim(3), dim(5)]);
        assert!(admits_source(&g));
        g.value_mut(x).set_shape(vec![batch, dim(3), dim(7)]);
        assert!(!admits_source(&g));
        let rows = dim(i32::MAX as usize / 5 + 1);
        g.value_mut(x).set_shape(vec![batch, rows, dim(4)]);
        g.value_mut(y).set_shape(vec![batch, rows, dim(5)]);
        assert!(!admits_source(&g));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_general_gemm_uses_device_primitives() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    // Include vector promotion, nontrivial batch axes, a per-row bias
    // and a broadcast crossing folded axes. No CPU provider is attached.
    for (input, output, bias, trans_a) in [
        (vec![4], vec![5], vec![5], false),
        (vec![2, 3, 2, 4], vec![2, 3, 2, 5], vec![1, 3, 2, 1], false),
        (
            vec![2, 3, 2, 4, 2],
            vec![2, 3, 2, 2, 5],
            vec![2, 3, 1, 1, 5],
            true,
        ),
    ] {
        for trans_b in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let x = g.create_value(DataType::Float32, static_shape(input.clone()));
            let w = g.create_value(
                DataType::Float32,
                static_shape(if trans_b { [5, 4] } else { [4, 5] }),
            );
            let c = g.create_value(DataType::Float32, static_shape(bias.clone()));
            let y = g.create_value(DataType::Float32, static_shape(output.clone()));
            g.set_inputs(vec![x, w, c]);
            g.set_outputs(vec![y]);
            let mut node = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(w), Some(c)], vec![y]);
            for (name, attr) in [
                ("alpha", Attribute::Float(0.5)),
                ("beta", Attribute::Float(-2.)),
                ("transA", Attribute::Int(trans_a.into())),
                ("transB", Attribute::Int(trans_b.into())),
            ] {
                node.attributes.insert(name.into(), attr);
            }
            g.insert_node(node);
            let values = |len: usize| (0..len).map(|i| i as f32 - 5.).collect::<Vec<_>>();
            let x = values(input.iter().product());
            let w = values(20);
            let c = values(bias.iter().product());
            let result = run_static_metal(&g, &[&x, &w, &c])?;
            assert_eq!(result.len(), output.iter().product::<usize>());
            for (i, &v) in result.iter().enumerate() {
                let row = i / 5;
                let dot = (0..4)
                    .map(|k| {
                        let a = if trans_a {
                            row / 2 * 8 + k * 2 + row % 2
                        } else {
                            row * 4 + k
                        };
                        x[a] * w[if trans_b {
                            i % 5 * 4 + k
                        } else {
                            k * 5 + i % 5
                        }]
                    })
                    .sum::<f32>();
                let offset = match input.len() {
                    1 => i,
                    4 => row % 6,
                    _ => row / 4 * 5 + i % 5,
                };
                assert_eq!(v, dot * 0.5 - 2. * c[offset], "input={input:?} lane={i}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_batched_affine_preserves_rows_and_bias() -> anyhow::Result<()> {
    for trans in [false, true] {
        let g = batched_affine(trans, 5, 29);
        let x: Vec<_> = (0..24).map(|i| i as f32 - 5.).collect();
        let w: Vec<_> = (0..20).map(|i| i as f32 - 8.).collect();
        let bias = [1., 2., 3., 4., 5.];
        let result = run_static_metal(&g, &[&x, &w, &bias])?;
        assert_eq!(result.len(), 30);
        for (i, &v) in result.iter().enumerate() {
            let reference = bias[i % 5]
                + (0..4)
                    .map(|k| {
                        x[i / 5 * 4 + k]
                            * w[if trans {
                                (i % 5) * 4 + k
                            } else {
                                k * 5 + i % 5
                            }]
                    })
                    .sum::<f32>();
            assert_eq!(v, reference, "lane {i}, transB={trans}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_direct_gemm_preserves_batch_axes() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    for explicit in [false, true] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([2, 3, 4]));
        let w = g.create_value(DataType::Float32, static_shape([4, 5]));
        let y = g.create_value(DataType::Float32, static_shape([2, 3, 5]));
        g.set_inputs(vec![x, w]);
        g.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "Gemm", vec![Some(x), Some(w)], vec![y]);
        node.attributes
            .insert("alpha".into(), Attribute::Float(2.0));
        assert!(!direct_gemm(&g, &node));
        node.attributes.clear();
        if explicit {
            node.attributes.insert("transB".into(), Attribute::Int(0));
        }
        g.insert_node(node);
        let input: Vec<_> = (0..24).map(|i| i as f32).collect();
        let weights: Vec<_> = (0..20).map(|i| i as f32).collect();
        let actual = run_static_metal(&g, &[&input, &weights])?;
        for (i, value) in actual.iter().enumerate() {
            let reference: f32 = (0..4)
                .map(|k| input[i / 5 * 4 + k] * weights[k * 5 + i % 5])
                .sum();
            assert_eq!(*value, reference);
        }
    }
    Ok(())
}

pub(super) fn packed_nearest_graph(dtype: DataType) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_value(dtype, static_shape([3, 5]));
    let y = graph.create_value(dtype, static_shape([3, 15]));
    let sizes = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_initializer(
        sizes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 15i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let mut node = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(x), None, None, Some(sizes)],
        vec![y],
    );
    node.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1]));
    graph.insert_node(node);
    graph.add_input(x);
    graph.add_output(y);
    graph
}

#[test]
fn symbolic_half_projection_swish_and_resize_stay_in_one_graph() {
    use nxrt_ir::{Attribute, Dim, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let batch = Dim::Symbolic(g.intern_symbol("batch"));
    let dims = |width| vec![batch, Dim::Static(4), Dim::Static(width)];
    let x = g.create_value(DataType::Float16, dims(6));
    let w = g.create_value(DataType::Float16, static_shape([6, 8]));
    let [y, z] = std::array::from_fn(|_| g.create_value(DataType::Float16, dims(8)));
    let out = g.create_value(DataType::Float16, dims(16));
    let sizes = g.create_value(DataType::Int64, static_shape([1]));
    g.set_initializer(
        sizes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 16i64.to_le_bytes().to_vec()).into(),
        ),
    );
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![out]);
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    g.insert_node(Node::new(NodeId(1), "Swish", vec![Some(y)], vec![z]));
    let mut resize = Node::new(
        NodeId(2),
        "Resize",
        vec![Some(z), None, None, Some(sizes)],
        vec![out],
    );
    resize
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![-1]));
    g.insert_node(resize);
    assert!(admits_source(&g), "{}", diagnose_source_rejection(&g));
    assert!(admits_default_whole_partition(&g, true));
}
