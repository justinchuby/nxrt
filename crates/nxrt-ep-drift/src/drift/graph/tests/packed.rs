use super::*;

#[cfg(target_os = "macos")]
#[test]
fn concrete_group_swish_uses_one_shader_without_partition_rewrites() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    for residual in [None, Some(1), Some(16385)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let mut port = |shape: &[usize]| {
            g.create_value(DataType::Float16, static_shape(shape.iter().copied()))
        };
        let [x, sum, mid, y] = std::array::from_fn(|_| port(&[2, 4, 16385]));
        let [gamma, beta] = std::array::from_fn(|_| port(&[4]));
        g.set_inputs(vec![x, gamma, beta]);
        let activation = if let Some(width) = residual {
            let r = g.create_value(DataType::Float16, static_shape([2, 4, width]));
            g.add_input(r);
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(x), Some(r)],
                vec![sum],
            ));
            sum
        } else {
            x
        };
        let mut norm = Node::new(
            NodeId(1),
            "GroupNormalization",
            vec![Some(activation), Some(gamma), Some(beta)],
            vec![mid],
        );
        norm.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        g.insert_node(norm);
        g.insert_node(Node::new(NodeId(2), "Swish", vec![Some(mid)], vec![y]));
        g.add_output(y);
        crate::drift::tests::assert_single_shader(&g)?;
        if residual == Some(1) {
            let add = g.value(sum).producer().unwrap();
            let rhs = g.node(add).inputs()[1];
            g.replace_input(add, 0, rhs);
            g.replace_input(add, 1, Some(x));
            crate::drift::tests::assert_single_shader(&g)?;
        }
    }
    Ok(())
}

#[test]
fn packed_group_requires_even_rows_and_float_statistics() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        // One channel per group can still fill complete packed words.
        for (shape, accepted) in [([2, 4, 3, 2], true), ([2, 4, 3, 3], false)] {
            let mut g = group_graph(dtype, &shape, 1e-5);
            g.node_mut(NodeId(0))
                .attributes_mut()
                .insert("num_groups".into(), nxrt_ir::Attribute::Int(4));
            assert_eq!(admits_source(&g), accepted, "{dtype:?} {shape:?}");
        }
        let mut g = normalized_conv(dtype, false);
        assert!(admits_source(&g));
        assert!(admits_source(&normalized_conv(dtype, true)));
        for (attr, v) in [("num_groups", 8), ("stash_type", 10)] {
            let n = g
                .nodes()
                .values()
                .find(|n| n.op_type == "GroupNormalization")
                .unwrap()
                .id();
            let mut node = g.node_mut(n);
            let attrs = node.attributes_mut();
            attrs.insert("num_groups".into(), nxrt_ir::Attribute::Int(4));
            attrs.insert(attr.into(), nxrt_ir::Attribute::Int(v));
            assert!(!admits_source(&g));
        }
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_group_conv_keeps_per_batch_conditioning() -> anyhow::Result<()> {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let bits = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits()
            } else {
                half::bf16::from_f32(v).to_bits()
            }
        };
        let w = [bits(1.); 8];
        let bias = [bits(0.); 8];
        let eye: Vec<_> = (0..64)
            .map(|i| bits(if i % 9 == 0 { 1. } else { 0. }))
            .collect();
        let offsets: Vec<_> = (0..16)
            .map(|i| {
                bits(if i < 8 {
                    0.
                } else if i % 2 == 0 {
                    3.
                } else {
                    -3.
                })
            })
            .collect();
        let x: Vec<_> = (0..272)
            .map(|i| bits(if i / 17 % 2 == 0 { -1. } else { 1. }))
            .collect();
        for gated in [false, true] {
            let g = normalized_conv(dtype, gated);
            let g = if gated {
                let reloaded = crate::drift::rewrite::reload(g);
                assert!(
                    reloaded
                        .nodes()
                        .values()
                        .any(|n| n.op_type == crate::layer_normalization::GROUP_SWISH)
                );
                reloaded
            } else {
                g
            };
            let mut args = vec![x.as_slice(), &w, &bias, &eye];
            if gated {
                args.push(&offsets);
            }
            let result = run_typed_metal(&g, &args, dtype, 0xdead)?;
            for (i, &v) in result.iter().enumerate() {
                let sign = if (i / 17 % 2 == 0) ^ (gated && i >= 136) {
                    -1f32
                } else {
                    1.
                };
                let expected = if gated {
                    sign / (1. + (-sign).exp())
                } else {
                    sign
                };
                assert_eq!(v, bits(expected), "{dtype:?} gated={gated} lane={i}");
            }
        }
    }
    Ok(())
}

fn packed_residual_conv(dtype: DataType, shape: &[usize], bias: bool) -> Graph {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, skip, h, y] =
        std::array::from_fn(|_| g.create_value(dtype, static_shape(shape.iter().copied())));
    let w = g.create_value(
        dtype,
        static_shape(
            [8, 8]
                .into_iter()
                .chain(std::iter::repeat_n(1, shape.len() - 2)),
        ),
    );
    let mut inputs = vec![x, w];
    if bias {
        inputs.push(g.create_value(dtype, static_shape([8])));
    }
    g.insert_node(Node::new(
        NodeId(0),
        "Conv",
        inputs.iter().copied().map(Some).collect(),
        vec![h],
    ));
    g.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(h), Some(skip)],
        vec![y],
    ));
    inputs.push(skip);
    g.set_inputs(inputs);
    g.set_outputs(vec![y]);
    g
}

fn odd_channel_conv(dtype: DataType, width: nxrt_ir::Dim) -> Graph {
    use nxrt_ir::{Dim::Static, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(dtype, vec![Static(1), Static(9), Static(3), width]);
    let w = g.create_value(dtype, static_shape([8, 9, 1, 1]));
    let y = g.create_value(dtype, vec![Static(1), Static(8), Static(3), width]);
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "Conv",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    g
}

#[test]
fn symbolic_packed_conv_accepts_odd_input_channels() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let g = odd_channel_conv(dtype, nxrt_ir::Dim::Symbolic(nxrt_ir::SymbolId(0)));
        assert!(admits_source(&g));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_conv_reads_last_input_half() -> anyhow::Result<()> {
    for (dtype, one) in [(DataType::Float16, 0x3c00u16), (DataType::BFloat16, 0x3f80)] {
        for width in [5, 8] {
            let g = odd_channel_conv(dtype, nxrt_ir::Dim::Static(width));
            let plane = 3 * width;
            let mut x = vec![0; 9 * plane];
            x[9 * plane - 1] = one;
            let mut w = [0; 8 * 9];
            w[8] = one;
            let mut expected = vec![0; 8 * plane];
            expected[plane - 1] = one;
            assert_eq!(run_typed_metal(&g, &[&x, &w], dtype, 0xdead)?, expected);
        }
    }
    Ok(())
}

#[test]
fn packed_convolution_checks_filter_type_and_groups() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = packed_residual_conv(dtype, &[2, 8, 3, 12], true);
        assert!(admits_source(&g));
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("group".into(), nxrt_ir::Attribute::Int(2));
        assert!(!admits_source(&g));
        g.node_mut(NodeId(0)).attributes_mut().clear();
        let w = g.inputs()[1];
        g.value_mut(w).set_dtype(DataType::Float32);
        assert!(!admits_source(&g));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_conv_residual_preserves_rounding() -> anyhow::Result<()> {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let bits = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits()
            } else {
                half::bf16::from_f32(v).to_bits()
            }
        };
        let round = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_f32()
            } else {
                half::bf16::from_f32(v).to_f32()
            }
        };
        let eye: Vec<_> = (0..64)
            .map(|i| bits(if i % 9 == 0 { 1. } else { 0. }))
            .collect();
        for (shape, bias) in [
            (vec![2, 8, 35], false),
            (vec![2, 8, 3, 16], true),
            (vec![2, 8, 3, 9], true),
        ] {
            let g = packed_residual_conv(dtype, &shape, bias);
            let data: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|i| round((i % 13) as f32 * 0.25))
                .collect();
            let x: Vec<_> = data.iter().copied().map(bits).collect();
            let offset = [bits(0.03173); 8];
            let skip = vec![bits(-1.); x.len()];
            let mut args = vec![x.as_slice(), eye.as_slice()];
            if bias {
                args.push(&offset);
            }
            args.push(skip.as_slice());
            let actual = run_typed_metal(&g, &args, dtype, 0xdead)?;
            let expected = data
                .iter()
                .map(|&v| bits(round(v + if bias { round(0.03173) } else { 0. }) - 1.))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{shape:?} {dtype:?}");
        }
    }
    Ok(())
}

fn packed_add_graph(dtype: DataType, shapes: [nxrt_ir::Shape; 3]) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [a, b, y] = shapes.map(|shape| g.create_value(dtype, shape));
    g.set_inputs(vec![a, b]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![y]));
    g
}

#[test]
fn packed_arithmetic_preserves_add_only_fusion_guards() {
    use nxrt_ir::static_shape;
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = packed_add_graph(
            dtype,
            [
                static_shape([3, 5]),
                static_shape([5]),
                static_shape([3, 5]),
            ],
        );
        for (op, code) in [
            ("Add", crate::ADD_CODE),
            ("Sub", crate::SUB_CODE),
            ("Mul", crate::MUL_CODE),
        ] {
            g.node_mut(NodeId(0)).set_op_type(op);
            let n = g.node(NodeId(0));
            assert_eq!(
                crate::elementwise::narrow_binary_code(n, &g, 29),
                Some(code)
            );
            assert_eq!(
                crate::elementwise::narrow_add_ports(n, &g, 29).is_some(),
                op == "Add"
            );
            assert!(admits_source(&g));
        }
    }
}

#[test]
fn packed_add_accepts_proven_symbolic_extents() {
    use nxrt_ir::{
        Dim::{Static, Symbolic},
        SymbolId,
    };
    let m = Symbolic(SymbolId(0));
    let n = Symbolic(SymbolId(1));
    let full = vec![m, n, Static(5)];
    for dt in [DataType::Float16, DataType::BFloat16] {
        for rhs in [full.clone(), vec![Static(5)], vec![m, Static(1), Static(5)]] {
            assert!(admits_source(&packed_add_graph(
                dt,
                [full.clone(), rhs, full.clone()]
            )));
        }
        for rhs in [vec![n, m, Static(5)], vec![Static(4)]] {
            assert!(!admits_source(&packed_add_graph(
                dt,
                [full.clone(), rhs, full.clone()]
            )));
        }
        assert!(!admits_source(&packed_add_graph(
            dt,
            [
                vec![Static(1), Static(5)],
                vec![Static(5)],
                vec![m, Static(5)]
            ]
        )));
    }
}

#[test]
fn packed_temporaries_defer_only_unbound_dimensions() {
    use nxrt_ir::{
        Attribute,
        Dim::{Static, Symbolic},
    };
    for dt in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let rows = Symbolic(g.intern_symbol("rows"));
        let inferred = Symbolic(g.intern_symbol("inferred"));
        let merged = Symbolic(g.intern_symbol("merged"));
        let channels = Symbolic(g.intern_symbol("channels"));
        let x = g.create_value(dt, vec![rows, Static(4), Static(8)]);
        let rhs = g.create_value(dt, vec![rows, Static(4), Static(1)]);
        let view = g.create_value(dt, vec![inferred, Static(4), Static(1)]);
        let sum = g.create_value(dt, vec![merged, Static(4), Static(8)]);
        let hidden = g.create_value(dt, vec![merged, channels, Static(8)]);
        let [scale, bias] = std::array::from_fn(|_| g.create_value(dt, vec![Static(4)]));
        let result = g.create_value(dt, vec![merged, Static(4), Static(8)]);
        g.set_inputs(vec![x, rhs, scale, bias]);
        g.set_outputs(vec![result]);
        g.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(rhs)],
            vec![view],
        ));
        g.insert_node(Node::new(
            NodeId(1),
            "Add",
            vec![Some(x), Some(view)],
            vec![sum],
        ));
        g.insert_node(Node::new(
            NodeId(2),
            "Identity",
            vec![Some(sum)],
            vec![hidden],
        ));
        let mut norm = Node::new(
            NodeId(3),
            "GroupNormalization",
            vec![Some(hidden), Some(scale), Some(bias)],
            vec![result],
        );
        norm.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        g.insert_node(norm);
        assert!(admits_source(&g));
        g.value_mut(bias).set_shape(vec![Static(8)]);
        assert!(!admits_source(&g));
        g.value_mut(bias).set_shape(vec![Static(4)]);
        g.add_output(hidden);
        assert!(!admits_source(&g));
        g.set_outputs(vec![result, sum]);
        assert!(!admits_source(&g));
    }
}

#[test]
fn packed_add_accepts_only_unbound_intermediate_result_symbols() {
    use nxrt_ir::Dim::{Static, Symbolic};
    for dt in [DataType::Float16, DataType::BFloat16] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let rows = Symbolic(graph.intern_symbol("rows"));
        let inferred = Symbolic(graph.intern_symbol("inferred_rows"));
        let data = graph.create_value(dt, vec![Static(1), rows, Static(16)]);
        let bias = graph.create_value(dt, vec![Static(16)]);
        let sum = graph.create_value(dt, vec![Static(1), inferred, Static(16)]);
        graph.set_inputs(vec![data, bias]);
        graph.set_outputs(vec![sum]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(data), Some(bias)],
            vec![sum],
        ));
        assert!(!admits_source(&graph));

        let output = graph.create_value(dt, vec![Static(1), rows, Static(16)]);
        graph.set_outputs(vec![output]);
        graph.insert_node(Node::new(
            NodeId(1),
            "Identity",
            vec![Some(sum)],
            vec![output],
        ));
        assert!(admits_source(&graph));
        let extra = graph.create_value(dt, vec![inferred]);
        graph.set_inputs(vec![data, bias, extra]);
        assert!(!admits_source(&graph));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn packed_residual_and_bias_use_one_shader() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    for dt in [DataType::Float16, DataType::BFloat16] {
        let x = static_shape([1, 3, 7]);
        for rhs in [x.clone(), static_shape([7]), static_shape([])] {
            let graph = packed_add_graph(dt, [x.clone(), rhs, x.clone()]);
            crate::drift::tests::assert_single_shader(&graph)?;
        }
    }
    Ok(())
}

#[test]
fn packed_add_vectorizes_only_complete_metal_half_slices() {
    use crate::region::{builder::WordFormat, word_cast_shader::packed_binary};
    for (lhs, rhs, aligned) in [
        ([3, 2, 8], [1, 2, 8], true),
        ([3, 2, 8], [3, 2, 8], true),
        ([1, 2, 1], [3, 2, 8], true),
        ([3, 2, 8], [1, 2, 1], true),
        ([3, 2, 1], [1, 2, 1], false),
        ([1, 2, 1], [3, 2, 12], false),
        ([3, 2, 12], [1, 2, 12], false),
    ] {
        let shape = crate::broadcast_shape(&[lhs, rhs]).unwrap();
        for format in [WordFormat::Float16, WordFormat::BFloat16] {
            let (grid, portable) = packed_binary(&shape, format, false, crate::ADD_CODE).unwrap();
            let (actual, code) = packed_binary(&shape, format, true, crate::ADD_CODE).unwrap();
            assert_eq!(actual, grid);
            assert_eq!(code != portable, aligned && format == WordFormat::Float16);
        }
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_add_broadcasts_without_widened_buffers() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    for dt in [DataType::Float16, DataType::BFloat16] {
        let encode = |x| {
            if dt == DataType::Float16 {
                half::f16::from_f32(x).to_bits()
            } else {
                half::bf16::from_f32(x).to_bits()
            }
        };
        let mut expand = Graph::new();
        expand.set_opset_import("", 29);
        let x = expand.create_value(dt, static_shape([1, 3]));
        let dims = expand.create_value(DataType::Int64, static_shape([3]));
        expand.set_initializer(
            dims,
            nxrt_ir::WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Int64,
                    vec![3],
                    [3i64, 5, 1]
                        .into_iter()
                        .flat_map(i64::to_le_bytes)
                        .collect(),
                )
                .into(),
            ),
        );
        let y = expand.create_value(dt, static_shape([3, 5, 3]));
        expand.set_inputs(vec![x]);
        expand.set_outputs(vec![y]);
        expand.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(x), Some(dims)],
            vec![y],
        ));
        let raw = [0x8000u16, 0x7fc1, 1];
        assert_eq!(
            run_typed_metal(&expand, &[&raw], dt, 0xdead)?,
            raw.repeat(15)
        );
        // Cross a packed source boundary and reuse each scalar across
        // multiple slices. Subtraction distinguishes the input order.
        for reverse in [false, true] {
            let x = static_shape([2, 3, 5, 16]);
            let y = static_shape([2, 1, 5, 1]);
            let shapes = if reverse {
                [y, x.clone(), x]
            } else {
                [x.clone(), y, x]
            };
            let mut g = packed_add_graph(dt, shapes);
            let input = (0..480)
                .map(|i| encode((i % 17) as f32 - 8.))
                .collect::<Vec<_>>();
            let bias = (0..10).map(|i| encode(i as f32 - 4.5)).collect::<Vec<_>>();
            let feeds = if reverse {
                [&bias[..], &input[..]]
            } else {
                [&input[..], &bias[..]]
            };
            for op in ["Add", "Mul", "Sub"] {
                g.node_mut(NodeId(0)).set_op_type(op);
                let output = run_typed_metal(&g, &feeds, dt, 0xdead)?;
                assert_eq!(output.len(), input.len());
                for (i, actual) in output.into_iter().enumerate() {
                    let a = (i % 17) as f32 - 8.;
                    let b = (i / 240 * 5 + i / 16 % 5) as f32 - 4.5;
                    let expected = match op {
                        "Mul" => a * b,
                        "Sub" if reverse => b - a,
                        "Sub" => a - b,
                        _ => a + b,
                    };
                    assert_eq!(
                        actual,
                        encode(expected),
                        "{dt:?} {op} reverse={reverse} lane {i}"
                    );
                }
            }
        }
        for rows in [1, 3, 4097] {
            let x = static_shape([rows, 1, 5]);
            let y = static_shape([1, 3, 1]);
            let out = static_shape([rows, 3, 5]);
            let mut g = packed_add_graph(dt, [x, y, out]);
            let left = (0..rows * 5)
                .map(|i| encode((i % 17) as f32 - 8.))
                .collect::<Vec<_>>();
            let rhs = [0.5, -2., 0.00390625];
            let right = rhs.map(encode);
            for op in ["Add", "Mul", "Sub"] {
                g.node_mut(NodeId(0)).set_op_type(op);
                let actual = run_typed_metal(&g, &[&left, &right], dt, 0xdead)?;
                for (i, &value) in actual.iter().enumerate() {
                    let source = i / 15 * 5 + i % 5;
                    let a = (source % 17) as f32 - 8.;
                    let b = rhs[i / 5 % 3];
                    let expected = encode(match op {
                        "Mul" => a * b,
                        "Sub" => a - b,
                        _ => a + b,
                    });
                    assert_eq!(value, expected, "{dt:?} {op} row count {rows} lane {i}");
                }
            }
        }
    }
    // Every half encoding, including signed zero, subnormals and ties.
    // Broadcast independently on both outer axes and cross grid rows.
    use half::f16;
    let x = static_shape([8192, 1, 8]);
    let bias = static_shape([1, 3, 8]);
    let out = static_shape([8192, 3, 8]);
    let dt = DataType::Float16;
    let g = packed_add_graph(dt, [x, bias, out]);
    let left = (0..=u16::MAX).collect::<Vec<_>>();
    let right = [0x8000u16, 1, 0x8001, 0x1000, 0x9000, 0x3c00, 0x7bff, 0xfbff]
        .into_iter()
        .flat_map(|v| [v; 3])
        .collect::<Vec<_>>();
    let actual = run_typed_metal(&g, &[&left, &right], dt, 0xdead)?;
    assert_eq!(actual.len(), 8192 * 3 * 8);
    for (i, &bits) in actual.iter().enumerate() {
        let x = f16::from_bits(left[i / 24 * 8 + i % 8]);
        let y = f16::from_bits(right[i % 24]);
        let expected = f16::from_f32(x.to_f32() + y.to_f32());
        if expected.is_nan() {
            assert!(f16::from_bits(bits).is_nan());
        } else {
            assert_eq!(bits, expected.to_bits(), "half add at {i}: {x} + {y}");
        }
    }
    Ok(())
}

#[test]
fn narrow_add_uses_whole_graph_only_for_a_proven_nonempty_broadcast() {
    use nxrt_ir::{Dim, static_shape};

    for (symbolic, whole) in [(false, true), (true, false)] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        let width = if symbolic {
            Dim::Symbolic(graph.intern_symbol("width"))
        } else {
            Dim::Static(1)
        };
        let dtype = DataType::Float16;
        let left = graph.create_named_value("left", dtype, vec![Dim::Static(2), width]);
        let right = graph.create_named_value("right", dtype, static_shape([1, 3]));
        let output = graph.create_named_value("output", dtype, static_shape([2, 3]));
        graph.set_inputs(vec![left, right]);
        graph.set_outputs(vec![output]);
        let id = NodeId(0);
        graph.insert_node(Node::new(
            id,
            "Add",
            vec![Some(left), Some(right)],
            vec![output],
        ));
        assert_eq!(
            crate::elementwise::narrow_binary_code(graph.node(id), &graph, 13),
            Some(crate::ADD_CODE)
        );
        assert_eq!(admits_source(&graph), whole);
    }
}

#[test]
fn standalone_value_sized_range_does_not_take_shape_specialization() {
    use nxrt_ir::{Dim, TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let start = graph.create_named_value("start", DataType::Int64, vec![]);
    let limit = graph.create_named_value("limit", DataType::Int64, vec![]);
    let delta = graph.create_named_value("delta", DataType::Int64, vec![]);
    let length = Dim::Symbolic(graph.intern_symbol("length"));
    let output = graph.create_named_value("output", DataType::Int64, vec![length]);
    graph.set_inputs(vec![start, limit, delta]);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Range",
        vec![Some(start), Some(limit), Some(delta)],
        vec![output],
    ));
    assert!(!admits_source(&graph));

    for (id, value) in [(start, 0_i64), (delta, 2)] {
        graph.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![], value.to_le_bytes().to_vec()).into(),
            ),
        );
    }
    let source_length = Dim::Symbolic(graph.intern_symbol("source_length"));
    let input = graph.create_named_value("x", DataType::Float32, vec![source_length]);
    let shape = graph.create_value(DataType::Int64, static_shape([1]));
    graph.set_inputs(vec![input]);
    graph.insert_node(Node::new(
        NodeId(1),
        "Shape",
        vec![Some(input)],
        vec![shape],
    ));
    let mut reduction = Node::new(NodeId(2), "ReduceMax", vec![Some(shape)], vec![limit]);
    reduction
        .attributes
        .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
    graph.insert_node(reduction);
    graph.validate().unwrap();
    assert!(admits_source(&graph), "retain shape-derived specialization");
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_swish_matches_intermediate_rounding() -> anyhow::Result<()> {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let encode = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits()
            } else {
                half::bf16::from_f32(v).to_bits()
            }
        };
        let decode = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_bits(v).to_f32()
            } else {
                half::bf16::from_bits(v).to_f32()
            }
        };
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let count = 8195;
        let [x, y] =
            std::array::from_fn(|_| graph.create_value(dtype, nxrt_ir::static_shape([count])));
        graph.add_input(x);
        graph.add_output(y);
        let alpha = -1.7033_f32;
        let mut node = Node::new(NodeId(0), "Swish", vec![Some(x)], vec![y]);
        node.attributes
            .insert("alpha".into(), nxrt_ir::Attribute::Float(alpha));
        graph.insert_node(node);
        let data = (0..count)
            .map(|i| encode(((i % 257) as f32 - 128.) / 16.))
            .collect::<Vec<_>>();
        let out = run_typed_metal(&graph, &[&data], dtype, 0xdead)?;
        let round = |v| decode(encode(v));
        for (bits, actual) in data.into_iter().zip(out) {
            let value = decode(bits);
            let z = round(round(alpha) * value);
            let e = (-z.abs()).exp();
            let gate = (if z < 0. { e } else { 1. }) / (1. + e);
            assert_eq!(actual, encode(value * round(gate)), "{dtype:?} x={value}");
        }
    }
    Ok(())
}

fn routed_bank_graph(dtype: DataType, transposed: bool, k: usize, n: usize) -> (Graph, ValueId) {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = if transposed { [2, n, k] } else { [2, k, n] };
    let x = g.create_value(DataType::Float32, static_shape([2, k]));
    let raw = g.create_value(dtype, static_shape(shape));
    let bank = g.create_value(DataType::Float32, static_shape(shape));
    let ids = g.create_value(DataType::Int64, static_shape([2, 2]));
    let y = g.create_value(DataType::Float32, static_shape([2, 2, n]));
    g.set_inputs(vec![x, raw, ids]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![bank]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Float32.to_onnx().into()),
    );
    g.insert_node(cast);
    let mut projection = Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(bank), Some(ids)],
        vec![y],
    );
    projection
        .attributes
        .insert("transB".into(), Attribute::Int(i64::from(transposed)));
    g.insert_node(projection);
    g.set_outputs(vec![y]);
    (g, bank)
}

#[test]
fn routed_bank_requires_exclusive_weight_uses() {
    let (mut g, bank) = routed_bank_graph(DataType::BFloat16, true, 264, 4);
    let y = g.outputs()[0];
    assert_eq!(
        plan::grouped_bank_casts(&g).get(&bank),
        Some(&g.inputs()[1])
    );
    g.add_output(bank);
    assert!(plan::grouped_bank_casts(&g).is_empty());
    let copy = g.create_value(DataType::Float32, nxrt_ir::static_shape([2, 4, 264]));
    g.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(bank)],
        vec![copy],
    ));
    g.set_outputs(vec![y, copy]);
    assert!(plan::grouped_bank_casts(&g).is_empty());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_routed_half_banks_match_scalar() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let path = std::env::var_os(crate::BACKEND_PATH).unwrap();
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for (dtype, transposed, k, n) in [
        (DataType::BFloat16, true, 264, 8),
        (DataType::BFloat16, false, 13, 3),
        (DataType::Float16, true, 17, 5),
    ] {
        let (g, _) = routed_bank_graph(dtype, transposed, k, n);
        let kernel = prepare(backend.primitive_api.clone(), &g)?;
        let cpu = DeviceId::cpu();
        let x: Vec<f32> = (0..2 * k).map(|i| (i % 17) as f32 - 8.).collect();
        let values = [-2., -1., 0., 1., 2.];
        let bits = if dtype == DataType::BFloat16 {
            [0xc000u16, 0xbf80, 0, 0x3f80, 0x4000]
        } else {
            [0xc000, 0xbc00, 0, 0x3c00, 0x4000]
        };
        let weights: Vec<_> = (0..2 * k * n).map(|i| bits[i % 5]).collect();
        let (h, w) = if transposed { (n, k) } else { (k, n) };
        for ids in [[1i64, 0, 0, 1], [0, 0, 1, 1]] {
            let mut out = vec![f32::NAN; 4 * n];
            kernel.execute(
                &[
                    TensorView::new(
                        DevicePtr(x.as_ptr().cast()),
                        DataType::Float32,
                        &[2, k],
                        &[k as i64, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(weights.as_ptr().cast()),
                        dtype,
                        &[2, h, w],
                        &[(k * n) as i64, w as i64, 1],
                        cpu,
                    ),
                    TensorView::new(
                        DevicePtr(ids.as_ptr().cast()),
                        DataType::Int64,
                        &[2, 2],
                        &[2, 1],
                        cpu,
                    ),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(out.as_mut_ptr().cast()),
                    DataType::Float32,
                    &[2, 2, n],
                    &[(2 * n) as i64, n as i64, 1],
                    cpu,
                )],
            )?;
            for (i, &actual) in out.iter().enumerate() {
                let route = i / n;
                let expected: f32 = (0..k)
                    .map(|j| {
                        let offset = ids[route] as usize * k * n
                            + if transposed {
                                (i % n) * k + j
                            } else {
                                j * n + i % n
                            };
                        x[route / 2 * k + j] * values[offset % 5]
                    })
                    .sum();
                assert_eq!(actual, expected, "{dtype:?} {i}");
            }
        }
    }
    Ok(())
}
