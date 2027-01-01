use super::*;

fn three_tap_filter_graph(channels: usize, outputs: usize) -> Graph {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [
        [2, channels, 5, 9],
        [outputs, channels, 3, 3],
        [2, outputs, 3, 7],
    ]
    .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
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
fn flat_filter_requires_private_complete_word_vectors() {
    let mut g = three_tap_filter_graph(12, 9);
    let w = g.inputs()[1];
    let port = dense_filter_port(&g, w).unwrap();
    assert_eq!(port.shape(), [1, 1, 1, 9 * 12 * 3 * 3]);
    assert!(direct_weight_layout(port.shape()));
    assert!(dense_filter_port(&g, g.inputs()[0]).is_none());
    g.add_output(w);
    assert!(dense_filter_port(&g, w).is_none());
    let g = three_tap_filter_graph(11, 9);
    assert!(dense_filter_port(&g, g.inputs()[1]).is_none());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_flat_float_filter_preserves_padded_edges_and_channel_tiles() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    // Cover every partial tile length, including groups that span several
    // horizontal fragments and a full 128-channel output tile.
    for (batch, height, width, outputs) in [
        (2, 1, 8, 32),
        (2, 2, 24, 64),
        (1, 3, 40, 32),
        (2, 5, 40, 64),
        (1, 64, 64, 128),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, w, y] = [
            [batch, 32, height, width],
            [outputs, 32, 3, 3],
            [batch, outputs, height, width],
        ]
        .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
        let bias = g.create_value(DataType::Float32, static_shape([outputs]));
        g.set_inputs(vec![x, w, bias]);
        g.set_outputs(vec![y]);
        let mut n = Node::new(
            NodeId(0),
            "Conv",
            vec![Some(x), Some(w), Some(bias)],
            vec![y],
        );
        n.attributes
            .insert("pads".into(), nxrt_ir::Attribute::Ints(vec![1; 4]));
        g.insert_node(n);
        let area = height * width;
        let x: Vec<_> = (0..batch * 32 * area)
            .map(|i| (i % 127) as f32 - 63.)
            .collect();
        let mut w = vec![0.; outputs * 32 * 9];
        let bias: Vec<_> = (0..outputs).map(|i| i as f32 * 0.25).collect();
        // Keep a low FP32 bit that narrowing the filter would lose.
        let gain = 1. + 1. / 8192.;
        for c in 0..outputs {
            w[(c * 32 + c % 32) * 9 + c % 9] = gain;
        }
        let out = run_static_metal(&g, &[&x, &w, &bias])?;
        assert_eq!(out.len(), batch * outputs * area);
        for (i, actual) in out.into_iter().enumerate() {
            let b = i / (outputs * area);
            let c = i / area % outputs;
            let iy = (i / width % height + c % 9 / 3).wrapping_sub(1);
            let ix = (i % width + c % 3).wrapping_sub(1);
            let value = if iy < height && ix < width {
                x[(b * 32 + c % 32) * area + iy * width + ix]
            } else {
                0.
            };
            assert_eq!(actual, value * gain + bias[c], "index={i}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_dense_filter_keeps_rows_and_channel_order() -> anyhow::Result<()> {
    // Include a filter with more than 65,535 rows as well as tail channels.
    for (channels, outputs) in [(12, 9), (128, 256)] {
        let g = three_tap_filter_graph(channels, outputs);
        let values = |n| {
            (0..n)
                .map(|i| (i * 17 % 41) as f32 - 20.)
                .collect::<Vec<_>>()
        };
        let x = values(2 * channels * 5 * 9);
        let w = values(outputs * channels * 3 * 3);
        let out = run_static_metal(&g, &[&x, &w])?;
        for (i, actual) in out.into_iter().enumerate() {
            let (b, c, y, col) = (
                i / (outputs * 3 * 7),
                i / (3 * 7) % outputs,
                i / 7 % 3,
                i % 7,
            );
            let mut expected = 0.;
            for k in 0..channels {
                for dy in 0..3 {
                    for dx in 0..3 {
                        expected += x[((b * channels + k) * 5 + y + dy) * 9 + col + dx]
                            * w[((c * channels + k) * 3 + dy) * 3 + dx];
                    }
                }
            }
            assert_eq!(actual, expected, "output {i}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_batched_convolution_preserves_tiles_and_tails() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    for (batch, channels, outputs, taps, stride, input_width) in [
        (1usize, 3, 35, 1, 1, 35),
        (2, 5, 35, 1, 1, 35),
        (1, 3, 35, 3, 1, 35),
        (2, 3, 35, 3, 1, 35),
        (2, 33, 35, 2, 1, 35),
        (1, 35, 35, 3, 2, 35),
        (2, 33, 35, 4, 2, 35),
        (1, 9, 35, 5, 1, 35),
        (2, 33, 128, 3, 1, 35),
        (2, 33, 128, 3, 1, 64),
    ] {
        let pad = taps / 2;
        let width = (input_width + 2 * pad - taps) / stride + 1;
        let row = 2 * width;
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shapes = [
            [batch, channels, 2, input_width],
            [outputs, channels, 1, taps],
            [batch, outputs, 2, width],
        ];
        let [x, w, y] = shapes.map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
        g.set_inputs(vec![x, w]);
        g.set_outputs(vec![y]);
        let mut conv = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w)], vec![y]);
        conv.attributes.insert(
            "pads".into(),
            Attribute::Ints(vec![0, pad as i64, 0, pad as i64]),
        );
        conv.attributes
            .insert("strides".into(), Attribute::Ints(vec![1, stride as i64]));
        g.insert_node(conv);
        assert_eq!(conv_matrix_port(&g, w).is_some(), taps == 1 && batch == 1);
        let data = [
            (0..batch * channels * 2 * input_width)
                .map(|i| (i % 19) as f32)
                .collect::<Vec<_>>(),
            (0..outputs * channels * taps)
                .map(|i| (i % 11) as f32 - 5.)
                .collect(),
        ];
        let result = run_static_metal(&g, &data.each_ref().map(Vec::as_slice))?;
        for (i, &actual) in result.iter().enumerate() {
            let b = i / (outputs * row);
            let c = i / row % outputs;
            let mut expected = 0.;
            for ic in 0..channels {
                for tap in 0..taps {
                    let ix = (i % width) * stride + tap;
                    if (pad..pad + input_width).contains(&ix) {
                        expected += data[0][(b * channels + ic) * 2 * input_width
                            + (i / width % 2) * input_width
                            + ix
                            - pad]
                            * data[1][(c * channels + ic) * taps + tap];
                    }
                }
            }
            assert_eq!(
                actual, expected,
                "batch {batch}, taps {taps}, stride {stride}, index {i}"
            );
        }
    }
    Ok(())
}

#[test]
fn batched_gather_nd_and_high_rank_pad_use_standalone_kernels() {
    use nxrt_ir::{Attribute, NodeId, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_value(DataType::Float32, static_shape([2, 3, 4, 5, 6]));
    let pads = graph.create_value(DataType::Int64, static_shape([10]));
    let out = graph.create_value(DataType::Float32, static_shape([2, 3, 4, 5, 8]));
    let pad = Node::new(NodeId(0), "Pad", vec![Some(x), Some(pads)], vec![out]);
    assert!(!admits_source_node(&graph, &pad, &OnceCell::new(), &|| {
        true
    }));
    let indices = graph.create_value(DataType::Int64, static_shape([2, 1]));
    let selected = graph.create_value(DataType::Float32, static_shape([2, 4, 5, 6]));
    let mut gather = Node::new(
        NodeId(1),
        "GatherND",
        vec![Some(x), Some(indices)],
        vec![selected],
    );
    gather
        .attributes
        .insert("batch_dims".into(), Attribute::Int(1));
    assert!(!admits_source_node(
        &graph,
        &gather,
        &OnceCell::new(),
        &|| true
    ));
}

fn indexed_video_pad(mode: &str) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([2, 2, 3, 2, 5]));
    let pads = g.create_value(DataType::Int64, static_shape([10]));
    let y = g.create_value(DataType::Float32, static_shape([2, 2, 4, 3, 5]));
    let extents = [0_i64, 0, 1, 0, -1, 0, 0, 0, 1, 1];
    g.set_initializer(
        pads,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![10],
                extents.into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut pad = Node::new(NodeId(0), "Pad", vec![Some(x), Some(pads)], vec![y]);
    pad.attributes
        .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
    g.insert_node(pad);
    g.add_input(x);
    g.add_output(y);
    g
}

fn symbolic_reflect_pad() -> Graph {
    use nxrt_ir::{Attribute, Dim, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let n = Dim::Symbolic(g.intern_symbol("samples"));
    let padded = Dim::Symbolic(g.intern_symbol("padded"));
    let x = g.create_value(DataType::Float32, vec![1.into(), 1.into(), n]);
    let y = g.create_value(DataType::Float32, vec![1.into(), 1.into(), padded]);
    let pads = g.create_value(DataType::Int64, static_shape([6]));
    let values = [0i64, 0, 2, 0, 0, 2];
    g.set_initializer(
        pads,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![6],
                values.into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut pad = Node::new(NodeId(0), "Pad", vec![Some(x), Some(pads)], vec![y]);
    pad.attributes
        .insert("mode".into(), Attribute::String(b"reflect".to_vec()));
    g.insert_node(pad);
    g.add_input(x);
    g.add_output(y);
    g
}

#[test]
fn symbolic_indexed_pad_requires_a_valid_concrete_plan_before_emission() {
    let mut graph = symbolic_reflect_pad();
    assert!(admits_source(&graph));
    let x = graph.inputs()[0];
    let y = graph.outputs()[0];
    assert!(matches!(
        indexed_pad_plan(&graph, graph.node(NodeId(0)), y, 29),
        Some(IndexedPad::Deferred)
    ));
    for (input, output, valid) in [(3, 7, true), (2, 6, false), (8, 11, false), (8, 12, true)] {
        graph
            .value_mut(x)
            .set_shape(nxrt_ir::static_shape([1, 1, input]));
        graph
            .value_mut(y)
            .set_shape(nxrt_ir::static_shape([1, 1, output]));
        assert_eq!(
            matches!(
                indexed_pad_plan(&graph, graph.node(NodeId(0)), y, 29),
                Some(IndexedPad::Concrete(..))
            ),
            valid
        );
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_symbolic_reflect_pad_alternates_widths() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = prepare(backend.primitive_api.clone(), &symbolic_reflect_pad())?;
    let cpu = DeviceId::cpu();
    for n in [3usize, 8, 3] {
        let x = (0..n).map(|v| v as f32).collect::<Vec<_>>();
        let mut y = vec![0f32; n + 4];
        kernel.execute(
            &[TensorView::new(
                DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                &[1, 1, n],
                &[n as i64, n as i64, 1],
                cpu,
            )],
            &mut [TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 1, n + 4],
                &[n as i64 + 4, n as i64 + 4, 1],
                cpu,
            )],
        )?;
        assert_eq!(&y[..2], &[2., 1.]);
        assert_eq!(&y[2..n + 2], x);
        assert_eq!(&y[n + 2..], &[x[n - 2], x[n - 3]]);
    }
    Ok(())
}

#[test]
fn indexed_pad_requires_known_mode() {
    for mode in ["edge", "reflect", "wrap", "unknown"] {
        let g = indexed_video_pad(mode);
        assert_eq!(admits_source(&g), mode != "unknown");
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_indexed_pad_preserves_high_rank_crops_and_channel_tails() -> anyhow::Result<()> {
    let data = (0..120).map(|i| i as f32).collect::<Vec<_>>();
    for (mode, front, bottom, last) in [("edge", 0, 1, 4), ("reflect", 1, 0, 3), ("wrap", 2, 0, 1)]
    {
        let result = run_static_metal(&indexed_video_pad(mode), &[&data])?;
        let mut expected = Vec::new();
        for batch in 0..4 {
            for t in [front, 0, 1, 2] {
                for row in [0, 1, bottom] {
                    for c in [1, 2, 3, 4, last] {
                        expected.push(data[((batch * 3 + t) * 2 + row) * 5 + c]);
                    }
                }
            }
        }
        assert_eq!(result, expected, "{mode}");
    }
    Ok(())
}

#[test]
fn runtime_indexed_padding_is_left_to_the_standalone_kernel() {
    use nxrt_ir::{Attribute, NodeId, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_value(DataType::Float32, static_shape([4]));
    let pads = graph.create_value(DataType::Int64, static_shape([2]));
    let out = graph.create_value(DataType::Float32, static_shape([6]));
    let mut n = Node::new(NodeId(0), "Pad", vec![Some(x), Some(pads)], vec![out]);
    for mode in ["constant", "edge", "reflect"] {
        n.attributes
            .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
        assert_eq!(
            admits_source_node(&graph, &n, &OnceCell::new(), &|| true),
            mode == "constant"
        );
    }
}

fn vector_product_graph(equation: &str) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let mut make = |shape: Vec<usize>| graph.create_value(DataType::Float32, static_shape(shape));
    let x = make(vec![2]);
    let y = make(vec![3]);
    let outer = make(vec![2, 3]);
    let sum = make(vec![1, 1]);
    let out = make(vec![1, 1]);
    graph.add_input(x);
    graph.add_input(y);
    graph.add_output(out);
    let mut product = Node::new(NodeId(0), "Einsum", vec![Some(x), Some(y)], vec![outer]);
    product.attributes.insert(
        "equation".into(),
        Attribute::String(equation.as_bytes().to_vec()),
    );
    graph.insert_node(product);
    graph.insert_node(Node::new(
        NodeId(0),
        "ReduceSumSquare",
        vec![Some(outer)],
        vec![sum],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Reciprocal",
        vec![Some(sum)],
        vec![out],
    ));
    graph
}

#[test]
fn vector_outer_product_admission_respects_axis_order_and_contractions() {
    assert!(admits_source(&vector_product_graph("i , j -> i j")));
    for equation in ["i,j->ji", "i,i->i", "i,j->i", "i,i->"] {
        assert!(!admits_source(&vector_product_graph(equation)));
    }
}

#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_outer_product_sum_square_reciprocal() -> anyhow::Result<()> {
    let graph = vector_product_graph("a,b->ab");
    let actual = run_static_metal(&graph, &[&[1., -2.], &[2., -3., 4.]])?;
    assert!((actual[0] - 1.0 / 145.0).abs() < 1e-7);
    Ok(())
}

pub(super) fn conv1d_filter_graph(batch: usize, channels: usize, taps: usize) -> Graph {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [
        [batch, channels, 7],
        [3, channels, taps],
        [batch, 3, 8 - taps],
    ]
    .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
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
#[ignore = "requires the native Drift Metal backend"]
fn metal_narrow_half_projection_links_residual_add() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    for columns in [3, 7] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(DataType::Float32, static_shape([5, 32]));
        let w = g.create_value(DataType::Float16, static_shape([columns, 32]));
        let raw = (0..columns * 32)
            .flat_map(|i| {
                half::f16::from_f32((i / 32 + 1) as f32)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![columns, 32], raw).into(),
            ),
        );
        let wf = g.create_value(DataType::Float32, static_shape([columns, 32]));
        let [dot, residual, y] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([5, columns])));
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(w)], vec![wf]);
        cast.attributes.insert("to".into(), Attribute::Int(1));
        g.insert_node(cast);
        let mut projection = Node::new(NodeId(1), "Gemm", vec![Some(x), Some(wf)], vec![dot]);
        projection
            .attributes
            .insert("transB".into(), Attribute::Int(1));
        g.insert_node(projection);
        g.insert_node(Node::new(
            NodeId(2),
            "Add",
            vec![Some(dot), Some(residual)],
            vec![y],
        ));
        g.set_inputs(vec![x, residual]);
        g.set_outputs(vec![y]);
        let values = (0..5 * columns).map(|i| i as f32).collect::<Vec<_>>();
        let out = run_static_metal(&g, &[&[1.; 160], &values])?;
        assert_eq!(out.len(), values.len());
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, values[i] + 32. * (i % columns + 1) as f32);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_transpose_preserves_int64_word_pairs() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Int64, static_shape([2, 3]));
    let y = g.create_value(DataType::Int64, static_shape([3, 2]));
    g.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(x)], vec![y]));
    g.set_inputs(vec![x]);
    g.set_outputs(vec![y]);
    let data = [i64::MIN, -1, 1 << 42, i64::MAX, -(1 << 53), 123];
    let output = run_typed_metal(&g, &[&data], DataType::Int64, 0)?;
    assert_eq!(
        output,
        [data[0], data[3], data[1], data[4], data[2], data[5]]
    );
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_strided_constant_range_indexes_rows() -> anyhow::Result<()> {
    use nxrt_ir::{TensorData, static_shape};
    for (params, expected) in [([0i64, 8, 4], [0., 4.]), ([7, -1, -4], [7., 3.])] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let args = params.map(|n| {
            let id = g.create_value(DataType::Int64, static_shape([]));
            g.set_initializer(
                id,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Int64, vec![], n.to_le_bytes().to_vec()).into(),
                ),
            );
            Some(id)
        });
        let x = g.create_value(DataType::Float32, static_shape([8]));
        let indices = g.create_value(DataType::Int64, static_shape([2]));
        let y = g.create_value(DataType::Float32, static_shape([2]));
        g.insert_node(Node::new(NodeId(0), "Range", args.to_vec(), vec![indices]));
        g.insert_node(Node::new(
            NodeId(1),
            "Gather",
            vec![Some(x), Some(indices)],
            vec![y],
        ));
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        assert_eq!(
            run_static_metal(&g, &[&[0., 1., 2., 3., 4., 5., 6., 7.]])?,
            expected
        );
    }
    Ok(())
}

fn row_scatter_graph(suffix: &[usize], rows: &[i64], reduction: &str) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let shape = |count| static_shape(std::iter::once(count).chain(suffix.iter().copied()));
    let [data, output] = std::array::from_fn(|_| g.create_value(DataType::Float32, shape(3)));
    let updates = g.create_value(DataType::Float32, shape(rows.len()));
    let index = g.create_value(DataType::Int64, static_shape([rows.len(), 1]));
    let raw = rows.iter().copied().flat_map(i64::to_le_bytes).collect();
    g.set_initializer(
        index,
        WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![rows.len(), 1], raw).into()),
    );
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterND",
        vec![Some(data), Some(index), Some(updates)],
        vec![output],
    );
    scatter
        .attributes
        .insert("reduction".into(), Attribute::String(reduction.into()));
    g.insert_node(scatter);
    g.set_inputs(vec![data, updates]);
    g.set_outputs(vec![output]);
    g
}

#[test]
fn graph_scatter_requires_row_indices() {
    use nxrt_ir::static_shape;
    let mut g = row_scatter_graph(&[4], &[2, 1], "add");
    assert!(admits_source(&g));
    let index = g.node(NodeId(0)).inputs()[1].unwrap();
    g.value_mut(index).set_shape(static_shape([1, 2]));
    assert!(!graph_indexed_scatter(&g, g.node(NodeId(0)), 29));
    assert!(!admits_source(&row_scatter_graph(&[4], &[2, 1], "mean")));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_row_scatter_keeps_duplicates_signed_indices_and_tails() -> anyhow::Result<()> {
    for suffix in [&[][..], &[4], &[5], &[2, 3]] {
        let width: usize = suffix.iter().product();
        let data = vec![2.; 3 * width];
        for (rows, reduction) in [(&[-1i64, 0][..], "none"), (&[0, 2, -1, 0], "add")] {
            let g = row_scatter_graph(suffix, rows, reduction);
            let updates = (0..width * rows.len())
                .map(|i| (i + 1) as f32)
                .collect::<Vec<_>>();
            let mut expected = data.clone();
            for (i, &row) in rows.iter().enumerate() {
                for col in 0..width {
                    let dst = &mut expected[row.rem_euclid(3) as usize * width + col];
                    let update = updates[i * width + col];
                    if reduction == "none" {
                        *dst = update;
                    } else {
                        *dst += update;
                    }
                }
            }
            assert_eq!(run_static_metal(&g, &[&data, &updates])?, expected);
        }
        let invalid = row_scatter_graph(suffix, &[-4, 1], "none");
        assert!(run_static_metal(&invalid, &[&data, &data[..2 * width]]).is_err());
    }
    Ok(())
}

fn piecewise_graph(op: &str) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, y] = std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([2, 5])));
    let mut inputs = vec![x];
    if op == "PRelu" {
        inputs.push(g.create_value(DataType::Float32, static_shape([2, 1])));
    }
    let mut node = Node::new(
        NodeId(0),
        op,
        inputs.iter().copied().map(Some).collect(),
        vec![y],
    );
    if op != "PRelu" {
        node.attributes
            .insert("alpha".into(), Attribute::Float(0.25));
    }
    if op == "Selu" {
        node.attributes.insert("gamma".into(), Attribute::Float(2.));
    }
    g.insert_node(node);
    g.set_inputs(inputs);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn piecewise_graph_respects_operator_versions() {
    for (op, version) in [
        ("LeakyRelu", 6),
        ("PRelu", 7),
        ("Elu", 6),
        ("Celu", 12),
        ("Selu", 6),
        ("ThresholdedRelu", 10),
    ] {
        let g = piecewise_graph(op);
        assert!(admits_source(&g), "{op}");
        assert!(!admits_float_operator(&g, g.node(NodeId(0)), version - 1));
        assert!(admits_float_operator(&g, g.node(NodeId(0)), version));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_piecewise_graph_preserves_thresholds_and_broadcasts() -> anyhow::Result<()> {
    let data = [-4., -0.00001, 0., 0.25, 3., -1., -0.25, 0.125, 0.5, 2.];
    let slopes = [0.5, -0.75];
    for op in [
        "LeakyRelu",
        "PRelu",
        "Elu",
        "Celu",
        "Selu",
        "ThresholdedRelu",
    ] {
        let g = piecewise_graph(op);
        let mut inputs = vec![data.as_slice()];
        if op == "PRelu" {
            inputs.push(&slopes);
        }
        let out = run_static_metal(&g, &inputs)?;
        assert_eq!(out.len(), data.len());
        for (i, &x) in data.iter().enumerate() {
            let expected = match op {
                "ThresholdedRelu" => {
                    if x > 0.25 {
                        x
                    } else {
                        0.
                    }
                }
                "Selu" => 2. * if x < 0. { 0.25 * x.exp_m1() } else { x },
                _ if x >= 0. => x,
                "PRelu" => x * slopes[i / 5],
                "LeakyRelu" => x * 0.25,
                "Elu" => 0.25 * x.exp_m1(),
                "Celu" => 0.25 * (x / 0.25).exp_m1(),
                _ => unreachable!(),
            };
            assert!(
                (out[i] - expected).abs() < 1e-6,
                "{op}({x}) = {} vs {expected}",
                out[i]
            );
        }
    }
    Ok(())
}

pub(super) fn grouped_temporal_graph(batch: usize, groups: usize, taps: usize) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [[batch, 4, 7], [8, 4 / groups, taps], [batch, 8, 8 - taps]]
        .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
    let b = g.create_value(DataType::Float32, static_shape([8]));
    let mut node = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w), Some(b)], vec![y]);
    node.attributes
        .insert("group".into(), Attribute::Int(groups as i64));
    g.insert_node(node);
    g.set_inputs(vec![x, w, b]);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn grouped_temporal_filters_keep_their_group_layout() {
    for groups in [2, 4] {
        let mut g = grouped_temporal_graph(1, groups, 3);
        assert!(admits_source(&g));
        assert!(conv_matrix_port(&g, g.inputs()[1]).is_none());
        g.node_mut(NodeId(0)).set_op_type("ConvTranspose");
        assert!(!is_graph_conv_or_transpose(&g, g.node(NodeId(0))));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_padded_temporal_filter_skips_nonfinite_border_taps() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [[1, 8, 69], [9, 8, 7], [1, 9, 35]]
        .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
    let bias = g.create_value(DataType::Float32, static_shape([9]));
    let mut conv = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(x), Some(w), Some(bias)],
        vec![y],
    );
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![3, 3]));
    conv.attributes
        .insert("strides".into(), Attribute::Ints(vec![2]));
    g.insert_node(conv);
    g.set_inputs(vec![x, w, bias]);
    g.set_outputs(vec![y]);
    let mut weights = vec![1.; 9 * 8 * 7];
    weights[0] = f32::INFINITY;
    *weights.last_mut().unwrap() = f32::NAN;
    let out = run_static_metal(&g, &[&[1.; 8 * 69], &weights, &[2.; 9]])?;
    assert_eq!(out[0], 34.);
    assert_eq!(out[1], 50.);
    assert_eq!(out[2], f32::INFINITY);
    assert_eq!(out[35 + 17], 58.);
    assert!(out[8 * 35 + 31].is_nan());
    assert_eq!(out[9 * 35 - 1], 34.);
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_dilated_filters_preserve_sparse_taps_and_padded_edges() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    for (taps, dilation) in [(3usize, 3usize), (7, 3), (7, 9)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, w, y] = [[1, 9, 69], [11, 9, taps], [1, 11, 69]]
            .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
        let mut conv = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w)], vec![y]);
        let pad = taps / 2 * dilation;
        conv.attributes
            .insert("pads".into(), Attribute::Ints(vec![pad as i64; 2]));
        conv.attributes
            .insert("dilations".into(), Attribute::Ints(vec![dilation as i64]));
        g.insert_node(conv);
        g.set_inputs(vec![x, w]);
        g.set_outputs(vec![y]);
        let mut weights = (0..11 * 9 * taps)
            .map(|i| (i % 11) as f32 - 5.)
            .collect::<Vec<_>>();
        weights[0] = f32::INFINITY;
        *weights.last_mut().unwrap() = f32::NAN;
        let data = (0..9 * 69).map(|i| (i % 17 + 1) as f32).collect::<Vec<_>>();
        let out = run_static_metal(&g, &[&data, &weights])?;
        assert_eq!(out.len(), 11 * 69);
        for (i, &got) in out.iter().enumerate() {
            let mut sum = 0.;
            for channel in 0..9 {
                for tap in 0..taps {
                    let at = i % 69 + tap * dilation;
                    if (pad..pad + 69).contains(&at) {
                        sum += data[channel * 69 + at - pad]
                            * weights[(i / 69 * 9 + channel) * taps + tap];
                    }
                }
            }
            assert!(
                sum == got || sum.is_nan() && got.is_nan(),
                "{taps}x{dilation} at {i}: {sum} vs {got}"
            );
        }
    }
    Ok(())
}
