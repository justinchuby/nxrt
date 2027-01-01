use super::*;

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_grouped_temporal_convolution_separates_groups_and_batches() -> anyhow::Result<()> {
    for (batch, groups, taps) in [(1, 2, 1), (1, 2, 3), (2, 4, 3)] {
        let g = grouped_temporal_graph(batch, groups, taps);
        let channels = 4 / groups;
        let x = (0..batch * 4 * 7)
            .map(|i| i as f32 - 12.)
            .collect::<Vec<_>>();
        let w = (0..8 * channels * taps)
            .map(|i| (i % 7) as f32 - 3.)
            .collect::<Vec<_>>();
        let bias = std::array::from_fn::<_, 8, _>(|i| i as f32);
        let out = run_static_metal(&g, &[&x, &w, &bias])?;
        let width = 8 - taps;
        assert_eq!(out.len(), batch * 8 * width);
        for (i, &actual) in out.iter().enumerate() {
            let c = i / width % 8;
            let first = (i / width / 8) * 4 + (c / (8 / groups)) * channels;
            let mut expected = bias[c];
            for j in 0..channels {
                for k in 0..taps {
                    expected +=
                        x[(first + j) * 7 + i % width + k] * w[(c * channels + j) * taps + k];
                }
            }
            assert_eq!(actual, expected, "groups={groups} taps={taps} output {i}");
        }
    }
    Ok(())
}

#[test]
fn conv_matrix_layout_requires_private_filter_rows() {
    let mut g = conv1d_filter_graph(1, 5, 1);
    let w = g.inputs()[1];
    let port = conv_matrix_port(&g, w).unwrap();
    assert_eq!(port.shape(), [1, 1, 3, 5]);
    assert_eq!(port.bytes, tensor(&g, w).unwrap().bytes);
    assert!(conv_matrix_port(&g, g.inputs()[0]).is_none());
    let y = g.outputs()[0];
    g.set_outputs(vec![y, w]);
    assert!(conv_matrix_port(&g, w).is_none());
    g.set_outputs(vec![y]);
    let alias = g.create_value(DataType::Float32, nxrt_ir::static_shape([3, 5, 1]));
    g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(w)], vec![alias]));
    assert!(conv_matrix_port(&g, w).is_none());
    let multi = conv1d_filter_graph(1, 5, 3);
    assert_eq!(
        conv_matrix_port(&multi, multi.inputs()[1]).unwrap().shape(),
        [1, 1, 3, 15]
    );
    for g in [
        conv1d_filter_graph(1, 1, 3),
        conv1d_filter_graph(1, 1, 1),
        conv1d_filter_graph(2, 5, 3),
    ] {
        assert!(conv_matrix_port(&g, g.inputs()[1]).is_none());
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_conv_filter_matrix_preserves_tails_and_batches() -> anyhow::Result<()> {
    for (batch, channels, taps) in [(1, 4, 1), (1, 5, 1), (2, 5, 1), (1, 5, 3), (2, 3, 2)] {
        let g = conv1d_filter_graph(batch, channels, taps);
        let x: Vec<_> = (0..batch * channels * 7).map(|i| i as f32 - 11.).collect();
        let w: Vec<_> = (0..3 * channels * taps).map(|i| i as f32 - 4.).collect();
        let actual = run_static_metal(&g, &[&x, &w])?;
        let mut expected = Vec::new();
        for b in 0..batch {
            for out in 0..3 {
                for t in 0..8 - taps {
                    let mut sum = 0.;
                    for c in 0..channels {
                        for k in 0..taps {
                            sum += x[(b * channels + c) * 7 + t + k]
                                * w[(out * channels + c) * taps + k];
                        }
                    }
                    expected.push(sum);
                }
            }
        }
        assert_eq!(actual, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_pointwise_volume_preserves_filter_channels() -> anyhow::Result<()> {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [[1, 3, 2, 3, 5], [2, 3, 1, 1, 1], [1, 2, 2, 3, 5]]
        .map(|shape| g.create_value(DataType::Float32, nxrt_ir::static_shape(shape)));
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "Conv",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    assert_eq!(conv_matrix_port(&g, w).unwrap().shape(), [1, 1, 2, 3]);
    let data: Vec<_> = (0..90).map(|i| i as f32).collect();
    let actual = run_static_metal(&g, &[&data, &[1., 0., -1., 0., 2., 1.]])?;
    assert_eq!(&actual[..30], &[-60.; 30]);
    for (i, &v) in actual[30..].iter().enumerate() {
        assert_eq!(v, 120. + 3. * i as f32);
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_conv1d_bias_links_into_residual_add() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, conv, residual, y] = [[1, 1, 5], [1, 1, 1], [1, 1, 5], [1, 1, 5], [1, 1, 5]]
        .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
    let bias = g.create_value(DataType::Float32, static_shape([1]));
    g.set_inputs(vec![x, w, bias, residual]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "Conv",
        vec![Some(x), Some(w), Some(bias)],
        vec![conv],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(conv), Some(residual)],
        vec![y],
    ));
    let actual = run_static_metal(&g, &[&[1., 2., 3., 4., 5.], &[2.], &[-1.], &[3.; 5]])?;
    assert_eq!(actual, [4., 6., 8., 10., 12.]);
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_transpose_patch_input_preserves_channel_and_spatial_order() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    // An identity filter exposes every packed lane, including batch strides.
    for (batch, channels, height, width) in
        [(1, 4, 3, 8), (3, 8, 5, 12), (2, 5, 3, 8), (2, 8, 3, 7)]
    {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shape = [batch, channels, height, width];
        let [x, w, y] = [shape, [channels, channels, 1, 1], shape]
            .map(|s| g.create_value(DataType::Float32, static_shape(s)));
        g.set_inputs(vec![x, w]);
        g.set_outputs(vec![y]);
        g.insert_node(Node::new(
            NodeId(0),
            "ConvTranspose",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        let input: Vec<_> = (0..shape.into_iter().product::<usize>())
            .map(|i| i as f32 - 7.)
            .collect();
        let mut filter = vec![0.; channels * channels];
        for i in 0..channels {
            filter[i * channels + i] = 1.;
        }
        assert_eq!(
            run_static_metal(&g, &[&input, &filter])?,
            input,
            "{shape:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_long_temporal_transpose_keeps_tail_bias_and_overlap() -> anyhow::Result<()> {
    // One full patch matrix and a final channel with its own bias.
    overlap::check_projection([33, 15625, 32], [3, 14, 15], true)
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_batched_transpose_convolution_patches() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [[2, 2, 2, 3], [2, 3, 2, 3], [2, 3, 3, 6]]
        .map(|s| g.create_value(DataType::Float32, static_shape(s)));
    let b = g.create_value(DataType::Float32, static_shape([3]));
    g.set_inputs(vec![x, w, b]);
    g.set_outputs(vec![y]);
    let mut conv = Node::new(
        NodeId(0),
        "ConvTranspose",
        vec![Some(x), Some(w), Some(b)],
        vec![y],
    );
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![0, 1, 0, 0]));
    conv.attributes
        .insert("strides".into(), Attribute::Ints(vec![1, 2]));
    g.insert_node(conv);
    assert_eq!(conv_matrix_port(&g, w).unwrap().shape(), [1, 1, 2, 18]);
    let x: Vec<_> = (0..24).map(|i| i as f32 - 5.).collect();
    let w: Vec<_> = (0..36).map(|i| (i % 7) as f32 - 3.).collect();
    let bias = [1., -1., 3.];
    let actual = run_static_metal(&g, &[&x, &w, &bias])?;
    let mut expected: Vec<_> = (0..108).map(|i| bias[i / 18 % 3]).collect();
    for (i, v) in x.iter().enumerate() {
        for (j, f) in w.iter().enumerate() {
            let col = i % 3 * 2 + j % 3;
            if col > 0 && i / 6 % 2 == j / 18 {
                expected[i / 12 * 54 + j / 6 % 3 * 18 + (i / 3 % 2 + j / 3 % 2) * 6 + col - 1] +=
                    v * f;
            }
        }
    }
    assert_eq!(actual, expected);
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [[2, 1, 2], [1, 1, 2], [2, 1, 3]]
        .map(|s| g.create_value(DataType::Float32, static_shape(s)));
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "ConvTranspose",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    assert_eq!(
        run_static_metal(&g, &[&[1., 2., 3., 4.], &[2., 3.]])?,
        [2., 7., 6., 6., 17., 12.]
    );
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_flat_projection_matches_dense_reference() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, w, y] = [[1, 320], [320, 384], [1, 384]]
        .map(|s| g.create_value(DataType::Float32, static_shape(s)));
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    let a: Vec<_> = (0..320).map(|i| (i % 9) as f32 - 4.).collect();
    let b: Vec<_> = (0..320 * 384).map(|i| (i % 17) as f32 - 8.).collect();
    let y = run_static_metal(&g, &[&a, &b])?;
    for (j, v) in y.into_iter().enumerate() {
        assert_eq!(
            v,
            a.iter()
                .enumerate()
                .map(|(k, &x)| x * b[384 * k + j])
                .sum::<f32>()
        );
    }
    Ok(())
}

pub(super) fn row_gather_graph(batched: bool) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let bank = g.create_value(
        DataType::Float32,
        if batched {
            static_shape([2, 19, 12])
        } else {
            static_shape([19, 12])
        },
    );
    let index = g.create_value(
        DataType::Int64,
        if batched {
            static_shape([2, 1])
        } else {
            static_shape([2])
        },
    );
    let y = g.create_value(DataType::Float32, static_shape([2, 12]));
    g.set_inputs(vec![bank, index]);
    g.set_outputs(vec![y]);
    let mut node = Node::new(
        NodeId(0),
        if batched { "GatherND" } else { "Gather" },
        vec![Some(bank), Some(index)],
        vec![y],
    );
    if batched {
        node.attributes
            .insert("batch_dims".into(), Attribute::Int(1));
    }
    g.insert_node(node);
    g
}
