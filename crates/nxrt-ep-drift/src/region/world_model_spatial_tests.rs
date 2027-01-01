use super::*;
use nxrt_ir::ValueId;

#[test]
#[cfg(target_endian = "little")]
fn packed_conv_checks_geometry_and_word_boundaries() {
    use nxrt_ir::{Dim, SymbolId, static_shape};
    let mut node = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    let half = [DataType::Float16; 2];
    let audio = [static_shape([2, 8, 35]), static_shape([4, 8, 3])];
    assert!(supports_packed_conv(&node, 29, &audio, &half));
    let mut image = [
        static_shape([1, 320, 64, 64]),
        static_shape([320, 320, 3, 3]),
    ];
    image[0][2] = Dim::Symbolic(SymbolId(0));
    assert!(supports_packed_conv(
        &node,
        29,
        &image,
        &[DataType::BFloat16; 2]
    ));
    assert!(!supports_packed_conv(
        &node,
        29,
        &image,
        &[half[0], DataType::Float32]
    ));
    image[1][0] = Dim::Symbolic(SymbolId(1));
    assert!(!supports_packed_conv(&node, 29, &image, &half));
    for shapes in [
        [static_shape([1, 1, 35]), static_shape([8, 1, 3])],
        [static_shape([1, 1, 2]), static_shape([(1 << 31) - 8, 1, 2])],
        [static_shape([1, 8, 35]), static_shape([3, 8, 3])],
        [static_shape([1, 8, 1 << 29]), static_shape([4, 8, 3])],
    ] {
        assert!(!supports_packed_conv(&node, 29, &shapes, &half));
    }
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![2]));
    assert!(supports_packed_conv(&node, 29, &audio, &half));
    assert!(!supports_packed_conv(
        &node,
        29,
        &[audio[0].clone(), static_shape([4, 8, 5])],
        &half
    ));
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![3]));
    assert!(!supports_packed_conv(&node, 29, &audio, &half));
    node.attributes.clear();
    node.attributes.insert("group".into(), Attribute::Int(2));
    assert!(!supports_packed_conv(
        &node,
        29,
        &[static_shape([2, 16, 35]), audio[1].clone()],
        &half
    ));
}

#[test]
fn conv_1d_and_3d_admit_audio_and_video_vae_geometries() {
    // 1D dilated audio ConvNeXt (AVAE)
    let mut node_1d = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    node_1d
        .attributes
        .insert("dilations".into(), Attribute::Ints(vec![3]));
    node_1d
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![9, 9]));
    let c1d = Conv2d::new(&node_1d, 24, &[vec![1, 64, 32], vec![64, 64, 7], vec![64]])
        .expect("1D dilated Conv should be admitted");
    assert_eq!(c1d.output, vec![1, 64, 32]);
    assert_eq!(c1d.output_bhwc, [1, 64, 1, 32]);
    assert_eq!(c1d.geometry, [1, 1, 1, 3, 0, 9, 0, 9]);

    // 3D causal video VAE Conv (Wan2.2: asymmetric temporal padding [2, 1, 1, 0, 1, 1])
    let mut node_3d = Node::new(
        NodeId(1),
        "Conv",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    node_3d
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![2, 1, 1, 0, 1, 1]));
    let c3d = Conv3d::new(
        &node_3d,
        24,
        &[vec![1, 48, 5, 16, 16], vec![128, 48, 3, 3, 3], vec![128]],
    )
    .expect("3D causal Conv should be admitted");
    assert_eq!(c3d.output, vec![1, 128, 5, 16, 16]);
    assert_eq!(c3d.in_dhw, [5, 16, 16]);
    assert_eq!(c3d.k_dhw, [3, 3, 3]);
    assert_eq!(c3d.pads, [2, 1, 1]);
    assert!(c3d.has_bias);
}

#[test]
fn conv_transpose_1d_admits_oobleck_audio_decoder_geometry() {
    // Oobleck decoder block: stride=5, kernel=10, pad=3, output_padding=1
    let mut node = Node::new(
        NodeId(0),
        "ConvTranspose",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    node.attributes
        .insert("strides".into(), Attribute::Ints(vec![5]));
    node.attributes
        .insert("pads".into(), Attribute::Ints(vec![3, 3]));
    node.attributes
        .insert("output_padding".into(), Attribute::Ints(vec![1]));
    let deconv = Deconvolution::new(&node, &[vec![1, 64, 10], vec![64, 32, 10], vec![32]])
        .expect("1D ConvTranspose with output_padding should be admitted");
    // (10 - 1) * 5 + 1 + 10 - 6 = 50
    assert_eq!(deconv.output, vec![1, 32, 50]);
    assert_eq!(deconv.output_bhwc, [1, 32, 1, 50]);
    assert_eq!(deconv.geometry, [1, 5, 1, 1, 0, 3, 0, 3]);
}

#[test]
fn dynamic_conv_admission_and_half_conv_fusion() {
    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    use nxrt_ir::{Dim, Graph, SymbolId, static_shape};

    // Dynamic symbolic rank-5 Conv3d is admitted by supports_conv.
    let mut conv_node = Node::new(
        NodeId(0),
        "Conv",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    conv_node
        .attributes
        .insert("pads".into(), Attribute::Ints(vec![0, 0, 0, 0, 0, 0]));
    let dyn_x = vec![
        Dim::Symbolic(SymbolId(0)),
        Dim::Static(48),
        Dim::Symbolic(SymbolId(1)),
        Dim::Symbolic(SymbolId(2)),
        Dim::Symbolic(SymbolId(3)),
    ];
    let w = static_shape([128, 48, 3, 3, 3]);
    let b = static_shape([128]);
    assert!(supports_conv(
        &conv_node,
        24,
        &[dyn_x.clone(), w.clone(), b.clone()],
        &[DataType::Float32; 3]
    ));
    assert!(!supports_conv(
        &conv_node,
        24,
        &[dyn_x.clone(), w.clone(), b.clone()],
        &[DataType::Float32, DataType::BFloat16, DataType::Float32]
    ));

    // HalfConvFusion fuses Cast(BF16->FP32) on both weight and bias into HalfConv.
    let mut graph = Graph::new();
    graph.set_opset_import("", 24);
    let x_id = graph.create_value(DataType::Float32, dyn_x.clone());
    let w_bf16 = graph.create_value(DataType::BFloat16, w.clone());
    let b_bf16 = graph.create_value(DataType::BFloat16, b.clone());
    let w_f32 = graph.create_value(DataType::Float32, w.clone());
    let b_f32 = graph.create_value(DataType::Float32, b.clone());
    let y_id = graph.create_value(
        DataType::Float32,
        vec![
            Dim::Symbolic(SymbolId(0)),
            Dim::Static(128),
            Dim::Symbolic(SymbolId(1)),
            Dim::Symbolic(SymbolId(2)),
            Dim::Symbolic(SymbolId(3)),
        ],
    );
    for inp in [x_id, w_bf16, b_bf16] {
        graph.add_input(inp);
    }
    graph.add_output(y_id);
    let mut cast_w = Node::new(NodeId(0), "Cast", vec![Some(w_bf16)], vec![w_f32]);
    cast_w.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    let mut cast_b = Node::new(NodeId(1), "Cast", vec![Some(b_bf16)], vec![b_f32]);
    cast_b.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    let mut conv = Node::new(
        NodeId(2),
        "Conv",
        vec![Some(x_id), Some(w_f32), Some(b_f32)],
        vec![y_id],
    );
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![0, 0, 0, 0, 0, 0]));
    graph.insert_node(cast_w);
    graph.insert_node(cast_b);
    graph.insert_node(conv);

    HalfConvFusion
        .run(&mut graph, &PassContext::new())
        .expect("HalfConvFusion should succeed");
    assert_eq!(graph.num_nodes(), 1);
    let fused = graph.nodes().values().next().unwrap();
    assert!(is_half_conv(fused, 1));
    assert_eq!(fused.inputs(), &[Some(x_id), Some(w_bf16), Some(b_bf16)]);
    assert!(supports_half_conv(
        fused,
        1,
        &[dyn_x, w, b],
        &[DataType::Float32, DataType::BFloat16, DataType::BFloat16]
    ));
}
