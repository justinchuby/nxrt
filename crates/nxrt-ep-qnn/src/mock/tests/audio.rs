use super::*;

#[test]
fn audio_and_general_ops_conv1d_inorm_pad_reduce_compare_lower() {
    let (rt, tel) = mock_runtime(QnnConfig::htp(), false, false, false);
    let shared = QnnSharedContext::new(Arc::clone(&rt)).unwrap();
    let mut g = Graph::new();
    g.ensure_opset_import("", 23);

    // Audio front-end: [1, 4, 16] -> Pad -> Conv1d -> InstanceNorm -> LeakyRelu -> Elu
    // -> HardSigmoid -> ConvTranspose(1d) -> ReduceMax -> ArgMax
    let x = add_val(&mut g, "mel", DataType::Float32, &[1, 4, 16]);
    let pads = add_val(&mut g, "pads", DataType::Int64, &[6]);
    set_inline_init(
        &mut g,
        pads,
        DataType::Int64,
        vec![6],
        [0i64, 0, 1, 0, 0, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    let padded = add_val(&mut g, "padded", DataType::Float32, &[1, 4, 18]);
    add_op(&mut g, "Pad", vec![Some(x), Some(pads)], vec![Some(padded)]);

    let w1d = add_val(&mut g, "w1d", DataType::Float32, &[8, 4, 3]);
    set_inline_init(
        &mut g,
        w1d,
        DataType::Float32,
        vec![8, 4, 3],
        f32_bytes(&vec![0.05; 8 * 4 * 3]),
    );
    let c1d = add_val(&mut g, "c1d", DataType::Float32, &[1, 8, 16]);
    add_op(
        &mut g,
        "Conv",
        vec![Some(padded), Some(w1d)],
        vec![Some(c1d)],
    );

    let ins = add_val(&mut g, "ins", DataType::Float32, &[8]);
    let inb = add_val(&mut g, "inb", DataType::Float32, &[8]);
    set_inline_init(
        &mut g,
        ins,
        DataType::Float32,
        vec![8],
        f32_bytes(&[1.0; 8]),
    );
    set_inline_init(
        &mut g,
        inb,
        DataType::Float32,
        vec![8],
        f32_bytes(&[0.0; 8]),
    );
    let inorm = add_val(&mut g, "inorm", DataType::Float32, &[1, 8, 16]);
    add_op(
        &mut g,
        "InstanceNormalization",
        vec![Some(c1d), Some(ins), Some(inb)],
        vec![Some(inorm)],
    );

    let lr = add_val(&mut g, "lr", DataType::Float32, &[1, 8, 16]);
    add_op(&mut g, "LeakyRelu", vec![Some(inorm)], vec![Some(lr)]);

    let elu = add_val(&mut g, "elu", DataType::Float32, &[1, 8, 16]);
    add_op(&mut g, "Elu", vec![Some(lr)], vec![Some(elu)]);

    let hs = add_val(&mut g, "hs", DataType::Float32, &[1, 8, 16]);
    add_op(&mut g, "HardSigmoid", vec![Some(elu)], vec![Some(hs)]);

    let wt = add_val(&mut g, "wt", DataType::Float32, &[8, 4, 3]);
    set_inline_init(
        &mut g,
        wt,
        DataType::Float32,
        vec![8, 4, 3],
        f32_bytes(&vec![0.05; 8 * 4 * 3]),
    );
    let tc = add_val(&mut g, "tc", DataType::Float32, &[1, 4, 18]);
    add_op(
        &mut g,
        "ConvTranspose",
        vec![Some(hs), Some(wt)],
        vec![Some(tc)],
    );

    let fl = add_val(&mut g, "fl", DataType::Float32, &[1, 4, 18]);
    add_op(&mut g, "Floor", vec![Some(tc)], vec![Some(fl)]);

    let mx = add_val(&mut g, "mx", DataType::Float32, &[1, 4, 18]);
    add_op(&mut g, "Max", vec![Some(tc), Some(fl)], vec![Some(mx)]);

    let rmax = add_val(&mut g, "rmax", DataType::Float32, &[1, 4, 1]);
    let mut rm = Node::new(NodeId(0), "ReduceMax", vec![Some(mx)], vec![rmax]);
    rm.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1]));
    g.insert_node(rm);

    let argm = add_val(&mut g, "argm", DataType::Int64, &[1, 1, 1]);
    let mut am = Node::new(NodeId(0), "ArgMax", vec![Some(rmax)], vec![argm]);
    am.attributes.insert("axis".into(), Attribute::Int(1));
    g.insert_node(am);

    g.set_inputs(vec![x]);
    g.set_outputs(vec![argm]);

    let parts = partition_graph(&shared, &g, None, false).unwrap();
    assert_eq!(
        parts.len(),
        1,
        "entire audio/general pipeline must form one QNN partition"
    );
    let _k = compile_partition(&shared, &g, None, &parts[0], "audio_pipe".into()).unwrap();
    let ops = tel.lock().unwrap().ops_added.clone();
    for expected in [
        "Pad",
        "Conv2d",
        "InstanceNorm",
        "Prelu",
        "Elu",
        "TransposeConv1d",
        "ElementWiseFloor",
        "ElementWiseMaximum",
        "ReduceMax",
        "Argmax",
    ] {
        assert!(
            ops.iter().any(|o| o == expected),
            "missing {expected} in {ops:?}"
        );
    }
}
