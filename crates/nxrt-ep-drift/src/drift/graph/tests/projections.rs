use super::*;

#[cfg(all(test, feature = "fusion-ablation", target_os = "macos"))]
#[test]
#[ignore = "requires the Drift Metal backend"]
fn metal_direct_projection_reports_only_emitted_work() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    use nxrt_optimizer::ablation::Ablation;
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the built Metal backend"))?;
    // SAFETY: the operator supplied the trusted local Drift test backend.
    let base = unsafe { Device::open(std::path::Path::new(&path), 0)? };
    let rule = crate::fusion::Rules::DriftDirectMatMul;
    for rows in [1, 4] {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 29);
        let mut value = |shape| g.create_value(DataType::Float32, static_shape(shape));
        let x = value([rows, 64]);
        let w = value([32, 64]);
        let t = value([64, 32]);
        let y = value([rows, 32]);
        g.add_input(x);
        g.add_input(w);
        g.add_output(y);
        g.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(w)], vec![t]));
        g.insert_node(Node::new(
            NodeId(1),
            "MatMul",
            vec![Some(x), Some(t)],
            vec![y],
        ));
        // Serialize the actual selected program, then release the graph
        // and all compiler state before exercising both device policies.
        let bytes = {
            let info = base.info()?;
            let selected = plan::discover(&g, &info, true, &[], base.api())?;
            let lowered = selected.program.graph();
            if rows == 1 {
                assert_eq!(lowered.num_nodes(), 1);
                let call = lowered.node(lowered.value(y).producer().unwrap());
                assert_eq!(call.op_type, "FusedMatMul");
                assert!(call.attr("body").is_none());
                assert_eq!(call.inputs(), [Some(x), Some(w)]);
            } else {
                assert_eq!(lowered.num_nodes(), 2);
            }
            nxrt_loader::encode_model(&nxrt_loader::Model::new(lowered))?
        };
        drop(g);
        let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
        let run = |policy: Ablation| -> anyhow::Result<_> {
            let mut api = base.api().clone();
            api.ablation = policy.observed();
            let device = Device::open_device(api, 0)?;
            let before = plan::DISCOVERIES.with(|v| v.get());
            let executable = compile(&device, &g)?;
            assert_eq!(
                plan::DISCOVERIES.with(|v| v.get()) - before,
                usize::from(rows != 1)
            );
            let input = device.allocate(rows * 64 * 4, true)?;
            let weight = device.allocate(32 * 64 * 4, true)?;
            let output = device.allocate(rows * 32 * 4, true)?;
            let a = input.span(0..rows * 64 * 4)?;
            let b = weight.span(0..32 * 64 * 4)?;
            let y = output.span(0..rows * 32 * 4)?;
            let encode = |n: usize, f: fn(usize) -> f32| {
                (0..n).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<_>>()
            };
            a.write(&encode(rows * 64, |i| (i % 64 + 1) as f32))?;
            b.write(&encode(32 * 64, |i| f32::from(i % 64 == i / 64)))?;
            device.execute(&[Dispatch {
                executable: &executable,
                inputs: &[a, b],
                outputs: &[y],
            }])?;
            let mut out = vec![0; rows * 32 * 4];
            y.read(&mut out)?;
            assert_eq!(out, encode(rows * 32, |i| (i % 32 + 1) as f32));
            let report = &device.api().ablation;
            let counts = report.snapshot().remove(&rule).unwrap_or_default();
            Ok((counts, report.partitions()))
        };
        let (on, plan) = run(Ablation::default())?;
        let (off, control) = run(Ablation::default().without_exact([rule.clone()]))?;
        assert_eq!(plan.len(), 1);
        assert_eq!(control.len(), 1);
        assert_eq!(plan != control, rows == 1);
        assert_eq!(on.changed, usize::from(rows == 1));
        assert_eq!(off.skipped, usize::from(rows == 1));
        assert_eq!(off.changed, 0);
    }
    Ok(())
}

#[test]
fn paired_projection_reuses_only_a_private_column() {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let mut value = |shape| graph.create_value(DataType::Float32, static_shape(shape));
    let x = value([1, 32]);
    let column = value([32, 1]);
    let wide = value([4, 32]);
    let tr = value([32, 4]);
    let raw = value([1, 1]);
    let gate = value([1, 1]);
    let scores = value([1, 4]);
    for input in [x, column, wide] {
        graph.add_input(input);
    }
    graph.add_output(gate);
    graph.add_output(scores);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(column)],
        vec![raw],
    ));
    graph.insert_node(Node::new(NodeId(1), "Sigmoid", vec![Some(raw)], vec![gate]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Transpose",
        vec![Some(wide)],
        vec![tr],
    ));
    graph.insert_node(Node::new(
        NodeId(3),
        "MatMul",
        vec![Some(x), Some(tr)],
        vec![scores],
    ));
    let pairs = |g: &Graph| {
        let (id, weight, _) = direct_matmul_source(g, g.node(NodeId(2))).unwrap();
        pair_ordered_matmuls(
            &mut selection::Selection::new(g, &[NodeId(0), NodeId(1), NodeId(2), NodeId(3)]),
            |_| true,
            g,
            &[NodeId(0), NodeId(1), NodeId(2), NodeId(3)],
            &mut HashMap::from([(id, weight)]),
            &mut Default::default(),
        )
        .unwrap()
    };
    let [router, scalar] = pairs(&graph)[&NodeId(0)];
    let op = fixed::ProjectionPair::from_ports(x, [router, scalar]);
    assert!(op.admitted(&graph));
    assert!(
        !fixed::ProjectionPair {
            gate: scores,
            scores: gate,
            ..op
        }
        .admitted(&graph)
    );
    assert!(
        !fixed::ProjectionPair {
            gate_weights: wide,
            ..op
        }
        .admitted(&graph)
    );
    assert_eq!(router.output, scores);
    assert_eq!(scalar.output, gate);
    assert_eq!(scalar.weights, column);
    assert_eq!(scalar.layout.shape(), [1, 1, 1, 32]);
    let mut lowered = graph.clone();
    FuseProjectionPair
        .run(&mut lowered, &PassContext::new())
        .unwrap();
    lowered.validate().unwrap();
    assert_eq!(lowered.num_nodes(), 1);
    let call = lowered.nodes().values().next().unwrap();
    assert!(standalone_graph_op(&lowered, call));
    assert_eq!(call.outputs(), &[Some(scores), Some(gate)]);
    assert_eq!(lowered.outputs(), &[gate, scores]);
    let mut prefill = graph.clone();
    for (id, cols) in [(x, 32), (raw, 1), (gate, 1), (scores, 4)] {
        prefill.value_mut(id).set_shape(static_shape([3, cols]));
    }
    assert!(pairs(&prefill).is_empty());
    graph.add_output(column);
    assert!(pairs(&graph).is_empty());
}

#[test]
fn inference_admission_rejects_legacy_masks_nonspatial_stats_and_training() {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    let mut value = || g.create_value(DataType::Float32, static_shape([2, 3, 4, 5]));
    let [x, y, mask] = std::array::from_fn(|_| value());
    let mut drop = Node::new(NodeId(0), "Dropout", vec![Some(x)], vec![y]);
    assert!(admits_float_operator(&g, &drop, 7));
    assert!(!admits_float_operator(&g, &drop, 6));
    drop.attributes.insert("ratio".into(), Attribute::Float(1.));
    assert!(!admits_float_operator(&g, &drop, 7));
    let masked = Node::new(NodeId(0), "Dropout", vec![Some(x)], vec![y, mask]);
    assert!(!admits_float_operator(&g, &masked, 7));
    let mut norm = Node::new(NodeId(0), "BatchNormalization", vec![Some(x); 5], vec![y]);
    norm.attributes.insert("spatial".into(), Attribute::Int(1));
    assert!(admits_float_operator(&g, &norm, 8));
    assert!(!admits_float_operator(&g, &norm, 9));
    norm.attributes.insert("spatial".into(), Attribute::Int(0));
    assert!(!admits_float_operator(&g, &norm, 8));
    norm.attributes.clear();
    norm.attributes
        .insert("training_mode".into(), Attribute::Int(1));
    assert!(!admits_float_operator(&g, &norm, 15));
}

pub(in super::super) fn grouped_gate_graph(flatten: bool) -> (Graph, ValueId) {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let src = graph.create_value(DataType::Float32, static_shape([1, 1, 2, 3, 8]));
    let tr = graph.create_value(DataType::Float32, static_shape([1, 1, 3, 2, 8]));
    let [view, sig, data, out] =
        std::array::from_fn(|_| graph.create_value(DataType::Float32, static_shape([1, 1, 6, 8])));
    graph.add_input(src);
    graph.add_input(data);
    graph.add_output(out);
    let shape = graph.create_value(DataType::Int64, static_shape([4]));
    graph.set_initializer(
        shape,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![4],
                [1_i64, 1, 6, 8]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(src)], vec![tr]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 1, 3, 2, 4]));
    graph.insert_node(transpose);
    let intermediate = if flatten {
        let flat = graph.create_value(DataType::Float32, static_shape([1, 1, 48]));
        let dims = graph.create_value(DataType::Int64, static_shape([3]));
        graph.set_initializer(
            dims,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![3],
                    [1_i64, 1, -1]
                        .into_iter()
                        .flat_map(i64::to_le_bytes)
                        .collect(),
                )
                .into(),
            ),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(tr), Some(dims)],
            vec![flat],
        ));
        flat
    } else {
        tr
    };
    graph.insert_node(Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(intermediate), Some(shape)],
        vec![view],
    ));
    graph.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(view)], vec![sig]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(sig), Some(data)],
        vec![out],
    ));
    (graph, tr)
}

#[test]
fn folded_gate_requires_private_views() {
    for flat in [false, true] {
        let (mut graph, tr) = grouped_gate_graph(flat);
        let root = graph.value(graph.outputs()[0]).producer().unwrap();
        let matches = |g: &Graph| {
            permuted_sigmoid_gate(g, &MatchSession::new(g).unwrap(), g.node(root)).is_some()
        };
        assert!(matches(&graph));
        let mut bad = graph.clone();
        let reshape = bad
            .nodes()
            .values()
            .find(|n| n.op_type == "Reshape")
            .unwrap();
        let shape = reshape.inputs()[1].unwrap();
        let dims = if flat {
            vec![1_i64, 2, 24]
        } else {
            vec![1_i64, 1, 8, 6]
        };
        bad.set_initializer(
            shape,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Int64,
                    vec![dims.len()],
                    dims.into_iter().flat_map(i64::to_le_bytes).collect(),
                )
                .into(),
            ),
        );
        assert!(!matches(&bad));
        graph.add_output(tr);
        assert!(!matches(&graph));
    }
}

#[test]
fn recurrent_query_geometry_uses_decode_cache_only_for_one_row() {
    use nxrt_ir::{Attribute, NodeId, static_shape};

    for rows in [1, 3] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let input = graph.create_value(DataType::Float32, static_shape([1, rows, 4]));
        let output = graph.create_value(DataType::Float32, static_shape([1, rows, 4]));
        let mut recurrent = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(input); 3],
            vec![output],
        );
        for name in ["q_num_heads", "kv_num_heads"] {
            recurrent.attributes.insert(name.into(), Attribute::Int(1));
        }
        graph.insert_node(recurrent);
        assert_eq!(single_query_past(&graph), (rows == 1).then_some(0));
    }
}

#[test]
fn empty_past_cast_is_private_to_attention_only_on_the_initial_step() {
    use nxrt_ir::{Attribute, NodeId, static_shape};
    for length in [0, 1] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 23);
        let past = graph.create_value(DataType::Float16, static_shape([1, 2, length, 8]));
        let cast = graph.create_value(DataType::Float32, static_shape([1, 2, length, 8]));
        let q = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 8]));
        let y = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 8]));
        graph.add_input(past);
        graph.add_input(q);
        graph.add_output(y);
        let mut widen = Node::new(NodeId(0), "Cast", vec![Some(past)], vec![cast]);
        widen
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
        graph.insert_node(widen);
        graph.insert_node(Node::new(
            NodeId(1),
            "Attention",
            vec![Some(q), Some(q), Some(q), None, Some(cast), Some(cast)],
            vec![y],
        ));
        assert_eq!(
            packed_attention_casts(&graph).get(&cast).copied(),
            (length == 0).then_some(past)
        );
        graph.add_output(cast);
        assert!(packed_attention_casts(&graph).is_empty());
    }
}

#[test]
fn published_recurrent_state_requires_a_compatible_reader() {
    use nxrt_ir::{Attribute, NodeId, static_shape};

    for rows in [1, 3] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let mut state = || graph.create_value(DataType::Float32, static_shape([1, 1, 4, 4]));
        let middle = state();
        let last = state();
        for (index, length) in [1, rows].into_iter().enumerate() {
            let x = graph.create_value(DataType::Float32, static_shape([1, length, 4]));
            let y = graph.create_value(DataType::Float32, static_shape([1, length, 4]));
            graph.add_input(x);
            let mut inputs = vec![Some(x); 3];
            if index == 1 {
                inputs.push(Some(middle));
            }
            let mut node = Node::new(
                NodeId(index as u32),
                "LinearAttention",
                inputs,
                vec![y, [middle, last][index]],
            );
            for name in ["q_num_heads", "kv_num_heads"] {
                node.attributes.insert(name.into(), Attribute::Int(1));
            }
            node.attributes
                .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));
            graph.insert_node(node);
        }
        graph.add_output(last);
        let flat = |g: &Graph| {
            recurrent_boundary_layouts(g, false)
                .unwrap()
                .contains_key(&middle)
        };
        assert!(!flat(&graph));
        graph.add_output(middle);
        // Without subgroups only single-token attention accepts a flat state.
        assert_eq!(flat(&graph), rows == 1);
        let copy = graph.create_value(DataType::Float32, static_shape([1, 1, 4, 4]));
        graph.insert_node(Node::new(
            NodeId(2),
            "Identity",
            vec![Some(middle)],
            vec![copy],
        ));
        graph.add_output(copy);
        assert!(!flat(&graph));
    }
}
