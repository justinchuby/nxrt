//! Whole-graph acceptance, execution and compiler regression tests.
use super::*;
#[test]
fn inactive_cache_bounds_repacked_weights_and_preserves_recent_shapes() {
    let limit = MAX_INACTIVE_PROFILE_BYTES;
    assert_eq!(profile_suffix_to_keep(limit + 1, 3, [].into_iter()), None);
    assert_eq!(profile_suffix_to_keep(limit, 3, [1].into_iter()), Some(0));
    assert_eq!(
        profile_suffix_to_keep(1, 3, [limit - 1, 1, 0].into_iter()),
        Some(1)
    );
    for profiles in [MAX_CACHED_PREFILL_SHAPES, MAX_CACHED_DECODE_SHAPES] {
        assert_eq!(
            profile_suffix_to_keep(0, profiles - 1, std::iter::repeat(0)),
            Some(profiles - 1)
        );
    }
}

#[test]
fn direct_weight_layout_rejects_channel_reordering_and_padding() {
    assert!(direct_weight_layout([1, 1, 1, 4096]));
    assert!(direct_weight_layout([1, 16, 8, 4]));
    assert!(!direct_weight_layout([1, 1, 2048, 4096]));
    assert!(!direct_weight_layout([1, 1, 1, 7]));
    assert!(!direct_weight_layout([2, 1, 1, 1024]));
}

fn matrix_product_graph(columns: usize) -> Graph {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [a, b, y] = [[3, 17], [17, columns], [3, columns]]
        .map(|s| graph.create_value(DataType::Float32, static_shape(s)));
    graph.set_inputs(vec![a, b]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

fn transposed_product_graph(inner: usize, bias: bool) -> Graph {
    use nxrt_ir::static_shape;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [a, w, b, y] = [[33, inner], [12, inner], [inner, 12], [33, 12]]
        .map(|s| graph.create_value(DataType::Float32, static_shape(s)));
    graph.set_inputs(vec![a, w]);
    graph.set_outputs(vec![y]);
    if bias {
        let c = graph.create_value(DataType::Float32, static_shape([12]));
        graph.add_input(c);
        let mut node = Node::new(NodeId(0), "Gemm", vec![Some(a), Some(w), Some(c)], vec![y]);
        node.attributes
            .insert("transB".into(), nxrt_ir::Attribute::Int(1));
        graph.insert_node(node);
        return graph;
    }
    graph.insert_node(Node::new(NodeId(0), "Transpose", vec![Some(w)], vec![b]));
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    graph
}

#[test]
fn matrix_layout_requires_a_live_private_transpose() {
    let mut g = transposed_product_graph(64, false);
    let w = g.inputs()[1];
    let t = g.uses(w)[0].0;
    let view = g.node(t).outputs()[0].unwrap();
    let biased = transposed_product_graph(65, true);
    assert!(transposed_weight_port(&biased, biased.inputs()[1], &Default::default()).is_some());
    for trans in [true, false] {
        let tail = batched_affine(trans, 5, 29);
        assert!(transposed_weight_port(&tail, tail.inputs()[1], &Default::default()).is_none());
    }
    let empty = Default::default();
    assert_eq!(
        transposed_weight_port(&g, w, &empty).unwrap().shape(),
        [1, 1, 1, 12 * 64]
    );
    assert!(transposed_weight_port(&g, w, &[t].into()).is_none());
    g.add_output(view);
    assert!(transposed_weight_port(&g, w, &empty).is_none());
    let mut g = transposed_product_graph(64, false);
    let w = g.inputs()[1];
    g.add_output(w);
    assert!(transposed_weight_port(&g, w, &empty).is_none());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_matrix_transposed_rhs_preserves_rows_and_tails() -> anyhow::Result<()> {
    for k in [64, 65, 768] {
        let a: Vec<_> = (0..33 * k).map(|i| (i % 7) as f32 - 2.).collect();
        let w: Vec<_> = (0..12 * k).map(|i| (i % 29) as f32 - 14.).collect();
        let actual = run_static_metal(&transposed_product_graph(k, false), &[&a, &w])?;
        let bias = [3.; 12];
        let biased = run_static_metal(&transposed_product_graph(k, true), &[&a, &w, &bias])?;
        assert_eq!(actual.len(), 33 * 12);
        assert_eq!(biased.len(), actual.len());
        for (i, &value) in actual.iter().enumerate() {
            let expected: f32 = (0..k).map(|j| a[i / 12 * k + j] * w[i % 12 * k + j]).sum();
            assert_eq!(value, expected, "k={k} index={i}");
            assert_eq!(biased[i], expected + 3., "biased k={k} index={i}");
        }
    }
    Ok(())
}

#[test]
fn matrix_layout_requires_a_private_right_operand() {
    let mut g = matrix_product_graph(12);
    let a = g.inputs()[0];
    let b = g.inputs()[1];
    assert!(private_matrix_rhs(&g, b));
    assert!(!private_matrix_rhs(&g, a));
    let y = g.outputs()[0];
    g.add_output(b);
    assert!(!private_matrix_rhs(&g, b));
    g.set_outputs(vec![y]);
    let copy = g.create_value(DataType::Float32, nxrt_ir::static_shape([17, 12]));
    g.insert_node(Node::new(NodeId(1), "Identity", vec![Some(b)], vec![copy]));
    assert!(!private_matrix_rhs(&g, b));
}

#[test]
#[ignore = "requires a Drift Metal backend with the optional matrix input"]
fn metal_matrix_profile_keeps_only_aligned_imports() -> anyhow::Result<()> {
    use nxrt_ir::{TensorData, WeightRef};
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let api = backend.primitive_api;
    assert!(
        api.matrix_input.is_some(),
        "rebuild the Metal backend with nxrt_drift_matrix_input_v1"
    );
    for (matrix, columns, mapped) in [
        (true, 1024, true),
        (true, 1025, false),
        (false, 1024, false),
    ] {
        let mut api = api.clone();
        if !matrix {
            api.matrix_input = None;
        }
        let mut g = matrix_product_graph(columns);
        let w = g.inputs()[1];
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![17, columns],
                    vec![0; 17 * columns * 4],
                )
                .into(),
            ),
        );
        let mut kernel = prepare_graph_kernel(
            Device::open_device(api, 0)?,
            &g,
            crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
            &[],
            None,
        )?;
        assert_eq!(kernel.mapped_input_slots(), &[1]);
        kernel.set_profile_constants(&[false, true])?;
        assert_eq!(
            kernel.is_mapped_slot,
            [false, mapped],
            "matrix={matrix}, columns={columns}"
        );
        assert_eq!(kernel.repack_bytes, 17 * columns.next_multiple_of(4) * 4);
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_matrix_right_operand_preserves_dense_rows_and_tails() -> anyhow::Result<()> {
    let left: Vec<_> = (0..51).map(|i| (i % 7) as f32 - 2.).collect();
    for columns in [12, 13, 1024] {
        let right: Vec<_> = (0..17 * columns).map(|i| (i % 29) as f32 - 14.).collect();
        let actual = run_static_metal(&matrix_product_graph(columns), &[&left, &right])?;
        for (i, &value) in actual.iter().enumerate() {
            let expected: f32 = (0..17)
                .map(|k| left[i / columns * 17 + k] * right[k * columns + i % columns])
                .sum();
            assert_eq!(value, expected, "columns={columns} index={i}");
        }
    }
    Ok(())
}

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

pub(super) fn grouped_gate_graph(flatten: bool) -> (Graph, ValueId) {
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
fn packed_attention_cache_keeps_casts_that_are_observable() {
    use nxrt_ir::{Attribute, NodeId, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let cache = graph.create_value(DataType::Float16, static_shape([1, 1, 8, 8]));
    let cast = graph.create_value(DataType::Float32, static_shape([1, 1, 8, 8]));
    let query = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    let result = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 8]));
    for input in [cache, query] {
        graph.add_input(input);
    }
    graph.add_output(result);
    let mut widen = Node::new(NodeId(0), "Cast", vec![Some(cache)], vec![cast]);
    widen
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(widen);
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(query), Some(cast), Some(cast)],
        vec![result],
    ));
    assert_eq!(
        packed_attention_casts(&graph),
        HashMap::from([(cast, cache)])
    );
    graph.add_output(cast);
    assert!(packed_attention_casts(&graph).is_empty());
}

#[test]
fn flat_attention_cache_requires_a_single_layout_aware_consumer() {
    use nxrt_ir::{Attribute, NodeId, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 23);
    let past = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    let present = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    let updates = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
    let indices = graph.create_value(DataType::Int64, static_shape([1, 2, 1, 4]));
    let query = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
    let value = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    let mask = graph.create_value(DataType::Bool, static_shape([1, 1, 1, 8]));
    let result = graph.create_value(DataType::Float32, static_shape([1, 2, 1, 4]));
    for input in [past, updates, indices, query, value, mask] {
        graph.add_input(input);
    }
    graph.set_outputs(vec![result, present]);
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(past), Some(indices), Some(updates)],
        vec![present],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(2));
    graph.insert_node(scatter);
    graph.insert_node(Node::new(
        NodeId(1),
        "Attention",
        vec![Some(query), Some(present), Some(value), Some(mask)],
        vec![result],
    ));
    let layouts = flat_scatter_cache_layouts(&graph).unwrap();
    assert_eq!(layouts.len(), 2);
    assert_eq!(layouts[&past].shape(), [1, 1, 1, 64]);
    assert_eq!(layouts[&present].shape(), [1, 1, 1, 64]);

    let other = graph.create_value(DataType::Float32, static_shape([1, 2, 8, 4]));
    graph.insert_node(Node::new(
        NodeId(2),
        "Identity",
        vec![Some(present)],
        vec![other],
    ));
    graph.add_output(other);
    assert!(flat_scatter_cache_layouts(&graph).unwrap().is_empty());
}

#[test]
fn scatter_can_read_an_index_view_with_an_observable_expand() {
    use nxrt_ir::{Attribute, TensorData, static_shape};

    let mut graph = Graph::default();
    graph.set_opset_import(String::new(), 29);
    let scalar = graph.create_value(DataType::Int64, static_shape([1, 1, 1]));
    let shape = graph.create_value(DataType::Int64, static_shape([3]));
    let expanded = graph.create_value(DataType::Int64, static_shape([1, 1, 8]));
    let data = graph.create_value(DataType::Float16, static_shape([1, 4, 8]));
    let update = graph.create_value(DataType::Float16, static_shape([1, 1, 8]));
    let output = graph.create_value(DataType::Float16, static_shape([1, 4, 8]));
    for input in [scalar, data, update] {
        graph.add_input(input);
    }
    graph.set_initializer(
        shape,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![3],
                [1_i64, 1, 8]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Expand",
        vec![Some(scalar), Some(shape)],
        vec![expanded],
    ));
    let mut scatter = Node::new(
        NodeId(1),
        "ScatterElements",
        vec![Some(data), Some(expanded), Some(update)],
        vec![output],
    );
    scatter.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(scatter);
    graph.add_output(output);
    assert_eq!(
        scatter_index_expand(&graph, graph.node(NodeId(0)), 29),
        Some((scalar, expanded, true))
    );

    graph.add_output(expanded);
    assert_eq!(
        scatter_index_expand(&graph, graph.node(NodeId(0)), 29),
        Some((scalar, expanded, false))
    );
    assert!(reads_scatter_index(&graph, graph.node(NodeId(1)), expanded));
}

#[test]
fn guarded_slice_bounds_must_depend_only_on_shapes() {
    use nxrt_ir::{TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([3]));
    g.add_input(x);
    let [start, one, limit] = [0_i64, 1, 5].map(|n| {
        let id = g.create_value(DataType::Int64, static_shape([1]));
        g.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], n.to_le_bytes().to_vec()).into(),
            ),
        );
        id
    });
    let mut emit = |op: &str, inputs: Vec<_>, dtype| {
        let id = g.create_value(dtype, static_shape([1]));
        g.insert_node(Node::new(
            NodeId(0),
            op,
            inputs.into_iter().map(Some).collect(),
            vec![id],
        ));
        id
    };
    let length = emit("Shape", vec![x], DataType::Int64);
    let gt = emit("Greater", vec![length, one], DataType::Bool);
    let lt = emit("Less", vec![length, limit], DataType::Bool);
    let active = emit("And", vec![gt, lt], DataType::Bool);
    let end = emit("Where", vec![active, length, one], DataType::Int64);
    let out = g.create_value(DataType::Float32, static_shape([3]));
    let slice = Node::new(
        NodeId(0),
        "Slice",
        vec![Some(x), Some(start), Some(end)],
        vec![out],
    );
    assert_eq!(runtime_parameter(&g, &slice), None);
    let dynamic = g.create_value(DataType::Bool, static_shape([1]));
    g.add_input(dynamic);
    let id = g.value(end).producer().unwrap();
    let mut select = g.node(id).clone();
    select.set_input(0, Some(dynamic));
    g.replace_node(id, select);
    assert_eq!(runtime_parameter(&g, &slice), Some(2));
}

#[test]
fn patch_padding_depends_on_shape_but_never_on_runtime_values() {
    use nxrt_ir::{TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Float32, static_shape([7]));
    let shape = g.create_value(DataType::Int64, static_shape([1]));
    let neg = g.create_value(DataType::Int64, static_shape([1]));
    let step = g.create_value(DataType::Int64, static_shape([1]));
    g.set_initializer(
        step,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 4_i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let tail = g.create_value(DataType::Int64, static_shape([1]));
    let pads = g.create_value(DataType::Int64, static_shape([2]));
    let out = g.create_value(DataType::Float32, static_shape([9]));
    g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![shape]));
    g.insert_node(Node::new(NodeId(0), "Neg", vec![Some(shape)], vec![neg]));
    let unary = g.value(neg).producer().unwrap();
    g.insert_node(Node::new(
        NodeId(0),
        "Mod",
        vec![Some(neg), Some(step)],
        vec![tail],
    ));
    let mut concat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(tail), Some(tail)],
        vec![pads],
    );
    concat
        .attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(0));
    g.insert_node(concat);
    let pad = Node::new(NodeId(0), "Pad", vec![Some(x), Some(pads)], vec![out]);
    assert_eq!(runtime_parameter(&g, &pad), None);
    let data = g.create_value(DataType::Int64, static_shape([1]));
    g.add_input(data);
    let mut dynamic = g.node(unary).clone();
    dynamic.set_input(0, Some(data));
    g.replace_node(unary, dynamic);
    assert_eq!(runtime_parameter(&g, &pad), Some(1));
}

#[test]
fn whole_partition_admits_shape_derived_reshape_cast_like_and_prunes_empty_branches() {
    use nxrt_ir::{Attribute, Dim, NodeId, SymbolId, TensorData, static_shape};

    // 1) Shape-derived Reshape (Concat(Shape(x), Const)) + CastLike admission.
    let mut graph = Graph::new();
    graph.set_opset_import("", 24);
    let seq = Dim::Symbolic(SymbolId(0));
    let x = graph.create_value(DataType::Float32, vec![Dim::Static(1), seq, Dim::Static(8)]);
    let w = graph.create_value(DataType::Float32, static_shape([8, 8]));
    let mm = graph.create_value(DataType::Float32, vec![Dim::Static(1), seq, Dim::Static(8)]);
    let x_shape = graph.create_value(DataType::Int64, static_shape([3]));
    let tail = graph.create_value(DataType::Int64, static_shape([2]));
    let target = graph.create_value(DataType::Int64, static_shape([5]));
    let reshaped = graph.create_value(
        DataType::Float32,
        vec![Dim::Static(1), seq, Dim::Static(2), Dim::Static(4)],
    );
    let cast_out = graph.create_value(
        DataType::Float32,
        vec![Dim::Static(1), seq, Dim::Static(2), Dim::Static(4)],
    );
    graph.add_input(x);
    graph.add_input(w);
    graph.add_output(cast_out);
    graph.set_initializer(
        tail,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [2_i64, 4].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![mm],
    ));
    graph.insert_node(Node::new(NodeId(1), "Shape", vec![Some(mm)], vec![x_shape]));
    let mut concat = Node::new(
        NodeId(2),
        "Concat",
        vec![Some(x_shape), Some(tail)],
        vec![target],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(0));
    graph.insert_node(concat);
    graph.insert_node(Node::new(
        NodeId(3),
        "Reshape",
        vec![Some(mm), Some(target)],
        vec![reshaped],
    ));
    graph.insert_node(Node::new(
        NodeId(4),
        "CastLike",
        vec![Some(reshaped), Some(mm)],
        vec![cast_out],
    ));
    assert!(admits_source(&graph));
    assert!(admits_default_whole_partition(&graph, true));

    // A genuinely runtime-data-derived Reshape shape must still be rejected.
    let dyn_shape = graph.create_value(DataType::Int64, static_shape([4]));
    graph.add_input(dyn_shape);
    graph.replace_input(NodeId(3), 1, Some(dyn_shape));
    assert!(!admits_default_whole_partition(&graph, true));

    // 2) Empty-branch pruning drops zero-byte outputs and zero-element Concat operands.
    let mut multi = Graph::new();
    multi.set_opset_import("", 24);
    let active = multi.create_value(DataType::Float32, static_shape([1, 4, 8]));
    let empty = multi.create_value(DataType::Float32, static_shape([1, 0, 8]));
    let empty_neg = multi.create_value(DataType::Float32, static_shape([1, 0, 8]));
    let joined = multi.create_value(DataType::Float32, static_shape([1, 4, 8]));
    multi.add_input(active);
    multi.add_input(empty);
    multi.add_output(joined);
    multi.add_output(empty_neg);
    multi.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(empty)],
        vec![empty_neg],
    ));
    let mut join = Node::new(
        NodeId(1),
        "Concat",
        vec![Some(active), Some(empty_neg)],
        vec![joined],
    );
    join.attributes.insert("axis".into(), Attribute::Int(1));
    multi.insert_node(join);
    let (pruned, active_outputs) =
        prune_empty_branches(&multi, &[128, 0]).expect("empty branch should prune");
    assert_eq!(active_outputs, vec![0]);
    assert_eq!(pruned.outputs(), &[joined]);
    assert_eq!(pruned.num_nodes(), 1);
    let remaining = pruned.nodes().values().next().unwrap();
    assert_eq!(remaining.op_type, "Identity");
    assert_eq!(remaining.inputs(), &[Some(active)]);

    // Empty-output Gather with non-empty indices must NOT be pruned (preserves runtime OOB validation).
    let mut checked = Graph::new();
    checked.set_opset_import("", 24);
    let live_in = checked.create_value(DataType::Float32, static_shape([1, 4]));
    let empty_table = checked.create_value(DataType::Float32, static_shape([2, 0]));
    let nonempty_idx = checked.create_value(DataType::Int64, static_shape([1]));
    let live_out = checked.create_value(DataType::Float32, static_shape([1, 4]));
    let empty_out = checked.create_value(DataType::Float32, static_shape([1, 0]));
    checked.add_input(live_in);
    checked.add_input(empty_table);
    checked.add_input(nonempty_idx);
    checked.add_output(live_out);
    checked.add_output(empty_out);
    checked.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(live_in)],
        vec![live_out],
    ));
    checked.insert_node(Node::new(
        NodeId(1),
        "Gather",
        vec![Some(empty_table), Some(nonempty_idx)],
        vec![empty_out],
    ));
    assert!(prune_empty_branches(&checked, &[16, 0]).is_none());
}

#[test]
fn batched_matmul_defers_reduction_extent_but_requires_equal_batch_axes() {
    use nxrt_ir::{
        Dim::{Static, Symbolic},
        SymbolId,
    };
    let batch = Symbolic(SymbolId(0));
    let tokens = Symbolic(SymbolId(1));
    let inferred = Symbolic(SymbolId(2));
    let heads = Static(12);
    let accepts = |[n, h, k]: [nxrt_ir::Dim; 3], [bn, bh, bk]: [nxrt_ir::Dim; 3]| {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let a = g.create_value(DataType::Float32, vec![n, h, tokens, k]);
        let b = g.create_value(DataType::Float32, vec![bn, bh, bk, Static(64)]);
        let y = g.create_value(DataType::Float32, vec![n, h, tokens, Static(64)]);
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(b)],
            vec![y],
        ));
        g.set_inputs(vec![a, b]);
        g.add_output(y);
        admits_source(&g)
    };
    let left = [batch, heads, tokens];
    assert!(accepts(left, [batch, heads, inferred]));
    assert!(accepts(
        [batch, heads, Static(64)],
        [batch, heads, Static(64)]
    ));
    assert!(!accepts(left, [inferred, heads, tokens]));
    assert!(!accepts(left, [batch, Static(1), tokens]));
    assert!(!accepts(left, [batch, heads, Static(0)]));
    assert!(!accepts(
        [batch, heads, Static(77)],
        [batch, heads, Static(76)]
    ));
    let overflow = [Static(i32::MAX as usize), heads, tokens];
    assert!(!accepts(overflow, overflow));
}

fn high_rank_product(rhs: &[usize], out: &[usize]) -> Graph {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let a = g.create_value(DataType::Float32, static_shape([2, 3, 2, 3, 5]));
    let b = g.create_value(DataType::Float32, static_shape(rhs.iter().copied()));
    let y = g.create_value(DataType::Float32, static_shape(out.iter().copied()));
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    g.set_inputs(vec![a, b]);
    g.add_output(y);
    g
}

#[test]
fn high_rank_matmul_validates_axes_before_folding_batches() {
    let out = [2, 3, 2, 3, 1];
    assert!(admits_source(&high_rank_product(&[2, 3, 2, 5, 1], &out)));
    assert!(admits_source(&high_rank_product(&[1, 1, 1, 5, 1], &out)));
    assert!(!admits_source(&high_rank_product(&[3, 2, 2, 5, 1], &out)));
    assert!(!admits_source(&high_rank_product(&[2, 1, 2, 5, 1], &out)));
    assert!(!admits_source(&high_rank_product(
        &[5, 1],
        &[3, 2, 2, 3, 1]
    )));
    assert!(!admits_source(&high_rank_product(&[4, 1], &out)));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_high_rank_matmul_preserves_singleton_columns_and_shared_rhs() -> anyhow::Result<()> {
    let x = (0..180).map(|i| (i % 17) as f32 - 8.).collect::<Vec<_>>();
    for (shared, n) in [(false, 1), (false, 3), (true, 3)] {
        let rhs = if shared {
            vec![5, n]
        } else {
            vec![2, 3, 2, 5, n]
        };
        let w = (0..rhs.iter().product::<usize>())
            .map(|i| (i % 13) as f32 - 6.)
            .collect::<Vec<_>>();
        let g = high_rank_product(&rhs, &[2, 3, 2, 3, n]);
        let result = run_static_metal(&g, &[&x, &w])?;
        assert_eq!(result.len(), 36 * n);
        for (i, &y) in result.iter().enumerate() {
            let row = i / n;
            let start = if shared { 0 } else { row / 3 * 5 * n };
            let expected = (0..5)
                .map(|k| x[row * 5 + k] * w[start + k * n + i % n])
                .sum::<f32>();
            assert_eq!(y, expected, "shared={shared}, columns={n}, lane={i}");
        }
    }
    Ok(())
}

#[test]
fn narrow_matmul_admits_both_shape_metadata_and_direct_projection() {
    use nxrt_ir::{Dim, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let batch = Dim::Symbolic(graph.intern_symbol("batch"));
    let left = graph.create_value(
        DataType::Float16,
        vec![batch, Dim::Static(4), Dim::Static(6)],
    );
    let right = graph.create_value(DataType::Float16, static_shape([6, 8]));
    let product = graph.create_value(
        DataType::Float16,
        vec![batch, Dim::Static(4), Dim::Static(8)],
    );
    let shape = graph.create_value(DataType::Int64, static_shape([3]));
    graph.set_inputs(vec![left, right]);
    graph.set_outputs(vec![shape]);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(left), Some(right)],
        vec![product],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(product)],
        vec![shape],
    ));
    assert!(admits_source(&graph));
    graph.value_mut(right).set_shape(static_shape([1, 6, 8]));
    assert!(admits_source(&graph));
    graph.add_output(product);
    assert!(!admits_source(&graph));
    graph.value_mut(right).set_shape(static_shape([6, 8]));
    assert!(admits_source(&graph));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_symbolic_graph_stages_half_word_tails_without_writing_past_output() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, Dim};

    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    let shape = vec![rows, Dim::Static(3)];
    let x = graph.create_value(DataType::BFloat16, shape.clone());
    let wide = graph.create_value(DataType::Float32, shape.clone());
    let y = graph.create_value(DataType::BFloat16, shape);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    for (input, output, dtype) in [(x, wide, DataType::Float32), (wide, y, DataType::BFloat16)] {
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        node.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        graph.insert_node(node);
    }
    let kernel = prepare(backend.primitive_api.clone(), &graph)?;
    let input = [65_536., -3., 0.5, 7., 0., 4.].map(|x| half::bf16::from_f32(x).to_bits());
    let cpu = DeviceId::cpu();
    for rows in [1, 2, 1] {
        let shape = [rows, 3];
        let len = rows * 3;
        let mut output = [0xdead_u16; 7];
        kernel.execute(
            &[TensorView::new(
                DevicePtr(input[..len].as_ptr().cast()),
                DataType::BFloat16,
                &shape,
                &[3, 1],
                cpu,
            )],
            &mut [TensorMut::new(
                DevicePtrMut(output[..len].as_mut_ptr().cast()),
                DataType::BFloat16,
                &shape,
                &[3, 1],
                cpu,
            )],
        )?;
        assert_eq!(&output[..len], &input[..len]);
        assert!(output[len..].iter().all(|&lane| lane == 0xdead));
    }
    Ok(())
}

#[test]
fn whole_graph_index_reductions_check_axes_and_storage() {
    for (input, output, axis, accepted) in [
        (DataType::Float32, DataType::Int64, -1, true),
        (DataType::Int64, DataType::Int64, 1, true),
        (DataType::Float32, DataType::Int64, 2, false),
        (DataType::Float32, DataType::Int32, 1, false),
        (DataType::Float16, DataType::Int64, 1, false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let rows = nxrt_ir::Dim::Symbolic(graph.intern_symbol("rows"));
        let x = graph.create_value(input, vec![rows, nxrt_ir::Dim::Static(5)]);
        let y = graph.create_value(output, vec![rows, nxrt_ir::Dim::Static(1)]);
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "ArgMax", vec![Some(x)], vec![y]);
        node.attributes
            .insert("axis".into(), nxrt_ir::Attribute::Int(axis));
        graph.insert_node(node);
        assert_eq!(
            admits_source(&graph),
            accepted,
            "{input:?}->{output:?} axis {axis}"
        );
    }
}

#[test]
fn projection_may_only_restore_the_original_half_format() {
    use nxrt_ir::{Attribute, NodeId, static_shape};
    for (dtype, other) in [
        (DataType::Float16, DataType::BFloat16),
        (DataType::BFloat16, DataType::Float16),
    ] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let raw = g.create_value(dtype, static_shape([16, 32]));
        let wide = g.create_value(DataType::Float32, static_shape([16, 32]));
        let view = g.create_value(DataType::Float32, static_shape([32, 16]));
        let result = g.create_value(DataType::Float32, static_shape([32, 16]));
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![wide]);
        cast.attributes.insert("to".into(), Attribute::Int(1));
        g.insert_node(cast);
        g.insert_node(Node::new(
            NodeId(1),
            "Transpose",
            vec![Some(wide)],
            vec![view],
        ));
        g.insert_node(Node::new(
            NodeId(2),
            "Add",
            vec![Some(view), Some(view)],
            vec![result],
        ));
        assert!(widened_from(&g, view, dtype));
        assert!(!widened_from(&g, view, other));
        assert!(!widened_from(&g, result, dtype));
    }
}

#[test]
fn whole_graph_rms_admission_proves_scale_broadcast_and_storage() {
    for (dtype, channels, accepted) in [
        (DataType::Float32, 3, true),
        (DataType::Float32, 4, false),
        (DataType::Float16, 3, true),
        (DataType::Float16, 4, false),
        (DataType::BFloat16, 3, true),
        (DataType::BFloat16, 4, false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 23);
        let batch = graph.intern_symbol("batch");
        let shape = vec![nxrt_ir::Dim::Symbolic(batch), nxrt_ir::Dim::Static(3)];
        let x = graph.create_value(dtype, shape.clone());
        let scale = graph.create_value(dtype, nxrt_ir::static_shape([channels]));
        let y = graph.create_value(dtype, shape);
        graph.set_inputs(vec![x, scale]);
        graph.set_outputs(vec![y]);
        graph.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![y],
        ));
        assert_eq!(
            admits_source(&graph),
            accepted,
            "{dtype:?} scale [{channels}]"
        );
    }
}

fn normalized_conv(dtype: DataType, gated: bool) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, sum, norm, gate, y] =
        std::array::from_fn(|_| g.create_value(dtype, static_shape([2, 8, 17])));
    let [w, b] = std::array::from_fn(|_| g.create_value(dtype, static_shape([8])));
    let r = g.create_value(dtype, static_shape([2, 8, 1]));
    let filter = g.create_value(dtype, static_shape([8, 8, 1]));
    let mut gn = Node::new(
        NodeId(1),
        "GroupNormalization",
        vec![Some(if gated { sum } else { x }), Some(w), Some(b)],
        vec![norm],
    );
    gn.attributes.insert("num_groups".into(), Attribute::Int(4));
    gn.attributes.insert("epsilon".into(), Attribute::Float(0.));
    if gated {
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(r)],
            vec![sum],
        ));
        g.set_inputs(vec![x, w, b, filter, r]);
    } else {
        g.set_inputs(vec![x, w, b, filter]);
    }
    g.insert_node(gn);
    if gated {
        g.insert_node(Node::new(NodeId(2), "Swish", vec![Some(norm)], vec![gate]));
    }
    g.insert_node(Node::new(
        NodeId(3),
        "Conv",
        vec![Some(if gated { gate } else { norm }), Some(filter)],
        vec![y],
    ));
    g.set_outputs(vec![y]);
    crate::layer_normalization::FuseSwish { tensor_ops: true }
        .run(&mut g, &PassContext::new())
        .unwrap();
    g
}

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

#[test]
fn whole_graph_swish_admission_preserves_the_typed_execution_boundary() {
    for (dtype, accepted) in [
        (DataType::Float32, true),
        (DataType::Float16, true),
        (DataType::BFloat16, true),
        (DataType::Int32, false),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 24);
        let input = graph.create_named_value("x", dtype, nxrt_ir::static_shape([5]));
        let output = graph.create_named_value("y", dtype, nxrt_ir::static_shape([5]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Swish",
            vec![Some(input)],
            vec![output],
        ));
        graph.validate().unwrap();
        assert_eq!(admits_source(&graph), accepted, "{dtype:?} Swish");
    }
}

#[test]
fn whole_graph_recurrence_admission_preserves_typed_singletons_and_fusion() {
    use nxrt_ir::{Attribute, Dim, static_shape};

    for (tokens, state_type, fused, accepted) in [
        (None, DataType::Float32, false, false),
        (Some(0), DataType::Float32, false, false),
        (Some(2), DataType::BFloat16, false, false),
        (Some(2), DataType::Float32, false, true),
        (None, DataType::Float32, true, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let time = match tokens {
            Some(count) => Dim::Static(count),
            None => Dim::Symbolic(graph.intern_symbol("time")),
        };
        let token_shape = vec![Dim::Static(1), time, Dim::Static(2)];
        let [q, k, v, y] =
            [(); 4].map(|()| graph.create_value(DataType::Float32, token_shape.clone()));
        let [past, present] =
            [(); 2].map(|()| graph.create_value(state_type, static_shape([1, 1, 2, 2])));
        graph.set_inputs(vec![q, k, v, past]);
        let mut node = Node::new(
            NodeId(0),
            "LinearAttention",
            vec![Some(q), Some(k), Some(v), Some(past)],
            vec![y, present],
        );
        for name in ["q_num_heads", "kv_num_heads"] {
            node.attributes.insert(name.into(), Attribute::Int(1));
        }
        node.attributes
            .insert("update_rule".into(), Attribute::String(b"linear".to_vec()));
        graph.insert_node(node);
        let output = if fused {
            let output = graph.create_value(DataType::Float32, token_shape);
            graph.insert_node(Node::new(NodeId(1), "Neg", vec![Some(y)], vec![output]));
            output
        } else {
            y
        };
        graph.set_outputs(vec![output, present]);
        graph.validate().unwrap();
        assert_eq!(
            admits_source(&graph),
            accepted,
            "{tokens:?} tokens, {state_type:?} state, adjacent compute={fused}"
        );
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_rms_accepts_intermediate_rank_resolved_by_shape_specialization() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, Dim, TensorData, static_shape};
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 23);
    let rank_cut = Dim::Symbolic(graph.intern_symbol("rank_cut"));
    let x = graph.create_value(DataType::Float32, static_shape([1, 1, 3]));
    let control = graph.create_value(DataType::Float32, vec![rank_cut]);
    let scale = graph.create_value(DataType::Float32, static_shape([3]));
    let complete = graph.create_value(DataType::Int64, static_shape([3]));
    let start = graph.create_value(DataType::Int64, static_shape([1]));
    let tail_rank = Dim::Symbolic(graph.intern_symbol("tail_rank"));
    let tail = graph.create_value(DataType::Int64, vec![tail_rank]);
    let end = graph.create_value(DataType::Int64, static_shape([1]));
    let compact = graph.create_value(DataType::Float32, Vec::new());
    let normalized = graph.create_value(DataType::Undefined, Vec::new());
    graph.mark_value_shape_unknown(compact);
    graph.mark_value_shape_unknown(normalized);
    let final_shape = graph.create_value(DataType::Int64, static_shape([1]));
    for id in [end, final_shape] {
        graph.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], 3_i64.to_le_bytes().to_vec()).into(),
            ),
        );
    }
    let output = graph.create_value(DataType::Float32, static_shape([3]));
    graph.set_inputs(vec![x, control, scale]);
    graph.set_outputs(vec![output]);
    for (op, input, out) in [
        ("Shape", vec![x], complete),
        ("Shape", vec![control], start),
        ("Slice", vec![complete, start, end], tail),
        ("Reshape", vec![x, tail], compact),
        ("RMSNormalization", vec![compact, scale], normalized),
        ("Reshape", vec![normalized, final_shape], output),
    ] {
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            input.into_iter().map(Some).collect(),
            vec![out],
        ));
    }
    assert!(admits_source(&graph));
    let kernel = prepare(backend.primitive_api.clone(), &graph)?;
    let data = [1_f32, 2., 3.];
    let control = [0_f32; 2];
    let gains = [1_f32; 3];
    let cpu = DeviceId::cpu();
    let d = (14_f32 / 3. + 1e-5).sqrt();
    for cut in [1, 2, 1] {
        let mut out = [f32::NAN; 3];
        kernel.execute(
            &[
                TensorView::new(
                    DevicePtr(data.as_ptr().cast()),
                    DataType::Float32,
                    &[1, 1, 3],
                    &[3, 3, 1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(control.as_ptr().cast()),
                    DataType::Float32,
                    &[cut],
                    &[1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(gains.as_ptr().cast()),
                    DataType::Float32,
                    &[3],
                    &[1],
                    cpu,
                ),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &[3],
                &[1],
                cpu,
            )],
        )?;
        assert!(
            out.into_iter()
                .zip(data)
                .all(|(actual, x)| (actual - x / d).abs() < 1e-6),
            "{out:?}"
        );
    }
    Ok(())
}

fn channel_product(rhs: [usize; 4]) -> Graph {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, n] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([2, 3, 2, 4])));
    let [s, b] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([3])));
    let w = g.create_value(DataType::Float32, static_shape(rhs));
    let y = g.create_value(DataType::Float32, static_shape([2, 3, 2, 1]));
    g.set_inputs(vec![x, s, b, w]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "InstanceNormalization",
        vec![Some(x), Some(s), Some(b)],
        vec![n],
    ));
    g.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(n), Some(w)],
        vec![y],
    ));
    g
}

#[test]
fn whole_graph_instance_statistics_reject_invalid_attributes() {
    for (name, value) in [
        ("epsilon", nxrt_ir::Attribute::Float(-1.)),
        ("axis", nxrt_ir::Attribute::Int(0)),
    ] {
        let mut g = channel_product([2, 3, 4, 1]);
        let norm = g
            .nodes()
            .values()
            .find(|n| n.op_type == "InstanceNormalization")
            .unwrap()
            .id();
        g.node_mut(norm).attributes_mut().insert(name.into(), value);
        assert!(!admits_source(&g));
    }
}

#[test]
fn whole_graph_requires_matching_outer_product_axes() {
    assert!(admits_source(&channel_product([2, 3, 4, 1])));
    for rhs in [[3, 2, 4, 1], [2, 1, 4, 1], [2, 3, 5, 1]] {
        assert!(!admits_source(&channel_product(rhs)));
    }
}

fn mask_cast_graph() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(DataType::Bool, nxrt_ir::static_shape([1, 3]));
    let y = g.create_value(DataType::Float32, nxrt_ir::static_shape([1, 3]));
    g.add_input(x);
    g.add_output(y);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(x)], vec![y]);
    cast.attributes.insert(
        "to".into(),
        nxrt_ir::Attribute::Int(DataType::Float32.to_onnx().into()),
    );
    g.insert_node(cast);
    g
}

#[test]
fn attention_length_must_be_immutable_and_uniform_across_the_batch() {
    use nxrt_ir::{TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let lengths = g.create_value(DataType::Int64, static_shape([2]));
    let mut ports = vec![None; 7];
    ports[6] = Some(lengths);
    let node = Node::new(NodeId(0), "Attention", ports, vec![]);
    for (values, expected) in [([7i64, 6], None), ([7, 7], Some(7))] {
        let data = TensorData::from_raw(
            DataType::Int64,
            vec![2],
            values.into_iter().flat_map(i64::to_le_bytes).collect(),
        );
        g.set_initializer(lengths, WeightRef::Inline(data.into()));
        assert_eq!(uniform_attention_length(&g, &node), expected);
    }
    g.add_input(lengths);
    assert_eq!(uniform_attention_length(&g, &node), None);
}

#[test]
fn high_rank_bool_selection_preserves_broadcast_axes() {
    let mut g = Graph::new();
    let shape = [1, 2, 1, 3, 4, 5];
    let mask = g.create_value(DataType::Bool, nxrt_ir::static_shape(shape));
    assert_eq!(tensor(&g, mask).unwrap().shape(), [2, 3, 4, 5]);
    assert_eq!(
        aligned_wire(&[1, 2, 1, 1, 4, 1], &shape),
        Some([2, 1, 4, 1])
    );
    assert_eq!(aligned_wire(&[3, 1, 5], &shape), Some([1, 3, 1, 5]));
    assert_eq!(aligned_wire(&[1], &[2, 3, 4, 5, 6]), None);
}

#[test]
fn bool_feeds_use_words_only_inside_the_graph() {
    let mut g = mask_cast_graph();
    assert!(admits_source(&g));
    assert_eq!(
        [0, 1, 255].map(bool_word).map(i32::from_le_bytes),
        [0, 1, 1]
    );
    g.add_output(g.inputs()[0]);
    assert!(!admits_source(&g));
}

#[test]
#[ignore = "requires the Metal backend"]
fn metal_bool_feed_updates_an_odd_byte_view() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::DeviceId;
    let path =
        std::env::var_os(crate::BACKEND_PATH).ok_or_else(|| anyhow::anyhow!("select Metal"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    let kernel = prepare(backend.primitive_api.clone(), &mask_cast_graph())?;
    for data in [[9u8, 0, 1, 255], [9, 1, 0, 0]] {
        let feed = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Bool,
            &[1, 3],
            &[3, 1],
            DeviceId::cpu(),
        )
        .with_byte_offset(1);
        let mut y = [-1f32; 4];
        kernel.execute(
            &[feed],
            &mut [TensorMut::new(
                DevicePtrMut(y.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 3],
                &[3, 1],
                DeviceId::cpu(),
            )],
        )?;
        assert_eq!(
            y,
            [
                f32::from(data[1] != 0),
                f32::from(data[2] != 0),
                f32::from(data[3] != 0),
                -1.
            ]
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_coalesced_prefill_preserves_kv_heads_and_partial_stripes() -> anyhow::Result<()> {
    check_coalesced_prefill(1, 1026, 1030, 132, 156)?;
    // Complete query tiles, a partial last key tile and grouped KV heads.
    for width in (64..=128).step_by(8) {
        check_coalesced_prefill(1, 1024, 1030, width, width)?;
    }
    // Slide the last group by 31, 30 and one row. The odd lengths
    // also exercise the single-row fallback on devices without tiles.
    check_coalesced_prefill(1, 257, 258, 64, 64)?;
    check_coalesced_prefill(1, 1186, 1186, 64, 64)?;
    check_coalesced_prefill(2, 319, 386, 72, 72)?;
    check_coalesced_prefill(2, 1025, 130, 64, 64)?;
    check_coalesced_prefill(2, 1024, 1030, 72, 72)?;
    check_coalesced_prefill(3, 1024, 1030, 128, 128)?;
    Ok(())
}

#[cfg(test)]
fn check_coalesced_prefill(
    batch: usize,
    n: usize,
    m: usize,
    d: usize,
    v: usize,
) -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [q, k, value, y] = [
        [batch, 4, n, d],
        [batch, 2, m, d],
        [batch, 2, m, v],
        [batch, 4, n, v],
    ]
    .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
    g.set_inputs(vec![q, k, value]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(value)],
        vec![y],
    ));
    // The final Q/K channel sets the logit. Each value lane carries
    // the key sign scaled by a distinct factor within its own KV head.
    let sign = |row: usize| if row.is_multiple_of(2) { 1.0f32 } else { -1.0 };
    let mut q = vec![0.; batch * 4 * n * d];
    let mut k = vec![0.; batch * 2 * m * d];
    for (i, row) in q.chunks_exact_mut(d).enumerate() {
        row[d - 1] = sign(i + i / n / 4) * (d as f32).sqrt();
    }
    for (i, row) in k.chunks_exact_mut(d).enumerate() {
        row[d - 1] = sign(i) * sign(i / m);
    }
    let factor = |h: usize, c: usize| (h * v + c + 1) as f32 / (batch * 2 * v) as f32;
    let values = (0..batch * 2 * m * v)
        .map(|i| sign(i / v) * factor(i / v / m, i % v))
        .collect::<Vec<_>>();
    let out = run_static_metal(&g, &[&q, &k, &values])?;
    for (i, actual) in out.into_iter().enumerate() {
        let h = i / v / n / 2;
        let expected = sign(i / v + h / 2) * sign(h) * factor(h, i % v) * 1.0f32.tanh();
        assert!(
            (actual - expected).abs() < 1e-4,
            "lane {i}: {actual} vs {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_batched_attention_keeps_query_pairs_and_kv_groups() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let (n, m, d, v) = (1026, 1028, 12, 20);
    let [q, k, value, y] = [[2, 4, n, d], [2, 2, m, d], [2, 2, m, v], [2, 4, n, v]]
        .map(|shape| g.create_value(DataType::Float32, static_shape(shape)));
    g.set_inputs(vec![q, k, value]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(value)],
        vec![y],
    ));
    let sign = |i: usize| if i.is_multiple_of(2) { 1.0f32 } else { -1.0 };
    let mut query = vec![0.; 8 * n * d];
    let mut key = vec![0.; 4 * m * d];
    for (i, row) in query.chunks_exact_mut(d).enumerate() {
        row[d - 1] = if i / n < 4 {
            sign(i + i / n) * (d as f32).sqrt()
        } else {
            1e30
        };
    }
    for (i, row) in key.chunks_exact_mut(d).enumerate() {
        row[d - 1] = match i / m {
            0 | 1 => sign(i),
            2 => sign(i) * 1e30,
            _ => -1e30,
        };
    }
    // Batch two has tied positive infinities or a fully blocked row.
    // Zero probability must suppress NaN values at the other positions.
    let factor = |h: usize, c: usize| (h * v + c + 1) as f32 / 128.;
    let values = (0..4 * m * v)
        .map(|i| {
            let h = i / v / m;
            if h == 3 || (h == 2 && sign(i / v) < 0.) {
                f32::NAN
            } else {
                sign(i / v) * factor(h, i % v)
            }
        })
        .collect::<Vec<_>>();
    let result = run_static_metal(&g, &[&query, &key, &values])?;
    for (i, actual) in result.into_iter().enumerate() {
        let row = i / v;
        let h = row / n / 2;
        let expected = factor(h, i % v)
            * match h {
                0 | 1 => sign(row + row / n) * 1.0f32.tanh(),
                2 => 1.,
                _ => 0.,
            };
        assert!(
            (actual - expected).abs() < 1e-5,
            "lane {i}: {actual} vs {expected}"
        );
    }
    Ok(())
}

pub(super) fn run_static_metal(g: &Graph, data: &[&[f32]]) -> anyhow::Result<Vec<f32>> {
    run_typed_metal(g, data, DataType::Float32, f32::NAN)
}

pub(super) fn run_typed_metal<T: Copy + 'static>(
    g: &Graph,
    data: &[&[T]],
    dtype: DataType,
    sentinel: T,
) -> anyhow::Result<Vec<T>> {
    let path = std::env::var_os(crate::BACKEND_PATH)
        .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    run_on_api(backend.primitive_api.clone(), g, data, dtype, sentinel)
}

fn run_on_api<T: Copy + 'static>(
    api: Api,
    g: &Graph,
    data: &[&[T]],
    dtype: DataType,
    sentinel: T,
) -> anyhow::Result<Vec<T>> {
    assert!(
        g.inputs()
            .iter()
            .chain(g.outputs())
            .all(|&id| g.value(id).dtype() == dtype)
    );
    use std::any::TypeId;
    let storage = match dtype {
        DataType::Float32 => TypeId::of::<f32>(),
        DataType::Int64 => TypeId::of::<i64>(),
        DataType::Float16 | DataType::BFloat16 => TypeId::of::<u16>(),
        _ => panic!("unsupported Metal test dtype {dtype:?}"),
    };
    assert_eq!(TypeId::of::<T>(), storage);
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};
    assert!(admits_source(g));
    let kernel = prepare(api, g)?;
    let layout = |&id: &ValueId| {
        let dims = logical_shape(g, id).unwrap();
        let strides = compute_contiguous_strides(&dims).unwrap();
        (dims, strides)
    };
    assert_eq!(data.len(), g.inputs().len());
    let inputs = g.inputs().iter().map(layout).collect::<Vec<_>>();
    let feeds = inputs
        .iter()
        .zip(data)
        .map(|((dims, strides), values)| {
            assert_eq!(values.len(), dims.iter().product::<usize>());
            TensorView::new(
                DevicePtr(values.as_ptr().cast()),
                dtype,
                dims,
                strides,
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let (dims, strides) = layout(&g.outputs()[0]);
    let mut result = vec![sentinel; dims.iter().product()];
    kernel.execute(
        &feeds,
        &mut [TensorMut::new(
            DevicePtrMut(result.as_mut_ptr().cast()),
            dtype,
            &dims,
            &strides,
            DeviceId::cpu(),
        )],
    )?;
    Ok(result)
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_channel_statistics_and_independent_products() -> anyhow::Result<()> {
    let graph = channel_product([2, 3, 4, 1]);
    let data = [
        (0..48).map(|i| i as f32).collect::<Vec<_>>(),
        vec![1., 2., -1.],
        vec![3., -1., 2.],
        (0..24).map(|i| (i / 4 + 1) as f32).collect(),
    ];
    let result = run_static_metal(&graph, &data.each_ref().map(Vec::as_slice))?;
    for (i, y) in result.iter().enumerate() {
        let c = i / 2 % 3;
        let z = if i % 2 == 0 { -2. } else { 2. };
        let expected =
            4. * (i / 2 + 1) as f32 * (z / (5.25f32 + 1e-5).sqrt() * data[1][c] + data[2][c]);
        assert!(
            (y - expected).abs() < 1e-3,
            "{i}: got {y}, expected {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_channel_statistics_reduce_only_the_spatial_suffix() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, y] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([2, 2, 3])));
    let [s, b] = [(); 2].map(|_| g.create_value(DataType::Float32, static_shape([2])));
    g.set_inputs(vec![x, s, b]);
    g.set_outputs(vec![y]);
    g.insert_node(Node::new(
        NodeId(0),
        "InstanceNormalization",
        vec![Some(x), Some(s), Some(b)],
        vec![y],
    ));
    let data = [1f32, 2., 3., 0., 0., 0., 10., 9., 8., -3., -2., -1.];
    let gain = [1f32, 2.];
    let bias = [0f32, 1.];
    let out = run_static_metal(&g, &[&data, &gain, &bias])?;
    let d = 1. / (2f32 / 3. + 1e-5).sqrt();
    for (actual, expected) in out.into_iter().zip([
        -d,
        0.,
        d,
        1.,
        1.,
        1.,
        d,
        0.,
        -d,
        1. - 2. * d,
        1.,
        1. + 2. * d,
    ]) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "got {actual}, expected {expected}"
        );
    }
    Ok(())
}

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

fn conv1d_filter_graph(batch: usize, channels: usize, taps: usize) -> Graph {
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

fn grouped_temporal_graph(batch: usize, groups: usize, taps: usize) -> Graph {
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

fn row_gather_graph(batched: bool) -> Graph {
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

fn filter_view_graph(transposed: bool, batch: usize, oc: usize) -> (Graph, NodeId) {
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

fn batched_affine(trans_b: bool, bias_width: usize, version: u64) -> Graph {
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

fn packed_nearest_graph(dtype: DataType) -> Graph {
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

#[test]
fn packed_nearest_checks_dtype_and_shape_controls() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = packed_nearest_graph(dtype);
        assert!(admits_source(&g));
        let resize = g.value(g.outputs()[0]).producer().unwrap();
        g.node_mut(resize)
            .attributes_mut()
            .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![2]));
        assert!(!admits_source(&g));
    }
    assert!(!admits_source(&packed_nearest_graph(DataType::Int32)));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_nearest_preserves_bits_across_rows() -> anyhow::Result<()> {
    let data = [
        0x8000u16, 0, 1, 0x7c01, 0x7fc2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ];
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let out = run_typed_metal(&packed_nearest_graph(dtype), &[&data], dtype, 0xdead)?;
        assert_eq!(
            out,
            data.into_iter().flat_map(|v| [v; 3]).collect::<Vec<_>>()
        );
    }
    Ok(())
}

pub(super) fn group_graph(dtype: DataType, shape: &[usize], eps: f32) -> Graph {
    use nxrt_ir::{Attribute, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, y] =
        std::array::from_fn(|_| g.create_value(dtype, static_shape(shape.iter().copied())));
    let [scale, bias] = std::array::from_fn(|_| g.create_value(dtype, static_shape([4])));
    let mut norm = Node::new(
        NodeId(0),
        "GroupNormalization",
        vec![Some(x), Some(scale), Some(bias)],
        vec![y],
    );
    norm.attributes
        .insert("num_groups".into(), Attribute::Int(2));
    norm.attributes
        .insert("epsilon".into(), Attribute::Float(eps));
    g.insert_node(norm);
    g.set_inputs(vec![x, scale, bias]);
    g.set_outputs(vec![y]);
    g
}

fn doubled_graph(channels: usize, width: usize, dtype: DataType) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [x, up, w, y] = [
        [2, channels, 3, width],
        [2, channels, 6, 2 * width],
        [32, channels, 3, 3],
        [2, 32, 6, 2 * width],
    ]
    .map(|shape| g.create_value(dtype, static_shape(shape)));
    let scales = g.create_value(DataType::Float32, static_shape([2]));
    g.set_initializer(
        scales,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [2f32; 2].into_iter().flat_map(f32::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut resize = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(x), None, Some(scales)],
        vec![up],
    );
    resize
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![-1, 2]));
    for (k, v) in [
        ("coordinate_transformation_mode", "asymmetric"),
        ("nearest_mode", "floor"),
    ] {
        resize
            .attributes
            .insert(k.into(), Attribute::String(v.into()));
    }
    g.insert_node(resize);
    let mut conv = Node::new(NodeId(1), "Conv", vec![Some(up), Some(w)], vec![y]);
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![1; 4]));
    g.insert_node(conv);
    g.set_inputs(vec![x, w]);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn doubled_resize_requires_private_exact_sampling() {
    let matched = |g: &Graph| {
        let n = g.node(NodeId(0));
        doubled_conv(g, n, n.outputs()[0].unwrap())
    };
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for channels in [12, 32] {
            let source = doubled_graph(channels, 12, dtype);
            let conv = source.node(matched(&source).unwrap());
            let mut call =
                fixed::spatial::Spatial::conv(&source, conv, None, Some(source.inputs()[0]));
            assert_eq!(fixed::select(&source, &call).is_some(), channels == 32);
            call.attributes
                .insert("pads".into(), nxrt_ir::Attribute::Ints(vec![0; 4]));
            assert!(fixed::select(&source, &call).is_none());
        }
    }
    let mut g = doubled_graph(32, 12, DataType::Float32);
    assert_eq!(matched(&g), Some(NodeId(1)));
    assert!(matched(&doubled_graph(32, 11, DataType::Float32)).is_none());
    for (key, val) in [
        ("mode", "linear"),
        ("coordinate_transformation_mode", "half_pixel"),
        ("nearest_mode", "ceil"),
    ] {
        let mut other = g.clone();
        other
            .node_mut(NodeId(0))
            .attributes_mut()
            .insert(key.into(), nxrt_ir::Attribute::String(val.into()));
        assert!(matched(&other).is_none());
    }
    let up = g.node(NodeId(0)).outputs()[0].unwrap();
    let mut shared = g.clone();
    let side = shared.create_value(DataType::Float32, nxrt_ir::static_shape([2, 32, 6, 24]));
    shared.insert_node(Node::new(NodeId(2), "Neg", vec![Some(up)], vec![side]));
    shared.add_output(side);
    assert!(matched(&shared).is_none());
    let mut scaled = g.clone();
    let scales = scaled.node(NodeId(0)).inputs()[2].unwrap();
    scaled.set_initializer(
        scales,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [2.01f32, 2.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    assert!(matched(&scaled).is_none());
    g.add_output(up);
    assert!(matched(&g).is_none());
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_doubled_resize_checks_halos_and_fallback() -> anyhow::Result<()> {
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let device = {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select the native Drift Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        Device::open_device(backend.primitive_api.clone(), 0)?
    };
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    {
        // A serialized call retains the logical FP32 filter and its Cast.
        // Replay must bind the raw half port without rediscovering the region.
        let mut mixed = doubled_graph(32, 12, DataType::Float32);
        let x = mixed.inputs()[0];
        let w = mixed.inputs()[1];
        let raw = mixed.create_value(DataType::BFloat16, nxrt_ir::static_shape([32, 32, 3, 3]));
        mixed.set_inputs(vec![x, raw]);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![w]);
        cast.attributes.insert(
            "to".into(),
            nxrt_ir::Attribute::Int(DataType::Float32.to_onnx().into()),
        );
        mixed.insert_node(cast);
        let activations = (0..2 * 32 * 3 * 12)
            .flat_map(|i| ((i % 7) as f32 / 8.).to_le_bytes())
            .collect::<Vec<_>>();
        let weights = (0..32 * 32 * 9)
            .flat_map(|i| {
                half::bf16::from_f32(((i % 5) as f32 - 2.) / 16.)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect::<Vec<_>>();
        crate::drift::graph::replay::planned_with_inputs(
            mixed,
            "ResizeConv",
            &[&activations, &weights],
        )?;
    }
    // Every tap, partial tiles, multiple batches, and a filter that
    // cannot take the direct path. Preserve low FP32 bits and skip
    // padded Inf products in the border repair.
    for (channels, dtype) in [
        (32, DataType::Float32),
        (12, DataType::Float32),
        (32, DataType::Float16),
        (32, DataType::BFloat16),
        (12, DataType::Float16),
    ] {
        let g = doubled_graph(channels, 12, dtype);
        #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
        let g = {
            let mut info = device.info()?;
            let program = plan::discover(&g, &info, true, &[], device.api())?;
            let planned = program.program.graph();
            let calls = |graph: &Graph| {
                graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == "ResizeConv")
                    .count()
            };
            assert_eq!(calls(planned), usize::from(channels == 32));
            info.max_workgroup_bytes = 0;
            assert_eq!(
                calls(
                    plan::discover(&g, &info, true, &[], device.api())?
                        .program
                        .graph()
                ),
                0
            );
            if channels != 32 {
                assert_eq!(planned.num_nodes(), 2);
                g
            } else if dtype == DataType::Float32 {
                crate::drift::graph::replay::planned(g, "ResizeConv")?
            } else {
                let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(planned))?;
                drop(program);
                drop(g);
                let reloaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
                assert!(plan::lowered(&reloaded, true)?.is_some());
                assert!(dense_filter_port(&reloaded, reloaded.inputs()[1]).is_none());
                reloaded
            }
        };
        let gain = if dtype == DataType::Float32 {
            1. + 1. / 8192.
        } else {
            1.
        };
        let x = (0..2 * channels * 36)
            .map(|i| ((i % 71) + 1) as f32)
            .collect::<Vec<_>>();
        let mut w = vec![0.; 32 * channels * 9];
        for c in 0..32 {
            w[(c * channels + c % channels) * 9 + c % 9] =
                if c == 0 { f32::INFINITY } else { gain };
        }
        let result = if dtype == DataType::Float32 {
            run_static_metal(&g, &[&x, &w])?
        } else {
            let bits = |&v: &f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            };
            let packed = [
                x.iter().map(bits).collect::<Vec<_>>(),
                w.iter().map(bits).collect::<Vec<_>>(),
            ];
            run_typed_metal(&g, &[&packed[0], &packed[1]], dtype, 0xdead)?
                .into_iter()
                .map(|v| {
                    if dtype == DataType::Float16 {
                        half::f16::from_bits(v).to_f32()
                    } else {
                        half::bf16::from_bits(v).to_f32()
                    }
                })
                .collect()
        };
        assert_eq!(result.len(), 2 * 32 * 6 * 24);
        for (i, actual) in result.into_iter().enumerate() {
            let b = i / (32 * 6 * 24);
            let c = i / (6 * 24) % 32;
            let row = (i / 24 % 6 + c % 9 / 3).wrapping_sub(1);
            let col = (i % 24 + c % 3).wrapping_sub(1);
            let base = (b * channels + c % channels) * 36;
            let expected = if row >= 6 || col >= 24 {
                0.
            } else if c == 0 {
                f32::INFINITY
            } else {
                x[base + row / 2 * 12 + col / 2] * gain
            };
            assert_eq!(actual, expected, "channels={channels}, index={i}");
        }
    }
    Ok(())
}

fn grouped_resize_graph(input: &[usize], output: &[usize]) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = group_graph(DataType::Float32, input, 1e-5);
    let y = g.outputs()[0];
    let z = g.create_value(DataType::Float32, static_shape(input.iter().copied()));
    let out = g.create_value(DataType::Float32, static_shape(output.iter().copied()));
    let sizes = g.create_value(DataType::Int64, static_shape([2]));
    g.set_initializer(
        sizes,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [9i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    g.insert_node(Node::new(NodeId(1), "Tanh", vec![Some(y)], vec![z]));
    let mut resize = Node::new(
        NodeId(2),
        "Resize",
        vec![Some(z), None, None, Some(sizes)],
        vec![out],
    );
    resize.attributes.insert(
        "axes".into(),
        Attribute::Ints(vec![-1, input.len() as i64 - 2]),
    );
    g.insert_node(resize);
    g.set_outputs(vec![out]);
    g
}

fn bilinear_graph(dtype: DataType, coord: &str) -> Graph {
    use nxrt_ir::{Attribute, TensorData, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_value(dtype, static_shape([2, 2, 2, 3]));
    let y = g.create_value(dtype, static_shape([2, 2, 3, 5]));
    let sizes = g.create_value(DataType::Int64, static_shape([2]));
    g.set_initializer(
        sizes,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [5i64, 3].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .into(),
        ),
    );
    let mut node = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(x), None, None, Some(sizes)],
        vec![y],
    );
    node.attributes
        .insert("axes".into(), Attribute::Ints(vec![-1, 2]));
    for (key, val) in [
        ("mode", "linear"),
        ("coordinate_transformation_mode", coord),
    ] {
        node.attributes
            .insert(key.into(), Attribute::String(val.into()));
    }
    g.insert_node(node);
    g.add_input(x);
    g.add_output(y);
    g
}

#[test]
fn linear_resize_graph_requires_supported_sampling() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let mut g = bilinear_graph(dtype, "align_corners");
        let mut leading = bilinear_graph(dtype, "align_corners");
        leading
            .node_mut(NodeId(0))
            .attributes_mut()
            .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![1, 2]));
        assert!(!admits_source(&leading));
        assert!(admits_source(&g));
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("antialias".into(), nxrt_ir::Attribute::Int(1));
        assert!(!admits_source(&g));
        assert!(!admits_source(&bilinear_graph(dtype, "tf_crop_and_resize")));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_linear_resize_graph_interpolates_both_axes() -> anyhow::Result<()> {
    let input = (0..24).map(|i| i as f32).collect::<Vec<_>>();
    let expected = (0..60)
        .map(|i| ((i / 15) * 6) as f32 + (i / 5 % 3) as f32 * 1.5 + (i % 5) as f32 * 0.5)
        .collect::<Vec<_>>();
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let g = bilinear_graph(dtype, "align_corners");
        if dtype == DataType::Float32 {
            assert_eq!(run_static_metal(&g, &[&input])?, expected);
        } else {
            let pack = |values: &[f32]| {
                values
                    .iter()
                    .map(|&x| {
                        if dtype == DataType::Float16 {
                            half::f16::from_f32(x).to_bits()
                        } else {
                            half::bf16::from_f32(x).to_bits()
                        }
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                run_typed_metal(&g, &[&pack(&input)], dtype, 0xdead)?,
                pack(&expected)
            );
        }
    }
    let out = run_static_metal(&bilinear_graph(DataType::Float32, "half_pixel"), &[&input])?;
    for (i, &v) in out.iter().enumerate() {
        let col = ((i % 5) as f32 * 0.6 - 0.2).clamp(0., 2.);
        assert!((v - (i / 15 * 6) as f32 - (i / 5 % 3) as f32 * 1.5 - col).abs() < 4e-6);
    }
    Ok(())
}

#[test]
fn grouped_resize_checks_precision_and_axis_order() {
    use nxrt_ir::Attribute;
    let mut g = grouped_resize_graph(&[2, 4, 1, 3], &[2, 4, 2, 9]);
    assert!(admits_source(&grouped_resize_graph(
        &[2, 4, 1, 1, 3],
        &[2, 4, 1, 2, 9]
    )));
    assert!(!admits_source(&grouped_resize_graph(
        &[2, 4, 2, 1, 3],
        &[2, 4, 2, 2, 9]
    )));
    assert!(!admits_source(&grouped_resize_graph(
        &[1, 4, 2, 1, 3],
        &[1, 4, 1, 2, 9]
    )));
    assert!(admits_source(&g));
    let resize = g.value(g.outputs()[0]).producer().unwrap();
    assert_eq!(resize_axes(g.node(resize), 29, 4), Some(vec![3, 2]));
    assert_eq!(resize_axes(g.node(resize), 17, 4), None);
    g.node_mut(resize)
        .attributes_mut()
        .insert("axes".into(), Attribute::Ints(vec![2, -2]));
    assert!(!admits_source(&g));
    let mut g = grouped_resize_graph(&[2, 4, 1, 3], &[2, 4, 2, 9]);
    let norm = g
        .nodes()
        .values()
        .find(|n| n.op_type == "GroupNormalization")
        .unwrap()
        .id();
    for (key, value) in [("stash_type", 10), ("num_groups", 3)] {
        g.node_mut(norm)
            .attributes_mut()
            .insert(key.into(), Attribute::Int(value));
        assert!(!admits_source(&g));
        g.node_mut(norm).attributes_mut().remove(key);
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_grouped_resize_preserves_batches_and_affine_channels() -> anyhow::Result<()> {
    let data = (0..24).map(|i| i as f32 - 12.).collect::<Vec<_>>();
    let gain = [1., -0.5, 2., 0.25];
    let bias = [0., 1., -1., 0.25];
    let out = run_static_metal(
        &grouped_resize_graph(&[2, 4, 1, 3], &[2, 4, 2, 9]),
        &[&data, &gain, &bias],
    )?;
    let clip = run_static_metal(
        &grouped_resize_graph(&[2, 4, 1, 1, 3], &[2, 4, 1, 2, 9]),
        &[&data, &gain, &bias],
    )?;
    assert_eq!(clip, out);
    assert_eq!(out.len(), 144);
    for (i, &actual) in out.iter().enumerate() {
        let channel = i / 18 % 4;
        let col = (i % 9) / 3 + 3 * (channel % 2);
        let normalized = (col as f32 - 2.5) / (35f32 / 12. + 1e-5).sqrt();
        let expected = (normalized * gain[channel] + bias[channel]).tanh();
        assert!(
            (actual - expected).abs() < 2e-5,
            "{i}: {actual} vs {expected}"
        );
    }
    Ok(())
}

#[test]
fn grouped_channel_layouts_are_admitted() {
    for shape in [&[2, 4, 8][..], &[2, 4, 2, 4], &[2, 4, 2, 2, 2]] {
        assert!(admits_source(&group_graph(DataType::Float32, shape, 0.25)));
    }
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_group_affine_uses_centered_statistics_per_batch_and_group() -> anyhow::Result<()> {
    let gain = [1.3f32, -0.7, 2.5, 0.1];
    let bias = [-0.2, 0.5, 1.5, 0.8];
    let offsets = [8192., -8192., 4096., -4096.];
    let mut data = Vec::new();
    let mut expected = Vec::new();
    for (row, offset) in offsets.into_iter().enumerate() {
        let d = (row + 1) as f32;
        for (side, delta) in [-d, d].into_iter().enumerate() {
            let channel = row % 2 * 2 + side;
            data.extend([offset + delta; 8]);
            let normalized = delta * (d * d + 0.25).sqrt().recip();
            expected.extend([normalized * gain[channel] + bias[channel]; 8]);
        }
    }
    for shape in [&[2, 4, 8][..], &[2, 4, 2, 4], &[2, 4, 2, 2, 2]] {
        let actual = run_static_metal(
            &group_graph(DataType::Float32, shape, 0.25),
            &[&data, &gain, &bias],
        )?;
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!((a - e).abs() < 2e-5, "{shape:?} index {i}: {a} vs {e}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_packed_group_retains_small_variance_at_large_offsets() -> anyhow::Result<()> {
    for (dtype, step) in [(DataType::Float16, 1.), (DataType::BFloat16, 8.)] {
        let bits = |v| {
            if dtype == DataType::Float16 {
                half::f16::from_f32(v).to_bits()
            } else {
                half::bf16::from_f32(v).to_bits()
            }
        };
        // One ULP above the common value in the first group. Raw moments
        // round away part or all of the variance, even in FP32.
        let width = 64;
        let graph = group_graph(dtype, &[1, 4, width / 2], 0.0625);
        let mut data = vec![bits(1024.); width * 2];
        data[0] = bits(1024. + step);
        let out = run_typed_metal(
            &graph,
            &[&data, &[bits(1.); 4], &[bits(0.); 4]],
            dtype,
            0xdead,
        )?;
        assert_eq!(out.len(), data.len());
        let delta = step / width as f32;
        let std = (delta * (step - delta) + 0.0625).sqrt();
        for (i, &value) in out.iter().enumerate() {
            let expected = if i == 0 {
                (step - delta) / std
            } else if i < width {
                -delta / std
            } else {
                0.
            };
            assert_eq!(value, bits(expected), "{dtype:?} at {i}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_bfloat_filter_preserves_float_activations() -> anyhow::Result<()> {
    for shape in [
        [1, 32, 8, 8],
        [1, 64, 4, 64],
        [1, 128, 3, 65],
        [2, 32, 5, 64],
        [4, 32, 3, 96],
    ] {
        check_bfloat_filter(shape, false)?;
        check_bfloat_filter(shape, true)?;
    }
    Ok(())
}

#[test]
fn filter_window_stays_inside_the_certified_backing() {
    assert_eq!(filter_window(&(6..38), 52), Some(4..52));
    assert_eq!(filter_window(&(2..18), 32), Some(0..32));
    for (range, size) in [
        (6..38, 51),
        (0..16, 32),
        (1..17, 32),
        (2..2, 32),
        (2..10, 32),
        (4..20, 34),
        (usize::MAX - 17..usize::MAX - 1, usize::MAX),
    ] {
        assert_eq!(filter_window(&range, size), None);
    }
}

#[test]
fn fusion_reuses_half_filter_and_bias_only_for_compatible_consumers() {
    use nxrt_ir::{Attribute, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut cast = |shape: nxrt_ir::Shape| {
        let raw = graph.create_value(DataType::Float16, shape.clone());
        let value = graph.create_value(DataType::Float32, shape);
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![value]);
        node.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx().into()),
        );
        graph.insert_node(node);
        (raw, value)
    };
    let (weight, w) = cast(static_shape([4, 4, 1, 1]));
    let (bias, b) = cast(static_shape([4]));
    let x = graph.create_value(DataType::Float32, static_shape([1, 4, 8, 8]));
    graph.set_inputs(vec![x, weight, bias]);
    let mut y = x;
    for _ in 0..2 {
        let next = graph.create_value(DataType::Float32, static_shape([1, 4, 8, 8]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Conv",
            vec![Some(y), Some(w), Some(b)],
            vec![next],
        ));
        y = next;
    }
    graph.set_outputs(vec![y]);
    assert!(private_half_filter(&graph, weight));
    assert!(!private_half_filter(&graph, bias));
    graph.add_output(weight);
    assert!(!private_half_filter(&graph, weight));
    graph.set_outputs(vec![y]);
    let sources = half_conv_weight_casts(&graph);
    assert_eq!(sources.get(&w), Some(&weight));
    assert_eq!(sources.get(&b), Some(&bias));

    // An unrelated consumer still needs the wide filter. Both convolutions
    // must then keep their FP32 bias too.
    let exposed = graph.create_value(DataType::Float32, static_shape([4, 4, 1, 1]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(w)],
        vec![exposed],
    ));
    graph.set_outputs(vec![y, exposed]);
    assert!(half_conv_weight_casts(&graph).is_empty());
    assert!(!private_half_filter(&graph, weight));
}

fn check_bfloat_filter(shape: [usize; 4], shifted: bool) -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, static_shape};
    let strides = nxrt_ir::compute_contiguous_strides(&shape)?;
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let channels = shape[1];
    let filter = [channels, channels, 3, 3];
    let filter_strides = nxrt_ir::compute_contiguous_strides(&filter)?;
    let x = g.create_value(DataType::Float32, static_shape(shape));
    let raw = g.create_value(DataType::BFloat16, static_shape(filter));
    let w = g.create_value(DataType::Float32, static_shape(filter));
    let y = g.create_value(DataType::Float32, static_shape(shape));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(raw)], vec![w]);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(DataType::Float32.to_onnx().into()),
    );
    g.insert_node(cast);
    let mut conv = Node::new(NodeId(1), "Conv", vec![Some(x), Some(w)], vec![y]);
    conv.attributes
        .insert("pads".into(), Attribute::Ints(vec![1; 4]));
    g.insert_node(conv);
    g.set_inputs(vec![x, raw]);
    g.set_outputs(vec![y]);
    assert_eq!(half_conv_weight_casts(&g).get(&w), Some(&raw));

    let path =
        std::env::var_os(crate::BACKEND_PATH).ok_or_else(|| anyhow::anyhow!("select Metal"))?;
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    // Reuse a profile compiled for a shifted mapping with plain host
    // bytes. Its fallback must initialize both ends of the padded port.
    let kernel: Box<dyn Kernel> = if shifted {
        let device = Device::open_device(backend.primitive_api.clone(), 0)?;
        let kernel = prepare_with_filters(
            device,
            &g,
            crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
            &[],
            None,
            &|slot| slot == 1,
        )?;
        assert!(kernel.staged_inputs[1]);
        Box::new(kernel)
    } else {
        prepare(backend.primitive_api.clone(), &g)?
    };
    // Identity filter. The increment disappears when rounded to BF16.
    let input = (0..shape.iter().product::<usize>())
        .map(|i| 1.0f32 + (i % 503) as f32 / 512.0)
        .collect::<Vec<_>>();
    let mut weights = vec![0u16; channels * channels * 9];
    for c in 0..channels {
        weights[(c * channels + c) * 9 + 4] = 0x3f80;
    }
    let mut out = vec![0f32; input.len()];
    kernel.execute(
        &[
            TensorView::new(
                DevicePtr(input.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(weights.as_ptr().cast()),
                DataType::BFloat16,
                &filter,
                &filter_strides,
                DeviceId::cpu(),
            ),
        ],
        &mut [TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )],
    )?;
    for (actual, expected) in out.iter().zip(input) {
        assert_eq!(*actual, expected);
    }
    Ok(())
}

#[test]
fn gated_rms_provider_preserves_observable_views_and_checks_layout() {
    use nxrt_ir::static_shape;
    for flat in [true, false] {
        let (mut g, transposed) = grouped_gate_graph(flat);
        let x = g.inputs()[1];
        let scale = g.create_value(DataType::Float32, static_shape([8]));
        g.add_input(scale);
        let rms = g.create_value(DataType::Float32, static_shape([1, 1, 6, 8]));
        let mul = g.value(g.outputs()[0]).producer().unwrap();
        g.replace_input(mul, 1, Some(rms));
        g.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![rms],
        ));
        let rewrite = |graph: &mut Graph| {
            FuseGatedRms.run(graph, &PassContext::new()).unwrap();
            graph.validate().unwrap();
        };
        let mut exposed = g.clone();
        exposed.add_output(rms);
        rewrite(&mut exposed);
        assert_eq!(exposed.num_nodes(), g.num_nodes());
        let mut shared = g.clone();
        shared.add_output(transposed);
        rewrite(&mut shared);
        assert!(shared.value(transposed).producer().is_some());
        assert!(shared.outputs().contains(&transposed));
        rewrite(&mut g);
        assert_eq!(g.num_nodes(), 1);
        let id = g.nodes().keys().next().unwrap();
        assert!(standalone_graph_op(&g, g.node(id)));
        let Some(fixed::Kernel::Gated(op)) = fixed::select(&g, g.node(id)) else {
            panic!("expected gated RMS")
        };
        for bad in [
            fixed::GatedNorm { groups: 3, ..op },
            fixed::GatedNorm { offset: -4, ..op },
            fixed::GatedNorm {
                epsilon: f32::NAN,
                ..op
            },
            fixed::GatedNorm {
                groups: i64::MAX,
                ..op
            },
        ] {
            assert!(bad.layout(&g).is_none());
        }
        g.value_mut(op.gate)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![48, 48, 8, 16, 1]));
        assert!(!standalone_graph_op(&g, g.node(id)));
    }
}

/// The in-process session may select standalone kernels for these small
/// graphs. Test the compiler directly so a missing hit cannot pass.
#[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
#[test]
#[ignore = "requires the primitive Drift Metal backend"]
fn metal_spatial_source_ablation() -> anyhow::Result<()> {
    use crate::fusion::Rules;
    use nxrt_optimizer::ablation::Ablation;
    let path =
        std::env::var_os(crate::BACKEND_PATH).expect("select the native Drift Metal backend");
    let backend = crate::Backend::load(std::path::Path::new(&path))?;
    for (graph, rule) in [
        (
            doubled_graph(32, 12, DataType::Float32),
            Rules::DriftResizeConv,
        ),
        (
            filter_view_graph(true, 2, 3).0,
            Rules::DriftChannelsLastFilter,
        ),
        (
            filter_view_graph(false, 2, 3).0,
            Rules::DriftChannelsLastFilter,
        ),
        (
            group::activated(&[2, 4, 16, 32], 1.).0,
            Rules::DriftGroupSwish,
        ),
    ] {
        let data: Vec<Vec<f32>> = graph
            .inputs()
            .iter()
            .map(|&id| {
                let len = logical_shape(&graph, id).unwrap().iter().product::<usize>();
                (0..len).map(|i| ((i % 19) as f32 - 9.) / 16.).collect()
            })
            .collect();
        let feeds = data.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let run = |policy: Ablation, enabled: bool| -> anyhow::Result<_> {
            let mut api = backend.primitive_api.clone();
            let policy = policy.observed();
            api.ablation = policy.clone();
            let out = run_on_api(api, &graph, &feeds, DataType::Float32, f32::NAN)?;
            let counts = policy.snapshot().remove(&rule).unwrap_or_default();
            assert_eq!(
                (counts.changed, counts.skipped),
                (usize::from(enabled), usize::from(!enabled)),
                "{:?}",
                rule.key()
            );
            let plans = policy.partitions();
            assert_eq!(plans.len(), 1);
            Ok((out, plans))
        };
        let (on, a) = run(Ablation::default(), true)?;
        let (off, b) = run(Ablation::default().without_exact([rule.clone()]), false)?;
        assert_ne!(a, b, "{:?}", rule.key());
        assert_eq!(on.len(), off.len());
        for (i, (x, y)) in on.iter().zip(off).enumerate() {
            assert!(
                (x - y).abs() <= 1e-5,
                "{:?} output {i}: {x} vs {y}",
                rule.key()
            );
        }
    }
    Ok(())
}

#[test]
fn terminal_projection_replay_checks_all_ports_and_preserves_selection() -> anyhow::Result<()> {
    use nxrt_ir::{Attribute, RUNTIME_DOMAIN, packed_matmul, sample_logits, static_shape};
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    g.set_opset_import(RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([1, 32]));
    let w = g.create_value(DataType::Uint8, static_shape([136]));
    let c = g.create_value(DataType::Float32, static_shape([4]));
    let params = g.create_value(DataType::Float32, static_shape([sample_logits::PARAMS_LEN]));
    let [raw, scores] =
        std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape([1, 4])));
    let token = g.create_value(DataType::Int32, static_shape([sample_logits::RESULT_LEN]));
    g.set_inputs(vec![x, w, c, params]);
    g.set_outputs(vec![raw, scores, token]);
    let mut projection = Node::new(
        NodeId(0),
        packed_matmul::OP,
        vec![Some(x), Some(w)],
        vec![raw],
    )
    .with_domain(RUNTIME_DOMAIN);
    projection
        .attributes
        .insert("format".into(), Attribute::String("gguf:q8_0".into()));
    projection
        .attributes
        .insert("shape".into(), Attribute::Ints(vec![4, 32]));
    g.insert_node(projection);
    g.insert_node(Node::new(
        NodeId(1),
        "Add",
        vec![Some(c), Some(raw)],
        vec![scores],
    ));
    g.insert_node(
        Node::new(
            NodeId(2),
            sample_logits::OP,
            vec![Some(scores), Some(params)],
            vec![token],
        )
        .with_domain(RUNTIME_DOMAIN),
    );
    assert!(admits_source(&g));
    assert!(!admits_source_on_target(&g, || false, |_| true));
    assert!(!admits_source_on_target(&g, || true, |_| false));
    let mut consumed = g.clone();
    let copy = consumed.create_value(DataType::Int32, static_shape([sample_logits::RESULT_LEN]));
    consumed.insert_node(Node::new(
        NodeId(3),
        "Identity",
        vec![Some(token)],
        vec![copy],
    ));
    assert!(!admits_source(&consumed));
    let mut input = g.clone();
    let ids = input.create_value(DataType::Int32, static_shape([2]));
    input.add_input(ids);
    assert!(!admits_source(&input));
    assert_eq!(plan::lowered(&g, true)?.unwrap().steps.len(), 3);
    assert!(plan::lowered(&g, false)?.is_none());
    for (id, dims) in [
        (w, vec![132]),
        (x, vec![2, 32]),
        (raw, vec![1, 1]),
        (c, vec![5]),
        (params, vec![6]),
    ] {
        let mut bad = g.clone();
        bad.value_mut(id).set_shape(static_shape(dims));
        assert!(plan::lowered(&bad, true)?.is_none());
    }
    g.set_opset_import(RUNTIME_DOMAIN, 2);
    assert!(plan::lowered(&g, true)?.is_none());
    Ok(())
}
