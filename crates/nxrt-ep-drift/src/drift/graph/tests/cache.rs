use super::*;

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

pub(super) fn normalized_conv(dtype: DataType, gated: bool) -> Graph {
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
