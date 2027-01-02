use super::*;

#[test]
fn transpose_explicit_perm() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Transpose {
            perm: Some(vec![0, 2, 1]),
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 4, 3]]);
}

#[test]
fn transpose_perm_wrong_length_is_error() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::Transpose {
            perm: Some(vec![0, 1]),
        },
        &[view(&s, &st)],
    );
    assert!(res.is_err());
}

// ── Gather ───────────────────────────────────────────────────────────────

#[test]
fn gather_axis0() {
    // data=[5,4], indices=[3] → output=[3,4]
    let data = [5usize, 4];
    let dst = [4i64, 1];
    let idx = [3usize];
    let ist = [1i64];
    let res = infer(
        &ShapeInference::Gather { axis: 0 },
        &[view(&data, &dst), view(&idx, &ist)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn gather_axis1_matrix_index() {
    // data=[2,10,4], indices=[3,5], axis=1 → output=[2,3,5,4]
    let data = [2usize, 10, 4];
    let dst = [40i64, 4, 1];
    let idx = [3usize, 5];
    let ist = [5i64, 1];
    let res = infer(
        &ShapeInference::Gather { axis: 1 },
        &[view(&data, &dst), view(&idx, &ist)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 3, 5, 4]]);
}

// ── GatherND ─────────────────────────────────────────────────────────────

#[test]
fn gather_nd_basic() {
    // data=[2,3,4], indices=[5,2] (k=2, batch_dims=0)
    // → output=[5,4]
    let data = [2usize, 3, 4];
    let dst = [12i64, 4, 1];
    let idx = [5usize, 2];
    let ist = [2i64, 1];
    let res = infer(
        &ShapeInference::GatherND { batch_dims: 0 },
        &[view(&data, &dst), view(&idx, &ist)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![5, 4]]);
}

// ── Shape op ─────────────────────────────────────────────────────────────

#[test]
fn shape_op_full() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::ShapeOp {
            start: 0,
            end: None,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3]]); // 3-dim shape → output len 3
}

#[test]
fn shape_op_slice() {
    let s = [2usize, 3, 4, 5];
    let st = [60i64, 20, 5, 1];
    let res = infer(
        &ShapeInference::ShapeOp {
            start: 1,
            end: Some(3),
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2]]); // dims 1..3 → 2 dims
}

#[test]
fn shape_op_negative_indices() {
    let s = [2usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(
        &ShapeInference::ShapeOp {
            start: -2,
            end: None,
        },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2]]); // dims [-2:] = [3,4] → 2 dims
}

#[test]
fn flatten_shape_accepts_negative_and_end_axes_and_rejects_invalid_axes() {
    let shape = [2, 3, 5];
    let strides = [15, 5, 1];
    for (axis, expected) in [(-1, [6, 5]), (0, [1, 30]), (3, [30, 1])] {
        let result = infer(&ShapeInference::Flatten { axis }, &[view(&shape, &strides)]).unwrap();
        assert_eq!(result, vec![expected.to_vec()]);
    }
    assert!(
        infer(
            &ShapeInference::Flatten { axis: -4 },
            &[view(&shape, &strides)]
        )
        .is_err()
    );
}

#[test]
fn gather_nd_shape_does_not_duplicate_shared_batch_dimensions() {
    let data = view(&[2, 2, 3, 2], &[12, 6, 2, 1]);
    let indices = view(&[2, 2, 2], &[4, 2, 1]);
    let rule = ShapeInference::GatherND { batch_dims: 1 };
    assert_eq!(infer(&rule, &[data, indices]).unwrap(), vec![vec![2, 2, 2]]);
    let wrong_batch = view(&[1, 2, 2], &[4, 2, 1]);
    assert!(infer(&rule, &[data, wrong_batch]).is_err());
}

// ── Squeeze / Unsqueeze ───────────────────────────────────────────────────

#[test]
fn squeeze_removes_ones() {
    let s = [1usize, 3, 1, 4];
    let st = [12i64, 4, 4, 1];
    let res = infer(&ShapeInference::SqueezeAllUnitDims, &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn immutable_axes_specialize_planning_without_mutating_schema_attributes() {
    use nxrt_ir::{Graph, TensorData, WeightRef, static_shape};
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let data = graph.create_value(DataType::Float32, static_shape([2]));
    let axes = graph.create_named_value("axes", DataType::Int64, static_shape([1]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 2]));
    let node = Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(data), Some(axes)],
        vec![output],
    );
    let shapes = [vec![Some(2)], vec![Some(1)]];
    let dynamic = ShapeInference::for_graph_node(&node, &graph, None, &shapes, 1);
    assert!(matches!(
        dynamic,
        ShapeInference::NativeRegistry {
            shape_operands: &[1],
            node: planned,
        } if planned.local_opset() == Some(29)
    ));
    graph.set_initializer(
        axes,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![1], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let planned = ShapeInference::for_graph_node(&node, &graph, None, &shapes, 1);
    assert!(matches!(planned, ShapeInference::Unsqueeze { axes } if axes == vec![0]));
    let mut legacy = Node::new(NodeId(0), "Unsqueeze", vec![Some(data)], vec![output]);
    legacy.version = Some(11);
    legacy
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![1]));
    let planned = ShapeInference::for_graph_node(&legacy, &graph, None, &shapes[..1], 1);
    assert!(matches!(planned, ShapeInference::Unsqueeze { axes } if axes == vec![1]));
    assert!(
        node.attributes.is_empty() && node.local_opset().is_none(),
        "resolving graph facts must not mutate the source node"
    );
    // An initializer exposed as an input can be overridden at runtime.
    graph.add_input(axes);
    let overridable = ShapeInference::for_graph_node(&node, &graph, None, &shapes, 1);
    assert!(matches!(
        overridable,
        ShapeInference::NativeRegistry {
            shape_operands: &[1],
            ..
        }
    ));
}

#[test]
fn unsqueeze_opset13_runtime_axes_use_native_validation() {
    use nxrt_ir::{Node, NodeId, ValueId};
    let mut node = Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.version = Some(13);
    let strategy = ShapeInference::for_node(&node, &[vec![Some(2)], vec![Some(1)]], 1);
    assert!(matches!(
        strategy,
        ShapeInference::NativeRegistry {
            shape_operands: &[1],
            ..
        }
    ));
    let data = [0f32; 2];
    let input = TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        DataType::Float32,
        &[2],
        &[1],
        DeviceId::cpu(),
    );
    for (axes, expected) in [
        (vec![0], vec![1, 2]),
        (vec![1], vec![2, 1]),
        (vec![-1], vec![2, 1]),
    ] {
        let count = [axes.len()];
        assert_eq!(
            infer(&strategy, &[input, i64_view(&axes, &count, &[1])]).unwrap(),
            vec![expected]
        );
    }
    let error = infer(&strategy, &[input, i64_view(&[0, 0], &[2], &[1])]).unwrap_err();
    assert!(error.contains("more than once"), "{error}");
    assert!(
        infer(&strategy, &[input, i64_view(&[3], &[1], &[1])])
            .unwrap_err()
            .contains("range")
    );
}

#[test]
fn squeeze_opset13_present_axes_are_read_from_input() {
    use nxrt_ir::{Node, NodeId, ValueId};

    let mut node = Node::new(
        NodeId(0),
        "Squeeze",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.version = Some(13);
    let strategy =
        ShapeInference::for_node(&node, &[vec![Some(1), Some(1), Some(3)], vec![Some(1)]], 1);
    assert!(matches!(strategy, ShapeInference::SqueezeFromInput));

    let shape = [1usize, 1, 3];
    let strides = [3i64, 3, 1];
    let axes = [0i64];
    let axis_shape = [1usize];
    let axis_strides = [1i64];
    let result = infer(
        &strategy,
        &[
            view(&shape, &strides),
            i64_view(&axes, &axis_shape, &axis_strides),
        ],
    )
    .unwrap();
    assert_eq!(result, vec![vec![1, 3]]);

    let empty_axes: [i64; 0] = [];
    let empty_shape = [0usize];
    let present_empty = infer(
        &strategy,
        &[
            view(&shape, &strides),
            i64_view(&empty_axes, &empty_shape, &axis_strides),
        ],
    )
    .unwrap();
    assert_eq!(present_empty, vec![shape.to_vec()]);
}

#[test]
fn squeeze_opset13_absent_axes_remove_every_unit_dimension() {
    use nxrt_ir::{Node, NodeId, ValueId};

    let mut node = Node::new(
        NodeId(0),
        "Squeeze",
        vec![Some(ValueId(0)), None],
        vec![ValueId(2)],
    );
    node.version = Some(13);
    let strategy = ShapeInference::for_node(&node, &[vec![Some(1), Some(1), Some(3)], vec![]], 1);
    assert!(matches!(strategy, ShapeInference::SqueezeAllUnitDims));

    let shape = [1usize, 1, 3];
    let strides = [3i64, 3, 1];
    assert_eq!(
        infer(&strategy, &[view(&shape, &strides)]).unwrap(),
        vec![vec![3]]
    );
}

#[test]
fn squeeze_explicit_empty_axes_is_a_noop() {
    let shape = [1usize, 1, 3];
    let strides = [3i64, 3, 1];
    let result = infer(
        &ShapeInference::Squeeze { axes: Vec::new() },
        &[view(&shape, &strides)],
    )
    .unwrap();
    assert_eq!(result, vec![shape.to_vec()]);
}

#[test]
fn squeeze_specific_axis() {
    let s = [1usize, 3, 4];
    let st = [12i64, 4, 1];
    let res = infer(&ShapeInference::Squeeze { axes: vec![0] }, &[view(&s, &st)]).unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn unsqueeze_insert_at_front() {
    let s = [3usize, 4];
    let st = [4i64, 1];
    let res = infer(
        &ShapeInference::Unsqueeze { axes: vec![0] },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 3, 4]]);
}

#[test]
fn unsqueeze_multiple_axes() {
    let s = [3usize];
    let st = [1i64];
    let res = infer(
        &ShapeInference::Unsqueeze { axes: vec![0, 2] },
        &[view(&s, &st)],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 3, 1]]);
}

// ── Reshape (data-dependent) ──────────────────────────────────────────────

#[test]
fn reshape_static_shape() {
    let d = [2usize, 6];
    let dst = [6i64, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 3] = [2, 2, 3];
    let sshape = [3usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: false },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 2, 3]]);
}

#[test]
fn reshape_infer_minus_one() {
    // data=[2,6]=12, shape=[3,-1] → [3,4]
    let d = [2usize, 6];
    let dst = [6i64, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 2] = [3, -1];
    let sshape = [2usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: false },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![3, 4]]);
}

#[test]
fn reshape_copy_zero_dims() {
    // data=[2,3,4], shape=[0,12,0] allowzero=false
    // dim 0 → copy from data[0]=2, dim 2 → copy from data[2]=4 → [2,12,4]? No:
    // "0" means copy the corresponding dim from input. so shape=[0,12,1]→[2,12,1]
    let d = [2usize, 3, 4];
    let dst = [12i64, 4, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 3] = [0, 12, 1];
    let sshape = [3usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: false },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 12, 1]]);
}

#[test]
fn reshape_allowzero_preserves_literal_zero_dim() {
    let d = [1usize, 8, 0, 4, 4];
    let dst = [0i64, 0, 16, 4, 1];
    let data_view = view(&d, &dst);
    let shape_data: [i64; 5] = [1, 4, 0, 4, 4];
    let sshape = [5usize];
    let sst = [1i64];
    let shape_view = i64_view(&shape_data, &sshape, &sst);
    let res = infer(
        &ShapeInference::ReshapeData { allowzero: true },
        &[data_view, shape_view],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 4, 0, 4, 4]]);
}

#[test]
fn constant_reshape_shapes_plan_from_the_data_shape_alone() {
    use nxrt_ir::{Graph, TensorData, WeightRef, static_shape};
    let target: Vec<u8> = [0i64, 0, 16, -1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut graph = Graph::new();
    let data = graph.create_value(DataType::Float32, static_shape([1, 1, 2048]));
    let shape = graph.create_named_value("shape", DataType::Int64, static_shape([4]));
    let output = graph.create_value(DataType::Float32, static_shape([1, 1, 16, 128]));
    let mut node = Node::new(
        NodeId(0),
        "Reshape",
        vec![Some(data), Some(shape)],
        vec![output],
    );
    node.version = Some(21);
    let shapes = [vec![Some(1), Some(1), Some(2048)], vec![Some(4)]];
    let planned = |graph: &Graph, metadata| {
        ShapeInference::for_graph_node(&node, graph, metadata, &shapes, 1)
    };
    assert!(matches!(
        planned(&graph, None),
        ShapeInference::ReshapeData { allowzero: false }
    ));
    // A constant whose payload is not in the reader is planned from its
    // copied host metadata.
    graph.set_initializer(
        shape,
        WeightRef::Unresolved {
            dtype: DataType::Int64,
            dims: vec![4],
        },
    );
    let tensor = std::sync::Arc::new(TensorData::from_raw(
        DataType::Int64,
        vec![4],
        target.clone(),
    ));
    let metadata = std::collections::HashMap::from([("shape".to_owned(), tensor)]);
    for strategy in [planned(&graph, Some(&metadata)), {
        graph.set_initializer(
            shape,
            WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![4], target).into()),
        );
        planned(&graph, None)
    }] {
        let ShapeInference::ReshapeConstant { shape, allowzero } = &strategy else {
            panic!("expected a constant reshape plan, got {strategy:?}");
        };
        assert_eq!((shape.as_slice(), *allowzero), (&[0, 0, 16, -1][..], false));
        let d = [1usize, 1, 2048];
        let dst = [2048i64, 2048, 1];
        // Only the data input is supplied: the shape operand is never read.
        let res = infer(&strategy, &[view(&d, &dst)]).unwrap();
        assert_eq!(res, vec![vec![1, 1, 16, 128]]);
    }
    // An initializer exposed as an input can be overridden at runtime.
    graph.add_input(shape);
    assert!(matches!(
        planned(&graph, Some(&metadata)),
        ShapeInference::ReshapeData { .. }
    ));
}

// ── Slice (data-dependent) ────────────────────────────────────────────────

#[test]
fn slice_basic() {
    // data=[5,4], starts=[1], ends=[3], axes=[0], steps=[1] → [2,4]
    let d = [5usize, 4];
    let dst = [4i64, 1];
    let data_v = view(&d, &dst);
    let starts_d: [i64; 1] = [1];
    let ends_d: [i64; 1] = [3];
    let ax_d: [i64; 1] = [0];
    let steps_d: [i64; 1] = [1];
    let s1 = [1usize];
    let st1 = [1i64];
    let starts_v = i64_view(&starts_d, &s1, &st1);
    let ends_v = i64_view(&ends_d, &s1, &st1);
    let ax_v = i64_view(&ax_d, &s1, &st1);
    let steps_v = i64_view(&steps_d, &s1, &st1);
    let res = infer(
        &ShapeInference::SliceData,
        &[data_v, starts_v, ends_v, ax_v, steps_v],
    )
    .unwrap();
    assert_eq!(res, vec![vec![2, 4]]);
}

#[test]
fn slice_defaults_axes_to_bound_count_and_accepts_i64_extremes() {
    let data = view(&[5, 4], &[4, 1]);
    let bound_shape = [1];
    let bound_stride = [1];
    let starts = i64_view(&[0], &bound_shape, &bound_stride);
    let ends = i64_view(&[i64::MAX], &bound_shape, &bound_stride);
    let res = infer(&ShapeInference::SliceData, &[data, starts, ends]).unwrap();
    assert_eq!(res, vec![vec![5, 4]]);

    let data = view(&[5, 4], &[4, 1]);
    let starts = i64_view(&[4], &bound_shape, &bound_stride);
    let ends = i64_view(&[i64::MIN], &bound_shape, &bound_stride);
    let axes = i64_view(&[0], &bound_shape, &bound_stride);
    let steps = i64_view(&[i64::MIN], &bound_shape, &bound_stride);
    let res = infer(
        &ShapeInference::SliceData,
        &[data, starts, ends, axes, steps],
    )
    .unwrap();
    assert_eq!(res, vec![vec![1, 4]]);
}

#[test]
fn slice_negative_step_reverse() {
    // data=[5], starts=[4], ends=[-6], axes=[0], steps=[-1] → [5] (all elements reversed)
    let d = [5usize];
    let dst = [1i64];
    let data_v = view(&d, &dst);
    let starts_d: [i64; 1] = [4];
    let ends_d: [i64; 1] = [-6];
    let ax_d: [i64; 1] = [0];
    let steps_d: [i64; 1] = [-1];
    let s1 = [1usize];
    let st1 = [1i64];
    let starts_v = i64_view(&starts_d, &s1, &st1);
    let ends_v = i64_view(&ends_d, &s1, &st1);
    let ax_v = i64_view(&ax_d, &s1, &st1);
    let steps_v = i64_view(&steps_d, &s1, &st1);
    let res = infer(
        &ShapeInference::SliceData,
        &[data_v, starts_v, ends_v, ax_v, steps_v],
    )
    .unwrap();
    assert_eq!(res, vec![vec![5]]);
}

// ── Reduction ────────────────────────────────────────────────────────────

#[test]
fn reduction_axes_input_boundaries_match_each_operator_schema() {
    assert_eq!(reduction_axes_input_since("NotAReduction"), None);
    assert!(!reduction_axes_are_input("ReduceSum", 12));
    assert!(reduction_axes_are_input("ReduceSum", 13));
    assert!(reduction_axes_are_input("ReduceSum", 17));

    for op in [
        "ReduceMean",
        "ReduceProd",
        "ReduceMax",
        "ReduceMin",
        "ReduceL1",
        "ReduceL2",
        "ReduceLogSum",
        "ReduceLogSumExp",
        "ReduceSumSquare",
    ] {
        assert!(
            !reduction_axes_are_input(op, 17),
            "{op} must retain attribute axes through opset 17"
        );
        assert!(
            reduction_axes_are_input(op, 18),
            "{op} must read optional input[1] starting at opset 18"
        );
    }
}

#[test]
fn reduce_sum_opset_13_and_17_read_present_host_axes() {
    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    let axes = [1i64];
    let axis_shape = [1usize];
    let axis_strides = [1i64];

    for opset in [13, 17] {
        let mut node = nxrt_ir::Node::new(
            nxrt_ir::NodeId(0),
            "ReduceSum",
            vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
            vec![nxrt_ir::ValueId(2)],
        );
        node.version = Some(opset);
        node.attributes
            .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
        let strategy =
            ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(4)], vec![Some(1)]], 1);
        assert!(
            matches!(strategy, ShapeInference::ReductionFromInput { .. }),
            "ReduceSum opset {opset} must read axes from input[1]"
        );
        let result = infer(
            &strategy,
            &[
                view(&shape, &strides),
                i64_view(&axes, &axis_shape, &axis_strides),
            ],
        )
        .unwrap();
        assert_eq!(result, vec![vec![2, 4]]);
    }
}

#[test]
fn reduce_sum_opset_12_keeps_attribute_axes() {
    let mut node = nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "ReduceSum",
        vec![Some(nxrt_ir::ValueId(0))],
        vec![nxrt_ir::ValueId(1)],
    );
    node.version = Some(12);
    node.attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![1]));
    node.attributes
        .insert("keepdims".into(), nxrt_ir::Attribute::Int(0));
    let strategy = ShapeInference::for_node(&node, &[vec![Some(2), Some(3), Some(4)]], 1);
    assert!(matches!(strategy, ShapeInference::Reduction { .. }));

    let shape = [2usize, 3, 4];
    let strides = [12i64, 4, 1];
    assert_eq!(
        infer(&strategy, &[view(&shape, &strides)]).unwrap(),
        vec![vec![2, 4]]
    );
}

#[test]
fn runtime_shape_shape_bounds_clip_both_endpoints() {
    let shape = [2usize, 3, 4];
    let input = view(&shape, &[12, 4, 1]);
    for (start, end, length) in [
        (3, None, 0),
        (99, None, 0),
        (i64::MAX, Some(i64::MAX), 0),
        (i64::MIN, None, 3),
        (-99, Some(-1), 2),
        (2, Some(1), 0),
        (1, Some(i64::MIN), 0),
    ] {
        let rule = ShapeInference::ShapeOp { start, end };
        assert_eq!(
            infer(&rule, &[input]).unwrap(),
            vec![vec![length]],
            "start={start}, end={end:?}"
        );
        assert_paths_agree(&rule, &[input]);
    }
}
