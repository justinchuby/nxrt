use super::*;

/// The shared-native arm is reimplemented too, so it needs the oracle just
/// as much as the others -- on both sides of its branch. The `Resolved`
/// side is the one production actually takes for `Expand`/`Tile` with
/// concrete shape operands; the declining side is what routes a rule's
/// fallback back through the fast arms.
#[test]
fn infer_shapes_into_matches_infer_shapes_on_shared_native() {
    let (resolving, ins) = resolving_shared_native();
    assert_paths_agree(&resolving, &ins);

    // A node no native rule knows: SymbolicOrUnknown, so the fallback runs.
    let unknown = Node::new(
        nxrt_ir::NodeId(0),
        "NotRegisteredAnywhere",
        vec![Some(nxrt_ir::ValueId(0))],
        vec![nxrt_ir::ValueId(1)],
    );
    let input = view(&[2, 3], &[3, 1]);
    assert_eq!(
        infer_shared_node(&unknown, &[input]),
        SharedShapeResult::SymbolicOrUnknown,
        "this test is vacuous unless the rule really declines"
    );
    assert_paths_agree(
        &ShapeInference::SharedNative {
            node: Box::new(unknown.clone()),
            fallback: Box::new(ShapeInference::SameAsInput(0)),
        },
        &[input],
    );
    // A fallback that itself fails must surface the fallback's own error.
    assert_paths_agree(
        &ShapeInference::SharedNative {
            node: Box::new(unknown),
            fallback: Box::new(ShapeInference::SameAsInput(9)),
        },
        &[input],
    );
}

#[test]
fn shape_schema_resolution_selects_highest_compatible_since_version() {
    let schemas = [(1, "v1"), (3, "v3"), (7, "v7")];
    for (imported, expected) in [(1, "v1"), (2, "v1"), (3, "v3"), (6, "v3"), (99, "v7")] {
        assert_eq!(resolve_shape_schema(imported, &schemas), Some(&expected));
    }
    assert_eq!(resolve_shape_schema(0, &schemas), None);
}

#[test]
fn dsa_index_select_resolves_v1_schema_for_later_imports() {
    for imported_opset in [1, 2, 17] {
        let node = dsa_index_select_node("pkg.nxrt._private", imported_opset, Attribute::Int(5));
        let strategy = ShapeInference::for_node(&node, &dsa_input_shapes(), 1);
        assert!(
            matches!(strategy, ShapeInference::DsaIndexSelect { top_k: 5 }),
            "imported opset {imported_opset} must resolve the sole since-version-1 schema"
        );

        let query = typed_view(DataType::BFloat16, &[2, 3, 4, 8], &[96, 32, 8, 1]);
        let key = typed_view(DataType::BFloat16, &[2, 16, 8], &[128, 8, 1]);
        let weights = typed_view(DataType::BFloat16, &[2, 3, 4], &[12, 4, 1]);
        let bias = view(&[2, 1, 3, 16], &[48, 48, 16, 1]);
        assert_eq!(
            infer(&strategy, &[query, key, weights, bias]).unwrap(),
            vec![vec![2, 1, 3, 5]]
        );
    }
}

#[test]
fn dsa_index_select_preserves_unknown_batch_and_sequence_at_capability_time() {
    let node = dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(7));
    let shapes = vec![
        vec![None, None, Some(4), Some(8)],
        vec![None, Some(16), Some(8)],
        vec![None, None, Some(4)],
        vec![None, Some(1), None, Some(16)],
    ];
    assert!(matches!(
        ShapeInference::for_node(&node, &shapes, 1),
        ShapeInference::DsaIndexSelect { top_k: 7 }
    ));
}

#[test]
fn dsa_index_select_declines_wrong_schema_or_static_contract() {
    let valid = dsa_input_shapes();
    for (label, node, shapes) in [
        (
            "wrong domain",
            dsa_index_select_node("com.example", 1, Attribute::Int(4)),
            valid.clone(),
        ),
        (
            "no compatible schema",
            dsa_index_select_node("pkg.nxrt._private", 0, Attribute::Int(4)),
            valid.clone(),
        ),
        (
            "non-integer top_k",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Float(4.0)),
            valid.clone(),
        ),
        (
            "zero top_k",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(0)),
            valid.clone(),
        ),
        (
            "missing scale",
            {
                let mut node = dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4));
                node.attributes.remove("scale");
                node
            },
            valid.clone(),
        ),
        (
            "unknown attribute",
            {
                let mut node = dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4));
                node.attributes.insert("axis".into(), Attribute::Int(-1));
                node
            },
            valid.clone(),
        ),
        (
            "wrong rank",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4)),
            vec![
                vec![Some(2), Some(3), Some(32)],
                valid[1].clone(),
                valid[2].clone(),
                valid[3].clone(),
            ],
        ),
        (
            "static mismatch",
            dsa_index_select_node("pkg.nxrt._private", 1, Attribute::Int(4)),
            vec![
                valid[0].clone(),
                vec![Some(9), Some(16), Some(8)],
                valid[2].clone(),
                valid[3].clone(),
            ],
        ),
    ] {
        assert!(
            matches!(
                ShapeInference::for_node(&node, &shapes, 1),
                ShapeInference::Declined { .. }
            ),
            "{label} must decline"
        );
    }
}

#[test]
fn dsa_index_select_runtime_shape_rule_rechecks_dtype_and_dimensions() {
    let strategy = ShapeInference::DsaIndexSelect { top_k: 4 };
    let query = view(&[1, 2, 3, 8], &[48, 24, 8, 1]);
    let key = view(&[1, 16, 8], &[128, 8, 1]);
    let weights = view(&[1, 2, 3], &[6, 3, 1]);
    let bad_bias_dtype = typed_view(DataType::Float16, &[1, 1, 2, 16], &[32, 32, 16, 1]);
    assert!(
        infer(&strategy, &[query, key, weights, bad_bias_dtype])
            .unwrap_err()
            .contains("attention_bias must be Float32")
    );

    let bad_bias_shape = view(&[1, 2, 2, 16], &[64, 32, 16, 1]);
    assert!(
        infer(&strategy, &[query, key, weights, bad_bias_shape])
            .unwrap_err()
            .contains("head-broadcast dimension must be 1")
    );
}

// ── Shapes carried in input values ───────────────────────────────────────

#[test]
fn numeric_constant_shapes_do_not_require_inputs() {
    use nxrt_ir::{Attribute, DataType, Node, NodeId, TensorData, ValueId};
    for (key, value, expected) in [
        (
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Int64,
                vec![1, 2],
                vec![0; 16],
            )),
            vec![1, 2],
        ),
        ("value_int", Attribute::Int(3), vec![]),
        ("value_floats", Attribute::Floats(vec![1., 2., 3.]), vec![3]),
    ] {
        let mut node = Node::new(NodeId(0), "Constant", vec![], vec![ValueId(0)]);
        node.version = Some(29);
        node.attributes.insert(key.into(), value);
        let strategy = ShapeInference::for_node(&node, &[], 1);
        assert_eq!(infer(&strategy, &[]).unwrap(), vec![expected]);
        node.attributes
            .insert("value_ints".into(), Attribute::Ints(vec![3]));
        assert!(matches!(
            ShapeInference::for_node(&node, &[], 1),
            ShapeInference::Declined { .. }
        ));
    }
}

#[test]
fn constant_of_shape_takes_its_rank_from_the_value_length() {
    let dims = [2i64, 3, 4];
    let t = i64_scalar(&dims, &[3], &[1]);
    assert_eq!(
        infer(&ShapeInference::ConstantOfShape, &[t]).unwrap(),
        vec![vec![2, 3, 4]]
    );
}

#[test]
fn constant_of_shape_empty_input_is_a_scalar() {
    let empty: [i64; 0] = [];
    let t = i64_scalar(&empty, &[0], &[1]);
    assert_eq!(
        infer(&ShapeInference::ConstantOfShape, &[t]).unwrap(),
        vec![Vec::<usize>::new()]
    );
}

#[test]
fn expand_broadcasts_bidirectionally_rather_than_taking_the_target() {
    // The trap: `Expand` is *bidirectional*. Data [3,1] against a target
    // [1,4] is [3,4] — a rule that returned the target would answer [1,4],
    // and one that returned the data shape would answer [3,1].
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3, 1], &[1, 1], &buf);
    let want = [1i64, 4];
    let shape_in = i64_scalar(&want, &[2], &[1]);
    assert_eq!(
        infer(&ShapeInference::Expand, &[data, shape_in]).unwrap(),
        vec![vec![3, 4]]
    );
}

#[test]
fn expand_target_may_add_rank() {
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3], &[1], &buf);
    let want = [2i64, 3];
    let shape_in = i64_scalar(&want, &[2], &[1]);
    assert_eq!(
        infer(&ShapeInference::Expand, &[data, shape_in]).unwrap(),
        vec![vec![2, 3]]
    );
}

#[test]
fn tile_multiplies_each_dim_by_its_repeat() {
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let reps = [3i64, 2];
    let r = i64_scalar(&reps, &[2], &[1]);
    assert_eq!(
        infer(&ShapeInference::Tile, &[data, r]).unwrap(),
        vec![vec![6, 6]]
    );
}

#[test]
fn tile_rejects_a_repeats_length_that_does_not_match_the_rank() {
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let reps = [3i64];
    let r = i64_scalar(&reps, &[1], &[1]);
    let err = infer(&ShapeInference::Tile, &[data, r]).unwrap_err();
    assert!(
        err.contains("rank"),
        "error should name the mismatch: {err}"
    );
}

#[test]
fn shared_rule_and_plugin_fallback_reject_rank_two_shape_operands() {
    let buf = vec![0.0f32; 6];
    let data = f32_data(&[2, 3], &[3, 1], &buf);
    let reps = [3i64, 2];
    // The native rule correctly rejects this malformed rank-2 `repeats`
    // tensor. The legacy reader must reject it too, rather than flattening
    // a layout that only defines one-dimensional integer operands.
    let r = i64_scalar(&reps, &[2, 1], &[1, 1]);
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Tile",
        vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(13);
    assert!(matches!(
        infer_shared_node(&node, &[data, r]),
        SharedShapeResult::Rejected(reason) if reason.contains("invalid rank 2")
    ));

    let strategy =
        ShapeInference::for_node(&node, &[vec![Some(2), Some(3)], vec![Some(2), Some(1)]], 1);
    assert!(
        infer(&strategy, &[data, r])
            .unwrap_err()
            .contains("one-dimensional")
    );
    assert_paths_agree(&strategy, &[data, r]);
}

#[test]
fn shared_expand_opset_floor_falls_back_before_version_eight() {
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3, 1], &[1, 1], &buf);
    let want = [1i64, 4];
    let shape_in = i64_scalar(&want, &[2], &[1]);
    let make_node = |version| {
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            "Expand",
            vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
            vec![nxrt_ir::ValueId(2)],
        );
        node.version = Some(version);
        node
    };

    let version_seven = make_node(7);
    assert_eq!(
        infer_shared_node(&version_seven, &[data, shape_in]),
        SharedShapeResult::SymbolicOrUnknown
    );
    let strategy =
        ShapeInference::for_node(&version_seven, &[vec![Some(3), Some(1)], vec![Some(2)]], 1);
    assert_eq!(
        infer(&strategy, &[data, shape_in]).unwrap(),
        vec![vec![3, 4]],
        "Expand@7 must reach the compatibility fallback"
    );

    assert_eq!(
        infer_shared_node(&make_node(8), &[data, shape_in]),
        SharedShapeResult::Resolved(vec![vec![3, 4]])
    );
}

#[test]
fn foreign_domain_expand_is_not_a_shared_native_rule() {
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Expand",
        vec![None, None],
        vec![nxrt_ir::ValueId(2)],
    );
    node.set_domain("example.foreign");
    node.version = Some(8);
    assert!(
        !matches!(
            ShapeInference::for_node(&node, &[vec![Some(3), Some(1)], vec![Some(2)]], 1),
            ShapeInference::SharedNative { .. }
        ),
        "operator names from foreign domains must not enter default-domain shared rules"
    );
}

#[test]
fn unregistered_native_rule_can_use_a_synthetic_fallback() {
    let node = Node::new(
        nxrt_ir::NodeId(0),
        "NotRegisteredAnywhere",
        vec![Some(nxrt_ir::ValueId(0))],
        vec![nxrt_ir::ValueId(1)],
    );
    let input = view(&[2, 3], &[3, 1]);
    assert_eq!(
        infer_shared_node(&node, &[input]),
        SharedShapeResult::SymbolicOrUnknown
    );
    let strategy = ShapeInference::SharedNative {
        node: Box::new(node),
        fallback: Box::new(ShapeInference::SameAsInput(0)),
    };
    assert_eq!(infer(&strategy, &[input]).unwrap(), vec![vec![2, 3]]);
}

#[test]
fn device_shape_operand_reaches_safe_plugin_error() {
    let buf = vec![0.0f32; 3];
    let data = f32_data(&[3, 1], &[1, 1], &buf);
    let want = [1i64, 4];
    let shape_in = TensorView::new(
        DevicePtr(want.as_ptr().cast()),
        DataType::Int64,
        &[2],
        &[1],
        DeviceId::cuda(0),
    );
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Expand",
        vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(8);
    assert_eq!(
        infer_shared_node(&node, &[data, shape_in]),
        SharedShapeResult::SymbolicOrUnknown
    );

    let strategy = ShapeInference::for_node(&node, &[vec![Some(3), Some(1)], vec![Some(2)]], 1);
    let error = infer(&strategy, &[data, shape_in])
        .expect_err("the fallback must refuse to dereference a device pointer");
    assert!(
        error.contains("host cannot read") && error.contains("Cuda"),
        "device-resident fallback error should explain the safe refusal: {error}"
    );
}

#[test]
fn window_length_is_the_scalar_input_value() {
    let n = [16i64];
    let t = i64_scalar(&n, &[], &[]);
    assert_eq!(
        infer(&ShapeInference::Window, &[t]).unwrap(),
        vec![vec![16]]
    );
}

#[test]
fn topk_shape_inference_accepts_zero_k_and_rejects_out_of_range() {
    let data_buf = [1.0_f32; 6];
    let data = TensorView::new(
        DevicePtr(data_buf.as_ptr().cast()),
        DataType::Float32,
        &[2, 3],
        &[3, 1],
        nxrt_ir::DeviceId::cpu(),
    );
    let k_zero = [0i64];
    let k_view = i64_scalar(&k_zero, &[1], &[1]);
    let strategy = ShapeInference::TopK {
        axis: -1,
        legacy_k: None,
    };
    assert_eq!(
        infer(&strategy, &[data, k_view]).unwrap(),
        vec![vec![2, 0], vec![2, 0]]
    );
    let k_neg = [-1i64];
    assert!(infer(&strategy, &[data, i64_scalar(&k_neg, &[1], &[1])]).is_err());
    let k_too_big = [4i64];
    assert!(infer(&strategy, &[data, i64_scalar(&k_too_big, &[1], &[1])]).is_err());
}

#[test]
fn value_carried_shapes_refuse_device_memory() {
    // Same contract as Compress: the host cannot dereference device memory,
    // so it errors with the reason instead of guessing an extent.
    let dims = [2i64, 3];
    let t = TensorView::new(
        DevicePtr(dims.as_ptr() as *mut std::ffi::c_void),
        DataType::Int64,
        &[2],
        &[1],
        nxrt_ir::DeviceId::cuda(0),
    );
    let err = infer(&ShapeInference::ConstantOfShape, &[t]).unwrap_err();
    assert!(
        err.contains("host cannot read"),
        "error should name the device restriction: {err}"
    );
}

#[test]
fn dft_shared_and_plugin_defaults_agree_across_opsets() {
    let data = vec![0.0f32; 48];
    let x = f32_data(&[1, 8, 6, 1], &[48, 6, 1, 1], &data);
    let make_node = |version| {
        let mut node = Node::new(
            nxrt_ir::NodeId(0),
            "DFT",
            vec![Some(nxrt_ir::ValueId(0))],
            vec![nxrt_ir::ValueId(1)],
        );
        node.version = Some(version);
        node.attributes
            .insert("onesided".into(), nxrt_ir::Attribute::Int(1));
        node
    };

    for (version, expected) in [(17, vec![1, 5, 6, 2]), (20, vec![1, 8, 4, 2])] {
        let node = make_node(version);
        let strategy =
            ShapeInference::for_node(&node, &[vec![Some(1), Some(8), Some(6), Some(1)]], 1);
        assert!(matches!(strategy, ShapeInference::SharedNative { .. }));
        assert_eq!(infer(&strategy, &[x]).unwrap(), vec![expected]);
        if version == 17 {
            let ShapeInference::SharedNative { fallback, .. } = &strategy else {
                unreachable!()
            };
            assert_eq!(
                infer(fallback, &[x]).unwrap(),
                vec![vec![1, 5, 6, 2]],
                "the compatibility fallback must preserve the opset-17 axis=1 default"
            );
        }
    }

    let mut attr_node = make_node(17);
    attr_node
        .attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(2));
    let strategy =
        ShapeInference::for_node(&attr_node, &[vec![Some(1), Some(8), Some(6), Some(1)]], 1);
    assert_eq!(infer(&strategy, &[x]).unwrap(), vec![vec![1, 8, 4, 2]]);

    let mut input_node = make_node(20);
    input_node.set_inputs(vec![
        Some(nxrt_ir::ValueId(0)),
        None,
        Some(nxrt_ir::ValueId(2)),
    ]);
    let axis_value = [1i64];
    let axis = i64_scalar(&axis_value, &[], &[]);
    let absent_length = TensorView::absent(DataType::Int64);
    let strategy = ShapeInference::for_node(
        &input_node,
        &[vec![Some(1), Some(8), Some(6), Some(1)], vec![], vec![]],
        1,
    );
    assert_eq!(
        infer(&strategy, &[x, absent_length, axis]).unwrap(),
        vec![vec![1, 5, 6, 2]]
    );
}
