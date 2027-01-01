use super::*;

#[test]
fn compiled_gather_of_shape_with_dynamic_ctx_index_does_not_freeze_first_value_on_gpu() {
    let mut shape_node = NodeDesc::new(
        "Shape".into(),
        String::new(),
        29,
        CompileShapeSafety::ShapeKeyedOnly {
            reason: "test shape",
        },
    );
    shape_node.inputs = vec![TensorRef {
        name: "x".into(),
        source: Src::CtxInput,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    }];
    shape_node.outputs = vec![OutRef {
        name: "s".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    }];

    let mut gather_node = NodeDesc::new(
        "Gather".into(),
        String::new(),
        29,
        CompileShapeSafety::Shapeless,
    );
    gather_node.inputs = vec![
        TensorRef {
            name: "s".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: true,
            init: None,
        },
        TensorRef {
            name: "idx".into(),
            source: Src::CtxInput,
            ctx_index: 1,
            constant: false,
            shape_const: false,
            init: None,
        },
    ];
    gather_node.outputs = vec![OutRef {
        name: "y".into(),
        external: true,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    }];

    let mut plan = Plan::new(vec![shape_node, gather_node]);
    plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
    plan.general.boundary_shape_inputs = crate::compiled::boundary_shape_inputs(&plan.nodes);
    assert!(plan.general.enabled);

    let api = make_test_ort_api();
    let stream = Stream::new_default_gpu();
    let mut x_buf = vec![0.0f32; 2 * 5 * 7];
    let mut idx_buf = [0i64];
    let mut y_buf = [-1i64];

    for (idx_val, expected) in [(0i64, 2i64), (2i64, 7i64), (-1i64, 7i64), (1i64, 5i64)] {
        idx_buf[0] = idx_val;
        y_buf[0] = -1;
        let mut kctx = TestOrtKctx {
            inputs: vec![
                TestOrtTensor {
                    data: x_buf.as_mut_ptr().cast(),
                    shape: vec![2, 5, 7],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    byte_len: x_buf.len() * 4,
                },
                TestOrtTensor {
                    data: idx_buf.as_mut_ptr().cast(),
                    shape: vec![1],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                    byte_len: 8,
                },
            ],
            outputs: vec![TestOrtTensor {
                data: y_buf.as_mut_ptr().cast(),
                shape: Vec::new(),
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                byte_len: 8,
            }],
        };
        let handled = crate::compiled::try_compiled(
            &mut plan as *mut Plan,
            Slot::General,
            &api,
            (&mut kctx as *mut TestOrtKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
            None,
        )
        .expect("compiled general execution succeeds");
        assert!(handled, "expected compiled general hit for idx={idx_val}");
        assert!(plan.general.valid);
        assert_eq!(
            y_buf[0], expected,
            "Gather(Shape([2,5,7]), [{idx_val}]) returned stale/wrong dim"
        );
    }
}

#[test]
fn run_subgraph_scopes_host_i64_on_success_and_error() {
    let stream = Stream::new_default_cpu();
    let mut plan = Plan::new(vec![]);
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );

    let outer_shared_ref = TensorRef {
        name: "shared".into(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let outer_only_ref = TensorRef {
        name: "outer_only".into(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let inner_shape_ref = TensorRef {
        name: "inner_shape".into(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };

    let outer_shared_out = OutRef {
        name: "shared".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    };
    let outer_only_out = OutRef {
        name: "outer_only".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    };
    let other_out = OutRef {
        name: "other".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    };
    let outer_shared_vals = [10i64, 20i64];
    let outer_shared_arr = ctx.keep(Array::from_data(
        outer_shared_vals.as_ptr().cast(),
        &[2],
        mlxsys::mlx_dtype__MLX_INT64,
    ));
    ctx.bind(&outer_shared_out, outer_shared_arr);
    ctx.bind_host_i64(&outer_shared_out, vec![10, 20], &[2]);
    ctx.bind_host_i64(&outer_only_out, vec![99], &[1]);

    let other_vals = [0.0f32; 3 * 7];
    let other_arr = ctx.keep(Array::from_data(
        other_vals.as_ptr().cast(),
        &[3, 7],
        mlxsys::mlx_dtype__MLX_FLOAT32,
    ));
    ctx.bind(&other_out, other_arr);

    let inner_idx_val = [1i64];
    let inner_idx_arr = ctx.keep(Array::from_data(
        inner_idx_val.as_ptr().cast(),
        &[1],
        mlxsys::mlx_dtype__MLX_INT64,
    ));

    let mut shape_node = NodeDesc::new(
        "Shape".into(),
        String::new(),
        29,
        CompileShapeSafety::ShapeKeyedOnly { reason: "test" },
    );
    shape_node.inputs = vec![TensorRef {
        name: "other".into(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    }];
    shape_node.outputs = vec![OutRef {
        name: "inner_shape".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    }];

    let mut gather_node = NodeDesc::new(
        "Gather".into(),
        String::new(),
        29,
        CompileShapeSafety::Shapeless,
    );
    gather_node.inputs = vec![
        TensorRef {
            name: "inner_shape".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: true,
            init: None,
        },
        TensorRef {
            name: "shared".into(),
            source: Src::Intermediate,
            ctx_index: 0,
            constant: false,
            shape_const: false,
            init: None,
        },
    ];
    gather_node.outputs = vec![OutRef {
        name: "picked".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    }];

    // Success path: formal input "shared" = [1] shadows outer host_i64("shared") = [10, 20].
    // If outer host_i64 leaked into the body, Gather would index with [10, 20] and fail.
    let ok_body = SubgraphDesc {
        attr_name: "body".into(),
        input_names: vec!["shared".into()],
        output_names: vec!["picked".into()],
        local_initializer_names: Vec::new(),
        nodes: vec![shape_node.clone(), gather_node],
    };
    let outs = ctx
        .run_subgraph(&ok_body, &[inner_idx_arr])
        .expect("subgraph succeeds without seeing shadowed outer host_i64");
    assert_eq!(outs.len(), 1);
    let mut h = VectorArray::new();
    h.append(outs[0]);
    mlx::eval(&h).unwrap();
    let picked = unsafe { *(mlxsys::mlx_array_data_int64(outs[0])) };
    assert_eq!(picked, 7);
    assert_eq!(ctx.host_i64(&outer_shared_ref), Some(&[10i64, 20i64][..]));
    assert_eq!(ctx.host_i64(&outer_only_ref), Some(&[99i64][..]));
    assert_eq!(ctx.host_i64(&inner_shape_ref), None);

    // Error path: body binds "inner_shape" into host_i64, shadows "shared", then fails.
    let fail_node = NodeDesc::new(
        "UnsupportedTestFailOp".into(),
        String::new(),
        29,
        CompileShapeSafety::Shapeless,
    );
    let err_body = SubgraphDesc {
        attr_name: "body".into(),
        input_names: vec!["shared".into()],
        output_names: vec!["inner_shape".into()],
        local_initializer_names: Vec::new(),
        nodes: vec![shape_node, fail_node],
    };
    assert!(ctx.run_subgraph(&err_body, &[inner_idx_arr]).is_err());
    assert_eq!(ctx.host_i64(&outer_shared_ref), Some(&[10i64, 20i64][..]));
    assert_eq!(ctx.host_i64(&outer_only_ref), Some(&[99i64][..]));
    assert_eq!(ctx.host_i64(&inner_shape_ref), None);
}
