use super::*;

#[test]
fn subgraph_formals_shadow_frozen_views_and_restore_outer_provenance() {
    let stream = Stream::new_default_cpu();
    let mut plan = Plan::new(vec![]);
    let mut ctx = TranslationContext::new(
        &mut plan,
        std::ptr::null(),
        std::ptr::null_mut(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );
    let mut cast = NodeDesc::new("Cast".into(), "".into(), 29, CompileShapeSafety::Shapeless);
    cast.inputs.push(TensorRef {
        name: "weight".into(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    });
    cast.outputs.push(OutRef {
        name: "rounded".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    });
    let body = SubgraphDesc {
        local_initializer_names: Vec::new(),
        attr_name: "body".into(),
        input_names: vec!["weight".into()],
        output_names: vec!["rounded".into()],
        nodes: vec![cast],
    };
    ctx.frozen_views
        .insert("weight".into(), "outer immutable weight".into());
    for value in [1.0f32, 2.0] {
        let data = vec![value; 16384];
        let input = ctx.keep(Array::from_data(
            data.as_ptr().cast(),
            &[16384],
            mlxsys::mlx_dtype__MLX_FLOAT32,
        ));
        let outputs = ctx.run_subgraph(&body, &[input]).unwrap();
        unsafe {
            assert_eq!(mlxsys::mlx_array_eval(outputs[0]), 0);
            assert_eq!(*mlxsys::mlx_array_data_float32(outputs[0]), value);
        }
        assert!(
            ctx.plan.cache.is_empty(),
            "a changing formal must not enter the frozen cache"
        );
        assert_eq!(
            ctx.frozen_views.get("weight").map(String::as_str),
            Some("outer immutable weight")
        );
        assert!(!ctx.frozen_views.contains_key("rounded"));
    }
}

#[test]
fn scatter_plan_stats_persist_across_node_take_and_track_duplicates_and_subgraphs() {
    let make_ctx_in = |name: &str, ctx_index: usize| TensorRef {
        name: name.into(),
        source: Src::CtxInput,
        ctx_index,
        constant: false,
        shape_const: false,
        init: None,
    };
    let mut attn = NodeDesc::new(
        "PagedAttention".into(),
        "com.microsoft".into(),
        1,
        CompileShapeSafety::Shapeless,
    );
    // Same ctx input used twice in one node (e.g., aliased K/V slots) must count as 2.
    attn.inputs.push(make_ctx_in("k_cache", 3));
    attn.inputs.push(make_ctx_in("k_cache", 3));
    attn.inputs.push(make_ctx_in("v_cache", 4));
    attn.outputs.push(OutRef {
        name: "present_k".into(),
        external: true,
        ctx_index: 1,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
    });
    attn.outputs.push(OutRef {
        name: "present_v".into(),
        external: true,
        ctx_index: 2,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
    });
    // A nested subgraph reading `v_cache` must increment its count to 2.
    let mut sub_node = NodeDesc::new(
        "Identity".into(),
        "".into(),
        29,
        CompileShapeSafety::Shapeless,
    );
    sub_node.inputs.push(make_ctx_in("v_cache", 4));
    attn.subgraphs.push(SubgraphDesc {
        local_initializer_names: Vec::new(),
        attr_name: "body".into(),
        input_names: Vec::new(),
        output_names: Vec::new(),
        nodes: vec![sub_node],
    });

    let mut plan = Plan::new(vec![attn]);
    // Mimic `execute()` taking `plan.nodes` before running node translators.
    let taken = std::mem::take(&mut plan.nodes);
    assert!(plan.nodes.is_empty());
    assert_eq!(plan.scatter_stats.input_name_uses.get("k_cache"), Some(&2));
    assert_eq!(plan.scatter_stats.ctx_input_uses.get(&3), Some(&2));
    assert_eq!(plan.scatter_stats.input_name_uses.get("v_cache"), Some(&2));
    assert_eq!(plan.scatter_stats.ctx_input_uses.get(&4), Some(&2));
    assert_eq!(plan.scatter_stats.ext_output_ctx_uses.get(&1), Some(&1));
    assert_eq!(plan.scatter_stats.ctx_input_indices, vec![3, 4]);
    plan.nodes = taken;
}

#[test]
fn checked_tensor_storage_bytes_guards_overflow_negative_and_subbyte() {
    assert_eq!(
        checked_tensor_storage_bytes(&[4, 256, 4, 256], ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8),
        Some(4 * 256 * 4 * 256)
    );
    assert_eq!(
        checked_tensor_storage_bytes(&[-1, 256], ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8),
        None
    );
    assert_eq!(
        checked_tensor_storage_bytes(&[i64::MAX, 3], ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8),
        None
    );
    assert_eq!(
        checked_tensor_storage_bytes(&[4, 4], ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED),
        None
    );
}

#[test]
fn paged_attention_post_eval_shadow_disjointness_guards_unowned_kv_borrows() {
    let stream = Stream::new_default_cpu();
    let data = [1.0f32, 2.0, 3.0, 4.0];
    let owned = Array::from_data(data.as_ptr().cast(), &[4], mlxsys::mlx_dtype__MLX_FLOAT32);
    let mut owned_eval = VectorArray::new();
    owned_eval.append(owned.as_raw());
    crate::mlx::eval(&owned_eval).expect("eval owned array");

    // Disjoint unowned host KV buffer allows post-eval shadow publishing.
    let mut kv_host = vec![0i8; 64];
    let kv_range = (kv_host.as_mut_ptr() as usize, kv_host.len());
    assert!(outputs_disjoint_from_unowned(
        &owned_eval,
        1,
        &[kv_range],
        false
    ));

    // Unknown unowned borrow length conservatively disables publishing.
    assert!(!outputs_disjoint_from_unowned(
        &owned_eval,
        1,
        &[kv_range],
        true
    ));

    // An output aliasing an unowned borrowed KV range must never be published.
    let owned_ptr = owned.data_bytes() as usize;
    let owned_len = owned.size().saturating_mul(owned.itemsize());
    assert!(!outputs_disjoint_from_unowned(
        &owned_eval,
        1,
        &[(owned_ptr, owned_len)],
        false
    ));
    // Even a slice starting inside the unowned range or at its end pointer is rejected.
    assert!(!outputs_disjoint_from_unowned(
        &owned_eval,
        1,
        &[(owned_ptr.saturating_sub(4), 4)],
        false
    ));

    // An unmaterialized lazy output must not be treated as disjoint.
    let mut lazy_raw = unsafe { mlxsys::mlx_array_new() };
    let rc = unsafe {
        mlxsys::mlx_add(
            &mut lazy_raw,
            owned.as_raw(),
            owned.as_raw(),
            stream.as_raw(),
        )
    };
    assert_eq!(rc, 0);
    let lazy = Array::from_raw(lazy_raw);
    let mut lazy_vec = VectorArray::new();
    lazy_vec.append(lazy.as_raw());
    assert!(!outputs_disjoint_from_unowned(
        &lazy_vec,
        1,
        &[kv_range],
        false
    ));
}

#[test]
fn write_back_input_patches_skips_kernel_context_output_for_internal_outputs() {
    struct MockTensor {
        data: *mut c_void,
        shape: [i64; 4],
        dtype: ort::ONNXTensorElementDataType,
    }
    struct MockKctx {
        input: MockTensor,
        output: MockTensor,
        get_output_calls: Vec<usize>,
    }

    unsafe extern "C" fn get_input(
        context: *const ort::OrtKernelContext,
        _index: usize,
        out: *mut *const ort::OrtValue,
    ) -> ort::OrtStatusPtr {
        unsafe {
            let kctx = &*(context as *const MockKctx);
            *out = (&kctx.input as *const MockTensor).cast();
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn get_output(
        context: *mut ort::OrtKernelContext,
        index: usize,
        _dim_values: *const i64,
        _dim_count: usize,
        out: *mut *mut ort::OrtValue,
    ) -> ort::OrtStatusPtr {
        unsafe {
            let kctx = &mut *(context as *mut MockKctx);
            kctx.get_output_calls.push(index);
            *out = (&mut kctx.output as *mut MockTensor).cast();
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn get_type_and_shape(
        value: *const ort::OrtValue,
        out: *mut *mut ort::OrtTensorTypeAndShapeInfo,
    ) -> ort::OrtStatusPtr {
        unsafe {
            *out = value as *mut ort::OrtTensorTypeAndShapeInfo;
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn get_dims_count(
        _info: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut usize,
    ) -> ort::OrtStatusPtr {
        unsafe {
            *out = 4;
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn get_dims(
        info: *const ort::OrtTensorTypeAndShapeInfo,
        dim_values: *mut i64,
        dim_values_length: usize,
    ) -> ort::OrtStatusPtr {
        unsafe {
            let tensor = &*(info as *const MockTensor);
            for (i, &dim) in tensor.shape.iter().take(dim_values_length).enumerate() {
                *dim_values.add(i) = dim;
            }
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn get_elem_type(
        info: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut ort::ONNXTensorElementDataType,
    ) -> ort::OrtStatusPtr {
        unsafe {
            let tensor = &*(info as *const MockTensor);
            *out = tensor.dtype;
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn release_type_and_shape(_info: *mut ort::OrtTensorTypeAndShapeInfo) {}

    unsafe extern "C" fn get_tensor_data(
        value: *const ort::OrtValue,
        out: *mut *const c_void,
    ) -> ort::OrtStatusPtr {
        unsafe {
            let tensor = &*(value as *const MockTensor);
            *out = tensor.data.cast_const();
        }
        std::ptr::null_mut()
    }

    let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
    api.KernelContext_GetInput = Some(get_input);
    api.KernelContext_GetOutput = Some(get_output);
    api.GetTensorTypeAndShape = Some(get_type_and_shape);
    api.GetDimensionsCount = Some(get_dims_count);
    api.GetDimensions = Some(get_dims);
    api.GetTensorElementType = Some(get_elem_type);
    api.ReleaseTensorTypeAndShapeInfo = Some(release_type_and_shape);
    api.GetTensorData = Some(get_tensor_data);

    let dtype = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    let shape = [1i64, 4, 2, 4];
    let mut backing = vec![0i8; 32];
    let mut mock_kctx = MockKctx {
        input: MockTensor {
            data: backing.as_mut_ptr().cast(),
            shape,
            dtype,
        },
        output: MockTensor {
            data: backing.as_mut_ptr().cast(),
            shape,
            dtype,
        },
        get_output_calls: Vec::new(),
    };

    let stream = Stream::new_default_cpu();
    let mut plan = Plan::new(vec![]);
    let mut ctx = TranslationContext::new(
        &mut plan,
        &api,
        (&mut mock_kctx as *mut MockKctx).cast(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );

    let input_ref = TensorRef {
        name: "past_key".into(),
        source: Src::CtxInput,
        ctx_index: 1,
        constant: false,
        shape_const: false,
        init: None,
    };
    let patch_data = [1i8, 2, 3, 4, 5, 6, 7, 8];
    let updated = ctx.keep(Array::from_data(
        backing.as_ptr().cast(),
        &[1, 4, 2, 4],
        mlxsys::mlx_dtype__MLX_INT8,
    ));
    let patches = ctx.keep(Array::from_data(
        patch_data.as_ptr().cast(),
        &[1, 2, 4],
        mlxsys::mlx_dtype__MLX_INT8,
    ));

    // Internal fused-graph output (external == false, placeholder ctx_index == 0) must not
    // query KernelContext_GetOutput.
    let internal_out = OutRef {
        name: "internal_present_key".into(),
        external: false,
        ctx_index: 0,
        otype: dtype,
    };
    let res = ctx
        .write_back_input_patches(&input_ref, updated, patches, &[0], Some(&internal_out))
        .expect("internal output writeback succeeds without querying KernelContext_GetOutput");
    assert_eq!(res.ctx, updated.ctx);
    assert!(
        mock_kctx.get_output_calls.is_empty(),
        "internal output must not call KernelContext_GetOutput"
    );
    assert!(!ctx.patched_alias_outputs.contains("internal_present_key"));
    assert_eq!(ctx.input_writebacks.len(), 1);

    // External aliased output (external == true, ctx_index == 2) must query its exact index
    // and record the alias.
    let external_out = OutRef {
        name: "external_present_key".into(),
        external: true,
        ctx_index: 2,
        otype: dtype,
    };
    let res = ctx
        .write_back_input_patches(&input_ref, updated, patches, &[1], Some(&external_out))
        .expect("external output writeback queries KernelContext_GetOutput");
    assert_eq!(res.ctx, updated.ctx);
    assert_eq!(mock_kctx.get_output_calls, vec![2]);
    assert!(ctx.patched_alias_outputs.contains("external_present_key"));
    assert_eq!(ctx.input_writebacks.len(), 2);
}
