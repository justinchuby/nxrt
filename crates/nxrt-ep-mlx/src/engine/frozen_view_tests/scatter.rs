use super::*;

#[test]
fn can_gpu_scatter_kv_inplace_validates_alias_overlap_consumers_and_output() {
    let dtype = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    let shape = vec![1i64, 256, 4, 256];
    let shape_i32 = [1i32, 256, 4, 256];
    let bytes = 256 * 4 * 256;

    let mut k_buf = PageAlignedBytes::zeroed(bytes);
    let mut v_buf = PageAlignedBytes::zeroed(bytes);
    let mut distinct_out_buf = PageAlignedBytes::zeroed(bytes);

    let k_ref = TensorRef {
        name: "past_k".into(),
        source: Src::CtxInput,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let v_ref = TensorRef {
        name: "past_v".into(),
        source: Src::CtxInput,
        ctx_index: 1,
        constant: false,
        shape_const: false,
        init: None,
    };
    let k_out = OutRef {
        name: "present_k".into(),
        external: true,
        ctx_index: 0,
        otype: dtype,
    };
    let v_out = OutRef {
        name: "present_v".into(),
        external: true,
        ctx_index: 1,
        otype: dtype,
    };

    let make_attn_node = || {
        let mut attn = NodeDesc::new(
            "PagedAttention".into(),
            "com.microsoft".into(),
            1,
            CompileShapeSafety::Shapeless,
        );
        attn.inputs = vec![k_ref.clone(), v_ref.clone()];
        attn.outputs = vec![k_out.clone(), v_out.clone()];
        attn
    };

    let api = scatter_mock_api();
    let stream = Stream::new_default_gpu();
    let k_arr = Array::from_data_managed(
        k_buf.as_ptr().cast(),
        &shape_i32,
        mlxsys::mlx_dtype__MLX_INT8,
    );
    let v_arr = Array::from_data_managed(
        v_buf.as_ptr().cast(),
        &shape_i32,
        mlxsys::mlx_dtype__MLX_INT8,
    );
    assert_eq!(
        unsafe { mlxsys::mlx_array_data_int8(k_arr.as_raw()) },
        k_buf.as_ptr(),
        "page-aligned host KV buffer must produce a zero-copy managed MLX view"
    );

    // 1. Accepted aligned alias with disjoint K/V caches and single consumer.
    let mut mock_kctx = ScatterMockKctx {
        inputs: vec![
            ScatterMockTensor {
                data: k_buf.as_mut_ptr().cast(),
                shape: shape.clone(),
                dtype,
            },
            ScatterMockTensor {
                data: v_buf.as_mut_ptr().cast(),
                shape: shape.clone(),
                dtype,
            },
        ],
        outputs: vec![
            ScatterMockTensor {
                data: k_buf.as_mut_ptr().cast(),
                shape: shape.clone(),
                dtype,
            },
            ScatterMockTensor {
                data: v_buf.as_mut_ptr().cast(),
                shape: shape.clone(),
                dtype,
            },
        ],
    };
    let mut plan = Plan::new(vec![make_attn_node()]);
    {
        let mut ctx = TranslationContext::new(
            &mut plan,
            &api,
            (&mut mock_kctx as *mut ScatterMockKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        assert!(
            ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0, 3], Some(&k_out))
                .unwrap()
        );
        assert!(
            ctx.can_gpu_scatter_kv_inplace(&v_ref, v_arr.as_raw(), &[0, 3], Some(&v_out))
                .unwrap()
        );
    }

    // 2. Overlapping K/V host buffers must be rejected.
    mock_kctx.inputs[1].data = unsafe { k_buf.as_mut_ptr().add(16384) }.cast();
    mock_kctx.inputs[1].shape = vec![1, 128, 4, 256];
    {
        let mut ctx = TranslationContext::new(
            &mut plan,
            &api,
            (&mut mock_kctx as *mut ScatterMockKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        assert!(
            !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                .unwrap()
        );
    }

    // 3. Non-aliased output buffer must be rejected.
    mock_kctx.inputs[1].data = v_buf.as_mut_ptr().cast();
    mock_kctx.inputs[1].shape = shape.clone();
    mock_kctx.outputs[0].data = distinct_out_buf.as_mut_ptr().cast();
    {
        let mut ctx = TranslationContext::new(
            &mut plan,
            &api,
            (&mut mock_kctx as *mut ScatterMockKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        assert!(
            !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                .unwrap()
        );
    }

    // 4. Additional consumer reading `past_k` in the same partition must be rejected.
    mock_kctx.outputs[0].data = k_buf.as_mut_ptr().cast();
    let mut extra_reader = NodeDesc::new(
        "Identity".into(),
        String::new(),
        29,
        CompileShapeSafety::Shapeless,
    );
    extra_reader.inputs = vec![k_ref.clone()];
    extra_reader.outputs = vec![OutRef {
        name: "copied_k".into(),
        external: false,
        ctx_index: 0,
        otype: dtype,
    }];
    let mut multi_reader_plan = Plan::new(vec![make_attn_node(), extra_reader]);
    {
        let mut ctx = TranslationContext::new(
            &mut multi_reader_plan,
            &api,
            (&mut mock_kctx as *mut ScatterMockKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        assert!(
            !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                .unwrap()
        );
        // V still has a single consumer and stays eligible.
        assert!(
            ctx.can_gpu_scatter_kv_inplace(&v_ref, v_arr.as_raw(), &[0], Some(&v_out))
                .unwrap()
        );
    }

    // 5. Additional internal consumer reading `present_k` must also be rejected.
    let mut output_consumer = NodeDesc::new(
        "Identity".into(),
        String::new(),
        29,
        CompileShapeSafety::Shapeless,
    );
    output_consumer.inputs = vec![TensorRef {
        name: "present_k".into(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    }];
    let mut output_consumer_plan = Plan::new(vec![make_attn_node(), output_consumer]);
    {
        let mut ctx = TranslationContext::new(
            &mut output_consumer_plan,
            &api,
            (&mut mock_kctx as *mut ScatterMockKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        );
        assert!(
            !ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr.as_raw(), &[0], Some(&k_out))
                .unwrap()
        );
    }

    drop(k_arr);
    drop(v_arr);
}

#[test]
fn finish_boundary_evaluates_retained_gpu_scatter_root_when_attention_output_is_unused() {
    let dtype = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    let shape = vec![1i64, 256, 4, 256];
    let shape_i32 = [1i32, 256, 4, 256];
    let bytes = 256 * 4 * 256;

    let mut k_buf = PageAlignedBytes::zeroed(bytes);
    let k_ref = TensorRef {
        name: "past_k".into(),
        source: Src::CtxInput,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    };
    let attn_out_ref = OutRef {
        name: "unused_attn_out".into(),
        external: false,
        ctx_index: 0,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
    };
    let k_out = OutRef {
        name: "present_k".into(),
        external: true,
        ctx_index: 0,
        otype: dtype,
    };

    let mut attn = NodeDesc::new(
        "PagedAttention".into(),
        "com.microsoft".into(),
        1,
        CompileShapeSafety::Shapeless,
    );
    attn.inputs = vec![k_ref.clone()];
    attn.outputs = vec![attn_out_ref, k_out.clone()];

    let api = scatter_mock_api();
    let mut mock_kctx = ScatterMockKctx {
        inputs: vec![ScatterMockTensor {
            data: k_buf.as_mut_ptr().cast(),
            shape: shape.clone(),
            dtype,
        }],
        outputs: vec![ScatterMockTensor {
            data: k_buf.as_mut_ptr().cast(),
            shape,
            dtype,
        }],
    };

    let stream = Stream::new_default_gpu();
    let mut plan = Plan::new(vec![attn]);
    let nodes = std::mem::take(&mut plan.nodes);
    let mut ctx = TranslationContext::new(
        &mut plan,
        &api,
        (&mut mock_kctx as *mut ScatterMockKctx).cast(),
        stream.as_raw(),
        &crate::resources::OperationResources::UNMANAGED,
    );

    let k_arr = ctx.keep_runtime_input(k_buf.as_ptr().cast(), &shape_i32, dtype);
    assert_eq!(
        unsafe { mlxsys::mlx_array_data_int8(k_arr) },
        k_buf.as_ptr(),
        "page-aligned host KV buffer must produce a zero-copy managed MLX view"
    );
    assert!(
        ctx.can_gpu_scatter_kv_inplace(&k_ref, k_arr, &[0], Some(&k_out))
            .unwrap()
    );

    // Build a real lazy GPU kernel that writes sentinel bytes in-place into the aliased KV
    // cache and produces an unused attention output tensor as the scatter root.
    let name = std::ffi::CString::new("ort_test_inplace_kv_scatter_root").unwrap();
    let in_name = std::ffi::CString::new("kv").unwrap();
    let out_name = std::ffi::CString::new("attn").unwrap();
    let source = std::ffi::CString::new(
        "device int8_t* dst = const_cast<device int8_t*>(kv); \
             dst[0] = 42; \
             dst[1024] = -17; \
             attn[0] = 1.0f;",
    )
    .unwrap();
    let header = std::ffi::CString::new("").unwrap();
    let mut in_ptrs = [in_name.as_ptr()];
    let mut out_ptrs = [out_name.as_ptr()];
    let in_names = unsafe { mlxsys::mlx_vector_string_new_data(in_ptrs.as_mut_ptr(), 1) };
    let out_names = unsafe { mlxsys::mlx_vector_string_new_data(out_ptrs.as_mut_ptr(), 1) };
    let kernel = unsafe {
        mlxsys::mlx_fast_metal_kernel_new(
            name.as_ptr(),
            in_names,
            out_names,
            source.as_ptr(),
            header.as_ptr(),
            true,
            false,
        )
    };
    let cfg = unsafe { mlxsys::mlx_fast_metal_kernel_config_new() };
    unsafe {
        assert_eq!(
            mlxsys::mlx_fast_metal_kernel_config_add_output_arg(
                cfg,
                [1i32].as_ptr(),
                1,
                mlxsys::mlx_dtype__MLX_FLOAT32,
            ),
            0
        );
        assert_eq!(
            mlxsys::mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1),
            0
        );
        assert_eq!(
            mlxsys::mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1),
            0
        );
    }
    let mut inputs = VectorArray::new();
    inputs.append(k_arr);
    let mut raw_outputs = unsafe { mlxsys::mlx_vector_array_new() };
    let rc = unsafe {
        mlxsys::mlx_fast_metal_kernel_apply(
            &mut raw_outputs,
            kernel,
            inputs.as_raw(),
            cfg,
            stream.as_raw(),
        )
    };
    unsafe {
        mlxsys::mlx_fast_metal_kernel_config_free(cfg);
        mlxsys::mlx_fast_metal_kernel_free(kernel);
        mlxsys::mlx_vector_string_free(in_names);
        mlxsys::mlx_vector_string_free(out_names);
    }
    assert_eq!(rc, 0);
    let mut root_raw = unsafe { mlxsys::mlx_array_new() };
    assert_eq!(
        unsafe { mlxsys::mlx_vector_array_get(&mut root_raw, raw_outputs, 0) },
        0
    );
    unsafe { mlxsys::mlx_vector_array_free(raw_outputs) };
    let scatter_root = ctx.keep(Array::from_raw(root_raw));

    ctx.mark_gpu_scattered_kv(&k_ref, k_arr, Some(&k_out), scatter_root)
        .unwrap();
    // Bind the unused internal attention output and aliased cache output in `env`; neither is
    // collected into `ext` (`unused_attn_out` is internal and `present_k` is in
    // `patched_alias_outputs`), so `finish_boundary` must still evaluate `gpu_scatter_roots`.
    ctx.env.insert("unused_attn_out".into(), scatter_root);
    ctx.env.insert("present_k".into(), k_arr);

    assert_eq!(k_buf.slice()[0], 0);
    assert_eq!(k_buf.slice()[1024], 0);

    ctx.finish_boundary(&nodes).unwrap();
    assert!(ctx.outputs_mutated);
    assert_eq!(k_buf.slice()[0], 42);
    assert_eq!(k_buf.slice()[1024], -17);

    drop(ctx);
    plan.nodes = nodes;
}

#[test]
fn pending_copy_batch_handles_large_parallel_and_overlapping_copies() {
    assert!(!ranges_overlap(100, 10, 110, 10));
    assert!(!ranges_overlap(100, 0, 100, 10));
    assert!(ranges_overlap(100, 11, 110, 10));
    assert!(ranges_overlap(105, 5, 100, 10));

    // Large non-overlapping buffers (> 2 MiB chunk size) trigger multi-chunk GCD dispatch.
    let len = 5 * 1024 * 1024 + 137;
    let src: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    let mut dst = vec![0u8; len];
    let mut dst2 = vec![0u8; len];
    let jobs = [
        CopyJob {
            src: src.as_ptr() as usize,
            dst: dst.as_mut_ptr() as usize,
            len,
        },
        CopyJob {
            src: src.as_ptr() as usize,
            dst: dst2.as_mut_ptr() as usize,
            len,
        },
    ];
    execute_copy_jobs(&jobs, len * 2);
    assert_eq!(dst, src);
    assert_eq!(dst2, src);
}
