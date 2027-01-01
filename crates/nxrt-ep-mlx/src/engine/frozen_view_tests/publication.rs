use super::*;

#[test]
fn direct_write_invalidates_partially_overlapping_shadow_before_eval_on_gpu() {
    const FP16_ONE: u16 = 0x3C00; // 1.0f16
    const FP16_TWO: u16 = 0x4000; // 2.0f16
    const FP16_SEVEN: u16 = 0x4700; // 7.0f16 (stale shadow sentinel)
    const CHANNELS: usize = 4096;
    const STATE_ELEMS: usize = CHANNELS * 2; // 8,192 fp16 = 16,384 bytes (1 page)
    const SHADOW_ELEMS: usize = STATE_ELEMS * 2; // 16,384 fp16 = 32,768 bytes (2 pages)

    let api = make_test_ort_api();
    let stream = Stream::new_default_gpu();
    let mut x_buf = vec![FP16_TWO; CHANNELS];
    let mut w_buf = vec![FP16_ONE; CHANNELS * 3];
    let mut offsets_buf = [0i32, 1i32];
    let mut state_buf = vec![FP16_ONE; STATE_ELEMS];
    let mut y_buf = vec![0u16; CHANNELS];

    let layout = std::alloc::Layout::from_size_align(SHADOW_ELEMS * 2, 16384).unwrap();
    let aligned_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!aligned_ptr.is_null());
    struct AlignedGuard(*mut u8, std::alloc::Layout);
    impl Drop for AlignedGuard {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.0, self.1) };
        }
    }
    let _guard = AlignedGuard(aligned_ptr, layout);

    for use_compiled in [false, true] {
        unsafe {
            std::ptr::write_bytes(aligned_ptr, 0, SHADOW_ELEMS * 2);
        }
        let shadow = crate::shadow::ShadowPipeline::new();
        shadow.record_root_graph(crate::shadow::RootGraphProposal {
            all_claimed: true,
            cluster_count: 2,
            total_nodes: 2,
            has_subgraphs: false,
            root_outputs: HashSet::from(["y".into(), "final_state".into()]),
            consumer_cluster_counts: HashMap::from([("x".into(), 1)]),
        });
        let c0_in = HashMap::new();
        let c0_out = HashMap::from([("x".into(), 0)]);
        let c1_in = HashMap::from([
            ("x".into(), 0),
            ("w".into(), 1),
            ("offsets".into(), 2),
            ("state".into(), 3),
        ]);
        let c1_out = HashMap::from([("y".into(), 0), ("final_state".into(), 1)]);
        let _ = shadow.confirm_compiled(
            &[
                crate::shadow::CompiledClusterBoundary {
                    ctx_input_names: &c0_in,
                    ctx_output_names: &c0_out,
                    raw_node_count: 1,
                },
                crate::shadow::CompiledClusterBoundary {
                    ctx_input_names: &c1_in,
                    ctx_output_names: &c1_out,
                    raw_node_count: 1,
                },
            ],
            false,
        );
        shadow.start_shadow_run_for_test().unwrap();
        assert!(
            shadow.is_run_active(),
            "test shadow pipeline must be active"
        );

        // Install a 32 KiB shadow entry covering [aligned_ptr, aligned_ptr + 32768) with stale
        // 7.0f16 values. Our direct-written `final_state` covers only the first 16 KiB
        // [aligned_ptr, aligned_ptr + 16384), creating a partial overlap. If `invalidate_overlap`
        // ran AFTER `mlx::eval`, materializing the partial shadow would clobber the freshly
        // direct-written first 16 KiB with 7.0f16.
        let stale_vals = vec![FP16_SEVEN; SHADOW_ELEMS];
        let stale_arr = Array::from_data(
            stale_vals.as_ptr().cast(),
            &[SHADOW_ELEMS as i32],
            mlxsys::mlx_dtype__MLX_FLOAT16,
        );
        shadow
            .put_shadow(
                aligned_ptr as usize,
                SHADOW_ELEMS * 2,
                stale_arr,
                vec![SHADOW_ELEMS as i32],
                mlxsys::mlx_dtype__MLX_FLOAT16,
                1,
            )
            .unwrap();

        let mut kctx = TestOrtKctx {
            inputs: vec![
                TestOrtTensor {
                    data: x_buf.as_mut_ptr().cast(),
                    shape: vec![1, CHANNELS as i64],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: x_buf.len() * 2,
                },
                TestOrtTensor {
                    data: w_buf.as_mut_ptr().cast(),
                    shape: vec![CHANNELS as i64, 1, 3],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: w_buf.len() * 2,
                },
                TestOrtTensor {
                    data: offsets_buf.as_mut_ptr().cast(),
                    shape: vec![2],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                    byte_len: offsets_buf.len() * 4,
                },
                TestOrtTensor {
                    data: state_buf.as_mut_ptr().cast(),
                    shape: vec![1, CHANNELS as i64, 2],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: state_buf.len() * 2,
                },
            ],
            outputs: vec![
                TestOrtTensor {
                    data: y_buf.as_mut_ptr().cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: y_buf.len() * 2,
                },
                TestOrtTensor {
                    data: aligned_ptr.cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: STATE_ELEMS * 2,
                },
            ],
        };

        let mut plan = Plan::new(make_varlen_causal_conv_node(false));
        plan.graph_output_ctx_indices = HashSet::from([0, 1]);
        if use_compiled {
            plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
            plan.general.boundary_shape_inputs =
                crate::compiled::boundary_shape_inputs(&plan.nodes);
            let handled = crate::compiled::try_compiled(
                &mut plan as *mut Plan,
                Slot::General,
                &api,
                (&mut kctx as *mut TestOrtKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
                Some(&shadow),
            )
            .expect("compiled direct-write execution succeeds");
            assert!(handled, "expected compiled general route to handle conv");
            assert!(
                !plan.general.direct_gdn_outputs.is_empty(),
                "expected compiled direct-write plan for final_state"
            );
        } else {
            let mut ctx = TranslationContext::new(
                &mut plan,
                &api,
                (&mut kctx as *mut TestOrtKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            )
            .with_shadow_opt(Some(&shadow));
            ctx.execute()
                .expect("eager direct-write execution succeeds");
            assert!(
                ctx.direct_written_outputs.contains_key("final_state"),
                "expected eager direct-write path for final_state"
            );
        }

        let view = unsafe { std::slice::from_raw_parts(aligned_ptr as *const u16, SHADOW_ELEMS) };
        // First 16 KiB MUST contain freshly direct-written state [1.0, 2.0, 1.0, 2.0, ...],
        // NOT stale shadow sentinel 7.0f16.
        for c in 0..CHANNELS {
            assert_eq!(
                view[c * 2],
                FP16_ONE,
                "use_compiled={use_compiled} channel {c} slot 0 was overwritten by stale shadow"
            );
            assert_eq!(
                view[c * 2 + 1],
                FP16_TWO,
                "use_compiled={use_compiled} channel {c} slot 1 was overwritten by stale shadow"
            );
        }
        // Tail 16 KiB MUST still have been materialized from the partially-overlapping shadow
        // before the direct write ran.
        assert!(
            view[STATE_ELEMS..].iter().all(|&v| v == FP16_SEVEN),
            "use_compiled={use_compiled}: non-overlapping tail of partial shadow was not materialized"
        );
        assert!(
            shadow
                .lookup(
                    aligned_ptr as usize,
                    SHADOW_ELEMS * 2,
                    &[SHADOW_ELEMS as i32],
                    mlxsys::mlx_dtype__MLX_FLOAT16,
                )
                .unwrap()
                .is_none(),
            "use_compiled={use_compiled}: overlapping shadow entry must be evicted"
        );
        shadow.on_run_end().unwrap();
    }
}

#[test]
fn direct_write_invalidates_partially_overlapping_shadow_before_mid_graph_nonzero_eval_on_gpu() {
    const FP16_ONE: u16 = 0x3C00; // 1.0f16
    const FP16_TWO: u16 = 0x4000; // 2.0f16
    const FP16_SEVEN: u16 = 0x4700; // 7.0f16 (stale shadow sentinel)
    const CHANNELS: usize = 4096;
    const STATE_ELEMS: usize = CHANNELS * 2; // 8,192 fp16 = 16,384 bytes (1 page)
    const SHADOW_ELEMS: usize = STATE_ELEMS * 2; // 16,384 fp16 = 32,768 bytes (2 pages)

    let api = make_test_ort_api();
    let stream = Stream::new_default_gpu();
    let mut x_buf = vec![FP16_TWO; CHANNELS];
    let mut w_buf = vec![FP16_ONE; CHANNELS * 3];
    let mut offsets_buf = [0i32, 1i32];
    let mut state_buf = vec![FP16_ONE; STATE_ELEMS];
    let mut y_buf = vec![0u16; CHANNELS];
    let mut nz_buf = vec![0i64; 2 * CHANNELS];

    let layout = std::alloc::Layout::from_size_align(SHADOW_ELEMS * 2, 16384).unwrap();
    let aligned_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!aligned_ptr.is_null());
    struct AlignedGuard(*mut u8, std::alloc::Layout);
    impl Drop for AlignedGuard {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.0, self.1) };
        }
    }
    let _guard = AlignedGuard(aligned_ptr, layout);

    let shadow = crate::shadow::ShadowPipeline::new();
    shadow.record_root_graph(crate::shadow::RootGraphProposal {
        all_claimed: true,
        cluster_count: 2,
        total_nodes: 3,
        has_subgraphs: false,
        root_outputs: HashSet::from(["y".into(), "final_state".into(), "nz".into()]),
        consumer_cluster_counts: HashMap::from([("x".into(), 1)]),
    });
    let c0_in = HashMap::new();
    let c0_out = HashMap::from([("x".into(), 0)]);
    let c1_in = HashMap::from([
        ("x".into(), 0),
        ("w".into(), 1),
        ("offsets".into(), 2),
        ("state".into(), 3),
    ]);
    let c1_out = HashMap::from([("y".into(), 0), ("final_state".into(), 1), ("nz".into(), 2)]);
    let _ = shadow.confirm_compiled(
        &[
            crate::shadow::CompiledClusterBoundary {
                ctx_input_names: &c0_in,
                ctx_output_names: &c0_out,
                raw_node_count: 1,
            },
            crate::shadow::CompiledClusterBoundary {
                ctx_input_names: &c1_in,
                ctx_output_names: &c1_out,
                raw_node_count: 2,
            },
        ],
        false,
    );
    shadow.start_shadow_run_for_test().unwrap();
    assert!(
        shadow.is_run_active(),
        "test shadow pipeline must be active"
    );

    let stale_vals = vec![FP16_SEVEN; SHADOW_ELEMS];
    let stale_arr = Array::from_data(
        stale_vals.as_ptr().cast(),
        &[SHADOW_ELEMS as i32],
        mlxsys::mlx_dtype__MLX_FLOAT16,
    );
    shadow
        .put_shadow(
            aligned_ptr as usize,
            SHADOW_ELEMS * 2,
            stale_arr,
            vec![SHADOW_ELEMS as i32],
            mlxsys::mlx_dtype__MLX_FLOAT16,
            1,
        )
        .unwrap();

    let mut kctx = TestOrtKctx {
        inputs: vec![
            TestOrtTensor {
                data: x_buf.as_mut_ptr().cast(),
                shape: vec![1, CHANNELS as i64],
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                byte_len: x_buf.len() * 2,
            },
            TestOrtTensor {
                data: w_buf.as_mut_ptr().cast(),
                shape: vec![CHANNELS as i64, 1, 3],
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                byte_len: w_buf.len() * 2,
            },
            TestOrtTensor {
                data: offsets_buf.as_mut_ptr().cast(),
                shape: vec![2],
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                byte_len: offsets_buf.len() * 4,
            },
            TestOrtTensor {
                data: state_buf.as_mut_ptr().cast(),
                shape: vec![1, CHANNELS as i64, 2],
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                byte_len: state_buf.len() * 2,
            },
        ],
        outputs: vec![
            TestOrtTensor {
                data: y_buf.as_mut_ptr().cast(),
                shape: Vec::new(),
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                byte_len: y_buf.len() * 2,
            },
            TestOrtTensor {
                data: aligned_ptr.cast(),
                shape: Vec::new(),
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                byte_len: STATE_ELEMS * 2,
            },
            TestOrtTensor {
                data: nz_buf.as_mut_ptr().cast(),
                shape: Vec::new(),
                dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                byte_len: nz_buf.len() * 8,
            },
        ],
    };

    // Append a `NonZero` consumer of `y` (output 0 of `VarlenCausalConvWithState`). During
    // eager translation, `NonZero` synchronously evaluates `y`, which executes the direct-write
    // conv primitive into `aligned_ptr` BEFORE `finish_boundary` runs.
    let mut nodes = make_varlen_causal_conv_node(false);
    let mut nz = NodeDesc::new(
        "NonZero".into(),
        String::new(),
        29,
        CompileShapeSafety::EagerOnly {
            reason: "test mid-graph eval",
        },
    );
    nz.inputs = vec![TensorRef {
        name: "y".into(),
        source: Src::Intermediate,
        ctx_index: 0,
        constant: false,
        shape_const: false,
        init: None,
    }];
    nz.outputs = vec![OutRef {
        name: "nz".into(),
        external: true,
        ctx_index: 2,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
    }];
    nodes.push(nz);

    let mut plan = Plan::new(nodes);
    plan.graph_output_ctx_indices = HashSet::from([0, 1, 2]);
    {
        let mut ctx = TranslationContext::new(
            &mut plan,
            &api,
            (&mut kctx as *mut TestOrtKctx).cast(),
            stream.as_raw(),
            &crate::resources::OperationResources::UNMANAGED,
        )
        .with_shadow_opt(Some(&shadow));
        ctx.execute()
            .expect("eager direct-write with mid-graph NonZero succeeds");
        assert!(
            ctx.direct_written_outputs.contains_key("final_state"),
            "expected eager direct-write path for final_state"
        );
    }

    // Verify `NonZero` actually evaluated `y` (all CHANNELS elements are nonzero 4.0f16).
    assert_eq!(kctx.outputs[2].shape, vec![2, CHANNELS as i64]);
    assert!(nz_buf[..CHANNELS].iter().all(|&row| row == 0));
    assert_eq!(nz_buf[CHANNELS], 0);
    assert_eq!(nz_buf[2 * CHANNELS - 1], (CHANNELS - 1) as i64);

    // First 16 KiB MUST retain the freshly direct-written state [1.0, 2.0, ...], NOT the
    // stale 7.0f16 shadow materialized later at `finish_boundary`.
    let view = unsafe { std::slice::from_raw_parts(aligned_ptr as *const u16, SHADOW_ELEMS) };
    for c in 0..CHANNELS {
        assert_eq!(
            view[c * 2],
            FP16_ONE,
            "channel {c} slot 0 was overwritten by stale shadow after mid-graph NonZero eval"
        );
        assert_eq!(
            view[c * 2 + 1],
            FP16_TWO,
            "channel {c} slot 1 was overwritten by stale shadow after mid-graph NonZero eval"
        );
    }
    assert!(
        view[STATE_ELEMS..].iter().all(|&v| v == FP16_SEVEN),
        "non-overlapping tail of partial shadow was not materialized"
    );
    assert!(
        shadow
            .lookup(
                aligned_ptr as usize,
                SHADOW_ELEMS * 2,
                &[SHADOW_ELEMS as i32],
                mlxsys::mlx_dtype__MLX_FLOAT16,
            )
            .unwrap()
            .is_none(),
        "overlapping shadow entry must be evicted"
    );
    shadow.on_run_end().unwrap();
}

#[test]
fn direct_write_declined_when_output_consumed_internally_or_duplicated_on_gpu() {
    const FP16_ONE: u16 = 0x3C00;
    const FP16_TWO: u16 = 0x4000;
    const CHANNELS: usize = 4096;
    const STATE_ELEMS: usize = CHANNELS * 2;

    // 1. Unit-check ScatterPlanStats::can_direct_write_output across all hazard shapes.
    let clean_nodes = make_varlen_causal_conv_node(false);
    let clean_stats = ScatterPlanStats::from_nodes(&clean_nodes);
    assert!(clean_stats.can_direct_write_output(&clean_nodes[0].outputs[1]));
    let non_ext = OutRef {
        name: "final_state".into(),
        external: false,
        ctx_index: 1,
        otype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
    };
    assert!(!clean_stats.can_direct_write_output(&non_ext));

    // Duplicate external ctx_index.
    let mut dup_nodes = make_varlen_causal_conv_node(false);
    dup_nodes[0].outputs[0].ctx_index = 1;
    let dup_stats = ScatterPlanStats::from_nodes(&dup_nodes);
    assert!(!dup_stats.can_direct_write_output(&dup_nodes[0].outputs[1]));

    // Subgraph output_names pass-through consumer of outer value.
    let mut sg_nodes = make_varlen_causal_conv_node(false);
    let mut if_node = NodeDesc::new(
        "If".into(),
        String::new(),
        29,
        CompileShapeSafety::ShapeKeyedOnly { reason: "test" },
    );
    if_node.subgraphs.push(SubgraphDesc {
        attr_name: "then_branch".into(),
        input_names: Vec::new(),
        output_names: vec!["final_state".into()],
        local_initializer_names: Vec::new(),
        nodes: Vec::new(),
    });
    sg_nodes.push(if_node);
    let sg_stats = ScatterPlanStats::from_nodes(&sg_nodes);
    assert!(!sg_stats.can_direct_write_output(&sg_nodes[0].outputs[1]));

    // 2. End-to-end GPU check: internal Identity consumer of `final_state` must force
    //    direct-write off in both eager and compiled routes so the consumer receives the real
    //    FP16 state tensor instead of a 1-byte UINT8 sentinel.
    let api = make_test_ort_api();
    let stream = Stream::new_default_gpu();
    let mut x_buf = vec![FP16_TWO; CHANNELS];
    let mut w_buf = vec![FP16_ONE; CHANNELS * 3];
    let mut offsets_buf = [0i32, 1i32];
    let mut state_buf = vec![FP16_ONE; STATE_ELEMS];
    let mut y_buf = vec![0u16; CHANNELS];
    let mut copy_buf = vec![0u16; STATE_ELEMS];

    let layout = std::alloc::Layout::from_size_align(STATE_ELEMS * 2, 16384).unwrap();
    let aligned_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!aligned_ptr.is_null());
    struct AlignedGuard(*mut u8, std::alloc::Layout);
    impl Drop for AlignedGuard {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.0, self.1) };
        }
    }
    let _guard = AlignedGuard(aligned_ptr, layout);

    for use_compiled in [false, true] {
        unsafe { std::ptr::write_bytes(aligned_ptr, 0, STATE_ELEMS * 2) };
        copy_buf.fill(0);
        let mut kctx = TestOrtKctx {
            inputs: vec![
                TestOrtTensor {
                    data: x_buf.as_mut_ptr().cast(),
                    shape: vec![1, CHANNELS as i64],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: x_buf.len() * 2,
                },
                TestOrtTensor {
                    data: w_buf.as_mut_ptr().cast(),
                    shape: vec![CHANNELS as i64, 1, 3],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: w_buf.len() * 2,
                },
                TestOrtTensor {
                    data: offsets_buf.as_mut_ptr().cast(),
                    shape: vec![2],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
                    byte_len: offsets_buf.len() * 4,
                },
                TestOrtTensor {
                    data: state_buf.as_mut_ptr().cast(),
                    shape: vec![1, CHANNELS as i64, 2],
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: state_buf.len() * 2,
                },
            ],
            outputs: vec![
                TestOrtTensor {
                    data: y_buf.as_mut_ptr().cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: y_buf.len() * 2,
                },
                TestOrtTensor {
                    data: aligned_ptr.cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: STATE_ELEMS * 2,
                },
                TestOrtTensor {
                    data: copy_buf.as_mut_ptr().cast(),
                    shape: Vec::new(),
                    dtype: ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                    byte_len: copy_buf.len() * 2,
                },
            ],
        };

        let mut plan = Plan::new(make_varlen_causal_conv_node(true));
        assert!(
            !plan
                .scatter_stats
                .can_direct_write_output(&plan.nodes[0].outputs[1])
        );
        if use_compiled {
            plan.general.enabled = crate::compiled::general_enabled(false, &plan.nodes);
            plan.general.boundary_shape_inputs =
                crate::compiled::boundary_shape_inputs(&plan.nodes);
            let handled = crate::compiled::try_compiled(
                &mut plan as *mut Plan,
                Slot::General,
                &api,
                (&mut kctx as *mut TestOrtKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
                None,
            )
            .expect("compiled execution succeeds");
            assert!(handled);
            assert!(plan.general.direct_gdn_outputs.is_empty());
        } else {
            let mut ctx = TranslationContext::new(
                &mut plan,
                &api,
                (&mut kctx as *mut TestOrtKctx).cast(),
                stream.as_raw(),
                &crate::resources::OperationResources::UNMANAGED,
            );
            ctx.execute().expect("eager execution succeeds");
            assert!(ctx.direct_written_outputs.is_empty());
        }

        assert_eq!(kctx.outputs[1].shape, vec![1, CHANNELS as i64, 2]);
        assert_eq!(kctx.outputs[2].shape, vec![1, CHANNELS as i64, 2]);
        let direct_view =
            unsafe { std::slice::from_raw_parts(aligned_ptr as *const u16, STATE_ELEMS) };
        for c in 0..CHANNELS {
            assert_eq!(direct_view[c * 2], FP16_ONE);
            assert_eq!(direct_view[c * 2 + 1], FP16_TWO);
            assert_eq!(copy_buf[c * 2], FP16_ONE);
            assert_eq!(copy_buf[c * 2 + 1], FP16_TWO);
        }
    }
}
