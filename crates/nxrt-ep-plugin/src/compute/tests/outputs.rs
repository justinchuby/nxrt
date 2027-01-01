use super::*;

#[test]
fn retained_observable_result_requires_unique_sink_and_later_device_reader() {
    use nxrt_ep_api::device_recording::ReplayScratchSpec;
    let entry = || CompiledKernelEntry {
        kernel: Box::new(DeviceKernelSizedMock {
            prepares: Arc::new(AtomicUsize::new(0)),
            materializes: Arc::new(AtomicUsize::new(0)),
        }),
        num_inputs: 2,
        num_outputs: 1,
        output_dtypes: vec![DataType::Float32],
        absent_output_slots: Default::default(),
        shape_inference: ShapeInference::StaticOutputs(vec![vec![1, 2, 64]]),
        input_slots: Vec::new(),
    };
    let mut compiled = ExportedComputeInfo::new(vec![entry(), entry(), entry()], None);
    let route = SubgraphRouting {
        input_sources: vec![
            vec![NodeInputSource::Ort(0), NodeInputSource::Weight(0)],
            vec![NodeInputSource::Buffer(0), NodeInputSource::Weight(1)],
            vec![NodeInputSource::OrtOutput(2), NodeInputSource::Weight(2)],
        ],
        output_sinks: vec![
            vec![NodeOutputSink::Buffer(0)],
            vec![NodeOutputSink::Ort(2)],
            vec![NodeOutputSink::Ort(0)],
        ],
        num_intermediate_buffers: 1,
    };
    let prior = ReplayScratchSpec {
        slot: 0,
        source_input: 0,
        onnx_dtype: DataType::Float32.to_onnx(),
        trailing_width: 64,
    };
    compiled.set_routing(route.clone());
    assert_eq!(
        compiled.replay_observable_result_from_prior(1, &[prior]),
        Some(2)
    );
    assert!(
        compiled
            .replay_scratch_from_prior(1, &[prior], None)
            .is_none()
    );
    for wrong in [
        ReplayScratchSpec { slot: 1, ..prior },
        ReplayScratchSpec {
            trailing_width: 0,
            ..prior
        },
        ReplayScratchSpec {
            onnx_dtype: DataType::Bool.to_onnx(),
            ..prior
        },
    ] {
        assert!(
            compiled
                .replay_observable_result_from_prior(1, &[wrong])
                .is_none()
        );
    }

    for (entry, operand, input) in [
        (0, 0, NodeInputSource::OrtOutput(2)),
        (1, 0, NodeInputSource::OrtOutput(2)),
        (1, 1, NodeInputSource::Ort(1)),
        (2, 0, NodeInputSource::OrtOutput(0)),
        (2, 0, NodeInputSource::Buffer(0)),
    ] {
        let mut bad = route.clone();
        bad.input_sources[entry][operand] = input;
        compiled.set_routing(bad);
        assert!(
            compiled
                .replay_observable_result_from_prior(1, &[prior])
                .is_none()
        );
    }
    let mut duplicate = route;
    duplicate.output_sinks[2][0] = NodeOutputSink::Ort(2);
    compiled.set_routing(duplicate);
    assert!(
        compiled
            .replay_observable_result_from_prior(1, &[prior])
            .is_none()
    );
}

#[test]
fn kernel_sized_dispatch_invokes_algorithm_once() {
    let calls = Arc::new(AtomicUsize::new(0));
    let kernel = KernelSizedMock {
        calls: Arc::clone(&calls),
        output: KernelSizedOutput {
            shape: vec![2],
            dtype: DataType::Float32,
            bytes: [1.0f32, 2.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
    };
    let input_data = [3.0f32, 3.0, 4.0];
    let input = TensorView::new(
        DevicePtr(input_data.as_ptr().cast()),
        DataType::Float32,
        &[3],
        &[1],
        DeviceId::cpu(),
    );
    let outputs = run_kernel_sized(
        &kernel_sized_info(),
        &kernel,
        &[input],
        &[true],
        &[DataType::Float32],
        "test",
        None,
    )
    .unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(outputs[0].as_ref().unwrap().shape, [2]);
}

#[test]
fn device_kernel_sized_policy_splits_metadata_and_materialization_once() {
    let prepares = Arc::new(AtomicUsize::new(0));
    let materializes = Arc::new(AtomicUsize::new(0));
    let kernel = DeviceKernelSizedMock {
        prepares: Arc::clone(&prepares),
        materializes: Arc::clone(&materializes),
    };
    let metadata = run_device_kernel_sized(
        &kernel,
        &[],
        &[true, false, true],
        &[DataType::Float32, DataType::Undefined, DataType::Int64],
        None,
        "test",
    )
    .unwrap();
    assert_eq!(prepares.load(Ordering::Relaxed), 1);
    assert!(metadata[1].is_none());
    let mut outputs = [
        absent_output_view(),
        absent_output_view(),
        absent_output_view(),
    ];
    kernel
        .materialize_kernel_sized_device(
            &[],
            &mut outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    assert_eq!(materializes.load(Ordering::Relaxed), 1);
}

#[test]
fn kernel_sized_host_gate_precedes_algorithm() {
    let calls = Arc::new(AtomicUsize::new(0));
    let kernel = KernelSizedMock {
        calls: Arc::clone(&calls),
        output: KernelSizedOutput {
            shape: vec![1],
            dtype: DataType::Float32,
            bytes: 1.0f32.to_le_bytes().to_vec().into(),
        },
    };
    let input_data = [1.0f32];
    let input = TensorView::new(
        DevicePtr(input_data.as_ptr().cast()),
        DataType::Float32,
        &[1],
        &[1],
        DeviceId::cuda(0),
    );
    let error = run_kernel_sized(
        &kernel_sized_info(),
        &kernel,
        &[input],
        &[true],
        &[DataType::Float32],
        "test",
        None,
    )
    .unwrap_err();
    assert!(error.contains("host-only"));
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    let cpu_input = TensorView::new(
        DevicePtr(input_data.as_ptr().cast()),
        DataType::Float32,
        &[1],
        &[1],
        DeviceId::cpu(),
    );
    let device_output_info = ExportedComputeInfo::new(Vec::new(), None);
    let error = run_kernel_sized(
        &device_output_info,
        &kernel,
        &[cpu_input],
        &[true],
        &[DataType::Float32],
        "test",
        None,
    )
    .unwrap_err();
    assert!(error.contains("this EP uses device-resident tensors"));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn kernel_sized_validation_fails_closed_on_malformed_bytes_and_overflow() {
    let malformed = vec![Some(KernelSizedOutput {
        shape: vec![2],
        dtype: DataType::Float32,
        bytes: vec![0; 4].into(),
    })];
    let error = validate_kernel_sized_outputs(&malformed, &[true], &[DataType::Float32], "test")
        .unwrap_err();
    assert!(error.contains("returned 4 bytes, expected 8"));

    let overflow = vec![Some(KernelSizedOutput {
        shape: vec![i64::MAX as usize, 3],
        dtype: DataType::Float32,
        bytes: Vec::new().into(),
    })];
    let error = validate_kernel_sized_outputs(&overflow, &[true], &[DataType::Float32], "test")
        .unwrap_err();
    assert!(error.contains("overflows usize"));
}

#[test]
fn kernel_sized_materializes_one_copy_per_present_output() {
    KERNEL_SIZED_MATERIALIZATION_COPIES.store(0, Ordering::Relaxed);
    let value = KernelSizedOutput {
        shape: vec![2],
        dtype: DataType::Float32,
        bytes: [1.0f32, 2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
    };
    let mut destination = vec![0u8; value.bytes.len()];
    let mut output = crate::kernel_ctx::OwnedOutput {
        data_ptr: destination.as_mut_ptr().cast(),
        dtype: DataType::Float32,
        shape: vec![2].into(),
        strides: vec![1].into(),
        device: DeviceId::cpu(),
        mem_info: std::ptr::null(),
    };
    materialize_kernel_sized(&mut output, &value, 0).unwrap();
    assert_eq!(destination.as_slice(), value.bytes.as_ref());
    assert_eq!(
        KERNEL_SIZED_MATERIALIZATION_COPIES.load(Ordering::Relaxed),
        1
    );
}

#[test]
fn production_source_is_line_ending_agnostic() {
    let lf = "\
fn before() {}
#[cfg(test)]
fn test_only() {}
fn after() {}
";
    let crlf = lf.replace('\n', "\r\n");
    let expected = "fn before() {}\nfn after() {}\n";

    assert_eq!(production_source(lf), expected);
    assert_eq!(production_source(&crlf), expected);
}

#[test]
fn matmul_nbits_shape_uses_the_n_attribute_not_the_packed_weight() {
    // B is [N, blocks_per_col, blob_bytes] — nothing about its trailing
    // dims is a matmul operand, so N must come from the attribute.
    let a = view(&[1, 256], &[256, 1]);
    let b = u8_view(&[4096, 8, 16], &[128, 16, 1]);
    let scales = view(&[4096 * 8], &[1]);

    let shapes = infer(&ShapeInference::MatMulNBits { n: 4096 }, &[a, b, scales])
        .expect("MatMulNBits shape inference");
    assert_eq!(shapes, vec![vec![1, 4096]]);

    let error = infer(&ShapeInference::MatMul, &[a, b, scales]).unwrap_err();
    assert!(
        error.contains("incompatible inner dimensions 256 and 8"),
        "{error}"
    );
}

#[test]
fn matmul_nbits_shape_preserves_leading_activation_dims() {
    let a = view(&[2, 3, 256], &[768, 256, 1]);
    let b = u8_view(&[512, 8, 16], &[128, 16, 1]);
    let shapes = infer(&ShapeInference::MatMulNBits { n: 512 }, &[a, b])
        .expect("MatMulNBits shape inference");
    assert_eq!(shapes, vec![vec![2, 3, 512]]);
}

#[test]
fn qlinear_matmul_shape_uses_inputs_zero_and_three() {
    // a, a_scale, a_zero_point, b, b_scale, b_zero_point, y_scale, y_zp.
    // Input 1 is a scalar, so a rule that read operands 0 and 1 — the
    // plain-`MatMul` convention — could not produce [1, 4096] by accident.
    let a = u8_view(&[1, 256], &[256, 1]);
    let scalar = view(&[], &[]);
    let b = u8_view(&[256, 4096], &[4096, 1]);
    let inputs = [a, scalar, scalar, b, scalar, scalar, scalar, scalar];
    let shapes =
        infer(&ShapeInference::QLinearMatMul, &inputs).expect("QLinearMatMul shape inference");
    assert_eq!(shapes, vec![vec![1, 4096]]);
}

#[test]
fn matmul_family_ops_resolve_to_their_own_strategies() {
    use nxrt_ir::{Node, NodeId};
    let node = |op: &str, domain: &str| {
        let mut n = Node::new(NodeId(0), op, Vec::new(), Vec::new());
        n.set_domain(domain);
        n
    };
    assert!(matches!(
        ShapeInference::for_node(&node("MatMul", ""), &[], 1),
        ShapeInference::MatMul
    ));
    assert!(matches!(
        ShapeInference::for_node(&node("QLinearMatMul", ""), &[], 1),
        ShapeInference::QLinearMatMul
    ));
    // `MatMulNBits` derives its output width from the `N` attribute; a node
    // without it is malformed, so `for_node` must decline rather than fall
    // back to the plain-matmul rule (which would read the packed weight's
    // `blob_size` as the output column count).
    assert!(matches!(
        ShapeInference::for_node(&node("MatMulNBits", "com.microsoft"), &[], 1),
        ShapeInference::Declined { .. }
    ));
}

#[test]
fn window_shape_inference_rejects_empty_dangling_and_non_scalar_inputs() {
    // Empty tensor backed by a non-null dangling pointer (mirroring kernel_ctx.rs).
    let dangling = std::ptr::NonNull::<i64>::dangling().as_ptr().cast();
    let empty_1d = TensorView::new(
        DevicePtr(dangling),
        DataType::Int64,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    let err = infer(&ShapeInference::Window, &[empty_1d]).unwrap_err();
    assert!(err.contains("0-D scalar"), "{err}");

    let err = shape_inference::read_scalar_i64(&empty_1d, "test scalar").unwrap_err();
    assert!(err.contains("exactly 1 element"), "{err}");

    let vec_2 = [4_i64, 8];
    let two_1d = TensorView::new(
        DevicePtr(vec_2.as_ptr().cast()),
        DataType::Int64,
        &[2],
        &[1],
        DeviceId::cpu(),
    );
    assert!(shape_inference::read_scalar_i64(&two_1d, "test scalar").is_err());

    let one_1d = TensorView::new(
        DevicePtr(vec_2.as_ptr().cast()),
        DataType::Int64,
        &[1],
        &[1],
        DeviceId::cpu(),
    );
    assert!(infer(&ShapeInference::Window, &[one_1d]).is_err());

    let scalar = TensorView::new(
        DevicePtr(vec_2.as_ptr().cast()),
        DataType::Int64,
        &[],
        &[],
        DeviceId::cpu(),
    );
    assert_eq!(
        infer(&ShapeInference::Window, &[scalar]).unwrap(),
        vec![vec![4]]
    );
}

#[test]
fn published_ort_outputs_borrow_exact_payload_and_reject_invalid_publication() {
    let slots = [(3, 0)].into();
    let mut published = PublishedOrtOutputs::new(&slots);
    assert!(matches!(published.view(3), Err(error) if error.contains("has not been written")));
    let mut data = [2f32, 5f32];
    let ptr = data.as_mut_ptr().cast();
    let mut outputs = vec![routed_output_descriptor(ptr), routed_output_descriptor(ptr)];
    // ORT output 1 is not read; the second descriptor belongs to output 3.
    let sinks = [NodeOutputSink::Ort(1), NodeOutputSink::Ort(3)];
    published.publish(&sinks, &mut outputs).unwrap();
    let view = published.view(3).unwrap();
    assert_eq!(view.data.0, ptr.cast_const());
    assert_eq!(view.shape, [2]);
    assert_eq!(view.device, DeviceId::cpu());
    assert_eq!(
        unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), 2) },
        data
    );
    let error = published
        .publish(
            &[NodeOutputSink::Ort(3)],
            &mut vec![routed_output_descriptor(ptr)],
        )
        .unwrap_err();
    assert!(error.contains("published twice"), "{error}");
}

#[test]
fn published_device_outputs_preserve_ort_memory_location_without_reading_payload() {
    let slots = [(0, 0)].into();
    let mut published = PublishedOrtOutputs::new(&slots);
    let mut output = routed_output_descriptor(std::ptr::without_provenance_mut(1));
    output.device = DeviceId::cuda(3);
    published
        .publish(&[NodeOutputSink::Ort(0)], &mut vec![output])
        .unwrap();
    let view = published.view(0).unwrap();
    assert_eq!(view.device, DeviceId::cuda(3));
    assert_eq!(view.data.0.addr(), 1);
}

// ── Helpers ───────────────────────────────────────────────────────────────

#[test]
fn native_registry_unpack_stages_count_for_both_default_domain_spellings() {
    for domain in ["", nxrt_ir::AI_ONNX_DOMAIN] {
        let mut node = Node::new(
            NodeId(0),
            "Unpack",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        node.set_domain(domain);
        node.version = Some(29);
        node.attributes.insert("bits".into(), Attribute::Int(4));
        let rule = ShapeInference::for_node(&node, &[], 1);
        assert!(matches!(rule, ShapeInference::NativeRegistry { .. }));
        assert_eq!(host_operand_indices(&rule), &[1]);
    }
}

// ── The allocation-free path agrees with the allocating one ─────────────

/// The arms `infer_shapes_into` reimplements, including their failures.
#[test]
fn infer_shapes_into_matches_infer_shapes_on_the_fast_arms() {
    let a = view(&[2, 3, 4], &[12, 4, 1]);
    let b = view(&[2, 3, 4], &[12, 4, 1]);
    let scalar = view(&[], &[]);

    assert_paths_agree(&ShapeInference::SameAsInput(0), &[a, b]);
    assert_paths_agree(&ShapeInference::SameAsInput(1), &[a, b]);
    // Rank 0 is not a degenerate case for a buffer that stores a length.
    assert_paths_agree(&ShapeInference::SameAsInput(0), &[scalar]);
    // Out of range must fail identically, not index out of bounds.
    assert_paths_agree(&ShapeInference::SameAsInput(1), &[a]);
    assert_paths_agree(&ShapeInference::SameAsInput(0), &[]);

    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[a]);
    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[scalar]);
    // Two operands fall through to the shared fold rather than the fast arm.
    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[a, b]);
    assert_paths_agree(&ShapeInference::ElementwiseBroadcast, &[]);
}

/// A rank past `INLINE_RANK`, where `DimVec` stops being inline and starts
/// owning a heap buffer. The fast path must be correct on both sides of
/// that boundary, and the buffer must survive being reused across the
/// transition in either direction.
#[test]
fn infer_shapes_into_handles_ranks_that_spill_out_of_line() {
    let wide_shape: Vec<usize> = vec![2; crate::dim_vec::INLINE_RANK + 3];
    let wide_strides: Vec<i64> = vec![1; wide_shape.len()];
    let wide = view(&wide_shape, &wide_strides);
    let narrow = view(&[7], &[1]);

    assert_paths_agree(&ShapeInference::SameAsInput(0), &[wide]);

    // Reuse one buffer across wide -> narrow -> wide. A buffer that kept a
    // stale length or a stale spilled allocation shows up here.
    let mut buf = Vec::new();
    for expect in [&wide_shape[..], &[7][..], &wide_shape[..]] {
        let input = if expect.len() == 1 { narrow } else { wide };
        infer_shapes_into(&ShapeInference::SameAsInput(0), &[input], &mut buf).unwrap();
        assert_eq!(buf.len(), 1, "one output slot");
        assert_eq!(buf[0].as_slice(), expect, "stale storage leaked through");
    }
}

/// A *shorter* result after a longer one must not leave the tail of the
/// previous node visible.
///
/// Every arm that writes the buffer needs its own case here, because each
/// one clears it separately. Driving only the `SameAsInput` arm proves only
/// that `SameAsInput` clears: deleting the `out.clear()` from the
/// delegating arm, or from the shared-native arm, survived an earlier
/// version of this test. Both are load-bearing in production, where the
/// routed path reads `output_shapes.iter().enumerate()` as the node's
/// output arity — a stale tail becomes a phantom output slot.
#[test]
fn every_arm_truncates_when_a_node_has_fewer_outputs() {
    let a = view(&[2, 3], &[3, 1]);
    let b = view(&[3, 2], &[2, 1]);
    assert_paths_agree(&ShapeInference::MatMul, &[a, b]);

    // Two outputs, via the delegating arm, to leave a tail behind.
    let input = view(&[1, 2, 5], &[10, 5, 1]);
    let weight = view(&[2, 1, 3], &[3, 3, 1]);
    let fill_two = |buf: &mut Vec<crate::dim_vec::DimVec<usize>>| {
        infer_shapes_into(
            &ShapeInference::CausalConvWithState { present: true },
            &[input, weight],
            buf,
        )
        .unwrap();
        assert_eq!(buf.len(), 2, "two outputs");
    };

    // Fast arm.
    let mut buf = Vec::new();
    fill_two(&mut buf);
    infer_shapes_into(&ShapeInference::SameAsInput(0), &[input], &mut buf).unwrap();
    assert_eq!(buf.len(), 1, "SameAsInput left the second slot behind");

    // Delegating arm: a one-output strategy that is NOT reimplemented.
    fill_two(&mut buf);
    infer_shapes_into(&ShapeInference::MatMul, &[a, b], &mut buf).unwrap();
    assert_eq!(
        buf.len(),
        1,
        "the delegating arm left the second slot behind"
    );

    // Shared-native arm, resolving.
    fill_two(&mut buf);
    let (strategy, ins) = resolving_shared_native();
    infer_shapes_into(&strategy, &ins, &mut buf).unwrap();
    assert_eq!(
        buf.len(),
        1,
        "the shared-native arm left the second slot behind"
    );
}
