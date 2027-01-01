use super::*;

#[test]
fn tensor_argmax_reads_only_the_final_logits_row_and_keeps_first_tie() {
    let tensor = Tensor::from_f32(&[1, 2, 4], &[100.0, 0.0, 0.0, 0.0, 1.0, 7.0, 7.0, 2.0]).unwrap();
    assert_eq!(argmax_logits_tensor(&tensor).unwrap(), 1);
}

#[test]
fn tensor_argmax_matches_across_supported_logits_dtypes() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let tensor = tensor_from_f32_as(dtype, &[1, 4], &[-2.0, 3.0, 1.0, 0.0]).unwrap();
        assert_eq!(argmax_logits_tensor(&tensor).unwrap(), 1, "{dtype:?}");
    }
}

#[test]
fn tensor_argmax_rejects_non_finite_logits_like_full_extraction() {
    let tensor = Tensor::from_f32(&[1, 3], &[0.0, f32::NAN, 1.0]).unwrap();
    let error = argmax_logits_tensor(&tensor).unwrap_err().to_string();
    assert!(error.contains("non-finite logits"), "{error}");
}

#[test]
fn graph_capture_auto_enables_for_owned_cuda_kv() {
    let structural = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    assert!(structural.is_capture_safe());
    // Env unset, no programmatic override, offload disabled -> auto-enable from
    // structure.
    assert!(resolve_graph_capture_enabled(
        None, false, false, structural, false, None
    ));
}

#[test]
fn every_decode_level_capture_decline_names_its_predicate() {
    let owned_cuda = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    let cases = [
        resolve_graph_capture_decision(None, false, false, owned_cuda, true, Some(false)),
        resolve_graph_capture_decision(Some(false), false, false, owned_cuda, false, None),
        resolve_graph_capture_decision(None, true, false, owned_cuda, false, None),
        resolve_graph_capture_decision(
            None,
            false,
            false,
            GraphCaptureStructuralSafety {
                device_is_cuda: false,
                kv_ownership: KvOwnership::Owned,
            },
            false,
            None,
        ),
        resolve_graph_capture_decision(
            None,
            false,
            false,
            GraphCaptureStructuralSafety {
                device_is_cuda: true,
                kv_ownership: KvOwnership::Shared,
            },
            false,
            None,
        ),
    ];

    for decision in cases {
        assert!(!decision.is_enabled());
        let reason = decision
            .decline_reason()
            .expect("a disabled capture decision must always carry a reason");
        assert!(
            reason.starts_with("predicate `"),
            "decline must name its predicate: {reason}"
        );
    }

    let enabled = resolve_graph_capture_decision(None, false, false, owned_cuda, false, None);
    assert!(enabled.is_enabled());
    assert!(enabled.decline_reason().is_none());
}

#[test]
fn weight_offload_forces_graph_capture_off() {
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    // On the pointer-unstable (non stable-VA) paging path, offload wins over
    // every other signal: auto-safe structure, an explicit env=1, and an
    // explicit programmatic request all still resolve to OFF.
    assert!(!resolve_graph_capture_enabled(
        None,
        false,
        false,
        safe,
        true,
        Some(false)
    ));
    assert!(!resolve_graph_capture_enabled(
        None,
        true,
        true,
        safe,
        true,
        Some(false)
    ));
    assert!(!resolve_graph_capture_enabled(
        Some(true),
        true,
        true,
        safe,
        true,
        Some(false)
    ));
    // Sanity: with offload disabled the same safe structure enables capture, so
    // the exclusion above is genuinely caused by offload.
    assert!(resolve_graph_capture_enabled(
        None, false, false, safe, false, None
    ));
}

#[test]
fn weight_offload_on_stable_va_path_keeps_graph_capture() {
    // Issue #716: when offload runs on the stable virtual-address VMM paging
    // path, weight page-ins reuse a reserved-once device VA, which is
    // capture-safe. Offload no longer forces capture OFF; the normal precedence
    // (programmatic > env > structural) applies exactly as with offload off.
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    // Auto-decision from a safe structure now enables capture with offload on.
    assert!(resolve_graph_capture_enabled(
        None,
        false,
        false,
        safe,
        true,
        Some(true)
    ));
    // An explicit env=1 is honored.
    assert!(resolve_graph_capture_enabled(
        None,
        true,
        true,
        safe,
        true,
        Some(true)
    ));
    // A programmatic request is honored in both directions.
    assert!(resolve_graph_capture_enabled(
        Some(true),
        false,
        false,
        safe,
        true,
        Some(true)
    ));
    assert!(!resolve_graph_capture_enabled(
        Some(false),
        false,
        false,
        safe,
        true,
        Some(true)
    ));
    // An unsafe structure still declines, exactly as it would with offload off.
    let unsafe_structure = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Shared,
    };
    assert!(!resolve_graph_capture_enabled(
        None,
        false,
        false,
        unsafe_structure,
        true,
        Some(true)
    ));
}

#[test]
fn cuda_kv_capacity_uses_metadata_as_default_fact() {
    let capacity = resolve_cuda_kv_capacity(
        None,
        None,
        Some(4096),
        10,
        Some(CudaDeviceMemorySnapshot {
            free_bytes: 20_000,
            total_bytes: 40_000,
        }),
    )
    .unwrap();
    assert_eq!(capacity.max_len, 4096);
    assert_eq!(capacity.source, "model.max_sequence_length");
}

#[test]
fn cuda_kv_capacity_without_metadata_is_unbounded_until_growth_fails() {
    let capacity = resolve_cuda_kv_capacity(
        None,
        None,
        None,
        28_680,
        Some(CudaDeviceMemorySnapshot {
            free_bytes: 5_925_502_976,
            total_bytes: 8_585_281_536,
        }),
    )
    .unwrap();
    assert_eq!(capacity.max_len, usize::MAX);
    assert_eq!(
        capacity.source,
        "unbounded (model.max_sequence_length unavailable)"
    );
}

#[test]
fn cuda_kv_capacity_honors_env_before_metadata() {
    let capacity = resolve_cuda_kv_capacity(
        None,
        Some(8192),
        Some(16_384),
        10,
        Some(CudaDeviceMemorySnapshot {
            free_bytes: 20_000,
            total_bytes: 40_000,
        }),
    )
    .unwrap();
    assert_eq!(capacity.max_len, 8192);
    assert_eq!(capacity.source, "NXRT_CUDA_KV_MAX_LEN");
}

#[test]
fn cuda_kv_capacity_metadata_caps_oversized_explicit_override() {
    let capacity = resolve_cuda_kv_capacity(None, Some(8192), Some(4096), 10, None).unwrap();
    assert_eq!(capacity.max_len, 4096);
    assert!(
        capacity
            .source
            .contains("NXRT_CUDA_KV_MAX_LEN clamped by model.max_sequence_length"),
        "{}",
        capacity.source
    );
}

#[test]
fn cuda_kv_capacity_error_explains_source_and_device_memory() {
    let capacity = CudaKvCapacity {
        max_len: 4096,
        source: "model.max_sequence_length".to_owned(),
        metadata_max_len: Some(4096),
        device_memory: Some(CudaDeviceMemorySnapshot {
            free_bytes: 20_000,
            total_bytes: 40_000,
        }),
        bytes_per_token: 10,
    };
    let message = cuda_kv_capacity_exceeded_message(4097, &capacity);
    assert!(
        message.contains("requested context length 4097"),
        "{message}"
    );
    assert!(message.contains("configured max_len 4096"), "{message}");
    assert!(
        message.contains("source: model.max_sequence_length"),
        "{message}"
    );
    assert!(
        message.contains("model.max_sequence_length: 4096"),
        "{message}"
    );
    assert!(message.contains("CUDA free=20000 bytes"), "{message}");
    assert!(message.contains("NXRT_CUDA_KV_MAX_LEN"), "{message}");
}

#[cfg(feature = "native-cuda")]
#[test]
fn non_power_of_two_kv_growth_routes_overlapping_copies_through_scratch() {
    let inner = 32usize;
    let elem = 2usize;
    let old_stride = 2048 * inner * elem;
    let new_stride = 3000 * inner * elem;
    let segment = 2048 * inner * elem;

    assert_eq!(
        in_place_copy_route(old_stride, new_stride, segment),
        InPlaceCopyRoute::Scratch,
        "clamped non-power-of-two growth can overlap adjacent KV blocks and must not use cudaMemcpy device-to-device"
    );
    assert_eq!(
        in_place_copy_route(old_stride, old_stride * 2, segment),
        InPlaceCopyRoute::DeviceToDevice,
        "doubling growth keeps adjacent KV block copies disjoint"
    );
}

#[test]
fn graph_capture_auto_declines_for_non_owned_or_non_cuda() {
    let shared = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Shared,
    };
    assert!(!shared.is_capture_safe());
    assert!(!resolve_graph_capture_enabled(
        None, false, false, shared, false, None
    ));

    let cpu_owned = GraphCaptureStructuralSafety {
        device_is_cuda: false,
        kv_ownership: KvOwnership::Owned,
    };
    assert!(!cpu_owned.is_capture_safe());
    assert!(!resolve_graph_capture_enabled(
        None, false, false, cpu_owned, false, None
    ));
}

#[test]
fn graph_capture_env_explicit_overrides_auto_decision() {
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    let unsafe_structural = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Shared,
    };
    // NXRT_CUDA_GRAPH=0 forces OFF even when structurally safe.
    assert!(!resolve_graph_capture_enabled(
        None, true, false, safe, false, None
    ));
    // NXRT_CUDA_GRAPH=1 forces ON even when structure would decline
    // (the runtime decline machinery is still the final safety net).
    assert!(resolve_graph_capture_enabled(
        None,
        true,
        true,
        unsafe_structural,
        false,
        None
    ));
}

#[test]
fn graph_capture_programmatic_override_wins_over_env_and_structure() {
    let safe = GraphCaptureStructuralSafety {
        device_is_cuda: true,
        kv_ownership: KvOwnership::Owned,
    };
    // Programmatic Some(false) beats explicit env=1 and safe structure.
    assert!(!resolve_graph_capture_enabled(
        Some(false),
        true,
        true,
        safe,
        false,
        None
    ));
    // Programmatic Some(true) beats explicit env=0.
    assert!(resolve_graph_capture_enabled(
        Some(true),
        true,
        false,
        safe,
        false,
        None
    ));
}

#[test]
fn capture_fallback_emits_each_structured_decline_to_tracer() {
    let report = CaptureDeclineReport {
        entries: vec![nxrt_session::CaptureDecline {
            node_id: Some(12),
            op_type: "GroupQueryAttention".to_string(),
            domain: "com.microsoft".to_string(),
            reason: "requires warmed f32 q_seq==1 k_seq==1 fixed-capacity device-KV reference path"
                .to_string(),
            seam_reason: Some(nxrt_session::SeamReason::KernelCaptureUnsupported),
        }],
    };
    let (trace, events) = TraceContext::in_memory();

    trace_capture_declines(&trace, &report);

    let events = events.events();
    assert_eq!(events.len(), 1);
    let args = events[0].args.as_ref().unwrap();
    assert_eq!(args[nxrt_tracer::ARG_CAPTURE_REJECTED_NODE], 12);
    assert_eq!(
        args[nxrt_tracer::ARG_CAPTURE_REJECTED_OP],
        "GroupQueryAttention"
    );
    assert_eq!(
        args[nxrt_tracer::ARG_CAPTURE_REJECTED_REASON],
        report.entries[0].reason
    );
}

#[test]
fn graph_uses_decode_pool_detects_quantized_ops_including_subgraphs() {
    let f32_vec =
        |graph: &mut Graph| graph.create_value(DataType::Float32, vec![1.into(), 8.into()]);

    // Dense-f32 graph (only MatMul) gains nothing from the SPMD decode pool.
    let mut dense = Graph::new();
    let a = f32_vec(&mut dense);
    let b = dense.create_value(DataType::Float32, vec![8.into(), 8.into()]);
    let out = f32_vec(&mut dense);
    insert_op(&mut dense, "MatMul", vec![a, b], out, &[]);
    assert!(!graph_uses_decode_pool(&dense));

    // Quantized graph (MatMulNBits) dispatches through the SPMD pool.
    let mut quant = Graph::new();
    let qa = f32_vec(&mut quant);
    let qw = quant.create_value(DataType::Uint8, vec![8.into(), 2.into()]);
    let qout = f32_vec(&mut quant);
    insert_op(&mut quant, "MatMulNBits", vec![qa, qw], qout, &[]);
    assert!(graph_uses_decode_pool(&quant));

    // A quantized op nested in an `If` subgraph is still detected.
    let mut branch = Graph::new();
    let ba = f32_vec(&mut branch);
    let bw = branch.create_value(DataType::Uint8, vec![8.into(), 2.into()]);
    let bout = f32_vec(&mut branch);
    insert_op(&mut branch, "MatMulNBits", vec![ba, bw], bout, &[]);
    let mut outer = Graph::new();
    let cond = outer.create_value(DataType::Bool, vec![1.into()]);
    let if_out = f32_vec(&mut outer);
    insert_op(
        &mut outer,
        "If",
        vec![cond],
        if_out,
        &[("then_branch", Attribute::Graph(Box::new(branch)))],
    );
    assert!(graph_uses_decode_pool(&outer));
}
