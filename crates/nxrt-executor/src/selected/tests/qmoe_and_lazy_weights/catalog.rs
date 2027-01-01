use super::*;

#[test]
fn routed_factory_catalogs_real_fused_external_banks_without_paging_or_body_compile() {
    use nxrt_ir::dequantize_packed::Format;

    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    for formats in [[None, None], [Some(Format::Q4_0), Some(Format::Q8_0)]] {
        let mut graph =
            nxrt_ort_testkit::routed_moe::fixture_banks(3, 32, 32, formats).graph;
        nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        nxrt_optimizer::routed_moe::RoutedMoeFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let node = graph
            .nodes()
            .values()
            .find(|node| node.op_type == nxrt_ir::routed_moe::OP)
            .expect("real standard grouped source must fuse")
            .clone();
        let banks: Vec<_> = node.inputs()[2..].iter().copied().flatten().collect();
        let path = std::env::temp_dir().join(format!(
            "cold-expert-metadata-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut payload = vec![0u8; 17];
        for &value in &banks {
            let metadata = graph.value(value);
            let shape = nxrt_ir::as_static_shape(metadata.shape()).unwrap();
            let bytes = metadata
                .dtype()
                .checked_storage_bytes(shape.iter().product())
                .unwrap();
            let weight = WeightRef::External {
                path: path.clone(),
                offset: payload.len(),
                length: bytes,
                dtype: metadata.dtype(),
                dims: shape,
            };
            let name = metadata.name.as_deref().unwrap_or("");
            if metadata.dtype() == DataType::Float32 {
                for _ in 0..bytes / 4 {
                    payload.extend_from_slice(&0.125f32.to_ne_bytes());
                }
            } else {
                payload.resize(
                    payload.len() + bytes,
                    if name.starts_with('z') { 0x77 } else { 0x88 },
                );
            }
            graph.retain_inputs(|input| input != value);
            graph.set_initializer(value, weight);
        }
        std::fs::write(&path, payload).unwrap();
        let mut weights = WeightStore::new();
        weights.map_external(&path).unwrap();
        let weights = Arc::new(weights);
        let cpu = CpuExecutionProvider::new().unwrap();
        let (handles, catalogs) = super::super::build::build_lazy_weight_handles_and_candidates(
            &graph,
            &weights,
            &cpu,
            &test_selected_node_contracts(&graph, &cpu),
        )
        .unwrap();
        assert!(handles.is_empty());
        assert_eq!(catalogs.len(), banks.len());
        for &value in &banks {
            let weight = &graph.initializers()[&value];
            let catalog = &catalogs[&value];
            assert!(catalog.is_pageable(), "{:?}", catalog.pageability());
            assert_eq!(catalog.layout().source_shape, weight.dims());
            let WeightRef::External { offset, length, .. } = weight else {
                panic!("real external source required");
            };
            assert_eq!(catalog.tensor_offset(), *offset);
            assert_eq!(catalog.tensor_len(), *length);
            for expert in 0..3 {
                let absolute = catalog.region(expert).unwrap();
                assert_eq!(absolute.offset, offset + expert * length / 3);
                assert_eq!(absolute.len, length / 3);
                let range = catalog.relative_range(expert).unwrap();
                assert_eq!(
                    range,
                    (expert * catalog.tensor_len() / 3)..((expert + 1) * catalog.tensor_len() / 3)
                );
            }
        }
        if formats == [None, None] {
            // Same actual CPU graph with/without discovery: metadata must not
            // activate callbacks, requests or alter successful/failing execution.
            let mut observations = Vec::new();
            for enabled in [false, true] {
                let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
                let mut observer = WeightDeliveryEp::new(false, deliveries.clone());
                observer.native_metadata_observer = Some(enabled);
                let observer = Arc::new(observer);
                let mut exec = crate::session_build::build(
                    graph.clone(),
                    weights.clone(),
                    observer.clone(),
                    None,
                    None,
                    &Default::default(),
                )
                .unwrap();
                assert_eq!(
                    exec.expert_region_candidates().len(),
                    if enabled { banks.len() } else { 0 }
                );
                assert!(exec.weight_handles.is_empty());
                let bank_delivery = super::super::build::finalized_expert_banks(
                    &exec.graph,
                    &test_selected_node_contracts(&exec.graph, observer.as_ref()),
                    &exec.weight_handles,
                    &exec.expert_region_candidates,
                )
                .unwrap();
                assert_eq!(bank_delivery.len(), 1);
                assert_eq!(bank_delivery[0].group().members, banks);
                assert!(matches!(
                    bank_delivery[0].delivery(),
                    nxrt_ep_api::ExpertBankDelivery::Resident
                ));
                assert_eq!(
                    exec.residency_plan().len(),
                    0,
                    "cold metadata alone does not admit residency work"
                );
                let x = Tensor::from_f32(&[1, 3, 32], &vec![0.25; 96]).unwrap();
                let router =
                    Tensor::from_f32(&[3, 3], &[2., 1., 0., 2., 1., 0., 2., 1., 0.]).unwrap();
                let output = exec.run(&[("x", &x), ("router", &router)]).unwrap()[0].to_vec_f32();
                assert!(output.iter().all(|v| v.is_finite()));
                assert!(output.iter().any(|v| *v != 0.));
                let invalid = Tensor::from_f32(&[1, 3, 31], &vec![0.25; 93]).unwrap();
                assert!(exec.run(&[("x", &invalid), ("router", &router)]).is_err());
                assert_eq!(
                    exec.run(&[("x", &x), ("router", &router)]).unwrap()[0].to_vec_f32(),
                    output
                );
                assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
                observations.push((
                    output,
                    observer.allocations.load(Ordering::Relaxed),
                    observer.host_uploads.load(Ordering::Relaxed),
                    deliveries.lock().unwrap().clone(),
                ));
            }
            assert_eq!(observations[0], observations[1]);
        }
        // Ordinary unknown/mutable banks remain legal graph operands, not source proofs.
        graph.add_input(banks[0]);
        let (_, filtered) = super::super::build::build_lazy_weight_handles_and_candidates(
            &graph,
            &weights,
            &cpu,
            &test_selected_node_contracts(&graph, &cpu),
        )
        .unwrap();
        assert_eq!(filtered.len(), banks.len() - 1);
        drop(weights);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn expert_metadata_discovery_without_paging_keeps_lazy_delivery_disabled() {
    let (mut graph, weights, _path) = qmoe_expert_region_diagnostic_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let allocations = Arc::new(AtomicUsize::new(0));
    let uploads = Arc::new(AtomicUsize::new(0));
    let ep = WeightDeliveryEp::non_host(
        false,
        deliveries.clone(),
        allocations.clone(),
        uploads.clone(),
    );
    let (handles, candidates) = super::super::build::build_lazy_weight_handles_and_candidates(
        &graph,
        &weights,
        &ep,
        &test_selected_node_contracts(&graph, &ep),
    )
    .unwrap();
    assert!(handles.is_empty());
    assert_eq!(candidates.len(), 2);
    assert!(candidates.values().all(|catalog| catalog.is_pageable()));
    let value = *graph.initializers().keys().next().unwrap();
    graph.add_input(value);
    let (_, filtered) = super::super::build::build_lazy_weight_handles_and_candidates(
        &graph,
        &weights,
        &ep,
        &test_selected_node_contracts(&graph, &ep),
    )
    .unwrap();
    assert_eq!(
        filtered.len(),
        1,
        "overridable defaults are not immutable bank sources"
    );
    assert!(!filtered.contains_key(&value));
    assert!(deliveries.lock().unwrap().is_empty());
    assert_eq!(allocations.load(Ordering::Relaxed), 0);
    assert_eq!(uploads.load(Ordering::Relaxed), 0);
    assert_eq!(ep.routed_residency_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn qmoe_expert_region_candidates_partition_expert_major_bank_without_changing_handle_output() {
    let (graph, weights) = complete_qmoe_weight_delivery_fixture();
    let bank_count = graph.initializers().len();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let executor = crate::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    // Existing behavior unchanged: still exactly one lazy weight handle per
    // initializer (both packed/scales pairs), each with exactly one region.
    assert_eq!(executor.weight_handles.len(), bank_count);
    for handle in executor.weight_handles.values() {
        let WeightHandle::Lazy(lazy) = handle else {
            panic!("expected a lazy weight handle");
        };
        assert_eq!(lazy.regions.len(), 1);
    }

    // Additive: every QMoE bank initializer got a per-expert region candidate.
    let candidates = executor.expert_region_candidates();
    assert_eq!(candidates.len(), bank_count);
    for catalog in candidates.values() {
        assert!(catalog.is_pageable(), "{:?}", catalog.pageability());
        // Regions exactly partition the tensor: contiguous, non-overlapping.
        let mut expected_start = 0usize;
        for expert in 0..catalog.layout().experts {
            let range = catalog
                .relative_range(expert)
                .unwrap_or_else(|| panic!("expert {expert} must have a region"));
            assert_eq!(range.start, expected_start);
            expected_start = range.end;
        }
        assert_eq!(expected_start, catalog.tensor_len());
        assert!(catalog.region(catalog.layout().experts).is_none());
    }
}

#[test]
fn qmoe_expert_region_candidates_omit_unknown_geometry_and_keep_atomic_bank_resident() {
    let (mut graph, weights, path) = qmoe_expert_region_diagnostic_fixture();
    // Corrupt the fc1 packed initializer to rank-2 so it can no longer derive
    // an expert-major layout; discovery must omit unknown geometry rather
    // than invent an interleaved storage contract.
    let packed_value = graph
        .initializers()
        .keys()
        .copied()
        .find(|value| graph.value(*value).name.as_deref() == Some("fc1_packed"))
        .expect("fc1_packed initializer must exist");
    graph.set_initializer(
        packed_value,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: 24,
            dtype: DataType::Uint8,
            dims: vec![6, 4],
        },
    );

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let executor = crate::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let candidates = executor.expert_region_candidates();
    assert_eq!(candidates.len(), 1);
    assert!(!candidates.contains_key(&packed_value));
    assert!(
        candidates.values().all(|catalog| catalog.is_pageable()),
        "known scales remain visible"
    );

    assert!(
        executor.weight_handles.is_empty(),
        "one unavailable member keeps the complete atomic bank resident"
    );
    assert!(executor.residency_plan().is_empty());
}

/// Dispatch-time integration proof for issue #82 slice 5: `execute_kernel`
/// acquires exactly one routed-residency guard per QMoE dispatch (never zero,
/// never more than once per node — `find_map` short-circuits on the first
/// matching catalog), and never for a non-QMoE-family node.
#[test]
fn qmoe_dispatch_acquires_exactly_one_routed_residency_guard_per_node() {
    let (graph, weights) = complete_qmoe_weight_delivery_fixture();
    assert_eq!(graph.initializers().len(), 4);
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let calls = Arc::clone(&ep.routed_residency_calls);
    let mut executor = crate::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    assert!(
        executor
            .plan
            .iter()
            .any(|plan| plan.has_lazy_bindings && plan.routed_residency)
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let values: Vec<f32> = (0..64).map(|i| i as f32 * 0.03125 - 1.).collect();
    let input = Tensor::from_f32(&[4, 16], &values).unwrap();
    let router = Tensor::from_f32(&[4, 4], &[0.25; 16]).unwrap();
    let output = executor.run(&[("X", &input), ("router", &router)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), values);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "one QMoE dispatch must acquire exactly one routed-residency guard"
    );

    // A second dispatch of the same (only) node acquires exactly one more,
    // proving the guard is re-acquired per dispatch rather than leaked or
    // acquired once and reused stale.
    let output = executor.run(&[("X", &input), ("router", &router)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), values);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

/// A non-QMoE-family node (plain `Identity`) must never trigger routed-
/// residency guard acquisition, proving the dispatch-site gate is scoped to
/// `LazyWeightBoundary::{QMoe, BlockQuantizedMoe}` and not every node.
#[test]
fn non_qmoe_dispatch_never_acquires_a_routed_residency_guard() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([1, 4]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 4]));
    let node = Node::new(NodeId(0), "Identity", vec![Some(input)], vec![output]);
    graph.insert_node(node);
    graph.add_output(output);

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let calls = Arc::clone(&ep.routed_residency_calls);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let values = Tensor::from_f32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let _ = executor.run(&[("input", &values)]).unwrap();
    assert_eq!(
        calls.load(Ordering::Relaxed),
        0,
        "a non-QMoE-family node must never acquire a routed-residency guard"
    );
}

#[test]
fn claim_time_optional_input_dtype_is_undefined_not_silently_float32() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 1);
    let data = graph.create_named_value("data", DataType::Float32, static_shape([1]));
    let training_mode = graph.create_named_value("training_mode", DataType::Bool, static_shape([]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
    graph.add_input(data);
    graph.add_input(training_mode);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "OptionalContract",
        vec![Some(data), None, Some(training_mode)],
        vec![output],
    ));

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(false, deliveries);
    ep.optional_input_contract = true;
    let executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    );
    assert!(
        executor.is_ok(),
        "an omitted optional input must reach supports_op as DataType::Undefined"
    );
}

#[test]
fn optional_input_slots_agree_through_claim_compile_and_public_execution() {
    for encoded in [false, true] {
        for prepared in [false, true] {
            for trailing in [false, true] {
                let mut graph = Graph::new();
                graph.set_opset_import("test.optional", 1);
                let data = graph.create_named_value("data", DataType::Float32, static_shape([1]));
                let training =
                    graph.create_named_value("training", DataType::Bool, static_shape([]));
                let output =
                    graph.create_named_value("output", DataType::Float32, static_shape([1]));
                graph.add_input(data);
                graph.add_input(training);
                graph.add_output(output);
                let mut inputs = vec![Some(data), None, Some(training)];
                if trailing {
                    inputs.extend([None, None]);
                }
                let mut node = Node::new(NodeId(0), "OptionalContract", inputs, vec![output]);
                node.set_domain("test.optional");
                graph.insert_node(node);
                let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
                let mut provider = WeightDeliveryEp::new(false, Arc::clone(&deliveries));
                provider.optional_input_contract = true;
                let provider: Arc<dyn ExecutionProvider> = Arc::new(provider);
                let mut session = if encoded {
                    let bytes =
                        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))
                            .unwrap();
                    crate::InferenceSession::builder()
                        .model_bytes(bytes.to_vec())
                        .execution_provider(provider)
                        .build()
                        .unwrap()
                } else {
                    crate::InferenceSession::from_graph_with_provider(
                        graph,
                        Arc::new(WeightStore::new()),
                        std::path::Path::new("."),
                        provider,
                        None,
                    )
                    .unwrap()
                };
                let data = Tensor::from_f32(&[1], &[7.25]).unwrap();
                let training = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
                let bindings = [("data", &data), ("training", &training)];
                if prepared {
                    session
                        .prepare_with_device_bindings(&bindings, &mut [])
                        .unwrap()
                        .require_complete()
                        .unwrap();
                }
                let output = session.run(&bindings).unwrap();
                assert_eq!(output[0].to_vec_f32(), [7.25]);
                let seen = deliveries.lock().unwrap();
                for phase in ["optional.claim", "optional.compile", "optional.execute"] {
                    assert!(
                        seen.contains(&phase),
                        "missing {phase}; encoded={encoded}, prepared={prepared}, trailing={trailing}"
                    );
                }
            }
        }
    }
}

#[test]
fn public_block_moe_accepts_preserved_trailing_optional_inputs() {
    const H: usize = 32;
    let mut expected = None;
    for prepared in [false, true] {
        for trailing in [0, 2, 4, 5] {
            let mut graph = Graph::new();
            graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            let data = graph.create_named_value("data", DataType::Float32, static_shape([1, H]));
            let router =
                graph.create_named_value("router", DataType::Float32, static_shape([1, 2]));
            let output =
                graph.create_named_value("output", DataType::Float32, static_shape([1, H]));
            let mut weight = |name: &str| {
                let shape = vec![2, H, 1, 17];
                let value = graph.create_named_value(
                    name,
                    DataType::Uint8,
                    static_shape(shape.iter().copied()),
                );
                let mut packed = vec![0x22; 2 * H * 17];
                for block in packed.chunks_exact_mut(17) {
                    block[0] = 121;
                }
                graph.set_initializer(
                    value,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(DataType::Uint8, shape, packed)
                            .into(),
                    ),
                );
                value
            };
            let fc1 = weight("fc1");
            let fc2 = weight("fc2");
            let mut inputs = vec![Some(data), Some(router), Some(fc1), None, Some(fc2)];
            inputs.extend(std::iter::repeat_n(None, trailing));
            let mut node = Node::new(NodeId(0), "BlockQuantizedMoE", inputs, vec![output]);
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            for (name, attr) in [
                (
                    "fc1_format",
                    nxrt_ir::Attribute::String(b"mxfp4".to_vec()),
                ),
                (
                    "fc2_format",
                    nxrt_ir::Attribute::String(b"mxfp4".to_vec()),
                ),
                ("block_layout_version", nxrt_ir::Attribute::Int(1)),
                (
                    "activation_type",
                    nxrt_ir::Attribute::String(b"identity".to_vec()),
                ),
                ("k", nxrt_ir::Attribute::Int(1)),
                (
                    "normalize_routing_weights",
                    nxrt_ir::Attribute::Int(1),
                ),
            ] {
                node.attributes.insert(name.into(), attr);
            }
            graph.add_input(data);
            graph.add_input(router);
            graph.add_output(output);
            graph.insert_node(node);
            let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))
                .unwrap();
            let built = crate::InferenceSession::builder()
                .model_bytes(bytes.to_vec())
                .execution_provider(Arc::new(CpuExecutionProvider::new().unwrap()))
                .build();
            if trailing == 5 {
                let Err(error) = built else {
                    panic!("ten positional slots must not be accepted by a nine-input operator");
                };
                let message = error.to_string();
                assert!(
                    message.contains("expected 5 to 9 positional inputs, got 10"),
                    "{message}"
                );
                continue;
            }
            let mut session = built.unwrap();
            let data = Tensor::from_f32(&[1, H], &[0.125; H]).unwrap();
            let router = Tensor::from_f32(&[1, 2], &[4., -4.]).unwrap();
            let bindings = [("data", &data), ("router", &router)];
            if prepared {
                let report = session
                    .prepare_with_device_bindings(&bindings, &mut [])
                    .unwrap();
                assert!(
                    matches!(report, nxrt_session::WorkspacePreparationReport::Deferred { .. }),
                    "shape-only preparation cannot infer packed expert strides"
                );
            }
            let output = session.run(&bindings).unwrap();
            let values = output[0].to_vec_f32();
            assert!(values.iter().all(|x| x.is_finite() && *x != 0.));
            assert_eq!(
                *expected.get_or_insert_with(|| output[0].as_bytes().to_vec()),
                output[0].as_bytes()
            );
        }
    }
}

#[test]
fn executor_opens_per_op_span_only_when_tracing_enabled() {
    use nxrt_tracer::TraceContext;

    // Disabled (default noop): no spans recorded, hot path stays quiet.
    {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ep: Arc<dyn ExecutionProvider> =
            Arc::new(WeightDeliveryEp::new(false, Arc::clone(&deliveries)));
        let mut executor =
            crate::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
        let (trace, events) = TraceContext::in_memory();
        trace.set_enabled(false);
        executor.set_trace_context(trace);
        let _ = executor.run(&[]).unwrap();
        drop(executor);
        std::fs::remove_file(path).unwrap();
        assert!(
            events.events().is_empty(),
            "a disabled trace context must not open op spans"
        );
    }

    // Enabled: exactly one op span per executed node, named by op type.
    {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ep: Arc<dyn ExecutionProvider> =
            Arc::new(WeightDeliveryEp::new(false, Arc::clone(&deliveries)));
        let mut executor =
            crate::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
        let (trace, events) = TraceContext::in_memory();
        executor.set_trace_context(trace);
        let _ = executor.run(&[]).unwrap();
        drop(executor);
        std::fs::remove_file(path).unwrap();
        let spans = events.events();
        assert_eq!(spans.len(), 1, "one op span per executed node");
        assert_eq!(spans[0].name, "CopyWeight");
        assert_eq!(spans[0].cat, "op");
    }
}

#[test]
fn op_capture_trace_annotates_span_with_status_and_reason() {
    use nxrt_tracer::TraceContext;

    // Rejected: both a status and the actionable why-not reason land on the
    // active op-span. This is the branch a production model that declines
    // capture would hit; the qwen fixture captures cleanly so it is proven
    // here directly rather than in the live trace.
    {
        let (trace, events) = TraceContext::in_memory();
        {
            let _span = trace.span("MatMulNBits", "op");
            OpCaptureTrace::Rejected(
                "kernel declares CaptureSupport::Unsupported: per-call workspace alloc",
            )
            .annotate();
        }

        let recorded = events.events();
        assert_eq!(recorded.len(), 1);
        let args = recorded[0].args.as_ref().unwrap();
        assert_eq!(args[ARG_CAPTURE_STATUS], "rejected");
        assert!(
            args[ARG_CAPTURE_REASON]
                .as_str()
                .unwrap()
                .contains("CaptureSupport::Unsupported")
        );
    }

    // Captured: status only, no reason (nothing was declined).
    {
        let (trace, events) = TraceContext::in_memory();
        {
            let _span = trace.span("MatMulNBits", "op");
            OpCaptureTrace::Captured.annotate();
        }
        let recorded = events.events();
        let args = recorded[0].args.as_ref().unwrap();
        assert_eq!(args[ARG_CAPTURE_STATUS], "captured");
    }

    // Eager: no capture attempt, so no capture annotation at all.
    {
        let (trace, events) = TraceContext::in_memory();
        {
            let _span = trace.span("MatMulNBits", "op");
            OpCaptureTrace::Eager.annotate();
        }
        let recorded = events.events();
        assert!(
            recorded[0]
                .args
                .as_ref()
                .map(|a| a.get(ARG_CAPTURE_STATUS).is_none())
                .unwrap_or(true),
            "eager ops carry no capture status"
        );
    }
}
