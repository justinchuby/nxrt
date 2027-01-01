use super::*;
#[cfg(feature = "cuda")]
use nxrt_ir::Attribute;
#[cfg(feature = "cuda")]
use nxrt_ir::static_shape;
use nxrt_ir::{Graph, Node, NodeId};

#[test]
fn persistent_binding_aliases_input_output_and_suppresses_materialization() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let length = graph.intern_symbol("length");
    let input = graph.create_named_value("input", DataType::Float32, vec![length.into()]);
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, vec![length.into()]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));
    graph.add_output(output);
    let mut session = InferenceSession::from_graph(graph).unwrap();
    let mut binding = session
        .allocate_device_binding("input", Some("output"), DataType::Float32, vec![4], vec![2])
        .unwrap();
    let ptr = binding.device_ptr();
    let bytes = [-2.0f32, 3.0, -4.0, 5.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    binding.write_bytes(0, &bytes).unwrap();

    let outputs = session
        .run_with_device_bindings(&[], std::slice::from_mut(&mut binding))
        .unwrap();
    assert_eq!(outputs.len(), 1);
    assert!(outputs[0].is_none());
    assert_eq!(binding.device_ptr(), ptr);
    assert_eq!(binding.logical_shape(), &[2]);
    let values = binding
        .read_bytes()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect::<Vec<_>>();
    assert_eq!(values, vec![0.0, 3.0, -4.0, 5.0]);
    assert_eq!(
        binding.transfer_stats(),
        DeviceBindingTransferStats {
            host_upload_calls: 1,
            host_upload_bytes: 16,
            host_download_calls: 1,
            host_download_bytes: 16,
        }
    );
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_graph_replay_uses_persistent_io_without_device_allocations() {
    let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
        eprintln!("skipping session CUDA graph test: CUDA runtime unavailable");
        return;
    };
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let input = graph.create_named_value("input", DataType::Int64, static_shape([1]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(output);

    let mut session = InferenceSession::from_parts(
        graph,
        std::sync::Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        EpContextDumpConfig::default(),
        ModelMetadata::default(),
        SessionExecutionConfig {
            preparation: PreparationOptions::default(),
            load_limits: nxrt_loader::OnnxLoadLimits::default(),
            runtime_policy: SessionRuntimePolicy::default(),
            sibling_storage: None,
            providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
            try_host_root: false,
            fallback_provider: None,
            execution_resources: None,
            shared_weights: None,
            placement_plan: None,
        },
    )
    .unwrap();
    let mut input = session
        .allocate_device_binding("input", None::<String>, DataType::Int64, vec![1], vec![1])
        .unwrap();
    let output = session
        .allocate_device_output_binding("output", DataType::Float32, vec![1], vec![1])
        .unwrap();
    input.write_bytes(0, &7i64.to_le_bytes()).unwrap();
    let mut bindings = vec![input, output];
    session
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    assert_eq!(read_bound_f32(&mut bindings[1]), 7.0);

    input_write(&mut bindings[0], 11);
    assert!(matches!(
        session
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    assert_eq!(read_bound_f32(&mut bindings[1]), 11.0);

    let before = session.device_allocation_counts().unwrap();
    // Fixed lane policy cannot retire the direct session recording.
    session.execution_lane().disable_fixed_sequences().unwrap();
    input_write(&mut bindings[0], 23);
    assert_eq!(
        session.replay_device_graph(&mut bindings).unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    assert_eq!(read_bound_f32(&mut bindings[1]), 23.0);
    assert_eq!(session.device_allocation_counts().unwrap(), before);
    assert!(session.execution_lane().reset_device_graph().unwrap());
    assert!(!session.reset_device_graph().unwrap());

    input_write(&mut bindings[0], 31);
    assert!(matches!(
        session
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    assert_eq!(read_bound_f32(&mut bindings[1]), 31.0);
    input_write(&mut bindings[0], 47);
    assert_eq!(
        session.replay_device_graph(&mut bindings).unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    assert_eq!(read_bound_f32(&mut bindings[1]), 47.0);
    assert!(session.reset_device_graph().unwrap());
}

/// Exercise the same independent recordings used for speculative decode.
#[cfg(feature = "cuda")]
#[test]
fn verify_retirement_keeps_primary_replay_live() {
    let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
        eprintln!("skipping session Verify-slot test: CUDA runtime unavailable");
        return;
    };
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let input = graph.create_named_value("input", DataType::Int64, static_shape([1]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(output);

    let mut session = InferenceSession::from_parts(
        graph,
        std::sync::Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        EpContextDumpConfig::default(),
        ModelMetadata::default(),
        SessionExecutionConfig {
            preparation: PreparationOptions::default(),
            load_limits: nxrt_loader::OnnxLoadLimits::default(),
            runtime_policy: SessionRuntimePolicy::default(),
            sibling_storage: None,
            providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
            try_host_root: false,
            fallback_provider: None,
            execution_resources: None,
            shared_weights: None,
            placement_plan: None,
        },
    )
    .unwrap();

    session.enable_verify_sibling().unwrap();
    let allocate = |session: &InferenceSession| {
        vec![
            session
                .allocate_device_binding("input", None::<String>, DataType::Int64, vec![1], vec![1])
                .unwrap(),
            session
                .allocate_device_output_binding("output", DataType::Float32, vec![1], vec![1])
                .unwrap(),
        ]
    };
    let mut primary = allocate(&session);
    let mut verify = allocate(&session);
    input_write(&mut primary[0], 3);
    session.run_with_device_bindings(&[], &mut primary).unwrap();
    assert_eq!(read_bound_f32(&mut primary[1]), 3.0);
    input_write(&mut verify[0], 7);
    session
        .bound_program(crate::ProgramTarget::Verify)
        .unwrap()
        .run(crate::RegionInputs::Tensors(&[]), &mut verify)
        .unwrap();
    assert_eq!(read_bound_f32(&mut verify[1]), 7.0);

    input_write(&mut primary[0], 11);
    assert!(matches!(
        session
            .try_capture_with_device_bindings(&[], &mut primary)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    assert_eq!(read_bound_f32(&mut primary[1]), 11.0);
    input_write(&mut verify[0], 13);
    assert!(matches!(
        session
            .bound_program(crate::ProgramTarget::Verify)
            .unwrap()
            .try_capture(&[], &mut verify)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    assert_eq!(read_bound_f32(&mut verify[1]), 13.0);

    let before = session.device_allocation_counts().unwrap();
    input_write(&mut primary[0], 19);
    assert_eq!(
        session.replay_device_graph(&mut primary).unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    assert_eq!(read_bound_f32(&mut primary[1]), 19.0);
    input_write(&mut verify[0], 23);
    assert_eq!(
        session
            .bound_program(crate::ProgramTarget::Verify)
            .unwrap()
            .replay(&mut verify)
            .unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    assert_eq!(read_bound_f32(&mut verify[1]), 23.0);
    assert_eq!(session.device_allocation_counts().unwrap(), before);
    assert!(
        session
            .reset_program_graph(crate::ProgramTarget::Verify)
            .unwrap()
    );

    input_write(&mut primary[0], 47);
    assert_eq!(
        session.replay_device_graph(&mut primary).unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    assert_eq!(read_bound_f32(&mut primary[1]), 47.0);
    assert!(session.reset_device_graph().unwrap());
}

#[cfg(feature = "cuda")]
#[test]
fn segmented_cuda_graph_claims_whole_subgraph_around_eager_seam() {
    let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
        eprintln!("skipping segmented session CUDA graph test: CUDA runtime unavailable");
        return;
    };
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

    // A decoder-like chain with a deliberately non-capturable node in the
    // middle: input -> Cast(f32) -> Clip(min/max attrs) -> Cast(i64) -> out.
    // Cast is CUDA-graph capture-safe (it skips its trailing sync while the
    // stream is capturing); Clip declines capture, so it forces a segment
    // boundary while remaining CUDA-placed. Over integer inputs and a wide
    // clip the chain round-trips to the identity.
    let n = 4usize;
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let input = graph.create_named_value("input", DataType::Int64, static_shape([n]));
    graph.add_input(input);
    let as_float = graph.create_named_value("as_float", DataType::Float32, static_shape([n]));
    let mut cast_in = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![as_float]);
    cast_in
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast_in);
    let clipped = graph.create_named_value("clipped", DataType::Float32, static_shape([n]));
    let mut clip = Node::new(NodeId(1), "Clip", vec![Some(as_float)], vec![clipped]);
    clip.attributes
        .insert("min".into(), Attribute::Float(-1000.0));
    clip.attributes
        .insert("max".into(), Attribute::Float(1000.0));
    graph.insert_node(clip);
    let output = graph.create_named_value("output", DataType::Int64, static_shape([n]));
    let mut cast_out = Node::new(NodeId(2), "Cast", vec![Some(clipped)], vec![output]);
    cast_out
        .attributes
        .insert("to".into(), Attribute::Int(DataType::Int64 as i64));
    graph.insert_node(cast_out);
    graph.add_output(output);

    let mut session = InferenceSession::from_parts(
        graph,
        std::sync::Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        EpContextDumpConfig::default(),
        ModelMetadata::default(),
        SessionExecutionConfig {
            preparation: PreparationOptions::default(),
            load_limits: nxrt_loader::OnnxLoadLimits::default(),
            runtime_policy: SessionRuntimePolicy::default(),
            sibling_storage: None,
            providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
            try_host_root: false,
            fallback_provider: None,
            execution_resources: None,
            shared_weights: None,
            placement_plan: None,
        },
    )
    .unwrap();

    let input_binding = session
        .allocate_device_binding("input", None::<String>, DataType::Int64, vec![n], vec![n])
        .unwrap();
    let output_binding = session
        .allocate_device_output_binding("output", DataType::Int64, vec![n], vec![n])
        .unwrap();
    let mut bindings = vec![input_binding, output_binding];

    // Warmup / eager reference for input A (also warms the shape-keyed
    // kernels the capture pass requires).
    let values_a = [-2i64, 3, -4, 5];
    write_bound_i64(&mut bindings[0], &values_a);
    session
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    let eager_a = read_bound_i64_vec(&mut bindings[1]);
    assert_eq!(
        eager_a,
        values_a.to_vec(),
        "Cast∘Clip∘Cast round-trips ints"
    );

    // Segmented capture: the whole subgraph is still claimed and run on the
    // CUDA EP even though Clip is not capturable.
    match session
        .try_capture_with_device_bindings(&[], &mut bindings)
        .unwrap()
    {
        DeviceGraphCaptureResult::Captured(outputs) => {
            assert!(
                outputs.iter().all(Option::is_none),
                "device-bound outputs must not materialize to host"
            );
        }
        DeviceGraphCaptureResult::NotCapturable(report) => {
            panic!(
                "expected the CUDA EP to claim the whole subgraph via segmented capture, \
                     got a full decline: {report}"
            );
        }
    }
    // Whole-subgraph claim, split into two captured segments around one seam.
    assert_eq!(
        session.captured_graph_segment_count(),
        2,
        "Clip should split the plan into two captured Cast segments"
    );
    let seams = session.capture_segmentation();
    assert_eq!(seams.len(), 1, "exactly one eager seam node (Clip)");
    assert_eq!(seams[0].op_type, "Clip");
    // Token-exact: the segmented capture pass matches the eager reference.
    assert_eq!(read_bound_i64_vec(&mut bindings[1]), eager_a);

    // Segmented replay for a new input B interleaves the two captured Cast
    // segment graphs with the eager Clip seam, and stays token-exact.
    let values_b = [7i64, -1, 0, -8];
    write_bound_i64(&mut bindings[0], &values_b);
    assert_eq!(
        session.replay_device_graph(&mut bindings).unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    let replay_b = read_bound_i64_vec(&mut bindings[1]);

    // Independent eager reference for input B.
    assert!(session.reset_device_graph().unwrap());
    write_bound_i64(&mut bindings[0], &values_b);
    session
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    let eager_b = read_bound_i64_vec(&mut bindings[1]);
    assert_eq!(
        replay_b, eager_b,
        "segmented replay must be bit-identical to eager execution"
    );
    assert_eq!(replay_b, values_b.to_vec());
}

/// Inc-1b PR-3 capture-engagement (Harry #588 rec #2, #3): the
/// decode-inline sibling folds its inlined body ops into a captured device
/// graph (`captured_segment_count() >= 1`) while staying
/// byte-exact with the eager sibling run — and the shared-EP invalidation path
/// (`reset_program_graph`) drops that graph cleanly. Distinct
/// (non-aliased) present/past bindings, so each run is idempotent
/// for a fixed input and the eager vs captured comparison is exact.
#[cfg(feature = "cuda")]
#[test]
fn decode_inline_sibling_folds_body_into_captured_graph_byte_exact() {
    use nxrt_ir::Dim;

    let Ok(mut ep) = nxrt_ep_cuda::CudaExecutionProvider::new(0) else {
        eprintln!("skipping decode-inline capture-engagement test: CUDA runtime unavailable");
        return;
    };
    nxrt_ep_api::ExecutionProvider::initialize(&mut ep, &Default::default()).unwrap();

    const W: usize = 3;
    // Hybrid single-trip recurrent Scan: state threaded through the body,
    // one scan input at decode extent 1. Body: present = state + scan_in;
    // scan_out = present * scan_in. Distinct present/past (no in-place alias).
    let mut body = Graph::new();
    body.set_opset_import("", 17);
    let state = body.create_named_value("state", DataType::Float32, static_shape([W]));
    let scan_in = body.create_named_value("scan_in", DataType::Float32, static_shape([W]));
    body.add_input(state);
    body.add_input(scan_in);
    let present = body.create_named_value("present", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(state), Some(scan_in)],
        vec![present],
    ));
    let y = body.create_named_value("y", DataType::Float32, static_shape([W]));
    body.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(present), Some(scan_in)],
        vec![y],
    ));
    body.add_output(present);
    body.add_output(y);

    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let seq = graph.intern_symbol("seq");
    let past_state = graph.create_named_value("past_state", DataType::Float32, static_shape([W]));
    graph.add_input(past_state);
    let x = graph.create_named_value("x", DataType::Float32, vec![Dim::from(seq), Dim::Static(W)]);
    graph.add_input(x);
    let present_state =
        graph.create_named_value("present_state", DataType::Float32, static_shape([W]));
    let scan_out = graph.create_named_value(
        "scan_out",
        DataType::Float32,
        vec![Dim::from(seq), Dim::Static(W)],
    );
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(past_state), Some(x)],
        vec![present_state, scan_out],
    );
    scan.attributes
        .insert("num_scan_inputs".to_string(), Attribute::Int(1));
    let scan_id = graph.insert_node(scan);
    graph.set_subgraph(scan_id, "body", body);
    graph.add_output(present_state);
    graph.add_output(scan_out);

    let mut session = InferenceSession::from_parts(
        graph,
        std::sync::Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        EpContextDumpConfig::default(),
        ModelMetadata::default(),
        SessionExecutionConfig {
            preparation: PreparationOptions::default(),
            load_limits: nxrt_loader::OnnxLoadLimits::default(),
            runtime_policy: SessionRuntimePolicy::default(),
            sibling_storage: None,
            providers: ExecutionProviderOrder::new(std::sync::Arc::new(ep)),
            try_host_root: false,
            fallback_provider: None,
            execution_resources: None,
            shared_weights: None,
            placement_plan: None,
        },
    )
    .unwrap();

    assert!(
        session.enable_decode_inline().unwrap(),
        "single-trip recurrent Scan must yield a decode-inline sibling"
    );

    // Persistent device bindings: past_state + x as inputs, present_state +
    // scan_out as outputs (every graph output MUST be persistently bound for
    // capture). Decode extent 1, so x is [1, W].
    let mut past = session
        .allocate_device_binding(
            "past_state",
            None::<String>,
            DataType::Float32,
            vec![W],
            vec![W],
        )
        .unwrap();
    let mut x_bind = session
        .allocate_device_binding(
            "x",
            None::<String>,
            DataType::Float32,
            vec![1, W],
            vec![1, W],
        )
        .unwrap();
    let present_bind = session
        .allocate_device_output_binding("present_state", DataType::Float32, vec![W], vec![W])
        .unwrap();
    let scan_bind = session
        .allocate_device_output_binding("scan_out", DataType::Float32, vec![1, W], vec![1, W])
        .unwrap();
    let write_f32 = |b: &mut DeviceIoBinding, v: &[f32]| {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        b.write_bytes(0, &bytes).unwrap();
    };
    let read_f32 = |b: &mut DeviceIoBinding| -> Vec<f32> {
        b.read_bytes()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    write_f32(&mut past, &[1.0, 2.0, 3.0]);
    write_f32(&mut x_bind, &[0.5, 1.5, 2.5]);
    let mut bindings = vec![past, x_bind, present_bind, scan_bind];

    // Eager warmup (also warms the shape-keyed kernels capture requires).
    session
        .bound_program(crate::ProgramTarget::DecodeInline)
        .unwrap()
        .run(crate::RegionInputs::Tensors(&[]), &mut bindings)
        .unwrap();
    let eager_present = read_f32(&mut bindings[2]);
    let eager_scan = read_f32(&mut bindings[3]);
    // present = past + x ; scan_out = present * x.
    assert_eq!(eager_present, vec![1.5, 3.5, 5.5]);
    assert_eq!(eager_scan, vec![0.75, 5.25, 13.75]);

    // Capture pass: the inlined body (Add + Mul) must fold into >= 1 captured
    // device-graph segment (Harry #2: segment growth over the body) while
    // staying byte-exact with the eager reference (Harry #3: the inlined
    // interior shapes were warm-seeded so capture engages).
    match session
        .bound_program(crate::ProgramTarget::DecodeInline)
        .unwrap()
        .try_capture(&[], &mut bindings)
        .unwrap()
    {
        DeviceGraphCaptureResult::Captured(outputs) => {
            assert!(
                outputs.iter().all(Option::is_none),
                "device-bound outputs must not materialize to host"
            );
        }
        DeviceGraphCaptureResult::NotCapturable(report) => {
            panic!("decode-inline body did not fold into a captured graph: {report}");
        }
    }
    assert!(
        session
            .bound_program(crate::ProgramTarget::DecodeInline)
            .unwrap()
            .captured_segment_count()
            >= 1,
        "the inlined body must fold into at least one captured segment (engagement proof)"
    );
    assert_eq!(
        read_f32(&mut bindings[2]),
        eager_present,
        "captured present-state must be byte-exact"
    );
    assert_eq!(
        read_f32(&mut bindings[3]),
        eager_scan,
        "captured scan-out must be byte-exact"
    );

    // Replay stays byte-exact for the same inputs.
    assert_eq!(
        session
            .bound_program(crate::ProgramTarget::DecodeInline)
            .unwrap()
            .replay(&mut bindings)
            .unwrap(),
        DeviceGraphReplayResult::Replayed
    );
    assert_eq!(read_f32(&mut bindings[2]), eager_present);
    assert_eq!(read_f32(&mut bindings[3]), eager_scan);

    // Shared-EP invalidation drops the sibling graph cleanly.
    assert!(
        session
            .reset_program_graph(crate::ProgramTarget::DecodeInline)
            .unwrap()
    );
    assert_eq!(
        session
            .bound_program(crate::ProgramTarget::DecodeInline)
            .unwrap()
            .captured_segment_count(),
        0,
        "reset must clear the sibling's captured schedule"
    );
}

#[cfg(feature = "cuda")]
fn write_bound_i64(binding: &mut DeviceIoBinding, values: &[i64]) {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    binding.write_bytes(0, &bytes).unwrap();
}

#[cfg(feature = "cuda")]
fn read_bound_i64_vec(binding: &mut DeviceIoBinding) -> Vec<i64> {
    binding
        .read_bytes()
        .unwrap()
        .chunks_exact(8)
        .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

#[cfg(feature = "cuda")]
fn input_write(binding: &mut DeviceIoBinding, value: i64) {
    binding.write_bytes(0, &value.to_le_bytes()).unwrap();
}

#[cfg(feature = "cuda")]
fn read_bound_f32(binding: &mut DeviceIoBinding) -> f32 {
    let bytes = binding.read_bytes().unwrap();
    f32::from_le_bytes(bytes.try_into().unwrap())
}
