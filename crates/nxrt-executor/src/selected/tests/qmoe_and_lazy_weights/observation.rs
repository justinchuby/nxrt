#[cfg(feature = "gpu-tests")]
use super::*;

#[cfg(feature = "gpu-tests")]
#[test]
fn unique_28_bfloat16_executes_in_strict_cuda_session() {
    use nxrt_ep_cuda::{
        CudaExecutionProvider, reset_unique_execution_stats, unique_execution_stats,
    };

    // Pinned ONNX 622adf94d4e720142950aa8178f7357d52e63db0:
    // test_unique_bfloat16_sorted_without_axis, with concrete fixture output
    // extents because the standalone executor preallocates leaf outputs.
    let mut graph = Graph::new();
    graph.set_opset_import("", 28);
    let input_id = graph.create_named_value("x", DataType::BFloat16, static_shape([6]));
    graph.add_input(input_id);
    let outputs = [
        ("y", DataType::BFloat16, 4),
        ("indices", DataType::Int64, 4),
        ("inverse_indices", DataType::Int64, 6),
        ("counts", DataType::Int64, 4),
    ]
    .map(|(name, dtype, len)| graph.create_named_value(name, dtype, static_shape([len])));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unique",
        vec![Some(input_id)],
        outputs.to_vec(),
    ));
    for output in outputs {
        graph.add_output(output);
    }

    let mut cuda = CudaExecutionProvider::new(0).expect("CUDA device 0");
    cuda.initialize(&nxrt_ep_api::EpConfig::default())
        .expect("initialize CUDA");
    let mut executor = crate::session_build::build_with_cuda_requirement(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(cuda),
        true,
        None,
        &Default::default(),
    )
    .expect("strict CUDA must place Unique-28 without CPU fallback");
    let bytes =
        |values: &[u16]| -> Vec<u8> { values.iter().flat_map(|bits| bits.to_le_bytes()).collect() };
    let x = Tensor::from_raw(
        DataType::BFloat16,
        vec![6],
        &bytes(&[0x4000, 0x3f80, 0x3f80, 0x4040, 0x4080, 0x4040]),
    )
    .unwrap();
    reset_unique_execution_stats();
    let y = executor.run(&[("x", &x)]).expect("native CUDA Unique-28");
    assert_eq!(y.len(), 4);
    assert_eq!(y[0].dtype, DataType::BFloat16);
    assert_eq!(y[0].shape, [4]);
    assert_eq!(y[0].as_bytes(), bytes(&[0x3f80, 0x4000, 0x4040, 0x4080]));
    for (output, expected) in y[1..].iter().zip([
        &[1, 0, 3, 4][..],
        &[1, 0, 0, 2, 3, 2][..],
        &[2, 1, 2, 1][..],
    ]) {
        assert_eq!(output.dtype, DataType::Int64);
        assert_eq!(output.shape, [expected.len()]);
        assert_eq!(output.to_vec_i64(), expected);
    }
    let stats = unique_execution_stats();
    assert_eq!(stats.metadata_launches, 1);
    assert_eq!(stats.materialize_launches, 1);
    assert_eq!(stats.d2h_bytes, 8);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn sealed_bqmoe_executes_through_production_session_path() {
    use nxrt_ep_cpu::kernels::block_quantized_moe::BLOCK_QUANT_MOE_DENSE_EXPANSIONS;
    use nxrt_ep_cuda::CudaExecutionProvider;

    let input_values = (0..32)
        .map(|index| (index as f32 - 15.5) / 16.0)
        .collect::<Vec<_>>();
    let input = Tensor::from_f32(&[1, 32], &input_values).unwrap();
    let router = Tensor::from_f32(&[1, 2], &[3.0, 1.0]).unwrap();

    let mut cpu = crate::session_build::build(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        Arc::new(CpuExecutionProvider::new().unwrap()),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let expected = cpu.run(&[("x", &input), ("router", &router)]).unwrap()[0].to_vec_f32();

    let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
    let runtime = Arc::clone(cuda.runtime());
    let dense_before = BLOCK_QUANT_MOE_DENSE_EXPANSIONS.load(Ordering::Relaxed);
    let mut executor = crate::session_build::build(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        Arc::clone(&cuda) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let first = executor.run(&[("x", &input), ("router", &router)]).unwrap()[0].to_vec_f32();
    let transfers = runtime.transfer_counts();
    let allocations = runtime.allocation_counts();
    let second = executor.run(&[("x", &input), ("router", &router)]).unwrap()[0].to_vec_f32();
    let after_transfers = runtime.transfer_counts();
    assert_eq!(
        after_transfers.host_to_device - transfers.host_to_device,
        2,
        "only the two host boundary inputs may upload"
    );
    assert_eq!(
        after_transfers.async_host_to_device, transfers.async_host_to_device,
        "sealed weights must not enter the paging transfer path"
    );
    assert_eq!(runtime.allocation_counts(), allocations);
    assert_eq!(
        BLOCK_QUANT_MOE_DENSE_EXPANSIONS.load(Ordering::Relaxed),
        dense_before,
        "CUDA production execution must not enter the CPU dense oracle"
    );
    for (index, ((actual, repeat), expected)) in
        first.iter().zip(&second).zip(&expected).enumerate()
    {
        let tolerance = 3e-3f32.max(expected.abs() * 3e-3);
        assert!(
            (actual - expected).abs() <= tolerance && actual == repeat,
            "output {index}: actual={actual} repeat={repeat} expected={expected}"
        );
    }

    let mut bindings = vec![
        executor
            .allocate_device_binding(
                "x".into(),
                None,
                DataType::Float32,
                vec![1, 32],
                vec![1, 32],
            )
            .unwrap(),
        executor
            .allocate_device_binding(
                "router".into(),
                None,
                DataType::Float32,
                vec![1, 2],
                vec![1, 2],
            )
            .unwrap(),
        executor
            .allocate_device_output_binding(
                "output".into(),
                DataType::Float32,
                vec![1, 32],
                vec![1, 32],
            )
            .unwrap(),
    ];
    let input_bytes = input_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let router_bytes = [3.0f32, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    bindings[0].write_bytes(0, &input_bytes).unwrap();
    bindings[1].write_bytes(0, &router_bytes).unwrap();
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    bindings[2].read_bytes_range(0, 4).unwrap();
    let (_, positive_allocations) = count_host_allocations(|| {
        let layout = Layout::from_size_align(64, 64).unwrap();
        unsafe {
            let ptr = std::alloc::alloc(layout);
            assert!(!ptr.is_null(), "positive-control allocation");
            std::hint::black_box(ptr);
            std::alloc::dealloc(ptr, layout);
        }
    });
    assert_eq!(
        positive_allocations, 1,
        "host-allocation falsifier must observe the one intentional allocation"
    );
    assert_eq!(
        HOST_ALLOCATION_SIZES.with(Cell::get)[0],
        64,
        "host-allocation falsifier must report the intentional 64-byte layout"
    );
    eprintln!(
        "validation-allocation positive-control allocations={positive_allocations} sizes={:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    let lock_before = runtime.graph_lifecycle_lock_acquisition_count();
    runtime.test_acquire_graph_lifecycle_lock().unwrap();
    assert!(
        runtime.graph_lifecycle_lock_acquisition_count() > lock_before,
        "graph-lock falsifier"
    );
    let route_lock_before = cuda.route_state_lock_acquisition_count();
    cuda.test_acquire_route_state_lock();
    assert_eq!(
        cuda.route_state_lock_acquisition_count(),
        route_lock_before + 1,
        "route-state lock falsifier must observe the intentional acquisition"
    );
    let alloc_before = runtime.allocation_counts();
    let transfer_before = runtime.transfer_counts();
    let sync_before = runtime.forced_synchronization_count();
    let control_ptr = runtime.alloc_raw(4).unwrap();
    assert!(
        runtime.allocation_counts().allocations > alloc_before.allocations,
        "CUDA allocation falsifier"
    );
    // SAFETY: `control_ptr` is a live four-byte allocation.
    unsafe {
        runtime.htod(&17u32.to_ne_bytes(), control_ptr).unwrap();
    }
    assert!(
        runtime.transfer_counts().host_to_device > transfer_before.host_to_device,
        "H2D transfer falsifier"
    );
    let mut control_value = [0u8; 4];
    // SAFETY: both source and destination cover four bytes.
    unsafe {
        runtime.dtoh(&mut control_value, control_ptr).unwrap();
    }
    assert_eq!(u32::from_ne_bytes(control_value), 17);
    assert!(
        runtime.forced_synchronization_count() > sync_before,
        "forced synchronization falsifier"
    );
    // SAFETY: `control_ptr` is still owned by this runtime and is freed once.
    unsafe {
        runtime.free_raw(control_ptr).unwrap();
    }
    runtime.test_drain_raw_pool();
    assert!(
        runtime.allocation_counts().frees > alloc_before.frees,
        "CUDA free falsifier"
    );

    let preparation_before = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
    let mut preparation_control = crate::session_build::build(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        Arc::new(CudaExecutionProvider::new_default().unwrap()),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    preparation_control
        .run(&[("x", &input), ("router", &router)])
        .unwrap();
    let preparation_after = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
    assert!(
        preparation_after.format_parse_calls > preparation_before.format_parse_calls,
        "format-parse falsifier"
    );
    assert!(
        preparation_after.workspace_layout_builds > preparation_before.workspace_layout_builds,
        "workspace-layout falsifier"
    );
    drop(preparation_control);

    let route_locks = cuda.route_state_lock_acquisition_count();
    let route_boundary_calls = cuda.route_request_boundary_call_count();
    let route_diag = (
        cuda.route_residency_diagnostics().boundaries(),
        cuda.route_residency_diagnostics().applied(),
        cuda.route_residency_diagnostics().rejected(),
        cuda.route_residency_diagnostics().empty(),
    );
    const MEASURED_REQUESTS: u64 = 8;
    let mut host_allocations = 0;
    let mut output_prefix = [0u8; 4];
    for _ in 0..MEASURED_REQUESTS {
        let allocations = runtime.allocation_counts();
        let transfers = runtime.transfer_counts();
        let synchronizations = runtime.forced_synchronization_count();
        let preparation = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
        let locks = runtime.graph_lifecycle_lock_acquisition_count();
        let validation_registry_locks = runtime.validation_registry_lock_acquisition_count();
        let submissions = runtime.validation_submission_count();
        let (_, request_allocations) = count_host_allocations(|| {
            executor
                .run_with_device_bindings(&[], &mut bindings)
                .unwrap();
        });
        host_allocations += request_allocations;
        assert_eq!(runtime.allocation_counts(), allocations);
        assert_eq!(runtime.transfer_counts(), transfers);
        assert_eq!(runtime.forced_synchronization_count(), synchronizations);
        assert_eq!(
            nxrt_ep_cuda::block_quantized_moe_preparation_counts(),
            preparation
        );
        assert_eq!(runtime.graph_lifecycle_lock_acquisition_count(), locks);
        assert_eq!(
            runtime.validation_registry_lock_acquisition_count(),
            validation_registry_locks
        );
        assert_eq!(runtime.validation_submission_count() - submissions, 1);
        bindings[2].read_bytes_into(&mut output_prefix).unwrap();
    }
    assert_eq!(
        host_allocations,
        0,
        "warmed production Executor allocations: {:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    assert_eq!(
        cuda.route_state_lock_acquisition_count(),
        route_locks,
        "default-off warmed requests must acquire zero route-state locks"
    );
    assert_eq!(
        cuda.route_request_boundary_call_count(),
        route_boundary_calls,
        "default-off warmed requests must not enter the route boundary"
    );
    assert_eq!(
        (
            cuda.route_residency_diagnostics().boundaries(),
            cuda.route_residency_diagnostics().applied(),
            cuda.route_residency_diagnostics().rejected(),
            cuda.route_residency_diagnostics().empty(),
        ),
        route_diag,
        "default-off warmed requests must perform no producer or telemetry work"
    );
    eprintln!(
        "route-default-off warmed-production requests={MEASURED_REQUESTS} \
         allocations={host_allocations} route_locks=0 boundary_calls=0"
    );

    assert!(matches!(
        executor
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    let allocations = runtime.allocation_counts();
    let transfers = runtime.transfer_counts();
    let synchronizations = runtime.forced_synchronization_count();
    let preparation = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
    let locks = runtime.graph_lifecycle_lock_acquisition_count();
    let validation_registry_locks = runtime.validation_registry_lock_acquisition_count();
    let submissions = runtime.validation_submission_count();
    let route_locks = cuda.route_state_lock_acquisition_count();
    let route_boundary_calls = cuda.route_request_boundary_call_count();
    let (replayed, host_allocations) =
        count_host_allocations(|| executor.replay_device_graph(&mut bindings));
    assert_eq!(replayed.unwrap(), DeviceGraphReplayResult::Replayed);
    assert_eq!(
        host_allocations,
        0,
        "production graph replay allocations: {:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    assert_eq!(runtime.allocation_counts(), allocations);
    assert_eq!(runtime.transfer_counts(), transfers);
    assert_eq!(runtime.forced_synchronization_count(), synchronizations);
    assert_eq!(
        nxrt_ep_cuda::block_quantized_moe_preparation_counts(),
        preparation
    );
    assert_eq!(
        runtime.graph_lifecycle_lock_acquisition_count(),
        locks,
        "first captured launch lifecycle locks"
    );
    assert_eq!(
        runtime.validation_registry_lock_acquisition_count(),
        validation_registry_locks,
        "first captured launch validation-registry locks"
    );
    assert_eq!(
        runtime.validation_submission_count() - submissions,
        1,
        "first captured launch measurement must execute exactly one real submission"
    );
    assert_eq!(cuda.route_state_lock_acquisition_count(), route_locks);
    assert_eq!(
        cuda.route_request_boundary_call_count(),
        route_boundary_calls
    );
    eprintln!(
        "validation-allocation first-captured-launch allocations={host_allocations} submissions=1"
    );
    bindings[2].read_bytes_range(0, 4).unwrap();

    let route_locks = cuda.route_state_lock_acquisition_count();
    let route_boundary_calls = cuda.route_request_boundary_call_count();
    let mut host_allocations = 0;
    for _ in 0..MEASURED_REQUESTS {
        let allocations = runtime.allocation_counts();
        let transfers = runtime.transfer_counts();
        let synchronizations = runtime.forced_synchronization_count();
        let preparation = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
        let locks = runtime.graph_lifecycle_lock_acquisition_count();
        let validation_registry_locks = runtime.validation_registry_lock_acquisition_count();
        let submissions = runtime.validation_submission_count();
        let (_, replay_allocations) = count_host_allocations(|| {
            assert_eq!(
                executor.replay_device_graph(&mut bindings).unwrap(),
                DeviceGraphReplayResult::Replayed
            );
        });
        host_allocations += replay_allocations;
        assert_eq!(runtime.allocation_counts(), allocations);
        assert_eq!(runtime.transfer_counts(), transfers);
        assert_eq!(runtime.forced_synchronization_count(), synchronizations);
        assert_eq!(
            nxrt_ep_cuda::block_quantized_moe_preparation_counts(),
            preparation
        );
        assert_eq!(runtime.graph_lifecycle_lock_acquisition_count(), locks);
        assert_eq!(
            runtime.validation_registry_lock_acquisition_count(),
            validation_registry_locks
        );
        assert_eq!(runtime.validation_submission_count() - submissions, 1);
        bindings[2].read_bytes_into(&mut output_prefix).unwrap();
    }
    assert_eq!(
        host_allocations,
        0,
        "production graph replay allocations: {:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    assert_eq!(
        cuda.route_state_lock_acquisition_count(),
        route_locks,
        "default-off graph replay must acquire zero route-state locks"
    );
    assert_eq!(
        cuda.route_request_boundary_call_count(),
        route_boundary_calls,
        "default-off graph replay must not enter the route boundary"
    );
    eprintln!(
        "route-default-off replay requests={MEASURED_REQUESTS} allocations={host_allocations} \
         route_locks=0 boundary_calls=0"
    );
}
