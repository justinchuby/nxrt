use super::*;

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn apple_nbits_prefill_and_decode_share_one_dense_expansion() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(33)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(3)],
    );
    let mut init = |name: &str, dtype, dims: Vec<usize>, bytes| {
        let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(nxrt_ir::TensorData::from_raw(dtype, dims, bytes).into()),
        );
        value
    };
    let b = init("b", DataType::Uint8, vec![3, 3, 8], vec![0x98; 72]);
    let scales = init(
        "scales",
        DataType::Float32,
        vec![3, 3],
        [0.125f32.to_le_bytes(); 9].concat(),
    );
    let groups = init(
        "groups",
        DataType::Int32,
        vec![33],
        (0..33i32).flat_map(|i| (i / 16).to_le_bytes()).collect(),
    );
    let mut node = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(a), Some(b), Some(scales), None, Some(groups)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in [("K", 33), ("N", 3), ("bits", 4), ("block_size", 16)] {
        node.attributes
            .insert(name.into(), nxrt_ir::Attribute::Int(value));
    }
    graph.add_input(a);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(memory, Default::default())
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::session_build::build(
        graph.clone(),
        Arc::new(WeightStore::new()),
        cpu.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    for rows in [3usize, 1, 5, 3] {
        let shape = vec![rows, 33];
        let mut expected_shape = shape[..shape.len() - 1].to_vec();
        expected_shape.push(3);
        let input = Tensor::from_raw(
            DataType::Float32,
            shape,
            &vec![0.25f32.to_le_bytes(); rows * 33].concat(),
        )
        .unwrap();
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, expected_shape);
        // Nibbles 8,9 with implicit zero 8 give sixteen ones over K=33.
        assert_eq!(
            output[0].as_bytes(),
            &vec![0.5f32.to_le_bytes(); rows * 3].concat()
        );
        assert_eq!(
            books.used(Tier::Host),
            396 + manager.process_used(Tier::Host),
            "prefill and decode must share one 33*3 f32 expansion"
        );
    }
    assert!(
        executor.cache.stats().entries >= 3,
        "distinct prefill/decode rows must build separate kernels"
    );
    let mut peer = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![1, 33],
        &[0.25f32.to_le_bytes(); 33].concat(),
    )
    .unwrap();
    assert_eq!(
        peer.run(&[("a", &input)]).unwrap()[0].as_bytes(),
        &[0.5f32.to_le_bytes(); 3].concat()
    );
    assert_eq!(
        books.used(Tier::Host),
        792 + manager.process_used(Tier::Host),
        "sessions must own distinct expansions"
    );
    drop(executor);
    assert_eq!(
        books.used(Tier::Host),
        396 + manager.process_used(Tier::Host)
    );
    drop(peer);
    assert_eq!(books.used(Tier::Host), manager.process_used(Tier::Host));
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn streamed_projection_deferred_prepare_and_run_use_the_declared_step_workspace() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        memory,
        nxrt_ep_cpu::CpuWeightCacheLimits {
            dense_bytes: 0,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::session_build::build(
        streamed_workspace_graph(),
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        nxrt_ep_api::WorkspacePlanning::Metadata
    );
    assert!(
        executor
            .workspace_node_locations()
            .iter()
            .any(|location| location.contains("BlockQuantizedMatMul"))
    );
    for rows in [1, 3, 1, 3] {
        let input = Tensor::from_raw(
            DataType::Float32,
            vec![rows, 35],
            &[0.25f32.to_le_bytes(); 35].repeat(rows).concat(),
        )
        .unwrap();
        let report = executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap();
        assert!(
            report.require_complete().is_err(),
            "packed strides require live refinement"
        );
        let output = executor.run(&[("a", &input)]).unwrap();
        assert_eq!(output[0].shape, [rows, 13]);
        assert_eq!(
            output[0].as_bytes(),
            &[8.75f32.to_le_bytes(); 13].repeat(rows).concat()
        );
        assert_eq!(
            books.used(Tier::Host),
            manager.process_used(Tier::Host),
            "zero retention must fund only physical workspace backing"
        );
        assert!(
            manager.process_used(Tier::Host) > 0,
            "live refinement must admit real workspace"
        );
    }
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn streamed_moe_deferred_prepare_and_live_admission_reuse_workspace_across_shapes() {
    use nxrt_ir::{Attribute, TensorData};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let rows = graph.create_symbol(None);
    let a = graph.create_named_value(
        "a",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(32)],
    );
    let router = graph.create_named_value(
        "router",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(4)],
    );
    let y = graph.create_named_value(
        "y",
        DataType::Float32,
        vec![Dim::Symbolic(rows), Dim::Static(32)],
    );
    let mut weight = |name: &str| {
        let id = graph.create_named_value(name, DataType::Uint8, static_shape([4, 32, 1, 17]));
        let mut bytes = vec![0x22; 4 * 32 * 17];
        for block in bytes.chunks_exact_mut(17) {
            block[0] = 127;
        }
        graph.set_initializer(
            id,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Uint8, vec![4, 32, 1, 17], bytes).into(),
            ),
        );
        id
    };
    let fc1 = weight("fc1");
    let fc2 = weight("fc2");
    let mut node = Node::new(
        NodeId(0),
        "BlockQuantizedMoE",
        vec![Some(a), Some(router), Some(fc1), None, Some(fc2)],
        vec![y],
    );
    node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
    for (name, value) in [
        ("fc1_format", Attribute::String(b"mxfp4".to_vec())),
        ("fc2_format", Attribute::String(b"mxfp4".to_vec())),
        ("block_layout_version", Attribute::Int(1)),
        ("activation_type", Attribute::String(b"identity".to_vec())),
        ("k", Attribute::Int(2)),
        ("normalize_routing_weights", Attribute::Int(1)),
    ] {
        node.attributes.insert(name.into(), value);
    }
    graph.add_input(a);
    graph.add_input(router);
    graph.add_output(y);
    graph.insert_node(node);
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let memory =
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        memory,
        nxrt_ep_cpu::CpuWeightCacheLimits {
            dense_bytes: 0,
            expert_bytes: 0,
        },
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        nxrt_ep_api::WorkspacePlanning::Metadata
    );
    assert!(
        executor
            .workspace_node_locations()
            .iter()
            .any(|location| location.contains("BlockQuantizedMoE"))
    );
    for rows in [1, 3, 1, 3] {
        let input = Tensor::from_f32(&[rows, 32], &vec![0.25; rows * 32]).unwrap();
        // Both chosen experts receive every row. Equal top-two logits make the
        // normalized route weights exactly 0.5, preserving an exact oracle.
        let router = Tensor::from_f32(&[rows, 4], &[4., 4., -4., -5.].repeat(rows)).unwrap();
        let inputs = [("a", &input), ("router", &router)];
        let before_prepare = books.used(Tier::Host);
        let report = executor
            .prepare_with_device_bindings(&inputs, &mut [])
            .unwrap();
        assert!(matches!(
            report,
            crate::WorkspacePreparationReport::Deferred { .. }
        ));
        assert_eq!(
            books.used(Tier::Host),
            before_prepare,
            "metadata-only preparation must not charge guessed packed storage"
        );
        let mut funded = None;
        let mut owner = None;
        for _ in 0..8 {
            let output = executor.run(&inputs).unwrap();
            assert_eq!(output[0].shape, [rows, 32]);
            assert_eq!(
                output[0].as_bytes(),
                &[256.0f32.to_le_bytes(); 32].repeat(rows).concat()
            );
            let used = books.used(Tier::Host);
            assert!(used > 0, "live execution must admit its complete workspace");
            assert_eq!(used, *funded.get_or_insert(used));
            let allocations = manager.snapshot().unwrap().allocations;
            assert_eq!(allocations.len(), 1);
            assert_eq!(
                allocations[0].identity,
                *owner.get_or_insert(allocations[0].identity)
            );
            assert_eq!(
                books.used(Tier::Host),
                manager.process_used(Tier::Host),
                "zero retention funds only workspace backing"
            );
        }
    }
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn symbolic_capability_decline_cannot_become_a_no_workspace_promise() {
    let ep = Arc::new(WorkspaceDeclarationEp {
        capability_queries: AtomicUsize::new(0),
        cpu: zero_retention_cpu(),
        declares_none: false,
    });
    let mut executor = crate::session_build::build(
        streamed_workspace_graph(),
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.plan[0].workspace_planning,
        nxrt_ep_api::WorkspacePlanning::Metadata
    );
    let queries = ep.capability_queries.load(Ordering::Relaxed);
    assert!(
        queries > 0,
        "positive control: construction must query the EP"
    );
    assert!(!executor.workspace_node_locations().is_empty());
    let (positive, positive_allocations) = count_host_allocations(|| Box::new([1u8; 64]));
    std::hint::black_box(positive);
    assert!(
        positive_allocations > 0,
        "allocation probe must observe its positive control"
    );
    let (_, allocations) = count_host_allocations(|| {
        for _ in 0..4096 {
            std::hint::black_box(executor.workspace_node_locations());
        }
    });
    assert_eq!(
        allocations, 0,
        "decode's location gate must borrow the existing plan without allocation"
    );
    assert_eq!(
        ep.capability_queries.load(Ordering::Relaxed),
        queries,
        "location reads must not repeat capability work"
    );
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![3, 35],
        &[0.25f32.to_le_bytes(); 105].concat(),
    )
    .unwrap();
    let report = executor
        .prepare_with_device_bindings(&[("a", &input)], &mut [])
        .unwrap();
    assert!(
        report.require_complete().is_err(),
        "a metadata declaration may defer live demand, never promise zero workspace"
    );
    assert_eq!(
        executor.run(&[("a", &input)]).unwrap()[0].to_vec_f32(),
        vec![8.75; 39]
    );
}

#[test]
fn a_false_no_workspace_declaration_is_rejected_before_late_allocation() {
    let ep = Arc::new(WorkspaceDeclarationEp {
        capability_queries: AtomicUsize::new(0),
        cpu: zero_retention_cpu(),
        declares_none: true,
    });
    let mut executor = crate::session_build::build(
        streamed_workspace_graph(),
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_raw(
        DataType::Float32,
        vec![3, 35],
        &[0.25f32.to_le_bytes(); 105].concat(),
    )
    .unwrap();
    assert_eq!(
        executor
            .prepare_with_device_bindings(&[("a", &input)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap()
            .step()
            .capacity
            .minimum(),
        0
    );
    let error = executor.run(&[("a", &input)]).unwrap_err().to_string();
    assert!(
        error.contains("declared no executor workspace")
            && error.contains("declare Metadata workspace planning"),
        "{error}"
    );
    assert!(executor.workspaces.active_mut().step.is_none());
}
