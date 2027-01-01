use super::*;

#[test]
fn bound_workspace_session_retries_failures_and_reuses_final_root_capacity() {
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: MemoryLedger::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 4096, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(19))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: true,
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_output(output);
    let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![output]);
    node.attributes
        .insert("bound_workspace".into(), Attribute::Int(1));
    graph.insert_node(node);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for (failure, expected) in [
        (7, "bound workspace planning failure"),
        (8, "workspace admission failure"),
    ] {
        ep.failure.store(failure, Ordering::SeqCst);
        let message = executor.run(&[]).unwrap_err().to_string();
        assert!(message.contains(expected), "{message}");
    }
    assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    let callbacks = books.callbacks();
    ep.failure.store(7, Ordering::SeqCst);
    for _ in 0..8 {
        assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    }
    assert_eq!(
        ep.failure.load(Ordering::SeqCst),
        7,
        "warm Ready must skip the bound hook"
    );
    assert_eq!(books.callbacks(), callbacks);
    drop(executor);
    pool.trim_idle(4096).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn deferred_workspace_strict_prepare_keeps_partial_collection_without_poisoning_eager_execution() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: true,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "OutputWorkspaceProbe",
        vec![],
        vec![output],
    ));
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let error = executor
        .prepare_with_device_bindings(&[], &mut [])
        .unwrap()
        .require_complete()
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("node #0") && error.contains("live tensor bindings"),
        "{error}"
    );
    assert_deferred_collection(&executor);
    assert!(executor.workspaces.active_mut().step.is_none());
    assert!(executor.workspaces.active_mut().persistent.is_none());
    for _ in 0..3 {
        assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    }
    assert_eq!(ep.plans.lock().unwrap().len(), 3);
    assert_deferred_collection(&executor);
}

#[test]
fn output_workspace_metadata_tracks_physical_bindings_and_memo() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: false,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    let cache = graph.create_named_value("cache", DataType::Float32, static_shape([1, 1, 2, 4]));
    graph.add_input(input);
    graph.add_output(y);
    graph.add_output(cache);
    graph.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(input)],
        vec![y, cache],
    ));
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor.graph.node(NodeId(0)).outputs(),
        vec![Some(y), Some(cache)]
    );
    let input = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
    for capacity in [4, 8, 4] {
        let mut bindings = vec![
            executor
                .allocate_device_output_binding(
                    "cache".into(),
                    DataType::Float32,
                    vec![1, 1, capacity, 4],
                    vec![1, 1, 2, 4],
                )
                .unwrap(),
        ];
        let requirement = executor
            .prepare_with_device_bindings(&[("input", &input)], &mut bindings)
            .unwrap()
            .require_complete()
            .unwrap();
        assert_eq!(
            requirement.step().capacity.minimum(),
            8 + capacity as u64 * 32
        );
        let plans = ep.plans.lock().unwrap().len();
        assert_eq!(
            executor
                .prepare_with_device_bindings(&[("input", &input)], &mut bindings)
                .unwrap()
                .require_complete()
                .unwrap()
                .step()
                .capacity
                .minimum(),
            requirement.step().capacity.minimum()
        );
        assert_eq!(
            ep.plans.lock().unwrap().len(),
            plans,
            "unchanged output facts must hit the preparation memo"
        );
        executor
            .run_with_device_bindings(&[("input", &input)], &mut bindings)
            .unwrap();
        assert!(
            bindings[0]
                .read_bytes()
                .unwrap()
                .iter()
                .all(|byte| *byte == 0x5A)
        );
        let expected = vec![
            OutputMetadata::tensor(DataType::Float32, &[1]).into_owned(),
            OutputMetadata::tensor(DataType::Float32, &[1, 1, capacity, 4]).into_owned(),
        ];
        assert_eq!(ep.plans.lock().unwrap().last(), Some(&expected));
    }
}

#[test]
fn output_workspace_metadata_matches_lowered_trailing_outputs() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: false,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([3]));
    graph.add_output(y);
    let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![y]);
    node.set_outputs(vec![Some(y), None, None]);
    graph.insert_node(node);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor
            .prepare_with_device_bindings(&[], &mut [])
            .unwrap()
            .require_complete()
            .unwrap()
            .step()
            .capacity
            .minimum(),
        24
    );
    assert_eq!(executor.run(&[]).unwrap()[0].as_bytes(), &[0x5A; 12]);
    assert_eq!(
        ep.plans.lock().unwrap().last().unwrap().as_slice(),
        &[OutputMetadata::tensor(DataType::Float32, &[3])]
    );
}

#[test]
fn output_workspace_metadata_reaches_nested_control_flow_preparation() {
    let ep = Arc::new(OutputWorkspaceProbeEp {
        failure: Default::default(),
        deferred: false,
        cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
        plans: Default::default(),
    });
    let mut child = Graph::new();
    let value = child.create_named_value("child_output", DataType::Float32, static_shape([3]));
    child.add_output(value);
    let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![value]);
    node.set_outputs(vec![Some(value), None]);
    child.insert_node(node);
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
    graph.add_input(condition);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    graph
        .set_subgraph(NodeId(0), "then_branch", child.clone());
    graph
        .set_subgraph(NodeId(0), "else_branch", child);
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for condition in [0, 1] {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[condition]).unwrap();
        assert_eq!(
            executor
                .prepare_with_device_bindings(&[("condition", &condition)], &mut [])
                .unwrap()
                .require_complete()
                .unwrap()
                .step()
                .capacity
                .minimum(),
            24
        );
        assert_eq!(
            executor.run(&[("condition", &condition)]).unwrap()[0].as_bytes(),
            &[0x5A; 12]
        );
    }
    assert!(
        ep.plans
            .lock()
            .unwrap()
            .iter()
            .all(|facts| facts == &[OutputMetadata::tensor(DataType::Float32, &[3])])
    );
}

#[test]
fn workspace_capture_pins_use_existing_lane_without_issuer_callbacks() {
    let (mut executor, _ep, books, _manager) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    executor
        .prepare_with_device_bindings(&[("input", &input)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let callbacks = books.callbacks();
    let first = executor.workspace_capture_resources().unwrap();
    assert_eq!(first.len(), 1);
    let prepared = executor.workspaces.active_mut().step.as_ref().unwrap();
    assert!(
        first[0]
            .workspace_span()
            .unwrap()
            .covers(prepared.buffer.as_ptr() as usize, prepared.bytes)
    );
    let installed = first.clone();
    let provisional = executor.workspace_capture_resources().unwrap();
    let prepared = executor.workspaces.active_mut().step.as_ref().unwrap();
    assert_eq!(
        prepared.buffer.bound_owner().unwrap().outstanding_views(),
        2
    );
    drop(first);
    drop(provisional);
    assert_eq!(
        prepared.buffer.bound_owner().unwrap().outstanding_views(),
        1
    );
    drop(installed);
    assert_eq!(
        prepared.buffer.bound_owner().unwrap().outstanding_views(),
        0
    );
    assert_eq!(books.callbacks(), callbacks);
    assert_eq!(books.used(Tier::Host), 64);
    drop(executor);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn workspace_capture_default_cannot_silently_discard_real_pins() {
    let (mut executor, ep, _books, _manager) = completed_workspace_fixture(true);
    executor
        .prepare_with_device_bindings(&[("input", &completed_workspace_input(2))], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let resources = executor.workspace_capture_resources().unwrap();
    let error = ep
        .begin_owned_device_graph_capture(
            executor.graph_owner,
            DeviceGraphSlot::Primary,
            None,
            &[],
            resources,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("implement exact owner and generation checks"),
        "{error}"
    );
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .step
            .as_ref()
            .unwrap()
            .buffer
            .bound_owner()
            .unwrap()
            .outstanding_views(),
        0
    );
}

#[test]
fn workspace_capture_cannot_claim_a_loaned_parent_owner() {
    let (mut executor, _ep, _books, _manager) = completed_workspace_fixture(true);
    executor.parent_workspace_policy = Some(ParentWorkspacePolicy {
        replacement: WorkspaceReplacement::Allowed,
        floors: Default::default(),
    });
    let error = executor.workspace_capture_resources().err().unwrap();
    assert!(error.to_string().contains("parent executor"));
    executor.parent_workspace_policy = None;
}

#[test]
fn workspace_capture_cannot_silently_skip_unpinned_raw_backing() {
    let (mut executor, _ep, _books, _manager) = completed_workspace_fixture(true);
    let mut backing = [0u8; 64];
    // SAFETY: this scoped backing remains live and exclusive until the test
    // removes the borrowed lane; it is never handed to provider deallocation.
    let buffer = unsafe {
        DeviceBuffer::from_borrowed_mut_parts(
            backing.as_mut_ptr().cast(),
            nxrt_ir::DeviceId::cpu(),
            backing.len(),
            1,
        )
    }
    .unwrap();
    executor.workspaces.active_mut().step = Some(PreparedWorkspace {
        buffer: WorkspaceAllocation::new(buffer),
        bytes: 64,
        alignment: 1,
    });
    let error = executor.workspace_capture_resources().err().unwrap();
    assert!(error.to_string().contains("binding-owned workspace"));
    drop(executor.workspaces.active_mut().step.take());
}
