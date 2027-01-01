use super::*;

#[test]
fn workspace_peak_preserves_alignment_of_smaller_nodes_in_either_order() {
    let small = WorkspaceRequirement {
        capacity: nxrt_ep_api::CapacityRange::new(16, 128).unwrap(),
        alignment: 64,
        ..WorkspaceRequirement::NONE
    };
    let large = WorkspaceRequirement {
        capacity: nxrt_ep_api::CapacityRange::exact(24),
        alignment: 4,
        ..WorkspaceRequirement::NONE
    };
    for requirements in [[small, large], [large, small]] {
        let mut peak = WorkspaceRequirement::NONE;
        for requirement in requirements {
            super::super::bindings::merge_workspace_peak(&mut peak, requirement);
        }
        assert_eq!((peak.capacity.minimum(), peak.alignment), (24, 64));
        assert_eq!(
            peak.capacity.preferred(),
            128,
            "a smaller minimum may carry the larger preference"
        );
    }
}

#[test]
fn qlinear_accumulators_share_the_prepared_graph_peak() {
    check_qlinear_prepared_graph_peak(false);
}

#[test]
fn plugin_cpu_fallback_accumulators_share_the_prepared_graph_peak() {
    check_qlinear_prepared_graph_peak(true);
}

#[test]
fn nested_gemm_borrows_and_grows_the_real_parent_peak() {
    for local_bytes in [16, 48] {
        let ep =
            Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
        let mut executor = crate::session_build::build(
            nested_gemm_workspace_graph(),
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let role = MemoryRole::Workspace { step_scoped: true };
        let local = ep
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((local_bytes) as u64),
                4,
                role,
            )
            .unwrap();
        let original = local.as_ptr();
        executor.workspaces.active_mut().step = Some(PreparedWorkspace {
            bytes: local.len(),
            alignment: local.alignment(),
            buffer: local,
        });
        executor.pin_workspace_lane = true;
        let cond = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        for _ in 0..3 {
            assert_eq!(
                executor.run(&[("cond", &cond)]).unwrap()[0]
                    .try_as_slice_f32()
                    .unwrap(),
                &[3.; 4]
            );
            let owner = executor.workspaces.active_mut().step.as_ref().unwrap();
            assert!(owner.bytes >= local_bytes.max(40));
            if local_bytes == 48 {
                assert_eq!(owner.buffer.as_ptr(), original);
            }
            for child in executor
                .subgraph_execs
                .values()
                .flat_map(|child| &child.compiled)
            {
                assert!(child.direct().workspaces.active().unwrap().step.is_none());
                assert!(child.direct().workspaces.active().unwrap().persistent.is_none());
                assert!(child.direct().parent_workspace_policy.is_none());
            }
        }
    }
}

#[test]
fn nested_gemm_uses_step_peak_without_clobbering_persistent_workspace() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    for persistent_bytes in [16, 32] {
        let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            persistent_bytes + 40,
            0,
        )));
        let manager = AllocationRegistry::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(
            nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
                .unwrap(),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
        let graph = nested_gemm_workspace_graph();
        let mut executor = crate::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let mut persistent = ep
            .allocate_workspace(
                nxrt_ep_api::CapacityRange::exact((persistent_bytes as usize) as u64),
                8,
                MemoryRole::Workspace { step_scoped: false },
            )
            .unwrap();
        // SAFETY: the executor exclusively owns this complete Host allocation.
        unsafe {
            std::ptr::write_bytes(persistent.as_mut_ptr().cast::<u8>(), 0xA5, persistent.len());
        }
        executor.workspaces.active_mut().persistent = Some(PreparedWorkspace {
            bytes: persistent.len(),
            alignment: persistent.alignment(),
            buffer: persistent,
        });
        for condition in [1, 0] {
            let cond = Tensor::from_raw(DataType::Bool, vec![], &[condition]).unwrap();
            let inputs = [("cond", &cond)];
            executor
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(
                executor
                    .workspaces
                    .active_mut()
                    .step
                    .as_ref()
                    .unwrap()
                    .bytes,
                40
            );
            let outputs = executor.run(&inputs).unwrap();
            assert_eq!(outputs[0].try_as_slice_f32().unwrap(), &[3.; 4]);
            let persistent = &executor
                .workspaces
                .active_mut()
                .persistent
                .as_ref()
                .unwrap()
                .buffer;
            // SAFETY: the parent's initialized persistent allocation remains live.
            let bytes = unsafe {
                std::slice::from_raw_parts(persistent.as_ptr().cast::<u8>(), persistent.len())
            };
            assert!(
                bytes.iter().all(|&byte| byte == 0xA5),
                "step scratch must not overwrite persistent contents"
            );
            assert_eq!(
                manager.snapshot().unwrap().allocations.len(),
                2,
                "child borrows the enclosing peak instead of adding another lane"
            );
        }
        drop(executor);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn sequential_gemm_layouts_share_managed_peak_and_reuse_on_next_run() {
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, MemoryLedger, MemoryAuthority,
        AllocationRegistry,
    };
    let books = Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        80,
        0,
    )));
    let manager = AllocationRegistry::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([3, 2]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([3, 4]));
    let c = graph.create_named_value("c", DataType::Float32, static_shape([2, 3]));
    for input in [a, b, c] {
        graph.add_input(input);
    }
    let intermediate =
        graph.create_named_value("intermediate", DataType::Float32, static_shape([2, 4]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([4, 3]));
    graph.add_output(out);
    for (id, lhs, rhs, output) in [(0, a, b, intermediate), (1, intermediate, c, out)] {
        let mut node = Node::new(NodeId(id), "Gemm", vec![Some(lhs), Some(rhs)], vec![output]);
        node.attributes
            .insert("transA".into(), nxrt_ir::Attribute::Int(1));
        graph.insert_node(node);
    }
    let mut executor = crate::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let tensor = |shape: Vec<usize>, count| {
        Tensor::from_raw(
            DataType::Float32,
            shape,
            &vec![1f32; count]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let a = tensor(vec![3, 2], 6);
    let b = tensor(vec![3, 4], 12);
    let c = tensor(vec![2, 3], 6);
    let inputs = [("a", &a), ("b", &b), ("c", &c)];
    let requirement = executor
        .prepare_with_device_bindings(&inputs, &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(
        requirement.step().capacity.minimum(),
        80,
        "max(24+32,32+48), not their sum"
    );
    let identity = manager.snapshot().unwrap().allocations[0].identity;
    for _ in 0..8 {
        executor
            .prepare_with_device_bindings(&inputs, &mut [])
            .unwrap()
            .require_complete()
            .unwrap();
        let outputs = executor.run(&inputs).unwrap();
        assert_eq!(outputs[0].try_as_slice_f32().unwrap(), &[6.; 12]);
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(snapshot.allocations[0].identity, identity);
        assert_eq!(manager.process_used(Tier::Host), 80);
        assert_eq!(books.used(Tier::Host), 80);
    }
    drop(executor);
    pool.trim_idle(80).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn sequential_nbits_half_activations_share_one_funded_peak() {
    // The same two-thread context determines sizing and execution, including
    // architecture-dependent native matrix packing.
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(check_sequential_nbits_funded_peak);
}
