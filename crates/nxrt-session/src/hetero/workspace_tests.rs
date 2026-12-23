//! Verify physical workspace reuse across compiled region boundaries.
use super::*;
use nxrt_memory_api::{DeviceKey, Tier};
use nxrt_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};

#[test]
fn serial_region_workspace_uses_one_pressure_reclaimable_peak_per_provider() {
    // Each FP16 Softmax needs one FP32 staging buffer. Two regions on the
    // same CPU can fit exactly one peak. Separate provider instances on the
    // same logical device must still fund two independent lanes.
    for (independent, budget) in [(false, 95), (false, 96), (true, 192)] {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            budget,
            0,
        )));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let provider = |index| {
            let resources = nxrt_ep_cpu::CpuMemoryResources::new(
                nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13))
                    .unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
            ProviderPlacement {
                ep: EpId(index),
                provider: Arc::new(
                    CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
                ),
            }
        };
        let mut providers = vec![provider(0)];
        if independent {
            providers.push(provider(1));
        }
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let shape = [2, 3, 4];
        let mut input = graph.create_named_value("x", DataType::Float16, static_shape(shape));
        graph.add_input(input);
        let mut parts = Vec::new();
        for (i, name) in ["mid", "y"].into_iter().enumerate() {
            let output = graph.create_named_value(name, DataType::Float16, static_shape(shape));
            let mut node = Node::new(NodeId(0), "Softmax", vec![Some(input)], vec![output]);
            node.attributes
                .insert("axis".into(), Attribute::Int(i as i64 + 1));
            let id = graph.insert_node(node);
            parts.push(partition_from_offer(
                &providers[i % providers.len()],
                SourceRegionClaim {
                    node_ids: vec![id],
                    input_values: vec![input],
                    output_values: vec![output],
                    lowered_work: None,
                },
            ));
            input = output;
        }
        graph.add_output(input);
        let mut reference = crate::InferenceSession::from_graph(graph.clone()).unwrap();
        let build = || {
            let plan = plan_selected_regions(graph.clone(), false, parts.clone()).unwrap();
            let regions = SessionPlan::build(
                plan,
                &graph,
                &weights(),
                &providers,
                &providers[0].provider,
                None,
                &OnnxLoadLimits::default(),
            )
            .unwrap();
            crate::InferenceSession::from_region_plan(regions)
        };
        let mut session = build();
        assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 2);
        let mut bindings = [
            session
                .allocate_device_binding(
                    "x",
                    None::<String>,
                    DataType::Float16,
                    shape.to_vec(),
                    shape.to_vec(),
                )
                .unwrap(),
            session
                .allocate_device_output_binding(
                    "y",
                    DataType::Float16,
                    shape.to_vec(),
                    shape.to_vec(),
                )
                .unwrap(),
        ];
        let sentinel = [0x55; 48];
        bindings[1].write_bytes(0, &sentinel).unwrap();
        // No reservation or launch may precede complete source validation.
        assert!(
            session
                .prepare_with_device_bindings(&[], &mut bindings[1..])
                .is_err()
        );
        assert_eq!(books.used(Tier::Host), 0);
        let report = session.prepare_with_device_bindings(&[], &mut bindings);
        assert_eq!(bindings[1].read_bytes().unwrap(), sentinel);
        if budget < 96 {
            let error = report.unwrap_err();
            assert!(
                error.to_string().contains("cannot reserve 96 bytes"),
                "{error}"
            );
            assert_eq!(books.used(Tier::Host), 0);
            continue;
        }
        let known = report.unwrap().require_complete().unwrap();
        assert_eq!(known.step().capacity.minimum(), budget);
        assert!(known.persistent().capacity.is_empty());
        let identities = || {
            let snapshot = manager.snapshot().unwrap();
            assert_eq!(snapshot.allocations.len(), providers.len());
            assert_eq!(books.used(Tier::Host), budget);
            snapshot
                .allocations
                .iter()
                .map(|a| a.identity)
                .collect::<HashSet<_>>()
        };
        let mut prepared = identities();
        if !independent {
            session.set_main_exec_pin_workspace_lane(true);
            let error = session
                .prepare_with_device_bindings(&[], &mut bindings)
                .unwrap_err();
            assert!(
                error.to_string().contains("cannot borrow workspace"),
                "{error}"
            );
            session.set_main_exec_pin_workspace_lane(false);
            // The second executor must return the original physical lane
            // even if it unwinds before dispatch.
            let (routes, native) = session.exec.routed_mut().unwrap();
            let mut other = build();
            let (_, foreign) = other.exec.routed_mut().unwrap();
            assert!(routes.workspaces.activate(foreign, 1).is_err());
            drop(other);
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _loan = routes.workspaces.activate(native, 1).unwrap();
                panic!("injected region unwind");
            }));
            assert!(unwind.is_err());
            session
                .prepare_with_device_bindings(&[], &mut bindings)
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(identities(), prepared);
        }
        for turn in 0..4 {
            if turn == 2 {
                pool.trim_idle(u64::MAX).unwrap();
                assert_eq!(books.used(Tier::Host), 0);
                let readmitted = session
                    .prepare_with_device_bindings(&[], &mut bindings)
                    .unwrap()
                    .require_complete()
                    .unwrap();
                assert_eq!(readmitted, known);
                let fresh = identities();
                assert!(fresh.is_disjoint(&prepared));
                prepared = fresh;
            }
            let bytes = (0..24)
                .flat_map(|i| {
                    half::f16::from_f32((i as f32 * 0.4 + turn as f32).cos()).to_le_bytes()
                })
                .collect::<Vec<_>>();
            let x = Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes).unwrap();
            let expected = reference.run(&[("x", &x)]).unwrap();
            if turn % 2 == 0 {
                bindings[0].write_bytes(0, &bytes).unwrap();
                let outputs = session
                    .run_with_device_bindings(&[], &mut bindings)
                    .unwrap();
                assert!(outputs[0].is_none());
                assert_eq!(bindings[1].read_bytes().unwrap(), expected[0].as_bytes());
            } else {
                assert_eq!(
                    session.run(&[("x", &x)]).unwrap()[0].as_bytes(),
                    expected[0].as_bytes()
                );
            }
            assert_eq!(identities(), prepared);
        }
        drop(bindings);
        drop(session);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
