//! Verify physical workspace reuse across compiled region boundaries.
use super::*;
use nxrt_memory_api::{DeviceKey, Tier};
use nxrt_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
};

#[test]
fn region_schedule_checks_identity_workspace_before_publication() {
    let build = || crate::InferenceSession::from_graph(build_chain(&["Relu"])).unwrap();
    let mut session = build();
    let mut foreign = build();
    let mut bindings = [session
        .allocate_device_output_binding("t0", DataType::Float32, vec![4], vec![4])
        .unwrap()];
    let sentinel = [0x55; 16];
    bindings[0].write_bytes(0, &sentinel).unwrap();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let feeds = [("x", &input)];
    let views = [("x", input.borrow_host().unwrap())];

    // Inject an executor from a different context with identical geometry.
    // No entry point may submit it under the original workspace assignment.
    std::mem::swap(
        session.exec.single_mut().unwrap(),
        foreign.exec.single_mut().unwrap(),
    );
    fn rejects<T>(result: crate::Result<T>) {
        let error = result.err().expect("foreign executor must be rejected");
        assert!(
            error
                .to_string()
                .contains("region 0 has no matching workspace plan"),
            "{error}"
        );
    }
    rejects(
        session
            .exec
            .prepare_with_device_bindings(&feeds, &mut bindings, None),
    );
    rejects(session.exec.run(&feeds));
    rejects(session.run_host_inputs(&views));
    rejects(session.run_scoped_host_inputs(&views));
    rejects(session.exec.run_with_device_bindings(&feeds, &mut bindings));
    rejects(session.run_host_inputs_with_device_bindings(&views, &mut bindings));
    rejects(
        session
            .exec
            .try_capture_with_device_bindings(&feeds, &mut bindings),
    );
    rejects(session.exec.replay_device_graph(&mut bindings));
    rejects(
        session.observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 17,
        }),
    );
    assert_eq!(bindings[0].read_bytes().unwrap(), sentinel);
    std::mem::swap(
        session.exec.single_mut().unwrap(),
        foreign.exec.single_mut().unwrap(),
    );
    let expected = session.exec.run(&feeds).unwrap();
    assert_eq!(expected[0].to_vec_f32(), [0., 2., 0., 4.]);
    session
        .exec
        .run_with_device_bindings(&feeds, &mut bindings)
        .unwrap();
    assert_eq!(bindings[0].read_bytes().unwrap(), expected[0].as_bytes());
}

#[test]
fn traffic_observation_keeps_bound_execution_on_the_session_plan() {
    use crate::{BlockQuantizedMoeTrafficConfig, BlockQuantizedMoeTrafficPhase};
    use nxrt_ep_api::BlockQuantizedMoeTraffic;

    // An ordinary CPU kernel implements the optional counters so the observer
    // lifecycle can be checked independently of CUDA graph support.
    struct Probe {
        inner: Box<dyn Kernel>,
        armed: bool,
        fail_on: Option<u32>,
        bytes: AtomicUsize,
    }
    impl Kernel for Probe {
        fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> EpResult<()> {
            self.inner.execute(inputs, outputs)?;
            if self.armed {
                self.bytes
                    .fetch_add(inputs[0].byte_size(), Ordering::Relaxed);
            }
            Ok(())
        }

        fn arm_block_quantized_moe_traffic(&mut self, request: u32) -> EpResult<bool> {
            assert!(!self.armed);
            if self.fail_on == Some(request) {
                return Err(nxrt_ep_api::EpError::KernelFailed(
                    "probe arm failed".into(),
                ));
            }
            self.armed = true;
            self.reset_block_quantized_moe_traffic()?;
            Ok(true)
        }

        fn reset_block_quantized_moe_traffic(&mut self) -> EpResult<()> {
            self.bytes.store(0, Ordering::Relaxed);
            Ok(())
        }

        fn snapshot_block_quantized_moe_traffic(
            &self,
        ) -> EpResult<Option<BlockQuantizedMoeTraffic>> {
            assert!(self.armed);
            Ok(Some(BlockQuantizedMoeTraffic {
                logical_route_demand_bytes: self.bytes.load(Ordering::Relaxed) as u64,
                ..Default::default()
            }))
        }

        fn disarm_block_quantized_moe_traffic(&mut self) -> EpResult<()> {
            self.armed = false;
            Ok(())
        }
    }
    let mut ep = AcceleratorEp::new(vec!["Relu"]);
    ep.device = DeviceId::cpu();
    ep.wrap_kernel = Some(|inner| {
        Box::new(Probe {
            inner,
            armed: false,
            fail_on: None,
            bytes: AtomicUsize::new(0),
        })
    });
    let mut other = AcceleratorEp::new(vec!["Neg"]);
    other.device = DeviceId::cpu();
    other.wrap_kernel = Some(|inner| {
        Box::new(Probe {
            inner,
            armed: false,
            fail_on: Some(19),
            bytes: AtomicUsize::new(0),
        })
    });
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(ep),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(other),
        },
    ];
    let mut session = crate::InferenceSession::builder()
        .model_graph(build_chain(&["Relu"]), weights())
        .execution_provider(slots[0].provider.clone())
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let feeds = [("x", &input)];
    let expected = session.run(&feeds).unwrap();
    let mut bindings = [session
        .allocate_device_output_binding("t0", DataType::Float32, vec![4], vec![4])
        .unwrap()];
    for request_id in [17, 18] {
        let mut observer = session
            .observe_block_quantized_moe_traffic(BlockQuantizedMoeTrafficConfig { request_id })
            .unwrap();
        observer.warmup(&[]).unwrap();
        observer
            .prepare_with_device_bindings(&feeds, &mut bindings)
            .unwrap()
            .require_complete()
            .unwrap();
        observer
            .reset_phase(BlockQuantizedMoeTrafficPhase::Decode)
            .unwrap();
        let outputs = observer
            .run_with_device_bindings(&feeds, &mut bindings)
            .unwrap();
        assert!(outputs[0].is_none());
        let snapshot = observer.snapshot().unwrap();
        assert_eq!(snapshot.phase, BlockQuantizedMoeTrafficPhase::Decode);
        assert_eq!(snapshot.request_id, request_id);
        assert_eq!(snapshot.traffic.logical_route_demand_bytes, 16);
        assert_eq!(bindings[0].read_bytes().unwrap(), expected[0].as_bytes());
        assert!(!observer.reset_device_graph().unwrap());
        if request_id == 18 {
            observer.finish().unwrap();
        }
    }
    let graph = build_chain(&["Relu", "Neg"]);
    let limits = OnnxLoadLimits::default();
    let mut routed = plan(&graph, &slots, &limits)
        .unwrap()
        .into_session(&graph, &weights(), &slots, &limits)
        .unwrap();
    assert_eq!(routed.exec.native_regions().len(), 2);
    let expected = routed.run(&feeds).unwrap();
    let failed = routed
        .observe_block_quantized_moe_traffic(BlockQuantizedMoeTrafficConfig { request_id: 19 })
        .err()
        .unwrap();
    assert!(failed.to_string().contains("probe arm failed"));
    let mut observer = routed
        .observe_block_quantized_moe_traffic(BlockQuantizedMoeTrafficConfig { request_id: 20 })
        .unwrap();
    let output = observer.run_with_device_bindings(&feeds, &mut []).unwrap();
    assert_eq!(
        output[0].as_ref().unwrap().as_bytes(),
        expected[0].as_bytes()
    );
    assert_eq!(
        observer
            .snapshot()
            .unwrap()
            .traffic
            .logical_route_demand_bytes,
        32
    );
    observer
        .reset_phase(BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap();
    assert_eq!(
        observer
            .snapshot()
            .unwrap()
            .traffic
            .logical_route_demand_bytes,
        0
    );
    observer.finish().unwrap();
}

#[test]
fn activation_estimates_are_local_to_each_native_region() {
    let slots = [cpu_slot(0), cpu_slot(1)];
    let graph = build_chain(&["Relu", "Neg", "Relu", "Neg"]);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let mut routed = plan_assigned(std::borrow::Cow::Borrowed(&graph), false, &slots, |id| {
        Some(EpId(id.0 % 2))
    })
    .unwrap()
    .into_session(&graph, &weights(), &slots, &Default::default())
    .unwrap();
    routed.run(&[("x", &input)]).unwrap();
    assert_eq!(routed.region_boundary_memory_stats(), None);
    assert!(!routed.enable_activation_memory_plan());
    assert_eq!(routed.enable_region_activation_memory_plans(), 4);
    assert!(
        routed
            .region_activation_memory_plan_stats()
            .all(|(_, stats)| stats.is_none())
    );
    routed.run(&[("x", &input)]).unwrap();
    assert_eq!(
        routed.region_boundary_memory_stats(),
        Some(RegionBoundaryMemoryStats {
            // Producer, transfer destination and output coexist before retirement.
            peak_bytes: 3 * 4 * size_of::<f32>(),
            complete: true,
        })
    );
    assert!(routed.run(&[]).is_err());
    assert_eq!(
        routed.region_boundary_memory_stats().unwrap().peak_bytes,
        48
    );
    let stats = routed
        .region_activation_memory_plan_stats()
        .collect::<Vec<_>>();
    assert_eq!(stats.len(), 4);
    assert_ne!(stats[0].0, stats[1].0);
    assert!(stats.iter().all(|(_, s)| s.is_some()));
    assert!(routed.activation_memory_plan_stats().is_none());
}

fn softmax_chain(providers: &[ProviderPlacement]) -> (Graph, Vec<Partition>) {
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
    (graph, parts)
}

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
        let shape = [2, 3, 4];
        let (graph, parts) = softmax_chain(&providers);
        let mut reference = crate::InferenceSession::from_graph(graph.clone()).unwrap();
        let build = || {
            let plan = plan_selected_regions(&graph, parts.clone()).unwrap();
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
            let (_, native) = session.exec.routed_mut().unwrap();
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut loan = native.activate(1).unwrap();
                assert!(loan.private_executor().is_err());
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

#[test]
fn region_arena_isolates_serial_scratch_storage_and_bound_outputs() {
    use crate::HostTensorRef;
    use nxrt_ep_api::resources::ResourceClass;
    const BUDGET: u64 = 1 << 22;
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        BUDGET,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let memory = nxrt_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = nxrt_ep_cpu::CpuMemoryResources::new(
        nxrt_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(13)).unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_buffer_memory(memory.clone())
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let provider = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap()),
    };
    let funding = provider
        .provider
        .resource_domain()
        .unwrap()
        .funding(DeviceKey::HOST)
        .unwrap();
    let providers = [provider];
    let (graph, parts) = softmax_chain(&providers);
    let build = || {
        let plan = plan_selected_regions(&graph, parts.clone()).unwrap();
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
    let mut other = build();
    let shape = [2, 3, 4];
    let bytes = (0..24)
        .flat_map(|i| half::f16::from_f32((i as f32).sin()).to_le_bytes())
        .collect::<Vec<_>>();
    let x = Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes).unwrap();
    let expected = crate::InferenceSession::from_graph(graph.clone())
        .unwrap()
        .run(&[("x", &x)])
        .unwrap();
    let inputs = [(
        "x",
        HostTensorRef::new(DataType::Float16, &shape, &bytes).unwrap(),
    )];
    let mut bindings = [session
        .allocate_device_output_binding("y", DataType::Float16, shape.to_vec(), shape.to_vec())
        .unwrap()];
    let ids = || {
        manager
            .snapshot()
            .unwrap()
            .allocations
            .into_iter()
            .map(|a| a.identity)
            .collect::<HashSet<_>>()
    };
    let original = ids();
    let baseline = books.used(Tier::Host);
    session.validate_temporary_host_arena(&funding).unwrap();
    assert_eq!(ids(), original);

    // Both regions have identical descriptor bounds. One credit short of
    // the full set must drop all prepared frames before any owner moves.
    let ticket = session.begin_temporary_host_arena(&funding, 2).unwrap();
    let full = books.used(Tier::Host);
    assert!(full > baseline);
    session.finish_temporary_host_arena(ticket).unwrap();
    assert_eq!(books.used(Tier::Host), baseline);
    let blocker = funding
        .reserve(ResourceClass::StepWorkspace, BUDGET - full + 1)
        .unwrap();
    let denied = books.used(Tier::Host);
    assert!(session.begin_temporary_host_arena(&funding, 2).is_err());
    assert_eq!(books.used(Tier::Host), denied);
    session.ensure_original_host_arena().unwrap();
    drop(blocker);
    assert_eq!(ids(), original);

    // Prepare only after testing the quota. An idle lane is reclaimable
    // under pressure and would otherwise fund the final descriptor.
    session
        .prepare_with_device_bindings(&[("x", &x)], &mut bindings)
        .unwrap()
        .require_complete()
        .unwrap();
    let original = ids();
    let baseline = books.used(Tier::Host);

    let ticket = session.begin_temporary_host_arena(&funding, 2).unwrap();
    assert!(
        original.is_subset(&ids()),
        "begin released original storage"
    );
    assert!(other.run_in_temporary_host_arena(&ticket, &inputs).is_err());
    assert!(session.run_scoped_host_inputs(&inputs).is_err());
    assert!(session.warmup(&[]).is_err());
    assert!(
        session
            .prepare_with_device_bindings(&[("x", &x)], &mut bindings)
            .is_err()
    );
    let outputs = session
        .run_in_temporary_host_arena(&ticket, &inputs)
        .unwrap();
    assert!(
        original.is_subset(&ids()),
        "first forward released original storage"
    );
    let bound = session
        .run_in_temporary_host_arena_with_device_bindings(&ticket, &inputs, &mut bindings)
        .unwrap();
    assert!(bound[0].is_none());
    assert_eq!(bindings[0].read_bytes().unwrap(), expected[0].as_bytes());
    assert!(
        session
            .run_in_temporary_host_arena(&ticket, &inputs)
            .is_err()
    );
    session.finish_temporary_host_arena(ticket).unwrap();
    assert_byte_identical(&outputs, &expected);
    drop(outputs);
    assert_eq!(ids(), original);
    assert_eq!(books.used(Tier::Host), baseline);

    let ticket = session.begin_temporary_host_arena(&funding, 2).unwrap();
    assert!(session.run_in_temporary_host_arena(&ticket, &[]).is_err());
    assert!(
        session
            .run_in_temporary_host_arena(&ticket, &inputs)
            .is_err()
    );
    session.finish_temporary_host_arena(ticket).unwrap();
    assert_eq!(ids(), original);
    assert_byte_identical(&session.run_scoped_host_inputs(&inputs).unwrap(), &expected);

    // Repeated outputs and forwarded graph inputs have no child output
    // allocation. They still require a private, independently funded copy.
    let mut forwarded = graph.clone();
    let y = graph.outputs()[0];
    forwarded.set_outputs(vec![y, graph.inputs()[0], y]);
    let plan = plan_selected_regions(&forwarded, parts).unwrap();
    let regions = SessionPlan::build(
        plan,
        &forwarded,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut forwarded = crate::InferenceSession::from_region_plan(regions);
    let check_ordinary = |session: &mut crate::InferenceSession| {
        for outputs in [
            session.run_scoped_host_inputs(&inputs).unwrap(),
            session.run(&[("x", &x)]).unwrap(),
        ] {
            assert_eq!(outputs[1].as_bytes(), bytes);
            assert_eq!(outputs[2].as_bytes(), expected[0].as_bytes());
            let allocations = ids();
            for index in [1, 2] {
                let id = outputs[index]
                    .managed_allocation_identity()
                    .expect("forwarded and repeated copies must use the selected Host budget");
                assert!(allocations.contains(&id));
            }
            assert_ne!(
                outputs[0].managed_allocation_identity(),
                outputs[2].managed_allocation_identity()
            );
        }
    };
    check_ordinary(&mut forwarded);
    let ticket = forwarded.begin_temporary_host_arena(&funding, 1).unwrap();
    let outputs = forwarded
        .run_in_temporary_host_arena(&ticket, &inputs)
        .unwrap();
    forwarded.finish_temporary_host_arena(ticket).unwrap();
    assert_eq!(outputs[0].as_bytes(), expected[0].as_bytes());
    assert_eq!(outputs[1].as_bytes(), bytes);
    assert_eq!(outputs[2].as_bytes(), expected[0].as_bytes());
    let owners = outputs
        .iter()
        .map(|o| o.managed_allocation_identity().unwrap())
        .collect::<HashSet<_>>();
    assert_eq!(owners.len(), 3);
    assert!(owners.is_subset(&ids()));
    drop(outputs);
    assert!(owners.is_disjoint(&ids()));
    check_ordinary(&mut forwarded);
}
