//! A real plugin callback reads the prepared Host scope from Host and Device Compute.
use super::*;
use nxrt_ep_api::abi::{PluginDeviceInput, PluginDeviceOutput, PluginOutputDisposition};
use nxrt_ep_api::resources::{
    ExecutionResources, NativeResourceLease, ResourceBinding, ResourceClass, ResourceDomain,
    ResourceGrant, ResourceScope,
};
use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
use nxrt_memory_api::{DeviceKey, Tier};
use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
use std::ptr::NonNull;

struct Arena {
    contents: Box<[u8; 64]>,
    grant: ResourceGrant,
}

// SAFETY: binding 23 is the fixture's immutable 64-byte Host arena. The
// address remains stable through every scope clone and retires before funding.
unsafe impl NativeResourceLease for Arena {
    fn binding(&self) -> ResourceBinding {
        ResourceBinding([23; 16])
    }
    fn target_device(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn funding(&self) -> &ResourceGrant {
        &self.grant
    }
    fn native_handle(&self) -> NonNull<std::ffi::c_void> {
        NonNull::from(self.contents.as_ref()).cast()
    }
}

fn host(manager: &ProcessMemoryManager) -> (Arc<CpuExecutionProvider>, Arc<LedgerGovernor>) {
    let (cpu, books, _) = host_with_buffers(manager, 1 << 20);
    (cpu, books)
}

fn host_with_buffers(
    manager: &ProcessMemoryManager,
    limit: u64,
) -> (
    Arc<CpuExecutionProvider>,
    Arc<LedgerGovernor>,
    CpuBufferMemory,
) {
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        limit,
        0,
    )));
    let buffers = CpuBufferMemory::governed(manager, books.clone()).unwrap();
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(buffers.clone())
        .unwrap();
    (
        Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap()),
        books,
        buffers,
    )
}

fn envelope(domain: &ResourceDomain) -> (Arc<ExecutionResources>, u64) {
    let grant = domain
        .funding(DeviceKey::HOST)
        .unwrap()
        .reserve(ResourceClass::SessionWorkspace, 64)
        .unwrap();
    let scope = ResourceScope::new(Box::new(Arena {
        contents: Box::new([7; 64]),
        grant,
    }))
    .unwrap();
    let identity = scope.identity().get();
    (
        Arc::new(ExecutionResources::new(domain.clone(), vec![scope]).unwrap()),
        identity,
    )
}

#[test]
fn routed_output_copies_charge_the_session_even_when_the_compiler_is_separate() {
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books, buffers) = host_with_buffers(&manager, 1 << 20);
    let owner: Arc<dyn ExecutionProvider> = cpu;
    let funding = owner
        .resource_domain()
        .unwrap()
        .funding(DeviceKey::HOST)
        .unwrap();
    let mut graph = build_chain(&["Neg"]);
    let y = graph.outputs()[0];
    graph.set_outputs(vec![y, graph.inputs()[0], y]);
    let limits = OnnxLoadLimits::default();
    let providers = [cpu_slot(0)];
    let build = |owner: &Arc<dyn ExecutionProvider>, providers: &[ProviderPlacement], resources| {
        SessionPlan::build(
            plan(&graph, providers, &limits).unwrap(),
            &graph,
            &weights(),
            providers,
            owner,
            resources,
            &limits,
        )
    };
    let participants = [ProviderPlacement {
        ep: EpId(0),
        provider: owner.clone(),
    }];
    let error = build(
        &providers[0].provider,
        &participants,
        Some(envelope(owner.resource_domain().unwrap()).0),
    )
    .err()
    .expect("admitting a region cannot authorize an unrelated output owner");
    assert!(
        error.to_string().contains("no governed model domain"),
        "{error}"
    );

    let plan = build(&owner, &providers, None).unwrap();
    let mut session = crate::InferenceSession::from_region_plan(plan);
    let x = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let baseline = books.used(Tier::Host);
    let pressure = funding
        .reserve(ResourceClass::StepWorkspace, (1 << 20) - baseline)
        .unwrap();
    assert!(
        session.run(&[("x", &x)]).is_err(),
        "standalone output allocation bypassed the exhausted owner"
    );
    drop(pressure);
    assert_eq!(books.used(Tier::Host), baseline);
    let outputs = session.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[1].as_bytes(), x.as_bytes());
    assert_eq!(outputs[2].as_bytes(), outputs[0].as_bytes());
    // Idle output buffers remain charged until the pool reclaims them.
    let charged = books.used(Tier::Host) - baseline;
    assert!(charged > 0);
    assert_eq!(buffers.trim_idle(u64::MAX).unwrap(), 0);
    drop(outputs);
    assert_eq!(buffers.trim_idle(u64::MAX).unwrap(), charged);
    assert_eq!(books.used(Tier::Host), baseline);
    session.enable_verify_sibling().unwrap();
    let verify = session
        .bound_program(crate::ProgramTarget::Verify)
        .unwrap()
        .run(crate::RegionInputs::Tensors(&[("x", &x)]), &mut [])
        .unwrap();
    assert_eq!(verify[1].as_ref().unwrap().as_bytes(), x.as_bytes());
    for index in [1, 2] {
        assert!(
            verify[index]
                .as_ref()
                .unwrap()
                .managed_allocation_identity()
                .is_some()
        );
    }
    drop(verify);
    drop(session);
    buffers.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn routed_verify_reserves_private_headers_before_build_and_retries_under_pressure() {
    let manager = ProcessMemoryManager::new().unwrap();
    let (owner, books) = host(&manager);
    let graph = build_chain(&["Relu", "Neg"]);
    let mut session = two_region_session(&graph, [cpu_slot(0), cpu_slot(1)]);
    session.sibling_storage =
        Some(crate::SiblingStoragePolicy::from_host_provider(owner.as_ref()).unwrap());
    let funding = owner
        .resource_domain()
        .unwrap()
        .funding(DeviceKey::HOST)
        .unwrap();
    let expected = (std::mem::size_of::<SessionPlan>()
        + std::mem::size_of::<RegionRouting>()
        + 2 * std::mem::size_of::<Executor>()) as u64;
    let pressure = funding
        .reserve(ResourceClass::SessionWorkspace, (1 << 20) - expected + 1)
        .unwrap();
    let err = session.enable_verify_sibling().unwrap_err();
    assert!(err.to_string().contains("sibling executor header"), "{err}");
    assert!(!session.verify_sibling_ready());
    let x = Tensor::from_f32(&[4], &[-1., 2., 3., -4.]).unwrap();
    let primary = session.run(&[("x", &x)]).unwrap();
    drop(pressure);
    assert!(session.enable_verify_sibling().unwrap());
    assert!(session.enable_verify_sibling().unwrap());
    let verify = session.verify_exec.as_ref().unwrap();
    assert_eq!(verify.native_regions().len(), 2);
    for (a, b) in session.exec.native_regions().zip(verify.native_regions()) {
        assert!(std::ptr::eq(a.graph(), b.graph()));
        assert!(Arc::ptr_eq(a.provider(), b.provider()));
        assert_ne!(a.instance_id(), b.instance_id());
    }
    assert_eq!(books.used(Tier::Host), expected);
    let outputs = session
        .bound_program(crate::ProgramTarget::Verify)
        .unwrap()
        .run(crate::RegionInputs::Tensors(&[("x", &x)]), &mut [])
        .unwrap();
    assert_eq!(
        outputs[0].as_ref().unwrap().as_bytes(),
        primary[0].as_bytes()
    );
    drop(session);
    assert_eq!(books.used(Tier::Host), 0);
}

fn scoped_device_chain() -> (Graph, [NodeId; 3]) {
    let (mut graph, first) = deferred_device_graph();
    let y = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    let bridge = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![z]));
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(z)], vec![out]);
    node.set_domain("fixture");
    let last = graph.insert_node(node);
    graph.set_outputs(vec![out]);
    (graph, [first, bridge, last])
}

fn scoped_compiler(
    cpu: Arc<CpuExecutionProvider>,
    weights: &Arc<WeightStore>,
) -> Arc<CpuExecutionProvider> {
    Arc::new(
        Arc::into_inner(cpu)
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                OnnxLoadLimits::default(),
            ))),
    )
}

#[test]
fn controlled_device_covers_create_only_the_selected_host_compiler() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "controlled-device-host-issuer",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let graph = |ops: &[&str]| {
        let mut graph = build_chain(ops);
        for id in graph.values().keys().collect::<Vec<_>>() {
            graph.value_mut(id).set_shape(static_shape([1]));
        }
        graph
    };
    let mixed = graph(&["Neg", "Relu", "Neg"]);
    let bridge = mixed.topological_order().unwrap()[1];
    let issuer = Arc::new(grouped_host_compiler(&mixed, &[bridge]));
    let forks = Arc::new(AtomicUsize::new(0));
    let mut cpu = AcceleratorEp::new(vec![]);
    cpu.device = DeviceId::cpu();
    cpu.host_compiler_forks = Some(forks.clone());
    cpu.host_compiler_fork_result = Some(issuer.clone());
    let owner: Arc<dyn ExecutionProvider> = Arc::new(cpu);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), owner.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let group = crate::SharedWeightGroup::new("selected-host-compiler");
    let build = |graph| {
        crate::InferenceSession::builder()
            .model_graph(graph, weights())
            .weight_sharing_group(&group)
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(owner.clone()),
            )
            .placement_control(PlacementControl::new())
            .build()
    };
    let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
    let mut whole = build(graph(&["Neg"])).unwrap();
    assert_eq!(whole.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [3.]);
    assert_eq!(forks.load(Ordering::Relaxed), 0);
    assert_eq!(stats()[3], 1);
    drop(whole);
    let mut session = build(mixed).unwrap();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        // Without pins this registration can still execute the entire
        // graph using its standalone CPU kernels.
        let placement = &session
            .placement_plan()
            .unwrap()
            .heterogeneous
            .node_placement;
        assert_eq!(placement.len(), 3);
        assert!(
            placement.values().all(|owner| *owner == EpId(1)),
            "{placement:?}"
        );
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-3.]
        );
        assert_eq!(stats()[3], 1);
        assert!(issuer.compiled_host_claims.lock().unwrap().is_empty());
        drop(session);
        assert_eq!(group.stats().active_sessions, 0);
        return;
    }
    assert_eq!(forks.load(Ordering::Relaxed), 1);
    assert_eq!(stats()[3], 3);
    let plan = session.heterogeneous_plan().unwrap();
    let compiler = plan.host_execution_provider(EpId(1), &owner).unwrap();
    assert!(Arc::ptr_eq(
        compiler,
        &(issuer.clone() as Arc<dyn ExecutionProvider>)
    ));
    assert!(
        plan.host_execution_provider(EpId(1), &cpu_slot(1).provider)
            .is_err()
    );
    let events = issuer.host_search_events.as_ref().unwrap().lock().unwrap();
    assert_eq!(events.first(), Some(&"group"));
    assert!(events.iter().filter(|event| **event == "offers").count() >= 2);
    drop(events);
    assert_eq!(issuer.compiled_host_claims.lock().unwrap().len(), 1);
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-3.]
    );
    drop(session);
    assert_eq!(ledger.used(Tier::Device), 0);
    assert_eq!(group.stats().active_sessions, 0);
}

#[test]
fn controlled_device_covers_validate_and_retain_the_actual_resource_envelope() {
    check_controlled_device_resources(true);
    check_controlled_device_resources(false);
}

fn check_controlled_device_resources(installed: bool) {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-scoped-device-host",
        "plugin_ordered_regions.c",
    );
    // SAFETY: the test owns this image and retains it through the last read.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let seen =
        unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fixture_scope_identity\0") }.unwrap();
    let (fixture, ledger, stats) = deferred_region_provider(path, "scoped");
    let manager = ProcessMemoryManager::new().unwrap();
    let weights = weights();
    let (cpu, books) = host(&manager);
    let cpu = if installed {
        scoped_compiler(cpu, &weights)
    } else {
        cpu
    };
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (graph, [first, bridge, last]) = scoped_device_chain();
    let control = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([first, last].into()), EpId(0))
        .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(1));
    let build = |resources, control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .execution_resources(resources)
            .placement_control(control)
            .build()
    };
    let (resources, identity) = envelope(cpu.resource_domain().unwrap());
    let (foreign, _) = envelope(host(&manager).0.resource_domain().unwrap());
    let err = build(foreign, control.clone())
        .err()
        .expect("foreign envelope must fail");
    assert!(
        build(
            resources.clone(),
            control.clone().max_device_bytes(EpId(0), 1)
        )
        .is_err()
    );
    assert_eq!(stats()[3], 0);
    let weak = Arc::downgrade(&resources);
    let partial =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(1));
    let inferred = PlacementControl::new();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        for request in [control, partial, inferred] {
            assert!(build(resources.clone(), request).is_err());
        }
        assert_eq!(stats()[3], 0);
        return;
    }
    assert!(err.to_string().contains("different model domains"), "{err}");
    for (index, request) in [control, partial, inferred].into_iter().enumerate() {
        let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = build(resources.clone(), request).unwrap();
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        assert_eq!(stats()[3], 2 * (index + 1));
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.host_compiler_forks.len(), usize::from(!installed));
        let owner: Arc<dyn ExecutionProvider> = cpu.clone();
        let compiler = plan.host_execution_provider(EpId(1), &owner).unwrap();
        assert_eq!(Arc::ptr_eq(&owner, compiler), installed);
        assert!(resources.uses_domain(compiler.resource_domain().unwrap()));
        assert_eq!(plan.node_placement[&first], EpId(0));
        assert_eq!(plan.node_placement[&bridge], EpId(1));
        assert_eq!(plan.node_placement[&last], EpId(0));
        assert_eq!(plan.transfers.len(), 2);
        for (x, expected) in [(3., 5.), (-4., 1.)] {
            let input = Tensor::from_f32(&[1], &[x]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [expected]
            );
            // SAFETY: Compute has completed and the image is still live.
            assert_eq!(unsafe { seen() }, identity);
        }
        drop(session);
        assert_eq!(ledger.used(Tier::Device), 0);
    }
    // A different CPU compiler can share the domain but cannot replace
    // the Device's publication owner.
    let other = cpu
        .fork_with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
            weights.clone(),
            OnnxLoadLimits::default(),
        )))
        .unwrap()
        .unwrap();
    assert!(resources.uses_domain(other.resource_domain().unwrap()));
    let before = stats()[3];
    assert!(
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(device.clone()).then(other))
            .execution_resources(resources.clone())
            .placement_control(PlacementControl::new())
            .build()
            .is_err()
    );
    assert_eq!(stats()[3], before);

    // The excluded primary has no domain. Both discovery and binding
    // must follow the selected CPU even with multiple Device candidates.
    let alternate = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(fixture)
                .then(device.clone())
                .then(cpu.clone())
                .then(alternate),
        )
        .execution_resources(resources)
        .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
        .build()
        .unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.node_placement[&first], EpId(1));
    assert_eq!(plan.node_placement[&bridge], EpId(2));
    assert_eq!(plan.node_placement[&last], EpId(1));
    assert_eq!(stats()[3], before + 2);
    let input = Tensor::from_f32(&[1], &[4.]).unwrap();
    assert_eq!(session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(), [6.]);
    // SAFETY: the retained fixture completed Compute before this read.
    assert_eq!(unsafe { seen() }, identity);
    assert!(weak.upgrade().is_some());
    drop(session);
    assert!(weak.upgrade().is_none());
    drop(device);
    drop(cpu);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn scoped_host_placement_applies_the_same_limits_to_priority_and_exclusive_covers() {
    let manager = ProcessMemoryManager::new().unwrap();
    let weights = weights();
    let (cpu, books, buffers) = host_with_buffers(&manager, 1 << 20);
    let cpu = scoped_compiler(cpu, &weights);
    let (resources, _) = envelope(cpu.resource_domain().unwrap());
    let graph = build_chain(&["Neg", "Relu"]);
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_provider(cpu.clone())
            .execution_resources(resources.clone())
            .placement_control(control)
            .build()
    };
    for control in [
        PlacementControl::new(),
        PlacementControl::new().require_exclusive(EpId(0)),
    ] {
        let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        assert!(build(control.clone().max_device_bytes(EpId(0), 1)).is_err());
        let mut session = build(control.max_device_bytes(EpId(0), 1 << 20)).unwrap();
        assert!(
            session
                .placement_plan()
                .unwrap()
                .heterogeneous
                .is_compiled_host_cover()
        );
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        let input = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
    drop(resources);
    drop(cpu);
    buffers.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn ordered_governed_cover_keeps_the_caller_resource_envelope() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "ordered-scoped-device-host",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture and the image outlives the read-only callback.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let seen =
        unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fixture_scope_identity\0") }.unwrap();
    let (fixture, ledger, stats) = deferred_region_provider(path, "scoped");
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books) = host(&manager);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (graph, [first, bridge, last]) = scoped_device_chain();
    let y = graph.node(first).outputs()[0].unwrap();
    let z = graph.node(bridge).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let build = |host, resources| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(host).then(device.clone()),
            false,
            true,
            None,
            Some(resources),
            &limits,
        )
    };
    let owner: Arc<dyn ExecutionProvider> = cpu;
    let other = crate::session_build::compiled_host_fallback(&owner, &weights, &limits)
        .unwrap()
        .unwrap();
    assert!(!Arc::ptr_eq(&other, &owner));
    let (resources, identity) = envelope(owner.resource_domain().unwrap());
    let error = build(other, resources.clone())
        .err()
        .expect("a shared resource domain does not authorize replacing the listed Host context");
    assert!(
        matches!(&error, SessionError::UnsupportedOp { op_type, .. } if op_type == "Deferred"),
        "{error}"
    );
    assert_eq!(stats()[3], 0);

    let weak = Arc::downgrade(&resources);
    let mut session = build(owner.clone(), resources)
        .expect("the exact listed CPU and governed Device can share the caller envelope");
    assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
    let routes = session.routing().unwrap();
    assert!(Arc::ptr_eq(routes.host_output_allocator.provider(), &owner));
    assert!(
        !Arc::ptr_eq(&routes.program.providers[&EpId(0)], &owner),
        "the private Host compiler must be distinct from the readback owner"
    );
    let mut host_regions = session.native_regions();
    assert!(
        host_regions
            .next()
            .unwrap()
            .execution_resources()
            .is_some_and(|bound| weak.ptr_eq(&Arc::downgrade(bound)))
    );
    assert!(host_regions.next().is_none());
    let plan = &session.routing().unwrap().program.plan;
    let [head, middle, tail] = plan.partitions.as_slice() else {
        panic!("expected Device/Host/Device placement");
    };
    for (region, node) in [(head, first), (tail, last)] {
        assert_eq!(region.ep, EpId(1));
        assert_eq!(region.nodes, [node]);
        assert!(region.is_compiled_device());
    }
    assert_eq!(middle.ep, EpId(0));
    assert_eq!(middle.nodes, [bridge]);
    assert!(matches!(
        middle.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(
        plan.transfers
            .iter()
            .map(|edge| (edge.value, edge.from_ep, edge.to_ep))
            .collect::<Vec<_>>(),
        [(y, EpId(1), EpId(0)), (z, EpId(0), EpId(1))]
    );
    assert_eq!(stats()[3], 2);
    for (value, expected) in [(3., 5.), (-4., 1.)] {
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [expected]
        );
        // SAFETY: the fixture's image is retained above and the invocation has completed.
        assert_eq!(unsafe { seen() }, identity);
    }
    assert!(weak.upgrade().is_some());
    drop(session);
    assert!(weak.upgrade().is_none());
    drop(device);
    drop(owner);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(ledger.used(Tier::Device), 0);
}

#[test]
fn device_resources_stay_with_the_program_through_replay_and_session_drop() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "scoped-device-program",
        "plugin_ordered_regions.c",
    );
    // SAFETY: the fixture owns the counter and the loaded image outlives its use.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let seen =
        unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fixture_scope_identity\0") }.unwrap();
    let (fixture, _, stats) = deferred_region_provider(path, "scoped");
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books) = host(&manager);
    let domain = cpu.resource_domain().unwrap().clone();
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu)
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (resources, identity) = envelope(&domain);
    let weak = Arc::downgrade(&resources);
    let mut session = crate::InferenceSession::builder()
        .model_graph(deferred_device_graph().0, weights())
        .execution_provider(device.clone())
        .execution_resources(resources)
        .build()
        .unwrap();
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    let direct = session
        .resident_program()
        .unwrap()
        .prepare(&[PluginOutputDisposition::Host])
        .unwrap();
    let mut lane = session.execution_lane();
    lane.enable_fixed_sequence_capture().unwrap();
    for value in [4., 9.] {
        let x = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            lane.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [value + 1.]
        );
        assert_eq!(lane.captured_device_sequence_count(), 1);
        assert_eq!(unsafe { seen() }, identity);
    }
    drop(lane);
    drop(session);
    assert!(weak.upgrade().is_some());
    assert_eq!(stats()[3], 1);
    // A later session on the same provider cannot replace the original
    // invocation's resource identity, even within the same domain.
    let (other, next_identity) = envelope(&domain);
    assert_ne!(identity, next_identity);
    let mut alias = direct.kernel().clone();
    let error = alias.bind_device_resources(other.clone()).unwrap_err();
    assert!(
        error.to_string().contains("shared Device kernel"),
        "{error}"
    );
    drop(alias);
    let mut second = crate::InferenceSession::builder()
        .model_graph(deferred_device_graph().0, weights())
        .execution_provider(device)
        .execution_resources(other)
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[1], &[3.]).unwrap();
    let retained = second.run(&[("x", &input)]).unwrap();
    assert_eq!(unsafe { seen() }, next_identity);
    drop(second);
    let outputs = direct
        .run(vec![PluginDeviceInput::Host(&5_f32.to_ne_bytes())], None)
        .unwrap();
    assert!(
        matches!(&outputs[..], [PluginDeviceOutput::Host(bytes)] if bytes == &6_f32.to_ne_bytes())
    );
    assert_eq!(unsafe { seen() }, identity);
    assert_eq!(stats()[3], 2);
    // The second result outlives its session. Only its four payload bytes
    // remain in the Host domain alongside the first invocation's workspace.
    assert_eq!(books.used(Tier::Host), 64 + 4);
    drop(direct);
    assert!(weak.upgrade().is_none());
    assert_eq!(books.used(Tier::Host), 4);
    assert_eq!(retained[0].to_vec_f32(), [4.]);
    drop(retained);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn device_resources_reject_foreign_scopes_and_unused_mappings_before_discovery() {
    use nxrt_ep_api::sources::ResourceMappingAdmission;
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "foreign-device-mapping",
        "plugin_ordered_regions.c",
    );
    let file = path.with_file_name("weights.bin");
    std::fs::write(&file, [1; 128]).unwrap();
    // SAFETY: the pinned fixture writes exactly three size_t counters.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let (fixture, _, _) = deferred_region_provider(path, "scoped");
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books) = host(&manager);
    let domain = cpu.resource_domain().unwrap().clone();
    let device =
        Arc::new(crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu).unwrap());
    let build = |store, resources| {
        crate::InferenceSession::builder()
            .model_graph(deferred_device_graph().0, store)
            .execution_provider(device.clone())
            .execution_resources(resources)
            .build()
    };
    let foreign = ResourceDomain::new(&manager);
    let authority = manager
        .register_authority(
            DeviceKey::HOST,
            "unrelated model",
            Arc::new(()),
            books.clone(),
        )
        .unwrap();
    let funding = foreign
        .register_funding(authority, "foreign receipts")
        .unwrap();
    let err = build(weights(), envelope(&foreign).0)
        .err()
        .expect("foreign resource domain");
    assert!(err.to_string().contains("different model domains"), "{err}");
    let mapped = |funding| {
        let admission = ResourceMappingAdmission::new(funding).unwrap();
        let mut store = WeightStore::with_mapping_admission(Arc::new(admission));
        store.map_external(&file).unwrap();
        Arc::new(store)
    };
    let err = build(mapped(funding), envelope(&domain).0)
        .err()
        .expect("foreign mapping");
    assert!(err.to_string().contains("another model domain"), "{err}");
    let mut calls = [0; 3];
    unsafe { counts(calls.as_mut_ptr()) };
    assert_eq!(calls, [0, 0, 0]);
    let session = build(
        mapped(domain.funding(DeviceKey::HOST).unwrap()),
        envelope(&domain).0,
    )
    .unwrap();
    unsafe { counts(calls.as_mut_ptr()) };
    assert_eq!(calls, [1, 1, 1]);
    let direct = session
        .resident_program()
        .unwrap()
        .prepare(&[PluginOutputDisposition::Host])
        .unwrap();
    drop(session);
    assert!(manager.process_used(Tier::Host) >= 64 + 128);
    drop(direct);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn device_resources_reach_both_sides_of_a_split() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "scoped-device-split",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path, "scoped");
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books) = host(&manager);
    let (resources, _) = envelope(cpu.resource_domain().unwrap());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu)
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let (mut graph, _) = deferred_device_graph();
    let middle = graph.outputs()[0];
    let z = graph.create_named_value("z", DataType::Float32, static_shape([1]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(middle)], vec![z]));
    graph.set_outputs(vec![z]);
    let built = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(device)
        .execution_resources(resources.clone())
        .build();
    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut session = built.unwrap();
        assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 2);
        let host = session.exec.native_regions().next().unwrap();
        assert!(Arc::ptr_eq(host.execution_resources().unwrap(), &resources));
        let failed = Tensor::from_f32(&[1], &[-1.]).unwrap();
        let error = session.run(&[("x", &failed)]).unwrap_err();
        assert!(
            error.to_string().contains("failed after enqueue"),
            "{error}"
        );
        // The failed submission was fenced. Retry the same program and scopes.
        for (value, expected) in [(-3., 0.), (6., 7.)] {
            let x = Tensor::from_f32(&[1], &[value]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [expected]
            );
        }
        assert_eq!(stats()[3], 1);
    } else {
        assert!(matches!(
            built,
            Err(SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
            ))
        ));
        assert_eq!(stats()[3], 0);
    }
    drop(resources);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn private_if_calls_retain_only_their_own_prepared_resources() {
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books, buffers) = host_with_buffers(&manager, 1 << 20);
    let graph = private_if_with_calls();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut first = grouped_host_compiler(&graph, &[]);
    first.inner = Arc::into_inner(cpu.fork_for_native_execution().unwrap()).unwrap();
    let first = Arc::new(first);
    let owner: Arc<dyn ExecutionProvider> = Arc::new(
        Arc::into_inner(cpu)
            .unwrap()
            .with_host_region_compiler(caller_bound_compiler(&weights, limits)),
    );
    let build = || {
        let (resources, _) = envelope(owner.resource_domain().unwrap());
        let session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(first.clone()).then(owner.clone()),
            false,
            true,
            None,
            Some(resources.clone()),
            &limits,
        )
        .unwrap();
        assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
        let cover = &session.routing().unwrap().program.plan;
        assert!(cover.is_compiled_host_cover());
        assert_eq!(cover.partitions.len(), 1);
        assert_eq!(cover.partitions[0].ep, EpId(1));
        let region = session.native_regions().next().unwrap();
        assert!(Arc::ptr_eq(
            region.execution_resources().unwrap(),
            &resources
        ));
        (session, Arc::downgrade(&resources))
    };
    let (mut a, a_scope) = build();
    let (mut b, b_scope) = build();
    assert!(!a_scope.ptr_eq(&b_scope));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let run = |session: &mut SessionPlan, flag| {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[flag]).unwrap();
        session
            .run(&[("x", &x), ("condition", &condition)])
            .unwrap()[0]
            .to_vec_f32()
    };
    assert_eq!(run(&mut a, 1), [1., 0., 10., 0.]);
    assert_eq!(run(&mut b, 0), [-1., 0., -10., 0.]);
    drop(a);
    assert!(a_scope.upgrade().is_none());
    assert!(b_scope.upgrade().is_some());
    assert_eq!(run(&mut b, 1), [1., 0., 10., 0.]);
    drop(b);
    assert!(b_scope.upgrade().is_none());
    buffers.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn scoped_host_forks_preserve_the_registered_owner_in_ordered_and_pinned_plans() {
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books, buffers) = host_with_buffers(&manager, 1 << 20);
    let (resources, _) = envelope(cpu.resource_domain().unwrap());
    let mut graph = build_chain(&["Neg", "Relu"]);
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    graph.set_opset_import("fixture.relu", 1);
    graph.node_mut(relu).set_domain("fixture.relu");
    let mut peer = grouped_host_compiler(&graph, &[relu]);
    peer.inner = Arc::into_inner(cpu.fork_for_native_execution().unwrap()).unwrap();
    peer.compiled_host_source_domain = Some("fixture.relu");
    let peer = Arc::new(peer);
    let owner: Arc<dyn ExecutionProvider> = cpu.clone();
    let order = crate::ExecutionProviderOrder::new(owner.clone()).then(peer.clone());
    let store = weights();
    let check = |plan: &mut SessionPlan| {
        assert!(Arc::ptr_eq(plan.allocation_provider(), &owner));
        let routing = plan.routing().unwrap();
        let cover = &routing.program.plan;
        assert!(cover.is_compiled_host_cover());
        assert_eq!(
            cover.node_placement,
            HashMap::from([(neg, EpId(0)), (relu, EpId(1))])
        );
        assert_eq!(cover.host_compiler_forks.len(), 1);
        let issuer = cover.host_execution_provider(EpId(0), &owner).unwrap();
        assert!(!Arc::ptr_eq(issuer, &owner));
        assert!(Arc::ptr_eq(issuer, &routing.program.providers[&EpId(0)]));
        assert!(owner.host_region_compiler().is_none());
        for region in plan.native_regions() {
            assert!(Arc::ptr_eq(
                region.execution_resources().unwrap(),
                &resources
            ));
        }
        for (input, expected) in [
            ([-1., 2., -3., 4.], [1., 0., 3., 0.]),
            ([5., -6., 7., -8.], [0., 6., 0., 8.]),
        ] {
            let x = Tensor::from_f32(&[4], &input).unwrap();
            assert_eq!(plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), expected);
        }
    };
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let mut ordered = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        store.clone(),
        order.clone(),
        false,
        true,
        None,
        Some(resources.clone()),
        &Default::default(),
    )
    .unwrap();
    check(&mut ordered);
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    let controlled = |resources| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), store.clone())
            .execution_providers(order.clone())
            .execution_resources(resources)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0))
                    .pin_region(crate::RegionSelector::Nodes([relu].into()), EpId(1)),
            )
            .build()
    };
    let foreign = Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), vec![]).unwrap());
    assert!(controlled(foreign).is_err());
    assert_eq!(peer.compiled_host_claims.lock().unwrap().len(), 1);
    let scored = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let pinned = controlled(resources.clone());
    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut pinned = pinned.unwrap();
        check(&mut pinned.exec);
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), scored);
        assert_eq!(peer.compiled_host_claims.lock().unwrap().len(), 2);
    } else {
        assert!(pinned.is_err());
    }
    drop(ordered);
    drop(resources);
    buffers.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn scoped_host_forks_finish_with_the_configured_cpu_and_reject_a_foreign_issuer() {
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books, buffers) = host_with_buffers(&manager, 1 << 20);
    let graph = build_chain(&["Neg", "Abs", "Relu"]);
    let [neg, abs, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let (resources, _) = envelope(cpu.resource_domain().unwrap());
    let mut head = grouped_host_compiler(&graph, &[neg]);
    head.inner = Arc::into_inner(cpu.fork_for_native_execution().unwrap()).unwrap();
    let head = Arc::new(head);
    let fallback: Arc<dyn ExecutionProvider> = cpu.clone();
    let build = |issuer: Arc<dyn ExecutionProvider>| {
        let mut middle = AcceleratorEp::new(vec!["Abs"]);
        middle.inner = Arc::into_inner(cpu.fork_for_native_execution().unwrap()).unwrap();
        middle.device = DeviceId::cpu();
        middle.legacy_optimizer_decline = Some("fixture supports only a region");
        middle.host_compiler_forks = Some(Arc::default());
        middle.host_compiler_fork_result = Some(issuer);
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(head.clone()).then(Arc::new(middle)),
            false,
            true,
            Some(fallback.clone()),
            Some(resources.clone()),
            &Default::default(),
        )
    };
    let foreign = Arc::new(grouped_host_compiler(&graph, &[abs]));
    let err = build(foreign.clone())
        .err()
        .expect("a fork cannot replace the model allocator");
    assert!(
        err.to_string().contains("changed the resource domain"),
        "{err}"
    );
    assert!(
        foreign
            .host_search_events
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    assert!(head.compiled_host_claims.lock().unwrap().is_empty());
    let mut issuer = grouped_host_compiler(&graph, &[abs]);
    issuer.inner = Arc::into_inner(cpu.fork_for_native_execution().unwrap()).unwrap();
    let mut session = build(Arc::new(issuer)).unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(neg, EpId(0)), (abs, EpId(1)), (relu, EpId(2))])
    );
    assert_eq!(plan.host_compiler_forks.len(), 2);
    for region in session.native_regions() {
        assert!(Arc::ptr_eq(
            region.execution_resources().unwrap(),
            &resources
        ));
    }
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 2., 3., 4.]
    );
    drop(session);
    drop(resources);
    buffers.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn host_resources_survive_compiled_cpu_split_and_reject_rebinding() {
    use crate::plugin_interop::{NativePluginSpec, PluginPlacement};
    let (_dir, path) = crate::plugin_provider::domain_tests::device_fixture("scoped-host-offer");
    // SAFETY: both callbacks read counters from this pinned fixture.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let seen =
        unsafe { image.get::<unsafe extern "C" fn() -> u64>(b"fixture_scope_identity\0") }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books) = host(&manager);
    let domain = cpu.resource_domain().unwrap().clone();
    let plugin = Arc::new(
        crate::PluginExecutionProvider::new(
            NativePluginSpec::host(
                path,
                Some("host-scoped-add".into()),
                "fixture",
                "cpu",
                Default::default(),
                PluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, bias, sum, y] = ["x", "bias", "sum", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x, bias]);
    graph.set_outputs(vec![y]);
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![sum],
    ));
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
    let store = weights();
    let build = |graph, resources| {
        crate::session_build::build_ordered_with_mode(
            graph,
            store.clone(),
            crate::ExecutionProviderOrder::new(plugin.clone()),
            false,
            true,
            Some(cpu.clone()),
            resources,
            &Default::default(),
        )
    };
    let foreign = Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), vec![]).unwrap());
    let err = build(graph.clone(), Some(foreign))
        .err()
        .expect("foreign resources must fail");
    assert!(err.to_string().contains("different model domains"), "{err}");
    let mut calls = [0; 3];
    unsafe { counts(calls.as_mut_ptr()) };
    assert_eq!(calls, [0; 3]);
    let (resources, identity) = envelope(&domain);
    let mut plan = build(graph.clone(), Some(resources.clone())).unwrap();
    let Some(execution) = plan.routing() else {
        panic!("prepared plugin and CPU regions must share the source plan");
    };
    assert_eq!(execution.compiled_host_partition_count(), 2);
    assert!(execution.program.plan.transfers.is_empty());
    let mut regions = plan.native_regions();
    let compiled = regions.next().unwrap();
    let program = compiled.graph().clone();
    for region in std::iter::once(compiled).chain(regions) {
        assert!(Arc::ptr_eq(
            region.execution_resources().unwrap(),
            &resources
        ));
    }
    for replacement in [None, Some(envelope(&domain).0)] {
        let err = build(program.clone(), replacement)
            .err()
            .expect("a retained artifact cannot change resources");
        assert!(
            err.to_string()
                .contains("original prepared resource envelope"),
            "{err}"
        );
    }
    drop(program);
    let bias = Tensor::from_f32(&[2], &[3., 2.]).unwrap();
    for (input, expected) in [([-5., 4.], [0., 6.]), ([5., -4.], [8., 0.])] {
        let x = Tensor::from_f32(&[2], &input).unwrap();
        assert_eq!(
            plan.run(&[("x", &x), ("bias", &bias)]).unwrap()[0].to_vec_f32(),
            expected
        );
        assert_eq!(unsafe { seen() }, identity);
    }
    unsafe { counts(calls.as_mut_ptr()) };
    assert_eq!(calls[2], 1);
    drop(plan);
    drop(resources);

    let constant = graph.create_named_value("constant", DataType::Float32, static_shape([2]));
    graph.set_initializer(constant, inline_f32(&[2], &[10., 20.]));
    graph.set_outputs(vec![y, x, constant, y]);

    let limits = OnnxLoadLimits::default();
    let primary: Arc<dyn ExecutionProvider> = plugin.clone();
    let cpu_owner: Arc<dyn ExecutionProvider> = cpu.clone();
    let compiled_cpu = crate::session_build::compiled_host_fallback(&cpu_owner, &store, &limits)
        .unwrap()
        .unwrap();
    drop(cpu_owner);
    let discover = |candidates| {
        HostRegionOffers::query(&graph, store.clone(), None, candidates, &limits).unwrap()
    };
    let host_candidate = EpCandidate::from_provider(EpId(0), primary.clone());
    let ungoverned = EpCandidate::from_provider(EpId(2), linked_compile_only_cpu(&store, limits));
    let snapshot = discover(vec![
        host_candidate.clone(),
        EpCandidate::from_provider(EpId(1), compiled_cpu),
        ungoverned.clone(),
    ]);
    let select = |snapshot: &HostRegionOffers, cpu| {
        snapshot
            .search(
                PlacementCostModel::new(),
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([add].into()), EpId(0))
                    .pin_region(crate::RegionSelector::Nodes([relu].into()), cpu),
                |_| Ok(true),
            )
            .unwrap()
    };
    let foreign = Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), vec![]).unwrap());
    let error = select(&snapshot, EpId(1))
        .into_session_with_resources(foreign)
        .err()
        .expect("reject a foreign cover scope");
    assert!(
        error.to_string().contains("different model domains"),
        "{error}"
    );
    let incompatible = discover(vec![host_candidate, ungoverned]);
    let error = select(&incompatible, EpId(2))
        .into_session_with_resources(envelope(&domain).0)
        .err()
        .expect("reject a later participant without the model domain");
    assert!(
        error
            .to_string()
            .contains("cpu_ep' has no governed model domain"),
        "{error}"
    );
    drop(incompatible);
    unsafe { counts(calls.as_mut_ptr()) };
    assert_eq!(
        calls[2], 1,
        "foreign resources must fail before compiling an accepted offer"
    );

    let (resources, identity) = envelope(&domain);
    let retained = Arc::downgrade(&resources);
    let mut selected = select(&snapshot, EpId(1))
        .into_session_with_resources(resources)
        .unwrap();
    drop(snapshot);
    assert!(Arc::ptr_eq(selected.exec.allocation_provider(), &primary));
    let scoped = retained
        .upgrade()
        .expect("the selected session owns the scope");
    for region in selected.exec.native_regions() {
        assert!(Arc::ptr_eq(region.execution_resources().unwrap(), &scoped));
    }
    drop(scoped);
    let binding = selected
        .host_tensor_allocator()
        .unwrap()
        .from_f32(&[2], &[0., 0.])
        .unwrap()
        .managed_allocation_identity()
        .unwrap()
        .binding();
    let input = Tensor::from_f32(&[2], &[5., -4.]).unwrap();
    for outputs in [
        selected.run(&[("x", &input), ("bias", &bias)]).unwrap(),
        selected
            .run_host_inputs(&[
                ("x", input.borrow_host().unwrap()),
                ("bias", bias.borrow_host().unwrap()),
            ])
            .unwrap(),
    ] {
        assert_eq!(
            outputs.iter().map(Tensor::to_vec_f32).collect::<Vec<_>>(),
            [vec![8., 0.], vec![5., -4.], vec![10., 20.], vec![8., 0.],]
        );
        for copy in &outputs[1..] {
            assert_eq!(
                copy.managed_allocation_identity().unwrap().binding(),
                binding
            );
        }
    }
    assert_eq!(unsafe { seen() }, identity);
    unsafe { counts(calls.as_mut_ptr()) };
    assert_eq!(calls[2], 2);
    drop(selected);
    assert!(retained.upgrade().is_none());
    if crate::session_build::hetero_placement_env_enabled(true) {
        let z = graph.create_named_value("z", DataType::Float32, static_shape([2]));
        let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![z]));
        graph.set_outputs(vec![z]);
        let mut foreign = AcceleratorEp::new(vec!["Relu"]);
        let paths = ModelPathLog::default();
        foreign.host_model_paths = Some(paths.clone());
        let order = crate::ExecutionProviderOrder::new(primary.clone())
            .then(Arc::new(foreign))
            .then(cpu.clone());
        let (resources, identity) = envelope(&domain);
        let builder = || {
            crate::InferenceSession::builder()
                .model_graph(graph.clone(), store.clone())
                .execution_providers(order.clone())
                .execution_resources(resources.clone())
                .compiled_host_placement(|_| Ok(true))
        };
        let controls =
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([add].into()), EpId(0));
        let Err(error) = builder()
            .placement_control(
                controls
                    .clone()
                    .pin_region(crate::RegionSelector::Nodes([relu].into()), EpId(1)),
            )
            .build()
        else {
            panic!("a pin to an incompatible domain must not compile");
        };
        assert!(error.to_string().contains("EpId(1)"), "{error}");
        assert!(
            error.to_string().contains("no governed model domain"),
            "{error}"
        );
        unsafe { counts(calls.as_mut_ptr()) };
        assert_eq!(calls[2], 2);
        let mut session = builder().placement_control(controls).build().unwrap();
        assert!(
            session
                .lowered_cover_cost()
                .unwrap()
                .regions
                .iter()
                .all(Option::is_none)
        );
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.partitions.len(), 2);
        assert_eq!(plan.partitions[1].ep, EpId(2));
        assert_eq!(plan.partitions[1].nodes, [relu, neg]);
        assert!(
            paths.lock().unwrap().is_empty(),
            "the incompatible provider must not shape the cover"
        );
        assert_eq!(
            session.run(&[("x", &input), ("bias", &bias)]).unwrap()[0].to_vec_f32(),
            [-8., 0.]
        );
        assert_eq!(unsafe { seen() }, identity);
        drop(session);

        // A compile-only plugin context permits an exact Add pin. Supply
        // the ordinary CPU separately to compile the remaining source.
        let (prepared, expected_scope) = envelope(&domain);
        assert_ne!(unsafe { seen() }, expected_scope);
        let context = scoped_compiler(cpu.fork_for_native_execution().unwrap(), &store);
        let closed =
            Arc::new(crate::PluginExecutionProvider::new(plugin.spec().clone(), context).unwrap());
        let mut pinned = crate::InferenceSession::builder()
            .model_graph(graph.clone(), store.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(closed).then(cpu.clone()))
            .execution_resources(prepared)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([add].into()), EpId(0))
                    .pin_region(crate::RegionSelector::Nodes([relu, neg].into()), EpId(1)),
            )
            .build()
            .unwrap();
        let cover = pinned.heterogeneous_plan().unwrap();
        assert!(cover.is_compiled_host_cover());
        assert_eq!(cover.host_compiler_forks.len(), 1);
        assert_eq!(cover.node_placement[&relu], EpId(1));
        assert_eq!(
            pinned.run(&[("x", &input), ("bias", &bias)]).unwrap()[0].to_vec_f32(),
            [-8., 0.]
        );
        assert_eq!(unsafe { seen() }, expected_scope);
    }
    drop(primary);
    drop(plugin);
    drop(cpu);
    drop(domain);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn shared_device_workspace_keeps_one_physical_budget_until_the_last_binding() {
    use crate::plugin_interop::{
        PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::abi::{ForeignDeviceGovernor, GovernedDeviceMemory};
    let manager = ProcessMemoryManager::new().unwrap();
    let (cpu, books) = host(&manager);
    let domain = cpu.resource_domain().unwrap();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let grant = |class| funding.reserve(class, 4096).unwrap();
    assert!(
        GovernedDeviceMemory::from_shared_workspace(7, grant(ResourceClass::StepWorkspace))
            .is_err()
    );
    let memory =
        GovernedDeviceMemory::from_shared_workspace(7, grant(ResourceClass::SessionWorkspace))
            .unwrap();
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "shared-budget",
        "plugin_ordered_regions.c",
    );
    // SAFETY: the test owns the synchronous fixture and the matching authority.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            path,
            Some("ordered".into()),
            "ordered",
            DeviceType::Mlx,
            Default::default(),
            PluginDeviceFactory::Governed(memory.clone()),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    let foreign = host(&manager).0;
    let error = crate::PluginExecutionProvider::new(spec.clone(), foreign)
        .err()
        .expect("a foreign model must not spend the grant");
    assert!(
        error.to_string().contains("another model domain"),
        "{error}"
    );
    let plugin = Arc::new(crate::PluginExecutionProvider::new(spec, cpu).unwrap());
    let candidate = EpCandidate::from_provider(EpId(1), plugin);
    // SAFETY: the original memory owner remains live through retain.
    let producer = unsafe { ForeignDeviceGovernor::retain(&memory.abi()) }.unwrap();
    let binding = producer.reserve_binding(3072).unwrap();
    assert_eq!(
        candidate
            .clone()
            .with_memory_governor(books.as_ref())
            .remaining_device_bytes,
        Some(1024)
    );
    assert_eq!(
        candidate
            .clone()
            .with_remaining_device_bytes(17)
            .with_memory_governor(books.as_ref())
            .remaining_device_bytes,
        Some(17)
    );
    assert!(producer.reserve_binding(1025).is_err());
    let role = nxrt_memory_api::MemoryRole::Activation;
    let holder = nxrt_memory_governor::HolderId::new(1);
    assert!(
        producer
            .record_committed(Tier::Device, 1025, role, holder)
            .is_err()
    );
    let mut lease = producer
        .record_committed(Tier::Device, 1024, role, holder)
        .unwrap();
    assert!(lease.grow(1).is_err());
    assert_eq!(producer.used(Tier::Device), 4096);
    drop(lease);
    assert_eq!(producer.used(Tier::Device), 3072);
    assert_eq!(books.used(Tier::Device), 0);
    drop(candidate);
    drop(producer);
    drop(memory);
    assert_eq!(books.used(Tier::Host), 4096);
    assert_eq!(manager.process_used(Tier::Host), 4096);
    drop(binding);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires Metal, NXRT_MLX_PLUGIN_PATH, ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 and a fresh MLX trace"]
fn mlx_shared_workspace_funds_whole_and_mixed_device_regions() {
    use crate::plugin_interop::{
        PluginDeviceFactory, PluginDeviceGeometry, StrictDevicePluginSpec,
    };
    use nxrt_ep_api::abi::{GovernedDeviceMemory, PluginDeviceIo};
    let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH").unwrap();
    let manager = ProcessMemoryManager::new().unwrap();
    let weights = weights();
    let (cpu, books, buffers) = host_with_buffers(&manager, 32 << 20);
    assert!(cpu.host_region_compiler().is_none());
    let domain = cpu.resource_domain().unwrap();
    let funding = domain.funding(DeviceKey::HOST).unwrap();
    let scopes = crate::mlx_input_backing_tests::prepared_resources(&path, cpu.as_ref());
    assert_eq!(books.used(Tier::Host), 24 << 20);
    assert!(
        funding
            .reserve(ResourceClass::SessionWorkspace, 9 << 20)
            .is_err()
    );
    let grant = funding
        .reserve(ResourceClass::SessionWorkspace, 1 << 20)
        .unwrap();
    let memory = GovernedDeviceMemory::from_shared_workspace(0, grant).unwrap();
    // SAFETY: this runner selects the matching trusted MLX image. GPU 0
    // uses the host-funded Metal heaps and synchronous invocation fences.
    let spec = unsafe {
        StrictDevicePluginSpec::new(
            std::fs::canonicalize(&path).unwrap(),
            None,
            "mlx",
            DeviceType::Mlx,
            Default::default(),
            PluginDeviceFactory::Governed(memory),
            PluginDeviceGeometry::Static,
        )
    }
    .unwrap();
    let device = Arc::new(
        crate::PluginExecutionProvider::new(spec, cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let graph = build_chain(&["Neg", "Relu", "Neg"]);
    let [head, bridge, tail] = graph.topological_order().unwrap().try_into().unwrap();
    let build = || {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_resources(scopes.clone())
    };
    let mut whole = build().execution_provider(device.clone()).build().unwrap();
    let controlled = |control| {
        build()
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .placement_control(control)
            .build()
    };
    let mut planned_whole = controlled(PlacementControl::new()).unwrap();
    let mut host = controlled(PlacementControl::new().max_device_bytes(EpId(0), 1)).unwrap();
    assert!(
        host.placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover()
    );
    let mut exclusive = build()
        .execution_provider(device.clone())
        .placement_control(
            PlacementControl::new()
                .require_exclusive(EpId(0))
                .max_device_bytes(EpId(0), 1 << 20),
        )
        .build()
        .unwrap();
    let mut partial = controlled(
        PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(1))
            .max_device_bytes(EpId(0), 1 << 20),
    )
    .unwrap();
    assert!(
        controlled(
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([head, tail].into()), EpId(0))
                .max_device_bytes(EpId(0), 1)
        )
        .is_err()
    );
    let mut mixed = build()
        .execution_providers(crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()))
        .placement_control(
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([head, tail].into()), EpId(1))
                .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(0)),
        )
        .build()
        .unwrap();
    assert!(
        matches!(whole.heterogeneous_plan().unwrap().partitions.as_slice(), [one] if one.is_compiled_device())
    );
    assert!(
        matches!(mixed.heterogeneous_plan().unwrap().partitions.as_slice(), [a, b, c] if a.is_compiled_device() && b.device == DeviceId::cpu() && c.is_compiled_device())
    );
    assert!(
        matches!(planned_whole.heterogeneous_plan().unwrap().partitions.as_slice(), [one] if one.is_compiled_device())
    );
    assert_eq!(partial.heterogeneous_plan().unwrap().transfers.len(), 2);
    drop(scopes);
    drop(device);
    for x in [3.0, -2., 3.] {
        let input = Tensor::from_f32(&[4], &[x, -x, 1., -4.]).unwrap();
        for (session, regions) in [
            (&mut whole, 1),
            (&mut planned_whole, 1),
            (&mut exclusive, 1),
            (&mut host, 0),
            (&mut mixed, 2),
            (&mut partial, 2),
        ] {
            let (outputs, io) = PluginDeviceIo::measure(|| session.run(&[("x", &input)]).unwrap());
            assert_eq!(outputs[0].to_vec_f32(), [x.min(0.), (-x).min(0.), 0., -4.]);
            assert_eq!(
                (io.upload.calls, io.readback.calls, io.flush.calls),
                (regions, regions, regions)
            );
        }
    }
    drop(whole);
    drop(planned_whole);
    drop(exclusive);
    drop(host);
    drop(partial);
    buffers.trim_idle(u64::MAX).unwrap();
    assert!(books.used(Tier::Host) >= 25 << 20);
    drop(mixed);
    drop(cpu);
    buffers.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Device), 0);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}
