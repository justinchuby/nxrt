use super::*;

#[test]
fn partially_pinned_priority_recovery_uses_the_remaining_device_budget() {
    struct BudgetedHostOffers {
        native: nxrt_executor::NativeGraphCompiler,
        offer_count: usize,
    }

    fn offer_input_orders(
        claim: &mut SourceRegionClaim,
        start: usize,
        count: usize,
        offers: &mut Vec<SourceRegionClaim>,
    ) {
        if offers.len() == count {
            return;
        }
        if start == claim.input_values.len() {
            offers.push(claim.clone());
            return;
        }
        for i in start..claim.input_values.len() {
            claim.input_values.swap(start, i);
            offer_input_orders(claim, start + 1, count, offers);
            claim.input_values.swap(start, i);
        }
    }

    impl nxrt_ep_api::GraphKernelCompiler for BudgetedHostOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if !retained.is_empty() {
                return self
                    .native
                    .claim_host_regions(graph, leaf, retained, storage, scope);
            }
            let concat = graph
                .nodes()
                .values()
                .find(|node| node.op_type == "Concat")
                .unwrap();
            let mut claim = SourceRegionClaim {
                node_ids: vec![concat.id()],
                input_values: concat.input_values().collect(),
                output_values: concat.output_values().collect(),
                lowered_work: None,
            };
            let mut offers = Vec::new();
            // Distinct ordered boundaries force separate trials of the same
            // unexecutable Device complement without a large source graph.
            offer_input_orders(&mut claim, 0, self.offer_count, &mut offers);
            assert_eq!(offers.len(), self.offer_count);
            Ok(offers)
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: nxrt_ep_api::GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile(request, leaf, shapes, opset)
        }
    }

    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "partially-pinned-priority-device-budget",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "ordered");
    let (mut graph, writer) = deferred_device_graph();
    let deferred = graph.outputs()[0];
    let magnitude = graph.create_named_value("magnitude", DataType::Float32, static_shape([1]));
    let abs = graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(deferred)],
        vec![magnitude],
    ));
    let mut inputs = vec![Some(magnitude)];
    for name in ["a", "b", "c", "d"] {
        let value = graph.create_named_value(name, DataType::Float32, static_shape([1]));
        graph.add_input(value);
        inputs.push(Some(value));
    }
    let output = graph.create_named_value("joined", DataType::Float32, static_shape([5]));
    let mut concat = Node::new(NodeId(0), "Concat", inputs, vec![output]);
    concat.attributes.insert("axis".into(), Attribute::Int(0));
    let concat = graph.insert_node(concat);
    graph.set_outputs(vec![output]);
    let weights = weights();

    let before_raw = OPTIONAL_DEVICE_FIRST_PROBES.get();
    let before_host = HOST_FIRST_SPLIT_QUERIES.get();
    for probes_left in [1, 2] {
        let host = Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(BudgetedHostOffers {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        Default::default(),
                    ),
                    offer_count: crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES
                        - probes_left,
                })),
        );
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(host).then(device))
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([concat].into()), EpId(0)),
            )
            .build();
        if probes_left == 1 {
            let Err(error) = result else {
                panic!("recovery must not start with one Device probe remaining");
            };
            assert!(matches!(
                error,
                SessionError::UnsupportedOp { domain, op_type, .. }
                    if domain == "fixture" && op_type == "Deferred"
            ));
            assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before_raw);
            assert_eq!(stats()[3], 0);
            continue;
        }

        let mut session =
            result.expect("one raw query and one exact confirmation fit the remaining budget");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&writer], EpId(1));
        assert_eq!(plan.node_placement[&abs], EpId(0));
        assert_eq!(plan.node_placement[&concat], EpId(0));
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(plan.transfers[0].value, deferred);
        let feeds = [-5., 10., 20., 30., 40.].map(|v| Tensor::from_f32(&[1], &[v]).unwrap());
        let inputs: Vec<_> = ["x", "a", "b", "c", "d"].into_iter().zip(&feeds).collect();
        assert_eq!(
            session.run(&inputs).unwrap()[0].to_vec_f32(),
            [4., 10., 20., 30., 40.]
        );
        drop(session);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(stats()[3], 1);
    }
    assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before_raw + 1);
    assert_eq!(HOST_FIRST_SPLIT_QUERIES.get(), before_host + 2);
}

#[test]
fn priority_device_recovery_waits_for_later_host_first_offers() {
    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }

    struct RetainedRemainder {
        native: nxrt_executor::NativeGraphCompiler,
        unseeded_gap: [NodeId; 1],
    }

    impl nxrt_ep_api::GraphKernelCompiler for RetainedRemainder {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let gap = [self.unseeded_gap.as_slice()];
            let retained = if retained.is_empty() { &gap } else { retained };
            self.native
                .claim_host_regions(graph, leaf, retained, storage, scope)
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: nxrt_ep_api::GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile(request, leaf, shapes, opset)
        }
    }

    let (_release_dir, release_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priority-later-host-first-relu",
        "plugin_ordered_regions.c",
    );
    let (_neg_dir, neg_path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priority-later-host-first-neg",
        "plugin_ordered_regions.c",
    );
    let (release, release_ledger, release_stats) =
        deferred_region_provider(release_path, "priced-relu");
    let (negating, neg_ledger, neg_stats) = deferred_region_provider(neg_path, "negating");
    let mut graph = build_chain(&["Relu", "Neg", "Abs"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let [relu, neg, abs] = graph.topological_order().unwrap().try_into().unwrap();
    let weights = weights();
    let host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(RetainedRemainder {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                unseeded_gap: [neg],
            })),
    );
    let device = |fixture: &crate::PluginExecutionProvider| {
        Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        )
    };
    let order = crate::ExecutionProviderOrder::new(host.clone())
        .then(device(&release))
        .then(device(&negating));
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    for (run, control) in [
        PlacementControl::new(),
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([abs].into()), EpId(0)),
    ]
    .into_iter()
    .enumerate()
    {
        let before = OPTIONAL_DEVICE_FIRST_PROBES.get();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
            .expect("the later Device admits the Host-first remainder");
        assert_eq!(OPTIONAL_DEVICE_FIRST_PROBES.get(), before);
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&relu], EpId(0));
        assert_eq!(plan.node_placement[&neg], EpId(2));
        assert_eq!(plan.node_placement[&abs], EpId(0));
        assert_eq!((release_stats()[3], neg_stats()[3]), (0, run + 1));
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);
        drop(session);
        assert_eq!(release_ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(neg_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
fn closed_device_preferences_rank_attention_covers_without_singleton_probes() {
    use crate::KvPlacementPreference::{Auto, DeviceStatic, HostDynamic};
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "attention-cover-policy",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "single-token-attention");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 23);
    let [q, k, v, y] = ["q", "k", "v", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1, 1, 1, 1])));
    graph.set_inputs(vec![q, k, v]);
    let attn = graph.insert_node(Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v)],
        vec![y],
    ));
    graph.set_outputs(vec![y]);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let device_policy = PlacementControl::new().kv_placement(DeviceStatic);
    let host_policy = PlacementControl::new().kv_placement(HostDynamic);
    let phase = |kv| {
        device_policy
            .clone()
            .phase_override(
                crate::PhaseKind::Decode,
                crate::PhasePlacementOverride {
                    kv_placement: Some(kv),
                    ..Default::default()
                },
            )
            .phase(crate::ExecutionPhase::Decode { batch_size: 1 })
    };
    for (device_first, control, on_device) in [
        (false, device_policy.clone(), true),
        (true, host_policy, false),
        (true, phase(HostDynamic), false),
        (false, phase(Auto), false),
        (
            false,
            device_policy.clone().max_device_bytes(EpId(1), 1),
            false,
        ),
        (
            false,
            device_policy
                .clone()
                .pin_region(crate::RegionSelector::Nodes([attn].into()), EpId(0)),
            false,
        ),
        (
            true,
            PlacementControl::new().latency_vs_memory_bias(0.0),
            false,
        ),
    ] {
        let order = if device_first {
            crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone())
        };
        let start = stats()[3];
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(control.clone())
            .build()
            .unwrap_or_else(|err| panic!("{control:?}: {err}"));
        let plan = session.placement_plan().unwrap();
        let ep = EpId(u32::from(device_first != on_device));
        assert_eq!(plan.heterogeneous.node_placement[&attn], ep, "{control:?}");
        assert_eq!(plan.heterogeneous.has_compiled_device_regions(), on_device);
        assert_eq!(stats()[3] - start, usize::from(on_device));
        assert!(!plan.selected_by_region_cost);
        let actual = if on_device {
            DeviceId::new(DeviceType::Custom(42), 7)
        } else {
            DeviceId::cpu()
        };
        assert_eq!(plan.ep_summaries[ep.0 as usize].device, actual);
        assert_eq!(plan.partitions[0].device, actual);
        if control.latency_vs_memory_bias == 0.0 {
            assert!(matches!(
                plan.partitions[0].rationale,
                crate::PlacementRationale::DeviceMemoryPreference {
                    device_bytes: 0,
                    ..
                }
            ));
        }
        assert!(plan.heterogeneous.transfers.is_empty());
        let tensor = |value| Tensor::from_f32(&[1, 1, 1, 1], &[value]).unwrap();
        let (q, k) = (tensor(0.25), tensor(-0.5));
        for value in [7.0, -3.0] {
            let v = tensor(value);
            let outputs = session.run(&[("q", &q), ("k", &k), ("v", &v)]).unwrap();
            assert_eq!(outputs[0].to_vec_f32(), [value]);
        }
    }
    let output = graph.create_named_value("z", DataType::Float32, static_shape([1, 1, 1, 1]));
    let tail = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![output]));
    graph.set_outputs(vec![output]);
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    let policy = device_policy.pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(0));
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(crate::ExecutionProviderOrder::new(cpu).then(device))
        .placement_control(policy)
        .build()
        .unwrap();
    let plan = session.placement_plan().unwrap();
    let owners = &plan.heterogeneous.node_placement;
    assert_eq!(owners[&tail], EpId(0));
    assert_eq!(owners[&attn], if mixed { EpId(1) } else { EpId(0) });
    assert_eq!(plan.heterogeneous.transfers.len(), usize::from(mixed));
    if mixed {
        assert!(matches!(
            plan.partitions[0].rationale,
            crate::PlacementRationale::KvPlacementPolicy {
                preference: DeviceStatic
            }
        ));
        assert!(matches!(
            plan.partitions[1].rationale,
            crate::PlacementRationale::PinnedByCaller { .. }
        ));
    }
    let tensor = |value| Tensor::from_f32(&[1, 1, 1, 1], &[value]).unwrap();
    let (q, k) = (tensor(0.25), tensor(-0.5));
    for value in [7.0f32, -3.0] {
        let v = tensor(value);
        let outputs = session.run(&[("q", &q), ("k", &k), ("v", &v)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [value.max(0.0)]);
    }
    drop(session);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
pub(super) fn unpinned_device_host_placement_can_select_a_calibrated_whole_cover() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priced-unpinned-device-host",
        "plugin_ordered_regions.c",
    );
    // SAFETY: this test owns the fixture; the callback fills three counters
    // and does not retain the pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let capability_calls = || {
        let mut result = [0; 3];
        unsafe { counts(result.as_mut_ptr()) };
        result[1]
    };
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let (incomplete, model) = relu_cover_calibration();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (calibration, on_device) in [(incomplete, false), (model.clone(), true)] {
        let compiled_before = stats()[3];
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone()),
            )
            .placement_cost_model(calibration)
            .placement_control(PlacementControl::new())
            .build();
        let mut session = result.expect("the unpinned cohort can choose a complete region");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        let [part] = plan.partitions.as_slice() else {
            panic!("expected one compiled whole region");
        };
        assert_eq!(part.ep, EpId(u32::from(on_device)));
        assert_eq!(part.is_compiled_device(), on_device);
        assert!(plan.transfers.is_empty());
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(report.selected_by_region_cost, on_device);
        assert_eq!(
            report.public_device_copies.len(),
            if on_device { 2 } else { 0 }
        );
        let x = Tensor::from_f32(&[1], &[3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);
        drop(session);
        assert_eq!(stats()[3] - compiled_before, usize::from(on_device));
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    for device_first in [false, true] {
        let before_caps = capability_calls();
        let before_compile = stats()[3];
        let order = if device_first {
            crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone()).then(device.clone())
        };
        let builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new());
        let session = builder
            .build()
            .expect("without cost comparison, the first valid closed cover still runs");
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.has_compiled_device_regions(), device_first);
        assert_eq!(plan.is_compiled_host_cover(), !device_first);
        assert!(!session.placement_plan().unwrap().selected_by_region_cost);
        if !device_first {
            assert_eq!(capability_calls(), before_caps);
        }
        assert_eq!(stats()[3] - before_compile, usize::from(device_first));
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn automatic_device_discovery_rejects_a_cyclic_raw_cut_before_geometry() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "automatic-device-cyclic-raw-cut",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: the matching fixture owns this synchronous no-argument hook.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_neg_pair\0")
            .unwrap()();
    }
    let mut graph = build_chain(&["Neg", "Relu", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let intermediate = graph.node(nodes[0]).output_values().next().unwrap();
    let extent = graph.intern_symbol("private_width");
    graph.value_mut(intermediate).set_shape(vec![extent.into()]);
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let result = plugin.automatic_device_offers(
        &graph,
        &resolver,
        None,
        DeviceCoverPolicy::SuppliedHostCompiler,
        true,
        crate::plugin_provider::WholeDeviceAdmission::Probe,
    );
    assert!(
        matches!(&result, Err(EpError::KernelFailed(reason))
            if reason.contains("Device source proposals form a cycle")),
        "an invalid raw cut must fail even when its symbolic port would be filtered out"
    );
    assert_eq!(stats()[3], 0);
}

#[test]
fn device_first_proposals_distinguish_no_claim_from_a_malformed_empty_claim() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "device-first-empty-claim",
        "plugin_ordered_regions.c",
    );
    let (plugin, _, stats) = deferred_region_provider(path.clone(), "negating");
    let graph = build_chain(&["Relu"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let weights = weights();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let discover = || {
        let (_, claims) = plugin.source_device_candidates(&graph, &resolver, None)?;
        checked_device_proposal_members(&ports, plugin.name(), &claims)
    };
    assert!(discover().unwrap().is_empty());
    // SAFETY: this test owns the image and enables its synchronous fixture mode.
    unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_empty_claim\0")
            .unwrap()();
    }
    assert!(matches!(
        discover(),
        Err(SessionError::Ep(EpError::KernelFailed(reason)))
            if reason.contains("strict Device capability claim #0 is empty")
    ));
    assert_eq!(stats()[3], 0);
}

#[test]
fn pinned_trial_reuses_device_confirmation_without_losing_a_host_completion() {
    use std::sync::atomic::AtomicBool;

    struct HostOffers(Arc<AtomicBool>);

    impl nxrt_ep_api::GraphKernelCompiler for HostOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            _: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            _: nxrt_ep_api::TensorBodyOutputStorage,
            _: nxrt_ep_api::GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let cache = GraphViewCache::build(graph)?;
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let nodes: Vec<_> = view.nodes().collect();
            let members = |range: &[nxrt_ir::NodeIndex]| {
                SourceRegionClaim::from_membership(&view, range, |node| range.contains(&node))
            };
            Ok(match retained {
                [[_]] => {
                    let mut offers = vec![members(&nodes[2..3]), members(&nodes[3..])];
                    if self.0.load(Ordering::Relaxed) {
                        offers.push(members(&nodes[2..]));
                    }
                    offers
                }
                [[_, _]] => vec![members(&nodes[2..])],
                _ => panic!("expected the Device pin or the confirmed Device cut"),
            })
        }

        fn compile(
            &self,
            _: nxrt_ep_api::GraphKernelRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &[Vec<usize>],
            _: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("offer discovery must not compile")
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-device-confirmation-reuse",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the image, and these callbacks access only fixture counters.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_neg_pair\0")
            .unwrap()();
    }
    let confirmations = unsafe {
        image.get::<unsafe extern "C" fn() -> usize>(b"fixture_neg_pair_confirmations\0")
    }
    .unwrap();
    let extra_host_offer = Arc::new(AtomicBool::new(false));
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(HostOffers(extra_host_offer.clone()))),
    );
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: cpu.clone(),
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu)
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        ),
    };
    let graph = Arc::new(build_chain(&["Neg", "Neg", "Relu", "Abs"]));
    let [a, b, c, d] = graph.topological_order().unwrap().try_into().unwrap();
    let owners = HashMap::from([(a, device.ep), (c, host.ep), (d, host.ep)]);
    let limits = OnnxLoadLimits::default();
    let search = |remaining: &mut usize| {
        let mut covers = Vec::new();
        SessionPlan::visit_pinned_device_host_covers(
            &graph,
            &weights(),
            [&host, &device],
            None,
            PinnedDeviceHostAssignment::Trial {
                owners: &owners,
                order: DeviceHostTrialOrder::HostThenDevice,
            },
            &DeviceBuild {
                shared_weights: None,
                limits: &limits,
                model_path: None,
                preparation: crate::PreparationOptions::Fixed,
                log_growing_symbols: false,
                resources: None,
            },
            remaining,
            |_, _| true,
            |plan| {
                covers.push(
                    plan.partitions
                        .into_iter()
                        .map(|part| part.nodes)
                        .collect::<Vec<_>>(),
                );
                Ok(true)
            },
        )
        .unwrap();
        covers
    };
    let budget = crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES;
    let mut remaining = budget;
    let covers = search(&mut remaining);
    assert_eq!(
        covers,
        [
            vec![vec![a, b], vec![c], vec![d]],
            vec![vec![a, b], vec![c, d]]
        ]
    );
    assert_eq!(unsafe { confirmations() }, 1);
    // Both Host-first alternatives leave the same Device complement.
    // Both Host-first and raw recovery can reuse the same declined cut.
    extra_host_offer.store(true, Ordering::Relaxed);
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_neg_pair_only_on_source\0")
            .unwrap()();
    }
    let before = unsafe { confirmations() };
    remaining = budget;
    assert!(search(&mut remaining).is_empty());
    assert_eq!(
        unsafe { confirmations() } - before,
        1,
        "only one confirmation of the declined cut across Host-first and raw discovery"
    );
    assert_eq!(remaining, budget - 2);
    assert_eq!(stats()[3], 0);
}

#[test]
fn rejected_host_first_cover_does_not_skip_device_first_discovery() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "unpinned-rejected-host-first-cover",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the image and changes only its proposal mode.
    let _image = unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
        image
    };
    let graph = Arc::new(build_chain(&["Neg", "Relu", "Neg"]));
    let cache = GraphViewCache::build(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let bridge = view.nodes().nth(1).unwrap();
    let offer = SourceRegionClaim::from_membership(&view, &[bridge], |node| node == bridge);
    let mut cpu = AcceleratorEp::new(vec!["Relu"]);
    cpu.device = DeviceId::cpu();
    cpu.host_model_paths = Some(ModelPathLog::default());
    cpu.host_offers = Some(vec![offer.clone()]);
    cpu.host_retained_offers = Some(vec![offer]);
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(cpu);
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: cpu.clone(),
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu)
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        ),
    };
    let before = OPTIONAL_DEVICE_FIRST_PROBES.get();
    let mut visits = 0;
    let mut remaining = crate::plugin_provider::MAX_OPTIONAL_DEVICE_REGION_PROBES;
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights(),
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &HashMap::new(),
            order: DeviceHostTrialOrder::HostThenDevice,
        },
        &DeviceBuild {
            shared_weights: None,
            limits: &OnnxLoadLimits::default(),
            model_path: None,
            preparation: crate::PreparationOptions::Fixed,
            log_growing_symbols: false,
            resources: None,
        },
        &mut remaining,
        |_, _| true,
        |_| {
            visits += 1;
            Ok(DeviceCoverVisit::Decline)
        },
    )
    .unwrap();
    assert_eq!(
        OPTIONAL_DEVICE_FIRST_PROBES.get() - before,
        1,
        "a modeled rejection is not an admitted Host-first cover"
    );
    assert_eq!(visits, 1, "do not revisit the identical rejected cover");
    assert_eq!(stats()[3], 0);
}

#[test]
fn raw_recovery_probes_untried_cuts_after_a_host_first_decline() {
    check_raw_recovery_after_a_host_first_decline(false);
}

#[test]
fn raw_recovery_keeps_confirmed_cuts_before_a_host_first_decline() {
    check_raw_recovery_after_a_host_first_decline(true);
}

fn check_raw_recovery_after_a_host_first_decline(accepted_first: bool) {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "known-declined-device-cut",
        "plugin_ordered_regions.c",
    );
    let (fixture, _, stats) = deferred_region_provider(path.clone(), "negating");
    // SAFETY: this test owns the fixture and these hooks match its C ABI.
    let image = unsafe { libloading::Library::new(&path).unwrap() };
    unsafe {
        image
            .get::<unsafe extern "C" fn()>(b"fixture_offer_all_profile_nodes\0")
            .unwrap()();
        image
            .get::<unsafe extern "C" fn(u8)>(b"fixture_decline_raw_only_node\0")
            .unwrap()(0);
    }
    let counts =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let count = || {
        let mut stats = [0; 3];
        unsafe { counts(stats.as_mut_ptr()) };
        stats
    };

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, z, y, positive, result] = ["x", "z", "y", "positive", "result"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.set_inputs(vec![x, z]);
    graph.set_outputs(vec![y, result]);
    let mut raw_only = Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]);
    raw_only.name = "raw_only".into();
    let supported = Node::new(NodeId(0), "Neg", vec![Some(z)], vec![positive]);
    let (accepted, declined) = if accepted_first {
        let accepted = graph.insert_node(supported);
        (accepted, graph.insert_node(raw_only))
    } else {
        let declined = graph.insert_node(raw_only);
        (graph.insert_node(supported), declined)
    };
    let tail = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(positive)],
        vec![result],
    ));
    assert_eq!(
        graph.topological_order().unwrap()[0],
        if accepted_first { accepted } else { declined }
    );
    let cache = GraphViewCache::build(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let claim = |node| {
        let index = view.node_index(node).unwrap();
        SourceRegionClaim::from_membership(&view, &[index], |id| id == index)
    };
    let mut host = AcceleratorEp::new(vec!["Neg", "Relu"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_offers = Some(vec![claim(tail)]);
    host.host_retained_offers = Some(vec![claim(tail), claim(declined)]);
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(host),
    };
    let device = ProviderPlacement {
        ep: EpId(1),
        provider: Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), host.provider.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        ),
    };
    let graph = Arc::new(graph);
    let mut remaining = 3;
    let mut cover = None;
    let before = count();
    SessionPlan::visit_pinned_device_host_covers(
        &graph,
        &weights(),
        [&host, &device],
        None,
        PinnedDeviceHostAssignment::Trial {
            owners: &HashMap::from([(tail, host.ep)]),
            order: DeviceHostTrialOrder::HostThenDevice,
        },
        &DeviceBuild {
            shared_weights: None,
            limits: &OnnxLoadLimits::default(),
            model_path: None,
            preparation: crate::PreparationOptions::Fixed,
            log_growing_symbols: false,
            resources: None,
        },
        &mut remaining,
        |_, _| true,
        |plan| {
            cover = Some(plan);
            Ok(false)
        },
    )
    .unwrap();
    let cover = cover.expect("raw recovery must finish within three optional probes");
    assert_eq!(cover.node_placement[&declined], host.ep);
    assert_eq!(cover.node_placement[&tail], host.ep);
    assert_eq!(cover.node_placement[&accepted], device.ep);
    assert_eq!(remaining, 0);
    let after = count();
    assert_eq!(
        std::array::from_fn(|i| after[i] - before[i]),
        if accepted_first { [2, 3, 0] } else { [3, 3, 0] },
        "reuse the accepted exact prefix, or refund and confirm the untried suffix"
    );
    assert_eq!(stats()[3], 0);
}

#[test]
fn governed_device_cover_compares_effective_capacity_without_a_caller_ceiling() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "cohort-effective-device-capacity",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = build_chain(&["Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let (_, model) = relu_cover_calibration();
    for (capacity, remaining, ceiling, expected) in [
        (8, 16, 8, EpId(1)),
        (7, 16, 7, EpId(0)),
        (16, 7, 7, EpId(0)),
    ] {
        let candidates = vec![
            EpCandidate::from_provider(EpId(0), cpu.clone()),
            EpCandidate::new(
                EpId(1),
                device.clone(),
                EpHardwareProfile::new("bounded Device").with_memory_capacity_bytes(capacity),
            )
            .with_remaining_device_bytes(remaining),
        ];
        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model.clone())
            .plan(&graph, Some(&weights), &limits)
            .expect("choose a complete cover using the tighter effective Device ceiling");
        let [region] = plan.heterogeneous.partitions.as_slice() else {
            panic!("the source has one whole region");
        };
        assert_eq!(region.ep, expected);
        assert_eq!(region.is_compiled_device(), expected == EpId(1));
        assert_eq!(plan.selected_by_region_cost, expected == EpId(1));
        assert_eq!(plan.ep_summaries[1].budget_bytes, Some(ceiling));
        assert_eq!(stats()[3], 0);
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
}

#[test]
pub(super) fn unpinned_governed_devices_keep_whole_cover_priority() {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let make_device = |label, profile| {
        let (dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
            label,
            "plugin_ordered_regions.c",
        );
        let (fixture, ledger, stats) = deferred_region_provider(path.clone(), profile);
        let device = Arc::new(
            crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
                .unwrap()
                .with_mixed_device_placement(0)
                .unwrap(),
        );
        (dir, path, device, ledger, stats)
    };
    let (_neg_dir, neg_path, neg, neg_ledger, neg_stats) =
        make_device("cohort-neg", "priced-negating");
    let (_relu_dir, _, relu, relu_ledger, relu_stats) = make_device("cohort-relu", "priced-relu");
    let mut graph = build_chain(&["Relu"]);
    for id in graph.values().keys().collect::<Vec<_>>() {
        graph.value_mut(id).set_shape(static_shape([1]));
    }
    let (_, model) = relu_cover_calibration();
    let whole_only_device =
        Arc::new(crate::PluginExecutionProvider::new(neg.spec().clone(), cpu.clone()).unwrap());
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (first_device, exclude_first, host_before_relu, calibrated, winner, on_device) in [
        (neg.clone(), false, false, false, EpId(1), true),
        (neg.clone(), false, true, false, EpId(1), false),
        (whole_only_device, true, false, false, EpId(1), true),
        (neg.clone(), false, true, true, EpId(2), true),
    ] {
        let compiled_before = relu_stats()[3];
        let order = crate::ExecutionProviderOrder::new(first_device);
        let order = if host_before_relu {
            order.then(cpu.clone()).then(relu.clone())
        } else {
            order.then(relu.clone()).then(cpu.clone())
        };
        let control = if exclude_first {
            PlacementControl::new().exclude_ep(EpId(0))
        } else {
            PlacementControl::new()
        };
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(control);
        if calibrated {
            builder = builder.placement_cost_model(model.clone());
        }
        let mut session = builder.build().expect("the cohort has a closed Relu cover");
        let plan = session.heterogeneous_plan().unwrap();
        let [part] = plan.partitions.as_slice() else {
            panic!("expected one compiled whole region");
        };
        assert_eq!(part.ep, winner);
        assert_eq!(part.is_compiled_device(), on_device);
        assert!(plan.transfers.is_empty());
        assert_eq!(
            session.placement_plan().unwrap().selected_by_region_cost,
            calibrated
        );
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(session);
        assert_eq!(neg_stats()[3], 0);
        assert_eq!(relu_stats()[3] - compiled_before, usize::from(on_device));
        assert_eq!(neg_ledger.used(nxrt_memory_api::Tier::Device), 0);
        assert_eq!(relu_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);

    for (ceiling, expected_owner) in [(8, EpId(0)), (7, EpId(1))] {
        let compiled_before = relu_stats()[3];
        let order = crate::ExecutionProviderOrder::new(relu.clone()).then(cpu.clone());
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new().max_device_bytes(EpId(0), ceiling))
            .build()
            .expect("search priority covers for an assignment that fits the Device ceiling");
        let plan = session.heterogeneous_plan().unwrap();
        let [part] = plan.partitions.as_slice() else {
            panic!("budget checks must preserve the eligible whole offer");
        };
        assert_eq!(part.ep, expected_owner);
        assert_eq!(part.is_compiled_device(), expected_owner == EpId(0));
        assert!(plan.transfers.is_empty());
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(session);
        assert_eq!(
            relu_stats()[3] - compiled_before,
            usize::from(expected_owner == EpId(0))
        );
        assert_eq!(relu_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);

    for (ceiling, expected_owner) in [(8, EpId(1)), (7, EpId(0))] {
        let compiled_before = relu_stats()[3];
        let mut priced = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(cpu.clone()).then(relu.clone()))
            .placement_cost_model(model.clone())
            .placement_control(PlacementControl::new().max_device_bytes(EpId(1), ceiling))
            .build()
            .expect("price only covers within the modeled Device ceiling");
        let report = priced.placement_plan().unwrap();
        assert_eq!(report.selected_by_region_cost, expected_owner == EpId(1));
        let [part] = report.heterogeneous.partitions.as_slice() else {
            panic!("expected a whole cover");
        };
        assert_eq!(part.ep, expected_owner);
        assert_eq!(part.is_compiled_device(), expected_owner == EpId(1));
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(priced.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(priced);
        assert_eq!(
            relu_stats()[3] - compiled_before,
            usize::from(expected_owner == EpId(1))
        );
        assert_eq!(relu_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }

    let no_cover_host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    OnnxLoadLimits::default(),
                ),
                op: "Neg",
                requires_retained: false,
                compiled: Arc::new(Default::default()),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(relu.spec().clone(), no_cover_host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let compiled_before = relu_stats()[3];
    let no_fit = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(crate::ExecutionProviderOrder::new(device).then(no_cover_host))
        .placement_control(PlacementControl::new().max_device_bytes(EpId(0), 7))
        .build();
    assert!(matches!(
        no_fit,
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("No confirmed Device/Host cover fits")
                && placement_summary.contains("exceeds its budget of 7 bytes")
    ));
    assert_eq!(relu_stats()[3], compiled_before);
    assert_eq!(relu_ledger.used(nxrt_memory_api::Tier::Device), 0);

    let (_uncertified_dir, path, uncertified, _, uncertified_stats) =
        make_device("cohort-uncertified", "priced-relu");
    // SAFETY: this test owns the image; this setter changes only its
    // independent Compile certification and retains no external data.
    let image = unsafe {
        let image = libloading::Library::new(&path).unwrap();
        image
            .get::<unsafe extern "C" fn()>(b"fixture_disable_independent_compute_infos\0")
            .unwrap()();
        image
    };
    // SAFETY: this test owns both images; the callbacks read or copy
    // synchronous counters and retain no pointer.
    let neg_image = unsafe { libloading::Library::new(&neg_path) }.unwrap();
    let capability_calls = |image: &libloading::Library| {
        let mut counters = [0; 3];
        unsafe {
            image
                .get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0")
                .unwrap()(counters.as_mut_ptr());
        }
        counters[1]
    };
    let uncertified_queries = unsafe {
        image.get::<unsafe extern "C" fn() -> usize>(b"fixture_independent_compute_info_queries\0")
    }
    .unwrap();
    let before_certification = unsafe { uncertified_queries() };
    for device_first in [false, true] {
        let compiled_before = relu_stats()[3];
        let order = if device_first {
            crate::ExecutionProviderOrder::new(relu.clone())
                .then(uncertified.clone())
                .then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone())
                .then(uncertified.clone())
                .then(relu.clone())
        };
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
            .build()
            .expect("an admitted priority cover does not need later Device certification");
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("the preceding provider offered a whole program");
        };
        assert_eq!(region.ep, EpId(0));
        assert_eq!(region.is_compiled_device(), device_first);
        assert!(plan.transfers.is_empty());
        let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [0.]);
        drop(session);
        assert_eq!(relu_stats()[3] - compiled_before, usize::from(device_first));
        assert_eq!(relu_ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(
        unsafe { uncertified_queries() },
        before_certification,
        "accepted priority covers must not consult later Device certification"
    );

    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut source = build_chain(&["Relu", "Relu"]);
        for id in source.values().keys().collect::<Vec<_>>() {
            source.value_mut(id).set_shape(static_shape([1]));
        }
        let head = source.topological_order().unwrap()[0];
        let declined = crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(uncertified.clone()).then(cpu.clone()),
            )
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([head].into()), EpId(0))
                    .max_device_bytes(EpId(0), 7),
            )
            .build();
        assert!(
            matches!(declined, Err(SessionError::UnsupportedOp { .. })),
            "a Device without independent Compile keeps its compatibility diagnostic"
        );
        assert_eq!(capability_calls(&image), 0);
    }

    let before_certification = unsafe { uncertified_queries() };
    let compiled_before = uncertified_stats()[3];
    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(uncertified.clone()).then(cpu.clone()),
        )
        .placement_control(PlacementControl::new().max_device_bytes(EpId(0), 7))
        .build()
        .expect("an over-budget whole assignment cannot block the next priority offer");
    let [region] = selected.heterogeneous_plan().unwrap().partitions.as_slice() else {
        panic!("expected the whole Host offer");
    };
    assert_eq!(region.ep, EpId(1));
    assert!(!region.is_compiled_device());
    let input = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(
        selected.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [3.]
    );
    assert_eq!(unsafe { uncertified_queries() }, before_certification);
    assert_eq!(capability_calls(&image), 0);
    assert_eq!(uncertified_stats()[3], compiled_before);

    let before_uncertified = |order| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
    };
    let before_neg = capability_calls(&neg_image);
    assert!(matches!(
        before_uncertified(
            crate::ExecutionProviderOrder::new(neg.clone())
                .then(uncertified.clone())
                .then(cpu.clone()),
        )
        .build(),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert!(capability_calls(&neg_image) > before_neg);
    let before_neg = capability_calls(&neg_image);
    assert!(matches!(
        before_uncertified(
            crate::ExecutionProviderOrder::new(neg)
                .then(uncertified.clone())
                .then(cpu.clone()),
        )
        .placement_cost_model(model)
        .build(),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(
        capability_calls(&neg_image),
        before_neg,
        "calibrated search must certify the cohort before discovering offers"
    );
    assert!(matches!(
        crate::InferenceSession::builder()
            .model_graph(graph, weights)
            .execution_providers(
                crate::ExecutionProviderOrder::new(uncertified)
                    .then(cpu)
                    .then(relu),
            )
            .placement_control(PlacementControl::new())
            .build(),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert_eq!(uncertified_stats()[3], 0);
    assert_eq!(
        capability_calls(&image),
        0,
        "uncertified Device received a region probe"
    );
}

#[test]
fn partially_pinned_device_host_placement_ranks_only_complete_costs() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priced-mixed-remainders",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, positive, doubled, y] = ["x", "positive", "doubled", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let head = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
    let bridge = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(positive), Some(positive)],
        vec![doubled],
    ));
    let tail = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(doubled)], vec![y]));
    let host_key = DeviceKey::from(DeviceId::cpu());
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for key in [host_key.clone(), device_key.clone()] {
        let mut profile = DeviceProfile::new("fixture-calibrated device");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e6);
        profile.launch_overhead = Some(Duration::from_micros(2));
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(3)),
        );
    }
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(10)),
        pageable_bandwidth: Some(1.0e6),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, device_key, link);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (model, host_end, ranked, total_us) in [
        (incomplete, true, false, None),
        (model.clone(), false, true, Some(88)),
        (model, true, true, Some(96)),
    ] {
        let compiled_before = stats()[3];
        let mut source = graph.clone();
        let mut host_nodes = vec![bridge];
        let mirrored_output = host_end && !ranked;
        if host_end {
            let output = source.create_named_value("public", DataType::Float32, static_shape([1]));
            host_nodes.push(source.insert_node(Node::new(
                NodeId(0),
                "Relu",
                vec![Some(y)],
                vec![output],
            )));
            source.set_outputs(if mirrored_output {
                vec![output, y, y]
            } else {
                vec![output]
            });
        }
        let result = crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .placement_cost_model(model)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([head].into()), EpId(0))
                    .pin_region(
                        crate::RegionSelector::Nodes(host_nodes.into_iter().collect()),
                        EpId(1),
                    ),
            )
            .build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(stats()[3], compiled_before);
            continue;
        }
        let mut session = result.expect("either ranking or priority yields a closed cover");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(plan.node_placement[&tail], EpId(u32::from(ranked)));
        assert_eq!(
            report.total_estimated_time,
            total_us.map(Duration::from_micros)
        );
        assert_eq!(report.selected_by_region_cost, ranked);
        assert_eq!(
            report
                .summary()
                .contains("lower calibrated region-cover cost"),
            ranked
        );
        if ranked {
            assert!(report.partitions.iter().any(|part| {
                part.nodes.contains(&tail)
                    && matches!(
                        part.rationale,
                        crate::PlacementRationale::PinnedByCaller { .. }
                    )
            }));
        }
        let host_id = DeviceId::cpu();
        let device_id = DeviceId::new(DeviceType::Custom(42), 7);
        let upload = crate::PublicDeviceCopyCost {
            value: x,
            device_ep: EpId(0),
            from: host_id,
            to: device_id,
            cost: (!mirrored_output)
                .then_some(PlacementCost::estimate(Duration::from_micros(14), 4)),
        };
        let mut public_copies = vec![upload];
        if !host_end && !ranked {
            public_copies.push(crate::PublicDeviceCopyCost {
                value: y,
                device_ep: EpId(0),
                from: device_id,
                to: host_id,
                cost: Some(PlacementCost::estimate(Duration::from_micros(14), 4)),
            });
        }
        assert_eq!(report.public_device_copies, public_copies);
        let before_io = stats();
        for (input, expected) in [(3., 6.), (-3., 0.)] {
            let x = Tensor::from_f32(&[1], &[input]).unwrap();
            let outputs = session.run(&[("x", &x)]).unwrap();
            assert_eq!(outputs.len(), if mirrored_output { 3 } else { 1 });
            for output in outputs {
                assert_eq!(output.to_vec_f32(), [expected]);
            }
        }
        drop(session);
        let after_io = stats();
        let bytes = if ranked { 8 } else { 16 };
        assert_eq!(after_io[1] - before_io[1], bytes);
        assert_eq!(after_io[2] - before_io[2], bytes);
        assert_eq!(after_io[3] - compiled_before, if ranked { 1 } else { 2 });
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn partially_pinned_device_host_placement_can_rank_public_io_alone() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "priced-public-device-io",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, z, positive, doubled, y, echoed] = ["x", "z", "positive", "doubled", "y", "echoed"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x, z]);
    graph.set_outputs(vec![doubled, y, echoed]);
    let head = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
    let bridge = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(positive), Some(positive)],
        vec![doubled],
    ));
    let optional = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(z)], vec![y]));
    let echo = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![echoed]));
    let host_key = DeviceKey::from(DeviceId::cpu());
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for (key, bandwidth, dispatch) in [
        (host_key.clone(), 1.0e6, Duration::from_micros(3)),
        (device_key.clone(), 1.0e7, Duration::from_micros(1)),
    ] {
        let mut profile = DeviceProfile::new("fixture-calibrated device");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::ZERO);
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(dispatch),
        );
    }
    let link = |latency| TransferProfile {
        latency_base: Some(latency),
        pageable_bandwidth: Some(1.0e9),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link(Duration::ZERO));
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (upload_latency, host_wins) in [
        (Some(Duration::ZERO), false),
        (Some(Duration::from_micros(20)), true),
        (None, false),
    ] {
        let mut calibration = model.clone();
        if let Some(latency) = upload_latency {
            calibration.set_transfer_profile(host_key.clone(), device_key.clone(), link(latency));
        }
        let compiled_before = stats()[3];
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .placement_cost_model(calibration)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([head, echo].into()), EpId(0))
                    .pin_region(crate::RegionSelector::Nodes([bridge].into()), EpId(1)),
            )
            .build();
        if !crate::session_build::hetero_placement_env_enabled(true) {
            assert!(result.is_err());
            assert_eq!(stats()[3], compiled_before);
            continue;
        }
        let mut session = result.expect("public I/O changes the cost but not cover admissibility");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(plan.transfers[0].value, positive);
        assert_eq!(plan.node_placement[&optional], EpId(u32::from(host_wins)));
        assert_eq!(report.selected_by_region_cost, host_wins);
        assert_eq!(
            report.total_estimated_time.is_some(),
            upload_latency.is_some()
        );
        assert_eq!(
            report.public_device_copies.len(),
            if host_wins { 2 } else { 4 }
        );
        let before_io = stats();
        let inputs = [
            Tensor::from_f32(&[1], &[3.]).unwrap(),
            Tensor::from_f32(&[1], &[-1.]).unwrap(),
        ];
        let outputs = session
            .run(&[("x", &inputs[0]), ("z", &inputs[1])])
            .unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [6.]);
        assert_eq!(outputs[1].to_vec_f32(), [0.]);
        assert_eq!(outputs[2].to_vec_f32(), [3.]);
        drop(session);
        let after_io = stats();
        let bytes = if host_wins { 4 } else { 8 };
        assert_eq!(after_io[1] - before_io[1], bytes);
        assert_eq!(after_io[2] - before_io[2], bytes + 4);
        assert_eq!(after_io[3] - compiled_before, if host_wins { 2 } else { 3 });
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn partially_pinned_device_host_placement_ranks_calibrated_split_covers() {
    check_calibrated_split_covers(true, true);
}

#[test]
fn partially_pinned_device_host_placement_compares_splits_with_whole_remainders() {
    check_calibrated_split_covers(false, true);
}

#[test]
pub(super) fn unpinned_device_host_placement_compares_splits_with_whole_covers() {
    check_calibrated_split_covers(false, false);
}

fn check_calibrated_split_covers(require_split: bool, with_pins: bool) {
    use nxrt_ep_api::{
        GraphKernelCompiler, GraphKernelRequest, GraphKernelScope, TensorBodyOutputStorage,
        TensorBodyRequest,
    };

    struct SplitCostCompiler {
        native: nxrt_executor::NativeGraphCompiler,
        denied: Option<[NodeId; 1]>,
        optional: [NodeId; 1],
        work_requests: Arc<AtomicUsize>,
        compiles: Arc<AtomicUsize>,
    }

    impl GraphKernelCompiler for SplitCostCompiler {
        fn claim_graph(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
        ) -> EpResult<Vec<NodeId>> {
            self.native.claim_graph(graph, leaf)
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            leaf: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            storage: TensorBodyOutputStorage,
            scope: GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let mut retained = retained.to_vec();
            if let Some(denied) = &self.denied
                && !retained.iter().any(|region| region.contains(&denied[0]))
            {
                retained.push(denied);
            }
            let mut offers = self
                .native
                .claim_host_regions(graph, leaf, &retained, storage, scope)?;
            if !retained
                .iter()
                .any(|region| region.contains(&self.optional[0]))
            {
                retained.push(&self.optional);
                let alternate = self
                    .native
                    .claim_host_regions(graph, leaf, &retained, storage, scope)?;
                for offer in alternate {
                    if !offers.contains(&offer) {
                        offers.push(offer);
                    }
                }
            }
            Ok(offers)
        }

        fn prepare_required_host_work(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: &dyn ExecutionProvider,
        ) -> EpResult<Option<Graph>> {
            self.work_requests.fetch_add(1, Ordering::SeqCst);
            self.native.prepare_required_host_work(request, leaf)
        }

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.compiles.fetch_add(1, Ordering::SeqCst);
            self.native.compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            request: GraphKernelRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            self.native.compile(request, leaf, shapes, opset)
        }
    }

    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        if !with_pins {
            "priced-unpinned-whole-and-split"
        } else if require_split {
            "priced-mixed-split-covers"
        } else {
            "priced-mixed-whole-and-split"
        },
        "plugin_ordered_regions.c",
    );
    // SAFETY: the test owns this fixture. These callbacks access only its
    // split-only counter and fault flag.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let claims =
        unsafe { image.get::<unsafe extern "C" fn() -> usize>(b"fixture_priced_split_claims\0") }
            .unwrap();
    let fail =
        unsafe { image.get::<unsafe extern "C" fn(u8)>(b"fixture_fail_priced_split\0") }.unwrap();
    let (fixture, ledger, stats) = deferred_region_provider(path, "priced-relu");
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(x);
    let mut input = x;
    let [head, bridge, denied, _, optional, end] = ["Relu", "Add", "Relu", "Add", "Relu", "Add"]
        .map(|op| {
            let output = graph.create_named_value(
                format!("edge_{}", input.0),
                DataType::Float32,
                static_shape([1]),
            );
            let inputs = vec![Some(input); if op == "Add" { 2 } else { 1 }];
            let node = graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
            input = output;
            node
        });
    graph.add_output(input);
    graph.node_mut(optional).set_name("split_only");
    let weights = weights();
    let requests = Arc::new(AtomicUsize::new(0));
    let host_compiles = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SplitCostCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                denied: require_split.then_some([denied]),
                optional: [optional],
                work_requests: requests.clone(),
                compiles: host_compiles.clone(),
            })),
    );
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), cpu.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let host_key = DeviceKey::from(DeviceId::cpu());
    let device_key = DeviceKey::from(DeviceId::new(DeviceType::Custom(42), 7));
    let mut model = PlacementCostModel::new();
    for (key, bandwidth) in [(host_key.clone(), 1.0e3), (device_key.clone(), 1.0e9)] {
        let mut profile = DeviceProfile::new("synthetic arbitration calibration");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::ZERO);
        model.set_hardware_profile(
            key,
            EpHardwareProfile::from_device_profile(profile)
                .with_dispatch_overhead(Duration::from_micros(1)),
        );
    }
    let link = TransferProfile {
        latency_base: Some(Duration::from_micros(1)),
        pageable_bandwidth: Some(1.0e9),
        ..Default::default()
    };
    model.set_transfer_profile(device_key.clone(), host_key.clone(), link.clone());
    let incomplete = model.clone();
    model.set_transfer_profile(host_key, device_key, link);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let build = |calibration| {
        let control = if with_pins {
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([head].into()), EpId(0))
                .pin_region(crate::RegionSelector::Nodes([bridge, end].into()), EpId(1))
        } else {
            PlacementControl::new()
        };
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(device.clone()).then(cpu.clone()),
            )
            .placement_control(control);
        if let Some(model) = calibration {
            builder = builder.placement_cost_model(model);
        }
        builder.build()
    };
    for (calibration, ranked) in [
        (None, false),
        (Some(incomplete), false),
        (Some(model.clone()), true),
    ] {
        if !with_pins && calibration.is_none() {
            continue;
        }
        let compares_from_whole_host = !with_pins && calibration.is_some();
        let before_compile = stats()[3];
        let before_host_compile = host_compiles.load(Ordering::SeqCst);
        let before_claims = unsafe { claims() };
        let before_work = requests.load(Ordering::SeqCst);
        let built = build(calibration);
        if !crate::session_build::hetero_placement_env_enabled(true) {
            if with_pins {
                assert!(built.is_err());
                assert_eq!(host_compiles.load(Ordering::SeqCst), before_host_compile);
            } else {
                let mut session = built.expect("opt-out can still choose the complete Host cover");
                let plan = session.heterogeneous_plan().unwrap();
                assert!(plan.is_compiled_host_cover());
                assert!(plan.partitions.iter().all(|region| region.ep == EpId(1)));
                assert!(plan.transfers.is_empty());
                assert!(!session.placement_plan().unwrap().selected_by_region_cost);
                let x = Tensor::from_f32(&[1], &[2.]).unwrap();
                assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [16.]);
            }
            assert_eq!(stats()[3], before_compile);
            assert_eq!(
                unsafe { claims() },
                before_claims,
                "opt-out must not query split offers"
            );
            continue;
        }
        let mut session = built.expect("both candidates split the work into closed regions");
        let plan = session.heterogeneous_plan().unwrap();
        let report = session.placement_plan().unwrap();
        assert_eq!(plan.node_placement, report.heterogeneous.node_placement);
        assert_eq!(
            plan.node_placement[&denied],
            EpId(u32::from(!require_split))
        );
        assert_eq!(plan.node_placement[&optional], EpId(u32::from(!ranked)));
        assert_eq!(report.selected_by_region_cost, ranked);
        assert_eq!(
            report.total_estimated_time.is_some(),
            ranked || compares_from_whole_host
        );
        assert_eq!(
            requests.load(Ordering::SeqCst) - before_work,
            if ranked {
                if require_split { 4 } else { 3 }
            } else if compares_from_whole_host {
                1
            } else {
                0
            }
        );
        let x = Tensor::from_f32(&[1], &[2.]).unwrap();
        assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [16.]);
        drop(session);
        let expected_device_regions =
            usize::from(with_pins) + usize::from(require_split) + usize::from(ranked);
        assert_eq!(stats()[3] - before_compile, expected_device_regions);
        assert_eq!(
            host_compiles.load(Ordering::SeqCst) - before_host_compile,
            1 + usize::from(require_split) + usize::from(ranked),
        );
        assert_eq!(
            unsafe { claims() } > before_claims,
            ranked || compares_from_whole_host
        );
        assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
    }
    if with_pins && !require_split && crate::session_build::hetero_placement_env_enabled(true) {
        let before_compile = stats()[3];
        let before_host_compile = host_compiles.load(Ordering::SeqCst);
        unsafe { fail(1) };
        let result = build(Some(model));
        unsafe { fail(0) };
        assert!(
            result
                .err()
                .expect("a hard alternative discovery error is terminal")
                .to_string()
                .contains("fixture split-only capability failure")
        );
        assert_eq!(stats()[3], before_compile);
        assert_eq!(host_compiles.load(Ordering::SeqCst), before_host_compile);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}
