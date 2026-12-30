use super::*;

#[test]
fn fixed_host_placement_applies_pins_and_exclusions_to_whole_offers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let exclude_in_phase = PlacementControl::new().phase_override(
        crate::PhaseKind::General,
        crate::PhasePlacementOverride {
            excluded_eps: [EpId(0)].into(),
            ..Default::default()
        },
    );
    let partially_pinned = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1))
        .exclude_ep(EpId(0));
    let fully_pinned = PlacementControl::new().pin_region(
        crate::RegionSelector::Nodes(nodes.iter().copied().collect()),
        EpId(1),
    );
    for (control, has_pin) in [
        (exclude_in_phase, false),
        (partially_pinned, true),
        (fully_pinned, true),
    ] {
        let weights = weights();
        let compiler = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
        let mut unused = AcceleratorEp::new(vec!["Neg", "Relu"]);
        unused.device = DeviceId::cpu();
        unused.hardware_profile = Some(
            EpHardwareProfile::from_device_profile(DeviceProfile::new("unused bounded CPU"))
                .with_memory_capacity_bytes(1 << 20),
        );
        unused.must_not_probe = vec!["Neg", "Relu"];
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights)
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(unused)).then(compiler),
            )
            .placement_control(control)
            .build()
            .unwrap();
        let plan = session.placement_plan().unwrap();
        let [region] = plan.heterogeneous.partitions.as_slice() else {
            panic!("one eligible Host provider can keep its whole offer");
        };
        assert_eq!(region.ep, EpId(1));
        assert_eq!(region.nodes, nodes);
        assert!(matches!(
            region.execution,
            PartitionExecution::CompiledHost(_)
        ));
        assert_eq!(
            matches!(
                plan.partitions[0].rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ),
            has_pin
        );
        assert!(!matches!(
            plan.partitions[0].rationale,
            crate::PlacementRationale::ExclusiveRequirement
        ));
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn fixed_host_placement_can_select_a_cheaper_cover_on_the_same_provider() {
    let graph = build_chain(&["Neg", "Relu"]);
    let work = |bytes| {
        Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]))
    };
    let mut offers = vec![SourceRegionClaim {
        node_ids: graph.topological_order().unwrap(),
        input_values: graph.inputs().to_vec(),
        output_values: graph.outputs().to_vec(),
        lowered_work: work(1000),
    }];
    offers.extend(graph.nodes().iter().map(|(id, node)| SourceRegionClaim {
        node_ids: vec![id],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: work(50),
    }));
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut provider = AcceleratorEp::new(vec![]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.host_offers = Some(offers);
    provider.return_host_artifact = true;
    provider.hardware_profile = Some(
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(Arc::new(provider)).then(cpu_slot(1).provider),
        )
        .placement_control(PlacementControl::new().exclude_ep(EpId(1)))
        .build()
        .unwrap();
    let plan = session.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(plan.heterogeneous.partitions.len(), 2);
    assert!(plan.heterogeneous.transfers.is_empty());
    assert_eq!(plan.total_estimated_time, Some(Duration::from_micros(100)));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn fixed_host_placement_keeps_a_partial_pin_on_a_lone_provider_on_its_previous_path() {
    let graph = build_chain(&["Neg", "Relu"]);
    let node = graph.topological_order().unwrap()[0];
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.return_host_artifact = true;
    provider.host_offers = Some(
        graph
            .nodes()
            .iter()
            .map(|(id, node)| SourceRegionClaim {
                node_ids: vec![id],
                input_values: node.input_values().collect(),
                output_values: node.output_values().collect(),
                lowered_work: None,
            })
            .collect(),
    );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(Arc::new(provider))
        .placement_control(
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([node].into()), EpId(0)),
        )
        .build()
        .unwrap();
    assert_eq!(
        session
            .placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover(),
        crate::session_build::hetero_placement_env_enabled(true),
    );
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn fixed_host_preferences_preserve_region_admission() {
    check_closed_host_admission(
        PlacementControl::new()
            .latency_vs_memory_bias(1.0)
            .kv_placement(crate::KvPlacementPreference::DeviceStatic),
    );
}

#[test]
fn only_active_phase_ownership_controls_fix_source_preparation() {
    for overrides in [
        crate::PhasePlacementOverride {
            excluded_eps: [EpId(1)].into(),
            ..Default::default()
        },
        crate::PhasePlacementOverride {
            pinned_regions: vec![(
                crate::RegionSelector::TopologicalSlice { start: 0, end: 1 },
                EpId(0),
            )],
            ..Default::default()
        },
    ] {
        let control = PlacementControl::new().phase_override(crate::PhaseKind::Decode, overrides);
        assert!(!control.fixes_source());
        assert!(
            control
                .phase(crate::ExecutionPhase::Decode { batch_size: 1 })
                .fixes_source()
        );
    }
}

#[test]
fn unified_host_placement_keeps_closed_offers_when_preferences_cannot_distinguish_owners() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates = [EpId(0), EpId(1)]
        .map(|ep| EpCandidate::from_provider(ep, linked_compile_only_cpu(&weights, limits)));
    let control = PlacementControl::new()
        .latency_vs_memory_bias(0.0)
        .kv_placement(crate::KvPlacementPreference::DeviceStatic);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let plan = PlacementPlanner::new(candidates.to_vec())
        .with_control(control)
        .plan(&graph, Some(&weights), &limits)
        .unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert!(
        plan.heterogeneous
            .node_placement
            .values()
            .all(|ep| *ep == EpId(0))
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn host_offer_preferences_require_fixed_owners_or_neutral_phase() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates = vec![
        EpCandidate::from_provider(EpId(0), linked_compile_only_cpu(&weights, limits)),
        EpCandidate::from_provider(EpId(1), linked_compile_only_cpu(&weights, limits)),
    ];
    let query = |control| {
        HostRegionOffers::query_with_control(
            &graph,
            weights.clone(),
            None,
            candidates.clone(),
            &limits,
            control,
        )
    };
    let preference = PlacementControl::new()
        .latency_vs_memory_bias(0.0)
        .kv_placement(crate::KvPlacementPreference::DeviceStatic);
    let pin = |end| {
        preference.clone().pin_region(
            crate::RegionSelector::TopologicalSlice { start: 0, end },
            EpId(1),
        )
    };
    assert!(matches!(query(pin(1)),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("competing owners")
    ));
    assert!(query(pin(2).max_device_bytes(EpId(1), 1)).is_err());
    let neutral = preference.clone().phase_override(
        crate::PhaseKind::General,
        crate::PhasePlacementOverride {
            latency_vs_memory_bias: Some(0.5),
            kv_placement: Some(crate::KvPlacementPreference::Auto),
            ..Default::default()
        },
    );
    for (control, expected) in [
        (pin(2), EpId(1)),
        (preference.clone().exclude_ep(EpId(0)), EpId(1)),
        (neutral, EpId(0)),
    ] {
        let offers = query(control.clone()).unwrap();
        assert!(
            offers
                .search(PlacementCostModel::new(), preference.clone(), |_| Ok(true))
                .is_err()
        );
        let selected = offers
            .search(PlacementCostModel::new(), control, |_| Ok(true))
            .unwrap();
        assert!(
            selected
                .plan()
                .node_placement
                .values()
                .all(|ep| *ep == expected)
        );
    }
}

#[test]
fn public_placement_and_session_share_closed_host_admission() {
    check_closed_host_admission(PlacementControl::new().require_exclusive(EpId(0)));
}

fn check_closed_host_admission(control: PlacementControl) {
    let preference = control.kv_placement;
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let provider = linked_compile_only_cpu(&weights, limits);
    let planner =
        PlacementPlanner::new(vec![EpCandidate::from_provider(EpId(0), provider.clone())])
            .with_control(control.clone());
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(provider)
        .placement_control(control)
        .build()
        .unwrap();
    let expected = &session.placement_plan().unwrap().heterogeneous;
    assert!(expected.is_compiled_host_cover());
    for store in [Some(&weights), None] {
        let report = planner.plan(&graph, store, &limits).unwrap();
        assert!(report.heterogeneous.is_compiled_host_cover());
        assert_eq!(report.kv_placement, preference);
        assert_eq!(report.heterogeneous.node_placement, expected.node_placement);
        assert_eq!(
            report.heterogeneous.partitions.len(),
            expected.partitions.len()
        );
        for (actual, built) in report
            .heterogeneous
            .partitions
            .iter()
            .zip(&expected.partitions)
        {
            assert_eq!(actual.nodes, built.nodes);
            assert_eq!(actual.inputs, built.inputs);
            assert_eq!(actual.outputs, built.outputs);
        }
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let x = Tensor::from_f32(&[4], &[-2., 3., -4., 1.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [2., 0., 4., 0.]
    );
}

#[test]
fn fixed_host_placement_keeps_post_expansion_pins_when_competing_is_unavailable() {
    let graph = kept_fused_add_relu_graph(false);
    let cpu = cpu_slot(0).provider;
    let weights = weights();
    let baseline = PlacementPlanner::new(vec![EpCandidate::from_provider(EpId(0), cpu.clone())])
        .plan(&graph, Some(&weights), &OnnxLoadLimits::default())
        .unwrap();
    let expanded = baseline.heterogeneous.legalized_graph.as_ref().unwrap();
    let added = expanded
        .nodes()
        .keys()
        .find(|&id| graph.try_node(id).is_none())
        .unwrap();
    let stale = NodeId(expanded.nodes().keys().map(|id| id.0).max().unwrap() + 1);
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    for budgeted_owner in [false, true] {
        let (providers, control, owner) = if budgeted_owner {
            let mut bounded = AcceleratorEp::new(vec![]);
            bounded.device = DeviceId::cpu();
            bounded.hardware_profile = Some(
                EpHardwareProfile::from_device_profile(DeviceProfile::new("bounded CPU"))
                    .with_memory_capacity_bytes(1 << 20),
            );
            (
                crate::ExecutionProviderOrder::new(Arc::new(bounded)).then(cpu.clone()),
                PlacementControl::new().exclude_ep(EpId(0)),
                EpId(1),
            )
        } else {
            (
                crate::ExecutionProviderOrder::new(cpu.clone()),
                PlacementControl::new(),
                EpId(0),
            )
        };
        for (node, should_build) in [(added, !mixed || budgeted_owner), (stale, false)] {
            let result = crate::InferenceSession::builder()
                .model_graph(graph.clone(), weights.clone())
                .execution_providers(providers.clone())
                .placement_control(
                    control
                        .clone()
                        .pin_region(crate::RegionSelector::Nodes([node].into()), owner),
                )
                .build();
            if should_build {
                let mut session = result.unwrap();
                let placement = session.placement_plan().unwrap();
                assert!(!placement.heterogeneous.is_compiled_host_cover());
                assert_eq!(placement.heterogeneous.node_placement[&node], owner);
                let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
                assert_eq!(
                    session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                    [0., 0., 7., 0.]
                );
            } else {
                let error = result.err().expect("a stale pin must fail");
                assert!(
                    error.to_string().contains("stale or missing node"),
                    "{error}"
                );
            }
        }
    }

    let mut bounded = AcceleratorEp::new(vec!["Add", "Relu"]);
    bounded.device = DeviceId::cpu();
    bounded.compiled_regions_only = true;
    bounded.host_model_paths = Some(ModelPathLog::default());
    bounded.hardware_profile = Some(
        EpHardwareProfile::from_device_profile(DeviceProfile::new("bounded compile-only CPU"))
            .with_memory_capacity_bytes(1 << 20),
    );
    let bounded = Arc::new(bounded);
    let Err(error) = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(bounded.clone())
        .placement_control(
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([added].into()), EpId(0)),
        )
        .build()
    else {
        panic!("the fixture has no executable closed offers");
    };
    assert!(
        matches!(&error, SessionError::UnsupportedOp { reason, .. }
                if reason.contains("requires a closed source region")),
        "the retained capacity must not cause early pin validation on the unexpanded graph: {error}"
    );
    assert!(
        bounded
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn legacy_singleton_offer_preserves_ordered_source_ports() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, bias, doubled, y] = ["x", "bias", "doubled", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.set_initializer(bias, inline_f32(&[2], &[1., 2.]));
    let first = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(x)],
        vec![doubled],
    ));
    let second = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(bias), Some(doubled)],
        vec![y],
    ));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let adapter = OrtGraphView::new(&view);
    let mut provider = AcceleratorEp::new(vec!["Add"]);
    provider.device = DeviceId::cpu();
    let mut other = AcceleratorEp::new(vec!["Add"]);
    other.device = DeviceId::cpu();
    let unsupported = AcceleratorEp::new(vec![]);
    for (node, inputs, output) in [
        (first, &[x][..], doubled),
        (second, &[bias, doubled][..], y),
    ] {
        let providers: [&dyn ExecutionProvider; 3] = [&unsupported, &provider, &other];
        let (_, mut offers) = nxrt_ep_api::source_region::independent_source_regions(
            &graph,
            [node],
            providers.into_iter(),
            |_, _| NativeLeafNodePolicy::ProbeProvider,
        )
        .next()
        .unwrap()
        .unwrap();
        assert!(matches!(
            offers.next().unwrap(),
            Err(nxrt_ep_api::abi::NativeLeafDecline::Provider(reason))
                if reason == "accelerator does not support this op"
        ));
        let offer = offers.next().unwrap().unwrap().into_claim(&view).unwrap();
        assert_eq!(offer.node_ids, [node]);
        assert_eq!(offer.input_values, inputs);
        assert_eq!(offer.output_values, [output]);
        assert!(adapter.classify_boundary(&offer).is_exact());
        assert_eq!(
            offer,
            offers.next().unwrap().unwrap().into_claim(&view).unwrap()
        );
    }
    let unrelated = graph.clone();
    let unrelated_cache = source_view_cache(&unrelated).unwrap();
    let unrelated_view = nxrt_ir::GraphView::new(&unrelated, &unrelated_cache);
    let singleton = independent_offer(
        &graph,
        second,
        &provider,
        NativeLeafNodePolicy::ProbeProvider,
    )
    .unwrap();
    assert!(matches!(
        singleton.into_claim(&unrelated_view),
        Err(nxrt_ep_api::EpError::KernelFailed(reason)) if reason.contains("original source view")
    ));

    let planner = PlacementPlanner::new(vec![EpCandidate::from_provider(
        EpId(0),
        Arc::new(provider),
    )]);
    let plan = planner
        .plan(&graph, None, &OnnxLoadLimits::default())
        .unwrap();
    let [region] = plan.heterogeneous.partitions.as_slice() else {
        panic!("same-owner legacy singletons should coalesce");
    };
    assert_eq!(region.nodes, [first, second]);
    assert_eq!(region.inputs, [x, bias]);
    assert_eq!(region.outputs, [y]);
}

#[test]
fn fixed_host_placement_does_not_retry_a_selected_compile_failure() {
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    let provider = Arc::new(provider);
    let result = crate::InferenceSession::builder()
        .model_graph(build_chain(&["Relu"]), weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(provider.clone()).then(cpu_slot(1).provider),
        )
        .placement_control(PlacementControl::new().exclude_ep(EpId(1)))
        .build();
    let error = result
        .err()
        .expect("a selected Compile failure must not retry a leaf");
    assert!(
        matches!(&error, SessionError::RegionBuild {
        provider, source: nxrt_ep_api::EpError::KernelFailed(message), ..
    } if provider == "accel_ep" && message == "recorded model source path"),
        "{error}"
    );
    assert_eq!(provider.compiled_host_claims.lock().unwrap().len(), 1);
}

#[test]
pub(super) fn default_explicit_placement_keeps_single_owner_closed_regions() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, positive, negated] = ["x", "positive", "negated"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![positive, negated]);
    let head = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![positive]));
    let tail = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![negated]));
    let builder = |provider: Arc<CpuExecutionProvider>| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_provider(provider)
    };
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let order = crate::ExecutionProviderOrder::new(cpu.clone());
    for order in [
        order.clone(),
        order.then(linked_compile_only_cpu(&weights, limits)),
    ] {
        let mut session = builder(cpu.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
            .build()
            .expect("one provider can cover the graph with multiple compiled regions");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.partitions
                .iter()
                .map(|part| (part.ep, part.nodes.as_slice()))
                .collect::<Vec<_>>(),
            [(EpId(0), &[head][..]), (EpId(0), &[tail])]
        );
        assert!(plan.transfers.is_empty());
        let outputs = session.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 4.]);
        assert_eq!(outputs[1].to_vec_f32(), [1., -2., 3., -4.]);
    }

    if !crate::session_build::hetero_placement_env_enabled(true) {
        let pin = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([tail].into()), EpId(1));
        for (control, expected) in [
            (
                pin.clone(),
                crate::PlacementRationale::HomogeneousPinRequirement,
            ),
            (
                pin.exclude_ep(EpId(0)),
                crate::PlacementRationale::DeclaredHostCover,
            ),
        ] {
            let session = builder(cpu.clone())
                .execution_providers(
                    crate::ExecutionProviderOrder::new(cpu.clone())
                        .then(linked_compile_only_cpu(&weights, limits)),
                )
                .placement_control(control)
                .build()
                .expect("an effective Host pin selects the complete same-provider cover");
            let report = session.placement_plan().unwrap();
            let remainder = report
                .partitions
                .iter()
                .find(|p| p.nodes == [head])
                .unwrap();
            let pinned = report
                .partitions
                .iter()
                .find(|p| p.nodes == [tail])
                .unwrap();
            assert_eq!((remainder.ep, pinned.ep), (EpId(1), EpId(1)));
            assert_eq!(remainder.rationale, expected);
            assert!(matches!(
                pinned.rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ));
        }
    }

    let costed = builder(cpu.clone())
        .placement_control(PlacementControl::new())
        .placement_cost_model(PlacementCostModel::new())
        .build()
        .unwrap();
    let costed_plan = costed.placement_plan().unwrap();
    assert!(costed_plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(costed_plan.total_estimated_time, None);

    let budgeted = builder(cpu)
        .placement_control(PlacementControl::new().max_device_bytes(EpId(0), 1 << 20))
        .build()
        .expect("a sole compile-only CPU can use a complete cover under its own ceiling");
    assert!(
        budgeted
            .placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover()
    );

    let manager = ProcessMemoryManager::new().unwrap();
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        nxrt_memory_api::DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, governor).unwrap())
        .unwrap();
    let governed = Arc::new(
        CpuExecutionProvider::initialized_with_resources(memory)
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    for control in [
        PlacementControl::new(),
        PlacementControl::new()
            .require_exclusive(EpId(0))
            .max_device_bytes(EpId(0), 1 << 20),
    ] {
        assert!(matches!(
            builder(governed.clone()).placement_control(control).build(),
            Err(SessionError::UnsupportedOp { .. })
        ));
    }
}

fn ml_scaler(input: ValueId, output: ValueId) -> Node {
    let mut scaler = Node::new(NodeId(0), "Scaler", vec![Some(input)], vec![output]);
    scaler.set_domain("ai.onnx.ml");
    scaler
        .attributes
        .insert("offset".into(), nxrt_ir::Attribute::Floats(vec![1.]));
    scaler
        .attributes
        .insert("scale".into(), nxrt_ir::Attribute::Floats(vec![2.]));
    scaler
}

#[test]
pub(super) fn default_explicit_placement_prefers_closed_regions_for_standard_onnx_ml() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 1);
    let [x, scaled, y] = ["x", "scaled", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1, 4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let scale = graph.insert_node(ml_scaler(x, scaled));
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(scaled)], vec![y]));

    let input = Tensor::from_f32(&[1, 4], &[-1., 1., 2., 4.]).unwrap();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for candidate_count in [1, 2] {
        let mut order =
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits));
        if candidate_count == 2 {
            order = order.then(linked_compile_only_cpu(&weights, limits));
        }
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(PlacementControl::new())
            .build()
            .expect("standard ONNX-ML should use the first complete closed cover");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.node_placement[&scale], EpId(0));
        assert_eq!(plan.node_placement[&relu], EpId(0));
        assert!(plan.transfers.is_empty());
        assert_eq!(session.graph().opset_import("ai.onnx.ml"), Some(1));
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 0., 2., 6.]
        );
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn standard_onnx_ml_keeps_the_ordered_managed_output_path() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 5);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2]));
    let scores = graph.create_named_value("scores", DataType::Float32, static_shape([1, 2]));
    let maps = graph.create_named_value("maps", DataType::Undefined, vec![]);
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![maps]);
    graph.insert_node(ml_scaler(x, scores));
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes.insert(
        "classlabels_int64s".into(),
        nxrt_ir::Attribute::Ints(vec![0, 1]),
    );
    graph.insert_node(zip);

    let legacy = cpu_slot(1).provider;
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(
                &weights,
                OnnxLoadLimits::default(),
            ))
            .then(legacy.clone()),
        )
        .build()
        .expect("the ordinary CPU alternative must retain the managed output");
    assert!(session.heterogeneous_plan().is_none());
    assert!(Arc::ptr_eq(session.exec.allocation_provider(), &legacy));
    let input = Tensor::from_f32(&[1, 2], &[0., 4.]).unwrap();
    let outputs = session.run_outputs(&[("x", &input)]).unwrap();
    let maps = outputs[0].as_map_sequence().unwrap();
    assert_eq!(maps.values_at(0).unwrap(), [-2., 6.]);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
pub(super) fn partially_pinned_device_cover_allows_a_standard_onnx_ml_host_region() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "pinned-device-onnx-ml-host",
        "plugin_ordered_regions.c",
    );
    let (fixture, ledger, stats) = deferred_region_provider(path, "negating");
    let weights = weights();
    let host = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let device = Arc::new(
        crate::PluginExecutionProvider::new(fixture.spec().clone(), host.clone())
            .unwrap()
            .with_mixed_device_placement(0)
            .unwrap(),
    );
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 1);
    let [x, negated, y] = ["x", "negated", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![negated]));
    let scale = graph.insert_node(ml_scaler(negated, y));
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(crate::ExecutionProviderOrder::new(device).then(host))
        .placement_control(
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0)),
        )
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(result.is_err(), "opting out still forbids mixed execution");
        assert_eq!(stats()[3], 0);
        return;
    }

    let mut session = result.expect("the unpinned Scaler should use the compiled Host remainder");
    let plan = session.heterogeneous_plan().unwrap();
    let [first, second] = plan.partitions.as_slice() else {
        panic!("expected exactly one Device and one Host region");
    };
    assert_eq!((first.ep, first.nodes.as_slice()), (EpId(0), &[neg][..]));
    assert!(first.is_compiled_device());
    assert_eq!(
        (second.ep, second.nodes.as_slice()),
        (EpId(1), &[scale][..])
    );
    assert!(matches!(
        second.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, negated);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let input = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-8.]
    );
    assert_eq!(stats()[3], 1);
    drop(session);
    assert_eq!(ledger.used(nxrt_memory_api::Tier::Device), 0);
}

#[test]
fn legacy_placement_keeps_executor_owned_ops_for_a_sole_compile_only_provider() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let slots = [ProviderPlacement {
        ep: EpId(0),
        provider: linked_compile_only_cpu(&weights, limits),
    }];
    let mut structural = Graph::new();
    structural.set_opset_import("", 29);
    let sequence = structural.create_named_value("sequence", DataType::Undefined, vec![]);
    let length = structural.create_named_value("length", DataType::Int64, static_shape([]));
    structural.insert_node(Node::new(
        NodeId(0),
        "SequenceEmpty",
        vec![],
        vec![sequence],
    ));
    structural.insert_node(Node::new(
        NodeId(0),
        "SequenceLength",
        vec![Some(sequence)],
        vec![length],
    ));
    structural.set_outputs(vec![length]);
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        classify_placement(&structural, &slots, &limits),
        Ok(PlacementDecision::SingleProvider(EpId(0)))
    ));
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    let planner = PlacementPlanner::new(vec![EpCandidate::from_provider(
        EpId(0),
        slots[0].provider.clone(),
    )]);
    let structural_plan = planner
        .plan(&structural, Some(&weights), &limits)
        .expect("executor-owned operators do not require provider leaf support");
    assert_eq!(
        structural_plan.heterogeneous.node_placement,
        structural.nodes().keys().map(|id| (id, EpId(0))).collect()
    );

    let input = structural.create_named_value("x", DataType::Float32, static_shape([1]));
    let output = structural.create_named_value("y", DataType::Float32, static_shape([1]));
    structural.add_input(input);
    structural.add_output(output);
    structural.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));
    let scored_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for error in [
        classify_placement(&structural, &slots, &limits).unwrap_err(),
        planner
            .plan(&structural, Some(&weights), &limits)
            .unwrap_err(),
    ] {
        assert!(
            matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
                if op_type == "Relu" && reason.contains("requires a closed source region")),
            "{error}"
        );
    }
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
        scored_before
    );
}

#[test]
fn whole_completion_stops_at_the_first_gap_only_after_closed_candidates() {
    let graph = build_chain(&["Neg", "Relu", "Abs"]);
    let nodes = graph.topological_order().unwrap();
    let limits = OnnxLoadLimits::default();
    let mut closed = AcceleratorEp::new(vec![]);
    closed.compiled_regions_only = true;
    closed.must_not_probe = vec!["Neg", "Relu", "Abs"];
    let probes = ProbeLog::default();
    let mut terminal = AcceleratorEp::new(vec!["Neg", "Abs"]);
    terminal.probes = Some(probes.clone());
    let mut slots = [
        ProviderPlacement {
            ep: EpId(7),
            provider: Arc::new(closed),
        },
        ProviderPlacement {
            ep: EpId(2),
            provider: Arc::new(terminal),
        },
    ];
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let error = classify_placement(&graph, &slots, &limits).unwrap_err();
    assert!(
        matches!(error, SessionError::UnsupportedOp { op_type, reason, .. }
        if op_type == "Relu" && reason.contains(CLOSED_SOURCE_REGION_REQUIRED))
    );
    let observed = || {
        probes
            .lock()
            .unwrap()
            .iter()
            .map(|(_, id)| *id)
            .collect::<Vec<_>>()
    };
    assert_eq!(observed(), nodes[..2]);
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);

    // A real standalone contribution requires a complete remainder search.
    probes.lock().unwrap().clear();
    slots[0] = accel_slot(7, vec!["Relu"]);
    let PlacementDecision::Heterogeneous(plan) =
        classify_placement(&graph, &slots, &limits).unwrap()
    else {
        panic!("the middle owner must retain its region");
    };
    assert_eq!(observed(), [nodes[0], nodes[2]]);
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| part.ep)
            .collect::<Vec<_>>(),
        [EpId(2), EpId(7), EpId(2)]
    );
}

#[test]
fn legacy_placement_distinguishes_custom_source_from_runtime_markers() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        accel_slot(1, vec![]),
    ];
    let planner = PlacementPlanner::new(
        slots
            .iter()
            .map(|slot| EpCandidate::from_provider(slot.ep, slot.provider.clone()))
            .collect(),
    );
    for (domain, op, with_marker, expected_reason, priority_probes, scored_probes) in [
        (
            "fixture.custom",
            "CustomSource",
            false,
            CLOSED_SOURCE_REGION_REQUIRED,
            0,
            1,
        ),
        (
            "fixture.custom",
            "CustomSource",
            true,
            CLOSED_SOURCE_REGION_REQUIRED,
            2,
            1,
        ),
        (
            nxrt_ir::RUNTIME_DOMAIN,
            "CompiledCpuRegion",
            false,
            "compiled CPU region has no in-process artifact",
            2,
            2,
        ),
    ] {
        let mut graph = build_chain(&[op]);
        graph.set_opset_import(domain, 1);
        let node = graph.nodes().keys().next().unwrap();
        graph.node_mut(node).set_domain(domain);
        if with_marker {
            graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            let input = graph.outputs()[0];
            let output = graph.create_named_value("compiled", DataType::Float32, static_shape([4]));
            let mut marker = Node::new(
                NodeId(0),
                "CompiledCpuRegion",
                vec![Some(input)],
                vec![output],
            );
            marker.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            graph.insert_node(marker);
            graph.set_outputs(vec![output]);
        }
        let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let scored_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        for error in [
            classify_placement(&graph, &slots, &limits).unwrap_err(),
            planner.plan(&graph, None, &limits).unwrap_err(),
        ] {
            assert!(
                matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
                    if op_type == op && reason.contains(expected_reason)),
                "{error}"
            );
        }
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get() - before, priority_probes);
        assert_eq!(
            crate::placement::SCORED_SOURCE_LEAF_PROBES.get() - scored_before,
            scored_probes
        );
    }
}

#[test]
fn legacy_placement_keeps_compiled_artifact_ownership_with_source_neighbors() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let mut graph = prepared_cpu_graph(build_chain(&["Relu"]), cpu.as_ref(), &weights, None);
    let artifact = graph.nodes().keys().next().unwrap();
    assert!(graph.node(artifact).has_runtime_artifact());
    let input = graph.outputs()[0];
    let output = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let source = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(input)], vec![output]));
    graph.set_outputs(vec![output]);
    let slots = [
        ProviderPlacement {
            ep: EpId(0),
            provider: cpu,
        },
        accel_slot(1, vec!["Neg"]),
    ];
    let PlacementDecision::Heterogeneous(priority) =
        classify_placement(&graph, &slots, &limits).unwrap()
    else {
        panic!("compiled artifact and ordinary source have different owners");
    };
    let planner = PlacementPlanner::new(
        slots
            .iter()
            .map(|slot| EpCandidate::from_provider(slot.ep, slot.provider.clone()))
            .collect(),
    );
    let scored_before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let scored = planner.plan(&graph, None, &limits).unwrap();
    for plan in [&priority, &scored.heterogeneous] {
        assert_eq!(
            plan.node_placement,
            HashMap::from([(artifact, EpId(0)), (source, EpId(1))])
        );
    }
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get() - scored_before,
        3,
        "only runtime artifacts still reach the compile-only provider's leaf check",
    );
}
