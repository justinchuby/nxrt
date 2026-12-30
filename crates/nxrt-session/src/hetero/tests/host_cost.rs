use super::*;

#[test]
fn admitted_host_cover_comparison_accounts_for_the_boundary_and_keeps_priority() {
    fn host(ops: Vec<&'static str>, bytes: Option<u64>) -> Arc<AcceleratorEp> {
        let mut provider = AcceleratorEp::new(ops);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_lowered_work = bytes.map(|bytes| {
            Arc::from([KernelStructure::from_bytes(bytes)
                .with_launch_count(0)
                .with_flops(0)])
        });
        Arc::new(provider)
    }

    let graph = primitive_add_relu_graph();
    let whole = host(vec!["Add", "Relu"], Some(200));
    let add = host(vec!["Add"], Some(40));
    let relu = host(vec!["Relu"], Some(10));
    let unknown = host(vec!["Add", "Relu"], None);
    let providers: Vec<_> = [&whole, &add, &relu, &unknown]
        .into_iter()
        .enumerate()
        .map(|(index, provider)| ProviderPlacement {
            ep: EpId(index as u32),
            provider: provider.clone(),
        })
        .collect();
    let weights = weights();
    let candidates: Vec<_> = providers
        .iter()
        .map(|slot| {
            let mut profile = DeviceProfile::new("cpu-test");
            if slot.ep == EpId(2) {
                profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 2.0e6)]);
            }
            EpCandidate::new(
                slot.ep,
                slot.provider.clone(),
                EpHardwareProfile::from_device_profile(profile)
                    .with_dispatch_overhead(Duration::from_micros(10)),
            )
        })
        .collect();
    let limits = OnnxLoadLimits::default();
    let model_path = std::path::absolute("host-cover-comparison.onnx").unwrap();
    let offers = HostRegionOffers::query(
        &graph,
        weights.clone(),
        Some(&model_path),
        candidates.clone(),
        &limits,
    )
    .unwrap();
    let offer = |id| {
        offers
            .offers()
            .iter()
            .find(|offer| offer.ep() == EpId(id))
            .unwrap()
    };
    let priority = vec![offer(0)];
    let split = vec![offer(1), offer(2)];
    let alternatives = [priority, split.clone()];
    let choose = |model| {
        offers
            .plan(alternatives.clone(), model, PlacementControl::default())
            .unwrap()
            .plan()
            .clone()
    };

    let mut profile = DeviceProfile::new("cpu-test");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile);
    assert_eq!(choose(model.clone()).partitions[0].ep, EpId(0));
    // The full region costs 210 us. The split costs 81 us plus link latency.
    for (latency, expected) in [(None, 0), (Some(200), 0), (Some(129), 0), (Some(3), 1)] {
        model.set_transfer_profile(
            DeviceKey::cpu(),
            DeviceKey::cpu(),
            TransferProfile {
                latency_base: latency.map(Duration::from_micros),
                pageable_bandwidth: Some(1.0e6),
                ..Default::default()
            },
        );
        assert_eq!(choose(model.clone()).partitions[0].ep, EpId(expected));
        if latency.is_none() {
            let plan = offers
                .plan(
                    [split.clone(), vec![offer(0)]],
                    model.clone(),
                    PlacementControl::default(),
                )
                .unwrap();
            assert_eq!(plan.plan().partitions[0].ep, EpId(1));
            let bound = nxrt_cost_model::Cost::lower_bound(Duration::from_micros(81), 66);
            assert_eq!(plan.estimated_cost(), Some(bound));
            let breakdown = plan.cost_breakdown();
            assert_eq!(
                breakdown.regions,
                [
                    Some(PlacementCost::estimate(Duration::from_micros(50), 40)),
                    Some(PlacementCost::estimate(Duration::from_micros(15), 10)),
                ],
            );
            assert_eq!(
                breakdown.transfers,
                [Some(PlacementCost::lower_bound(
                    Duration::from_micros(16),
                    16
                ))],
            );
            let mut visits = 0;
            let searched = offers
                .search(
                    model.clone(),
                    PlacementControl::new().exclude_ep(EpId(0)),
                    |_| {
                        visits += 1;
                        Ok(true)
                    },
                )
                .unwrap();
            assert_eq!(searched.estimated_cost(), Some(bound));
            assert_eq!(searched.cost_breakdown(), breakdown);
            assert_eq!(visits, 1, "a lower-bound winner keeps priority");
        }
    }
    let no_baseline_price = offers
        .plan(
            [vec![offer(3)], split.clone()],
            model.clone(),
            PlacementControl::default(),
        )
        .unwrap();
    assert_eq!(no_baseline_price.plan().partitions[0].ep, EpId(3));
    assert_eq!(no_baseline_price.estimated_cost(), None);
    assert_eq!(no_baseline_price.cost_breakdown().regions, [None]);
    assert!(no_baseline_price.cost_breakdown().transfers.is_empty());
    let incomplete = offers
        .plan(
            [vec![offer(3)], vec![offer(1)]],
            model.clone(),
            PlacementControl::default(),
        )
        .unwrap_err();
    assert!(
        incomplete
            .to_string()
            .contains("Host cover alternative #1:")
    );
    assert!(incomplete.to_string().contains("no selected region covers"));
    let add_node = offer(1).claim().node_ids[0];
    let pin = crate::RegionSelector::Nodes([add_node].into());
    let forced_whole = offers
        .plan(
            alternatives.clone(),
            model.clone(),
            PlacementControl::new()
                .pin_region(pin.clone(), EpId(1))
                .phase(nxrt_cost_model::ExecutionPhase::Decode { batch_size: 1 })
                .phase_override(
                    nxrt_cost_model::PhaseKind::Decode,
                    crate::PhasePlacementOverride {
                        pinned_regions: vec![(pin, EpId(0))],
                        ..Default::default()
                    },
                ),
        )
        .unwrap();
    assert_eq!(forced_whole.plan().partitions.len(), 1);
    assert_eq!(
        forced_whole.plan().partitions[0].nodes,
        offer(0).claim().node_ids
    );

    let forced_split = offers
        .plan(
            alternatives.clone(),
            PlacementCostModel::new(),
            PlacementControl::new().exclude_ep(EpId(0)),
        )
        .unwrap();
    assert_eq!(forced_split.plan().partitions.len(), 2);
    assert_eq!(forced_split.plan().node_placement[&add_node], EpId(1));
    let impossible = offers
        .plan(
            alternatives.clone(),
            model.clone(),
            PlacementControl::new().require_exclusive(EpId(1)),
        )
        .unwrap_err();
    assert!(impossible.to_string().contains("no complete Host cover"));
    assert!(
        impossible
            .to_string()
            .contains("require_exclusive demands EpId(1)")
    );
    let unsupported = offers
        .plan(
            alternatives.clone(),
            model.clone(),
            PlacementControl::new().max_device_bytes(EpId(0), 1024),
        )
        .unwrap_err();
    assert!(
        matches!(&unsupported,
            SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("memory ceilings")
                    && placement_summary.contains("Admit resources")
        ),
        "{unsupported}"
    );
    let mut visited = Vec::new();
    let automatic = offers
        .search(model.clone(), PlacementControl::default(), |cover| {
            visited.push(
                cover
                    .partitions
                    .iter()
                    .map(|part| part.ep)
                    .collect::<Vec<_>>(),
            );
            Ok(true)
        })
        .unwrap();
    assert_eq!(automatic.plan().node_placement[&add_node], EpId(1));
    assert_eq!(
        automatic.estimated_cost(),
        Some(nxrt_cost_model::Cost::estimate(
            Duration::from_micros(84),
            66
        ))
    );
    assert_eq!(
        visited,
        [vec![EpId(0)], vec![EpId(1), EpId(2)], vec![EpId(3)]]
    );
    let mut visited = 0;
    let unknown_choice = offers
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| {
                visited += 1;
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(unknown_choice.plan().partitions[0].ep, EpId(0));
    assert_eq!(unknown_choice.estimated_cost(), None);
    assert_eq!(visited, 1, "an unpriced winner cannot be displaced");
    let admitted_split = offers
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |cover| Ok(cover.partitions.len() == 2),
        )
        .unwrap();
    assert_eq!(admitted_split.plan().node_placement[&add_node], EpId(1));
    let pinned = offers
        .search(
            model.clone(),
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([add_node].into()), EpId(0)),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(pinned.plan().partitions.len(), 1);
    assert_eq!(pinned.plan().partitions[0].nodes, offer(0).claim().node_ids);
    let mut revision = graph.clone();
    revision.set_opset_import("", 29);
    let other = HostRegionOffers::query(
        &revision,
        weights.clone(),
        Some(&model_path),
        candidates,
        &limits,
    )
    .unwrap();
    let other_whole = other
        .offers()
        .iter()
        .find(|offer| offer.ep() == EpId(0))
        .unwrap();
    assert_eq!(other_whole.claim(), offer(0).claim());
    let foreign = offers
        .plan(
            [vec![other_whole]],
            model.clone(),
            PlacementControl::default(),
        )
        .unwrap_err();
    assert!(foreign.to_string().contains("different discovery snapshot"));

    let selected = choose(model);
    assert_eq!(selected.partitions.len(), 2);
    assert_eq!(selected.transfers.len(), 1);
    for provider in [&whole, &add, &relu, &unknown] {
        assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
        assert_eq!(
            *provider.host_model_paths.as_ref().unwrap().lock().unwrap(),
            [Some(model_path.clone()), Some(model_path.clone())]
        );
    }
    let mut changed_plan = selected.clone();
    changed_plan.legalized_graph = Some(Arc::new(revision));
    let error = changed_plan
        .into_session(&graph, &weights, &providers, &limits)
        .and_then(|mut session| session.run(&[]))
        .expect_err("a modified plan must not compile a discovered offer on another graph");
    assert!(error.to_string().contains("discovery source"));
    let replaced_weights = Arc::new(WeightStore::new());
    let error = selected
        .clone()
        .into_session(&graph, &replaced_weights, &providers, &limits)
        .and_then(|mut session| session.run(&[]))
        .expect_err("an unrelated store must not be used to compile a discovered offer");
    assert!(
        error
            .to_string()
            .contains("initializer store from discovery")
    );
    let error = selected
        .into_session(&graph, &weights, &providers, &limits)
        .and_then(|mut session| session.run(&[]))
        .expect_err("the fixture must stop at the first winning region's compile");
    assert!(error.to_string().contains("recorded model source path"));
    assert_eq!(
        *add.compiled_host_claims.lock().unwrap(),
        [split[0].claim().clone()]
    );
    assert_eq!(
        *add.host_model_paths.as_ref().unwrap().lock().unwrap(),
        [
            Some(model_path.clone()),
            Some(model_path.clone()),
            Some(model_path)
        ]
    );
    assert!(whole.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn host_cover_breakdown_keeps_components_when_the_total_overflows() {
    let candidates = [
        (vec!["Add"], u64::MAX),
        (vec!["Relu"], 1),
        (vec!["Add", "Relu"], 1),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (ops, bytes))| {
        let mut provider = AcceleratorEp::new(ops);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_lowered_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]));
        let mut profile = DeviceProfile::new("cover overflow");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
        EpCandidate::new(
            EpId(index as u32),
            Arc::new(provider),
            EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO),
        )
    })
    .collect();
    let graph = primitive_add_relu_graph();
    let snapshot =
        HostRegionOffers::query(&graph, weights(), None, candidates, &Default::default()).unwrap();
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::ZERO),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let selected = snapshot
        .search(model, PlacementControl::default(), |_| Ok(true))
        .unwrap();
    assert_eq!(
        selected.plan().partitions.len(),
        2,
        "an unpriced priority cover cannot be displaced"
    );
    let breakdown = selected.cost_breakdown();
    assert_eq!(
        breakdown
            .regions
            .iter()
            .map(|price| price.unwrap().memory_bytes)
            .collect::<Vec<_>>(),
        [u64::MAX, 1],
    );
    assert_eq!(
        breakdown.transfers,
        [Some(PlacementCost::estimate(Duration::from_micros(16), 16))]
    );
    assert_eq!(selected.estimated_cost(), None);
}

#[test]
fn host_cover_search_prices_linked_cpu_completion_against_its_whole_offer() {
    let graph = primitive_add_relu_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut accelerator = AcceleratorEp::new(vec!["Add"]);
    accelerator.device = DeviceId::cpu();
    accelerator.host_model_paths = Some(ModelPathLog::default());
    accelerator.host_lowered_work = Some(Arc::from([KernelStructure::from_bytes(8)
        .with_flops(0)
        .with_launch_count(0)]));
    accelerator.return_host_artifact = true;
    let accelerator = Arc::new(accelerator);
    let profile = |name, rate| {
        let mut profile = DeviceProfile::new(name);
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, rate)]);
        profile.compute_throughput.set(DataType::Float32, rate);
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO)
    };
    let snapshot = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![
            EpCandidate::new(EpId(0), accelerator.clone(), profile("accelerator", 2.0e6)),
            EpCandidate::new(
                EpId(1),
                linked_compile_only_cpu(&weights, limits),
                profile("CPU", 1.0e6),
            ),
        ],
        &limits,
    )
    .unwrap();
    let order = graph.topological_order().unwrap();
    let cpu_offers: Vec<_> = snapshot
        .offers()
        .iter()
        .filter(|offer| offer.ep() == EpId(1))
        .map(|offer| offer.claim().node_ids.as_slice())
        .collect();
    assert_eq!(cpu_offers, [&order[..], &order[1..]]);
    for (latency, expected) in [(200, &[EpId(1)][..]), (1, &[EpId(0), EpId(1)][..])] {
        let mut model = PlacementCostModel::new();
        model.set_transfer_profile(
            DeviceKey::cpu(),
            DeviceKey::cpu(),
            TransferProfile {
                latency_base: Some(Duration::from_micros(latency)),
                pageable_bandwidth: Some(1.0e6),
                ..Default::default()
            },
        );
        let selected = snapshot
            .search(model, PlacementControl::default(), |_| Ok(true))
            .unwrap();
        assert_eq!(
            selected
                .plan()
                .partitions
                .iter()
                .map(|region| region.ep)
                .collect::<Vec<_>>(),
            expected,
        );
        assert_eq!(selected.plan().transfers.len(), expected.len() - 1);
        assert!(
            selected
                .estimated_cost()
                .is_some_and(|cost| !cost.is_lower_bound)
        );
        assert!(accelerator.compiled_host_claims.lock().unwrap().is_empty());
        let first = &selected.providers[0];
        assert_eq!(first.ep, expected[0]);
        let owner = first.provider.clone();
        let mut session = selected.into_session().unwrap();
        assert!(Arc::ptr_eq(session.exec.allocation_provider(), &owner));
        let allocator = &session.exec.routing().unwrap().host_output_allocator;
        assert!(Arc::ptr_eq(allocator.provider(), &owner));
        let x = Tensor::from_f32(&[4], &[2., 2., -15., 25.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [3., 0., 0., 5.]
        );
    }
    let compiles = accelerator.compiled_host_claims.lock().unwrap();
    assert_eq!(compiles.len(), 1);
    assert_eq!(compiles[0].node_ids, order[..1]);
}

#[test]
fn whole_host_search_skips_mixed_prefixes_before_spending_trials() {
    let graph = build_chain(&["Relu", "Abs"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let tail = SourceRegionClaim::from_membership(&view, &nodes[1..], |node| node == nodes[1]);
    let mut first = AcceleratorEp::new(vec!["Relu"]);
    first.host_model_paths = Some(ModelPathLog::default());
    let mut second = AcceleratorEp::new(vec!["Abs"]);
    second.host_model_paths = Some(ModelPathLog::default());
    second.host_offers = Some(vec![tail; 70]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let snapshot = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![
            EpCandidate::from_provider(EpId(0), Arc::new(first)),
            EpCandidate::from_provider(EpId(1), Arc::new(second)),
            EpCandidate::from_provider(EpId(2), linked_compile_only_cpu(&weights, limits)),
        ],
        &limits,
    )
    .unwrap();
    let selected = snapshot
        .search_with_policy(
            PlacementCostModel::new(),
            PlacementControl::default(),
            false,
            false,
            |cover| {
                assert_eq!(cover.partitions.len(), 1);
                assert_eq!(cover.partitions[0].ep, EpId(2));
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(selected.plan().partitions[0].ep, EpId(2));
}

#[test]
fn session_builder_reuses_work_for_an_offer_in_multiple_admitted_covers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let mut profile = DeviceProfile::new("admitted Host covers");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::ZERO),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let provider = |op, bytes| {
        let mut provider = AcceleratorEp::new(vec![op]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_required_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]));
        provider.hardware_profile = Some(
            EpHardwareProfile::from_device_profile(profile.clone())
                .with_dispatch_overhead(Duration::ZERO),
        );
        provider.return_host_artifact = true;
        Arc::new(provider)
    };
    let prefix = provider("Neg", 16);
    let slow = provider("Relu", 1_000);
    let fast = provider("Relu", 8);
    let slots = crate::ExecutionProviderOrder::new(prefix.clone())
        .then(slow.clone())
        .then(fast.clone());
    let providers = [prefix.clone(), slow.clone(), fast.clone()];
    let mut trials = 0;
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(slots)
        .placement_cost_model(model)
        .compiled_host_placement(move |plan| {
            let [first, second] = plan.partitions.as_slice() else {
                panic!("expected the common prefix and one suffix");
            };
            assert_eq!(first.ep, EpId(0));
            assert_eq!(second.ep, EpId(1 + trials));
            assert_eq!(
                providers[0].host_work_queries.load(Ordering::Relaxed),
                trials as usize
            );
            assert_eq!(
                providers[1].host_work_queries.load(Ordering::Relaxed),
                trials as usize
            );
            assert_eq!(providers[2].host_work_queries.load(Ordering::Relaxed), 0);
            assert!(
                providers
                    .iter()
                    .all(|provider| { provider.compiled_host_claims.lock().unwrap().is_empty() })
            );
            trials += 1;
            Ok(true)
        })
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        let Err(error) = result else {
            panic!("disabled mixed placement must not split");
        };
        assert!(error.to_string().contains("NXRT_HETERO=0"), "{error}");
        for provider in [prefix, slow, fast] {
            assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 0);
        }
        return;
    }

    let mut session = result.unwrap();
    let plan = session.heterogeneous_plan().unwrap();
    assert_eq!(plan.partitions[1].ep, EpId(2));
    assert!(
        session
            .lowered_cover_cost()
            .unwrap()
            .total
            .is_some_and(|cost| !cost.is_lower_bound)
    );
    for provider in [&prefix, &slow, &fast] {
        assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 1);
    }
    assert!(slow.compiled_host_claims.lock().unwrap().is_empty());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn session_builder_executes_a_compiled_host_cover_with_caller_policy_and_metadata() {
    let graph = primitive_add_relu_graph();
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let mut add = AcceleratorEp::new(vec!["Add"]);
    add.device = DeviceId::cpu();
    add.host_model_paths = Some(ModelPathLog::default());
    add.host_lowered_work = Some(Arc::from([KernelStructure::from_bytes(8)
        .with_flops(0)
        .with_launch_count(0)]));
    add.return_host_artifact = true;
    let add = Arc::new(add);
    let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
    assert!(
        cpu.host_region_compiler().is_none(),
        "test provider starts without a compiler"
    );
    let order = crate::ExecutionProviderOrder::new(add.clone()).then(cpu);
    let prepared = crate::PreparedSessionModel {
        graph,
        weights,
        model_dir: PathBuf::from("."),
        model_path: None,
        metadata: nxrt_loader::ModelMetadata {
            producer_name: "compiled host builder fixture".into(),
            ..Default::default()
        },
    };
    let mut model = PlacementCostModel::new();
    let mut profile = DeviceProfile::new("compiled Host fixture");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    profile.compute_throughput.set(DataType::Float32, 1.0e6);
    model.set_device_profile(DeviceKey::cpu(), profile);
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(5)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let builder = || {
        crate::InferenceSession::builder()
            .prepared_model(prepared.clone())
            .execution_providers(order.clone())
            .compiled_host_placement(|_| Ok(true))
            .placement_cost_model(model.clone())
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0))
                    .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1)),
            )
    };
    let Err(error) = builder()
        .runtime_policy(crate::SessionRuntimePolicy::default().with_require_cuda(true))
        .build()
    else {
        panic!("compiled Host placement must reject a strict CUDA policy");
    };
    assert!(
        error.to_string().contains("disable require_cuda"),
        "{error}"
    );
    assert!(
        add.host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );

    if crate::session_build::hetero_placement_env_enabled(true) {
        let Err(error) = builder()
            .compiled_host_placement(|cover| {
                assert_eq!(cover.partitions.len(), 2);
                Ok(false)
            })
            .build()
        else {
            panic!("a resource decline must prevent compilation");
        };
        assert!(error.to_string().contains("resource-admitted"), "{error}");
        assert!(add.compiled_host_claims.lock().unwrap().is_empty());
    }

    if !crate::session_build::hetero_placement_env_enabled(true) {
        let Err(error) = builder().build() else {
            panic!("disabled mixed placement must not split");
        };
        assert!(error.to_string().contains("NXRT_HETERO=0"), "{error}");
        assert!(add.compiled_host_claims.lock().unwrap().is_empty());
        return;
    }
    let x = Tensor::from_f32(&[4], &[2., 2., -15., 25.]).unwrap();
    {
        let mut session = builder().build().unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        assert_eq!(plan.node_placement[&nodes[0]], EpId(0));
        assert_eq!(plan.node_placement[&nodes[1]], EpId(1));
        assert!(session.placement_plan().is_none());
        assert_eq!(
            session.model_metadata().producer_name,
            "compiled host builder fixture"
        );
        let cost = session.lowered_cover_cost().unwrap();
        assert_eq!(cost.regions.len(), 2);
        assert!(cost.regions.iter().all(Option::is_some));
        assert_eq!(
            cost.transfers,
            [Some(PlacementCost::estimate(Duration::from_micros(21), 16))]
        );
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [3., 0., 0., 5.]
        );
    }
    assert_eq!(*add.compiled_host_folding_only.lock().unwrap(), [false]);
    assert_eq!(*add.compiled_host_required_only.lock().unwrap(), [true]);
    assert!(
        add.compiled_host_claims
            .lock()
            .unwrap()
            .iter()
            .all(|claim| claim.lowered_work.is_some()),
        "the provider's offer stays intact even when its estimate is not used",
    );
}

#[test]
fn controlled_placement_selects_a_closed_host_cover() {
    let graph = fixed_private_if_graph();
    let store = weights();
    let cpu = linked_compile_only_cpu(&store, OnnxLoadLimits::default());
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, store)
        .execution_provider(cpu)
        .placement_control(PlacementControl::new().require_exclusive(EpId(0)))
        .build()
        .expect("placement must not send the eligible compile-only provider to leaf scoring");
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let placement = session.placement_plan().unwrap();
    assert!(placement.heterogeneous.is_compiled_host_cover());
    assert!(placement.heterogeneous.transfers.is_empty());
    let [whole] = placement.heterogeneous.partitions.as_slice() else {
        panic!("private control-flow bodies must be kept in one region");
    };
    assert_eq!(whole.ep, EpId(0));
    let source = placement.heterogeneous.legalized_graph.as_deref().unwrap();
    assert_eq!(source.opset_import(""), Some(11));
    assert_eq!(whole.nodes.len(), source.num_nodes());
    assert_eq!(source.subgraphs().len(), 2);
    let x = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    for (branch, expected) in [(1, [1., 0., 3., 0.]), (0, [-1., 0., -3., 0.])] {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[branch]).unwrap();
        assert_eq!(
            session
                .run(&[("x", &x), ("condition", &condition)])
                .unwrap()[0]
                .to_vec_f32(),
            expected,
        );
    }

    let mut flat = build_chain(&["Neg", "Relu"]);
    flat.set_opset_import("", 11);
    let store = weights();
    let limits = OnnxLoadLimits::default();
    let chosen = linked_compile_only_cpu(&store, limits);
    let control = PlacementControl::new().exclude_ep(EpId(1)).pin_region(
        crate::RegionSelector::Nodes([flat.nodes().keys().next().unwrap()].into()),
        EpId(0),
    );
    let build = |other, control| {
        crate::InferenceSession::builder()
            .model_graph(flat.clone(), store.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(chosen.clone()).then(other))
            .placement_control(control)
            .build()
    };
    for other in [
        linked_compile_only_cpu(&store, limits) as Arc<dyn ExecutionProvider>,
        cpu_slot(1).provider,
    ] {
        let closed = build(other, control.clone()).unwrap();
        let plan = &closed.placement_plan().unwrap().heterogeneous;
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            flat.nodes().keys().map(|id| (id, EpId(0))).collect()
        );
    }
    let pinned = build(
        cpu_slot(1).provider,
        PlacementControl::new().pin_region(
            crate::RegionSelector::Nodes([flat.nodes().keys().next().unwrap()].into()),
            EpId(0),
        ),
    )
    .unwrap();
    assert_eq!(
        pinned
            .placement_plan()
            .unwrap()
            .heterogeneous
            .node_placement[&flat.nodes().keys().next().unwrap()],
        EpId(0)
    );

    let probes = ProbeLog::default();
    let mut legacy = AcceleratorEp::new(vec!["Neg", "Relu"]);
    legacy.probes = Some(probes.clone());
    let order = crate::ExecutionProviderOrder::new(Arc::new(legacy)).then(chosen);
    let build_fixed = |control| {
        crate::InferenceSession::builder()
            .model_graph(flat.clone(), store.clone())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    let control = PlacementControl::new().require_exclusive(EpId(1));
    let result = build_fixed(control.clone().pin_region(
        crate::RegionSelector::Nodes(flat.nodes().keys().collect()),
        EpId(0),
    ));
    assert!(matches!(result, Err(SessionError::Internal(reason))
        if reason.contains("while require_exclusive demands EpId(1)")));
    let session = build_fixed(control).unwrap();
    let plan = &session.placement_plan().unwrap().heterogeneous;
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        flat.nodes().keys().map(|id| (id, EpId(1))).collect()
    );
    assert!(probes.lock().unwrap().is_empty());
}

#[test]
pub(super) fn controlled_host_cover_preserves_flat_custom_source() {
    let (mut graph, [inv, neg]) = custom_inverse_negation_graph();
    graph.set_opset_import("", 11);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let probes = ProbeLog::default();
    let mut standalone = AcceleratorEp::new(vec!["Neg"]);
    standalone.probes = Some(probes.clone());
    let order = crate::ExecutionProviderOrder::new(Arc::new(standalone));
    let build_order = |order, control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(control)
            .build()
    };
    let build = |owner, control| build_order(order.clone().then(owner), control);
    let check_source_and_output = |session: &mut crate::InferenceSession| {
        assert_eq!(session.graph().opset_import(""), Some(11));
        let domain = nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN;
        assert_eq!(session.graph().opset_import(domain), Some(1));
        assert_eq!(session.graph().node(inv).domain(), domain);
        let input = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0.5, 0., 0., -0.25]
        );
    };
    let scored = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let controls = [
        PlacementControl::new().require_exclusive(EpId(1)),
        PlacementControl::new().exclude_ep(EpId(0)),
    ];
    for control in controls.iter().cloned() {
        let mut session = build(cpu.clone(), control)
            .expect("the required Host compiler can cover the converted and custom nodes");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert!(plan.transfers.is_empty());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(inv, EpId(1)), (neg, EpId(1))])
        );
        check_source_and_output(&mut session);
    }
    let compiled = Arc::new(AtomicUsize::new(0));
    let partial = |op| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    for control in controls {
        let error = build(partial("linalg_inv"), control.clone())
            .err()
            .expect("the required Host compiler must admit the converted node");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary } if placement_summary.contains("Neg")),
            "{error}"
        );
        let error = build(partial("Neg"), control)
            .err()
            .expect("strict evidence for the changed node alone is not a complete cover");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("pkg.torch.aten::linalg_inv")
                    && placement_summary.contains("Host offer")),
            "{error}"
        );
    }
    assert_eq!(compiled.load(Ordering::SeqCst), 0);

    let cohort = |prefix, suffix| order.clone().then(partial(prefix)).then(partial(suffix));
    let control = PlacementControl::new().phase_override(
        crate::PhaseKind::General,
        crate::PhasePlacementOverride {
            excluded_eps: [EpId(0)].into(),
            ..Default::default()
        },
    );
    let converted = build_order(cohort("linalg_inv", "Neg"), control.clone());
    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut session = converted.expect("the eligible Host cohort can cover flat custom source");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(inv, EpId(1)), (neg, EpId(2))])
        );
        let [edge] = plan.transfers.as_slice() else {
            panic!("only the inverse result can cross between Host regions");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (graph.node(inv).outputs()[0].unwrap(), EpId(1), EpId(2))
        );
        check_source_and_output(&mut session);
        assert_eq!(compiled.load(Ordering::SeqCst), 2);
    } else {
        assert!(
            matches!(converted, Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary,
        }) if placement_summary.contains("forbids mixed covers"))
        );
        assert_eq!(compiled.load(Ordering::SeqCst), 0);
    }
    let before = compiled.load(Ordering::SeqCst);
    assert!(matches!(
        build_order(cohort("linalg_inv", "linalg_inv"), control.clone()),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary }) if placement_summary.contains("Neg")
    ));
    assert!(matches!(
        build_order(cohort("Neg", "Neg"), control),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("pkg.torch.aten::linalg_inv")
    ));
    assert_eq!(compiled.load(Ordering::SeqCst), before);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), scored);
    assert!(probes.lock().unwrap().is_empty());
}

#[test]
fn controlled_host_cover_preserves_the_source_opset() {
    let graph = fixed_private_if_graph();
    let store = weights();
    let cpu = linked_compile_only_cpu(&store, OnnxLoadLimits::default());
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    {
        let mut excluded = AcceleratorEp::new(vec!["Relu"]);
        excluded.host_model_paths = Some(ModelPathLog::default());
        let excluded_queries = excluded.host_model_paths.clone().unwrap();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), store.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(excluded)).then(cpu.clone()),
            )
            .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
            .build()
            .expect("a compiled Host cover needs no source opset conversion");
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        let placement = session.placement_plan().unwrap();
        let cover = &placement.heterogeneous;
        assert!(cover.is_compiled_host_cover());
        let [whole] = cover.partitions.as_slice() else {
            panic!("private control-flow bodies must be kept in one region");
        };
        assert_eq!(whole.ep, EpId(1));
        assert!(excluded_queries.lock().unwrap().is_empty());
        assert!(cover.transfers.is_empty());
        assert_eq!(session.graph().opset_import(""), Some(11));
        for (&(owner, ref attribute), original) in graph.subgraphs() {
            let body = session.graph().subgraph(owner, attribute).unwrap();
            assert_eq!(body.opset_imports(), original.opset_imports());
            assert!(body.nodes().values().any(|node| {
                node.op_type == "Unsqueeze"
                    && node.inputs().len() == 1
                    && node.attributes.contains_key("axes")
            }));
        }
        let x = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[0]).unwrap();
        assert_eq!(
            session
                .run(&[("x", &x), ("condition", &condition)])
                .unwrap()[0]
                .to_vec_f32(),
            [-1., 0., -3., 0.],
        );
    }
}

#[test]
pub(super) fn controlled_host_cover_ignores_an_excluded_standalone_registration() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let expanded = graph.create_named_value("expanded", DataType::Float32, static_shape([1, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    expand
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    let expand = graph.insert_node(expand);
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(expanded)], vec![y]));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiled = Arc::new(AtomicUsize::new(0));
    let host = |op| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let build = |excluded_device, tail: Arc<dyn ExecutionProvider>| {
        let mut excluded = AcceleratorEp::new(vec!["Unsqueeze", "Relu"]);
        excluded.device = excluded_device;
        excluded.must_not_probe = vec!["Constant", "Unsqueeze", "Relu"];
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(excluded))
                    .then(host("Unsqueeze"))
                    .then(tail),
            )
            .placement_control(PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    excluded_eps: [EpId(0)].into(),
                    ..Default::default()
                },
            ))
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let mut exclusive = AcceleratorEp::new(vec![]);
    exclusive.device = DeviceId::cpu();
    exclusive.compiled_regions_only = true;
    exclusive.exclusive_host = true;
    exclusive.host_model_paths = Some(ModelPathLog::default());
    exclusive.host_offers = Some(vec![]);
    let exclusive = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(Arc::new(exclusive))
                .then(linked_compile_only_cpu(&weights, limits))
                .then(cpu_slot(2).provider),
        )
        .placement_control(PlacementControl::new().exclude_ep(EpId(2)))
        .build();
    let selected = exclusive.unwrap();
    assert!(
        selected
            .heterogeneous_plan()
            .unwrap()
            .node_placement
            .values()
            .all(|&ep| ep == EpId(1))
    );
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
    let input = Tensor::from_f32(&[2], &[-2., 3.]).unwrap();
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
    let result = build(DeviceId::cpu(), host("Relu"));
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            matches!(result, Err(SessionError::HeterogeneousExecutionUnsupported {
            placement_summary,
        }) if placement_summary.contains("forbids mixed covers"))
        );
        assert_eq!(compiled.load(Ordering::SeqCst), 0);
        let mut session = build(DeviceId::cpu(), linked_compile_only_cpu(&weights, limits))
            .expect("a complete Host offer still works with mixing disabled");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(expand, EpId(2)), (relu, EpId(2))])
        );
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 3.]
        );
        return;
    }
    let mut session = result.expect("only the two non-excluded Host compilers participate");
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(expand, EpId(1)), (relu, EpId(2))])
    );
    assert_eq!(plan.transfers.len(), 1);
    let source = session.graph();
    assert_eq!(source.opset_import(""), Some(11));
    assert_eq!(source.node(expand).inputs(), &[Some(x)]);
    assert!(
        matches!(source.node(expand).attr("axes"), Some(Attribute::Ints(axes)) if axes == &[0])
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(compiled.load(Ordering::SeqCst), 2);
    let outputs = session.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].shape, [1, 2]);
    assert_eq!(outputs[0].to_vec_f32(), [0., 3.]);
}

#[test]
fn compiled_host_cover_ignores_excluded_leaf_probes() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let expanded = graph.create_named_value("expanded", DataType::Float32, static_shape([1, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut unsqueeze = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![expanded]);
    unsqueeze
        .attributes
        .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![0]));
    graph.insert_node(unsqueeze);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(expanded)], vec![y]));

    let mut excluded = AcceleratorEp::new(Vec::new());
    excluded.exclusive_host = true;
    excluded.must_not_probe.push("Unsqueeze");
    let paths = ModelPathLog::default();
    excluded.host_model_paths = Some(paths.clone());
    let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(crate::ExecutionProviderOrder::new(Arc::new(excluded)).then(cpu))
        .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
        .compiled_host_placement(|_| Ok(true))
        .build()
        .unwrap();
    let source = session.graph();
    let converted = source
        .nodes()
        .values()
        .find(|node| node.op_type == "Unsqueeze")
        .unwrap();
    assert_eq!(source.effective_opset(converted), Some(11));
    assert_eq!(converted.inputs().len(), 1);
    assert!(paths.lock().unwrap().is_empty());
    assert_eq!(
        session.heterogeneous_plan().unwrap().partitions[0].ep,
        EpId(1)
    );
    let x = Tensor::from_f32(&[2], &[-1., 3.]).unwrap();
    let outputs = session.run(&[("x", &x)]).unwrap();
    assert_eq!(outputs[0].shape, [1, 2]);
    assert_eq!(outputs[0].to_vec_f32(), [0., 3.]);
}

#[test]
fn host_offer_discovery_rejects_a_fork_that_weakens_provider_policy() {
    let forks = Arc::new(AtomicUsize::new(0));
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_compiler_forks = Some(forks.clone());
    provider.exclusive_host = true;
    let Err(error) = HostRegionOffers::query(
        &build_chain(&["Relu"]),
        weights(),
        None,
        vec![EpCandidate::from_provider(EpId(0), Arc::new(provider))],
        &Default::default(),
    ) else {
        panic!("a compiling fork must preserve exclusive graph ownership");
    };
    assert!(
        error
            .to_string()
            .contains("the fork changed graph exclusivity"),
        "{error}"
    );
    assert_eq!(forks.load(Ordering::Relaxed), 1);
}

#[test]
fn host_cover_discovery_honors_hard_controls_when_retaining_hints() {
    use nxrt_cost_model::{ExecutionPhase, PhaseKind};

    let graph = primitive_add_relu_graph();
    let order = graph.topological_order().unwrap();
    let [add, relu] = order.as_slice() else {
        panic!("expected Add and Relu");
    };
    let paths = ModelPathLog::default();
    let mut whole = AcceleratorEp::new(vec!["Add", "Relu"]);
    whole.host_model_paths = Some(paths.clone());
    let mut accelerator = AcceleratorEp::new(vec!["Add"]);
    accelerator.host_model_paths = Some(ModelPathLog::default());
    accelerator.return_host_artifact = true;
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates = vec![
        EpCandidate::from_provider(EpId(0), Arc::new(whole)),
        EpCandidate::from_provider(EpId(1), Arc::new(accelerator)),
        EpCandidate::from_provider(EpId(2), linked_compile_only_cpu(&weights, limits)),
    ];
    let selector = |id| crate::RegionSelector::Nodes([id].into());
    let pinned = PlacementControl::new()
        .pin_region(selector(*add), EpId(0))
        .phase(ExecutionPhase::Decode { batch_size: 1 })
        .phase_override(
            PhaseKind::Decode,
            crate::PhasePlacementOverride {
                pinned_regions: vec![(selector(*add), EpId(1)), (selector(*relu), EpId(2))],
                ..Default::default()
            },
        );
    let unseeded =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
            .unwrap();
    assert!(
        unseeded
            .search(PlacementCostModel::new(), pinned.clone(), |_| Ok(true))
            .is_err()
    );
    assert_eq!(paths.lock().unwrap().len(), 1);
    for (control, expected_queries) in [
        (pinned, 2),
        (PlacementControl::new().exclude_ep(EpId(0)), 2),
    ] {
        let snapshot = HostRegionOffers::query_with_control(
            &graph,
            weights.clone(),
            None,
            candidates.clone(),
            &limits,
            control.clone(),
        )
        .unwrap();
        assert_eq!(paths.lock().unwrap().len(), expected_queries);
        let selected = snapshot
            .search(PlacementCostModel::new(), control, |_| Ok(true))
            .unwrap();
        assert_eq!(selected.plan().partitions.len(), 2);
        assert_eq!(selected.plan().node_placement[add], EpId(1));
        assert_eq!(selected.plan().node_placement[relu], EpId(2));
        let mut session = selected.into_session().unwrap();
        let x = Tensor::from_f32(&[4], &[2., 2., -15., 25.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [3., 0., 0., 5.]
        );
    }

    let forks = Arc::new(AtomicUsize::new(0));
    let mut no_compiler = AcceleratorEp::new(vec!["Relu"]);
    no_compiler.device = DeviceId::cpu();
    no_compiler.host_compiler_forks = Some(forks.clone());
    let no_compiler = Arc::new(no_compiler);
    assert!(no_compiler.host_region_compiler().is_none());
    for control in [
        PlacementControl::new().exclude_ep(EpId(0)),
        PlacementControl::new().require_exclusive(EpId(2)),
    ] {
        let snapshot = HostRegionOffers::query_with_control(
            &graph,
            weights.clone(),
            None,
            vec![
                EpCandidate::from_provider(EpId(0), no_compiler.clone()),
                candidates[2].clone(),
            ],
            &limits,
            control.clone(),
        )
        .unwrap();
        let selected = snapshot
            .search(PlacementCostModel::new(), control, |_| Ok(true))
            .unwrap();
        assert_eq!(selected.plan().partitions.len(), 1);
        assert_eq!(selected.plan().partitions[0].ep, EpId(2));
    }
    assert_eq!(forks.load(Ordering::Relaxed), 0);
}

#[test]
fn host_cover_discovery_keeps_distinct_residual_estimates_only_when_priced() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let tail =
        SourceRegionClaim::from_membership(&view, &nodes[1..], |node| nodes[1..].contains(&node));
    let work = |bytes| {
        Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)])
    };
    let mut reversed = tail.clone();
    reversed.node_ids.reverse();
    let first_report = SourceRegionClaim {
        lowered_work: Some(work(64)),
        ..reversed.clone()
    };
    let cheaper = SourceRegionClaim {
        lowered_work: Some(work(32)),
        ..reversed.clone()
    };
    let reordered = SourceRegionClaim {
        lowered_work: Some(work(1)),
        ..tail
    };
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware =
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO);
    let mut model = PlacementCostModel::new();
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    for preparation in [
        crate::PreparationOptions::Fixed,
        crate::PreparationOptions::default(),
    ] {
        let mut first = AcceleratorEp::new(vec!["Relu"]);
        first.device = DeviceId::cpu();
        first.hardware_profile = Some(hardware.clone());
        first.host_model_paths = Some(ModelPathLog::default());
        first.host_lowered_work = Some(work(16));
        let mut fallback = AcceleratorEp::new(vec!["Relu", "Abs", "Neg"]);
        fallback.device = DeviceId::cpu();
        fallback.hardware_profile = Some(hardware.clone());
        fallback.host_model_paths = Some(ModelPathLog::default());
        fallback.host_work_failure = Some("an unknown duplicate must not request work");
        fallback.host_work_failure_for = Some(reversed.node_ids.clone());
        fallback.host_retained_offers = Some(vec![
            first_report.clone(),
            reversed.clone(),
            reordered.clone(),
            cheaper.clone(),
            cheaper.clone(),
        ]);
        let snapshot = HostRegionOffers::query_for_preparation(
            &graph,
            weights(),
            None,
            vec![
                EpCandidate::from_provider(EpId(0), Arc::new(first)),
                EpCandidate::from_provider(EpId(1), Arc::new(fallback)),
            ],
            &OnnxLoadLimits::default(),
            PlacementControl::new(),
            preparation,
        )
        .unwrap();
        let [prefix, whole, residual @ ..] = snapshot.offers() else {
            panic!("keep the original offers before residual discovery");
        };
        assert_eq!(whole.claim().node_ids.len(), 3);
        let expected: &[&SourceRegionClaim] = if preparation == crate::PreparationOptions::Fixed {
            &[&first_report, &cheaper]
        } else {
            &[&first_report]
        };
        assert_eq!(
            residual
                .iter()
                .map(HostRegionOffer::claim)
                .collect::<Vec<_>>(),
            expected
        );
        if let [first, cheaper_offer] = residual {
            let selected = snapshot
                .plan(
                    [vec![prefix, first], vec![prefix, cheaper_offer]],
                    model.clone(),
                    PlacementControl::new(),
                )
                .unwrap();
            let region = &selected.plan().partitions[1];
            assert_eq!(region.ep, EpId(1));
            let PartitionExecution::CompiledHost(offer) = &region.execution else {
                panic!("pricing must select an unchanged compiled Host offer");
            };
            assert_eq!(offer.claim.as_ref(), &cheaper);
            assert!(
                selected
                    .estimated_cost()
                    .is_some_and(|cost| !cost.is_lower_bound)
            );
        }
    }
}

#[test]
fn linked_cpu_host_work_prices_dense_unary_arithmetic() {
    let graph = build_chain(&["Abs", "Relu", "Sqrt", "Neg"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let offers = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![EpCandidate::from_provider(
            EpId(0),
            linked_compile_only_cpu(&weights, limits),
        )],
        &limits,
    )
    .unwrap();
    let [offer] = offers.offers() else {
        panic!("one closed CPU offer should cover Abs, ReLU, Sqrt, and Neg");
    };
    let work = offer
        .claim()
        .lowered_work
        .as_deref()
        .expect("all CPU unary kernels report work");
    assert_eq!(work.len(), 4);
    for kernel in work {
        assert_eq!(kernel.bytes_moved, 32);
        assert_eq!(kernel.flops, Some(4));
        assert_eq!(kernel.launch_count, 0);
    }
    let chosen = offers
        .search(PlacementCostModel::new(), PlacementControl::new(), |_| {
            Ok(true)
        })
        .unwrap();
    let mut session = chosen.into_session().unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 0., 4., 9.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0]
            .to_vec_f32()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        [-1., -0., -2., -3.].map(f32::to_bits)
    );
}

#[test]
fn linked_cpu_host_work_prices_dense_binary_arithmetic() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, doubled, difference, y] = ["x", "doubled", "difference", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    for (op, inputs, output) in [
        ("Add", [x, x], doubled),
        ("Sub", [doubled, x], difference),
        ("Mul", [difference, doubled], y),
    ] {
        graph.insert_node(Node::new(
            NodeId(0),
            op,
            inputs.map(Some).to_vec(),
            vec![output],
        ));
    }
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let offers = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![EpCandidate::from_provider(
            EpId(0),
            linked_compile_only_cpu(&weights, limits),
        )],
        &limits,
    )
    .unwrap();
    let [offer] = offers.offers() else {
        panic!("one closed CPU offer should cover Add, Sub, and Mul");
    };
    let work = offer
        .claim()
        .lowered_work
        .as_deref()
        .expect("all CPU binary kernels report work");
    assert_eq!(work.len(), 3);
    for kernel in work {
        assert_eq!(kernel.bytes_moved, 48);
        assert_eq!(kernel.flops, Some(4));
        assert_eq!(kernel.launch_count, 0);
    }
}

#[test]
fn linked_cpu_host_work_prices_only_supported_private_bodies() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let shape = static_shape([4]);
    let [a, b, sum] = ["a", "b", "sum"]
        .map(|name| graph.create_named_value(name, DataType::Float32, shape.clone()));
    graph.set_inputs(vec![a, b]);
    graph.set_outputs(vec![sum]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates: Vec<_> = [(0, 1.0e6), (1, 2.0e6)]
        .into_iter()
        .map(|(ep, rate)| {
            let mut profile = DeviceProfile::new("synthetic host profile");
            profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, rate)]);
            profile.compute_throughput.set(DataType::Float32, rate);
            EpCandidate::new(
                EpId(ep),
                linked_compile_only_cpu(&weights, limits),
                EpHardwareProfile::from_device_profile(profile)
                    .with_dispatch_overhead(Duration::ZERO),
            )
        })
        .collect();
    let snapshot =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
            .unwrap();
    for offer in snapshot.offers() {
        let [work] = offer
            .claim()
            .lowered_work
            .as_deref()
            .expect("dense FP32 CPU Add work")
        else {
            panic!("expected exactly one modeled kernel");
        };
        assert_eq!(work.bytes_moved, 48);
        assert_eq!(work.flops, Some(4));
        assert_eq!(work.launch_count, 0);
    }
    let fast = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(fast.plan().partitions[0].ep, EpId(1));
    let mut session = fast.into_session().unwrap();
    let left = Tensor::from_f32(&[4], &[1., -2., 3., 4.]).unwrap();
    let right = Tensor::from_f32(&[4], &[2., 2., -2., 1.]).unwrap();
    assert_eq!(
        session.run(&[("a", &left), ("b", &right)]).unwrap()[0].to_vec_f32(),
        [3., 0., 1., 5.]
    );
    assert_eq!(session.graph().opset_import(""), Some(13));

    graph.value_mut(b).set_shape(static_shape([1]));
    let broadcast =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
            .unwrap();
    assert!(
        broadcast
            .offers()
            .iter()
            .all(|offer| offer.claim().lowered_work.is_none())
    );
    let chosen = broadcast
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(chosen.plan().partitions[0].ep, EpId(0));
    let relu = HostRegionOffers::query(
        &build_chain(&["Relu"]),
        weights.clone(),
        None,
        candidates.clone(),
        &limits,
    )
    .unwrap();
    let work = relu.offers()[0].claim().lowered_work.as_deref().unwrap();
    assert_eq!(work[0].bytes_moved, 32);
    assert_eq!(work[0].flops, Some(4));
    graph.value_mut(b).set_shape(static_shape([4]));
    let activated = graph.create_named_value("activated", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(sum)],
        vec![activated],
    ));
    graph.set_outputs(vec![activated]);
    let block = HostRegionOffers::query(&graph, weights.clone(), None, candidates.clone(), &limits)
        .unwrap();
    assert_eq!(block.offers().len(), 2);
    for offer in block.offers() {
        assert_eq!(offer.claim().node_ids.len(), 2);
        let [add, relu] = offer.claim().lowered_work.as_deref().unwrap() else {
            panic!("the complete block must describe both kernels");
        };
        assert_eq!((add.bytes_moved, relu.bytes_moved), (48, 32));
        assert_eq!((add.flops, relu.flops), (Some(4), Some(4)));
        assert_eq!((add.launch_count, relu.launch_count), (0, 0));
    }
    let fast = block
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(fast.plan().partitions.len(), 1);
    assert_eq!(fast.plan().partitions[0].ep, EpId(1));
    let mut session = fast.into_session().unwrap();
    let right = Tensor::from_f32(&[4], &[2., -2., -2., 1.]).unwrap();
    assert_eq!(
        session.run(&[("a", &left), ("b", &right)]).unwrap()[0].to_vec_f32(),
        [3., 0., 1., 5.]
    );
    assert_eq!(session.graph().opset_import(""), Some(13));

    let mut wide = build_chain(&["Neg"]);
    for id in wide.values().keys().collect::<Vec<_>>() {
        wide.value_mut(id).set_dtype(DataType::Float64);
    }
    for source in [build_chain(&["Relu", "Tanh"]), wide] {
        let unmodeled =
            HostRegionOffers::query(&source, weights.clone(), None, candidates.clone(), &limits)
                .unwrap();
        assert_eq!(unmodeled.offers().len(), 2);
        assert!(unmodeled.offers().iter().all(|offer| {
            offer.claim().node_ids.len() == source.num_nodes()
                && offer.claim().lowered_work.is_none()
        }));
    }
}

#[test]
fn host_cover_search_skips_mixed_offers_from_an_exclusive_provider() {
    let graph = build_chain(&["Relu", "Abs"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
    };
    let mut exclusive = AcceleratorEp::new(vec!["Relu", "Abs"]);
    exclusive.host_model_paths = Some(ModelPathLog::default());
    exclusive.host_offers = Some(vec![offer(&nodes[..1]), offer(&nodes)]);
    exclusive.exclusive_host = true;
    let exclusive = Arc::new(exclusive);
    let mut tail = AcceleratorEp::new(vec!["Abs"]);
    tail.host_model_paths = Some(ModelPathLog::default());
    // These incompatible tails must not consume the bounded cover trials.
    tail.host_offers = Some(vec![offer(&nodes[1..]); 70]);
    let tail = Arc::new(tail);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: exclusive.clone(),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: tail.clone(),
        },
    ];
    let candidates = providers
        .iter()
        .map(|slot| EpCandidate::from_provider(slot.ep, slot.provider.clone()))
        .collect();
    let snapshot =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates, &limits).unwrap();
    let [first, whole, last, ..] = snapshot.offers() else {
        panic!("expected a partial and complete exclusive offer and ordinary alternatives");
    };
    let priority = vec![first, last];
    let model = PlacementCostModel::new();
    let control = PlacementControl::default();
    let plan = snapshot
        .plan(
            [priority.clone(), vec![whole]],
            model.clone(),
            control.clone(),
        )
        .unwrap();
    assert_eq!(plan.plan().partitions.len(), 1);
    assert_eq!(plan.plan().partitions[0].nodes, whole.claim.node_ids);
    let mut admitted = 0;
    let searched = snapshot
        .search(model.clone(), control.clone(), |candidate| {
            assert_eq!(
                candidate.partitions.len(),
                1,
                "exclusive admission must precede the resource callback"
            );
            assert_eq!(candidate.partitions[0].ep, EpId(0));
            admitted += 1;
            Ok(true)
        })
        .unwrap();
    assert_eq!(admitted, 1);
    assert_eq!(searched.plan().partitions[0].nodes, whole.claim.node_ids);

    let pinned = control.clone().pin_region(
        crate::RegionSelector::Nodes(last.claim.node_ids.iter().copied().collect()),
        EpId(1),
    );
    let rejected = [
        snapshot
            .plan([priority], model.clone(), control)
            .unwrap_err(),
        snapshot
            .search(model, pinned, |_| {
                panic!("incompatible cover reached resource admission")
            })
            .unwrap_err(),
        plan_with_selected_host_regions(
            &graph,
            &providers,
            vec![
                (first.ep(), first.claim().clone()),
                (last.ep(), last.claim().clone()),
            ],
            &weights,
            None,
            &limits,
        )
        .unwrap_err(),
    ];
    for error in rejected {
        assert!(
            error
                .to_string()
                .contains("requires exclusive graph ownership"),
            "{error}"
        );
    }
    assert!(exclusive.compiled_host_claims.lock().unwrap().is_empty());
    assert!(tail.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn forwarding_only_host_cover_has_no_scoped_allocation_owner() {
    use nxrt_ep_api::resources::{ExecutionResources, ResourceDomain};
    use nxrt_memory_governor::ProcessMemoryManager;

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(x);
    graph.add_output(x);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let snapshot = HostRegionOffers::query(
        &graph,
        weights.clone(),
        None,
        vec![EpCandidate::from_provider(
            EpId(0),
            linked_compile_only_cpu(&weights, limits),
        )],
        &limits,
    )
    .unwrap();
    let select = || {
        snapshot
            .search(
                PlacementCostModel::new(),
                PlacementControl::default(),
                |_| Ok(true),
            )
            .unwrap()
    };
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(
        select().into_session().unwrap().run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [3.],
    );
    let manager = ProcessMemoryManager::new().unwrap();
    let resources =
        Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), vec![]).unwrap());
    let Err(error) = select().into_session_with_resources(resources) else {
        panic!("a scoped cover needs a selected allocation provider");
    };
    assert!(
        error.to_string().contains("select a nonempty cover"),
        "{error}"
    );
}
