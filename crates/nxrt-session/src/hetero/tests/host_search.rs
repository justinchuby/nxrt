use super::*;

#[test]
fn pinned_host_assignment_basis_skips_repeated_dead_end_offers() {
    let graph = build_chain(&["Neg", "Relu", "Abs", "Neg"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let claim = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |index| members.contains(&index))
    };
    // The first fused offer leaves a pinned node that can only be covered
    // by the overlapping second offer. Repeats must not hide that alternative.
    let mut claims = vec![claim(&nodes[..2]); 80];
    claims.extend([claim(&nodes[..3]), claim(&nodes[3..])]);
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu", "Abs"]);
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.host_offers = Some(claims);
    let ep = EpId(0);
    let snapshot = HostRegionOffers::query(
        &graph,
        weights(),
        None,
        vec![EpCandidate::from_provider(ep, Arc::new(provider))],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let pinned = nodes[..3]
        .iter()
        .map(|&node| (view.node_id(node), (ep, String::new())))
        .collect();
    let basis = snapshot
        .independent_node_offers(&pinned)
        .unwrap()
        .expect("repeated dead ends must not hide the fused pinned cover");
    assert!(basis.uses_fused_pins);
    assert_eq!(
        basis.independent,
        HashSet::from([(ep, view.node_id(nodes[3]))])
    );
}

#[test]
fn host_cover_search_counts_identical_offers_only_once() {
    let graph = build_chain(&["Relu"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members = view.nodes().collect::<Vec<_>>();
    let claim = SourceRegionClaim::from_membership(&view, &members, |_| true);
    let mut distinct = claim.clone();
    distinct.lowered_work = Some(Arc::from([KernelStructure::from_bytes(24)]));
    let provider = |offers| {
        let mut ep = AcceleratorEp::new(vec!["Relu"]);
        ep.host_model_paths = Some(ModelPathLog::default());
        ep.host_offers = Some(offers);
        Arc::new(ep)
    };
    let mut repeated = vec![claim.clone(); 70];
    repeated.push(distinct);
    let snapshot = HostRegionOffers::query(
        &graph,
        weights(),
        None,
        vec![
            EpCandidate::from_provider(EpId(0), provider(repeated)),
            EpCandidate::from_provider(EpId(1), provider(vec![claim])),
        ],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut visited = Vec::new();
    let selected = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |plan| {
                let [part] = plan.partitions.as_slice() else {
                    panic!("the source is one whole region");
                };
                visited.push(part.ep);
                Ok(part.ep == EpId(1))
            },
        )
        .expect("repeated offers must not hide a later provider");
    assert_eq!(visited, [EpId(0), EpId(0), EpId(1)]);
    assert_eq!(selected.plan().partitions[0].ep, EpId(1));
}

#[test]
fn host_cover_search_keeps_invalid_symbolic_cuts_out_of_the_trial_budget() {
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let claim = |members: &[NodeId]| {
        let ids = members
            .iter()
            .map(|&node| view.node_index(node).unwrap())
            .collect::<Vec<_>>();
        SourceRegionClaim::from_membership(&view, &ids, |node| ids.contains(&node))
    };
    let invalid = claim(&[neg, nonzero]);
    let mut bad_offers = vec![invalid; 80];
    for (index, offer) in bad_offers.iter_mut().enumerate() {
        offer.lowered_work = Some(Arc::from([KernelStructure::from_bytes(index as u64)]));
    }
    bad_offers.push(claim(&[shape]));
    let candidate = |ep, offers| {
        let mut fixture = AcceleratorEp::new(vec![]);
        fixture.device = DeviceId::cpu();
        fixture.host_model_paths = Some(ModelPathLog::default());
        fixture.host_offers = Some(offers);
        fixture.return_host_artifact = true;
        fixture.inner = fixture
            .inner
            .with_host_region_compiler(caller_bound_compiler(&weights, limits));
        EpCandidate::from_provider(ep, Arc::new(fixture))
    };
    let bad = candidate(EpId(0), bad_offers);
    for (valid, admit) in [(true, true), (true, false), (false, false)] {
        let mut candidates = vec![bad.clone()];
        if valid {
            candidates.push(candidate(
                EpId(1),
                vec![claim(&[neg]), claim(&[nonzero, shape])],
            ));
        }
        let snapshot =
            HostRegionOffers::query(&graph, weights.clone(), None, candidates, &limits).unwrap();
        let mut admissions = 0;
        let selected = snapshot.search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |plan| {
                admissions += 1;
                assert!(plan.partitions.iter().all(|part| part.ep == EpId(1)));
                Ok(admit)
            },
        );
        if admit {
            let plan =
                selected.expect("invalid cuts cannot exhaust the search before the valid cover");
            assert_eq!(admissions, 1);
            let mut session = plan.into_session().unwrap();
            let x = Tensor::from_f32(&[1], &[-3.]).unwrap();
            assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_i64(), [1, 1]);
        } else {
            let error = selected.unwrap_err().to_string();
            assert!(!error.contains("within its trial limit"), "{error}");
            if valid {
                assert!(
                    error.contains("a complete Host cover did not meet the resource constraints"),
                    "{error}"
                );
                assert!(!error.contains("(coords)"), "{error}");
            } else {
                assert!(
                    error.contains("(ai.onnx::Neg)")
                        && error.contains("Rejected boundary:")
                        && error.contains("(coords) has unknown rank or symbolic shape"),
                    "{error}"
                );
            }
            assert_eq!(admissions, usize::from(valid));
        }
    }
}

#[test]
fn host_cover_search_limits_resource_admission_trials() {
    let graph = primitive_add_relu_graph();
    let mut host = AcceleratorEp::new(vec!["Add", "Relu"]);
    host.host_model_paths = Some(ModelPathLog::default());
    let host: Arc<dyn ExecutionProvider> = Arc::new(host);
    let candidates = (0..80)
        .map(|index| EpCandidate::from_provider(EpId(index), host.clone()))
        .collect();
    let snapshot = HostRegionOffers::query(
        &graph,
        weights(),
        None,
        candidates,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut attempts = 0;
    let failure = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| {
                attempts += 1;
                Ok(false)
            },
        )
        .unwrap_err();
    assert_eq!(attempts, graph.num_nodes() + 64);
    assert!(
        failure.to_string().contains("within its trial limit"),
        "{failure}"
    );
}

#[test]
fn whole_owner_filter_preserves_only_exact_registered_boundaries() {
    let graph = build_chain(&["Neg", "Relu"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let nodes: Vec<_> = view.nodes().collect();
    let full = SourceRegionClaim::from_membership(&view, &nodes, |_| true);
    let prefix = SourceRegionClaim::from_membership(&view, &nodes[..1], |node| node == nodes[0]);
    let mut extra = full.clone();
    extra.output_values.push(prefix.output_values[0]);
    let mut incomplete = full.clone();
    incomplete.output_values.clear();
    let offers = [extra, incomplete, full.clone(), prefix.clone()]
        .into_iter()
        .enumerate()
        .map(|(index, claim)| HostRegionOffer::new(&cpu_slot(index as u32), claim, &ports))
        .collect();
    let mut snapshot = HostRegionOffers {
        source: Arc::new(graph),
        weights: weights(),
        model_path: None,
        candidates: Vec::new(),
        offers,
        limits: OnnxLoadLimits::default(),
        preparation: crate::PreparationOptions::Fixed,
        required_work_collected: false,
    };
    assert!(snapshot.offers[0].boundary.is_closed());
    let missing = snapshot.retain_exact_whole_offers(&BTreeSet::from([EpId(0), EpId(1), EpId(2)]));
    assert_eq!(missing, BTreeSet::from([EpId(0), EpId(1)]));
    assert_eq!(snapshot.offers.len(), 2);
    assert_eq!(snapshot.offers[0].claim(), &full);
    assert_eq!(snapshot.offers[1].claim(), &prefix);
}

#[test]
fn host_cover_search_backtracks_without_splitting_an_unschedulable_offer() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, c, d] = ["x", "a", "b", "c", "d"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.add_input(x);
    graph.set_outputs(vec![c, d]);
    let [a, b, c, d] = [("Abs", x, a), ("Neg", x, b), ("Relu", b, c), ("Relu", a, d)].map(
        |(op, input, output)| {
            graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]))
        },
    );
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let mut host = AcceleratorEp::new(vec!["Abs", "Neg", "Relu"]);
    host.host_model_paths = Some(ModelPathLog::default());
    let host: Arc<dyn ExecutionProvider> = Arc::new(host);
    let (candidates, offers) = [vec![a, c], vec![b, d], vec![a, b, c, d]]
        .into_iter()
        .enumerate()
        .map(|(index, members)| {
            let ep = EpId(index as u32);
            let nodes: Vec<_> = members
                .iter()
                .map(|&id| view.node_index(id).unwrap())
                .collect();
            let claim =
                SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node));
            let provider = ProviderPlacement {
                ep,
                provider: host.clone(),
            };
            (
                EpCandidate::from_provider(ep, host.clone()),
                HostRegionOffer::new(&provider, claim, &OrtGraphView::new(&view)),
            )
        })
        .unzip();
    let snapshot = HostRegionOffers {
        source: Arc::new(graph),
        weights: weights(),
        model_path: None,
        candidates,
        offers,
        limits: OnnxLoadLimits::default(),
        preparation: crate::PreparationOptions::Fixed,
        required_work_collected: true,
    };
    let mut admitted = 0;
    let plan = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |cover| {
                assert_eq!(cover.partitions[0].ep, EpId(2));
                admitted += 1;
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(admitted, 1);
    assert_eq!(plan.plan().partitions.len(), 1);
    assert_eq!(plan.plan().partitions[0].nodes, [a, b, c, d]);
}

#[test]
fn ordered_host_completion_backtracks_without_replacing_priority_regions() {
    let graph = build_chain(&["Neg", "Relu", "Sigmoid", "Abs", "Tanh"]);
    let order = graph.topological_order().unwrap();
    let &[neg, relu, sigmoid, abs, tanh] = order.as_slice() else {
        panic!("expected five source nodes");
    };
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let nodes: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node))
    };
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.host_model_paths = Some(ModelPathLog::default());
    let primary = Arc::new(primary);
    let weights = weights();
    let limits = OnnxLoadLimits::default();

    for (symbolic, compatible_alternative) in [(false, false), (true, true), (true, false)] {
        let mut graph = graph.clone();
        if symbolic {
            let value = graph.node(relu).output_values().next().unwrap();
            let rows = graph.intern_symbol("rows");
            graph.value_mut(value).set_shape(vec![rows.into()]);
        }
        let mut tail = AcceleratorEp::new(vec!["Relu", "Sigmoid", "Abs", "Tanh"]);
        tail.host_model_paths = Some(ModelPathLog::default());
        let mut offers = vec![
            offer(&[relu, sigmoid, abs]),
            offer(&[relu]),
            offer(&[sigmoid, abs, tanh]),
        ];
        if compatible_alternative {
            offers.extend([offer(&[relu, sigmoid]), offer(&[abs, tanh])]);
        }
        tail.host_offers = Some(offers);
        let tail = Arc::new(tail);
        let mut providers = [
            ProviderPlacement {
                ep: EpId(0),
                provider: primary.clone(),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: tail.clone(),
            },
        ];
        let plan = OrderedHostSource::new(&Arc::new(graph.clone()), &weights, &limits, None).plan(
            &mut providers,
            Default::default(),
            None,
        );
        if !symbolic || compatible_alternative {
            let plan = plan.unwrap().expect("complete Host cover");
            let selected: Vec<_> = plan
                .partitions
                .iter()
                .map(|part| {
                    assert!(matches!(
                        part.execution,
                        PartitionExecution::CompiledHost(_)
                    ));
                    (part.ep, part.nodes.as_slice())
                })
                .collect();
            let (first, last) = if symbolic {
                (&[relu, sigmoid][..], &[abs, tanh][..])
            } else {
                (&[relu][..], &[sigmoid, abs, tanh][..])
            };
            assert_eq!(
                selected,
                [(EpId(0), &[neg][..]), (EpId(1), first), (EpId(1), last)]
            );
            assert_eq!(plan.transfers.len(), 1);
            assert_eq!(
                plan.transfers[0].value,
                graph.node(neg).output_values().next().unwrap()
            );
        } else {
            let error = plan.unwrap_err();
            assert!(error.to_string().contains("Tanh"), "{error}");
        }
        assert_eq!(
            tail.host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            1
        );
        assert!(tail.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn selected_host_offers_keep_their_lowered_work_after_topological_ordering() {
    use crate::placement::{EpCandidate, PlacementPlanner};

    fn slot(
        id: u32,
        op: &'static str,
        work_bytes: Option<u64>,
        shared_with: Option<Arc<dyn ExecutionProvider>>,
    ) -> ProviderPlacement {
        let mut provider = AcceleratorEp::new(vec![op]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_buffer_fallback = shared_with;
        provider.host_lowered_work = work_bytes.map(|bytes| {
            Arc::from([KernelStructure::from_bytes(bytes)
                .with_flops(0)
                .with_launch_count(0)])
        });
        ProviderPlacement {
            ep: EpId(id),
            provider: Arc::new(provider),
        }
    }

    let graph = primitive_add_relu_graph();
    let add = slot(0, "Add", Some(100), None);
    let relu = slot(1, "Relu", Some(50), None);
    // Discover the consumer first, then order the cover for execution.
    let providers = [relu, add.clone()];
    let original = weights();
    let plan = plan_with_host_region_discovery(&graph, &providers, &original, &Default::default())
        .unwrap();
    assert_eq!(plan.partitions[0].ep, add.ep);
    assert_eq!(plan.transfers.len(), 1);
    let candidates = |providers: &[ProviderPlacement]| {
        providers
            .iter()
            .map(|slot| {
                let (bandwidth, dispatch) = if slot.ep == EpId(0) {
                    (2.0e6, 7)
                } else {
                    (1.0e6, 9)
                };
                let mut profile = DeviceProfile::new(slot.provider.name());
                profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, bandwidth)]);
                EpCandidate::new(
                    slot.ep,
                    slot.provider.clone(),
                    EpHardwareProfile::from_device_profile(profile)
                        .with_dispatch_overhead(Duration::from_micros(dispatch)),
                )
            })
            .collect()
    };
    let uncalibrated = PlacementPlanner::new(candidates(&providers));
    let unpriced_copy = uncalibrated.lowered_cover_cost(&graph, &plan).unwrap();
    assert!(unpriced_copy.regions.iter().all(Option::is_some));
    assert_eq!(unpriced_copy.transfers, [None]);
    assert_eq!(unpriced_copy.total, None);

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
    let calibrated = PlacementPlanner::new(candidates(&providers)).with_cost_model(model.clone());
    assert_eq!(
        calibrated.estimate_lowered_cover(&graph, &plan).unwrap(),
        Some(PlacementCost::estimate(Duration::from_micros(135), 166)),
    );

    let sharing = [
        slot(1, "Relu", Some(50), Some(add.provider.clone())),
        add.clone(),
    ];
    let candidates_with_sharing = candidates(&sharing);
    let offers = HostRegionOffers::query(
        &graph,
        weights(),
        None,
        candidates_with_sharing.clone(),
        &Default::default(),
    )
    .unwrap();
    let selected = offers
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |plan| Ok(plan.transfers.is_empty()),
        )
        .unwrap();
    let shared = selected.plan();
    assert!(shared.transfers.is_empty());
    assert!(selected.cost_breakdown().transfers.is_empty());
    assert_eq!(
        PlacementPlanner::new(candidates_with_sharing)
            .estimate_lowered_cover(&graph, shared)
            .unwrap(),
        Some(PlacementCost::estimate(Duration::from_micros(116), 150)),
    );

    let unknown = [slot(1, "Relu", None, None), add];
    let replaced = PlacementPlanner::new(candidates(&unknown)).with_cost_model(model.clone());
    let error = replaced.estimate_lowered_cover(&graph, &plan).unwrap_err();
    assert!(error.to_string().contains("offering provider"));
    let error = plan
        .clone()
        .into_session(&graph, &original, &unknown, &Default::default())
        .and_then(|mut session| session.run(&[]))
        .expect_err("reject the replacement before compiling the first partition");
    assert!(error.to_string().contains("offering provider"));

    let plan =
        plan_with_host_region_discovery(&graph, &unknown, &original, &Default::default()).unwrap();
    let calibrated = PlacementPlanner::new(candidates(&unknown)).with_cost_model(model);
    assert_eq!(
        calibrated.estimate_lowered_cover(&graph, &plan).unwrap(),
        None
    );
}

#[test]
fn explicit_host_discovery_rejects_replaced_owners_before_compilation() {
    let graph = primitive_add_relu_graph();
    let mut host = AcceleratorEp::new(vec!["Add", "Relu"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    let host = Arc::new(host);
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: host.clone(),
    }];
    let limits = OnnxLoadLimits::default();
    let original = weights();
    let plan = plan_with_host_region_discovery(&graph, &providers, &original, &limits).unwrap();

    let error = plan
        .clone()
        .into_session(&graph, &weights(), &providers, &limits)
        .and_then(|mut session| session.run(&[]))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("initializer store from discovery"),
        "{error}"
    );
    let mut replaced = plan.clone();
    replaced.legalized_graph = Some(Arc::new(graph.clone()));
    let error = replaced
        .into_session(&graph, &original, &providers, &limits)
        .and_then(|mut session| session.run(&[]))
        .unwrap_err();
    assert!(error.to_string().contains("discovery source"), "{error}");
    assert!(host.compiled_host_claims.lock().unwrap().is_empty());

    // A plan observed during admission has not yet been selected.
    let offers = HostRegionOffers::query(
        &graph,
        original.clone(),
        None,
        vec![crate::placement::EpCandidate::new(
            providers[0].ep,
            host.clone(),
            EpHardwareProfile::from_device_profile(DeviceProfile::new(host.name())),
        )],
        &limits,
    )
    .unwrap();
    let mut observed = None;
    let _selected = offers
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |candidate| {
                observed = Some(candidate.clone());
                Ok(true)
            },
        )
        .unwrap();
    let error = observed
        .unwrap()
        .into_session(&graph, &original, &providers, &limits)
        .and_then(|mut session| session.run(&[]))
        .unwrap_err();
    assert!(
        error.to_string().contains("no bound discovery context"),
        "{error}"
    );
    assert!(host.compiled_host_claims.lock().unwrap().is_empty());

    let same_store = Arc::clone(&original);
    drop(original);
    let error = plan
        .into_session(&graph, &same_store, &providers, &limits)
        .and_then(|mut session| session.run(&[]))
        .unwrap_err();
    assert!(
        error.to_string().contains("recorded model source path"),
        "{error}"
    );
    assert_eq!(host.compiled_host_claims.lock().unwrap().len(), 1);
}

#[test]
fn compiled_host_partition_passes_the_original_offer_to_compile() {
    let graph = primitive_add_relu_graph();
    let mut host = AcceleratorEp::new(vec!["Add", "Relu"]);
    host.host_model_paths = Some(ModelPathLog::default());
    let host = Arc::new(host);
    let slot = ProviderPlacement {
        ep: EpId(0),
        provider: host.clone(),
    };
    let nodes = graph.topological_order().unwrap();
    let bias = graph.node(nodes[0]).inputs()[1].unwrap();
    let claim = SourceRegionClaim {
        node_ids: vec![nodes[1], nodes[0]],
        input_values: vec![bias, graph.inputs()[0]],
        output_values: graph.outputs().to_vec(),
        lowered_work: Some(Arc::from([
            KernelStructure::from_bytes(48).with_launch_count(0),
            KernelStructure::from_bytes(32).with_launch_count(0),
        ])),
    };
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let plan = plan_with_selected_host_regions(
        &graph,
        std::slice::from_ref(&slot),
        vec![(slot.ep, claim.clone())],
        &weights,
        None,
        &limits,
    )
    .unwrap();
    let mut changed = plan.clone();
    changed.partitions[0].inputs.swap(0, 1);
    let error = changed
        .into_session(&graph, &weights, std::slice::from_ref(&slot), &limits)
        .and_then(|mut session| session.run(&[]))
        .expect_err("a modified partition must not reach compilation");
    assert!(
        error
            .to_string()
            .contains("offered members or ordered ports")
    );
    assert!(host.compiled_host_claims.lock().unwrap().is_empty());

    let error = plan
        .into_session(&graph, &weights, &[slot], &limits)
        .and_then(|mut session| session.run(&[]))
        .expect_err("the fixture must stop at compilation");
    assert!(error.to_string().contains("recorded model source path"));
    assert_eq!(*host.compiled_host_claims.lock().unwrap(), [claim]);
}

#[test]
fn selected_host_regions_discover_compiled_fallback_without_reassigning_the_seed() {
    let graph = primitive_add_relu_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let path = std::path::absolute("selected-host-source.onnx").unwrap();
    let providers = [
        ProviderPlacement {
            ep: EpId(17),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        ProviderPlacement {
            ep: EpId(9),
            provider: linked_compile_only_cpu(&weights, limits),
        },
    ];
    let nodes = graph.topological_order().unwrap();
    let [add, relu] = nodes.as_slice() else {
        panic!("fixture requires Add followed by Relu");
    };
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let seed = SourceRegionClaim::query_with_retained_regions(
        providers[0].provider.as_ref(),
        &graph,
        &resolver,
        Some(&path),
        &[&[*relu]],
    )
    .unwrap()
    .pop()
    .unwrap();
    assert_eq!(seed.node_ids, [*add]);
    let relative_path = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(providers[0].ep, seed.clone())],
        &weights,
        Some(Path::new("relative.onnx")),
        &limits,
    )
    .unwrap_err();
    assert!(
        relative_path
            .to_string()
            .contains("absolute source model path")
    );
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(providers[0].ep, seed.clone())],
        &weights,
        Some(&path),
        &limits,
    )
    .unwrap();
    assert_eq!(plan.host_model_path.as_deref(), Some(path.as_path()));
    assert_eq!(plan.partitions.len(), 2);
    for (index, part) in plan.partitions.iter().enumerate() {
        assert_eq!(part.ep, providers[index].ep);
        assert_eq!(part.nodes, [nodes[index]]);
        assert!(matches!(
            part.execution,
            PartitionExecution::CompiledHost(_)
        ));
    }
    let source = plan.legalized_graph.as_deref().unwrap();
    assert_eq!(
        plan.partitions[0]
            .selected_source_offer(source, &providers[0].provider)
            .unwrap(),
        Some(&seed),
    );
    let x = Tensor::from_f32(&[4], &[-5., 4., -12., 30.]).unwrap();
    let inputs = [("x", &x)];
    let unrelated = Arc::new(WeightStore::new());
    let wrong_weights = plan
        .clone()
        .into_session(&graph, &unrelated, &providers, &limits)
        .and_then(|mut session| session.run(&inputs))
        .unwrap_err();
    assert!(
        wrong_weights
            .to_string()
            .contains("initializer store from discovery")
    );
    let outputs = plan
        .clone()
        .into_session(&graph, &weights, &providers, &limits)
        .and_then(|mut session| session.run(&inputs))
        .unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0., 1., 0., 10.]);

    let tail = SourceRegionClaim::query_with_retained_regions(
        providers[0].provider.as_ref(),
        &graph,
        &resolver,
        Some(&path),
        &[&[*add]],
    )
    .unwrap()
    .pop()
    .unwrap();
    assert_eq!(tail.node_ids, [*relu]);
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(providers[0].ep, tail)],
        &weights,
        Some(&path),
        &limits,
    )
    .expect("a retained input may come from an unassigned producer");
    assert_eq!(plan.node_placement[add], providers[1].ep);
    assert_eq!(plan.node_placement[relu], providers[0].ep);
    let outputs = plan
        .into_session(&graph, &weights, &providers, &limits)
        .and_then(|mut session| session.run(&inputs))
        .unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0., 1., 0., 10.]);
}

#[test]
fn malformed_selected_host_regions_fail_before_querying_fallback() {
    let graph = build_chain(&["Neg", "Relu", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let queries = ModelPathLog::default();
    let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
    fallback.host_model_paths = Some(queries.clone());
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: linked_compile_only_cpu(&weights, limits),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(fallback),
        },
    ];
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |ids: &[NodeId]| {
        let members: Vec<_> = ids.iter().map(|&id| view.node_index(id).unwrap()).collect();
        (
            EpId(0),
            SourceRegionClaim::from_membership(&view, &members, |node| members.contains(&node)),
        )
    };
    let mut missing_output = offer(&nodes[..1]);
    let escaping = missing_output.1.output_values.pop().unwrap();
    let mut missing_input = offer(&nodes[..1]);
    let external = missing_input.1.input_values.pop().unwrap();
    for (selected, reason) in [
        (
            vec![offer(&nodes[..1]), offer(&nodes[..1])],
            format!("overlap at source node #{} in claim #1", nodes[0].0),
        ),
        (
            vec![offer(&[nodes[0], nodes[2]])],
            "form a cyclic partition graph".into(),
        ),
        (
            vec![missing_output],
            format!(
                "escaping value #{} is missing from the output ports",
                escaping.0
            ),
        ),
        (
            vec![missing_input],
            format!(
                "external value #{} that is missing from the input ports",
                external.0
            ),
        ),
    ] {
        let error =
            plan_with_selected_host_regions(&graph, &providers, selected, &weights, None, &limits)
                .unwrap_err();
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains(&reason)),
            "{error}"
        );
        assert!(queries.lock().unwrap().is_empty());
    }
}

#[test]
fn compiled_host_split_passes_the_source_path_and_provider_policy() {
    let paths = ModelPathLog::default();
    let mut host = AcceleratorEp::new(vec!["Add"]);
    host.host_model_paths = Some(paths.clone());
    let host = Arc::new(host);
    let mut providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: host.clone(),
        },
        cpu_slot(1),
    ];
    let mut graph = primitive_add_relu_graph();
    graph.set_opset_import("", 29);
    let weights = Arc::new(WeightStore::new());
    let limits = OnnxLoadLimits::default();
    let model_path = std::path::absolute("selected-host-source.onnx").unwrap();
    let preparation = crate::PreparationOptions::Provider;
    let plan = plan_automatic_host_cover(
        &Arc::new(graph.clone()),
        &mut providers,
        &weights,
        &limits,
        Some(&model_path),
        preparation,
        None,
    )
    .unwrap()
    .into_plan()
    .expect("a compiled Add followed by a CPU Relu must split");
    let Err(error) = RegionPlanBuilder {
        weights: &weights,
        providers: &providers,
        memory_owner: &providers[0].provider,
        execution_resources: None,
        log_growing_symbols: false,
        preparation: crate::PreparationOptions::Fixed,
        limits: &limits,
        shared_weights: None,
    }
    .build(plan, &graph) else {
        panic!("the path probe must stop during compilation");
    };
    assert!(error.to_string().contains("recorded model source path"));
    assert_eq!(
        *paths.lock().unwrap(),
        [Some(model_path.clone()), Some(model_path)],
    );
    assert_eq!(*host.compiled_host_folding_only.lock().unwrap(), [false]);
}

#[test]
pub(super) fn costed_host_placement_keeps_private_shapes_in_a_multi_region_single_owner_cover() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut graph = private_symbolic_host_graph();
    let x = graph.inputs()[0];
    let negated = graph.create_named_value("negated", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![negated]));
    graph.add_output(negated);

    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                .then(linked_compile_only_cpu(&weights, limits)),
        )
        .placement_cost_model(PlacementCostModel::new())
        .placement_control(PlacementControl::new())
        .build()
        .expect("pricing cannot require a whole offer when one owner covers both branches");
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(plan.partitions.len(), 2);
    assert!(plan.partitions.iter().all(|region| region.ep == EpId(0)));
    assert!(plan.transfers.is_empty());
    let input = Tensor::from_f32(&[4], &[-1., 0., 2., 0.]).unwrap();
    let output = session.run(&[("x", &input)]).unwrap();
    assert_eq!(output[0].to_vec_i64(), [1, 2]);
    assert_eq!(output[1].to_vec_f32(), [1., 0., -2., 0.]);
}

#[test]
fn unpriced_host_search_ignores_estimate_only_variants() {
    let graph = build_chain(&["Neg", "Relu", "Abs"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let claim = |members: &[_]| {
        SourceRegionClaim::from_membership(&view, members, |index| members.contains(&index))
    };
    let prefix = claim(&nodes[..2]);
    let head = SourceRegionClaim {
        lowered_work: Some(Arc::from([KernelStructure::from_bytes(24)])),
        ..claim(&nodes[..1])
    };
    let tail = claim(&nodes[1..]);
    let offers = (1..=80)
        .map(|bytes| SourceRegionClaim {
            lowered_work: Some(Arc::from([KernelStructure::from_bytes(bytes)])),
            ..prefix.clone()
        })
        .chain([head.clone(), tail.clone()])
        .collect();
    let mut provider = AcceleratorEp::new(Vec::new());
    provider.device = DeviceId::cpu();
    provider.compiled_regions_only = true;
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.host_offers = Some(offers);
    let provider = Arc::new(provider);
    let weights = weights();
    let candidates = vec![EpCandidate::from_provider(EpId(0), provider.clone())];
    let plan = PlacementPlanner::new(candidates.clone())
        .plan(&graph, Some(&weights), &OnnxLoadLimits::default())
        .expect("repeated dead-end invocations must not hide a later closed split");
    // Explicit search normally compares prices, but optional rewrites make
    // these required-only reports inapplicable to the compiled program.
    let snapshot = HostRegionOffers::query_for_preparation(
        &graph,
        weights.clone(),
        None,
        candidates,
        &OnnxLoadLimits::default(),
        PlacementControl::new(),
        Default::default(),
    )
    .unwrap();
    let selected = snapshot
        .search(PlacementCostModel::new(), PlacementControl::new(), |_| {
            Ok(true)
        })
        .expect("optional rewrites must not let estimate-only variants hide a later closed split");
    for cover in [&plan.heterogeneous, selected.plan()] {
        assert!(cover.is_compiled_host_cover());
        let [first, second] = cover.partitions.as_slice() else {
            panic!("expected a closed split with two regions");
        };
        for (part, expected) in [(first, &head), (second, &tail)] {
            let PartitionExecution::CompiledHost(offer) = &part.execution else {
                panic!("the selected regions must retain their compiled Host offers");
            };
            assert_eq!(part.ep, EpId(0));
            assert_eq!(offer.claim.as_ref(), expected);
        }
    }
    assert!(selected.estimated_cost().is_none());
    assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
pub(super) fn compile_only_host_search_reserves_a_later_whole_offer() {
    struct PrefixOffers(Option<nxrt_executor::NativeGraphCompiler>);
    impl nxrt_ep_api::GraphKernelCompiler for PrefixOffers {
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
            let prefix = graph
                .nodes()
                .values()
                .find(|node| node.op_type == "Neg")
                .unwrap();
            let offer = SourceRegionClaim {
                node_ids: vec![prefix.id()],
                input_values: prefix.input_values().collect(),
                output_values: prefix.output_values().collect(),
                lowered_work: None,
            };
            let mut offers = vec![offer; 80];
            // Distinct work estimates cannot be deduplicated by the priced
            // search. No prefix can coexist with the whole offer.
            for (index, offer) in offers.iter_mut().enumerate() {
                offer.lowered_work = Some(Arc::from([KernelStructure::from_bytes(index as u64)]));
            }
            if let Some(native) = &self.0 {
                offers.extend(
                    native
                        .claim_host_regions(graph, leaf, retained, storage, scope)?
                        .into_iter()
                        .filter(|claim| claim.node_ids.len() == graph.num_nodes()),
                );
            }
            Ok(offers)
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            assert_eq!(request.nodes.len(), request.graph.num_nodes());
            self.0
                .as_ref()
                .expect("an incomplete provider must not compile")
                .compile_host_region(request, leaf, context)
        }

        fn compile(
            &self,
            _: nxrt_ep_api::GraphKernelRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &[Vec<usize>],
            _: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("an incomplete provider must not compile");
        }
    }

    let (graph, [_, _, shape]) = private_symbolic_host_graph_with_negation();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let host = |native| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(PrefixOffers(native))),
        )
    };
    let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
    for (pinned, excluded) in [(false, false), (true, false), (true, true)] {
        let first = host(None);
        let second = host(Some(nxrt_executor::NativeGraphCompiler::new(
            weights.clone(),
            limits,
        )));
        let control = if pinned {
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(1))
        } else {
            PlacementControl::new()
        };
        let control = if excluded {
            control.exclude_ep(EpId(0))
        } else {
            control
        };
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(first).then(second))
            .placement_cost_model(PlacementCostModel::new())
            .placement_control(control)
            .build()
            .unwrap_or_else(|error| {
                panic!("incomplete prefixes must not hide an exact whole offer (pinned={pinned}, excluded={excluded}): {error}")
            });
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("the later provider offered a whole program");
        };
        assert_eq!(region.ep, EpId(1));
        assert!(plan.is_compiled_host_cover());
        assert!(plan.transfers.is_empty());
        if pinned {
            assert!(matches!(
                session.placement_plan().unwrap().partitions[0].rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ));
        }
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [1, 1]
        );
    }
    if !crate::session_build::hetero_placement_env_enabled(true) {
        let admission_calls = Arc::new(AtomicUsize::new(0));
        let calls = admission_calls.clone();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(host(None)).then(host(Some(
                    nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                ))),
            )
            .compiled_host_placement(move |plan| {
                assert!(plan.is_compiled_host_cover());
                let [region] = plan.partitions.as_slice() else {
                    panic!("the complete whole offer should reach resource admission");
                };
                assert_eq!(region.ep, EpId(1));
                assert!(plan.transfers.is_empty());
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            })
            .build()
            .expect("explicit homogeneous placement must reach the reserved whole offer");
        assert_eq!(admission_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [1, 1]
        );
    }
}

#[test]
pub(super) fn compile_only_host_placement_keeps_private_symbols_inside_selected_regions() {
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let coords = graph.node(nonzero).output_values().next().unwrap();
    let negated = graph.node(neg).output_values().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiled_neg = Arc::new(AtomicUsize::new(0));
    let prefix = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Neg",
                requires_retained: false,
                compiled: compiled_neg.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let full = linked_compile_only_cpu(&weights, limits);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    if crate::session_build::hetero_placement_env_enabled(true) {
        let fixed_ports = EpHardwareProfile::new("fixed Host region ports")
            .with_dynamic_shape_support(crate::DynamicShapeSupport::FixedOnly);
        for fully_pinned in [false, true] {
            let mut candidates = vec![
                EpCandidate::new(EpId(0), prefix.clone(), fixed_ports.clone()),
                EpCandidate::new(EpId(1), full.clone(), fixed_ports.clone()),
            ];
            let mut control = PlacementControl::new();
            if fully_pinned {
                candidates.push(EpCandidate::from_provider(EpId(2), cpu_slot(2).provider));
                control = control
                    .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0))
                    .pin_region(
                        crate::RegionSelector::Nodes([nonzero, shape].into()),
                        EpId(1),
                    );
            }
            let plan = PlacementPlanner::new(candidates)
                .with_control(control)
                .plan(&graph, Some(&weights), &limits)
                .expect("fixed shape applies to region ports, not a private tensor");
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(plan.heterogeneous.node_placement[&neg], EpId(0));
            assert_eq!(plan.heterogeneous.node_placement[&nonzero], EpId(1));
        }
    }
    for (pin, exposed, related) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut graph = graph.clone();
        if exposed {
            graph.add_output(coords);
        }
        if related {
            let nxrt_ir::Dim::Symbolic(count) = graph.value(coords).shape()[1] else {
                panic!("expected a private count symbol");
            };
            let outside = graph.intern_symbol("outside");
            graph.symbol_unifications.push((count, outside));
        }
        let control = if pin {
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([shape].into()), EpId(1))
        } else {
            PlacementControl::new()
        };
        let previously_compiled = compiled_neg.load(Ordering::SeqCst);
        let result = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(prefix.clone()).then(full.clone()),
            )
            .placement_cost_model(PlacementCostModel::new())
            .placement_control(control)
            .build();
        let mixed = crate::session_build::hetero_placement_env_enabled(true);
        if !mixed && !exposed && !related {
            let mut session =
                result.expect("opting out still permits a complete cover on the pinned Host");
            let plan = session.heterogeneous_plan().unwrap();
            assert!(plan.partitions.iter().all(|region| region.ep == EpId(1)));
            assert!(
                plan.partitions
                    .iter()
                    .any(|region| region.nodes.contains(&nonzero) && region.nodes.contains(&shape))
            );
            assert!(plan.is_compiled_host_cover());
            assert!(plan.transfers.is_empty());
            if pin {
                let pinned = session
                    .placement_plan()
                    .unwrap()
                    .partitions
                    .iter()
                    .find(|region| region.nodes.contains(&shape))
                    .unwrap();
                assert!(matches!(
                    pinned.rationale,
                    crate::PlacementRationale::PinnedByCaller { .. }
                ));
            }
            let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
            assert_eq!(
                session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
                [1, 1]
            );
            assert_eq!(compiled_neg.load(Ordering::SeqCst), previously_compiled);
            continue;
        }
        if exposed || related {
            let error = result
                .err()
                .expect("invalid Host geometry must reject the cover");
            let expected = if exposed {
                "(coords) has unknown rank or symbolic shape"
            } else {
                "is not private to one Host region"
            };
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains(expected)),
                "{error}"
            );
            assert_eq!(compiled_neg.load(Ordering::SeqCst), previously_compiled);
            continue;
        }
        let mut session = result.expect("the intermediate is private to the Host region");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.partitions
                .iter()
                .map(|part| (part.ep, part.nodes.as_slice()))
                .collect::<Vec<_>>(),
            [(EpId(0), &[neg][..]), (EpId(1), &[nonzero, shape])]
        );
        let [transfer] = plan.transfers.as_slice() else {
            panic!("only the fixed Neg result crosses the Host boundary");
        };
        assert_eq!(transfer.value, negated);
        let input = Tensor::from_f32(&[1], &[-3.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [1, 1]
        );
        assert_eq!(compiled_neg.load(Ordering::SeqCst), previously_compiled + 1);
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
pub(super) fn compile_only_host_placement_names_required_hardware_limits() {
    let graph = build_chain(&["Relu", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let unrestricted =
        EpCandidate::from_provider(EpId(0), linked_compile_only_cpu(&weights, limits));
    let restricted = EpCandidate::new(
        EpId(1),
        linked_compile_only_cpu(&weights, limits),
        EpHardwareProfile::new("scalar-only Host").with_max_tensor_rank(0),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let partial = if crate::session_build::hetero_placement_env_enabled(true) {
        nodes[1]
    } else {
        nodes[0]
    };
    for (slots, control, expected_node) in [
        (vec![restricted.clone()], PlacementControl::new(), nodes[0]),
        (
            vec![unrestricted.clone(), restricted.clone()],
            PlacementControl::new().exclude_ep(EpId(0)),
            nodes[0],
        ),
        (
            vec![unrestricted.clone(), restricted.clone()],
            PlacementControl::new().pin_region(
                crate::RegionSelector::Nodes(nodes.iter().copied().collect()),
                EpId(1),
            ),
            nodes[0],
        ),
        (
            vec![unrestricted.clone(), restricted.clone()],
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1)),
            partial,
        ),
    ] {
        let error = PlacementPlanner::new(slots)
            .with_control(control)
            .plan(&graph, Some(&weights), &limits)
            .expect_err("the required Host owner cannot admit rank-one tensors");
        let expected = format!(
            "source node #{} ({})",
            expected_node.0,
            graph.node(expected_node).op_type,
        );
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains(&expected)
                    && placement_summary.contains("EpId(1)")
                    && placement_summary.contains("tensor rank 1")
                    && placement_summary.contains("limit of 0")),
            "{error}"
        );
    }
    let plan = PlacementPlanner::new(vec![restricted, unrestricted])
        .plan(&graph, Some(&weights), &limits)
        .expect("an unpinned hardware decline must leave the complete alternative available");
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert!(
        plan.heterogeneous
            .partitions
            .iter()
            .all(|region| region.ep == EpId(0))
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn fixed_compile_only_host_placement_preserves_region_boundary_errors() {
    let mut graph = private_symbolic_host_graph();
    let [nonzero, _] = graph.topological_order().unwrap().try_into().unwrap();
    let coords = graph.node(nonzero).output_values().next().unwrap();
    graph.add_output(coords);
    let (mut custom, _) = custom_inverse_negation_graph();
    let rows = nxrt_ir::Dim::Symbolic(custom.intern_symbol("rows"));
    custom
        .value_mut(custom.inputs()[0])
        .set_shape(vec![rows, rows]);
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (source, value) in [(graph, "coords"), (custom, "x")] {
        for (providers, control) in [
            (
                crate::ExecutionProviderOrder::new(cpu.clone()),
                PlacementControl::new(),
            ),
            (
                crate::ExecutionProviderOrder::new(cpu.clone()).then(cpu_slot(1).provider),
                PlacementControl::new().exclude_ep(EpId(1)),
            ),
            (
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(cpu.clone()),
                PlacementControl::new().require_exclusive(EpId(1)),
            ),
        ] {
            let error = crate::InferenceSession::builder()
                .model_graph(source.clone(), weights.clone())
                .execution_providers(providers)
                .placement_control(control)
                .build()
                .err()
                .expect("an exposed symbolic port cannot bind a fixed Host cover");
            let expected = format!("({value}) has unknown rank or symbolic shape");
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains(&expected)),
                "{error}"
            );
        }
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn exclusive_compile_only_host_placement_explains_incomplete_offers() {
    let weights = weights();
    let compiled = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op: "Relu",
                requires_retained: false,
                compiled: compiled.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (graph, reason) in [
        (primitive_add_relu_graph(), "Add"),
        (
            custom_inverse_negation_graph().0,
            "pkg.torch.aten::linalg_inv",
        ),
        (fixed_private_if_graph(), "no exact whole Host offer"),
    ] {
        let error = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(cpu.clone()),
            )
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build()
            .err()
            .expect("an incomplete cover cannot be selected");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("EpId(1)") && placement_summary.contains(reason)),
            "{error}"
        );
    }
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
fn exclusive_custom_host_placement_names_a_rejected_internal_cut() {
    struct SingletonOffers;

    impl nxrt_ep_api::GraphKernelCompiler for SingletonOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            _: &dyn ExecutionProvider,
            _: &[&[NodeId]],
            _: nxrt_ep_api::TensorBodyOutputStorage,
            _: nxrt_ep_api::GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            let cache = GraphViewCache::build(graph).unwrap();
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let mut offers: Vec<_> = view
                .nodes()
                .map(|node| {
                    SourceRegionClaim::from_membership(&view, &[node], |other| node == other)
                })
                .collect();
            let mut incomplete = offers[0].clone();
            incomplete.output_values.clear();
            offers.push(incomplete);
            Ok(offers)
        }

        fn compile_host_region(
            &self,
            _: nxrt_ep_api::TensorBodyRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("a rejected symbolic cut must not reach Compile");
        }

        fn compile(
            &self,
            _: nxrt_ep_api::GraphKernelRequest<'_>,
            _: Arc<dyn ExecutionProvider>,
            _: &[Vec<usize>],
            _: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            panic!("a rejected symbolic cut must not reach Compile");
        }
    }

    let mut graph = private_symbolic_host_graph();
    let nonzero = graph.topological_order().unwrap()[0];
    graph.set_opset_import("fixture.custom", 1);
    graph.node_mut(nonzero).set_domain("fixture.custom");
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SingletonOffers)),
    );
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let error = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(cpu))
        .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
        .build()
        .err()
        .expect("symbolic coordinates cannot cross the offered region boundary");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("EpId(1)")
                && placement_summary.contains("(coords) has unknown rank or symbolic shape")),
        "{error}"
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}
