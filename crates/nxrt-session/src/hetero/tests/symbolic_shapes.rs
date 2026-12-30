use super::*;

#[test]
fn cost_aware_host_placement_compares_private_symbolic_programs() {
    let graph = private_symbolic_host_graph();
    let nodes = graph.topological_order().unwrap();
    let intermediate = graph.node(nodes[0]).output_values().next().unwrap();
    let mut profile = DeviceProfile::new("calibrated fixed Host ports");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware = EpHardwareProfile::from_device_profile(profile)
        .with_dynamic_shape_support(crate::DynamicShapeSupport::FixedOnly)
        .with_dispatch_overhead(Duration::from_micros(7));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (exposed, complete, exclusive, first_bytes, second_bytes, expected) in [
        (false, true, false, Some(100), Some(20), Some((EpId(1), 27))),
        (false, true, false, Some(10), Some(20), Some((EpId(0), 17))),
        (false, true, false, Some(20), Some(20), Some((EpId(0), 27))),
        (false, true, false, Some(10), None, Some((EpId(0), 17))),
        (true, true, false, Some(100), Some(20), None),
        (false, false, false, Some(100), Some(20), None),
        (false, true, false, None, Some(20), None),
        (
            false,
            false,
            true,
            Some(100),
            Some(20),
            Some((EpId(0), 107)),
        ),
    ] {
        let mut graph = graph.clone();
        if exposed {
            graph.add_output(intermediate);
        }
        let cache = source_view_cache(&graph).unwrap();
        let view = nxrt_ir::GraphView::new(&graph, &cache);
        let members: Vec<_> = view.nodes().collect();
        let provider = |members: &[nxrt_ir::NodeIndex], bytes: Option<u64>, exclusive| {
            let mut offer =
                SourceRegionClaim::from_membership(&view, members, |n| members.contains(&n));
            offer.lowered_work = bytes.map(|bytes| {
                Arc::from([KernelStructure::from_bytes(bytes)
                    .with_flops(0)
                    .with_launch_count(0)])
            });
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.exclusive_host = exclusive;
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(vec![offer]);
            Arc::new(provider)
        };
        let first = provider(&members, first_bytes, exclusive);
        let second = provider(
            if complete { &members } else { &members[1..] },
            second_bytes,
            false,
        );
        let plan = PlacementPlanner::new(vec![
            EpCandidate::new(
                EpId(0),
                first.clone(),
                if exclusive {
                    hardware
                        .clone()
                        .with_dynamic_shape_support(crate::DynamicShapeSupport::Full)
                } else {
                    hardware.clone()
                },
            ),
            EpCandidate::new(EpId(1), second.clone(), hardware.clone()),
        ])
        .with_cost_model(PlacementCostModel::new())
        .plan(&graph, Some(&weights), &limits);
        if let Some((ep, micros)) = expected
            .filter(|_| !exclusive || crate::session_build::hetero_placement_env_enabled(true))
        {
            let plan = plan.expect("the private symbolic value is not a Host boundary");
            let [region] = plan.heterogeneous.partitions.as_slice() else {
                panic!("expected an exact whole Host program");
            };
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(region.ep, ep);
            assert_eq!(region.nodes, nodes);
            assert!(plan.heterogeneous.transfers.is_empty());
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
        }
        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        assert!(second.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn cost_aware_host_placement_keeps_split_offers_with_a_dead_symbolic_result() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([1, 1, 4]));
    let pooled = graph.create_named_value("pooled", DataType::Float32, static_shape([1, 1, 3]));
    let extent = graph.intern_symbol("dead_extent");
    let indices = graph.create_named_value(
        "unused_indices",
        DataType::Int64,
        vec![1.into(), 1.into(), extent.into()],
    );
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 1, 3]));
    graph.set_inputs(vec![input]);
    graph.set_outputs(vec![output]);
    let mut pool = Node::new(
        NodeId(0),
        "MaxPool",
        vec![Some(input)],
        vec![pooled, indices],
    );
    pool.attributes
        .insert("kernel_shape".into(), Attribute::Ints(vec![2]));
    let pool = graph.insert_node(pool);
    let relu = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(pooled)],
        vec![output],
    ));
    let make_offer = |id, from, to, bytes| SourceRegionClaim {
        node_ids: vec![id],
        input_values: vec![from],
        output_values: vec![to],
        lowered_work: Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)])),
    };
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware =
        EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO);
    let candidates = [(10, 300), (300, 10)]
        .into_iter()
        .enumerate()
        .map(|(i, (head, tail))| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(vec![
                make_offer(pool, input, pooled, head),
                make_offer(relu, pooled, output, tail),
            ]);
            EpCandidate::new(EpId(i as u32), Arc::new(provider), hardware.clone())
        })
        .collect();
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
    let weights = weights();
    let plan = PlacementPlanner::new(candidates)
        .with_cost_model(model)
        .plan(&graph, Some(&weights), &OnnxLoadLimits::default());
    if crate::session_build::hetero_placement_env_enabled(true) {
        let plan = plan.expect("the unused symbolic result never needs an independent boundary");
        assert!(plan.heterogeneous.is_compiled_host_cover());
        assert_eq!(plan.heterogeneous.node_placement[&pool], EpId(0));
        assert_eq!(plan.heterogeneous.node_placement[&relu], EpId(1));
        assert_eq!(plan.total_estimated_time, Some(Duration::from_micros(35)));
    } else {
        assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
    }
}

#[test]
fn fixed_host_placement_keeps_symbolic_intermediates_inside_static_ports() {
    let mut graph = private_symbolic_host_graph();
    let nodes = graph.topological_order().unwrap();
    let (nonzero, shape) = (nodes[0], nodes[1]);
    let coords = graph.node(nonzero).output_values().next().unwrap();
    let y = graph.outputs()[0];
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let providers = [
        cpu_slot(0),
        ProviderPlacement {
            ep: EpId(1),
            provider: linked_compile_only_cpu(&weights, limits),
        },
    ];
    let hardware = EpHardwareProfile::from_device_profile(DeviceProfile::new("fixed Host ports"))
        .with_dynamic_shape_support(crate::DynamicShapeSupport::FixedOnly);
    let mut legacy_capable = AcceleratorEp::new(vec!["NonZero", "Shape"]);
    legacy_capable.device = DeviceId::cpu();
    legacy_capable.host_model_paths = Some(ModelPathLog::default());
    let legacy_capable = Arc::new(legacy_capable);
    let budgeted = PlacementPlanner::new(
        providers
            .iter()
            .map(|slot| EpCandidate::from_provider(slot.ep, slot.provider.clone()))
            .collect(),
    )
    .with_control(
        PlacementControl::new()
            .require_exclusive(EpId(1))
            .max_device_bytes(EpId(1), 1 << 20),
    )
    .plan(&graph, Some(&weights), &limits);
    assert!(matches!(budgeted, Err(SessionError::UnsupportedOp { .. })));

    for control in [
        PlacementControl::new().require_exclusive(EpId(1)),
        PlacementControl::new().exclude_ep(EpId(0)),
    ] {
        let planner = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), providers[0].provider.clone()),
            EpCandidate::new(EpId(1), providers[1].provider.clone(), hardware.clone()),
        ])
        .with_control(control.clone());
        let plan = planner.plan(&graph, Some(&weights), &limits).unwrap();
        let [region] = plan.heterogeneous.partitions.as_slice() else {
            panic!("the selected region must own the symbolic intermediate");
        };
        assert_eq!(region.ep, EpId(1));
        assert_eq!(region.nodes, [nonzero, shape]);
        assert!(plan.heterogeneous.is_compiled_host_cover());
        let mut executor = SessionPlan::build(
            plan.heterogeneous,
            &graph,
            &weights,
            &providers,
            &providers[1].provider,
            None,
            &limits,
        )
        .unwrap();
        for (values, count) in [([1., 0., 3., 0.], 2_i64), ([1.; 4], 4)] {
            let x = Tensor::from_f32(&[4], &values).unwrap();
            let output = executor.run(&[("x", &x)]).unwrap();
            assert_eq!(
                output[0].as_bytes(),
                [1, count].map(i64::to_ne_bytes).concat()
            );
        }

        let mut exposed = graph.clone();
        exposed.add_output(coords);
        let error = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), providers[0].provider.clone()),
            EpCandidate::new(EpId(1), legacy_capable.clone(), hardware.clone()),
        ])
        .with_control(control)
        .plan(&exposed, Some(&weights), &limits)
        .unwrap_err();
        assert!(error.to_string().contains("FixedOnly"), "{error}");
    }

    let z = graph.create_named_value("z", DataType::Int64, static_shape([2]));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![z]));
    graph.set_outputs(vec![z]);
    let mut competing = AcceleratorEp::new(vec!["Neg"]);
    competing.device = DeviceId::cpu();
    competing.host_model_paths = Some(ModelPathLog::default());
    let error = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), Arc::new(competing)),
        EpCandidate::new(EpId(1), legacy_capable, hardware),
    ])
    .with_control(
        PlacementControl::new()
            .pin_region(
                crate::RegionSelector::Nodes([nonzero, shape].into()),
                EpId(1),
            )
            .pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0)),
    )
    .plan(&graph, Some(&weights), &limits)
    .unwrap_err();
    assert!(error.to_string().contains("FixedOnly"), "{error}");
}

#[test]
fn host_cover_skips_costing_unaddressable_ports_and_keeps_a_private_alternative() {
    let element_bytes = std::mem::size_of::<f32>();
    for (extent, case) in [
        (usize::MAX / element_bytes + 1, "byte count"),
        (isize::MAX as usize / element_bytes, "padded layout"),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
        let target = graph.create_named_value("target", DataType::Int64, static_shape([1]));
        graph.set_initializer(target, inline_i64(&[1], &[i64::try_from(extent).unwrap()]));
        let huge = graph.create_named_value("huge", DataType::Float32, static_shape([extent]));
        let y = graph.create_named_value("y", DataType::Int64, static_shape([1]));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        let expand = graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(x), Some(target)],
            vec![huge],
        ));
        let shape = graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(huge)], vec![y]));
        let provider = |id, ops, refuse_cost: bool| {
            let mut provider = AcceleratorEp::new(ops);
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_work_failure =
                refuse_cost.then_some("unaddressable Host port was priced");
            EpCandidate::from_provider(EpId(id), Arc::new(provider))
        };
        let control = PlacementControl::new();
        let offers = HostRegionOffers::query_for_preparation(
            &graph,
            weights(),
            None,
            vec![
                provider(0, vec!["Expand"], true),
                provider(1, vec!["Shape"], true),
                provider(2, vec!["Expand", "Shape"], false),
            ],
            &OnnxLoadLimits::default(),
            control.clone(),
            crate::PreparationOptions::Fixed,
        )
        .unwrap_or_else(|error| panic!("{case} overflow: {error}"));
        let cover = offers
            .search(PlacementCostModel::new(), control, |_| Ok(true))
            .unwrap();
        let [region] = cover.plan().partitions.as_slice() else {
            panic!("the unaddressable intermediate must stay private");
        };
        assert_eq!(region.ep, EpId(2));
        assert_eq!(region.nodes, [expand, shape]);
    }
}

#[test]
fn malformed_retained_host_geometry_fails_before_querying_fallback() {
    let (mut graph, [_, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let coords = graph.node(nonzero).output_values().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let queries = ModelPathLog::default();
    let mut fallback = AcceleratorEp::new(vec!["Neg", "NonZero", "Shape"]);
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
    let plan = |graph: &Graph, members: &[NodeId]| {
        let cache = source_view_cache(graph).unwrap();
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let nodes: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        let offer = SourceRegionClaim::from_membership(&view, &nodes, |id| nodes.contains(&id));
        plan_with_selected_host_regions(
            graph,
            &providers,
            vec![(EpId(0), offer)],
            &weights,
            None,
            &limits,
        )
    };

    let error = plan(&graph, &[nonzero]).unwrap_err();
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("(coords)") && placement_summary.contains("fixed shapes")),
        "{error}"
    );
    assert!(queries.lock().unwrap().is_empty());

    let other_coords = graph.create_named_value(
        "other_coords",
        DataType::Int64,
        graph.value(coords).shape().to_vec(),
    );
    let dims = graph.create_named_value("other_dims", DataType::Int64, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(graph.inputs()[0])],
        vec![other_coords],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(other_coords)],
        vec![dims],
    ));
    graph.add_output(dims);
    let error = plan(&graph, &[nonzero, shape]).unwrap_err();
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("spans Host regions")),
        "{error}"
    );
    assert!(queries.lock().unwrap().is_empty());
}

#[test]
fn compiled_host_rejects_late_kernel_sized_boundary_before_cache_publication() {
    // The final producer only specializes after NonZero runs. Its declared
    // output size must not authorize an independent caller buffer.
    let mut graph = private_symbolic_host_graph();
    let last = graph.value(graph.outputs()[0]).producer().unwrap();
    graph.node_mut(last).set_op_type("Unique");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: linked_compile_only_cpu(&weights, limits),
    }];
    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    for data in [[1., 0., 3., 0.], [1.; 4], [1., 0., 3., 0.]] {
        let x = Tensor::from_f32(&[4], &data).unwrap();
        let error = executor.run(&[("x", &x)]).unwrap_err().to_string();
        assert!(error.contains("ai.onnx::Unique"), "{error}");
        assert!(error.contains("runtime cardinality may differ"), "{error}");
    }
}

#[test]
fn compiled_host_cover_keeps_data_dependent_shapes_inside_the_offer() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let count = graph.intern_symbol("nonzero_count");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let coords = graph.create_named_value(
        "coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)],
    );
    let dimensions = graph.create_named_value("dimensions", DataType::Int64, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    let nonzero = graph.insert_node(Node::new(NodeId(0), "NonZero", vec![Some(x)], vec![coords]));
    let shape = graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(coords)],
        vec![dimensions],
    ));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(dimensions)], vec![y]));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let providers = [EpId(0), EpId(1)].map(|ep| ProviderPlacement {
        ep,
        provider: linked_compile_only_cpu(&weights, limits),
    });
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let mut seeds = SourceRegionClaim::query_with_retained_regions(
        providers[0].provider.as_ref(),
        &graph,
        &resolver,
        None,
        &[&[neg]],
    )
    .unwrap();
    assert_eq!(seeds.len(), 1);
    let seed = seeds.pop().unwrap();
    assert_eq!(seed.node_ids, [nonzero, shape]);
    let mut bad_hint = AcceleratorEp::new(vec!["NonZero"]);
    bad_hint.host_model_paths = Some(ModelPathLog::default());
    bad_hint.host_work_failure = Some("a symbolic Host port is not eligible for costing");
    let mut hint = AcceleratorEp::new(vec!["NonZero", "Shape"]);
    hint.host_model_paths = Some(ModelPathLog::default());
    let snapshot = HostRegionOffers::query_for_preparation(
        &graph,
        weights.clone(),
        None,
        vec![
            EpCandidate::from_provider(EpId(0), Arc::new(bad_hint)),
            EpCandidate::from_provider(EpId(1), Arc::new(hint)),
            EpCandidate::from_provider(EpId(2), providers[1].provider.clone()),
        ],
        &limits,
        PlacementControl::default(),
        crate::PreparationOptions::Fixed,
    )
    .unwrap();
    assert_eq!(snapshot.offers()[0].claim().node_ids, [nonzero]);
    let ranked = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(ranked.plan().partitions.len(), 2);
    assert_eq!(ranked.plan().partitions[0].nodes, [nonzero, shape]);
    assert_eq!(ranked.plan().partitions[0].ep, EpId(1));
    assert_eq!(ranked.plan().partitions[1].nodes, [neg]);
    assert_eq!(ranked.plan().partitions[1].ep, EpId(2));
    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(0), seed)],
        &weights,
        None,
        &limits,
    )
    .unwrap();
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, dimensions);
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        None,
        &limits,
    )
    .unwrap();
    let first = executor.native_regions().next().unwrap().graph();
    assert_eq!(first.outputs(), &[dimensions]);
    assert!(first.nodes().values().any(|node| node.op_type == "NonZero"));
    assert!(
        first
            .nodes()
            .values()
            .all(|node| !node.has_runtime_artifact())
    );
    let mut verify = executor.verify_sibling(Default::default(), None).unwrap();
    assert!(std::ptr::eq(
        executor.native_regions().next().unwrap().graph(),
        verify.native_regions().next().unwrap().graph(),
    ));
    for (input, count) in [
        ([1., 0., 3., 0.], 2),
        ([1.; 4], 4),
        ([0.; 4], 0),
        ([0., 1., 0., 0.], 1),
        ([1.; 4], 4),
    ] {
        let x = Tensor::from_f32(&[4], &input).unwrap();
        let feeds = [("x", &x)];
        let outputs = executor.run(&feeds).unwrap();
        assert_eq!(outputs[0].to_vec_i64(), [-1_i64, -count]);
        assert_byte_identical(&outputs, &verify.run(&feeds).unwrap());
    }

    let plan_split = |graph: &Graph, members: [&[NodeId]; 2]| {
        let cache = source_view_cache(graph).unwrap();
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let claims = members
            .into_iter()
            .zip(&providers)
            .map(|(nodes, slot)| {
                let nodes: Vec<_> = nodes
                    .iter()
                    .map(|&id| view.node_index(id).unwrap())
                    .collect();
                let claim =
                    SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node));
                (slot.ep, claim)
            })
            .collect();
        plan_with_selected_host_regions(graph, &providers, claims, &weights, None, &limits)
    };
    // The same coordinates need a fixed shape if the cover exposes them.
    let error = plan_split(&graph, [&[nonzero], &[shape, neg]]).unwrap_err();
    assert!(error.to_string().contains("(coords)"), "{error}");
    assert!(error.to_string().contains("fixed shapes"), "{error}");

    let other_coords = graph.create_named_value(
        "other_coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)],
    );
    let other_output = graph.create_named_value("other_output", DataType::Int64, static_shape([2]));
    let other_nonzero = graph.insert_node(Node::new(
        NodeId(0),
        "NonZero",
        vec![Some(x)],
        vec![other_coords],
    ));
    let other_shape = graph.insert_node(Node::new(
        NodeId(0),
        "Shape",
        vec![Some(other_coords)],
        vec![other_output],
    ));
    graph.add_output(other_output);
    let error = plan_split(
        &graph,
        [&[nonzero, shape, neg], &[other_nonzero, other_shape]],
    )
    .unwrap_err();
    assert!(error.to_string().contains("spans Host regions"), "{error}");

    let total = graph.create_named_value("total", DataType::Int64, static_shape([2]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(y), Some(other_output)],
        vec![total],
    ));
    graph.set_outputs(vec![total]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let nodes: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &nodes, |node| nodes.contains(&node))
    };
    let joined = [nonzero, shape, neg, other_nonzero, other_shape];
    let mut snapshot_candidates: Vec<_> = [&joined[..3], &joined[..]]
        .into_iter()
        .enumerate()
        .map(|(index, members)| {
            let mut host = AcceleratorEp::new(vec!["NonZero", "Shape", "Neg"]);
            host.host_model_paths = Some(ModelPathLog::default());
            host.host_offers = Some(vec![offer(members)]);
            EpCandidate::from_provider(EpId(index as u32), Arc::new(host))
        })
        .collect();
    snapshot_candidates.push(EpCandidate::from_provider(
        EpId(2),
        providers[1].provider.clone(),
    ));
    let snapshot =
        HostRegionOffers::query(&graph, weights, None, snapshot_candidates, &limits).unwrap();
    assert_eq!(snapshot.offers()[0].claim().node_ids, joined[..3]);
    let compared = snapshot
        .search(
            PlacementCostModel::new(),
            PlacementControl::default(),
            |_| Ok(true),
        )
        .unwrap();
    assert_eq!(compared.plan().partitions.len(), 2);
    assert_eq!(compared.plan().partitions[0].nodes, joined);
    assert_eq!(compared.plan().partitions[0].ep, EpId(1));
    assert_eq!(compared.plan().partitions[1].nodes, [add]);
    assert_eq!(compared.plan().partitions[1].ep, EpId(2));
}

#[test]
fn shared_host_boundaries_follow_the_allocator_across_standalone_placement() {
    let graph = build_chain(&["Neg", "Abs", "Neg"]);
    let limits = OnnxLoadLimits::default();
    let cpu = cpu_slot(1);
    let mut host = AcceleratorEp::new(vec!["Neg"]);
    host.device = DeviceId::cpu();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_buffer_fallback = Some(cpu.provider.clone());
    let host = Arc::new(host);
    let slot = ProviderPlacement {
        ep: EpId(0),
        provider: host.clone(),
    };
    let original = [slot.clone(), cpu];
    let replacement = [slot, cpu_slot(1)];
    let weights = weights();
    for (providers, copies) in [(&replacement, 2), (&original, 0)] {
        let PlacementDecision::Heterogeneous(classified) =
            classify_placement(&graph, providers, &limits).unwrap()
        else {
            panic!("three standalone regions");
        };
        let selected = plan(&graph, providers, &limits).unwrap();
        let assigned = plan_assigned(Cow::Borrowed(&graph), false, providers, |id| {
            selected.node_placement.get(&id).copied()
        })
        .unwrap();
        for plan in [selected, *classified, assigned] {
            assert_eq!(plan.partitions.len(), 3);
            assert!(plan.partitions.iter().all(Partition::is_extracted));
            assert_eq!(plan.transfers.len(), copies);
            if copies == 0 {
                assert_eq!(
                    &*plan.shared_host_boundaries,
                    &[(EpId(0), EpId(1)), (EpId(1), EpId(0))]
                );
                let error = SessionPlan::build(
                    plan.clone(),
                    &graph,
                    &weights,
                    &replacement,
                    &replacement[1].provider,
                    None,
                    &limits,
                )
                .err()
                .expect("an unrelated CPU cannot reuse the old proof");
                assert!(
                    error.to_string().contains("lost its allocator proof"),
                    "{error}"
                );
            }
            let mut session = SessionPlan::build(
                plan,
                &graph,
                &weights,
                providers,
                &providers[1].provider,
                None,
                &limits,
            )
            .unwrap();
            for data in [[1., -2., 3., -4.], [-7., 8., 9., -10.]] {
                let input = Tensor::from_f32(&[4], &data).unwrap();
                let feeds = [("x", &input)];
                assert_byte_identical(&session.run(&feeds).unwrap(), &reference(&graph, &feeds));
                assert_eq!(session.routing().unwrap().last_transfer_count(), copies);
            }
        }
    }
    assert!(
        host.host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    assert!(host.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn region_cost_borrows_only_from_the_certified_cpu_instance() {
    let graph = build_chain(&["Abs", "Neg"]);
    let order = graph.topological_order().unwrap();
    let limits = OnnxLoadLimits::default();
    let cpu = cpu_slot(1);
    let mut fast = AcceleratorEp::new(vec!["Neg"]);
    fast.device = DeviceId::cpu();
    fast.host_model_paths = Some(ModelPathLog::default());
    fast.host_buffer_fallback = Some(cpu.provider.clone());
    let fast = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(fast),
    };
    let candidate = |slot: &ProviderPlacement, launch| {
        let mut profile = DeviceProfile::new("synthetic Host");
        profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e9)]);
        profile.compute_throughput.set(DataType::Float32, 1.0e9);
        profile.launch_overhead = Some(Duration::from_micros(launch));
        EpCandidate::new(
            slot.ep,
            slot.provider.clone(),
            EpHardwareProfile::from_device_profile(profile).with_dispatch_overhead(Duration::ZERO),
        )
    };
    for (owner, borrow) in [(cpu_slot(1), false), (cpu, true)] {
        let planner = PlacementPlanner::new(vec![candidate(&fast, 1), candidate(&owner, 100)]);
        let plan = planner.plan(&graph, None, &limits).unwrap().heterogeneous;
        assert_eq!(plan.node_placement[&order[0]], owner.ep);
        assert_eq!(
            plan.node_placement[&order[1]],
            if borrow { fast.ep } else { owner.ep }
        );
        assert_eq!(plan.shared_host_boundaries.len(), usize::from(borrow));
        assert!(plan.transfers.is_empty());
        if borrow {
            let mut session = SessionPlan::build(
                plan,
                &graph,
                &weights(),
                &[fast.clone(), owner.clone()],
                &owner.provider,
                None,
                &limits,
            )
            .unwrap();
            for data in [[1., -2., 3., -4.], [-7., 8., 9., -10.]] {
                let input = Tensor::from_f32(&[4], &data).unwrap();
                let feeds = [("x", &input)];
                assert_byte_identical(&session.run(&feeds).unwrap(), &reference(&graph, &feeds));
                assert_eq!(session.routing().unwrap().last_transfer_count(), 0);
            }
        }
    }
}

#[test]
fn ordered_host_cover_keeps_the_first_standalone_selection() {
    let limits = OnnxLoadLimits::default();
    for (tail, implicit) in [
        (None, false),
        (Some("Relu"), false),
        (Some("RandomUniformLike"), true),
    ] {
        let mut ops = vec!["Neg", "Abs"];
        ops.extend(tail);
        let mut graph = build_chain(&ops);
        if implicit {
            let id = graph.value(graph.outputs()[0]).producer().unwrap();
            let mut node = graph.node(id).clone();
            node.attributes.insert("seed".into(), Attribute::Float(31.));
            graph.replace_node(id, node);
        }
        let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Neg"]).provider)
            .then(accel_slot(1, vec!["Abs"]).provider);
        let cpu = (!implicit)
            .then(|| Arc::new(CpuExecutionProvider::new().unwrap()) as Arc<dyn ExecutionProvider>);
        let passes = ORDERED_REGION_DISCOVERY_CALLS.get();
        let probes = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            cpu.clone(),
            None,
            &limits,
        )
        .unwrap();
        let regions = &session.routing().unwrap().program.plan.partitions;
        assert_eq!(regions.len(), ops.len());
        assert!(regions.iter().all(Partition::is_extracted));
        if let Some(cpu) = cpu {
            assert!(Arc::ptr_eq(&cpu, session.allocation_provider()));
        }
        let mut direct = crate::session_build::build(
            graph.clone(),
            weights(),
            cpu_slot(0).provider,
            None,
            None,
            &limits,
        )
        .unwrap();
        for data in [[1., -2., 3., -4.], [-7., 8., 9., -10.]] {
            let input = Tensor::from_f32(&[4], &data).unwrap();
            let feeds = [("x", &input)];
            assert_byte_identical(&session.run(&feeds).unwrap(), &direct.run(&feeds).unwrap());
        }
        assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get() - passes, 0);
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get() - probes, ops.len());
    }
}

#[test]
fn ordered_host_cover_reconsiders_the_standalone_kernels_of_a_declining_compiler() {
    let graph = build_chain(&["Neg", "Abs", "Relu"]);
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.host_model_paths = Some(ModelPathLog::default());
    primary.host_offers = Some(vec![]);
    let order = crate::ExecutionProviderOrder::new(Arc::new(primary))
        .then(accel_slot(1, vec!["Neg", "Abs"]).provider)
        .then(accel_slot(2, vec!["Relu"]).provider);
    let passes = ORDERED_REGION_DISCOVERY_CALLS.get();
    let mut session = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order,
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get() - passes, 1);
    let regions = &session.routing().unwrap().program.plan.partitions;
    assert_eq!(
        regions.iter().map(|part| part.ep).collect::<Vec<_>>(),
        [EpId(0), EpId(1), EpId(2)]
    );
    let input = Tensor::from_f32(&[4], &[-2., 1., 3., -4.]).unwrap();
    let feeds = [("x", &input)];
    assert_byte_identical(&session.run(&feeds).unwrap(), &reference(&graph, &feeds));
}

#[test]
fn shared_host_boundary_requires_the_same_fallback_instance_at_build() {
    let cpu = cpu_slot(1);
    let mut host = AcceleratorEp::new(vec!["Add"]);
    host.device = cpu.provider.device_id();
    host.host_model_paths = Some(ModelPathLog::default());
    host.host_buffer_fallback = Some(cpu.provider.clone());
    let host = ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(host),
    };
    let mut graph = primitive_add_relu_graph();
    graph.set_opset_import("", 29);
    let weights = Arc::new(WeightStore::new());
    let limits = OnnxLoadLimits::default();
    let shared = plan_automatic_host_cover(
        &Arc::new(graph.clone()),
        &mut [host.clone(), cpu.clone()],
        &weights,
        &limits,
        None,
        Default::default(),
        None,
    )
    .unwrap()
    .into_plan()
    .unwrap();
    assert!(shared.transfers.is_empty());

    let sum = shared.partitions[0].outputs[0];
    assert_eq!(
        shared::private_edges(&graph, &shared).get(&sum),
        Some(&(host.ep, cpu.ep))
    );
    let mut escaping = graph.clone();
    escaping.add_output(sum);
    assert!(shared::private_edges(&escaping, &shared).is_empty());
    let mut fanout = shared.clone();
    let mut extra = fanout.partitions[1].clone();
    extra.ep = EpId(2);
    fanout.partitions.push(extra);
    assert!(shared::private_edges(&graph, &fanout).is_empty());

    let replacement = cpu_slot(1);
    assert_eq!(replacement.provider.device_id(), cpu.provider.device_id());
    assert!(!Arc::ptr_eq(&replacement.provider, &cpu.provider));
    let mut providers = [host, replacement];
    let copied = plan_automatic_host_cover(
        &Arc::new(graph.clone()),
        &mut providers,
        &weights,
        &limits,
        None,
        Default::default(),
        None,
    )
    .unwrap()
    .into_plan()
    .unwrap();
    assert!(shared::private_edges(&graph, &copied).is_empty());
    assert_eq!(copied.transfers.len(), 1);
    let Err(error) = shared
        .into_session(&graph, &weights, &providers, &limits)
        .and_then(|mut session| session.run(&[]))
    else {
        panic!("replacing a provider must invalidate the old Host allocator proof");
    };
    assert!(error.to_string().contains("lost its allocator proof"));
}
