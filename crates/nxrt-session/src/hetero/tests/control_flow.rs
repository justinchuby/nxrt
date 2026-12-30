use super::*;

#[test]
fn explicit_host_plans_keep_control_flow_under_one_exact_claim() {
    let graph = fixed_private_if_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let whole = SourceRegionClaim::from_membership(&view, &nodes, |_| true);
    let head = SourceRegionClaim::from_membership(&view, &nodes[..1], |n| n == nodes[0]);
    let tail = SourceRegionClaim::from_membership(&view, &nodes[1..], |n| n != nodes[0]);
    let mut extra = whole.clone();
    extra.output_values.extend(&head.output_values);
    let mut missing = whole.clone();
    missing.input_values.pop();

    let queries = ModelPathLog::default();
    let mut first = AcceleratorEp::new(vec![]);
    first.host_model_paths = Some(queries.clone());
    first.host_offers = Some(vec![
        head.clone(),
        tail.clone(),
        extra.clone(),
        missing.clone(),
    ]);
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(first),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: linked_compile_only_cpu(&weights, limits),
        },
    ];
    let select = |claims: Vec<SourceRegionClaim>| {
        plan_with_selected_host_regions(
            &graph,
            &providers,
            claims.into_iter().map(|claim| (EpId(1), claim)).collect(),
            &weights,
            None,
            &limits,
        )
    };
    for claims in [
        vec![head.clone()],
        vec![head, tail],
        vec![extra],
        vec![missing],
    ] {
        assert!(matches!(
            select(claims),
            Err(SessionError::HeterogeneousExecutionUnsupported { .. })
        ));
    }
    let selected = select(vec![whole]).unwrap();
    assert!(queries.lock().unwrap().is_empty());
    let discovered =
        plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    assert_eq!(queries.lock().unwrap().len(), 1);
    assert!(matches!(
        plan_with_host_region_discovery(&graph, &providers[..1], &weights, &limits),
        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
            if placement_summary.contains("exact whole Host offer")
    ));
    for plan in [selected, discovered] {
        assert_host_owner(&plan, EpId(1));
        assert_eq!(plan.partitions.len(), 1);
        let mut session = RegionPlanBuilder {
            weights: &weights,
            providers: &providers,
            memory_owner: &providers[1].provider,
            execution_resources: None,
            log_growing_symbols: false,
            preparation: crate::PreparationOptions::Provider,
            limits: &limits,
            shared_weights: None,
        }
        .build(plan, &graph)
        .unwrap();
        assert_eq!(
            session
                .native_regions()
                .next()
                .unwrap()
                .graph()
                .subgraphs()
                .len(),
            2
        );
        for flag in [1, 0, 1] {
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[flag]).unwrap();
            let x = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
            let inputs = [("condition", &condition), ("x", &x)];
            assert_byte_identical(&session.run(&inputs).unwrap(), &reference(&graph, &inputs));
        }
    }
}

#[test]
fn automatic_private_body_cover_never_delegates_the_whole_graph_to_completion() {
    let graph = fixed_private_if_graph();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let whole = SourceRegionClaim::from_membership(&view, &nodes, |_| true);
    let partial = SourceRegionClaim::from_membership(&view, &nodes[..1], |n| n == nodes[0]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for complete in [true, false] {
        let queries = ModelPathLog::default();
        let mut completion = grouped_host_compiler(&graph, &[]);
        completion.host_model_paths = Some(queries.clone());
        completion.host_offers = Some(vec![whole.clone()]);
        let mut primary = grouped_host_compiler(&graph, &[]);
        primary.automatic_host_fallback = Some(Arc::new(completion));
        primary.host_offers = Some(vec![if complete {
            whole.clone()
        } else {
            partial.clone()
        }]);
        primary.inner = primary
            .inner
            .with_host_region_compiler(caller_bound_compiler(&weights, limits));
        let primary = Arc::new(primary);
        let result = crate::session_build::build_with_mode(
            graph.clone(),
            weights.clone(),
            primary.clone(),
            false,
            true,
            None,
            None,
            &limits,
        );
        assert!(queries.lock().unwrap().is_empty());
        assert_eq!(
            primary.compiled_host_claims.lock().unwrap().len(),
            usize::from(complete)
        );
        if complete {
            let mut session = result.unwrap();
            assert_host_owner(&session.routing().unwrap().program.plan, EpId(0));
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[0]).unwrap();
            let x = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
            let inputs = [("condition", &condition), ("x", &x)];
            assert_byte_identical(&session.run(&inputs).unwrap(), &reference(&graph, &inputs));
        } else {
            assert!(result.is_err());
        }
    }
}

#[test]
fn ordered_host_cover_keeps_private_control_flow_ahead_of_terminal_fallback() {
    let graph = fixed_private_if_graph();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let nodes = graph.topological_order().unwrap();
    let partial = SourceRegionClaim::from_membership(&view, &members[..1], |n| n == members[0]);
    let whole = SourceRegionClaim::from_membership(&view, &members, |_| true);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(caller_bound_compiler(&weights, limits)),
    );
    let input = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    let check_branches = |session: &mut SessionPlan| {
        for (then, expected) in [(1, [1., 0., 3., 0.]), (0, [-1., 0., -3., 0.])] {
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[then]).unwrap();
            assert_eq!(
                session
                    .run(&[("x", &input), ("condition", &condition)])
                    .unwrap()[0]
                    .to_vec_f32(),
                expected
            );
        }
    };

    for (hetero_enabled, fallback, fail_compile, partial_only) in [
        (false, None, false, false),
        (true, None, false, false),
        (true, Some(cpu_slot(2).provider), false, false),
        (true, None, true, false),
        (true, None, false, true),
    ] {
        let queries = ModelPathLog::default();
        let mut first = AcceleratorEp::new(vec![]);
        first.host_model_paths = Some(queries.clone());
        first.host_offers = Some(vec![if fail_compile {
            whole.clone()
        } else {
            partial.clone()
        }]);
        let first = Arc::new(first);
        let secondary: Arc<dyn ExecutionProvider> = if partial_only {
            Arc::new(AcceleratorEp::new(vec![]))
        } else {
            cpu.clone()
        };
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(first.clone()).then(secondary),
            false,
            hetero_enabled,
            fallback.clone(),
            None,
            &limits,
        );
        if fail_compile {
            let error = built
                .err()
                .expect("an accepted whole Host Compile is terminal");
            assert!(
                error.to_string().contains("recorded model source path"),
                "{error}"
            );
            assert_eq!(
                first.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&whole)
            );
            continue;
        }

        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        if partial_only {
            let error = built
                .err()
                .expect("private bodies require an exact whole offer");
            assert!(
                matches!(&error, SessionError::OrderedProviderDeclined { reason }
                if reason.contains("ai.onnx::Relu")),
                "{error}"
            );
            assert_eq!(queries.lock().unwrap().len(), 1);
            continue;
        }
        let mut session = built.expect("an exact Host offer can own both private branches");
        assert_eq!(queries.lock().unwrap().len(), 1);
        let owner: Arc<dyn ExecutionProvider> = cpu.clone();
        assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
        let routing = session.routing().expect("bind the admitted Host region");
        let [region] = routing.program.plan.partitions.as_slice() else {
            panic!("private bodies must stay in one Host region");
        };
        assert_eq!(region.ep, EpId(1));
        assert_eq!(region.nodes, nodes);
        assert!(region.is_compiled_host());
        let source = routing.program.plan.legalized_graph.as_deref().unwrap();
        assert_eq!(source.opset_import(""), Some(11));
        assert_eq!(source.subgraphs().len(), 2);
        check_branches(&mut session);
    }

    for heterogeneous in [false, true] {
        let build = |source: &Graph, provider| {
            crate::session_build::build_ordered_with_mode(
                source.clone(),
                weights.clone(),
                crate::ExecutionProviderOrder::new(provider),
                false,
                heterogeneous,
                None,
                None,
                &limits,
            )
        };
        let mut session =
            build(&graph, cpu.clone()).expect("a sole compiler can offer the whole graph");
        let plan = &session.routing().unwrap().program.plan;
        let [region] = plan.partitions.as_slice() else {
            panic!("private bodies must stay in one Host region");
        };
        assert_eq!((region.ep, &region.nodes), (EpId(0), &nodes));
        assert!(matches!(
            region.execution,
            PartitionExecution::CompiledHost(_)
        ));
        assert!(plan.transfers.is_empty());
        assert_eq!(
            plan.legalized_graph.as_deref().unwrap().subgraphs().len(),
            2
        );
        check_branches(&mut session);

        let decline = |offers| {
            let mut provider = AcceleratorEp::new(Vec::new());
            provider.compiled_regions_only = true;
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(offers);
            provider.legacy_optimizer_decline = Some("fixture could not prepare private bodies");
            Arc::new(provider)
        };
        let tail = SourceRegionClaim::from_membership(&view, &members[1..], |n| n != members[0]);
        let partial_only = decline(vec![partial.clone(), tail]);
        let Err(error) = build(&graph, partial_only.clone()) else {
            panic!("a partial offer must not separate the private bodies");
        };
        assert!(
            error
                .to_string()
                .contains("fixture could not prepare private bodies")
        );
        assert_eq!(
            partial_only
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            1
        );
        assert!(partial_only.compiled_host_claims.lock().unwrap().is_empty());

        let mut nonstandard = graph.clone();
        let body = nonstandard
            .subgraph_mut(nodes[1], &"else_branch".into())
            .unwrap();
        body.set_opset_import("fixture.body", 1);
        let member = body.topological_order().unwrap()[0];
        body.node_mut(member).set_domain("fixture.body");
        let incompatible = decline(vec![whole.clone()]);
        let Err(error) = build(&nonstandard, incompatible.clone()) else {
            panic!("this recovery does not admit a nonstandard nested source");
        };
        assert!(
            error
                .to_string()
                .contains("fixture could not prepare private bodies")
        );
        assert!(
            incompatible
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .is_empty()
        );
        assert!(incompatible.compiled_host_claims.lock().unwrap().is_empty());
    }

    let mut private = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(cpu.clone())
        .build()
        .expect("the root offer, not separate branch offers, proves private conversion");
    let converted = private.graph();
    assert_eq!(converted.opset_import(""), Some(11));
    assert_eq!(converted.subgraphs().len(), 2);
    assert!(converted.subgraphs().values().all(|body| {
        body.nodes()
            .values()
            .any(|node| node.op_type == "Unsqueeze" && node.inputs().len() == 1)
    }));
    check_branches(&mut private.exec);

    let first = |exclusive| {
        let mut fixture = AcceleratorEp::new(Vec::new());
        fixture.compiled_regions_only = true;
        fixture.exclusive_host = exclusive;
        let queries = ModelPathLog::default();
        fixture.host_model_paths = Some(queries.clone());
        (
            crate::ExecutionProviderOrder::new(Arc::new(fixture)).then(cpu.clone()),
            queries,
        )
    };
    let build_cover = |order, control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(control)
            .build()
    };
    let phase_exclusion = |phase| {
        PlacementControl::new().phase_override(
            phase,
            crate::PhasePlacementOverride {
                excluded_eps: [EpId(0)].into(),
                ..Default::default()
            },
        )
    };
    let check_cover = |session: &mut crate::InferenceSession| {
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("the Host owner must retain both private bodies in one offer");
        };
        assert_eq!((region.ep, &region.nodes), (EpId(1), &nodes));
        assert!(plan.is_compiled_host_cover());
        assert!(plan.transfers.is_empty());
        assert_eq!(session.graph().opset_import(""), Some(11));
        check_branches(&mut session.exec);
    };
    for (exclusive, control) in [
        (true, PlacementControl::new().require_exclusive(EpId(1))),
        (false, phase_exclusion(crate::PhaseKind::General)),
    ] {
        let (order, queries) = first(exclusive);
        let mut session = build_cover(order, control)
            .expect("only the fixed Host owner must prove conversion of private bodies");
        check_cover(&mut session);
        assert!(queries.lock().unwrap().is_empty());
    }
    let (order, queries) = first(false);
    assert!(matches!(
        build_cover(order.clone(), PlacementControl::new().require_exclusive(EpId(2))),
        Err(SessionError::Internal(reason))
            if reason.contains("EpId(2)") && reason.contains("does not match any registered candidate")
    ));
    assert!(queries.lock().unwrap().is_empty());
    let mut phase_inactive = build_cover(order.clone(), phase_exclusion(crate::PhaseKind::Decode))
        .expect("with no effective exclusion, the later exact offer can prove the bodies");
    check_cover(&mut phase_inactive);
    assert!(!queries.lock().unwrap().is_empty());

    let mut ordered = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(order)
        .build()
        .expect("ordered selection can use a later whole Host offer");
    check_cover(&mut ordered);

    let mut declining = AcceleratorEp::new(Vec::new());
    declining.compiled_regions_only = true;
    declining.host_model_paths = Some(ModelPathLog::default());
    declining.host_offers = Some(Vec::new());
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_provider(Arc::new(declining))
        .build();
    assert!(result.is_err());
}

#[test]
fn host_control_flow_shares_the_program_and_owns_private_children() {
    let graph = fixed_private_if_graph();
    let weights = weights();
    let whole = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    assert!(whole.exec.adopted_native_host_program());
    let routed = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .placement_control(PlacementControl::new().require_exclusive(EpId(0)))
        .build()
        .unwrap();
    assert!(routed.heterogeneous_plan().is_some());
    for mut session in [whole, routed] {
        let prepared = session.exec.native_regions().next().unwrap().graph();
        assert_eq!(prepared.subgraphs().len(), 2);
        assert!(
            prepared
                .nodes()
                .values()
                .all(|node| !node.has_runtime_artifact())
        );
        assert_eq!(graph.opset_import(""), Some(11));
        assert_eq!(prepared.opset_import(""), Some(nxrt_ir::TARGET_ONNX_OPSET));
        assert!(session.enable_verify_sibling().unwrap());
        let verify = session.verify_exec.as_deref().unwrap();
        assert!(std::ptr::eq(
            session.exec.native_regions().next().unwrap().graph(),
            verify.native_regions().next().unwrap().graph()
        ));
        for (step, flag) in [true, true, false, true].into_iter().enumerate() {
            let condition = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(flag)]).unwrap();
            let x = Tensor::from_f32(&[4], &[step as f32, -1., 2., 3.]).unwrap();
            let inputs = [("condition", &condition), ("x", &x)];
            let expected = reference(&graph, &inputs);
            assert_byte_identical(&session.run(&inputs).unwrap(), &expected);
            let other = session
                .bound_program(crate::ProgramTarget::Verify)
                .unwrap()
                .run(crate::RegionInputs::Tensors(&inputs), &mut [])
                .unwrap();
            assert_eq!(
                other[0].as_ref().unwrap().as_bytes(),
                expected[0].as_bytes()
            );
        }
        for stats in [
            session.control_flow_stats(),
            session.verify_exec.as_deref().unwrap().control_flow_stats(),
        ] {
            assert_eq!(stats.subgraph_builds, 2);
            assert_eq!(stats.subgraph_runs, 4);
        }
    }
}

#[test]
fn routed_host_control_flow_declines_incompatible_static_branch_geometry() {
    let mut graph = fixed_private_if_graph();
    let owner = graph.value(graph.outputs()[0]).producer().unwrap();
    let mut body = graph.subgraphs()[&(owner, "else_branch".into())].clone();
    // Equal byte counts do not make [4, 1] compatible with the fixed [4] port.
    let expanded = body
        .nodes()
        .values()
        .find(|node| node.op_type == "Unsqueeze")
        .unwrap()
        .outputs()[0]
        .unwrap();
    body.set_outputs(vec![expanded]);
    graph.set_subgraph(owner, "else_branch", body);
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None).unwrap();
    assert!(offers.iter().all(|offer| !offer.node_ids.contains(&owner)));
}

#[test]
fn fixed_host_assignments_keep_control_flow_private() {
    let graph = fixed_private_if_graph();
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut unused = AcceleratorEp::new(vec![]);
    unused.device = DeviceId::cpu();
    unused.host_model_paths = Some(ModelPathLog::default());
    unused.hardware_profile = Some(
        EpHardwareProfile::from_device_profile(DeviceProfile::new("unused bounded CPU"))
            .with_memory_capacity_bytes(1 << 20),
    );
    unused.must_not_probe = vec!["Relu", "If"];
    let unused = Arc::new(unused);
    let slots = crate::ExecutionProviderOrder::new(unused.clone()).then(cpu.clone());
    let order = graph.topological_order().unwrap();
    let all_nodes = || crate::RegionSelector::Nodes(order.iter().copied().collect());
    let pin_one = || crate::RegionSelector::Nodes([order[1]].into());
    for (policy, control, owner) in [
        (
            "exclusive",
            PlacementControl::new().require_exclusive(EpId(1)),
            EpId(1),
        ),
        (
            "pinned",
            PlacementControl::new().pin_region(all_nodes(), EpId(1)),
            EpId(1),
        ),
        (
            "partial pin on the region prefix",
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([order[0]].into()), EpId(1)),
            EpId(1),
        ),
        (
            "partial pin with only one provider",
            PlacementControl::new().pin_region(pin_one(), EpId(0)),
            EpId(0),
        ),
        (
            "partial phase pin",
            PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    pinned_regions: vec![(pin_one(), EpId(1))],
                    ..Default::default()
                },
            ),
            EpId(1),
        ),
        (
            "phase pin overrides base pin",
            PlacementControl::new()
                .pin_region(all_nodes(), EpId(0))
                .phase_override(
                    crate::PhaseKind::General,
                    crate::PhasePlacementOverride {
                        pinned_regions: vec![(all_nodes(), EpId(1))],
                        ..Default::default()
                    },
                ),
            EpId(1),
        ),
        (
            "phase exclusion",
            PlacementControl::new().phase_override(
                crate::PhaseKind::General,
                crate::PhasePlacementOverride {
                    excluded_eps: [EpId(0)].into(),
                    ..Default::default()
                },
            ),
            EpId(1),
        ),
        (
            "excluded",
            PlacementControl::new().exclude_ep(EpId(0)),
            EpId(1),
        ),
    ] {
        let providers = if owner == EpId(0) {
            crate::ExecutionProviderOrder::new(cpu.clone())
        } else {
            slots.clone()
        };
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(providers)
            .placement_control(control)
            .build()
            .unwrap_or_else(|error| panic!("{policy} Host assignment: {error}"));
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.partitions.len(), 1);
        assert_eq!(plan.partitions[0].ep, owner);
        assert_eq!(plan.partitions[0].nodes, order);
        assert!(plan.transfers.is_empty());
        let source = plan.legalized_graph.as_deref().unwrap();
        assert_eq!(source.opset_import(""), Some(11));
        assert!(source.subgraphs().values().all(|body| {
            body.nodes().values().any(|node| {
                node.op_type == "Unsqueeze"
                    && node.inputs().len() == 1
                    && node.attributes.contains_key("axes")
            })
        }));

        let mut retained_output = None;
        for (take_then, values) in [
            (true, [-2., 3., -7., 8.]),
            (true, [2., -3., 7., -8.]),
            (false, [4., -1., 5., -9.]),
            (true, [-3., 2., 9., 7.]),
        ] {
            let condition =
                Tensor::from_raw(DataType::Bool, vec![], &[u8::from(take_then)]).unwrap();
            let x = Tensor::from_f32(&[4], &values).unwrap();
            let inputs = [("condition", &condition), ("x", &x)];
            let actual = session.run(&inputs).unwrap();
            assert_byte_identical(&actual, &reference(&graph, &inputs));
            if retained_output.is_none() {
                retained_output = actual.into_iter().next();
            }
        }
        assert_eq!(retained_output.unwrap().to_vec_f32(), [0., 3., 0., 8.]);
    }
    assert!(
        unused
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn controlled_host_competition_skips_implicit_or_split_private_body_comparisons() {
    let graph = fixed_private_if_graph();
    let candidate = || {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        Arc::new(provider)
    };
    let first = candidate();
    let second = candidate();
    let nodes = graph.topological_order().unwrap();
    let split = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0))
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1));
    for (control, compare) in [(PlacementControl::new(), false), (split, true)] {
        let builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(first.clone()).then(second.clone()),
            )
            .placement_control(control);
        let builder = if compare {
            builder.placement_cost_model(PlacementCostModel::new())
        } else {
            builder
        };
        let Err(error) = builder.build() else {
            panic!("implicit and split comparisons must still reject unsupported leaves");
        };
        assert!(matches!(error, SessionError::UnsupportedOp { .. }));
    }
    for provider in [first, second] {
        assert!(
            provider
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .is_empty()
        );
        assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn private_control_flow_resource_admission_compares_only_exact_whole_offers() {
    let graph = fixed_private_if_graph();
    let weights = weights();
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let whole = SourceRegionClaim::from_membership(&view, &members, |_| true);
    let single = |member| {
        SourceRegionClaim::from_membership(&view, std::slice::from_ref(&member), |n| n == member)
    };
    let head = single(members[0]);
    let tail = single(members[1]);
    let mut extra_port = whole.clone();
    extra_port.output_values.extend(&head.output_values);
    let mut invalid = AcceleratorEp::new(vec![]);
    invalid.host_model_paths = Some(ModelPathLog::default());
    invalid.host_offers = Some(vec![head, tail, extra_port]);
    invalid.host_work_failure = Some("unusable control-flow offer was priced");

    let mut denied = AcceleratorEp::new(vec![]);
    denied.host_model_paths = Some(ModelPathLog::default());
    denied.host_offers = Some(vec![whole]);
    denied.host_work_failure = Some("resource-declined control-flow offer was priced");
    let denied = Arc::new(denied);
    let visits = Arc::new(Mutex::new(Vec::new()));
    let admissions = visits.clone();
    let slots = crate::ExecutionProviderOrder::new(Arc::new(invalid))
        .then(denied.clone())
        .then(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()));
    let builder = || {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(slots.clone())
    };
    let split = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(2));
    let Err(error) = builder()
        .placement_control(split)
        .compiled_host_placement(|_| {
            panic!("resource admission cannot authorize a control-flow cut")
        })
        .build()
    else {
        panic!("pins across providers cannot select an exact whole offer");
    };
    assert!(matches!(
        error,
        SessionError::HeterogeneousExecutionUnsupported { .. }
    ));
    assert!(
        denied
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );

    let Err(error) = builder()
        .compiled_host_placement(|_| Err(SessionError::Internal("resource check failed".into())))
        .build()
    else {
        panic!("resource admission errors must stop Host cover selection");
    };
    assert!(matches!(error, SessionError::Internal(message) if message == "resource check failed"));

    let outputs = graph.outputs().to_vec();
    let mut session = builder()
        .compiled_host_placement(move |cover| {
            let [region] = cover.partitions.as_slice() else {
                panic!("private control flow must remain in one region");
            };
            assert_eq!(region.nodes, nodes);
            assert_eq!(region.outputs, outputs);
            assert!(cover.transfers.is_empty());
            admissions.lock().unwrap().push(region.ep);
            Ok(region.ep == EpId(2))
        })
        .build()
        .unwrap();
    assert_eq!(*visits.lock().unwrap(), [EpId(1), EpId(2)]);
    assert_eq!(denied.host_work_queries.load(Ordering::Relaxed), 0);
    assert!(denied.compiled_host_claims.lock().unwrap().is_empty());
    assert!(
        session
            .heterogeneous_plan()
            .unwrap()
            .is_compiled_host_cover()
    );
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let actual = session
        .run(&[("condition", &condition), ("x", &x)])
        .unwrap();
    assert_eq!(actual[0].to_vec_f32(), [0., 2., 0., 4.]);

    let Err(error) = builder().compiled_host_placement(|_| Ok(true)).build() else {
        panic!("a failed estimation for an admitted offer must not retry a different cover");
    };
    assert!(matches!(
        error,
        SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(message))
            if message == "resource-declined control-flow offer was priced"
    ));
    assert_eq!(denied.host_work_queries.load(Ordering::Relaxed), 1);
    assert!(denied.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn controlled_host_placement_prices_only_complete_private_body_programs() {
    let graph = fixed_private_if_graph();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let whole = SourceRegionClaim::from_membership(&view, &members, |_| true);
    let partial = SourceRegionClaim::from_membership(&view, &members[..1], |n| n == members[0]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut profile = DeviceProfile::new("calibrated Host");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let hardware = EpHardwareProfile::from_device_profile(profile)
        .with_dispatch_overhead(Duration::from_micros(7));

    for (second_is_whole, first_bytes, second_bytes, winner) in [
        (true, Some(100), Some(20), Some((EpId(1), 27))),
        (true, Some(10), Some(20), Some((EpId(0), 17))),
        (true, Some(100), None, Some((EpId(0), 107))),
        (false, Some(100), Some(20), None),
        (true, None, Some(20), None),
    ] {
        let provider = |offer, bytes: Option<u64>| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(vec![offer]);
            provider.host_required_work = bytes.map(|bytes| {
                Arc::from([KernelStructure::from_bytes(bytes)
                    .with_flops(0)
                    .with_launch_count(0)])
            });
            Arc::new(provider)
        };
        let first = provider(whole.clone(), first_bytes);
        let second = provider(
            if second_is_whole {
                whole.clone()
            } else {
                partial.clone()
            },
            second_bytes,
        );
        let planner = PlacementPlanner::new(vec![
            EpCandidate::new(EpId(0), first.clone(), hardware.clone()),
            EpCandidate::new(EpId(1), second.clone(), hardware.clone()),
        ]);
        let plan = planner.with_cost_model(PlacementCostModel::new()).plan(
            &graph,
            Some(&weights),
            &limits,
        );
        if let Some((ep, micros)) = winner {
            let plan = plan.expect("comparable closed programs do not need source leaf kernels");
            let [region] = plan.heterogeneous.partitions.as_slice() else {
                panic!("private control-flow bodies belong to one region");
            };
            assert_eq!(region.ep, ep);
            assert!(matches!(
                region.execution,
                PartitionExecution::CompiledHost(_)
            ));
            assert!(plan.heterogeneous.transfers.is_empty());
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
            assert_eq!(first.host_work_queries.load(Ordering::Relaxed), 1);
            assert_eq!(second.host_work_queries.load(Ordering::Relaxed), 1);
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
            assert_eq!(
                first.host_work_queries.load(Ordering::Relaxed),
                usize::from(second_is_whole)
            );
            assert_eq!(second.host_work_queries.load(Ordering::Relaxed), 0);
        }
        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        assert!(second.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn caller_bound_host_offers_decline_partial_or_stateful_control_flow() {
    let mut graph = fixed_private_if_graph();
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let offers = SourceRegionClaim::query_with_retained_regions(
        cpu.as_ref(),
        &graph,
        &resolver,
        None,
        &[&nodes[..1]],
    )
    .unwrap();
    assert!(
        offers
            .iter()
            .all(|offer| !offer.node_ids.contains(&nodes[1]))
    );

    let mut body = graph.subgraphs()[&(nodes[1], "then_branch".into())].clone();
    let output = body.outputs()[0];
    let result = body.value(output).producer().unwrap();
    body.node_mut(result).set_op_type("RandomUniformLike");
    graph.set_subgraph(nodes[1], "then_branch", body);
    let offers = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None).unwrap();
    assert!(
        offers
            .iter()
            .all(|offer| !offer.node_ids.contains(&nodes[1]))
    );
}

#[test]
fn selected_linked_cpu_compiles_control_flow_with_private_legacy_bodies() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let capture = graph.create_named_value("capture", DataType::Float32, static_shape([2]));
    let len = graph.intern_symbol("result_len");
    let y = graph.create_named_value("y", DataType::Float32, vec![len.into()]);
    graph.add_input(condition);
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![capture]));
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
    for (name, shorter) in [("then_branch", true), ("else_branch", false)] {
        let mut branch = Graph::new();
        let value = branch.create_named_value("capture", DataType::Float32, static_shape([2]));
        let result = branch.create_named_value(
            "result",
            DataType::Float32,
            static_shape([if shorter { 2 } else { 4 }]),
        );
        if shorter {
            let expanded =
                branch.create_named_value("expanded", DataType::Float32, static_shape([2, 1]));
            for (op, input, output) in [
                ("Unsqueeze", value, expanded),
                ("Squeeze", expanded, result),
            ] {
                let mut node = Node::new(NodeId(0), op, vec![Some(input)], vec![output]);
                node.attributes
                    .insert("axes".into(), nxrt_ir::Attribute::Ints(vec![1]));
                branch.insert_node(node);
            }
        } else {
            let mut concat = Node::new(
                NodeId(0),
                "Concat",
                vec![Some(value), Some(value)],
                vec![result],
            );
            concat
                .attributes
                .insert("axis".into(), nxrt_ir::Attribute::Int(0));
            branch.insert_node(concat);
        }
        branch.add_output(result);
        graph.set_subgraph(owner, name, branch);
    }

    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .build()
        .unwrap();
    assert_eq!(selected.graph().opset_import(""), Some(11));
    assert!(selected.graph().subgraphs().is_empty());
    assert_eq!(selected.graph().num_nodes(), 2);
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let compiled = selected
        .graph()
        .node(selected.graph().value(y).producer().unwrap());
    assert_eq!(compiled.inputs(), &[Some(condition), Some(capture)]);

    let mut first = None;
    for (step, (choose_short, data)) in [(true, [-2., 3.]), (false, [4., 7.]), (true, [8., 1.])]
        .into_iter()
        .enumerate()
    {
        let condition =
            Tensor::from_raw(DataType::Bool, vec![], &[u8::from(choose_short)]).unwrap();
        let x = Tensor::from_f32(&[2], &data).unwrap();
        let inputs = [("condition", &condition), ("x", &x)];
        let actual = selected.run(&inputs).unwrap();
        let captured = data.map(|value| value.max(0.));
        let expected = if choose_short {
            captured.to_vec()
        } else {
            [captured, captured].concat()
        };
        assert_eq!(actual[0].shape, [expected.len()]);
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_byte_identical(&actual, &reference(&graph, &inputs));
        if step == 0 {
            first = actual.into_iter().next();
        }
    }
    assert_eq!(first.unwrap().to_vec_f32(), [0., 3.]);
}

#[test]
fn selected_linked_cpu_random_streams_belong_to_one_executor() {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut graph = Graph::new();
    graph.set_opset_import("", 22);
    let rows = graph.intern_symbol("rows");
    let [x, sample] = ["x", "sample"]
        .map(|name| graph.create_named_value(name, DataType::Float32, vec![rows.into()]));
    graph.add_input(x);
    graph.add_output(sample);
    let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![sample]);
    random
        .attributes
        .insert("seed".into(), nxrt_ir::Attribute::Float(42.0));
    graph.insert_node(random);

    let build = |model| {
        crate::InferenceSession::builder()
            .model_graph(model, weights.clone())
            .execution_provider(cpu.clone())
            .build()
    };
    let mut first = build(graph.clone()).unwrap();
    let mut second = build(graph.clone()).unwrap();
    let Err(inherited) = crate::session_build::build_logical_child_with_heterogeneous_enabled(
        graph.clone(),
        weights.clone(),
        cpu.clone(),
        &OnnxLoadLimits::default(),
    ) else {
        panic!("private random streams cannot borrow the parent graph's logical state inventory");
    };
    assert!(
        inherited
            .to_string()
            .contains("inherited logical state inventory"),
        "{inherited}"
    );
    let mut reference = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .build()
        .unwrap();
    assert_eq!(first.graph().num_nodes(), 1);
    assert!(
        first
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    assert!(
        first
            .exec
            .single()
            .unwrap()
            .require_stateless_inventory()
            .is_err()
    );
    let error = first
        .visit_initial_node_execution_states(|_, _| {
            panic!("a freshly compiled private stream has no portable inventory")
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("portable execution state is not available"),
        "{error}"
    );
    let Err(error) = build(first.graph().clone()) else {
        panic!("one executor's already compiled random body must not enter another executor");
    };
    assert!(
        error.to_string().contains("different executor scope"),
        "{error}"
    );

    let mut previous = Vec::new();
    for len in [2, 5, 2] {
        let input = Tensor::from_f32(&[len], &vec![0.; len]).unwrap();
        let feeds = [("x", &input)];
        let expected = reference.run(&feeds).unwrap();
        assert_byte_identical(&first.run(&feeds).unwrap(), &expected);
        assert_byte_identical(&second.run(&feeds).unwrap(), &expected);
        let samples = expected[0].to_vec_f32();
        assert_ne!(&samples[..2], &previous[..previous.len().min(2)]);
        previous = samples;
    }

    let error = first
        .visit_node_execution_states(|_, _| {
            panic!("the opaque private stream has no portable inventory")
        })
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("portable execution state is not available"),
        "{error}"
    );
}

#[test]
fn selected_linked_cpu_splits_private_optional_work_from_control_flow() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let flip = graph.create_named_value("flip", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let bridge = graph.create_named_value("bridge", DataType::Float32, static_shape([2]));
    let optional = graph.create_named_value("optional", DataType::Undefined, vec![]);
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.set_inputs(vec![flip, x]);
    graph.add_output(y);
    let add_if = |graph: &mut Graph, cond, capture, output, then, otherwise| {
        let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
        for (name, op) in [("then_branch", then), ("else_branch", otherwise)] {
            let mut branch = Graph::new();
            let captured = branch.create_named_value(capture, DataType::Float32, static_shape([2]));
            let result = branch.create_named_value("result", DataType::Float32, static_shape([2]));
            branch.insert_node(Node::new(NodeId(0), op, vec![Some(captured)], vec![result]));
            branch.add_output(result);
            graph.set_subgraph(owner, name, branch);
        }
    };
    add_if(&mut graph, flip, "x", bridge, "Neg", "Abs");
    graph.insert_node(Node::new(
        NodeId(0),
        "Optional",
        vec![Some(bridge)],
        vec![optional],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "OptionalHasElement",
        vec![Some(optional)],
        vec![condition],
    ));
    // The capture directly connects the two If nodes, but the path through
    // the Optional group makes merging them non-convex.
    add_if(&mut graph, condition, "bridge", y, "Neg", "Relu");

    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .build()
        .unwrap();
    let prepared = selected.graph();
    assert_eq!(prepared.num_nodes(), 3);
    assert!(
        prepared
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let first = prepared.node(prepared.value(bridge).producer().unwrap());
    assert_eq!(first.inputs(), &[Some(flip), Some(x)]);
    let predicate = prepared.node(prepared.value(condition).producer().unwrap());
    assert_eq!(predicate.inputs(), &[Some(bridge)]);
    let conditional = prepared.node(prepared.value(y).producer().unwrap());
    assert_eq!(conditional.inputs(), &[Some(condition), Some(bridge)]);
    for (flip, data, expected) in [(true, [-2., 3.], [-2., 3.]), (false, [8., -9.], [-8., -9.])] {
        let flip = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(flip)]).unwrap();
        let input = Tensor::from_f32(&[2], &data).unwrap();
        let result = selected.run(&[("flip", &flip), ("x", &input)]).unwrap();
        assert_eq!(result[0].to_vec_f32(), expected);
    }
}

#[test]
fn linked_cpu_keeps_tensor_sequences_and_optionals_private() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([3]));
    let index = graph.create_named_value("index", DataType::Int64, static_shape([]));
    let extent = graph.intern_symbol("selected_extent");
    let y = graph.create_named_value("y", DataType::Float32, vec![extent.into()]);
    let sequence = graph.create_named_value("sequence", DataType::Float32, vec![]);
    let optional = graph.create_named_value("optional", DataType::Undefined, vec![]);
    let unwrapped = graph.create_named_value("unwrapped", DataType::Float32, vec![]);
    graph.set_inputs(vec![a, b, index]);
    graph.add_output(y);
    for (op, inputs, output) in [
        ("SequenceConstruct", vec![Some(a), Some(b)], sequence),
        ("Optional", vec![Some(sequence)], optional),
        ("OptionalGetElement", vec![Some(optional)], unwrapped),
        ("SequenceAt", vec![Some(unwrapped), Some(index)], y),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, inputs, vec![output]));
    }

    let builder = |model| {
        crate::InferenceSession::builder()
            .model_graph(model, weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
    };
    let build = |model| builder(model).build();
    let mut selected = build(graph.clone()).unwrap();
    assert_eq!(selected.graph().num_nodes(), 1);
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let run = |session: &mut crate::InferenceSession, index, a: [f32; 2], b: [f32; 3]| {
        let a = Tensor::from_f32(&[2], &a).unwrap();
        let b = Tensor::from_f32(&[3], &b).unwrap();
        let index = Tensor::from_i64(&[], &[index]).unwrap();
        session.run(&[("a", &a), ("b", &b), ("index", &index)])
    };
    let mut automatic = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    assert!(automatic.exec.adopted_native_host_program());
    let mut controlled = builder(graph.clone())
        .placement_control(PlacementControl::new())
        .build()
        .expect("fixed ownership must preserve executor-owned structural operations");
    let mut exclusive = builder(graph.clone())
        .placement_control(PlacementControl::new().require_exclusive(EpId(0)))
        .build()
        .expect("exclusive ownership must preserve executor-owned structural operations");
    for session in [
        &mut automatic,
        &mut selected,
        &mut controlled,
        &mut exclusive,
    ] {
        let retained = run(session, 0, [1., 2.], [3., 4., 5.]).unwrap();
        assert_eq!(retained[0].to_vec_f32(), [1., 2.]);
        assert!(
            run(session, 2, [-1., -2.], [-3., -4., -5.])
                .unwrap_err()
                .to_string()
                .contains("SequenceAt")
        );
        let next = run(session, 1, [6., 7.], [8., 9., 10.]).unwrap();
        assert_eq!(next[0].shape, [3]);
        assert_eq!(next[0].to_vec_f32(), [8., 9., 10.]);
        assert_eq!(retained[0].to_vec_f32(), [1., 2.]);
    }

    let mut shared_dimension = graph.clone();
    shared_dimension.value_mut(a).set_shape(vec![extent.into()]);
    let mut constrained = build(shared_dimension).unwrap();
    let Err(error) = run(&mut constrained, 1, [1., 2.], [3., 4., 5.]) else {
        panic!("SequenceAt must preserve the published output's shared source dimension");
    };
    assert!(
        error.to_string().contains("violates source shape"),
        "{error}"
    );
    let valid = run(&mut constrained, 0, [1., 2.], [3., 4., 5.]).unwrap();
    assert_eq!(valid[0].shape, [2]);

    graph.add_output(unwrapped);
    let cpu = crate::session_build::auto_detect_cpu_ep().unwrap();
    let declines_root = |graph: &Graph| {
        crate::session_build::try_compile_host_root(
            graph,
            &weights,
            &cpu,
            crate::PreparationOptions::default(),
            &crate::executor::BuildEnvironment {
                load_limits: OnnxLoadLimits::default(),
                fallback_ep: None,
                execution_resources: None,
                shared_weights: None,
                node_state_scope: None,
                model_path: None,
            },
        )
        .unwrap()
        .is_none()
    };
    assert!(
        declines_root(&graph),
        "a managed output cannot escape through a whole Host offer"
    );
    let Err(error) = build(graph) else {
        panic!("managed output cannot escape through a tensor-only compiled region");
    };
    assert!(error.to_string().contains("is not covered"), "{error}");

    let mut strings = Graph::new();
    strings.set_opset_import("", 29);
    let sequence = strings.create_named_value("strings", DataType::Undefined, vec![]);
    let len = strings.create_named_value("len", DataType::Int64, static_shape([]));
    strings.add_output(len);
    let mut empty = Node::new(NodeId(0), "SequenceEmpty", vec![], vec![sequence]);
    empty.attributes.insert(
        "dtype".into(),
        nxrt_ir::Attribute::Int(i64::from(DataType::String.to_onnx())),
    );
    strings.insert_node(empty);
    strings.insert_node(Node::new(
        NodeId(0),
        "SequenceLength",
        vec![Some(sequence)],
        vec![len],
    ));
    assert!(
        declines_root(&strings),
        "whole Host offers do not admit string-element sequences"
    );
}

#[test]
fn selected_linked_cpu_rebinds_overridable_initializer_defaults() {
    let weights = weights();
    for dynamic in [false, true] {
        let mut graph = Graph::new();
        graph.ir_version = Some(8);
        graph.set_opset_import("", 29);
        let shape = if dynamic {
            vec![graph.intern_symbol("rows").into()]
        } else {
            static_shape([2])
        };
        let [x, weight, y] = ["x", "weight", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, shape.clone()));
        graph.set_inputs(vec![x, weight]);
        graph.set_outputs(vec![y, weight]);
        graph.set_initializer(
            weight,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [2_f32, 3.].into_iter().flat_map(f32::to_le_bytes).collect(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(weight)],
            vec![y],
        ));
        let mut selected = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
            .build()
            .unwrap();
        let compiled = selected.graph().nodes().values().next().unwrap();
        assert!(compiled.requires_runtime_artifact());
        assert_eq!(compiled.inputs(), &[Some(x), Some(weight)]);
        assert_eq!(
            selected
                .graph()
                .overridable_initializer_inputs()
                .collect::<Vec<_>>(),
            [weight]
        );

        let input = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
        let first = selected.run(&[("x", &input)]).unwrap();
        assert_eq!(first[0].to_vec_f32(), [3., 5.]);
        assert_eq!(first[1].to_vec_f32(), [2., 3.]);

        let override_data = if dynamic {
            vec![10., -4., 7.]
        } else {
            vec![10., -4.]
        };
        let len = override_data.len();
        let input = Tensor::from_f32(&[len], &vec![1.; len]).unwrap();
        let replacement = Tensor::from_f32(&[len], &override_data).unwrap();
        let overridden = selected
            .run(&[("x", &input), ("weight", &replacement)])
            .unwrap();
        assert_eq!(
            overridden[0].to_vec_f32(),
            override_data
                .iter()
                .map(|value| value + 1.)
                .collect::<Vec<_>>()
        );
        assert_eq!(overridden[1].to_vec_f32(), override_data);
        if dynamic {
            assert!(matches!(
                selected.run(&[("x", &input)]),
                Err(SessionError::SymbolConflict { symbol, first: 3, second: 2 })
                    if symbol == "rows"
            ));
        }

        let input = Tensor::from_f32(&[2], &[-1., -2.]).unwrap();
        let restored = selected.run(&[("x", &input)]).unwrap();
        assert_eq!(restored[0].to_vec_f32(), [1., 1.]);
        assert_eq!(restored[1].to_vec_f32(), [2., 3.]);
        assert_eq!(first[0].to_vec_f32(), [3., 5.]);
        assert_eq!(first[1].to_vec_f32(), [2., 3.]);
        assert_eq!(overridden[1].to_vec_f32(), override_data);
    }
}

#[test]
fn selected_linked_cpu_retains_initializer_backing_without_runtime_weight_slots() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, constants, sum] = ["x", "a", "b", "constants", "sum"]
        .map(|name| graph.create_named_value(name, DataType::Uint8, static_shape([2])));
    graph.add_input(x);
    graph.add_output(constants);
    graph.add_output(sum);
    for (id, bytes) in [(a, vec![1, 2]), (b, vec![3, 4])] {
        graph.set_initializer(
            id,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Uint8,
                vec![2],
                bytes,
            ))),
        );
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![constants],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(constants)],
        vec![sum],
    ));
    for public_weight in [false, true] {
        let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
        let build = |model| {
            crate::InferenceSession::builder()
                .model_graph(model, weights.clone())
                .execution_provider(cpu.clone())
                .build()
        };
        let mut source = graph.clone();
        if public_weight {
            source.add_output(b);
        }
        let mut selected = build(source.clone()).unwrap();
        assert_host_owner(selected.heterogeneous_plan().unwrap(), EpId(0));
        let prepared = prepared_cpu_graph(source, cpu.as_ref(), &weights, None);
        assert_eq!(prepared.num_nodes(), 1);
        let node = prepared.nodes().values().next().unwrap();
        assert!(node.requires_runtime_artifact());
        assert_eq!(node.input_values().count(), 1 + usize::from(public_weight));
        assert!(node.input_values().any(|id| id == x));
        assert_eq!(node.input_values().any(|id| id == b), public_weight);
        assert!(prepared.try_value(a).is_none());
        assert_eq!(prepared.is_initializer(b), public_weight);
        assert!(prepared.required_outer_names().is_empty());
        for data in [[10_u8, 20], [2, 1]] {
            let input = Tensor::from_raw(DataType::Uint8, vec![2], &data).unwrap();
            let actual = selected.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].as_bytes(), [4, 6]);
            assert_eq!(actual[1].as_bytes(), [data[0] + 4, data[1] + 6]);
            if public_weight {
                assert_eq!(actual[2].as_bytes(), [3, 4]);
            }
        }
        if public_weight {
            let mut reused = prepared;
            let weight = |bytes| {
                nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                    DataType::Uint8,
                    vec![2],
                    bytes,
                )))
            };
            reused.set_initializer(b, weight(vec![30, 40]));
            let unrelated =
                reused.create_named_value("unrelated", DataType::Uint8, static_shape([2]));
            assert_eq!(unrelated, a, "exercise reuse of the retired arena slot");
            reused.set_initializer(unrelated, weight(vec![100, 101]));
            reused.add_output(unrelated);
            let input = Tensor::from_raw(DataType::Uint8, vec![2], &[10, 20]).unwrap();
            let order = crate::ExecutionProviderOrder::new(linked_compile_only_cpu(
                &weights,
                OnnxLoadLimits::default(),
            ))
            .then(cpu.clone());
            let actual = crate::InferenceSession::builder()
                .model_graph(reused.clone(), weights.clone())
                .execution_providers(order)
                .build()
                .unwrap()
                .run(&[("x", &input)])
                .unwrap();
            assert_eq!(actual[0].as_bytes(), [31, 42]);
            assert_eq!(actual[1].as_bytes(), [41, 62]);
            assert_eq!(actual[2].as_bytes(), [30, 40]);
            assert_eq!(actual[3].as_bytes(), [100, 101]);

            let reintroduced = reused.create_named_value("a", DataType::Uint8, static_shape([2]));
            assert_ne!(reintroduced, a);
            reused.set_initializer(reintroduced, weight(vec![11, 12]));
            reused.set_outputs(vec![constants, sum, b, reintroduced]);
            reused.remove_initializer(unrelated);
            reused.gc_value_if_orphan(unrelated);
            let Err(error) = build(reused) else {
                panic!("reintroducing a retired weight name cannot reuse the compiled artifact");
            };
            assert!(
                error.to_string().contains("private initializer 'a'"),
                "{error}"
            );
        }
    }
}

#[test]
fn selected_linked_cpu_publishes_constant_outputs_used_inside_region() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Int64, static_shape([2]));
    let extent = graph.create_named_value("extent", DataType::Int64, static_shape([1]));
    let sum = graph.create_named_value("sum", DataType::Int64, static_shape([2]));
    graph.add_input(x);
    graph.add_output(extent);
    graph.add_output(sum);
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![extent]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(extent)],
        vec![sum],
    ));
    {
        let mut selected = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
            .build()
            .unwrap();
        assert_host_owner(selected.heterogeneous_plan().unwrap(), EpId(0));
        assert_eq!(selected.graph().num_nodes(), 2);
        assert!(
            selected
                .graph()
                .nodes()
                .values()
                .all(|n| !n.has_runtime_artifact())
        );
        for data in [[15_i64, -20], [-1, 21]] {
            let input = Tensor::from_i64(&[2], &data).unwrap();
            let actual = selected.run(&[("x", &input)]).unwrap();
            assert_eq!(actual[0].to_vec_i64(), [2]);
            assert_eq!(actual[1].to_vec_i64(), data.map(|value| value + 2));
        }
    }

    let limits = OnnxLoadLimits::default();
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: linked_compile_only_cpu(&weights, limits),
    }];
    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    let mut wrapped = RegionPlanBuilder {
        weights: &weights,
        providers: &providers,
        memory_owner: &providers[0].provider,
        execution_resources: None,
        log_growing_symbols: false,
        preparation: crate::PreparationOptions::Provider,
        limits: &limits,
        shared_weights: None,
    }
    .build(plan, &graph)
    .unwrap();
    assert!(
        wrapped
            .native_regions()
            .next()
            .unwrap()
            .graph()
            .is_constant_initializer(extent)
    );
    let mut verify = wrapped.verify_sibling(Default::default(), None).unwrap();
    for data in [[15_i64, -20], [-1, 21]] {
        let input = Tensor::from_i64(&[2], &data).unwrap();
        let feeds = [("x", &input)];
        let actual = wrapped.run(&feeds).unwrap();
        assert_eq!(actual[0].to_vec_i64(), [2]);
        assert_eq!(actual[1].to_vec_i64(), data.map(|value| value + 2));
        assert_byte_identical(&actual, &verify.run(&feeds).unwrap());
    }
}

#[test]
fn selected_linked_cpu_resizes_nonzero_coordinate_outputs() {
    for opset in [13, 29] {
        check_linked_cpu_nonzero(opset);
    }
}

fn check_linked_cpu_nonzero(opset: u64) {
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let mut graph = Graph::new();
    graph.set_opset_import("", opset);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3]));
    let count = graph.intern_symbol("count");
    let y = graph.create_named_value(
        "y",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(2), nxrt_ir::Dim::Symbolic(count)],
    );
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(NodeId(0), "NonZero", vec![Some(x)], vec![y]));
    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights)
        .execution_provider(cpu)
        .build()
        .unwrap();
    assert_eq!(selected.graph().opset_import(""), Some(opset));
    assert_eq!(
        selected.graph().value(y).tensor_shape(),
        graph.value(y).tensor_shape()
    );
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );

    let cases: [([f32; 6], &[i64]); 3] = [
        ([0., -2., 3., 4., 0., -6.], &[0, 0, 1, 1, 1, 2, 0, 2]),
        ([-0.; 6], &[]),
        ([0., 0., 3., 0., 0., -6.], &[0, 1, 2, 2]),
    ];
    let mut retained = None;
    for (iteration, (input, coordinates)) in cases.into_iter().enumerate() {
        let input = Tensor::from_f32(&[2, 3], &input).unwrap();
        let feeds = [("x", &input)];
        let actual = selected.run(&feeds).unwrap();
        assert_eq!(actual[0].shape, [2, coordinates.len() / 2]);
        assert_eq!(actual[0].to_vec_i64(), coordinates);
        assert_byte_identical(&actual, &reference(&graph, &feeds));
        if iteration == 0 {
            retained = actual.into_iter().next();
        }
    }
    let retained = retained.unwrap();
    assert_eq!(retained.shape, [2, 4]);
    assert_eq!(retained.to_vec_i64(), cases[0].1);
}

#[test]
fn selected_linked_cpu_declines_unchecked_symbols_across_regions() {
    let weights = weights();
    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let counts = [
        graph.intern_symbol("count_x"),
        graph.intern_symbol("count_y"),
    ];
    let mut outputs = Vec::new();
    for (name, count) in ["x", "y"].into_iter().zip(counts) {
        let input = graph.create_named_value(name, DataType::Float32, static_shape([2, 3]));
        let output = graph.create_named_value(
            format!("{name}_indices"),
            DataType::Int64,
            vec![2.into(), count.into()],
        );
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(input)],
            vec![output],
        ));
        outputs.push(output);
    }
    let build = |graph| {
        crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
            .build()
    };
    let mut selected = build(graph.clone()).unwrap();
    assert_eq!(selected.graph().num_nodes(), 2);
    assert!(
        selected
            .graph()
            .nodes()
            .values()
            .all(Node::requires_runtime_artifact)
    );
    let x = Tensor::from_f32(&[2, 3], &[1., 0., 0., 0., 0., 0.]).unwrap();
    let y = Tensor::from_f32(&[2, 3], &[1., 2., 3., 0., 0., 0.]).unwrap();
    let actual = selected.run(&[("x", &x), ("y", &y)]).unwrap();
    assert_eq!(actual[0].shape, [2, 1]);
    assert_eq!(actual[1].shape, [2, 3]);

    graph
        .value_mut(outputs[1])
        .set_shape(vec![2.into(), counts[0].into()]);
    let Err(error) = build(graph) else {
        panic!("one region must not validate a symbol shared with another region");
    };
    assert!(error.to_string().contains("is not covered"), "{error}");
}

#[test]
fn linked_cpu_offers_regions_around_retained_and_unconvertible_nodes() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let mut graph = build_chain(&["Relu", "Neg", "Abs"]);
    let nodes = graph.topological_order().unwrap();
    let slots = [
        accel_slot(0, vec!["Neg"]),
        ProviderPlacement {
            ep: EpId(1),
            provider: cpu.clone(),
        },
    ];
    let plan = plan_with_host_region_discovery(&graph, &slots, &weights, &limits).unwrap();
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| part.ep)
            .collect::<Vec<_>>(),
        [EpId(1), EpId(0), EpId(1)],
    );
    assert_eq!(plan.transfers.len(), 2);
    let x = Tensor::from_f32(&[4], &[-3., 1., -2., 5.]).unwrap();
    let feeds = [("x", &x)];
    let actual = plan
        .into_session(&graph, &weights, &slots, &limits)
        .and_then(|mut session| session.run(&feeds))
        .unwrap();
    assert_byte_identical(&actual, &reference(&graph, &feeds));

    graph.set_opset_import("", 11);
    for outside_region in ["UnregisteredOperator", "RandomUniformLike"] {
        let mut unsupported = graph.node(nodes[1]).clone();
        unsupported.op_type = outside_region.into();
        graph.replace_node(nodes[1], unsupported);
        let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
        let claims = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None).unwrap();
        assert_eq!(
            claims
                .iter()
                .flat_map(|claim| claim.node_ids.iter().copied())
                .collect::<Vec<_>>(),
            [nodes[0], nodes[2]],
        );
    }
}

#[test]
fn linked_cpu_host_body_uses_the_callers_governed_resource_envelope() {
    use nxrt_ep_api::resources::{ExecutionResources, ResourceDomain};
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{
        HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };

    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone()).unwrap())
        .unwrap()
        .with_workspace_pool(HostWorkspacePool::governed(&manager, books.clone()).unwrap())
        .unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(memory)
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    );
    let domain = cpu.resource_domain().unwrap().clone();
    let scopes = Arc::new(ExecutionResources::new(domain.clone(), Vec::new()).unwrap());
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: cpu,
    }];
    let graph = primitive_add_relu_graph();
    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    assert_eq!(plan.partitions.len(), 1);
    assert!(matches!(
        plan.partitions[0].execution,
        PartitionExecution::CompiledHost(_)
    ));
    let wrong =
        Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), Vec::new()).unwrap());
    let Err(error) = SessionPlan::build(
        plan.clone(),
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        Some(wrong),
        &limits,
    ) else {
        panic!("governed Host region must reject a foreign resource domain");
    };
    assert!(error.to_string().contains("different model domains"));

    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights,
        &providers,
        &providers[0].provider,
        Some(scopes.clone()),
        &limits,
    )
    .unwrap();
    let provider = providers[0].provider.clone();
    let mut selected = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(provider.clone())
        .execution_resources(scopes.clone())
        .build()
        .unwrap();
    let wrong_envelope = Arc::new(ExecutionResources::new(domain, Vec::new()).unwrap());
    let Err(error) = crate::InferenceSession::builder()
        .model_graph(
            prepared_cpu_graph(graph.clone(), provider.as_ref(), &weights, Some(&scopes)),
            weights.clone(),
        )
        .execution_provider(provider)
        .execution_resources(wrong_envelope)
        .build()
    else {
        panic!("same-domain replacement must not reuse a selected CPU artifact");
    };
    assert!(
        error
            .to_string()
            .contains("original prepared resource envelope"),
        "{error}"
    );
    for (input, expected) in [
        ([-1., 2., -3., 5.], [0., 0., 7., 0.]),
        ([2., 4., 0., 21.], [3., 1., 10., 1.]),
    ] {
        let input = Tensor::from_f32(&[4], &input).unwrap();
        let actual = executor.run(&[("x", &input)]).unwrap();
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_byte_identical(&selected.run(&[("x", &input)]).unwrap(), &actual);
    }
    drop(selected);
    drop(executor);
    drop(providers);
    drop(scopes);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn routed_scan_reuses_ports_and_keeps_the_primary_program() {
    let mut graph = crate::selected_sibling_tests::recurrent_state_graph();
    for id in [graph.inputs()[1], graph.outputs()[1]] {
        graph
            .value_mut(id)
            .set_tensor_facts(DataType::Float32, static_shape([1, 3]));
    }
    let store = weights();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, store.clone())
        .execution_provider(linked_compile_only_cpu(&store, OnnxLoadLimits::default()))
        .placement_control(PlacementControl::new().require_exclusive(EpId(0)))
        .build()
        .unwrap();
    assert!(session.exec.routing().is_some());
    assert!(session.enable_decode_inline().unwrap());
    let sibling = session.decode_inline_exec.as_mut().unwrap();
    assert!(Arc::ptr_eq(
        &sibling.routing().unwrap().program,
        &session.exec.routing().unwrap().program
    ));
    assert!(sibling.native_regions().all(|exec| {
        exec.graph()
            .nodes()
            .values()
            .all(|node| node.op_type != "Scan")
    }));
    let mut state = Tensor::from_f32(&[3], &[0.; 3]).unwrap();
    for n in [2., 1., -4.] {
        let input = Tensor::from_f32(&[1, 3], &[n, 1., -2.]).unwrap();
        let feeds = [("past_state", &state), ("x", &input)];
        let mut expected = session.exec.run(&feeds).unwrap();
        let actual = sibling.run(&feeds).unwrap();
        assert_byte_identical(&actual, &expected);
        state = expected.remove(0);
    }
}

fn assert_split_body(plan: &SessionPlan, builds: u64, runs: u64) {
    let stats = plan.control_flow_stats();
    assert_eq!(stats.subgraph_builds, builds);
    assert_eq!(stats.subgraph_runs, runs);
    plan.require_stateless_regions().unwrap();
}

fn split_body_plan(graph: Graph, ops: Vec<&'static str>) -> SessionPlan {
    // Advertise an accelerator but execute these ordinary kernels on Host
    // memory. The delegated CPU registry certifies their semantic state.
    let mut ep = AcceleratorEp::new(ops);
    ep.device = DeviceId::cpu();
    ep.cpu_inventory = true;
    ep.reported_device_type = Some(DeviceType::Cuda);
    crate::session_build::build_with_mode(
        graph,
        weights(),
        Arc::new(ep),
        false,
        true,
        None,
        None,
        &Default::default(),
    )
    .unwrap()
}

#[test]
fn routed_if_child_reuses_schedule_and_rebinds_lexical_inputs() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.set_inputs(vec![x, cond]);
    graph.add_output(y);
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![y]));
    for (name, op) in [("then_branch", "Neg"), ("else_branch", "Abs")] {
        let mut body = build_chain(&["Relu", op]);
        body.set_inputs(vec![]);
        graph.set_subgraph(owner, name, body);
    }
    let mut plan = split_body_plan(graph, vec!["Relu", "If"]);
    for (flag, n) in [(1, 2.), (0, 3.), (1, 4.)] {
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[flag]).unwrap();
        let x = Tensor::from_f32(&[4], &[-1., n, 0., 1.]).unwrap();
        let y = if n == 2. {
            plan.run(&[("x", &x), ("cond", &condition)])
        } else {
            plan.run_inputs(
                crate::RegionInputs::ScopedHost(&[
                    ("x", x.borrow_host().unwrap()),
                    ("cond", condition.borrow_host().unwrap()),
                ]),
                None,
            )
        }
        .unwrap();
        let sign = if flag == 1 { -1. } else { 1. };
        assert_eq!(y[0].to_vec_f32(), [0., sign * n, 0., sign]);
    }
    assert_split_body(&plan, 2, 3);
}

#[test]
fn routed_scan_child_keeps_one_plan_for_all_iterations() {
    let mut graph = crate::selected_sibling_tests::recurrent_state_graph();
    // The mock dispatches CPU kernels directly without a version converter.
    graph.set_opset_import("", 29);
    for body in graph.subgraph_values_mut() {
        body.set_opset_import("", 29);
    }
    let mut plan = split_body_plan(graph, vec!["Scan", "Add"]);
    let past = Tensor::from_f32(&[3], &[0., 1., -1.]).unwrap();
    let x = Tensor::from_f32(&[3, 3], &[1., 1., 2., 2., 3., 4., -1., 1., 1.]).unwrap();
    for _ in 0..2 {
        let result = plan.run(&[("past_state", &past), ("x", &x)]).unwrap();
        assert_eq!(result[0].to_vec_f32(), [2., 6., 6.]);
        assert_eq!(
            result[1].to_vec_f32(),
            [1., 2., 2., 6., 15., 20., -2., 6., 6.]
        );
    }
    assert_split_body(&plan, 1, 6);
}

#[test]
fn routed_loop_child_forwards_condition_and_rebinds_carried_input() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let trip = graph.create_named_value("trip", DataType::Int64, static_shape([]));
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.set_inputs(vec![trip, cond, x]);
    graph.add_output(y);
    let owner = graph.insert_node(Node::new(
        NodeId(0),
        "Loop",
        vec![Some(trip), Some(cond), Some(x)],
        vec![y],
    ));
    let mut body = build_chain(&["Neg", "Relu"]);
    let iteration = body.create_named_value("iteration", DataType::Int64, static_shape([]));
    let condition = body.create_named_value("condition", DataType::Bool, static_shape([]));
    body.set_inputs(vec![iteration, condition, body.inputs()[0]]);
    body.set_outputs(vec![condition, body.outputs()[0]]);
    graph.set_subgraph(owner, "body", body);
    let mut plan = split_body_plan(graph, vec!["Loop", "Relu"]);
    let cond = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (count, expected) in [(0, [-1., 2., -3., 4.]), (1, [1., 0., 3., 0.]), (2, [0.; 4])] {
        let n = Tensor::from_i64(&[], &[count]).unwrap();
        assert_eq!(
            plan.run(&[("trip", &n), ("cond", &cond), ("x", &x)])
                .unwrap()[0]
                .to_vec_f32(),
            expected
        );
    }
    assert_split_body(&plan, 1, 3);
}

#[test]
fn routed_child_random_state_survives_eviction_and_restore() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let rows = graph.intern_symbol("rows");
    let [x, y] =
        ["x", "y"].map(|name| graph.create_named_value(name, DataType::Float32, vec![rows.into()]));
    let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
    graph.set_inputs(vec![x, cond]);
    graph.add_output(y);
    let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![y]));
    for (name, op) in [
        ("then_branch", "RandomUniformLike"),
        ("else_branch", "Identity"),
    ] {
        let mut body = Graph::new();
        body.set_opset_import("", 29);
        let rows = body.intern_symbol("rows");
        let [x, mid, out] = ["x", "mid", "out"]
            .map(|name| body.create_named_value(name, DataType::Float32, vec![rows.into()]));
        body.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![mid]));
        let mut node = Node::new(NodeId(0), op, vec![Some(mid)], vec![out]);
        if op == "RandomUniformLike" {
            node.attributes.insert("seed".into(), Attribute::Float(42.));
        }
        body.insert_node(node);
        body.add_output(out);
        graph.set_subgraph(owner, name, body);
    }
    let mut plan = split_body_plan(graph.clone(), vec!["If", "RandomUniformLike"]);
    let mut reference = crate::InferenceSession::from_graph(graph.clone()).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let run = |plan: &mut SessionPlan, n| {
        let x = Tensor::from_f32(&[n], &vec![1.; n]).unwrap();
        plan.run(&[("x", &x), ("cond", &condition)])
            .unwrap()
            .remove(0)
    };
    let save = |plan: &mut SessionPlan| {
        let mut payload = Vec::new();
        plan.visit_node_execution_states(&mut |path, state| {
            assert_eq!(path.node, NodeId(1));
            assert!(path.to_string().contains("then_branch"));
            assert!(payload.is_empty());
            payload.resize(state.portable_len(), 0);
            state.write_portable(&mut payload)?;
            Ok(())
        })
        .unwrap();
        assert!(!payload.is_empty());
        payload
    };
    let initial = save(&mut plan);
    let first = run(&mut plan, 2);
    assert_eq!(first.as_bytes(), run(&mut reference.exec, 2).as_bytes());
    let checkpoint = save(&mut plan);
    assert_ne!(initial, checkpoint);
    plan.visit_initial_node_execution_states(&mut |_, state| {
        let mut payload = vec![0; state.portable_len()];
        state.write_portable(&mut payload)?;
        assert_eq!(payload, initial);
        Ok(())
    })
    .unwrap();
    assert_eq!(save(&mut plan), checkpoint);
    let mut expected = Vec::new();
    for n in [3, 4, 5, 6, 2] {
        let value = run(&mut plan, n);
        assert_eq!(value.as_bytes(), run(&mut reference.exec, n).as_bytes());
        expected.push(value);
    }
    assert_eq!(plan.control_flow_stats().subgraph_builds, 6);
    plan.visit_node_execution_states(&mut |_, state| {
        state.restore_portable(&checkpoint)?;
        Ok(())
    })
    .unwrap();
    for value in expected {
        assert_eq!(run(&mut plan, value.shape[0]).as_bytes(), value.as_bytes());
    }

    // Moving the stream itself to the fallback provider needs a transfer contract.
    let mut invalid = split_body_plan(graph, vec!["If", "Relu"]);
    let before = save(&mut invalid);
    for _ in 0..2 {
        let x = Tensor::from_f32(&[2], &[1.; 2]).unwrap();
        let error = invalid
            .run(&[("x", &x), ("cond", &condition)])
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("changed provider or state codec"),
            "{error}"
        );
        assert_eq!(save(&mut invalid), before);
    }
}
