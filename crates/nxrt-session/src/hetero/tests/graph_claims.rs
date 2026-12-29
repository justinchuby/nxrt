use super::*;

#[test]
fn ordered_graph_claims_only_restrict_the_selected_extracted_regions() {
    let graph = build_chain(&["Neg", "Relu", "Abs"]);
    for (compiled, graph_claim, mixed) in [
        (true, "Relu", true),
        (true, "Neg", false),
        (false, "Relu", true),
        (false, "Neg", false),
    ] {
        let mut legacy = AcceleratorEp::new(vec!["Neg"]);
        legacy.graph_claims.push(graph_claim);
        let mut host = AcceleratorEp::new(vec!["Relu"]);
        host.host_model_paths = compiled.then(|| Arc::new(Mutex::new(Vec::new())));
        host.return_host_artifact = compiled;
        let host = Arc::new(host);
        let order = crate::ExecutionProviderOrder::new(Arc::new(legacy)).then(host.clone());
        let fallback = if compiled {
            cpu_slot(2).provider
        } else {
            Arc::new(CpuExecutionProvider::new().unwrap())
        };
        let passes = ORDERED_REGION_DISCOVERY_CALLS.get();
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            Some(fallback),
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        assert_eq!(
            session.heterogeneous_placement_report().is_some(),
            mixed,
            "compiled={compiled}, graph_claim={graph_claim}"
        );
        assert_eq!(
            host.compiled_host_claims.lock().unwrap().len(),
            usize::from(compiled && mixed)
        );
        if !compiled {
            assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), passes);
        }
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn standalone_split_admits_the_same_graph_owners_at_every_entry() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let limits = OnnxLoadLimits::default();
    for (claim, exclusive, conflict) in [
        ("Relu", false, None),
        ("Neg", false, Some("graph-backed claim")),
        ("Relu", true, Some("requires exclusive graph ownership")),
    ] {
        let mut primary = AcceleratorEp::new(vec!["Neg"]);
        primary.graph_claims.push(claim);
        primary.exclusive_host = exclusive;
        primary.device = DeviceId::cpu();
        let providers = [
            ProviderPlacement {
                ep: EpId(0),
                provider: Arc::new(primary),
            },
            cpu_slot(1),
        ];
        let assigned = plan_assigned(Cow::Borrowed(&graph), false, &providers, |id| {
            Some(EpId(u32::from(id != nodes[0])))
        });
        let selected = plan(&graph, &providers, &limits);
        let classified = classify_placement(&graph, &providers, &limits).map(|decision| {
            let PlacementDecision::Heterogeneous(split) = decision else {
                panic!("two different owners require a split")
            };
            *split
        });
        for (entry, result) in [
            ("assigned", assigned),
            ("selected", selected),
            ("classified", classified),
        ] {
            if let Some(reason) = conflict {
                assert!(
                    matches!(&result, Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                    if placement_summary.contains(reason)),
                    "{entry} should refuse {reason}: {result:?}"
                );
            } else {
                let split = result.unwrap();
                assert_eq!(split.node_placement[&nodes[0]], EpId(0));
                assert_eq!(split.node_placement[&nodes[1]], EpId(1));
            }
        }
    }
}

#[test]
fn automatic_graph_claim_conflict_preserves_whole_fallback() {
    let graph = build_chain(&["Neg", "Relu"]);
    // A CPU-backed capability fixture exercises automatic replacement
    // without requiring a device driver.
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.device = DeviceId::new(DeviceType::Cuda, 0);
    primary.enable_candidate_recovery();
    primary.graph_claims.push("Neg");
    let mut session = crate::session_build::build_with_mode(
        graph.clone(),
        weights(),
        Arc::new(primary),
        false,
        true,
        Some(cpu_slot(1).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(session.heterogeneous_placement_report().is_none());
    let tensor = Tensor::from_f32(&[4], &[-2., 1., -3., 4.]).unwrap();
    let inputs = [("x", &tensor)];
    assert_eq!(
        session.run(&inputs).unwrap()[0].as_bytes(),
        reference(&graph, &inputs)[0].as_bytes()
    );
}

#[test]
fn costed_split_rejects_graph_claims_only_on_its_assigned_extracted_nodes() {
    let graph = build_chain(&["Neg", "Relu"]);
    let order = graph.topological_order().unwrap();
    let [neg, relu] = order.as_slice() else {
        panic!("expected two source nodes");
    };
    let limits = OnnxLoadLimits::default();
    for (graph_claim, exclusive, admitted) in [
        ("Relu", false, true),
        ("Neg", false, false),
        ("Neg", true, true),
    ] {
        let mut legacy = AcceleratorEp::new(vec!["Neg", "Relu"]);
        legacy.graph_claims.push(graph_claim);
        let controls = if exclusive {
            PlacementControl::new().require_exclusive(EpId(0))
        } else {
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([*neg].into()), EpId(0))
                .pin_region(crate::RegionSelector::Nodes([*relu].into()), EpId(1))
        };
        let planner = PlacementPlanner::new(vec![
            EpCandidate::from_provider(EpId(0), Arc::new(legacy)),
            EpCandidate::from_provider(EpId(1), cpu_slot(1).provider),
        ])
        .with_control(controls);
        let plan = planner.plan(&graph, None, &limits);
        if admitted {
            let plan = plan.unwrap().heterogeneous;
            assert_eq!(plan.node_placement[neg], EpId(0));
            assert_eq!(plan.node_placement[relu], EpId(u32::from(!exclusive)));
        } else {
            assert!(matches!(
                plan,
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                    if placement_summary.contains(&format!("graph-backed claim for selected source node #{} (Neg)", neg.0))
            ));
        }
    }
}

#[test]
fn explicit_cpu_completes_closed_host_offers_without_a_declared_fallback() {
    let graph = build_chain(&["Neg", "Relu"]);
    let ids = graph.topological_order().unwrap();
    let node = graph.node(ids[0]);
    let claim = SourceRegionClaim {
        node_ids: vec![node.id()],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: None,
    };
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    for (mixed, declines, issues_offer, rollback_fails, compile_only) in [
        (true, true, true, false, true),
        (true, true, false, false, true),
        (true, false, true, false, true),
        (false, true, true, false, true),
        (true, true, true, true, true),
        (true, true, false, true, true),
        (true, true, true, false, false),
        (true, true, false, false, false),
        (true, false, true, false, false),
    ] {
        let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
        provider.compiled_regions_only = compile_only;
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(issues_offer.then(|| claim.clone()).into_iter().collect());
        provider.return_host_artifact = true;
        provider.legacy_optimizer_decline = declines.then_some("fixture declined the whole graph");
        provider.host_rollback_failure = rollback_fails;
        let provider = Arc::new(provider);
        let build = |limits: &OnnxLoadLimits| {
            crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                crate::ExecutionProviderOrder::new(provider.clone()),
                false,
                mixed,
                Some(cpu.clone()),
                None,
                limits,
            )
        };
        if !declines {
            let limited = OnnxLoadLimits {
                expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
                ..limits
            };
            assert!(matches!(
                build(&limited),
                Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    ..
                }))
            ));
        }
        let probes = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let result = build(&limits);
        let expects_cover = mixed && issues_offer;
        assert_eq!(
            provider.compiled_host_claims.lock().unwrap().len(),
            usize::from(expects_cover),
        );
        if declines && !expects_cover {
            let Err(error) = result else {
                panic!("an incomplete closed cover must not run");
            };
            if rollback_fails {
                assert!(
                    error
                        .to_string()
                        .contains("injected whole Host rollback failure"),
                    "{error}"
                );
                assert_eq!(
                    provider
                        .host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    1
                );
                continue;
            }
            assert!(
                error
                    .to_string()
                    .contains("fixture declined the whole graph"),
                "{error}"
            );
            continue;
        }
        let mut session = result.unwrap();
        if expects_cover {
            assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), probes);
            let plan = &session.routing().unwrap().program.plan;
            assert!(plan.is_compiled_host_cover());
            assert_eq!(
                plan.node_placement,
                HashMap::from([(ids[0], EpId(0)), (ids[1], EpId(1))])
            );
            assert_eq!(plan.transfers.len(), 1);
            assert!(Arc::ptr_eq(session.allocation_provider(), &cpu));
        } else {
            assert!(session.single().is_some());
            assert!(
                provider
                    .host_model_paths
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .is_empty()
            );
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn explicit_cpu_completes_live_calls_beside_a_custom_host_offer() {
    const WHOLE_DECLINE: &str = "fixture declined the whole Host graph";
    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let activated = graph.outputs()[0];
    let domain = "fixture.neg";
    graph.set_opset_import(domain, 1);
    let output = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let mut neg = Node::new(NodeId(0), "Neg", vec![Some(activated)], vec![output]);
    neg.set_domain(domain);
    let neg = graph.insert_node(neg);
    graph.set_outputs(vec![output]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let build = |provider: Arc<dyn ExecutionProvider>, mixed, limits: &OnnxLoadLimits| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(provider),
            false,
            mixed,
            Some(fallback.clone()),
            None,
            limits,
        )
    };
    let primary = |offers| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.compiled_regions_only = true;
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        provider.compiled_host_source_domain = Some(domain);
        provider.return_host_artifact = true;
        provider.legacy_optimizer_decline = Some(WHOLE_DECLINE);
        Arc::new(provider)
    };
    let provider = primary(vec![SourceRegionClaim {
        node_ids: vec![neg],
        input_values: vec![activated],
        output_values: vec![output],
        lowered_work: None,
    }]);
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(8).unwrap(),
        ..limits
    };
    let assert_whole_decline = |result| {
        assert!(matches!(
            result,
            Err(SessionError::Optimize(
                nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }
            )) if reason.contains(WHOLE_DECLINE)
        ));
    };
    assert_whole_decline(build(provider.clone(), true, &limited));
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
    assert_whole_decline(build(provider.clone(), false, &limits));
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
    assert!(
        provider
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    let mut session = build(provider.clone(), true, &limits)
        .expect("the configured CPU compiler can offer the call beside the custom Host region");
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(call, EpId(1)), (neg, EpId(0))])
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, activated);
    let source = plan.legalized_graph.as_deref().unwrap();
    assert_eq!(source.node(call).op_type, "OuterFusedAddRelu");
    assert_eq!(source.opset_import(domain), Some(1));
    let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 2);
    assert_eq!(provider.compiled_host_claims.lock().unwrap().len(), 1);

    let unavailable = primary(Vec::new());
    assert_whole_decline(build(unavailable.clone(), true, &limits));
    assert!(unavailable.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn standalone_cpu_completes_an_explicit_host_pair_without_leaf_discovery() {
    // Both providers can also execute singleton kernels. An explicit CPU
    // authorizes completion, including a compiler fork only for the missing work.
    for declared in [false, true] {
        let graph = build_chain(&["Neg", "Relu"]);
        let ids = graph.topological_order().unwrap();
        let cpu = cpu_slot(1).provider;
        let mut primary = AcceleratorEp::new(vec!["Neg"]);
        primary.host_model_paths = Some(ModelPathLog::default());
        primary.return_host_artifact = true;
        if declared {
            primary.automatic_host_fallback = Some(cpu.clone());
        }
        let primary = Arc::new(primary);
        let probes = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let mut session = crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            crate::ExecutionProviderOrder::new(primary.clone()),
            false,
            true,
            Some(cpu.clone()),
            None,
            &OnnxLoadLimits::default(),
        )
        .unwrap();
        let routing = session.routing().expect("both regions must be selected");
        let plan = &routing.program.plan;
        assert!(plan.is_compiled_host_cover(), "declared={declared}");
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), probes);
        assert_eq!(
            plan.node_placement,
            HashMap::from([(ids[0], EpId(0)), (ids[1], EpId(1))])
        );
        assert_eq!(plan.partitions.len(), 2);
        assert!(
            plan.partitions
                .iter()
                .all(|part| matches!(part.execution, PartitionExecution::CompiledHost(_)))
        );
        assert_eq!(primary.compiled_host_claims.lock().unwrap().len(), 1);
        assert!(Arc::ptr_eq(session.allocation_provider(), &cpu));
        assert!(cpu.host_region_compiler().is_none());
        assert!(
            routing.program.providers[&EpId(1)]
                .host_region_compiler()
                .is_some()
        );
        for values in [[-1., 2., -3., 4.], [2., -4., -1., 0.]] {
            let x = Tensor::from_f32(&[4], &values).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                values.map(|v| (-v).max(0.))
            );
        }
    }
}

#[test]
fn explicit_host_pair_does_not_retry_a_selected_compile_failure_as_leaves() {
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.host_model_paths = Some(ModelPathLog::default());
    // The compiler offers Neg but deliberately fails during Compile.
    let primary = Arc::new(primary);
    let probes = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let error = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg", "Relu"]),
        weights(),
        crate::ExecutionProviderOrder::new(primary.clone()),
        false,
        true,
        Some(cpu_slot(1).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("selected Compile failure must be terminal");
    assert!(
        error.to_string().contains("recorded model source path"),
        "{error}"
    );
    assert_eq!(primary.compiled_host_claims.lock().unwrap().len(), 1);
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), probes);
}

#[test]
fn explicit_host_pair_without_a_retained_offer_keeps_standalone_coverage() {
    let forks = Arc::new(AtomicUsize::new(0));
    let mut fallback = AcceleratorEp::new(vec!["Relu"]);
    fallback.device = DeviceId::cpu();
    fallback.host_compiler_forks = Some(forks.clone());
    fallback.host_compiler_fork_failure = Some("unused completion compiler");
    let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
    let queries = ModelPathLog::default();
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.host_model_paths = Some(queries.clone());
    primary.host_offers = Some(Vec::new());
    let mut session = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg", "Relu"]),
        weights(),
        crate::ExecutionProviderOrder::new(Arc::new(primary)),
        false,
        true,
        Some(fallback.clone()),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(queries.lock().unwrap().len(), 1);
    assert_eq!(forks.load(Ordering::Relaxed), 0);
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    assert_eq!(plan.partitions.len(), 2);
    assert!(!plan.is_compiled_host_cover());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn explicit_cpu_completion_preserves_the_prepared_host_scope() {
    use nxrt_ep_api::resources::ExecutionResources;
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let manager = ProcessMemoryManager::new().unwrap();
    let memory = || {
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1 << 20,
            0,
        )));
        CpuMemoryResources::default()
            .with_buffer_memory(CpuBufferMemory::governed(&manager, governor).unwrap())
            .unwrap()
    };
    let shared = memory();
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let linked = |memory| {
        CpuExecutionProvider::initialized_with_resources(memory)
            .unwrap()
            .with_host_region_compiler(caller_bound_compiler(&weights, limits))
    };
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.inner = linked(shared.clone());
    primary.device = DeviceId::cpu();
    primary.compiled_regions_only = true;
    primary.host_model_paths = Some(ModelPathLog::default());
    primary.return_host_artifact = true;
    primary.legacy_optimizer_decline = Some("fixture declined the whole resource-scoped graph");
    let primary = Arc::new(primary);
    let resources = Arc::new(
        ExecutionResources::new(primary.resource_domain().unwrap().clone(), Vec::new()).unwrap(),
    );
    let build = |requested, fallback| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(requested),
            false,
            true,
            Some(fallback),
            Some(resources.clone()),
            &limits,
        )
    };
    let unlinked = |memory| -> Arc<dyn ExecutionProvider> {
        Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap())
    };
    let Err(error) = build(primary.clone(), unlinked(memory())) else {
        panic!("an incompatible allocation owner cannot execute the mixed Host cover");
    };
    assert!(
        error.to_string().contains("different model domains"),
        "{error}"
    );
    assert!(primary.compiled_host_claims.lock().unwrap().is_empty());

    let fallback = unlinked(shared.clone());
    let mut session = build(primary.clone(), fallback.clone())
        .expect("both Host owners share the prepared domain");
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let routing = session.routing().unwrap();
    let plan = &routing.program.plan;
    let compiler = &routing.program.providers[&EpId(1)];
    assert!(compiler.host_region_compiler().is_some());
    assert!(!Arc::ptr_eq(compiler, &fallback));
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.partitions
            .iter()
            .map(|region| region.ep)
            .collect::<Vec<_>>(),
        [EpId(0), EpId(1)],
    );
    assert_eq!(session.native_regions().count(), 2);
    for region in session.native_regions() {
        assert!(Arc::ptr_eq(
            region.execution_resources().unwrap(),
            &resources
        ));
    }
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );

    let mut primary_only = AcceleratorEp::new(vec!["Neg", "Relu"]);
    primary_only.inner = linked(shared);
    primary_only.device = DeviceId::cpu();
    primary_only.compiled_regions_only = true;
    primary_only.host_model_paths = Some(ModelPathLog::default());
    primary_only.return_host_artifact = true;
    primary_only.legacy_optimizer_decline = Some("fixture needs a compiled whole region");
    let requested: Arc<dyn ExecutionProvider> = Arc::new(primary_only);
    let forks = Arc::new(AtomicUsize::new(0));
    let mut foreign = AcceleratorEp::new(Vec::new());
    foreign.inner = CpuExecutionProvider::initialized_with_resources(memory()).unwrap();
    foreign.device = DeviceId::cpu();
    foreign.host_compiler_forks = Some(forks.clone());
    foreign.host_compiler_fork_failure = Some("an unused CPU must not be forked");
    let mut session = build(requested.clone(), Arc::new(foreign))
        .expect("an unused fallback need not join the prepared scope");
    assert_eq!(forks.load(Ordering::Relaxed), 0);
    assert!(Arc::ptr_eq(session.allocation_provider(), &requested));
    assert_eq!(session.native_regions().count(), 1);
    assert!(Arc::ptr_eq(
        session
            .native_regions()
            .next()
            .unwrap()
            .execution_resources()
            .unwrap(),
        &resources,
    ));
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn explicit_cpu_completion_keeps_symbolic_geometry_private_to_its_region() {
    let (graph, [neg, nonzero, shape]) = private_symbolic_host_graph_with_negation();
    let edge = graph.node(neg).outputs()[0].unwrap();
    let coords = graph.node(nonzero).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let queries = ModelPathLog::default();
    let build = |limits: &OnnxLoadLimits, rollback_fails| {
        let mut provider = AcceleratorEp::new(vec!["Neg"]);
        provider.compiled_regions_only = true;
        provider.host_model_paths = Some(queries.clone());
        provider.return_host_artifact = true;
        provider.legacy_optimizer_decline = Some("fixture declined the symbolic whole graph");
        provider.host_rollback_failure = rollback_fails;
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(Arc::new(provider)),
            false,
            true,
            Some(cpu.clone()),
            None,
            limits,
        )
    };
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..limits
    };
    for rollback_fails in [false, true] {
        assert!(matches!(
            build(&limited, rollback_fails),
            Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                ..
            }))
        ));
    }
    assert!(queries.lock().unwrap().is_empty());

    let mut session =
        build(&limits, false).expect("only the fixed edge needs to cross into the CPU region");
    assert!(Arc::ptr_eq(session.allocation_provider(), &cpu));
    let plan = &session.routing().unwrap().program.plan;
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(neg, EpId(0)), (nonzero, EpId(1)), (shape, EpId(1))]),
    );
    let [transfer] = plan.transfers.as_slice() else {
        panic!("expected exactly one transfer into the CPU region");
    };
    assert_eq!(
        (transfer.value, transfer.from_ep, transfer.to_ep),
        (edge, EpId(0), EpId(1))
    );
    assert!(!nxrt_ir::is_fully_static(
        plan.legalized_graph
            .as_deref()
            .unwrap()
            .value(coords)
            .shape()
    ));
    for (value, count) in [(0., 0), (3., 1), (0., 0)] {
        let input = Tensor::from_f32(&[1], &[value]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [1, count],
        );
    }
}

#[test]
fn automatic_host_cover_prepares_only_a_needed_compiling_fallback() {
    let graph = build_chain(&["Neg", "Relu"]);
    let offers: Vec<_> = graph
        .nodes()
        .iter()
        .map(|(id, node)| SourceRegionClaim {
            node_ids: vec![id],
            input_values: node.input_values().collect(),
            output_values: node.output_values().collect(),
            lowered_work: None,
        })
        .collect();
    let fork_error = "test fallback compiler setup failed";
    for (primary_count, fail_fork) in [(0, true), (1, false), (1, true), (2, true)] {
        let forks = Arc::new(AtomicUsize::new(0));
        let mut fallback = AcceleratorEp::new(vec![]);
        fallback.device = DeviceId::cpu();
        fallback.host_compiler_forks = Some(forks.clone());
        fallback.host_compiler_fork_failure = fail_fork.then_some(fork_error);
        let fallback = Arc::new(fallback);

        let mut primary = AcceleratorEp::new(if primary_count == 0 {
            vec!["Neg", "Relu"]
        } else {
            vec![]
        });
        primary.host_model_paths = Some(ModelPathLog::default());
        primary.host_offers = Some(offers[..primary_count].to_vec());
        primary.return_host_artifact = true;
        primary.automatic_host_fallback = Some(fallback.clone());
        let primary = Arc::new(primary);
        let session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(primary.clone()),
            false,
            true,
            Some(fallback.clone()),
            None,
            &OnnxLoadLimits::default(),
        );
        assert_eq!(
            forks.load(Ordering::Relaxed),
            usize::from(primary_count == 1)
        );
        if primary_count == 1 && fail_fork {
            let error = session.err().expect("a needed fork failure is terminal");
            assert!(
                matches!(
                    &error,
                    SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(message)) if message == fork_error
                ),
                "{error}"
            );
            assert!(primary.compiled_host_claims.lock().unwrap().is_empty());
            continue;
        }
        let mut session = session.unwrap();
        assert_eq!(
            primary.compiled_host_claims.lock().unwrap().as_slice(),
            &offers[..primary_count],
        );
        let owner: Arc<dyn ExecutionProvider> = if primary_count == 1 {
            fallback.clone()
        } else {
            primary.clone()
        };
        assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
        if primary_count == 0 {
            assert!(session.routing().is_none());
        } else {
            let routing = session.routing().expect("the automatic cover must execute");
            assert!(routing.program.plan.is_compiled_host_cover());
            if primary_count == 1 {
                let compiler = routing.program.providers[&EpId(1)]
                    .as_any()
                    .and_then(|provider| provider.downcast_ref::<CpuExecutionProvider>())
                    .expect("the selected fallback must be the compiling CPU fork");
                assert!(compiler.shares_host_allocation_context(&fallback.inner));
            } else {
                assert!(
                    routing
                        .program
                        .plan
                        .partitions
                        .iter()
                        .all(|region| region.ep == EpId(0))
                );
            }
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn automatic_host_cover_keeps_whole_cpu_preparation_after_no_region_is_retained() {
    for unseen_source in [true, false] {
        let graph = if unseen_source {
            let mut graph = build_chain(&["Relu"]);
            graph.set_opset_import("fixture.relu", 1);
            let node = graph.nodes().keys().next().unwrap();
            graph.node_mut(node).set_domain("fixture.relu");
            graph
        } else {
            build_chain(&["Neg", "Relu"])
        };
        let forks = Arc::new(AtomicUsize::new(0));
        let mut fallback = AcceleratorEp::new(vec!["Relu"]);
        fallback.device = DeviceId::cpu();
        fallback.host_compiler_forks = Some(forks.clone());
        fallback.host_compiler_fork_failure =
            Some("unclaimed Host discovery must not fork the CPU");
        fallback.legacy_default_domain = Some("fixture.relu");
        let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);

        let mut primary = AcceleratorEp::new(if unseen_source { vec![] } else { vec!["Neg"] });
        primary.reported_device_type = Some(DeviceType::Cuda);
        primary.enable_candidate_recovery();
        primary.device = DeviceId::cpu();
        primary.host_model_paths = Some(ModelPathLog::default());
        primary.host_offers = Some(vec![]);
        primary.automatic_host_fallback = Some(fallback.clone());
        let result = crate::session_build::build_ordered_with_mode(
            graph,
            weights(),
            crate::ExecutionProviderOrder::new(Arc::new(primary)),
            false,
            true,
            Some(fallback.clone()),
            None,
            &OnnxLoadLimits::default(),
        );
        assert_eq!(forks.load(Ordering::Relaxed), 0);
        if unseen_source {
            let mut session = result.unwrap();
            assert!(session.single().is_some());
            assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        } else {
            let error = result
                .err()
                .expect("a viable mixed split must not silently become whole CPU");
            assert!(
                matches!(
                    error,
                    SessionError::HeterogeneousExecutionUnsupported { .. }
                ),
                "{error}"
            );
        }
    }
}

#[test]
fn ordered_host_cover_leaves_an_unclaimed_graph_to_the_terminal_fallback() {
    let decline = || {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.host_model_paths = Some(ModelPathLog::default());
        Arc::new(provider)
    };
    let first = decline();
    let second = decline();
    let forks = Arc::new(AtomicUsize::new(0));
    let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
    fallback.device = DeviceId::cpu();
    fallback.host_compiler_forks = Some(forks.clone());
    fallback.host_compiler_fork_failure =
        Some("the terminal fallback must not fork a region compiler");
    let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
    let mut session = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg", "Relu"]),
        weights(),
        crate::ExecutionProviderOrder::new(first.clone()).then(second.clone()),
        false,
        true,
        Some(fallback.clone()),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    for provider in [first, second] {
        assert_eq!(
            provider
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            1
        );
    }
    assert_eq!(forks.load(Ordering::Relaxed), 0);
    assert!(session.routing().is_none());
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn compile_only_host_recovers_custom_source_with_a_closed_offer() {
    let mut graph = build_chain(&["Relu"]);
    graph.set_opset_import("fixture.relu", 1);
    let id = graph.nodes().keys().next().unwrap();
    graph.node_mut(id).set_domain("fixture.relu");
    let claim = SourceRegionClaim {
        node_ids: vec![id],
        input_values: graph.inputs().to_vec(),
        output_values: graph.outputs().to_vec(),
        lowered_work: None,
    };
    for (terminal, heterogeneous, has_offer) in [
        (false, true, true),
        (false, true, false),
        (false, false, true),
        (true, true, true),
        (true, false, true),
        (true, true, false),
    ] {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        if terminal {
            provider.device = DeviceId::cpu();
        }
        provider.compiled_regions_only = true;
        provider.legacy_optimizer_decline = Some("fixture requires a compiled custom region");
        provider.compiled_host_source_domain = Some("fixture.relu");
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_search_events = Some(Mutex::default());
        provider.host_offers = Some(has_offer.then(|| claim.clone()).into_iter().collect());
        provider.return_host_artifact = true;
        let provider = Arc::new(provider);
        let owner: Arc<dyn ExecutionProvider> = provider.clone();
        let (order, fallback) = if terminal {
            let requested = || {
                let mut fixture = AcceleratorEp::new(Vec::new());
                fixture.compiled_regions_only = true;
                fixture.host_model_paths = Some(ModelPathLog::default());
                Arc::new(fixture)
            };
            (
                crate::ExecutionProviderOrder::new(requested()).then(requested()),
                Some(owner.clone()),
            )
        } else {
            (crate::ExecutionProviderOrder::new(owner.clone()), None)
        };
        let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            heterogeneous,
            fallback,
            None,
            &OnnxLoadLimits::default(),
        );
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
        assert_eq!(
            provider
                .host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .as_slice(),
            match (terminal, has_offer) {
                (false, true) => &["automatic fallback", "offers"][..],
                (false, false) => &["automatic fallback", "offers", "whole decline"][..],
                (true, true) => &["offers"][..],
                (true, false) => &["offers", "whole decline"][..],
            }
        );
        if has_offer {
            let mut session = result.unwrap();
            let plan = &session.routing().unwrap().program.plan;
            assert!(plan.is_compiled_host_cover());
            assert!(plan.transfers.is_empty());
            assert_eq!(
                plan.legalized_graph.as_deref().unwrap().node(id).domain(),
                "fixture.relu"
            );
            assert_eq!(plan.node_placement[&id], EpId(if terminal { 2 } else { 0 }));
            assert_eq!(
                provider.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&claim),
            );
            assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        } else {
            let Err(error) = result else {
                panic!("an unclaimed custom graph must not run");
            };
            assert!(
                error
                    .to_string()
                    .contains("fixture requires a compiled custom region"),
                "{error}"
            );
            assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
        }
    }
}
