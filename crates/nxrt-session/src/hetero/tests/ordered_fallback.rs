use super::*;

#[test]
fn ordered_host_covers_keep_live_calls_beside_independently_offered_custom_ops() {
    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let tail_input = graph.outputs()[0];
    let tail_output = graph.create_named_value("positive", DataType::Float32, static_shape([4]));
    let tail = graph.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(tail_input)],
        vec![tail_output],
    ));
    let domain = "fixture.neg";
    graph.set_opset_import(domain, 1);
    let output = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let mut neg = Node::new(NodeId(0), "Neg", vec![Some(tail_output)], vec![output]);
    neg.set_domain(domain);
    let neg = graph.insert_node(neg);
    graph.set_outputs(vec![output]);

    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = Arc::new(AtomicUsize::new(0));
    let head = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "OuterFusedAddRelu",
                requires_retained: false,
                compiled: compiles.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let mut custom = AcceleratorEp::new(vec![]);
    custom.device = DeviceId::cpu();
    custom.compiled_regions_only = true;
    custom.host_model_paths = Some(ModelPathLog::default());
    custom.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![neg],
        input_values: vec![tail_output],
        output_values: vec![output],
        lowered_work: None,
    }]);
    custom.compiled_host_source_domain = Some(domain);
    custom.return_host_artifact = true;
    let custom = Arc::new(custom);
    let installed = linked_compile_only_cpu(&weights, limits);
    let forks = Arc::new(AtomicUsize::new(0));
    let mut ordinary = AcceleratorEp::new(vec!["Relu"]);
    ordinary.device = DeviceId::cpu();
    ordinary.host_compiler_forks = Some(forks.clone());
    ordinary.legacy_optimizer_decline = Some("fixture supports only a source region");
    let build =
        |peer: Arc<dyn ExecutionProvider>, include_custom: bool, limits: &OnnxLoadLimits| {
            let order = crate::ExecutionProviderOrder::new(head.clone()).then(peer);
            crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                if include_custom {
                    order.then(custom.clone())
                } else {
                    order
                },
                false,
                true,
                None,
                None,
                limits,
            )
        };
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(8).unwrap(),
        ..limits
    };
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    let custom_queries = |provider: &AcceleratorEp| {
        provider
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .len()
    };
    let peers: [Arc<dyn ExecutionProvider>; 2] = [installed.clone(), Arc::new(ordinary)];
    for (index, peer) in peers.into_iter().enumerate() {
        let queries = custom_queries(&custom);
        assert!(matches!(
            build(peer.clone(), true, &limited),
            Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                maximum: 8,
                ..
            }))
        ));
        assert_eq!(compiles.load(Ordering::SeqCst), index);
        assert_eq!(forks.load(Ordering::SeqCst), 0);
        assert_eq!(custom_queries(&custom), queries);
        let legacy = ORDERED_REGION_DISCOVERY_CALLS.get();
        let mut session = build(peer, true, &limits).unwrap_or_else(|error| {
            panic!(
                "ordered Host source with compiler fork={}: {error}",
                index == 1
            )
        });
        let plan = &session.routing().unwrap().program.plan;
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(call, EpId(0)), (tail, EpId(1)), (neg, EpId(2))])
        );
        assert_eq!(plan.transfers.len(), 2);
        let source = plan.legalized_graph.as_deref().unwrap();
        assert_eq!(source.node(call).op_type, "OuterFusedAddRelu");
        assert_eq!(source.node(neg).domain(), domain);
        assert_eq!(source.opset_import(domain), Some(1));
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0., -1., -5., -80.]
        );
        assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), legacy);
    }
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 4);
    assert!(matches!(
        build(installed, false, &limits),
        Err(SessionError::UnsupportedOp { domain: missing_domain, op_type, .. })
            if missing_domain == domain && op_type == "Neg"
    ));
    assert_eq!(compiles.load(Ordering::SeqCst), 2);
    assert_eq!(forks.load(Ordering::SeqCst), 1);
    assert_eq!(custom.compiled_host_claims.lock().unwrap().len(), 2);
}

#[test]
fn ordered_compile_only_hosts_keep_live_functions_in_a_closed_split() {
    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let activated = graph.outputs()[0];
    let negative = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let neg = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(activated)],
        vec![negative],
    ));
    graph.set_outputs(vec![negative]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    let provider = |op, count: &Arc<AtomicUsize>| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: count.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let order = crate::ExecutionProviderOrder::new(provider("OuterFusedAddRelu", &compiles[0]))
        .then(provider("Neg", &compiles[1]));
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let mut session = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights.clone(),
        order.clone(),
        false,
        true,
        None,
        None,
        &limits,
    )
    .expect("ordered Host covers can contain privately expanded live functions");
    let plan = &session.routing().unwrap().program.plan;
    let [prefix, tail] = plan.partitions.as_slice() else {
        panic!("expected two disjoint closed Host regions");
    };
    assert_eq!((prefix.ep, prefix.nodes.as_slice()), (EpId(0), &[call][..]));
    assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(1), &[neg][..]));
    assert_eq!(
        op_count(
            plan.legalized_graph.as_deref().unwrap(),
            "OuterFusedAddRelu"
        ),
        1
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );
    let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    assert!(matches!(
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            false,
            None,
            None,
            &limits,
        ),
        Err(SessionError::OrderedProviderDeclined { .. })
    ));

    let mut device = AcceleratorEp::new(vec![]);
    device.device = DeviceId::new(DeviceType::Custom(42), 0);
    assert!(matches!(
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone().then(Arc::new(device)),
            false,
            true,
            None,
            None,
            &limits,
        ),
        Err(SessionError::OrderedProviderDeclined { .. })
    ));

    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(8).unwrap(),
        ..limits
    };
    assert!(matches!(
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order,
            false,
            true,
            None,
            None,
            &limited,
        ),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );

    let forks = Arc::new(AtomicUsize::new(0));
    let mut cpu = AcceleratorEp::new(vec!["Neg"]);
    cpu.device = DeviceId::cpu();
    cpu.host_compiler_forks = Some(forks.clone());
    cpu.legacy_optimizer_decline = Some("fixture supports only a source region");
    let fork_head_compiles = Arc::new(AtomicUsize::new(0));
    let order =
        crate::ExecutionProviderOrder::new(provider("OuterFusedAddRelu", &fork_head_compiles))
            .then(Arc::new(cpu));
    let build_ordered_fork = |limits, mix| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            mix,
            None,
            None,
            limits,
        )
    };
    assert!(build_ordered_fork(&limits, false).is_err());
    assert_eq!(forks.load(Ordering::SeqCst), 0);
    let legacy = ORDERED_REGION_DISCOVERY_CALLS.get();
    let mut forked = build_ordered_fork(&limits, true)
        .expect("the CPU fork can finish an audited live-function cover");
    let plan = &forked.routing().unwrap().program.plan;
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(call, EpId(0)), (neg, EpId(1))])
    );
    assert_eq!(
        op_count(
            plan.legalized_graph.as_deref().unwrap(),
            "OuterFusedAddRelu"
        ),
        1
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), legacy);
    assert_eq!(forks.load(Ordering::SeqCst), 1);
    assert_eq!(
        forked.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    assert_eq!(fork_head_compiles.load(Ordering::SeqCst), 1);
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    assert!(matches!(
        build_ordered_fork(&limited, true),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
    assert_eq!(forks.load(Ordering::SeqCst), 1);
    assert_eq!(fork_head_compiles.load(Ordering::SeqCst), 1);

    let no_cover_compiles = Arc::new(AtomicUsize::new(0));
    let no_cover_order = crate::ExecutionProviderOrder::new(provider("Abs", &no_cover_compiles))
        .then(provider("Abs", &no_cover_compiles));
    let no_cover = |source: &Graph, limits| {
        crate::session_build::build_ordered_with_mode(
            source.clone(),
            weights.clone(),
            no_cover_order.clone(),
            false,
            true,
            None,
            None,
            limits,
        )
    };
    let legacy = ORDERED_REGION_DISCOVERY_CALLS.get();
    let device_attempts = ORDERED_DEVICE_COVER_ATTEMPTS.get();
    assert!(matches!(
        no_cover(&graph, &limits),
        Err(SessionError::OrderedProviderDeclined { .. })
    ));
    assert_eq!(
        ORDERED_REGION_DISCOVERY_CALLS.get(),
        legacy,
        "the implicit CPU cannot win alone after the audited Host cover declines",
    );
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), device_attempts);
    assert!(matches!(
        no_cover(&graph, &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    let with_body_op = |change: fn(&mut Graph, NodeId)| {
        let mut source = graph.clone();
        let mut body = add_relu_body("InnerFusedAddRelu", None);
        let last = body.body.topological_order().unwrap()[1];
        change(&mut body.body, last);
        source.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "InnerFusedAddRelu", ""),
            body,
        );
        source
    };
    let malformed = with_body_op(|body, last| body.node_mut(last).set_op_type("Cast"));
    let error = no_cover(&malformed, &limits)
        .err()
        .expect("function legalization still validates inferred shapes");
    assert!(error.to_string().contains("Cast"), "{error}");
    assert!(!matches!(
        error,
        SessionError::OrderedProviderDeclined { .. }
    ));
    let compatibility = with_body_op(|body, last| {
        body.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        body.node_mut(last).set_domain(nxrt_ir::RUNTIME_DOMAIN);
    });
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let error = no_cover(&compatibility, &limits)
        .err()
        .expect("the implicit CPU still cannot take the whole graph");
    assert!(
        matches!(&error, SessionError::OrderedProviderDeclined { .. }),
        "{error}"
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before + 1);
    assert_eq!(no_cover_compiles.load(Ordering::SeqCst), 0);

    let with_fallback = |source: &Graph, cpu: Arc<dyn ExecutionProvider>, limits| {
        crate::session_build::build_ordered_with_mode(
            source.clone(),
            weights.clone(),
            no_cover_order.clone(),
            false,
            true,
            Some(cpu),
            None,
            limits,
        )
    };
    let compiling: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    for (fallback, expected_to_compile) in
        [(cpu_slot(2).provider, false), (compiling.clone(), true)]
    {
        assert!(matches!(
            with_fallback(&graph, fallback.clone(), &limited),
            Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                maximum: 8,
                ..
            }))
        ));
        let error = with_fallback(&malformed, fallback.clone(), &limits)
            .err()
            .expect("malformed legalization must fail before terminal preparation");
        assert!(error.to_string().contains("Cast"), "{error}");
        let before = ORDERED_REGION_DISCOVERY_CALLS.get();
        let device_attempts = ORDERED_DEVICE_COVER_ATTEMPTS.get();
        // Unlike the implicit CPU above, the caller explicitly authorized
        // this provider. It can compile a region or expand the portable call.
        let mut session = with_fallback(&graph, fallback.clone(), &limits).unwrap();
        if expected_to_compile {
            assert_host_owner(&session.routing().unwrap().program.plan, EpId(2));
        } else {
            assert!(Arc::ptr_eq(session.single().unwrap().provider(), &fallback));
            assert_eq!(op_count(session.graph(), "OuterFusedAddRelu"), 0);
        }
        assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0., -1., -5., -80.]
        );
        assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
        assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), device_attempts);
    }
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let mut session = with_fallback(&compatibility, compiling, &limits).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before + 1);
    assert_eq!(no_cover_compiles.load(Ordering::SeqCst), 0);

    let primary = provider("OuterFusedAddRelu", &compiles[0]);
    let fallback: Arc<dyn ExecutionProvider> = provider("Neg", &compiles[1]);
    let build = |primary, limits: &OnnxLoadLimits| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(primary),
            false,
            true,
            Some(fallback.clone()),
            None,
            limits,
        )
    };
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    assert!(build(primary.clone(), &limited).is_err());
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );
    let mut session = build(primary, &limits)
        .expect("the configured CPU can complete a cover with a privately lowered function");
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 2);
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let plan = &session.routing().unwrap().program.plan;
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(call, EpId(0)), (neg, EpId(1))])
    );
    assert_eq!(
        plan.legalized_graph.as_deref().unwrap().node(call).op_type,
        "OuterFusedAddRelu"
    );
    assert!(
        compiles
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 2)
    );
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );

    // Report a non-CPU Host provider without changing the backing device
    // expected by the linked CPU fixture's kernel.
    let mut accelerator = AcceleratorEp::new(vec!["OuterFusedAddRelu"]);
    accelerator.inner = Arc::try_unwrap(provider("OuterFusedAddRelu", &compiles[0]))
        .ok()
        .unwrap();
    accelerator.device = DeviceId::cpu();
    accelerator.reported_device_type = Some(DeviceType::Mlx);
    accelerator.compiled_regions_only = true;
    accelerator.return_host_artifact = true;
    accelerator.host_model_paths = Some(ModelPathLog::default());
    accelerator.legacy_optimizer_decline = Some("fixture needs a compiled function region");
    let accelerator = Arc::new(accelerator);
    // Enforce the accelerator's expansion limit before any compiler is
    // queried. A successful audit is shared with source discovery.
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let leaves = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        build(accelerator.clone(), &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            ..
        }))
    ));
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
    assert!(
        accelerator
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    let mut session = build(accelerator, &limits).unwrap();
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), leaves);
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 2);
    assert_eq!(
        session.routing().unwrap().program.plan.node_placement,
        HashMap::from([(call, EpId(0)), (neg, EpId(1))]),
    );
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
}

#[test]
fn ordered_compile_only_hosts_keep_the_configured_fallback_without_leaf_discovery() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (retain, compiling_fallback) in [(false, false), (false, true), (true, false)] {
        let compiled = Arc::new(AtomicUsize::new(0));
        let provider = |op, requires_retained| {
            Arc::new(
                CpuExecutionProvider::initialized_with_resources(Default::default())
                    .unwrap()
                    .with_host_region_compiler(Arc::new(SubsetCompiler {
                        native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                        op,
                        requires_retained,
                        compiled: compiled.clone(),
                        fail_compile: Arc::new(Default::default()),
                        work_requests: None,
                    })),
            )
        };
        let order = crate::ExecutionProviderOrder::new(provider("Neg", !retain))
            .then(provider("Abs", true));
        let fallback: Arc<dyn ExecutionProvider> = if compiling_fallback {
            linked_compile_only_cpu(&weights, limits)
        } else {
            cpu_slot(2).provider
        };
        let before = ORDERED_REGION_DISCOVERY_CALLS.get();
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order,
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
        .unwrap();
        assert_eq!(
            ORDERED_REGION_DISCOVERY_CALLS.get(),
            before,
            "a fallback-only standalone assignment cannot produce a split"
        );
        assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        assert_eq!(compiled.load(Ordering::SeqCst), usize::from(retain));
        if retain {
            let plan = &session.routing().unwrap().program.plan;
            assert_eq!(
                plan.partitions
                    .iter()
                    .map(|region| region.ep)
                    .collect::<Vec<_>>(),
                [EpId(0), EpId(2)]
            );
            assert!(plan.is_compiled_host_cover());
        } else if compiling_fallback {
            assert_host_owner(&session.routing().unwrap().program.plan, EpId(2));
        } else {
            assert!(session.single().is_some());
        }
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_compile_only_hosts_send_custom_source_to_the_terminal_fallback() {
    let (graph, _) = custom_inverse_negation_graph();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiled = Arc::new(AtomicUsize::new(0));
    let make_host = || {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op: "Neg",
                    requires_retained: true,
                    compiled: compiled.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let order = crate::ExecutionProviderOrder::new(make_host()).then(make_host());
    let build = |fallback, limits| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.clone(),
            false,
            true,
            Some(fallback),
            None,
            limits,
        )
    };
    let x = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
    let before = ORDERED_REGION_DISCOVERY_CALLS.get();
    let compiling_fallback: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    for fallback in [cpu_slot(2).provider, compiling_fallback] {
        let mut session = build(fallback.clone(), &limits).unwrap();
        if fallback.independent_regions().is_none() {
            assert_host_owner(&session.routing().unwrap().program.plan, EpId(2));
        } else {
            assert!(session.single().is_some());
        }
        assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [-0.5, 0., 0., -0.25]
        );
        assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    }
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..limits
    };
    assert!(matches!(
        build(cpu_slot(2).provider, &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            ..
        }))
    ));
    assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
    assert_eq!(compiled.load(Ordering::SeqCst), 0);

    let mut symbolic = graph.clone();
    let rows = symbolic.intern_symbol("unused_rows");
    let unused = symbolic.create_named_value("unused", DataType::Float32, vec![rows.into()]);
    symbolic.add_input(unused);
    assert!(standalone_shape_refusal(&symbolic).unwrap().is_some());
    let attempts = ORDERED_DEVICE_COVER_ATTEMPTS.get();
    for graph in [graph, symbolic] {
        let Err(error) = crate::session_build::build_ordered_with_mode(
            graph,
            weights.clone(),
            order.clone(),
            false,
            true,
            None,
            None,
            &limits,
        ) else {
            panic!("an implicit CPU is not an authorized whole fallback");
        };
        assert!(
            matches!(&error, SessionError::OrderedProviderDeclined { reason }
            if reason.contains("cpu_ep") && reason.contains("is not covered")),
            "{error}"
        );
        assert_eq!(
            ORDERED_REGION_DISCOVERY_CALLS.get(),
            before,
            "the implicit CPU cannot form a split after all compile-only Host offers decline",
        );
    }
    assert_eq!(ORDERED_DEVICE_COVER_ATTEMPTS.get(), attempts);
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
}

#[test]
fn ordered_terminal_fallback_prepares_an_operator_without_a_raw_source_offer() {
    let mut graph = build_chain(&["Relu"]);
    graph.set_opset_import("fixture.relu", 1);
    let id = graph.nodes().keys().next().unwrap();
    graph.node_mut(id).set_domain("fixture.relu");
    let forks = Arc::new(AtomicUsize::new(0));
    let root_probes = Arc::new(AtomicUsize::new(0));
    let mut fallback = AcceleratorEp::new(vec!["Relu"]);
    fallback.device = DeviceId::cpu();
    fallback.legacy_default_domain = Some("fixture.relu");
    fallback.host_root_probes = Some(root_probes.clone());
    fallback.host_compiler_forks = Some(forks.clone());
    fallback.host_compiler_fork_failure =
        Some("the terminal fallback must not fork a region compiler");
    let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
    let build = |hetero_enabled, cuda_primary, fallback| {
        let mut primary = AcceleratorEp::new(vec![]);
        if cuda_primary {
            primary.device = DeviceId::cpu();
            primary.reported_device_type = Some(DeviceType::Cuda);
            primary.enable_candidate_recovery();
            primary.legacy_optimizer_decline = Some("CUDA cannot prepare the whole source");
        }
        let ordered = crate::ExecutionProviderOrder::new(Arc::new(primary))
            .then(Arc::new(AcceleratorEp::new(vec![])));
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            ordered,
            false,
            hetero_enabled,
            fallback,
            None,
            &OnnxLoadLimits::default(),
        )
    };
    for (hetero_enabled, cuda_primary) in [(false, false), (true, false), (true, true)] {
        let mut session = build(hetero_enabled, cuda_primary, Some(fallback.clone())).unwrap();
        assert!(session.single().is_some());
        assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        assert_eq!(forks.load(Ordering::Relaxed), 0);
        let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
    let error = build(true, false, None)
        .err()
        .expect("no terminal fallback was configured");
    assert!(
        matches!(error, SessionError::UnsupportedOp { .. }),
        "{error}"
    );

    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph.clone(),
        weights(),
        Path::new("."),
        crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
            .then(Arc::new(AcceleratorEp::new(vec![]))),
        Some(fallback.clone()),
    )
    .unwrap();
    assert_eq!(root_probes.load(Ordering::Relaxed), 1);
    assert!(!session.exec.adopted_native_host_program());
    assert!(Arc::ptr_eq(session.exec.allocation_provider(), &fallback));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 2., 0., 4.]
    );
}

#[test]
fn ordered_terminal_fallback_does_not_mask_a_selected_region_with_a_missing_handler() {
    let mut first = AcceleratorEp::new(vec!["Neg"]);
    first.missing_leaf_handler = true;
    let other = AcceleratorEp::new(vec!["Relu"]);
    let ordered = crate::ExecutionProviderOrder::new(Arc::new(first)).then(Arc::new(other));
    let error = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg", "Relu"]),
        weights(),
        ordered,
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an accepted mixed assignment must not retry with the terminal CPU");
    assert!(
        matches!(&error, SessionError::KernelCreationFailed(failure)
        if failure.op_type == "Neg" && failure.provider == "accel_ep"
            && matches!(failure.source, nxrt_ep_api::EpError::NoEpForOp { .. })),
        "{error}"
    );
}

#[test]
fn automatic_host_placement_reuses_the_configured_compiling_cpu() {
    let mut graph = build_chain(&["Neg"]);
    let neg = graph.topological_order().unwrap()[0];
    let negated = graph.outputs()[0];
    let offset = graph.create_named_value("offset", DataType::Float32, static_shape([4]));
    graph.set_initializer(offset, inline_f32(&[4], &[10., 20., 30., 40.]));
    let y = graph.create_named_value("out", DataType::Float32, static_shape([4]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(negated), Some(offset)],
        vec![y],
    ));
    graph.set_outputs(vec![y]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let other_cpu: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    assert!(cpu.host_region_compiler().is_some());

    for (enabled, configured, expect_cover) in [
        (true, Some(cpu.clone()), true),
        (true, None, true),
        (true, Some(other_cpu), false),
        (false, Some(cpu.clone()), false),
    ] {
        let mut primary = AcceleratorEp::new(vec![]);
        let queries = ModelPathLog::default();
        primary.host_model_paths = Some(queries.clone());
        primary.host_offers = Some(vec![SourceRegionClaim {
            node_ids: vec![neg],
            input_values: graph.node(neg).input_values().collect(),
            output_values: vec![negated],
            lowered_work: None,
        }]);
        primary.return_host_artifact = true;
        primary.automatic_host_fallback = Some(cpu.clone());
        let primary = Arc::new(primary);
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(primary.clone()),
            false,
            enabled,
            configured,
            None,
            &limits,
        );
        if !expect_cover {
            assert!(matches!(result, Err(SessionError::UnsupportedOp { .. })));
            assert!(primary.compiled_host_claims.lock().unwrap().is_empty());
            if enabled {
                assert!(
                    queries.lock().unwrap().is_empty(),
                    "a different CPU is not authorized"
                );
            }
            continue;
        }

        let mut plan = result.unwrap();
        assert!(Arc::ptr_eq(plan.allocation_provider(), &cpu));
        let plan_view = &plan.routing().unwrap().program.plan;
        assert!(plan_view.is_compiled_host_cover());
        assert_eq!(plan_view.partitions.len(), 2);
        assert_eq!(plan_view.partitions[0].nodes, [neg]);
        let cpu_region = &plan_view.partitions[1];
        assert_eq!(cpu_region.ep, EpId(1));
        assert_eq!(cpu_region.nodes, [add]);
        let source = plan_view.legalized_graph.as_deref().unwrap();
        assert!(
            cpu_region
                .selected_source_offer(source, &cpu)
                .unwrap()
                .is_some(),
            "compile with the exact installed CPU compiler, not a fork"
        );
        assert!(cpu_region.inputs.contains(&offset));
        assert_eq!(plan_view.transfers.len(), 1);
        assert_eq!(
            queries.lock().unwrap().len(),
            2,
            "one discovery and one compile"
        );
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            plan.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [11., 18., 33., 36.]
        );
    }
}

#[test]
fn automatic_host_placement_does_not_discover_a_self_fallback() {
    let queries = ModelPathLog::default();
    let provider = Arc::new_cyclic(|this| {
        let mut provider = AcceleratorEp::new(vec!["Neg"]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(queries.clone());
        provider.automatic_self_fallback = Some(this.clone());
        provider
    });
    let mut session = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg"]),
        weights(),
        crate::ExecutionProviderOrder::new(provider.clone()),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(session.single().is_some());
    assert!(queries.lock().unwrap().is_empty());
    assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [1., -2., 3., -4.]
    );
}

#[test]
fn installed_cpu_compiler_decline_keeps_the_selected_primary_region() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (opt_in, partial) in [(false, false), (true, false), (false, true), (true, true)] {
        let graph = if partial {
            build_chain(&["Neg", "Relu", "RandomUniformLike"])
        } else {
            build_chain(&["Neg", "RandomUniformLike"])
        };
        let ids = graph.topological_order().unwrap();
        let offers = if partial {
            let node = graph.node(ids[1]);
            vec![SourceRegionClaim {
                node_ids: vec![node.id()],
                input_values: node.input_values().collect(),
                output_values: node.output_values().collect(),
                lowered_work: None,
            }]
        } else {
            Vec::new()
        };
        let mut fallback = AcceleratorEp::new(vec!["Relu", "RandomUniformLike"]);
        fallback.device = DeviceId::cpu();
        let fallback_queries = ModelPathLog::default();
        fallback.host_model_paths = Some(fallback_queries.clone());
        fallback.host_offers = Some(offers);
        fallback.must_not_probe = vec!["Neg"];
        let fallback = Arc::new(fallback);

        let mut primary = AcceleratorEp::new(vec!["Neg"]);
        let primary_queries = ModelPathLog::default();
        primary.host_model_paths = Some(primary_queries.clone());
        primary.return_host_artifact = true;
        if opt_in {
            primary.automatic_host_fallback = Some(fallback.clone());
        }
        let primary = Arc::new(primary);
        let probes = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(primary.clone()),
            false,
            true,
            Some(fallback.clone()),
            None,
            &limits,
        )
        .unwrap_or_else(|error| panic!("compiler opt-in={opt_in}: {error}"));
        let plan = &session.routing().unwrap().program.plan;
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get() - probes, 1);
        assert_eq!(plan.partitions.len(), 2);
        assert_eq!(plan.partitions[0].nodes, ids[..1]);
        assert_eq!(plan.partitions[1].nodes, ids[1..]);
        assert!(matches!(
            plan.partitions[0].execution,
            PartitionExecution::CompiledHost(_)
        ));
        assert_eq!(plan.partitions[1].execution, PartitionExecution::Extracted);
        assert_eq!(primary_queries.lock().unwrap().len(), 2);
        assert_eq!(fallback_queries.lock().unwrap().len(), 1);
        assert_eq!(primary.compiled_host_claims.lock().unwrap().len(), 1);
        assert!(fallback.compiled_host_claims.lock().unwrap().is_empty());
        let owner: Arc<dyn ExecutionProvider> = fallback;
        assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
        let outputs = session.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].shape, [4]);
        assert!(
            outputs[0]
                .to_vec_f32()
                .iter()
                .all(|sample| (0.0..1.0).contains(sample))
        );
    }
}

#[test]
fn automatic_host_discovery_preserves_the_primary_when_a_cpu_fork_declines() {
    let graph = build_chain(&["Neg", "RandomUniformLike"]);
    let forks = Arc::new(AtomicUsize::new(0));
    let mut fallback = AcceleratorEp::new(vec![]);
    fallback.device = DeviceId::cpu();
    fallback.host_compiler_forks = Some(forks.clone());
    let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    let queries = ModelPathLog::default();
    primary.host_model_paths = Some(queries.clone());
    primary.return_host_artifact = true;
    primary.automatic_host_fallback = Some(fallback.clone());
    let mut session = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        crate::ExecutionProviderOrder::new(Arc::new(primary)),
        false,
        true,
        Some(fallback.clone()),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(forks.load(Ordering::Relaxed), 1);
    assert_eq!(
        queries.lock().unwrap().len(),
        2,
        "one query and one compile"
    );
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let routing = session
        .routing()
        .expect("the original CPU can complete the Host cover");
    assert!(matches!(
        routing.program.plan.partitions[0].execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert!(matches!(
        routing.program.plan.partitions[1].execution,
        PartitionExecution::Extracted
    ));
    assert!(Arc::ptr_eq(&routing.program.providers[&EpId(1)], &fallback));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let outputs = session.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].shape, [4]);
    assert!(
        outputs[0]
            .to_vec_f32()
            .iter()
            .all(|sample| (0.0..1.0).contains(sample))
    );
}

#[test]
fn host_cover_checks_graph_claims_on_its_selected_legacy_members() {
    let graph = build_chain(&["Neg", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let relu = graph.value(graph.outputs()[0]).producer().unwrap();
    for (legacy_claim, host_claim, mixed) in [
        (Some("Neg"), None, true),
        (Some("Relu"), None, false),
        (None, Some("Relu"), true),
    ] {
        let mut legacy = AcceleratorEp::new(vec!["Relu"]);
        legacy.device = DeviceId::cpu();
        legacy.graph_claims.extend(legacy_claim);
        let legacy = Arc::new(legacy);
        let mut host = AcceleratorEp::new(vec!["Neg"]);
        host.claim_only.push("Relu");
        host.graph_claims.extend(host_claim);
        host.host_model_paths = Some(Arc::new(Mutex::new(Vec::new())));
        host.return_host_artifact = true;
        host.automatic_host_fallback = Some(legacy.clone());
        let host = Arc::new(host);
        let slots = [
            ProviderPlacement {
                ep: EpId(0),
                provider: host.clone(),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: legacy.clone(),
            },
        ];
        let offers = SourceRegionClaim::query(host.as_ref(), &graph, &resolver, None).unwrap();
        let [offer] = offers.as_slice() else {
            panic!("expected exactly one compiled Neg offer");
        };
        let explicit = plan_with_selected_host_regions(
            &graph,
            &slots,
            vec![(EpId(0), offer.clone())],
            &weights,
            None,
            &limits,
        );
        if mixed {
            let plan = explicit.unwrap();
            assert!(matches!(
                plan.partitions[1].execution,
                PartitionExecution::Extracted
            ));
        } else {
            assert!(matches!(
                explicit,
                Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                    if placement_summary.contains(&format!("graph-backed claim for selected source node #{} (Relu)", relu.0))
            ));
        }

        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(host.clone()),
            false,
            true,
            Some(legacy),
            None,
            &limits,
        )
        .unwrap();
        assert_eq!(
            session.heterogeneous_placement_report().is_some(),
            mixed,
            "legacy_claim={legacy_claim:?}, host_claim={host_claim:?}"
        );
        assert_eq!(
            host.compiled_host_claims.lock().unwrap().len(),
            usize::from(mixed)
        );
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn compiled_host_boundary_failure_does_not_retry_placement() {
    let graph = build_chain(&["Neg", "Relu"]);
    for ordered in [true, false] {
        let fallback = cpu_slot(2).provider;
        let mut invalid_host = AcceleratorEp::device_sized(vec!["Relu"]);
        invalid_host.allowed = vec!["Relu"];
        invalid_host.host_model_paths = Some(Arc::new(Mutex::new(Vec::new())));
        invalid_host.automatic_host_fallback = Some(Arc::clone(&fallback));
        let invalid_host = Arc::new(invalid_host);
        let order = if ordered {
            crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Neg"]).provider)
                .then(invalid_host.clone())
        } else {
            crate::ExecutionProviderOrder::new(invalid_host.clone())
        };
        let error = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            Some(fallback),
            None,
            &OnnxLoadLimits::default(),
        )
        .err()
        .expect("an accepted Host artifact with an incompatible boundary must fail");
        assert!(
            matches!(
                error,
                SessionError::HeterogeneousExecutionUnsupported { .. }
            ) && error.to_string().contains("DeviceWorkspace"),
            "ordered={ordered}: {error}"
        );
        assert_eq!(invalid_host.compiled_host_claims.lock().unwrap().len(), 1);
    }
}

#[test]
fn interleaved_extracted_boundaries_commit_in_source_order_or_stop_before_host_compile() {
    let graph = Arc::new(build_chain(&["Relu", "Neg", "Tanh"]));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (decline, rollback_failure) in [(false, false), (true, false), (true, true)] {
        let mut host = AcceleratorEp::new(vec!["Neg"]);
        host.host_model_paths = Some(ModelPathLog::default());
        host.return_host_artifact = true;
        let host = Arc::new(host);
        let mut leaf = AcceleratorEp::new(vec!["Relu", "Tanh"]);
        if decline {
            leaf.device_sized.push("Tanh");
        }
        let audit = Arc::new(RegionAudit::default());
        leaf.audit = Some(audit.clone());
        leaf.host_rollback_failure = rollback_failure;
        let mut providers = [
            ProviderPlacement {
                ep: EpId(0),
                provider: host.clone(),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: Arc::new(leaf),
            },
        ];
        let plan = OrderedHostSource::new(&graph, &weights, &limits, None)
            .plan(&mut providers, Default::default(), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            plan.partitions
                .iter()
                .map(Partition::is_extracted)
                .collect::<Vec<_>>(),
            [true, false, true]
        );
        let result = RegionPlanBuilder {
            weights: &weights,
            providers: &providers,
            memory_owner: &providers[0].provider,
            execution_resources: None,
            log_growing_symbols: false,
            preparation: crate::PreparationOptions::Fixed,
            limits: &limits,
            shared_weights: None,
        }
        .try_candidate(plan, &graph, None);
        let compiled = audit.compiled.lock().unwrap().clone();
        assert_eq!(compiled.len(), 2);
        assert_eq!(
            host.compiled_host_claims.lock().unwrap().len(),
            usize::from(!decline)
        );
        if rollback_failure {
            let error = result.err().expect("failed rollback must stop placement");
            assert!(
                matches!(
                    error,
                    SessionError::ExecutionProviderArtifactRollbackFailed { .. }
                ),
                "{error}"
            );
            assert!(error.to_string().contains("DeviceWorkspace"), "{error}");
            continue;
        }
        if decline {
            assert!(result.unwrap().is_none());
        } else {
            let mut plan = result.unwrap().unwrap();
            let ids = plan
                .native_regions()
                .map(Executor::instance_id)
                .collect::<Vec<_>>();
            assert_eq!([ids[0], ids[2]], [compiled[0].0, compiled[1].0]);
            let x = Tensor::from_f32(&[4], &[-2., -1., 1., 2.]).unwrap();
            let inputs = [("x", &x)];
            assert_eq!(
                plan.run(&inputs).unwrap()[0].as_bytes(),
                reference(&graph, &inputs)[0].as_bytes()
            );
        }
        assert_eq!(audit.drained.lock().unwrap().len(), 2);
    }
}

#[test]
fn extracted_boundary_decline_precedes_compiled_host_work() {
    let graph = build_chain(&["Neg", "Relu"]);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for ordered in [true, false] {
        let mut host = AcceleratorEp::new(vec!["Neg"]);
        host.host_model_paths = Some(Arc::new(Mutex::new(Vec::new())));
        let mut legacy = AcceleratorEp::device_sized(vec!["Relu"]);
        let audit = Arc::new(RegionAudit::default());
        legacy.audit = Some(audit.clone());
        let (fallback, second): (Arc<dyn ExecutionProvider>, _) = if ordered {
            (cpu_slot(2).provider, Some(Arc::new(legacy)))
        } else {
            legacy.device = DeviceId::cpu();
            let legacy = Arc::new(legacy);
            host.automatic_host_fallback = Some(legacy.clone());
            // Whole-provider execution can run Relu even though the Host
            // compiler offers only Neg.
            host.claim_only.push("Relu");
            (legacy, None)
        };
        let host = Arc::new(host);
        let mut order = crate::ExecutionProviderOrder::new(host.clone());
        if let Some(second) = second {
            order = order.then(second);
        }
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
        assert!(session.heterogeneous_placement_report().is_none());
        assert!(!audit.compiled.lock().unwrap().is_empty());
        assert!(host.compiled_host_claims.lock().unwrap().is_empty());
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_executor_splits_across_explicit_providers_and_cpu_only_when_enabled() {
    use crate::ExecutionProviderOrder;

    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let waits = Arc::new(AtomicUsize::new(0));
    let order = || {
        ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
            .then(async_accel_slot(1, vec!["Relu", "Abs"], Arc::clone(&waits)).provider)
    };
    let tensor = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    let mut mixed = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let report = mixed.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on accel_ep"));
    assert!(report.contains("1 node(s) on async_accel_ep"));
    assert!(report.contains("1 node(s) on cpu_ep"));
    assert!(report.contains("2 cross-provider transfer(s)"));
    let Some(execution) = mixed.routing() else {
        panic!("ordered providers and CPU fallback should form a mixed plan");
    };
    let [first, second, fallback] = execution.program.plan.partitions.as_slice() else {
        panic!("expected two legacy regions and one compiled CPU fallback region");
    };
    assert!(matches!(first.execution, PartitionExecution::Extracted));
    assert!(matches!(second.execution, PartitionExecution::Extracted));
    assert_eq!(fallback.ep, EpId(2));
    assert!(matches!(
        fallback.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(
        mixed.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
    assert_eq!(waits.load(Ordering::Relaxed), 1);

    let mut legacy_fallback = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        Some(Arc::new(CpuExecutionProvider::new().unwrap())),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let Some(execution) = legacy_fallback.routing() else {
        panic!("a fallback without a compiled context should retain ordinary mixed placement");
    };
    let fallback = execution
        .program
        .plan
        .partitions
        .iter()
        .find(|part| part.ep == EpId(2))
        .expect("an ordinary CPU fallback region");
    assert!(matches!(fallback.execution, PartitionExecution::Extracted));
    assert_byte_identical(&legacy_fallback.run(&inputs).unwrap(), &expected);

    let mut single = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        false,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(single.heterogeneous_placement_report().is_none());
    assert_eq!(single.device_id(), DeviceId::cpu());
    assert_eq!(
        single.run(&inputs).unwrap()[0].as_bytes(),
        expected[0].as_bytes()
    );
}
