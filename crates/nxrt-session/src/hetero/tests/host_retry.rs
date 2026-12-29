use super::*;

#[test]
fn sole_compile_only_accelerator_skips_implicit_cpu_leaf_discovery() {
    let graph = build_chain(&["Neg", "Relu"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
    provider.compiled_regions_only = true;
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.legacy_optimizer_decline = Some("fixture needs closed Host offers");
    provider.return_host_artifact = true;
    provider.host_offers = Some(
        view.nodes()
            .map(|index| SourceRegionClaim::from_membership(&view, &[index], |node| node == index))
            .collect(),
    );
    let provider = Arc::new(provider);
    let build = |limits| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(provider.clone()),
            false,
            true,
            None,
            None,
            limits,
        )
    };
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let fallback_builds = crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get();
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..Default::default()
    };
    assert!(matches!(
        build(&limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            ..
        }))
    ));
    assert_eq!(
        crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get(),
        fallback_builds
    );
    assert!(
        provider
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    let mut session = build(&OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        crate::session_build::IMPLICIT_CPU_FALLBACK_BUILDS.get(),
        fallback_builds
    );
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    assert_eq!(provider.compiled_host_claims.lock().unwrap().len(), 2);
    let plan = &session.routing().unwrap().program.plan;
    assert!(plan.is_compiled_host_cover());
    assert!(plan.transfers.is_empty());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn sole_compile_only_host_admits_complete_flat_source_before_preparation() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offers: Vec<_> = view
        .nodes()
        .map(|index| SourceRegionClaim::from_membership(&view, &[index], |node| node == index))
        .collect();
    for (heterogeneous, complete, automatic, exclusive) in [
        (false, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
        (true, false, false, false),
        (true, true, false, false),
        (true, false, true, false),
        (false, true, true, true),
        (true, true, true, true),
        (true, false, false, true),
    ] {
        let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
        provider.device = DeviceId::cpu();
        provider.compiled_regions_only = true;
        provider.exclusive_host = exclusive;
        provider.host_search_events = exclusive.then(Mutex::default);
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.legacy_optimizer_decline = Some("fixture declines ordinary whole preparation");
        provider.return_host_artifact = true;
        provider.automatic_host_fallback = automatic.then(|| cpu_slot(1).provider);
        provider.host_offers =
            Some(offers[..if complete { 2 } else { usize::from(!automatic) }].to_vec());
        let provider = Arc::new(provider);
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(provider.clone()),
            false,
            heterogeneous,
            None,
            None,
            &OnnxLoadLimits::default(),
        );
        assert_eq!(
            provider.compiled_host_claims.lock().unwrap().len(),
            if complete { 2 } else { 0 },
        );
        if let Some(events) = &provider.host_search_events {
            assert_eq!(
                events.lock().unwrap().as_slice(),
                if complete {
                    &["offers"][..]
                } else {
                    &["offers", "whole decline"][..]
                }
            );
        }
        assert_eq!(
            provider
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            if complete { 3 } else { 1 },
            "exactly one Host discovery before ordinary preparation",
        );
        if complete {
            let mut session = result.unwrap();
            let plan = &session.routing().unwrap().program.plan;
            assert_eq!(
                plan.node_placement,
                HashMap::from([(nodes[0], EpId(0)), (nodes[1], EpId(0))])
            );
            assert!(plan.transfers.is_empty());
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [1., 0., 3., 0.]
            );
        } else {
            let Err(error) = result else {
                panic!("a partial Host cover must not compile");
            };
            assert!(
                error
                    .to_string()
                    .contains("fixture declines ordinary whole preparation")
            );
        }
    }
}

#[test]
pub(super) fn homogeneous_host_retry_can_complete_a_cover_with_a_live_function() {
    use std::sync::atomic::AtomicBool;

    const PRIVATE_NEG: &str = "fixture.neg";

    struct OverlappingOffers {
        native: nxrt_executor::NativeGraphCompiler,
        discovered: Arc<AtomicUsize>,
        compiled: Arc<AtomicUsize>,
        whole_prepares: Arc<AtomicBool>,
        fail_compile: Arc<AtomicBool>,
        partial_only: bool,
    }

    impl nxrt_ep_api::GraphKernelCompiler for OverlappingOffers {
        fn claim_graph(&self, _: &Graph, _: &dyn ExecutionProvider) -> EpResult<Vec<NodeId>> {
            Ok(Vec::new())
        }

        fn claim_host_regions(
            &self,
            graph: &Graph,
            _: &dyn ExecutionProvider,
            retained: &[&[NodeId]],
            _: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if matches!(scope, nxrt_ep_api::GraphKernelScope::Unscoped) {
                self.discovered.fetch_add(1, Ordering::SeqCst);
            }
            if !retained.is_empty() || !nxrt_executor::contains_model_function_calls(graph) {
                return Ok(Vec::new());
            }
            let cache = GraphViewCache::build(graph).unwrap();
            let view = nxrt_ir::GraphView::new(graph, &cache);
            let nodes: Vec<_> = view.nodes().collect();
            assert_eq!(nodes.len(), 3);
            let mut candidates = [&nodes[..2], &nodes[..1], &nodes[1..]];
            if self.whole_prepares.load(Ordering::SeqCst) {
                candidates.swap(0, 1);
            }
            let candidates = if self.partial_only {
                &candidates[..1]
            } else {
                &candidates[..]
            };
            Ok(candidates
                .iter()
                .map(|members| {
                    SourceRegionClaim::from_membership(&view, members, |node| {
                        members.contains(&node)
                    })
                })
                .collect())
        }

        fn compile_host_region(
            &self,
            request: nxrt_ep_api::TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            self.compiled.fetch_add(1, Ordering::SeqCst);
            if self.fail_compile.load(Ordering::SeqCst) {
                return Err(nxrt_ep_api::EpError::KernelFailed(
                    "fixture failed compiling its accepted Host offer".into(),
                ));
            }
            if let Some(&neg) = request.nodes.iter().find(|&&id| {
                request.graph.node(id).domain() == PRIVATE_NEG
                    && request.graph.node(id).op_type == "Neg"
            }) {
                assert_eq!(request.graph.opset_import(PRIVATE_NEG), Some(1));
                let mut graph = request.graph.clone();
                graph.node_mut(neg).set_domain("");
                return self.native.compile_host_region(
                    nxrt_ep_api::TensorBodyRequest {
                        graph: &graph,
                        ..request
                    },
                    leaf,
                    context,
                );
            }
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

    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let activated = graph.outputs()[0];
    let negative = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let magnitude = graph.create_named_value("magnitude", DataType::Float32, static_shape([4]));
    let neg = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(activated)],
        vec![negative],
    ));
    let abs = graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(negative)],
        vec![magnitude],
    ));
    graph.set_outputs(vec![magnitude]);
    let mut custom = graph.clone();
    custom.set_opset_import(PRIVATE_NEG, 1);
    custom.node_mut(neg).set_domain(PRIVATE_NEG);
    custom.set_outputs(vec![magnitude, negative]);
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let discovered = Arc::new(AtomicUsize::new(0));
    let compiled = Arc::new(AtomicUsize::new(0));
    let whole_prepares = Arc::new(AtomicBool::new(false));
    let fail_compile = Arc::new(AtomicBool::new(false));
    let make_provider = |partial_only, discovered, compiled| {
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(OverlappingOffers {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                discovered,
                compiled,
                whole_prepares: whole_prepares.clone(),
                fail_compile: fail_compile.clone(),
                partial_only,
            }))
    };
    let declined_discovery = Arc::new(AtomicUsize::new(0));
    let declined_compile = Arc::new(AtomicUsize::new(0));
    let first = Arc::new(make_provider(
        true,
        declined_discovery.clone(),
        declined_compile.clone(),
    ));
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(make_provider(false, discovered.clone(), compiled.clone()));
    let build = |source: &Graph, ordered, hetero, limits| {
        let order = if ordered {
            crate::ExecutionProviderOrder::new(first.clone()).then(cpu.clone())
        } else {
            crate::ExecutionProviderOrder::new(cpu.clone())
        };
        crate::session_build::build_ordered_with_mode(
            source.clone(),
            weights.clone(),
            order.clone(),
            false,
            hetero,
            None,
            None,
            limits,
        )
    };
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(8).unwrap(),
        ..limits
    };
    let x = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    for (source, ordered, hetero) in [
        (&graph, false, true),
        (&graph, false, false),
        (&graph, true, false),
        (&custom, false, true),
        (&custom, false, false),
        (&custom, true, false),
    ] {
        let before_audits = PORTABLE_HOST_SOURCE_AUDITS.get();
        let before_declined_discovery = declined_discovery.load(Ordering::SeqCst);
        let before_discovery = discovered.load(Ordering::SeqCst);
        let before = compiled.load(Ordering::SeqCst);
        let mut session = build(source, ordered, hetero, &limits)
            .expect("homogeneous placement may select multiple closed regions");
        let plan = &session.routing().unwrap().program.plan;
        let [prefix, tail] = plan.partitions.as_slice() else {
            panic!("expected the schedulable same-provider cover");
        };
        let owner = EpId(u32::from(ordered));
        assert_eq!((prefix.ep, prefix.nodes.as_slice()), (owner, &[call][..]));
        assert_eq!((tail.ep, tail.nodes.as_slice()), (owner, &[neg, abs][..]));
        assert!(plan.transfers.is_empty());
        let offered = plan.legalized_graph.as_deref().unwrap();
        assert_eq!(offered.node(neg).domain(), source.node(neg).domain());
        assert_eq!(
            offered.opset_import(PRIVATE_NEG),
            source.opset_import(PRIVATE_NEG)
        );
        assert!(Arc::ptr_eq(session.allocation_provider(), &cpu));
        assert_eq!(discovered.load(Ordering::SeqCst), before_discovery + 1);
        assert_eq!(
            declined_discovery.load(Ordering::SeqCst),
            before_declined_discovery + usize::from(ordered)
        );
        assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), before_audits + 1);
        assert_eq!(compiled.load(Ordering::SeqCst), before + 2);
        let output = session.run(&[("x", &x)]).unwrap();
        assert_eq!(output[0].to_vec_f32(), [0., 1., 5., 80.]);
        if source.opset_import(PRIVATE_NEG).is_some() {
            assert_eq!(output[1].to_vec_f32(), [-0., -1., -5., -80.]);
        }
        let decline = build(source, ordered, hetero, &limited);
        if ordered {
            assert!(matches!(
                decline,
                Err(SessionError::OrderedProviderDeclined { .. })
            ));
        } else {
            assert!(matches!(
                decline,
                Err(SessionError::Optimize(
                    nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { .. }
                ))
            ));
        }
        assert_eq!(discovered.load(Ordering::SeqCst), before_discovery + 1);
        assert_eq!(
            declined_discovery.load(Ordering::SeqCst),
            before_declined_discovery + usize::from(ordered)
        );
        assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), before_audits + 2);
        assert_eq!(compiled.load(Ordering::SeqCst), before + 2);
    }
    let mut excluded = AcceleratorEp::new(vec![]);
    excluded.device = DeviceId::cpu();
    let excluded_queries = ModelPathLog::default();
    excluded.host_model_paths = Some(excluded_queries.clone());
    let excluded = Arc::new(excluded);
    let allocation_owner = cpu.clone();
    {
        let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
        let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = crate::InferenceSession::builder()
            .model_graph(custom.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(excluded.clone()).then(cpu.clone()),
            )
            .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
            .build()
            .unwrap_or_else(|error| panic!("fixed Host cover: {error}"));
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(call, EpId(1)), (neg, EpId(1)), (abs, EpId(1))])
        );
        assert!(plan.transfers.is_empty());
        assert!(Arc::ptr_eq(
            session.exec.allocation_provider(),
            &allocation_owner
        ));
        assert_eq!(session.graph().node(call).op_type, "OuterFusedAddRelu");
        assert_eq!(session.graph().opset_import(PRIVATE_NEG), Some(1));
        assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[1].to_vec_f32(),
            [-0., -1., -5., -80.]
        );
    }
    assert!(excluded_queries.lock().unwrap().is_empty());

    let cache = source_view_cache(&custom).unwrap();
    let view = nxrt_ir::GraphView::new(&custom, &cache);
    let nodes: Vec<_> = view.nodes().collect();
    let offers: Vec<_> = [&nodes[..1], &nodes[1..]]
        .into_iter()
        .map(|members| {
            SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
        })
        .collect();
    let make_accelerator = |fallback| {
        let mut accelerator = AcceleratorEp::new(vec![]);
        accelerator.device = DeviceId::cpu();
        accelerator.reported_device_type = Some(DeviceType::Mlx);
        accelerator.compiled_regions_only = true;
        accelerator.host_model_paths = Some(ModelPathLog::default());
        accelerator.return_host_artifact = true;
        accelerator.legacy_optimizer_decline = Some("fixture needs closed Host offers");
        accelerator.host_offers = Some(offers.clone());
        accelerator.automatic_host_fallback = fallback;
        accelerator.inner = make_provider(false, Arc::new(Default::default()), compiled.clone());
        Arc::new(accelerator)
    };
    let accelerator = make_accelerator(None);
    let build_sole = |source: &Graph, provider: Arc<AcceleratorEp>, limits| {
        crate::session_build::build_ordered_with_mode(
            source.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(provider),
            false,
            true,
            None,
            None,
            limits,
        )
    };
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    assert!(matches!(
        build_sole(&custom, accelerator.clone(), &limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    assert!(accelerator.compiled_host_claims.lock().unwrap().is_empty());
    let with_body_op = |change: fn(&mut Graph, NodeId)| {
        let mut source = custom.clone();
        let key = ModelFunctionKey::new("custom.domain", "InnerFusedAddRelu", "");
        let body = &mut source.model_functions.get_mut(&key).unwrap().body;
        let last = body.topological_order().unwrap()[1];
        change(body, last);
        source
    };
    let malformed = with_body_op(|body, last| body.node_mut(last).set_op_type("Cast"));
    let error = build_sole(&malformed, accelerator.clone(), &limits)
        .err()
        .expect("function legalization still validates inferred shapes");
    assert!(error.to_string().contains("Cast"), "{error}");
    assert!(
        accelerator
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    let mut session = build_sole(&custom, accelerator.clone(), &limits).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[1].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    assert!(session.routing().unwrap().program.plan.transfers.is_empty());
    assert_eq!(accelerator.compiled_host_claims.lock().unwrap().len(), 2);
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    let compatibility = with_body_op(|body, last| {
        body.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        body.node_mut(last).set_domain(nxrt_ir::RUNTIME_DOMAIN);
    });
    let mut session = build_sole(&compatibility, accelerator, &limits).unwrap();
    assert!(SOURCE_LEAF_DISCOVERY_CALLS.get() > before);
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[1].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let declaring = make_accelerator(Some(cpu_slot(1).provider));
    let session = build_sole(&custom, declaring.clone(), &limits).unwrap();
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    assert_eq!(declaring.compiled_host_claims.lock().unwrap().len(), 2);
    assert!(session.routing().unwrap().program.plan.transfers.is_empty());

    let before = declined_discovery.load(Ordering::SeqCst);
    let incomplete = crate::session_build::build_ordered_with_mode(
        custom,
        weights.clone(),
        crate::ExecutionProviderOrder::new(first.clone()),
        false,
        true,
        None,
        None,
        &limits,
    );
    assert!(matches!(
        incomplete,
        Err(SessionError::Optimize(
            nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined { reason, .. }
        )) if reason.contains("(Abs) is not covered")
    ));
    assert_eq!(declined_discovery.load(Ordering::SeqCst), before + 1);
    assert_eq!(declined_compile.load(Ordering::SeqCst), 0);

    let mut legacy = AcceleratorEp::new(vec![]);
    legacy.device = DeviceId::cpu();
    legacy.legacy_optimizer_decline = Some("fixture legacy provider declines the whole graph");
    let legacy_offers = ModelPathLog::default();
    legacy.host_model_paths = Some(legacy_offers.clone());
    let before_audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let decline = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights.clone(),
        crate::ExecutionProviderOrder::new(Arc::new(legacy)).then(accel_slot(1, vec![]).provider),
        false,
        false,
        None,
        None,
        &limits,
    );
    assert!(matches!(
        decline,
        Err(SessionError::OrderedProviderDeclined { .. })
    ));
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), before_audits);
    assert!(legacy_offers.lock().unwrap().is_empty());

    whole_prepares.store(true, Ordering::SeqCst);
    let before_discovery = discovered.load(Ordering::SeqCst);
    let before = compiled.load(Ordering::SeqCst);
    let mut session = build(&graph, false, true, &limits).unwrap();
    assert_host_owner(&session.routing().unwrap().program.plan, EpId(0));
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 1., 5., 80.]
    );
    assert_eq!(discovered.load(Ordering::SeqCst), before_discovery + 1);
    assert_eq!(compiled.load(Ordering::SeqCst), before + 2);

    fail_compile.store(true, Ordering::SeqCst);
    let Err(error) = build(&graph, false, true, &limits) else {
        panic!("an accepted Compile failure must not trigger cover recovery");
    };
    assert!(
        error
            .to_string()
            .contains("fixture failed compiling its accepted Host offer")
    );
    assert_eq!(discovered.load(Ordering::SeqCst), before_discovery + 2);
    assert_eq!(compiled.load(Ordering::SeqCst), before + 3);
}

#[test]
fn ordered_host_cover_uses_the_requested_cpu_compiler_after_whole_decline() {
    let graph = build_chain(&["Neg", "Relu"]);
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = Arc::new(AtomicUsize::new(0));
    let fail_compile = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let native_head = || {
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Neg",
                requires_retained: false,
                compiled: compiles.clone(),
                fail_compile: fail_compile.clone(),
                work_requests: None,
            }))
    };
    for (standalone, available, fail, empty_fork) in [
        (false, true, false, false),
        (false, false, false, false),
        (false, true, true, false),
        (true, true, false, false),
        (true, true, false, true),
    ] {
        let standalone_head = standalone.then(|| {
            let mut head = AcceleratorEp::new(vec!["Neg"]);
            head.device = DeviceId::cpu();
            head.host_model_paths = Some(ModelPathLog::default());
            head.host_offers = Some(vec![SourceRegionClaim {
                node_ids: vec![neg],
                input_values: graph.node(neg).input_values().collect(),
                output_values: graph.node(neg).output_values().collect(),
                lowered_work: None,
            }]);
            head.return_host_artifact = true;
            head.legacy_optimizer_decline = Some("fixture requires a split");
            assert!(
                independent_offer(&graph, neg, &head, NativeLeafNodePolicy::ProbeProvider).is_ok()
            );
            Arc::new(head)
        });
        let head: Arc<dyn ExecutionProvider> = standalone_head.as_ref().map_or_else(
            || Arc::new(native_head()) as Arc<dyn ExecutionProvider>,
            |head| head.clone(),
        );
        fail_compile.store(fail, Ordering::SeqCst);
        let compiles_before = compiles.load(Ordering::SeqCst);
        let forks = Arc::new(AtomicUsize::new(0));
        let mut tail = AcceleratorEp::new(vec!["Relu"]);
        tail.device = DeviceId::cpu();
        tail.legacy_optimizer_decline = Some("fixture requires a split");
        if empty_fork {
            tail.legacy_optimizer_decline_min_nodes = 2;
        }
        tail.host_compiler_forks = available.then(|| forks.clone());
        if empty_fork {
            let mut compiler = AcceleratorEp::new(vec![]);
            compiler.device = DeviceId::cpu();
            compiler.host_model_paths = Some(ModelPathLog::default());
            compiler.host_offers = Some(vec![]);
            tail.host_compiler_fork_result = Some(Arc::new(compiler));
        }
        let trailing_forks = Arc::new(AtomicUsize::new(0));
        let mut unused = AcceleratorEp::new(vec!["Relu"]);
        unused.device = DeviceId::cpu();
        unused.legacy_optimizer_decline = Some("unused provider declined the whole program");
        unused.host_compiler_forks = Some(trailing_forks.clone());
        unused.host_compiler_fork_failure =
            (!empty_fork).then_some("the trailing provider must not be forked");
        let leaf_probes = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(head)
                .then(Arc::new(tail))
                .then(Arc::new(unused)),
            false,
            true,
            None,
            None,
            &limits,
        );
        assert_eq!(trailing_forks.load(Ordering::SeqCst), 0);
        if !available {
            let error = result
                .err()
                .expect("the extracted tail still declines preparation");
            assert!(
                error.to_string().contains("fixture requires a split"),
                "{error}"
            );
            continue;
        }
        assert_eq!(forks.load(Ordering::SeqCst), 1);
        if !empty_fork {
            assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), leaf_probes);
        }
        if let Some(head) = standalone_head {
            assert_eq!(head.compiled_host_claims.lock().unwrap().len(), 1);
            assert_eq!(compiles.load(Ordering::SeqCst), compiles_before);
        } else {
            assert_eq!(compiles.load(Ordering::SeqCst), compiles_before + 1);
        }
        if fail {
            let error = result
                .err()
                .expect("an accepted Compile failure must be terminal");
            assert!(
                error
                    .to_string()
                    .contains("fixture accepted a region but its compiler failed"),
                "{error}"
            );
            continue;
        }
        let mut session = result.expect("the requested Host providers can cover both nodes");
        let plan = &session.routing().unwrap().program.plan;
        assert_eq!(
            plan.node_placement,
            HashMap::from([(neg, EpId(0)), (relu, EpId(1))])
        );
        assert_eq!(plan.is_compiled_host_cover(), !empty_fork);
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_host_cover_keeps_a_complete_installed_prefix_without_rediscovery() {
    let graph = build_chain(&["Neg", "Relu"]);
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for split in [false, true] {
        let log = |members: &[NodeId]| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.compiled_regions_only = true;
            provider.legacy_optimizer_decline = Some("fixture declines whole preparation");
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_search_events = Some(Mutex::new(Vec::new()));
            let cache = source_view_cache(&graph).unwrap();
            let view = nxrt_ir::GraphView::new(&graph, &cache);
            let indices = members
                .iter()
                .map(|&node| view.node_index(node).unwrap())
                .collect::<Vec<_>>();
            provider.host_offers = Some(vec![SourceRegionClaim::from_membership(
                &view,
                &indices,
                |node| indices.contains(&node),
            )]);
            provider.return_host_artifact = true;
            provider.inner = provider
                .inner
                .with_host_region_compiler(caller_bound_compiler(&weights, limits));
            Arc::new(provider)
        };
        let members = [neg, relu];
        let head = log(if split { &members[..1] } else { &members });
        let tail = log(&[relu]);
        let mut order = crate::ExecutionProviderOrder::new(head.clone());
        if split {
            order = order.then(tail.clone());
        }
        let forks = Arc::new(AtomicUsize::new(0));
        let mut unused = AcceleratorEp::new(vec![]);
        unused.device = DeviceId::cpu();
        unused.legacy_optimizer_decline = Some("fixture declines whole preparation");
        unused.host_compiler_forks = Some(forks.clone());
        unused.host_compiler_fork_failure =
            Some("the installed compilers already cover this graph");
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order.then(Arc::new(unused)),
            false,
            true,
            None,
            None,
            &limits,
        )
        .expect("the installed prefix covers the graph");
        let plan = &session.routing().unwrap().program.plan;
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.node_placement[&neg], EpId(0));
        assert_eq!(plan.node_placement[&relu], EpId(u32::from(split)));
        let queries = |provider: &AcceleratorEp| {
            provider
                .host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .iter()
                .filter(|&&event| event == "offers")
                .count()
        };
        assert_eq!(queries(&head), 1);
        assert_eq!(queries(&tail), usize::from(split));
        assert_eq!(
            tail.host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .iter()
                .filter(|&&event| event == "retained")
                .count(),
            usize::from(split)
        );
        assert_eq!(
            head.host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .contains(&"whole decline"),
            split
        );
        assert_eq!(forks.load(Ordering::SeqCst), 0);
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_host_cover_can_start_with_a_native_cpu_compiler_fork() {
    let mut graph = build_chain(&["Neg", "Relu"]);
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    graph.set_opset_import("fixture.relu", 1);
    graph.node_mut(relu).set_domain("fixture.relu");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = cpu_slot(0).provider;
    assert!(cpu.host_region_compiler().is_none());
    let mut custom = AcceleratorEp::new(vec![]);
    custom.device = DeviceId::cpu();
    custom.compiled_regions_only = true;
    custom.host_model_paths = Some(ModelPathLog::default());
    custom.legacy_optimizer_decline = Some("fixture supports only a source region");
    custom.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![relu],
        input_values: graph.node(relu).input_values().collect(),
        output_values: graph.node(relu).output_values().collect(),
        lowered_work: None,
    }]);
    custom.compiled_host_source_domain = Some("fixture.relu");
    custom.return_host_artifact = true;
    let custom = Arc::new(custom);
    let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
    let build = |mix| {
        crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(cpu.clone()).then(custom.clone()),
            false,
            mix,
            None,
            None,
            &limits,
        )
    };
    let mut session = build(true).expect("the CPU compiles the prefix and the peer owns Relu");
    let plan = &session.routing().unwrap().program.plan;
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(neg, EpId(0)), (relu, EpId(1))])
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
    assert_eq!(custom.compiled_host_claims.lock().unwrap().len(), 1);
    assert!(cpu.host_region_compiler().is_none());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
    assert!(
        build(false).is_err(),
        "neither provider can own the whole graph"
    );
    assert_eq!(custom.compiled_host_claims.lock().unwrap().len(), 1);
}

#[test]
fn ordered_host_cover_does_not_continue_after_a_leading_fork_offers_nothing() {
    let mut graph = build_chain(&["Neg", "Relu"]);
    let [neg, _] = graph.topological_order().unwrap().try_into().unwrap();
    graph.set_opset_import("fixture.neg", 1);
    graph.node_mut(neg).set_domain("fixture.neg");
    let host = |ops| {
        let mut provider = AcceleratorEp::new(ops);
        provider.device = DeviceId::cpu();
        provider
    };
    let mut empty = host(vec![]);
    empty.host_model_paths = Some(ModelPathLog::default());
    empty.host_offers = Some(vec![]);
    let leading_forks = Arc::new(AtomicUsize::new(0));
    let mut leading = host(vec![]);
    leading.required_leaf_opset = Some(999);
    leading.host_compiler_forks = Some(leading_forks.clone());
    leading.host_compiler_fork_result = Some(Arc::new(empty));
    leading.legacy_optimizer_decline = Some("fixture cannot prepare the whole source");
    let mut custom = host(vec![]);
    custom.compiled_regions_only = true;
    custom.host_model_paths = Some(ModelPathLog::default());
    custom.legacy_optimizer_decline = Some("fixture supports only a source region");
    custom.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![neg],
        input_values: graph.node(neg).input_values().collect(),
        output_values: graph.node(neg).output_values().collect(),
        lowered_work: None,
    }]);
    custom.compiled_host_source_domain = Some("fixture.neg");
    custom.return_host_artifact = true;
    let tail_forks = Arc::new(AtomicUsize::new(0));
    let mut tail = host(vec!["Relu"]);
    tail.host_compiler_forks = Some(tail_forks.clone());
    let mut session = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        crate::ExecutionProviderOrder::new(Arc::new(leading))
            .then(Arc::new(custom))
            .then(Arc::new(tail)),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .expect("ordinary ordered placement can still extract the Relu tail");
    let plan = &session.routing().unwrap().program.plan;
    assert!(!plan.is_compiled_host_cover());
    assert_eq!(leading_forks.load(Ordering::SeqCst), 1);
    assert_eq!(tail_forks.load(Ordering::SeqCst), 0);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn ordered_host_cover_can_complete_across_requested_and_fallback_compiler_forks() {
    let graph = build_chain(&["Neg", "Abs", "Relu"]);
    let [neg, abs, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let head = || {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op: "Neg",
                    requires_retained: false,
                    compiled: Arc::new(AtomicUsize::new(0)),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let mut abs_compiler = AcceleratorEp::new(vec![]);
    abs_compiler.device = DeviceId::cpu();
    abs_compiler.host_model_paths = Some(ModelPathLog::default());
    abs_compiler.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![abs],
        input_values: graph.node(abs).input_values().collect(),
        output_values: graph.node(abs).output_values().collect(),
        lowered_work: None,
    }]);
    abs_compiler.return_host_artifact = true;
    let abs_compiler = Arc::new(abs_compiler);
    let make_peer = |op| {
        let forks = Arc::new(AtomicUsize::new(0));
        let mut provider = AcceleratorEp::new(vec![op]);
        provider.device = DeviceId::cpu();
        provider.legacy_optimizer_decline = Some("fixture supports only a region");
        provider.host_compiler_forks = Some(forks.clone());
        (provider, forks)
    };
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (requested, configured) in [(true, false), (false, true), (false, false)] {
        let (mut middle, middle_forks) = make_peer("Abs");
        middle.host_compiler_fork_result = Some(abs_compiler.clone());
        let (tail, tail_forks) = make_peer("Relu");
        let mut order = crate::ExecutionProviderOrder::new(head()).then(Arc::new(middle));
        let mut unused_forks = None;
        let fallback: Option<Arc<dyn ExecutionProvider>> = if configured {
            Some(Arc::new(tail))
        } else if requested {
            let (mut unused, forks) = make_peer("Relu");
            unused.host_compiler_fork_failure = Some("the trailing provider must not be forked");
            unused_forks = Some(forks);
            order = order.then(Arc::new(tail)).then(Arc::new(unused));
            None
        } else {
            None
        };
        let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order,
            false,
            true,
            fallback.clone(),
            None,
            &limits,
        )
        .expect("compilers can complete the prefix without leaf discovery");
        let plan = &session.routing().unwrap().program.plan;
        assert!(
            plan.is_compiled_host_cover(),
            "requested: {requested}, configured: {configured}"
        );
        assert_eq!(
            plan.node_placement,
            HashMap::from([(neg, EpId(0)), (abs, EpId(1)), (relu, EpId(2))])
        );
        assert_eq!(plan.transfers.len(), 2);
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get(), before);
        assert_eq!(middle_forks.load(Ordering::SeqCst), 1);
        assert_eq!(
            tail_forks.load(Ordering::SeqCst),
            usize::from(requested || configured)
        );
        if let Some(forks) = unused_forks {
            assert_eq!(forks.load(Ordering::SeqCst), 0);
        }
        if let Some(fallback) = fallback {
            assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
        } else if !requested {
            let fork = plan
                .host_compiler_forks
                .iter()
                .find(|fork| fork.ep == EpId(2))
                .expect("the implicit compiler issued the selected tail");
            assert!(
                fork.registration
                    .ptr_eq(&Arc::downgrade(session.allocation_provider()))
            );
        }
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 2., 3., 4.]
        );
    }
    assert_eq!(abs_compiler.compiled_host_claims.lock().unwrap().len(), 3);
}

#[test]
fn ordered_host_cover_retains_compilers_when_the_cpu_tail_needs_session_state() {
    let mut graph = build_chain(&["Neg", "Abs", "Relu", "RandomUniformLike"]);
    let ids = graph.topological_order().unwrap();
    let mut random = graph.node(ids[3]).clone();
    random
        .attributes
        .insert("seed".into(), Attribute::Float(13.));
    graph.replace_node(ids[3], random);
    let relu = graph.node(ids[2]).output_values().next().unwrap();
    graph.set_outputs(vec![relu, graph.outputs()[0]]);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let feeds = [("x", &input)];
    let limits = OnnxLoadLimits::default();
    let issuer = |op| {
        let mut ep = AcceleratorEp::new(vec![op]);
        ep.device = DeviceId::cpu();
        ep.compiled_regions_only = true;
        ep.host_model_paths = Some(ModelPathLog::default());
        ep.return_host_artifact = true;
        ep.legacy_optimizer_decline = Some("only the selected region can run");
        Arc::new(ep)
    };
    for (fork_middle, configured, compilerless) in [
        (false, true, false),
        (true, true, false),
        (false, false, false),
        (true, false, false),
        (false, true, true),
        (true, true, true),
    ] {
        let head = issuer("Neg");
        let middle = issuer("Abs");
        let forks = Arc::new(AtomicUsize::new(0));
        let registration: Arc<dyn ExecutionProvider> = if fork_middle {
            let mut ep = AcceleratorEp::new(Vec::new());
            ep.device = DeviceId::cpu();
            ep.legacy_optimizer_decline = Some("only a private compiler can run");
            ep.host_compiler_forks = Some(forks.clone());
            ep.host_compiler_fork_result = Some(middle.clone());
            Arc::new(ep)
        } else {
            middle.clone()
        };
        let cpu = configured.then(|| {
            if !compilerless {
                return cpu_slot(2).provider;
            }
            let mut cpu = AcceleratorEp::new(vec!["Relu", "RandomUniformLike"]);
            cpu.device = DeviceId::cpu();
            cpu.must_not_probe = vec!["Neg", "Abs"];
            Arc::new(cpu) as Arc<dyn ExecutionProvider>
        });
        let before = ORDERED_REGION_DISCOVERY_CALLS.get();
        let probes = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let mut plan = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(head.clone()).then(registration),
            false,
            true,
            cpu.clone(),
            None,
            &limits,
        )
        .unwrap_or_else(|error| {
            panic!(
                "fork={fork_middle} configured={configured} compilerless={compilerless}: {error}"
            )
        });
        let route = plan.routing().expect("keep both requested regions");
        assert_eq!(ORDERED_REGION_DISCOVERY_CALLS.get(), before);
        assert_eq!(SOURCE_LEAF_DISCOVERY_CALLS.get() - probes, 1);
        let selected = &route.program.plan;
        assert_eq!(selected.partitions.len(), 3);
        for (index, ep) in [head, middle].iter().enumerate() {
            let part = &selected.partitions[index];
            assert_eq!(part.nodes, [ids[index]]);
            assert_eq!(part.ep, EpId(index as u32));
            assert!(matches!(
                part.execution,
                PartitionExecution::CompiledHost(_)
            ));
            assert_eq!(ep.compiled_host_claims.lock().unwrap().len(), 1);
            assert_eq!(
                ep.host_model_paths.as_ref().unwrap().lock().unwrap().len(),
                2 + usize::from(index == 1 && !fork_middle),
                "slot {index}, fork={fork_middle}, configured={configured}, compilerless={compilerless}"
            );
        }
        assert_eq!(forks.load(Ordering::Relaxed), usize::from(fork_middle));
        let tail = &selected.partitions[2];
        assert_eq!(tail.ep, EpId(2));
        assert_eq!(tail.nodes, ids[2..]);
        assert_eq!(tail.execution, PartitionExecution::Extracted);
        assert!(
            selected
                .host_compiler_forks
                .iter()
                .all(|fork| fork.ep == EpId(1))
        );
        assert_eq!(selected.host_compiler_forks.len(), usize::from(fork_middle));
        assert!(Arc::ptr_eq(
            &route.program.providers[&tail.ep],
            plan.allocation_provider()
        ));
        if let Some(cpu) = &cpu {
            assert!(Arc::ptr_eq(plan.allocation_provider(), cpu));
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
        let first = plan.run(&feeds).unwrap();
        assert_byte_identical(&first, &direct.run(&feeds).unwrap());
        let next = plan.run(&feeds).unwrap();
        assert_ne!(first[1].as_bytes(), next[1].as_bytes());
        assert_byte_identical(&next, &direct.run(&feeds).unwrap());
        let mut session = crate::InferenceSession::from_region_plan(plan);
        // The random stream remains owned by the CPU. Neither mock
        // accelerator supplies a portable inventory, so a checkpoint
        // must not silently contain only the CPU tail.
        for result in [
            session.visit_initial_node_execution_states(|_, _| panic!("partial initial inventory")),
            session.visit_node_execution_states(|_, _| panic!("partial live inventory")),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains("no portable semantic-state inventory"),
                "{error}"
            );
        }
        assert_byte_identical(&session.run(&feeds).unwrap(), &direct.run(&feeds).unwrap());
    }
}

#[test]
fn ordered_host_completion_checks_authority_before_probing_the_remainder() {
    let graph = Arc::new(build_chain(&["Neg", "Abs", "Relu"]));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes = view.nodes().collect::<Vec<_>>();
    let issuer = |offers| -> Arc<dyn ExecutionProvider> {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        Arc::new(provider)
    };
    let primary = issuer(
        nodes[..2]
            .iter()
            .map(|node| {
                SourceRegionClaim::from_membership(&view, std::slice::from_ref(node), |id| {
                    id == *node
                })
            })
            .collect(),
    );
    // Two distinct claims from one requested owner cannot authorize an
    // implicit fallback. Even a configured provider can decline the tail.
    for (authority, closed, exclusive, supports, probe) in [
        (HostTerminal::Implicit, false, false, true, false),
        (HostTerminal::Configured, true, false, true, false),
        (HostTerminal::Configured, false, true, true, false),
        (HostTerminal::Configured, false, false, false, true),
        (HostTerminal::Configured, false, false, true, true),
    ] {
        let mut cpu = AcceleratorEp::new(if supports { vec!["Relu"] } else { vec![] });
        cpu.device = DeviceId::cpu();
        cpu.compiled_regions_only = closed;
        cpu.exclusive_host = exclusive;
        cpu.must_not_probe = vec!["Neg", "Abs"];
        let original: Arc<dyn ExecutionProvider> = Arc::new(cpu);
        let mut slots = [
            ProviderPlacement {
                ep: EpId(0),
                provider: primary.clone(),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: original.clone(),
            },
        ];
        let before = SOURCE_LEAF_DISCOVERY_CALLS.get();
        let plan = OrderedHostSource::new(&graph, &weights(), &OnnxLoadLimits::default(), None)
            .plan(
                &mut slots,
                Default::default(),
                Some((authority, &|| Ok(Some(issuer(vec![]))))),
            );
        assert_eq!(
            SOURCE_LEAF_DISCOVERY_CALLS.get() - before,
            usize::from(probe)
        );
        assert!(Arc::ptr_eq(&original, &slots[1].provider));
        if probe && supports {
            let plan = plan.unwrap().unwrap();
            assert_eq!(plan.partitions.len(), 3);
            assert!(plan.partitions[2].is_extracted());
        } else {
            assert!(!matches!(plan, Ok(Some(_))));
        }
    }
}

#[test]
fn ordered_host_cover_recovers_later_fork_before_querying_another_provider() {
    let graph = Arc::new(build_chain(&["Neg", "Abs", "Relu", "Neg", "Relu"]));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes = view.nodes().collect::<Vec<_>>();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
    };
    let slot = |ep, offers, retained, exclusive| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        provider.host_retained_offers = retained;
        provider.exclusive_host = exclusive;
        ProviderPlacement {
            ep: EpId(ep),
            provider: Arc::new(provider),
        }
    };
    for (exclusive, disjoint_tail) in [(false, false), (true, false), (true, true)] {
        let first_fork = slot(
            1,
            vec![offer(&nodes[1..3])],
            Some(vec![offer(&nodes[1..2])]),
            false,
        );
        let second_fork = slot(
            2,
            vec![offer(&nodes[2..4]), offer(&nodes[2..3]), offer(&nodes[3..])],
            None,
            exclusive,
        );
        let trailing_offers = if disjoint_tail {
            (vec![offer(&nodes[2..])], None)
        } else {
            (vec![offer(&nodes[3..])], Some(vec![]))
        };
        let mut registration = AcceleratorEp::new(vec![]);
        registration.device = DeviceId::cpu();
        registration.exclusive_host = exclusive;
        let providers = [
            slot(0, vec![offer(&nodes[..1]), offer(&nodes[..2])], None, false),
            cpu_slot(1),
            ProviderPlacement {
                ep: EpId(2),
                provider: Arc::new(registration),
            },
            slot(3, trailing_offers.0, trailing_offers.1, false),
        ];
        let trailing = std::cell::Cell::new(0);
        let regions = OrderedHostSource::new(&graph, &weights(), &OnnxLoadLimits::default(), None)
            .discover_with_compilers(&providers, 1, None, &|index| {
                Ok(Some(match index {
                    1 => &first_fork,
                    2 => {
                        assert!(!exclusive, "an exclusive fork cannot join retained work");
                        &second_fork
                    }
                    3 => {
                        trailing.set(trailing.get() + 1);
                        &providers[3]
                    }
                    _ => &providers[index],
                }))
            })
            .unwrap()
            .expect("the requested forks can finish without mixing an exclusive provider");
        let mut assignments = regions
            .iter()
            .map(|region| (region.ep, region.nodes.len()))
            .collect::<Vec<_>>();
        assignments.sort_unstable();
        if disjoint_tail {
            assert_eq!(assignments, [(EpId(0), 1), (EpId(1), 1), (EpId(3), 3)]);
        } else if exclusive {
            assert_eq!(assignments, [(EpId(0), 1), (EpId(1), 2), (EpId(3), 2)]);
        } else {
            assert_eq!(
                assignments,
                [(EpId(0), 1), (EpId(1), 1), (EpId(2), 1), (EpId(2), 2)]
            );
        }
        assert_eq!(trailing.get(), usize::from(exclusive));
    }
}

#[test]
fn ordered_host_cover_keeps_exclusive_offers_only_as_a_complete_cover() {
    let graph = build_chain(&["Neg", "Abs", "Relu"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes = view.nodes().collect::<Vec<_>>();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
    };
    let provider = |offers, exclusive_host| {
        let mut fixture = AcceleratorEp::new(vec![]);
        fixture.device = DeviceId::cpu();
        fixture.host_model_paths = Some(ModelPathLog::default());
        fixture.host_search_events = Some(Mutex::new(Vec::new()));
        fixture.host_offers = Some(offers);
        fixture.exclusive_host = exclusive_host;
        fixture.return_host_artifact = true;
        fixture.compiled_regions_only = true;
        fixture.legacy_optimizer_decline = Some("fixture only compiles issued Host offers");
        fixture.inner = fixture
            .inner
            .with_host_region_compiler(caller_bound_compiler(&weights, limits));
        Arc::new(fixture)
    };
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (seeded, complete) in [(false, false), (false, true), (true, false)] {
        let mut exclusive_offers = vec![offer(if seeded { &nodes[1..2] } else { &nodes[..2] })];
        if complete {
            // The initial greedy prefix overlaps the valid complete cover.
            exclusive_offers.extend([offer(&nodes[..1]), offer(&nodes[1..])]);
        }
        let prefix = provider(
            seeded.then(|| offer(&nodes[..1])).into_iter().collect(),
            false,
        );
        let later = provider(
            vec![offer(if seeded { &nodes[1..] } else { &nodes })],
            false,
        );
        let exclusive = provider(exclusive_offers, true);
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            crate::ExecutionProviderOrder::new(prefix)
                .then(exclusive.clone())
                .then(later.clone()),
            false,
            true,
            None,
            None,
            &limits,
        )
        .expect("an incomplete exclusive claim must not block a later valid Host cover");
        let plan = &session.routing().unwrap().program.plan;
        assert!(plan.is_compiled_host_cover());
        let owner = if complete { EpId(1) } else { EpId(2) };
        if seeded {
            let [head, tail] = plan.partitions.as_slice() else {
                panic!("the original prefix and later tail must both be retained");
            };
            assert_eq!((head.ep, tail.ep), (EpId(0), EpId(2)));
        } else {
            assert!(plan.partitions.iter().all(|part| part.ep == owner));
            assert_eq!(plan.partitions.len(), if complete { 2 } else { 1 });
        }
        assert_eq!(plan.transfers.len(), usize::from(seeded));
        assert_eq!(
            later
                .host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .iter()
                .filter(|&&event| event == "offers")
                .count(),
            usize::from(!complete)
        );
        if !seeded {
            let allocator: Arc<dyn ExecutionProvider> =
                if complete { exclusive.clone() } else { later };
            assert!(Arc::ptr_eq(session.allocation_provider(), &allocator));
        }
        assert_eq!(
            exclusive
                .host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .iter()
                .filter(|&&event| event == "offers")
                .count(),
            1,
            "an exclusive compiler can win its own slot before any split"
        );
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 2., 3., 4.]
        );
        assert_eq!(
            exclusive.compiled_host_claims.lock().unwrap().len(),
            if complete { 2 } else { 0 }
        );
    }
}

#[test]
fn ordered_host_cover_skips_exclusive_slot_without_unlocking_prefix_recovery() {
    let graph = Arc::new(build_chain(&["Neg", "Abs", "Relu"]));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes = view.nodes().collect::<Vec<_>>();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
    };
    let compiler = |ep, offers| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        ProviderPlacement {
            ep: EpId(ep),
            provider: Arc::new(provider),
        }
    };
    let mut exclusive = AcceleratorEp::new(vec![]);
    exclusive.device = DeviceId::cpu();
    exclusive.exclusive_host = true;
    let providers = [
        compiler(
            0,
            vec![offer(&nodes[..2]), offer(&nodes[..1]), offer(&nodes[1..])],
        ),
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(exclusive),
        },
        compiler(2, vec![offer(&nodes[2..])]),
    ];
    let regions = OrderedHostSource::new(&graph, &weights(), &OnnxLoadLimits::default(), None)
        .discover_with_compilers(&providers, 1, None, &|index| {
            assert_ne!(index, 1);
            Ok(Some(&providers[index]))
        })
        .unwrap()
        .expect("the installed tail can complete the original prefix");
    assert_eq!(
        regions
            .iter()
            .map(|region| (region.ep, region.nodes.len()))
            .collect::<Vec<_>>(),
        [(EpId(0), 2), (EpId(2), 1)]
    );
}

#[test]
fn ordered_host_cover_recovers_the_earlier_fork_before_querying_completion() {
    let graph = build_chain(&["Neg", "Abs", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members = view.nodes().collect::<Vec<_>>();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
    };
    let configured = |offers| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.compiled_regions_only = true;
        provider.legacy_optimizer_decline = Some("fixture supports only a region");
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        provider.return_host_artifact = true;
        provider.inner = provider
            .inner
            .with_host_region_compiler(caller_bound_compiler(&weights, limits));
        provider
    };
    let head = Arc::new(configured(vec![offer(&members[..2]), offer(&members[..1])]));
    let mut body = configured(vec![offer(&members[1..])]);
    body.host_retained_offers = Some(vec![]);
    let mut middle = AcceleratorEp::new(vec!["Abs", "Relu"]);
    middle.device = DeviceId::cpu();
    middle.legacy_optimizer_decline = Some("fixture supports only a region");
    middle.host_compiler_forks = Some(Arc::new(AtomicUsize::new(0)));
    middle.host_compiler_fork_result = Some(Arc::new(body));
    let middle = Arc::new(middle);
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for terminal in [false, true] {
        let tail_forks = Arc::new(AtomicUsize::new(0));
        let mut tail = AcceleratorEp::new(vec!["Relu"]);
        tail.device = DeviceId::cpu();
        tail.legacy_optimizer_decline = Some("fixture supports only a region");
        tail.host_compiler_forks = Some(tail_forks.clone());
        let tail = Arc::new(tail);
        let order = crate::ExecutionProviderOrder::new(head.clone()).then(middle.clone());
        let (order, fallback) = if terminal {
            (order, Some(tail as Arc<dyn ExecutionProvider>))
        } else {
            (order.then(tail), None)
        };
        let mut session = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            order,
            false,
            true,
            fallback,
            None,
            &limits,
        )
        .expect("the earlier fork and prefix can cover the source");
        let plan = &session.routing().unwrap().program.plan;
        let [prefix, suffix] = plan.partitions.as_slice() else {
            panic!("expected the recovered split");
        };
        assert_eq!((prefix.ep, prefix.nodes.as_slice()), (EpId(0), &nodes[..1]));
        assert_eq!((suffix.ep, suffix.nodes.as_slice()), (EpId(1), &nodes[1..]));
        assert_eq!(tail_forks.load(Ordering::SeqCst), 0);
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 2., 3., 4.]
        );
    }
}

#[test]
fn ordered_host_cover_exhausts_requested_recovery_before_terminal_completion() {
    let graph = Arc::new(build_chain(&["Neg", "Abs", "Relu", "Neg"]));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes = view.nodes().collect::<Vec<_>>();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |node| members.contains(&node))
    };
    let slot = |ep, offers, retained| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        provider.host_retained_offers = retained;
        ProviderPlacement {
            ep: EpId(ep),
            provider: Arc::new(provider),
        }
    };
    let requested_fork = slot(1, vec![offer(&nodes[2..3])], None);
    for final_requested in [false, true] {
        let mut providers = vec![
            slot(0, vec![offer(&nodes[..2]), offer(&nodes[..1])], None),
            cpu_slot(1),
        ];
        if final_requested {
            providers.push(slot(2, vec![offer(&nodes[3..])], Some(vec![])));
        }
        let terminal_index = providers.len();
        providers.push(slot(3, vec![offer(&nodes[1..])], Some(vec![])));
        let terminal_queries = std::cell::Cell::new(0);
        let result = OrderedHostSource::new(&graph, &weights(), &OnnxLoadLimits::default(), None)
            .discover_with_compilers(&providers, 1, Some(HostTerminal::Implicit), &|index| {
                if index == terminal_index {
                    terminal_queries.set(terminal_queries.get() + 1);
                }
                Ok(Some(if index == 1 {
                    &requested_fork
                } else {
                    &providers[index]
                }))
            });
        if final_requested {
            let regions = result
                .unwrap()
                .expect("the final requested slot completes recovery");
            assert!(regions.iter().any(|region| region.ep == EpId(2)));
            assert_eq!(terminal_queries.get(), 0);
        } else {
            assert!(
                matches!(result, Err(SessionError::UnsupportedOp { .. })),
                "the fallback can only complete the cover by replacing retained work"
            );
            assert_eq!(terminal_queries.get(), 1);
        }
    }
}

#[test]
fn ordered_host_cover_implicit_completion_requires_a_second_requested_owner() {
    let graph = Arc::new(build_chain(&["Neg", "Relu"]));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let nodes = view.nodes().collect::<Vec<_>>();
    let slot = |ep, members: &[nxrt_ir::NodeIndex]| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(if members.is_empty() {
            Vec::new()
        } else {
            vec![SourceRegionClaim::from_membership(&view, members, |node| {
                members.contains(&node)
            })]
        });
        ProviderPlacement {
            ep: EpId(ep),
            provider: Arc::new(provider),
        }
    };
    let leading_fork = slot(0, &nodes[..1]);
    let providers = [cpu_slot(0), slot(1, &[]), slot(2, &nodes[1..])];
    let terminal_queries = std::cell::Cell::new(0);
    let prepare = |index| {
        if index == 2 {
            terminal_queries.set(terminal_queries.get() + 1);
        }
        Ok(Some(if index == 0 {
            &leading_fork
        } else {
            &providers[index]
        }))
    };
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (terminal, admitted) in [
        (HostTerminal::Implicit, false),
        (HostTerminal::Configured, true),
    ] {
        let regions = OrderedHostSource::new(&graph, &weights, &limits, None)
            .discover_with_compilers(&providers, 0, Some(terminal), &prepare)
            .unwrap();
        assert_eq!(regions.is_some(), admitted);
        assert_eq!(terminal_queries.get(), usize::from(admitted));
    }
}

#[test]
fn ordered_host_cover_leaves_fallback_available_after_an_ineligible_prefix() {
    let graph = build_chain(&["Neg", "Relu"]);
    let mut primary = AcceleratorEp::new(vec![]);
    primary.device = DeviceId::cpu();
    primary.handles_ep_context = true;
    primary.compiled_regions_only = true;
    primary.host_model_paths = Some(ModelPathLog::default());
    primary.host_offers = Some(vec![]);
    primary.legacy_optimizer_decline = Some("fixture declines whole compilation");
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut eligible = AcceleratorEp::new(vec![]);
    eligible.device = DeviceId::cpu();
    eligible.compiled_regions_only = true;
    eligible.host_model_paths = Some(ModelPathLog::default());
    eligible.host_offers = Some(vec![]);
    eligible.legacy_optimizer_decline = Some("fixture declines whole compilation");
    let mut tail = AcceleratorEp::new(vec![]);
    tail.device = DeviceId::cpu();
    tail.legacy_optimizer_decline = Some("fixture declines whole compilation");
    let fallback = cpu_slot(3).provider;
    let mut session = crate::session_build::build_ordered_with_mode(
        graph,
        weights,
        crate::ExecutionProviderOrder::new(Arc::new(primary))
            .then(Arc::new(eligible))
            .then(Arc::new(tail)),
        false,
        true,
        Some(fallback.clone()),
        None,
        &limits,
    )
    .expect("an ineligible speculative trial cannot prevent terminal fallback");
    assert!(Arc::ptr_eq(session.allocation_provider(), &fallback));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}
