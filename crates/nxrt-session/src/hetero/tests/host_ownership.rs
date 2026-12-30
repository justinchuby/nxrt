use super::*;

#[test]
fn linked_compile_only_cpu_executes_a_privately_upgraded_source_region() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let cpu = linked_compile_only_cpu(&weights, limits);
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: cpu.clone(),
    }];
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([4]));
    let expanded = graph.create_named_value("expanded", DataType::Float32, static_shape([1, 4]));
    let abs = graph.create_named_value("abs", DataType::Float32, static_shape([1, 4]));
    let offset = graph.create_named_value("offset", DataType::Float32, static_shape([4]));
    let result = graph.create_named_value("result", DataType::Float32, static_shape([1, 4]));
    graph.add_input(input);
    graph.add_output(result);
    graph.set_initializer(offset, inline_f32(&[4], &[1., 2., 3., 4.]));
    let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(input)], vec![expanded]);
    expand
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    let first = graph.insert_node(expand);
    let second = graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(expanded)], vec![abs]));
    let third = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(abs), Some(offset)],
        vec![result],
    ));
    assert!(
        cpu.get_kernel(graph.node(second), &[vec![1, 4]], 11)
            .is_err()
    );
    assert!(
        !cpu.supports_op(
            graph.node(second),
            11,
            &[static_shape([1, 4])],
            &[DataType::Float32],
            &[]
        )
        .is_supported()
    );
    assert!(cpu.fork_for_native_execution().is_err());
    assert!(cpu.registry().is_none());

    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    let [region] = plan.partitions.as_slice() else {
        panic!("linked compile-only CPU must offer the whole numeric region");
    };
    assert!(matches!(
        region.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert_eq!(region.nodes, [first, second, third]);
    assert_eq!(region.inputs, [input, offset]);
    assert!(plan.transfers.is_empty());

    let mut session = crate::InferenceSession::from_graph_with_provider(
        graph.clone(),
        weights.clone(),
        Path::new("."),
        cpu.clone(),
        None,
    )
    .unwrap();
    let selected = session.heterogeneous_plan().unwrap();
    assert_host_owner(selected, EpId(0));
    assert_eq!(selected.partitions.len(), 1);
    assert_eq!(selected.partitions[0].nodes, [first, second, third]);
    assert_eq!(session.graph().opset_import(""), Some(11));
    assert_eq!(
        session
            .graph()
            .node(first)
            .input_values()
            .collect::<Vec<_>>(),
        [input]
    );
    assert!(session.graph().node(first).attr("axes").is_some());
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .all(|n| !n.has_runtime_artifact())
    );
    assert!(nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(session.graph())).is_ok());
    let prepared = prepared_cpu_graph(graph.clone(), cpu.as_ref(), &weights, None);
    let encoded = nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(&prepared));
    assert!(matches!(encoded, Err(error) if error.to_string().contains("runtime-only artifact")));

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
    let body = executor.native_regions().next().unwrap().graph();
    assert_eq!(body.inputs(), &[input]);
    assert!(body.is_constant_initializer(offset));
    assert!(
        body.nodes()
            .values()
            .all(|node| !node.has_runtime_artifact())
    );
    assert_eq!(body.opset_import(""), Some(nxrt_ir::TARGET_ONNX_OPSET));
    let mut verify = executor.verify_sibling(Default::default(), None).unwrap();
    assert!(std::ptr::eq(
        executor.native_regions().next().unwrap().graph(),
        verify.native_regions().next().unwrap().graph()
    ));
    for (input, expected) in [
        ([-1., 2., -3., 4.], [2., 4., 6., 8.]),
        ([5., -4., 3., -2.], [6., 6., 6., 6.]),
    ] {
        let x = Tensor::from_f32(&[4], &input).unwrap();
        let feeds = [("input", &x)];
        let actual = executor.run(&feeds).unwrap();
        assert_eq!(actual[0].shape, [1, 4]);
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_byte_identical(&actual, &verify.run(&feeds).unwrap());
        assert_byte_identical(&actual, &reference(&graph, &feeds));
        let loan = crate::HostTensorRef::new(DataType::Float32, &x.shape, x.as_bytes()).unwrap();
        let selected = session.run_scoped_host_inputs(&[("input", loan)]).unwrap();
        assert_byte_identical(&selected, &actual);
    }
    assert_eq!(graph.effective_opset(graph.node(first)), Some(11));
    assert_eq!(
        graph.node(first).input_values().collect::<Vec<_>>(),
        [input]
    );
    assert!(graph.node(first).attr("axes").is_some());

    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let claim = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None)
        .unwrap()
        .pop()
        .unwrap();
    let prepared = cpu
        .host_region_compiler()
        .unwrap()
        .compile_selected_host_region(
            &graph,
            &claim,
            &crate::PreparationOptions::Fixed.pass_context(&weights),
            None,
        )
        .unwrap();
    let nxrt_ep_api::PreparedHostRegion::Native(nxrt_ep_api::NativeHostRegion {
        graph: body,
        leaf,
    }) = prepared
    else {
        panic!("the linked compiler must return its privately lowered graph");
    };
    assert_eq!(body.inputs(), &[input]);
    assert_eq!(body.outputs(), &[result]);
    assert_eq!(body.opset_import(""), Some(nxrt_ir::TARGET_ONNX_OPSET));
    assert_eq!(
        leaf.shared_weight_namespace(),
        cpu.shared_weight_namespace()
    );
}

#[test]
fn selected_host_rejects_a_foreign_native_leaf_without_recompilation() {
    let graph = build_chain(&["Neg"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut wrapper = AcceleratorEp::new(vec!["Neg"]);
    wrapper.device = DeviceId::cpu();
    wrapper.host_model_paths = Some(ModelPathLog::default());
    wrapper.inner =
        wrapper
            .inner
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            )));
    assert_ne!(
        wrapper.shared_weight_namespace(),
        wrapper.inner.shared_weight_namespace()
    );
    let provider = Arc::new(wrapper);
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: provider.clone(),
    }];
    let plan = plan_with_host_region_discovery(&graph, &providers, &weights, &limits).unwrap();
    let region = &plan.partitions[0];
    let PartitionExecution::CompiledHost(offer) = &region.execution else {
        panic!("fixture must offer a compiled Host region");
    };
    let Err(error) = extract_compiled_host_region(
        &graph,
        region,
        &offer.claim,
        provider.as_ref(),
        &crate::PreparationOptions::Fixed.pass_context(&weights),
        None,
    ) else {
        panic!("a foreign execution leaf must not be admitted");
    };
    assert!(error.to_string().contains("weight namespace"), "{error}");
    assert_eq!(provider.compiled_host_claims.lock().unwrap().len(), 1);
}

#[test]
fn selected_host_artifact_keeps_its_owner_and_ordered_ports() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let graph = primitive_add_relu_graph();
    let compiled = Arc::new(AtomicUsize::new(0));
    let cpu = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Add",
                requires_retained: false,
                compiled: compiled.clone(),
                fail_compile: Default::default(),
                work_requests: None,
            })),
    );
    let resolver = nxrt_executor::WeightStoreInitializerResolver(weights.as_ref());
    let claim = SourceRegionClaim::query(cpu.as_ref(), &graph, &resolver, None)
        .unwrap()
        .pop()
        .unwrap();
    let prepared = cpu
        .host_region_compiler()
        .unwrap()
        .compile_selected_host_region(
            &graph,
            &claim,
            &crate::PreparationOptions::Fixed.pass_context(&weights),
            None,
        )
        .unwrap();
    assert_eq!(compiled.load(Ordering::SeqCst), 1);
    let nxrt_ep_api::PreparedHostRegion::Artifact(artifact) = prepared else {
        panic!("the subset compiler only supplies artifacts");
    };
    assert!(cpu.get_kernel(&artifact, &[], 1).is_err());
    let mut carrier = graph.clone();
    let retained = carrier.outputs().iter().copied().collect();
    let ids = carrier.replace_node_groups(vec![(claim.node_ids.clone(), *artifact)], &retained);
    let mut artifact = carrier.node(ids[0]).clone();
    let other = linked_compile_only_cpu(&weights, limits);
    let Err(error) = other.get_kernel(&artifact, &[], 1) else {
        panic!("another CPU instance must not execute this region artifact");
    };
    assert!(error.to_string().contains("original provider context"));
    artifact.set_inputs(vec![
        Some(claim.input_values[1]),
        Some(claim.input_values[0]),
    ]);
    let Err(error) = cpu.get_kernel(&artifact, &[], 1) else {
        panic!("reordering compiled inputs must not reuse the artifact");
    };
    assert!(error.to_string().contains("ordered ports"));
}

#[test]
fn compile_only_cpu_declines_incomplete_or_serializable_covers_without_replacing_source() {
    use nxrt_ep_api::{
        GraphKernelCompiler, GraphKernelRequest, TensorBodyOutputStorage, TensorBodyRequest,
    };

    struct CountedCompiler {
        native: nxrt_executor::NativeGraphCompiler,
        attempts: Arc<AtomicUsize>,
        offers: Option<(SourceRegionClaim, Vec<SourceRegionClaim>)>,
    }

    impl GraphKernelCompiler for CountedCompiler {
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
            output_storage: nxrt_ep_api::TensorBodyOutputStorage,
            scope: nxrt_ep_api::GraphKernelScope,
        ) -> EpResult<Vec<SourceRegionClaim>> {
            if let Some((caller_bound, owned)) = &self.offers {
                return Ok(match output_storage {
                    TensorBodyOutputStorage::CallerProvided => {
                        assert!(retained.is_empty());
                        vec![caller_bound.clone()]
                    }
                    TensorBodyOutputStorage::KernelOwned => {
                        assert_eq!(retained, &[caller_bound.node_ids.as_slice()]);
                        owned.clone()
                    }
                });
            }
            self.native
                .claim_host_regions(graph, leaf, retained, output_storage, scope)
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

        fn compile_host_region(
            &self,
            request: TensorBodyRequest<'_>,
            leaf: Arc<dyn ExecutionProvider>,
            pass_context: &nxrt_ir::graph_rewrite::PassContext,
        ) -> EpResult<Box<dyn Kernel>> {
            let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
            if let Some((caller_bound, owned)) = &self.offers {
                if attempt == 0 {
                    assert_eq!(request.nodes, caller_bound.node_ids);
                    assert_eq!(
                        request.output_storage,
                        TensorBodyOutputStorage::CallerProvided
                    );
                } else {
                    assert_eq!(request.nodes, owned[attempt].node_ids);
                    assert_eq!(request.output_storage, TensorBodyOutputStorage::KernelOwned);
                }
            } else if attempt == 1 {
                return Err(nxrt_ep_api::EpError::KernelFailed(
                    "second CPU region failed to compile".into(),
                ));
            }
            self.native.compile_host_region(request, leaf, pass_context)
        }
    }

    let weights = weights();
    let attempts = Arc::new(AtomicUsize::new(0));
    let cpu = CpuExecutionProvider::initialized_with_resources(Default::default())
        .unwrap()
        .with_host_region_compiler(Arc::new(CountedCompiler {
            native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), Default::default()),
            attempts: attempts.clone(),
            offers: None,
        }));
    let preparation =
        nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(Arc::new(
            nxrt_executor::WeightStoreInitializerResolver(weights.clone()),
        ));
    for (ops, preparation, reason) in [
        (
            ["Relu", "RandomUniformLike"],
            preparation.clone(),
            "is not covered",
        ),
        (
            ["Relu", "Abs"],
            preparation.clone().with_serializable_graph(),
            "not serializable",
        ),
    ] {
        let mut graph = build_chain(&ops);
        let error = cpu
            .optimize_graph(&mut graph, &preparation, None, Default::default())
            .unwrap_err();
        let nxrt_ir::graph_rewrite::OptimizerError::ProviderDeclined {
            reason: message, ..
        } = error
        else {
            panic!("expected an explicit CPU region decline, got {error}");
        };
        assert!(message.contains(reason), "{message}");
        assert_eq!(graph.nodes().len(), 2);
        assert!(
            graph
                .nodes()
                .values()
                .all(|node| !node.has_runtime_artifact())
        );
    }
    assert_eq!(attempts.load(Ordering::SeqCst), 0);

    // Each two-node region is schedulable alone, but each reads the other
    // region's unary result, so contracting both creates a cycle.
    let mut source = Graph::new();
    source.set_opset_import("", 29);
    let [x, a, b, c, d] = ["x", "a", "b", "c", "d"]
        .map(|name| source.create_named_value(name, DataType::Float32, static_shape([2])));
    source.add_input(x);
    source.add_output(c);
    source.add_output(d);
    let [a, b, c, d] = [
        ("Abs", vec![Some(x)], a),
        ("Neg", vec![Some(x)], b),
        ("Add", vec![Some(a), Some(b)], c),
        ("Sub", vec![Some(a), Some(b)], d),
    ]
    .map(|(op, inputs, output)| source.insert_node(Node::new(NodeId(0), op, inputs, vec![output])));
    let cache = source_view_cache(&source).unwrap();
    let view = nxrt_ir::GraphView::new(&source, &cache);
    let offer = |nodes: &[NodeId]| {
        let members: Vec<_> = nodes
            .iter()
            .map(|&node| view.node_index(node).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &members, |index| members.contains(&index))
    };
    let caller_bound = offer(&[a, c]);
    let cyclic_with_caller = offer(&[b, d]);
    for recover in [false, true] {
        let attempts = Arc::new(AtomicUsize::new(0));
        let mut offers = vec![cyclic_with_caller.clone()];
        if recover {
            offers.extend([offer(&[b]), offer(&[d])]);
        }
        let cpu = CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(CountedCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                attempts: attempts.clone(),
                offers: Some((caller_bound.clone(), offers)),
            }));
        let mut graph = source.clone();
        let result = cpu.optimize_graph(&mut graph, &preparation, None, Default::default());
        if recover {
            result.expect("later acyclic offers must complete the retained caller-bound region");
            assert_eq!(graph.num_nodes(), 3);
            assert!(
                graph
                    .nodes()
                    .values()
                    .all(|node| node.has_runtime_artifact())
            );
            assert_eq!(attempts.load(Ordering::SeqCst), 3);
        } else {
            let error = result.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("after rejecting cyclic CPU offers"),
                "{error}"
            );
            assert_eq!(graph.num_nodes(), 4);
            assert!(
                graph
                    .nodes()
                    .values()
                    .all(|node| !node.has_runtime_artifact())
            );
            assert_eq!(attempts.load(Ordering::SeqCst), 0);
        }
    }

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    for (name, op) in [("a", "Abs"), ("b", "Neg")] {
        let input = graph.create_named_value(name, DataType::Float32, static_shape([2]));
        let output =
            graph.create_named_value(format!("{name}_out"), DataType::Float32, static_shape([2]));
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    let error = cpu
        .optimize_graph(&mut graph, &preparation, None, Default::default())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("second CPU region failed to compile")
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
    assert_eq!(graph.nodes().len(), 2);
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| !node.has_runtime_artifact())
    );

    attempts.store(0, Ordering::SeqCst);
    let providers = crate::ExecutionProviderOrder::new(Arc::new(cpu))
        .then(crate::session_build::auto_detect_cpu_ep().unwrap());
    let mut strings = Graph::new();
    strings.set_opset_import("", 29);
    let input = strings.create_named_value("text", DataType::String, static_shape([1]));
    let output = strings.create_named_value("result", DataType::String, static_shape([1]));
    strings.add_input(input);
    strings.add_output(output);
    strings.insert_node(Node::new(
        NodeId(0),
        "StringConcat",
        vec![Some(input), Some(input)],
        vec![output],
    ));
    let mut fallback = crate::InferenceSession::builder()
        .model_graph(strings, weights.clone())
        .execution_providers(providers.clone())
        .build()
        .unwrap();
    let text = Tensor::from_strings(vec![1], vec!["coverage decline".into()]).unwrap();
    let outputs = fallback.run(&[("text", &text)]).unwrap();
    assert_eq!(
        outputs[0].as_strings().unwrap(),
        ["coverage declinecoverage decline"]
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 0);

    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(providers)
        .build();
    let Err(error) = result else {
        panic!("failure compiling an accepted region must not fall through to the next provider");
    };
    assert!(
        matches!(
            &error,
            SessionError::RegionBuild { provider, region, source: nxrt_ep_api::EpError::KernelFailed(message) }
                if provider == "cpu_ep" && region.contains("ai.onnx::Neg@29")
                    && message == "second CPU region failed to compile"
        ),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("second CPU region failed to compile"),
        "{error}"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
}

#[test]
fn compiled_root_keeps_the_selected_allocator_through_verify_and_teardown() {
    let audit = Arc::new(RegionAudit::default());
    let mut wrapper = AcceleratorEp::new(vec!["Relu"]);
    wrapper.device = DeviceId::cpu();
    wrapper.audit = Some(audit.clone());
    wrapper.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    let wrapper = Arc::new(wrapper);
    let owner: Arc<dyn ExecutionProvider> = wrapper.clone();
    let mut graph = build_chain(&["Relu"]);
    let y = graph.outputs()[0];
    graph.set_outputs(vec![y, graph.inputs()[0], y]);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(owner.clone())
        .build()
        .unwrap();
    assert!(session.exec.adopted_native_host_program());
    let allocator = session.host_tensor_allocator().unwrap();
    let before = audit.allocations.load(Ordering::Relaxed);
    let input = allocator.from_f32(&[4], &[-2., 3., -4., 1.]).unwrap();
    assert_eq!(audit.allocations.load(Ordering::Relaxed), before + 1);
    assert!(Arc::ptr_eq(allocator.provider(), &owner));
    session.enable_verify_sibling().unwrap();
    let verify = session.verify_exec.as_mut().unwrap();
    assert!(Arc::ptr_eq(verify.allocation_provider(), &owner));
    assert!(std::ptr::eq(verify.graph(), session.exec.graph()));
    assert!(verify.adopted_native_host_program());
    assert_ne!(verify.instance_id(), session.exec.instance_id());
    assert!(Arc::ptr_eq(
        verify
            .single()
            .unwrap()
            .host_tensor_allocator()
            .unwrap()
            .provider(),
        &owner
    ));
    let check = |outputs: &[Tensor]| {
        assert_eq!(outputs[0].to_vec_f32(), [0., 3., 0., 1.]);
        assert!(
            !Arc::ptr_eq(
                outputs[0].host_tensor_allocator().unwrap().provider(),
                &owner
            ),
            "the first output should retain the private producer's buffer"
        );
        assert_eq!(outputs[1].as_bytes(), input.as_bytes());
        assert_eq!(outputs[2].as_bytes(), outputs[0].as_bytes());
        assert_ne!(
            outputs[0].as_bytes().as_ptr(),
            outputs[2].as_bytes().as_ptr()
        );
        for index in [1, 2] {
            assert!(
                Arc::ptr_eq(
                    outputs[index].host_tensor_allocator().unwrap().provider(),
                    &owner
                ),
                "output copy {index} bypassed the session's Host allocator"
            );
        }
    };
    check(&verify.run(&[("x", &input)]).unwrap());
    check(&session.run(&[("x", &input)]).unwrap());
    check(
        &session
            .run_scoped_host_inputs(&[("x", input.borrow_host().unwrap())])
            .unwrap(),
    );
    drop(session);
    drop(allocator);
    let before = wrapper.frees.load(Ordering::Relaxed);
    drop(input);
    assert_eq!(wrapper.frees.load(Ordering::Relaxed), before + 1);
}

#[test]
fn selected_host_root_uses_provider_offer_without_concrete_type_dispatch() {
    let graph = build_chain(&["Relu"]);
    let probes = Arc::new(AtomicUsize::new(0));
    let mut wrapped = AcceleratorEp::new(vec!["Relu"]);
    wrapped.device = DeviceId::cpu();
    wrapped.host_root_probes = Some(probes.clone());
    let wrapped = Arc::new(wrapped);
    let builder = || crate::InferenceSession::builder().model_graph(graph.clone(), weights());
    let mut single = builder()
        .execution_provider(wrapped.clone())
        .build()
        .unwrap();
    assert!(single.exec.adopted_native_host_program());
    assert_eq!(probes.load(Ordering::Relaxed), 1);
    let order = crate::ExecutionProviderOrder::new(wrapped.clone())
        .then(accel_slot(1, vec!["Relu"]).provider);
    let mut ordered = builder()
        .execution_providers(order.clone())
        .build()
        .unwrap();
    assert!(ordered.exec.adopted_native_host_program());
    assert_eq!(probes.load(Ordering::Relaxed), 2);

    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for session in [&mut single, &mut ordered] {
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
    assert_eq!(
        *wrapped.host_root_rewrite_limits.lock().unwrap(),
        [(false, false); 2]
    );
    let mut failing = AcceleratorEp::new(vec!["Relu"]);
    failing.device = DeviceId::cpu();
    failing.host_root_probes = Some(probes.clone());
    failing.host_root_failure = Some("test root compilation failed");
    let Err(error) = builder().execution_provider(Arc::new(failing)).build() else {
        panic!("a failed Host root compilation must not retry ordinary execution");
    };
    assert!(error.to_string().contains("test root compilation failed"));
    assert_eq!(probes.load(Ordering::Relaxed), 3);
}

#[test]
fn ordered_terminal_fallback_uses_closed_host_root_without_reopening_placement() {
    let graph = build_chain(&["Relu"]);
    let requested_probes = Arc::new(AtomicUsize::new(0));
    let declined = || {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.compiled_regions_only = true;
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_root_probes = Some(requested_probes.clone());
        Arc::new(provider)
    };
    let order = crate::ExecutionProviderOrder::new(declined()).then(declined());
    let fallback_probes = Arc::new(AtomicUsize::new(0));
    let fallback = |failure| {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.device = DeviceId::cpu();
        provider.host_root_probes = Some(fallback_probes.clone());
        provider.host_root_failure = failure;
        Arc::new(provider)
    };

    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    {
        let configured: Arc<dyn ExecutionProvider> = fallback(None);
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(order.clone())
            .cpu_fallback_provider(configured.clone())
            .build()
            .unwrap();
        assert!(session.exec.adopted_native_host_program());
        assert!(Arc::ptr_eq(session.exec.allocation_provider(), &configured));
        session.enable_verify_sibling().unwrap();
        assert!(Arc::ptr_eq(
            session.verify_exec.as_ref().unwrap().allocation_provider(),
            &configured
        ));
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }

    let Err(error) = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        Some(fallback(Some("terminal Host compilation failed"))),
    ) else {
        panic!("an accepted terminal Host root must not retry ordinary execution");
    };
    assert!(
        error
            .to_string()
            .contains("terminal Host compilation failed")
    );
    assert_eq!(fallback_probes.load(Ordering::Relaxed), 2);
    assert_eq!(requested_probes.load(Ordering::Relaxed), 0);
}

#[test]
fn ordered_terminal_fallback_recovers_with_its_own_closed_cover() {
    let graph = build_chain(&["Neg", "Relu"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offers: Vec<_> = view
        .nodes()
        .map(|index| SourceRegionClaim::from_membership(&view, &[index], |node| node == index))
        .collect();
    let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
        .then(Arc::new(AcceleratorEp::new(vec![])));
    for heterogeneous in [false, true] {
        for (complete, compiles, rollback_fails) in [
            (true, true, false),
            (false, true, false),
            (true, false, false),
            (true, true, true),
            (false, true, true),
        ] {
            let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
            fallback.device = DeviceId::cpu();
            fallback.compiled_regions_only = true;
            fallback.legacy_optimizer_decline = Some("terminal fixture declined whole preparation");
            fallback.host_model_paths = Some(ModelPathLog::default());
            fallback.host_offers = Some(offers[..if complete { 2 } else { 1 }].to_vec());
            fallback.return_host_artifact = compiles;
            fallback.host_rollback_failure = rollback_fails;
            fallback.host_search_events = Some(Mutex::default());
            let fallback = Arc::new(fallback);
            let owner: Arc<dyn ExecutionProvider> = fallback.clone();
            let result = crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights(),
                order.clone(),
                false,
                heterogeneous,
                Some(owner.clone()),
                None,
                &OnnxLoadLimits::default(),
            );
            assert_eq!(
                fallback
                    .host_search_events
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .as_slice(),
                if complete {
                    &["offers"][..]
                } else {
                    &["offers", "whole decline"][..]
                },
            );
            let compiled = fallback.compiled_host_claims.lock().unwrap();
            if complete && compiles {
                let mut session = result.unwrap();
                let plan = &session.routing().unwrap().program.plan;
                assert!(plan.is_compiled_host_cover());
                assert_eq!(
                    plan.node_placement,
                    graph.nodes().keys().map(|id| (id, EpId(2))).collect()
                );
                assert!(plan.transfers.is_empty());
                assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
                assert_eq!(*compiled, offers);
                let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
                assert_eq!(
                    session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                    [1., 0., 3., 0.]
                );
            } else {
                let Err(error) = result else {
                    panic!("the terminal fallback was not admitted");
                };
                if rollback_fails {
                    assert!(
                        error
                            .to_string()
                            .contains("injected whole Host rollback failure"),
                        "{error}"
                    );
                    assert!(compiled.is_empty());
                } else if complete {
                    assert!(
                        error.to_string().contains("recorded model source path"),
                        "{error}"
                    );
                    assert_eq!(*compiled, offers[..1]);
                } else {
                    assert!(
                        error
                            .to_string()
                            .contains("terminal fixture declined whole preparation"),
                        "{error}"
                    );
                    assert!(compiled.is_empty());
                }
            }
        }
    }
}

#[test]
fn exclusive_host_placement_uses_declared_regions_without_leaf_admission() {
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
    let mut chosen = AcceleratorEp::new(vec![]);
    chosen.device = DeviceId::cpu();
    chosen.host_model_paths = Some(ModelPathLog::default());
    chosen.host_source_addresses = Some(Mutex::default());
    chosen.host_offers = Some(offers.clone());
    chosen.return_host_artifact = true;
    let chosen = Arc::new(chosen);
    let control = PlacementControl::new().require_exclusive(EpId(1));
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(chosen.clone()),
        )
        .placement_control(control.clone())
        .build()
        .unwrap();
    let saved = session.placement_plan().unwrap();
    assert!(saved.total_estimated_time.is_none());
    assert_eq!(saved.heterogeneous.partitions.len(), offers.len());
    let executed = session.heterogeneous_plan().unwrap();
    for (part, offer) in saved.heterogeneous.partitions.iter().zip(&offers) {
        assert_eq!(part.ep, EpId(1));
        assert_eq!(part.nodes, offer.node_ids);
        assert!(matches!(
            part.execution,
            PartitionExecution::CompiledHost(_)
        ));
    }
    assert!(std::ptr::eq(executed, &saved.heterogeneous));
    let source = saved.heterogeneous.legalized_graph.as_deref().unwrap();
    assert_eq!(
        *chosen
            .host_source_addresses
            .as_ref()
            .unwrap()
            .lock()
            .unwrap(),
        [std::ptr::from_ref(source).addr(); 3],
        "discovery and both Compiles must see the same saved graph",
    );
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let slots = [ProviderPlacement {
        ep: EpId(1),
        provider: chosen.clone(),
    }];
    let limits = OnnxLoadLimits::default();
    let error = saved
        .heterogeneous
        .clone()
        .into_session(&graph, &weights(), &slots, &limits)
        .and_then(|mut session| session.run(&[("x", &x)]))
        .expect_err("the saved offer must keep its discovery initializer store");
    assert!(
        error
            .to_string()
            .contains("initializer store from discovery"),
        "{error}"
    );
    let mut changed = saved.heterogeneous.clone();
    changed.legalized_graph = Some(Arc::new(graph.clone()));
    let error = changed
        .into_session(&graph, session.initializer_store(), &slots, &limits)
        .and_then(|mut session| session.run(&[("x", &x)]))
        .expect_err("a cloned source is not the selected claim snapshot");
    assert!(error.to_string().contains("discovery source"), "{error}");
    assert_eq!(*chosen.compiled_host_claims.lock().unwrap(), offers);
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );

    let mut budgeted = AcceleratorEp::new(vec!["Neg", "Relu"]);
    budgeted.device = DeviceId::cpu();
    let queries = ModelPathLog::default();
    budgeted.host_model_paths = Some(queries.clone());
    budgeted.host_offers = Some(offers);
    let error = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(budgeted)),
        )
        .placement_control(control.max_device_bytes(EpId(1), 0))
        .build()
        .err()
        .expect("declared regions must not bypass a finite placement ceiling");
    assert!(error.to_string().contains("exceeds its budget"), "{error}");
    assert!(queries.lock().unwrap().is_empty());
}

#[test]
fn exclusive_host_budget_checks_closed_offers_before_compilation() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, bias, first, second] = ["x", "bias", "first", "second"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![first, second]);
    graph.set_initializer(bias, inline_f32(&[4], &[1., 2., 3., 4.]));
    let offers = [first, second].map(|output| {
        let id = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(bias)],
            vec![output],
        ));
        SourceRegionClaim {
            node_ids: vec![id],
            input_values: vec![x, bias],
            output_values: vec![output],
            lowered_work: None,
        }
    });
    let mut chosen = AcceleratorEp::new(vec![]);
    chosen.device = DeviceId::cpu();
    chosen.compiled_regions_only = true;
    chosen.host_model_paths = Some(ModelPathLog::default());
    chosen.host_offers = Some(offers.to_vec());
    chosen.return_host_artifact = true;
    let chosen = Arc::new(chosen);
    let ep = EpId(1);
    let control = PlacementControl::new().require_exclusive(ep);
    let order = crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(chosen.clone());
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let discovery = chosen.host_model_paths.as_ref().unwrap();
    let before_discovery = discovery.lock().unwrap().len();
    for control in [
        control.clone().max_device_bytes(ep, 47),
        control.clone().max_device_bytes(ep, 48).phase_override(
            crate::PhaseKind::General,
            crate::PhasePlacementOverride {
                max_device_bytes: [(ep, 47)].into(),
                ..Default::default()
            },
        ),
    ] {
        let error = build(control)
            .err()
            .expect("an over-budget closed cover must not compile");
        let detail = error.to_string();
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("required Host assignment already exceeds")),
            "{detail}"
        );
        assert!(detail.contains("requires 48 bytes"), "{detail}");
        assert!(
            detail.contains("exceeds its budget of 47 bytes"),
            "{detail}"
        );
        assert!(chosen.compiled_host_claims.lock().unwrap().is_empty());
    }

    let weights = weights();
    let fallback = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    for nodes in [vec![offers[0].node_ids[0]], graph.nodes().keys().collect()] {
        if nodes.len() < graph.num_nodes()
            && !crate::session_build::hetero_placement_env_enabled(true)
        {
            continue;
        }
        let error = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(fallback.clone()).then(chosen.clone()),
            )
            .placement_control(
                PlacementControl::new()
                    .pin_region(
                        crate::RegionSelector::Nodes(nodes.into_iter().collect()),
                        ep,
                    )
                    .max_device_bytes(ep, 47),
            )
            .build()
            .err()
            .expect("even the required subset exceeds the modeled ceiling");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("required Host assignment already exceeds")
                    && placement_summary.contains("requires 48 bytes")
                    && placement_summary.contains("exceeds its budget of 47 bytes")),
            "{error}"
        );
    }
    assert_eq!(
        discovery.lock().unwrap().len(),
        before_discovery,
        "required ownership and phase ceilings must be checked before any Host offer"
    );
    assert!(chosen.compiled_host_claims.lock().unwrap().is_empty());

    let mut session = build(control.max_device_bytes(ep, 48))
        .expect("the exact budget covers one shared weight and the modeled peak activations");
    let report = session.placement_plan().unwrap();
    assert!(report.heterogeneous.is_compiled_host_cover());
    assert!(report.heterogeneous.transfers.is_empty());
    let usage = report
        .ep_summaries
        .iter()
        .find(|usage| usage.ep == ep)
        .unwrap();
    assert_eq!(usage.assigned_weight_bytes, 16);
    assert_eq!(usage.assigned_activation_bytes, 32);
    assert_eq!(usage.node_count, 2);
    assert_eq!(usage.partition_count, 2);
    assert_eq!(usage.spilled_partition_count, 0);
    assert!(report.partitions.iter().all(|region| {
        region.weight_bytes == 16
            && region.activation_bytes == 32
            && region.rationale == crate::PlacementRationale::ExclusiveRequirement
    }));
    assert_eq!(usage.budget_bytes, Some(48));
    assert_eq!(*chosen.compiled_host_claims.lock().unwrap(), offers);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for output in session.run(&[("x", &input)]).unwrap() {
        assert_eq!(output.to_vec_f32(), [0., 4., 0., 8.]);
    }

    // The same owner is fixed without an explicit exclusivity request when
    // it is the only provider. Its modeled budget is not a shared allocator.
    let before = discovery.lock().unwrap().len();
    let build_sole = |ceiling| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_provider(chosen.clone())
            .placement_control(PlacementControl::new().max_device_bytes(EpId(0), ceiling))
            .build()
    };
    let Err(error) = build_sole(47) else {
        panic!("an over-budget sole Host cover must not compile");
    };
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("required Host assignment already exceeds")
                && placement_summary.contains("requires 48 bytes")
                && placement_summary.contains("exceeds its budget of 47 bytes")),
        "{error}"
    );
    assert_eq!(discovery.lock().unwrap().len(), before);
    assert_eq!(
        chosen.compiled_host_claims.lock().unwrap().len(),
        offers.len()
    );

    let mut sole = build_sole(48).expect("the sole Host cover fits at the modeled ceiling");
    let report = sole.placement_plan().unwrap();
    assert!(report.heterogeneous.is_compiled_host_cover());
    assert!(report.heterogeneous.transfers.is_empty());
    assert_eq!(report.ep_summaries[0].assigned_weight_bytes, 16);
    assert_eq!(report.ep_summaries[0].budget_bytes, Some(48));
    assert_eq!(
        chosen.compiled_host_claims.lock().unwrap().len(),
        2 * offers.len()
    );
    for output in sole.run(&[("x", &input)]).unwrap() {
        assert_eq!(output.to_vec_f32(), [0., 4., 0., 8.]);
    }

    // The pin fits on its own; owning the unpinned node requires another
    // initializer, and exclusivity rules out spilling that node.
    let mut graph = graph;
    let mut offers = offers;
    let other_bias = graph.create_named_value("other_bias", DataType::Float32, static_shape([4]));
    graph.set_initializer(other_bias, inline_f32(&[4], &[4., 3., 2., 1.]));
    graph.set_node_inputs(offers[1].node_ids[0], vec![Some(x), Some(other_bias)]);
    offers[1].input_values[1] = other_bias;
    for exclusive_first in [false, true] {
        let mut exclusive = AcceleratorEp::new(vec!["Add"]);
        exclusive.device = DeviceId::cpu();
        exclusive.exclusive_host = true;
        exclusive.compiled_regions_only = true;
        let discovery = ModelPathLog::default();
        exclusive.host_model_paths = Some(discovery.clone());
        exclusive.host_offers = Some(offers.to_vec());
        exclusive.return_host_artifact = true;
        let exclusive = Arc::new(exclusive);
        let owner: Arc<dyn ExecutionProvider> = exclusive.clone();
        let order = if exclusive_first {
            crate::ExecutionProviderOrder::new(exclusive.clone()).then(fallback.clone())
        } else {
            crate::ExecutionProviderOrder::new(fallback.clone()).then(exclusive.clone())
        };
        let ep = EpId(u32::from(!exclusive_first));
        let partial_pin = PlacementControl::new().pin_region(
            crate::RegionSelector::Nodes([offers[0].node_ids[0]].into()),
            ep,
        );
        let build_pinned = |ceiling| {
            crate::InferenceSession::builder()
                .model_graph(graph.clone(), weights.clone())
                .execution_providers(order.clone())
                .placement_control(partial_pin.clone().max_device_bytes(ep, ceiling))
                .build()
        };
        let Err(error) = build_pinned(63) else {
            panic!("an exclusive pin must not bypass the owner's ceiling");
        };
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("required Host assignment already exceeds")
                    && placement_summary.contains("requires 64 bytes")
                    && placement_summary.contains("exceeds its budget of 63 bytes")),
            "{error}"
        );
        assert!(discovery.lock().unwrap().is_empty());
        assert!(exclusive.compiled_host_claims.lock().unwrap().is_empty());

        let mut pinned =
            build_pinned(64).expect("a partial pin fixes the complete exclusive cover");
        let report = pinned.placement_plan().unwrap();
        assert!(report.heterogeneous.is_compiled_host_cover());
        assert_eq!(
            report.heterogeneous.node_placement,
            graph.nodes().keys().map(|id| (id, ep)).collect()
        );
        assert!(report.heterogeneous.transfers.is_empty());
        assert!(Arc::ptr_eq(pinned.exec.allocation_provider(), &owner));
        assert_eq!(*exclusive.compiled_host_claims.lock().unwrap(), offers);
        let outputs = pinned.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [0., 4., 0., 8.]);
        assert_eq!(outputs[1].to_vec_f32(), [3., 5., -1., 5.]);

        if exclusive_first {
            let mut other = AcceleratorEp::new(vec!["Add"]);
            other.device = DeviceId::cpu();
            other.compiled_regions_only = true;
            let other_discovery = ModelPathLog::default();
            other.host_model_paths = Some(other_discovery.clone());
            other.host_offers = Some(offers.to_vec());
            let order = crate::ExecutionProviderOrder::new(owner.clone())
                .then(Arc::new(other))
                .then(cpu_slot(2).provider);
            let build = |control| {
                crate::InferenceSession::builder()
                    .model_graph(graph.clone(), weights.clone())
                    .execution_providers(order.clone())
                    .placement_control(control)
                    .build()
            };
            let before = discovery.lock().unwrap().len();
            let budget = PlacementControl::new().max_device_bytes(EpId(0), 64);
            let Err(error) = build(budget.clone().pin_region(
                crate::RegionSelector::Nodes(graph.nodes().keys().collect()),
                EpId(1),
            )) else {
                panic!("a different owner cannot use the allocator's budget exception");
            };
            assert!(
                error
                    .to_string()
                    .contains("cannot satisfy PlacementControl::pin_region")
                    && error.to_string().contains("EpId(1)"),
                "{error}"
            );
            let legacy = build(budget).expect("keep the standalone competitor");
            let report = legacy.placement_plan().unwrap();
            assert!(!report.heterogeneous.is_compiled_host_cover());
            assert!(
                report
                    .heterogeneous
                    .node_placement
                    .values()
                    .all(|&owner| owner == EpId(2))
            );
            assert_eq!(discovery.lock().unwrap().len(), before);
            assert!(other_discovery.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn fixed_host_cover_ignores_only_the_excluded_cpu_modeled_ceiling() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};

    let graph = build_chain(&["Neg", "Relu"]);
    let mut owner = AcceleratorEp::new(vec!["Neg", "Relu"]);
    owner.device = DeviceId::cpu();
    owner.compiled_regions_only = true;
    let discovery = ModelPathLog::default();
    owner.host_model_paths = Some(discovery.clone());
    owner.return_host_artifact = true;
    owner.host_offers = Some(
        graph
            .nodes()
            .values()
            .map(|node| SourceRegionClaim {
                node_ids: vec![node.id()],
                input_values: node.input_values().collect(),
                output_values: node.output_values().collect(),
                lowered_work: None,
            })
            .collect(),
    );
    let owner: Arc<dyn ExecutionProvider> = Arc::new(owner);
    let build = |excluded, ceiling| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(crate::ExecutionProviderOrder::new(excluded).then(owner.clone()))
            .placement_control(
                PlacementControl::new()
                    .exclude_ep(EpId(0))
                    .max_device_bytes(EpId(0), 0)
                    .max_device_bytes(EpId(1), ceiling),
            )
            .build()
    };
    let ordinary = cpu_slot(0).provider;
    let Err(error) = build(ordinary.clone(), 31) else {
        panic!("excluding the first CPU must not waive the fixed owner's ceiling");
    };
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("EpId(1)")
                && placement_summary.contains("requires 32 bytes")
                && placement_summary.contains("exceeds its budget of 31 bytes")),
        "{error}"
    );
    assert!(discovery.lock().unwrap().is_empty());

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
    let governed = Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap());
    assert!(matches!(
        build(governed, 32),
        Err(SessionError::UnsupportedOp { .. })
    ));
    assert!(discovery.lock().unwrap().is_empty());

    let mut session = build(ordinary, 32)
        .expect("the excluded CPU's modeled ceiling does not constrain the fixed Host cover");
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert!(plan.transfers.is_empty());
    assert_eq!(
        plan.node_placement,
        graph.nodes().keys().map(|id| (id, EpId(1))).collect()
    );
    assert!(Arc::ptr_eq(session.exec.allocation_provider(), &owner));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn exclusive_host_placement_reports_only_lowered_work_matching_compile_policy() {
    let graph = build_chain(&["Neg", "Relu"]);
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile);
    for (tail_work, total_micros) in [(Some(57), Some(180)), (None, None)] {
        let bytes = [Some(123), tail_work];
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.return_host_artifact = true;
        provider.host_offers = Some(
            graph
                .nodes()
                .iter()
                .zip(bytes)
                .map(|((id, node), work)| SourceRegionClaim {
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    lowered_work: work.map(|bytes| {
                        Arc::from([KernelStructure::from_bytes(bytes)
                            .with_flops(0)
                            .with_launch_count(0)])
                    }),
                })
                .collect(),
        );
        let session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(provider)),
            )
            .placement_cost_model(model.clone())
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build()
            .unwrap();
        let plan = session.placement_plan().unwrap();
        assert!(plan.heterogeneous.is_compiled_host_cover());
        assert_eq!(
            plan.partitions
                .iter()
                .map(|record| record.estimated_compute_cost)
                .collect::<Vec<_>>(),
            bytes.map(|work| work
                .map(|bytes| PlacementCost::lower_bound(Duration::from_micros(bytes), bytes))),
            "tail work {tail_work:?}"
        );
        assert_eq!(
            plan.total_estimated_time,
            total_micros.map(Duration::from_micros),
            "tail work {tail_work:?}"
        );
        assert!(plan.has_lower_bound_estimates);
    }
}

#[test]
fn exclusive_host_placement_applies_a_phase_pin_without_splitting_an_offer() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let compiler = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let control = PlacementControl::new()
        .require_exclusive(EpId(1))
        .phase_override(
            crate::PhaseKind::General,
            crate::PhasePlacementOverride {
                pinned_regions: vec![(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1))],
                ..Default::default()
            },
        );
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(compiler),
        )
        .placement_control(control)
        .build()
        .unwrap();
    let plan = session.placement_plan().unwrap();
    let [region] = plan.heterogeneous.partitions.as_slice() else {
        panic!("a pin to the exclusive provider must not split its complete offer");
    };
    assert_eq!(region.ep, EpId(1));
    assert_eq!(region.nodes, nodes);
    assert!(matches!(
        region.execution,
        PartitionExecution::CompiledHost(_)
    ));
    assert!(matches!(
        &plan.partitions[0].rationale,
        crate::PlacementRationale::PinnedByCaller { selector } if selector == "Nodes(1 nodes)"
    ));
    assert!(plan.partitions[0].estimated_compute_cost.is_none());

    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn exclusive_host_placement_checks_pins_before_trying_an_incomplete_cover() {
    let graph = build_chain(&["Neg", "Relu"]);
    let [neg, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let node = graph.node(neg);
    let queries = ModelPathLog::default();
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(queries.clone());
    provider.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![neg],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: None,
    }]);
    let providers =
        crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(provider));
    let build = |node, ep| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(providers.clone())
            .placement_control(
                PlacementControl::new()
                    .require_exclusive(EpId(1))
                    .pin_region(crate::RegionSelector::Nodes([node].into()), ep),
            )
            .build()
    };
    for (node, ep, reason) in [
        (NodeId(relu.0 + 1), EpId(1), "stale or missing node"),
        (neg, EpId(0), "while require_exclusive demands EpId(1)"),
    ] {
        let error = build(node, ep)
            .err()
            .expect("an invalid pin must not reach offer discovery");
        assert!(error.to_string().contains(reason), "{error}");
        assert!(queries.lock().unwrap().is_empty());
    }

    let mut session = build(neg, EpId(1)).unwrap();
    assert_eq!(queries.lock().unwrap().len(), 1);
    let plan = session.placement_plan().unwrap();
    assert!(!plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(plan.heterogeneous.node_placement[&neg], EpId(1));
    assert_eq!(plan.heterogeneous.node_placement[&relu], EpId(1));
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn fully_pinned_mixed_host_placement_uses_closed_offers_and_prices_the_real_copy() {
    use nxrt_memory_governor::{
        HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
    };

    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let offered = |id, bytes| {
        let node = graph.node(id);
        SourceRegionClaim {
            node_ids: vec![id],
            input_values: node.input_values().collect(),
            output_values: node.output_values().collect(),
            lowered_work: Some(Arc::from([KernelStructure::from_bytes(bytes)
                .with_flops(0)
                .with_launch_count(0)])),
        }
    };
    let neg = offered(nodes[0], 123);
    let expensive_neg = offered(nodes[0], 300);
    let relu = offered(nodes[1], 57);
    let whole = SourceRegionClaim {
        node_ids: nodes.clone(),
        input_values: graph.inputs().to_vec(),
        output_values: graph.outputs().to_vec(),
        lowered_work: None,
    };
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile.clone());
    model.set_transfer_profile(
        DeviceKey::cpu(),
        DeviceKey::cpu(),
        TransferProfile {
            latency_base: Some(Duration::from_micros(3)),
            pageable_bandwidth: Some(1.0e6),
            ..Default::default()
        },
    );
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    for (complete, governed_owner, fail_compile) in [
        (true, false, false),
        (false, false, false),
        (true, true, false),
        (true, false, true),
    ] {
        let compiled = complete && enabled && !governed_owner;
        let provider = |op, offers, fail: bool| {
            let mut provider = AcceleratorEp::new(if compiled && !fail_compile {
                vec![]
            } else {
                vec![op]
            });
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(offers);
            provider.return_host_artifact = !fail;
            provider.hardware_profile = Some(
                EpHardwareProfile::from_device_profile(profile.clone())
                    .with_dispatch_overhead(Duration::ZERO),
            );
            provider.host_work_failure = Some("work was requested for an incompatible offer");
            Arc::new(provider)
        };
        let unused = provider("Relu", vec![whole.clone()], false);
        let first = provider(
            "Neg",
            vec![whole.clone(), expensive_neg.clone(), neg.clone()],
            false,
        );
        let mut crossing = whole.clone();
        crossing.output_values.clear();
        let mut second = provider("Relu", vec![crossing], fail_compile);
        if complete {
            Arc::get_mut(&mut second).unwrap().host_retained_offers = Some(vec![relu.clone()]);
        }
        let owner: Arc<dyn ExecutionProvider> = if governed_owner {
            let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                nxrt_memory_api::DeviceKey::HOST,
                0,
                1 << 20,
                0,
            )));
            let pool = HostWorkspacePool::governed(&ProcessMemoryManager::new().unwrap(), governor)
                .unwrap();
            let memory = nxrt_ep_cpu::CpuMemoryResources::default()
                .with_workspace_pool(pool)
                .unwrap();
            Arc::new(CpuExecutionProvider::initialized_with_resources(memory).unwrap())
        } else {
            unused.clone()
        };
        let control = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
            .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(2));
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(owner)
                    .then(first.clone())
                    .then(second.clone()),
            )
            .placement_cost_model(model.clone())
            .placement_control(control)
            .build();
        if compiled && fail_compile {
            let error = result
                .err()
                .expect("a failed selected Compile must not retry with leaf kernels");
            assert!(
                matches!(
                    &error,
                    SessionError::RegionBuild { provider, region, source: nxrt_ep_api::EpError::KernelFailed(message) }
                        if provider == "accel_ep" && region.contains("ai.onnx::Relu@29")
                            && message == "recorded model source path"
                ),
                "{error}"
            );
            assert_eq!(
                first.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&neg)
            );
            assert_eq!(
                second.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&relu)
            );
            continue;
        }
        let mut session = result.unwrap();
        let saved = session.placement_plan().unwrap();
        assert_eq!(saved.heterogeneous.is_compiled_host_cover(), compiled);
        assert_eq!(saved.heterogeneous.node_placement[&nodes[0]], EpId(1));
        assert_eq!(saved.heterogeneous.node_placement[&nodes[1]], EpId(2));
        assert_eq!(saved.heterogeneous.transfers.len(), 1);
        assert!(
            unused
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .is_empty()
        );
        if compiled {
            assert_eq!(
                first.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&neg)
            );
            assert_eq!(
                second.compiled_host_claims.lock().unwrap().as_slice(),
                std::slice::from_ref(&relu)
            );
            assert_eq!(
                second
                    .host_model_paths
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .len(),
                3
            );
            assert_eq!(
                saved.partitions[1].estimated_transfer_in_cost,
                Some(PlacementCost::estimate(Duration::from_micros(19), 16))
            );
            assert_eq!(saved.total_estimated_time, Some(Duration::from_micros(199)));
            assert!(!saved.has_lower_bound_estimates);
        } else {
            assert!(first.compiled_host_claims.lock().unwrap().is_empty());
            assert!(second.compiled_host_claims.lock().unwrap().is_empty());
            assert_eq!(
                first
                    .host_model_paths
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .len(),
                usize::from(enabled && !governed_owner),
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
fn pinned_host_placement_does_not_estimate_offers_after_an_unpriced_winner() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let mut offers: Vec<_> = members
        .iter()
        .map(|&id| SourceRegionClaim::from_membership(&view, &[id], |n| n == id))
        .collect();
    offers.push(SourceRegionClaim::from_membership(&view, &members, |_| {
        true
    }));

    let mut provider = AcceleratorEp::new(vec![]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    provider.host_offers = Some(offers);
    provider.host_work_failure = Some("unvisited whole alternative was estimated");
    provider.host_work_failure_for = Some(nodes.clone());
    provider.return_host_artifact = true;
    let provider = Arc::new(provider);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_provider(provider.clone())
        .placement_control(PlacementControl::new().pin_region(
            crate::RegionSelector::Nodes(nodes.iter().copied().collect()),
            EpId(0),
        ))
        .build()
        .unwrap();
    let plan = session.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(plan.heterogeneous.partitions.len(), 2);
    assert!(plan.total_estimated_time.is_none());
    assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 2);
    let compiled = provider.compiled_host_claims.lock().unwrap();
    assert_eq!(compiled.len(), 2);
    assert_eq!(compiled[0].node_ids, nodes[..1]);
    assert_eq!(compiled[1].node_ids, nodes[1..]);
    drop(compiled);
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn pinned_host_placement_reports_deferred_work_and_propagates_reached_work_errors() {
    let graph = build_chain(&["Relu"]);
    let node = graph.topological_order().unwrap()[0];
    let mut profile = DeviceProfile::new("deferred pinned Host work");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    let mut model = PlacementCostModel::new();
    model.set_device_profile(DeviceKey::cpu(), profile.clone());
    for failure in [None, Some("work estimation failed for the reached offer")] {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_work_failure = failure;
        provider.host_required_work = Some(Arc::from([KernelStructure::from_bytes(16)
            .with_flops(0)
            .with_launch_count(0)]));
        provider.hardware_profile = Some(
            EpHardwareProfile::from_device_profile(profile.clone())
                .with_dispatch_overhead(Duration::ZERO),
        );
        provider.return_host_artifact = true;
        let provider = Arc::new(provider);
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(provider.clone())
            .placement_cost_model(model.clone())
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([node].into()), EpId(0)),
            )
            .build();
        assert_eq!(provider.host_work_queries.load(Ordering::Relaxed), 1);
        let compiled = provider.compiled_host_claims.lock().unwrap();
        if let Some(message) = failure {
            let Err(error) = result else {
                panic!("a reached work error must not retry legacy placement");
            };
            assert!(matches!(
                error,
                SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(actual)) if actual == message
            ));
            assert!(compiled.is_empty());
        } else {
            let session = result.unwrap();
            let plan = session.placement_plan().unwrap();
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(plan.total_estimated_time, Some(Duration::from_micros(16)));
            assert!(!plan.has_lower_bound_estimates);
            assert_eq!(compiled.len(), 1);
            assert_eq!(
                compiled[0].lowered_work.as_deref().unwrap()[0].bytes_moved,
                16
            );
        }
    }
}

#[test]
fn partially_pinned_host_placement_keeps_unpinned_work_open_to_compatible_offers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let mut profile = DeviceProfile::new("calibrated Host memory");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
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
    let enabled = crate::session_build::hetero_placement_env_enabled(true);
    for (limit_cheap, exclude_legacy, unclosed) in [
        (false, true, false),
        (true, true, false),
        (false, false, false),
        (false, true, true),
    ] {
        let compiled = enabled && exclude_legacy && !unclosed;
        let make_offer = |id, bytes: Option<u64>, closed: bool| {
            let node = graph.node(id);
            SourceRegionClaim {
                node_ids: vec![id],
                input_values: node.input_values().collect(),
                output_values: if closed {
                    node.output_values().collect()
                } else {
                    vec![]
                },
                lowered_work: bytes.map(|bytes| {
                    Arc::from([KernelStructure::from_bytes(bytes)
                        .with_flops(0)
                        .with_launch_count(0)])
                }),
            }
        };
        let provider = |ops, offers, limited| {
            let mut provider = AcceleratorEp::new(if compiled { vec![] } else { ops });
            let hw = EpHardwareProfile::from_device_profile(profile.clone())
                .with_dispatch_overhead(Duration::ZERO);
            provider.hardware_profile = Some(if limited {
                hw.with_max_tensor_rank(0)
            } else {
                hw
            });
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.return_host_artifact = true;
            provider.host_work_failure = Some("work requested before the required coverage proof");
            provider.host_offers = Some(offers);
            Arc::new(provider)
        };
        let neg = provider(
            vec!["Neg", "Relu"],
            vec![
                make_offer(nodes[0], Some(50), true),
                make_offer(nodes[1], Some(300), true),
            ],
            false,
        );
        let expensive = provider(
            vec!["Relu"],
            vec![make_offer(nodes[1], (!unclosed).then_some(100), true)],
            false,
        );
        let cheap = provider(
            vec!["Relu"],
            vec![make_offer(
                nodes[1],
                (!limit_cheap && !unclosed).then_some(5),
                !unclosed,
            )],
            limit_cheap,
        );
        let legacy = cpu_slot(3).provider;
        let mut control = PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0));
        if exclude_legacy {
            control = control.exclude_ep(EpId(3));
        }
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(neg.clone())
                    .then(expensive.clone())
                    .then(cheap.clone())
                    .then(legacy),
            )
            .placement_cost_model(model.clone())
            .placement_control(control)
            .build()
            .unwrap();
        let plan = session.placement_plan().unwrap();
        assert_eq!(plan.heterogeneous.is_compiled_host_cover(), compiled);
        assert_eq!(plan.heterogeneous.node_placement[&nodes[0]], EpId(0));
        if compiled {
            let (winner, micros) = if limit_cheap {
                (EpId(1), 169)
            } else {
                (EpId(2), 74)
            };
            assert_eq!(plan.heterogeneous.node_placement[&nodes[1]], winner);
            assert!(plan.selected_by_region_cost);
            assert!(matches!(
                plan.partitions[0].rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ));
            assert_eq!(
                plan.partitions[1].rationale,
                crate::PlacementRationale::CheaperRegionCover
            );
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
            assert_eq!(
                expensive.compiled_host_claims.lock().unwrap().len(),
                usize::from(limit_cheap)
            );
            assert_eq!(
                cheap.compiled_host_claims.lock().unwrap().len(),
                usize::from(!limit_cheap)
            );
        } else {
            for provider in [neg, expensive, cheap] {
                assert_eq!(
                    provider
                        .host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    usize::from(enabled && (!exclude_legacy || unclosed))
                );
                assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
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
fn partially_pinned_host_placement_keeps_pinned_regions_intact() {
    let graph = build_chain(&["Neg", "Abs", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let members: Vec<_> = view.nodes().collect();
    let offer = |members: &[nxrt_ir::NodeIndex], bytes| {
        let mut offer =
            SourceRegionClaim::from_membership(&view, members, |n| members.contains(&n));
        offer.lowered_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
            .with_flops(0)
            .with_launch_count(0)]));
        offer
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
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for (pinned, independent, priced, compile_only, cost_requested, can_compare) in [
        (true, true, true, false, true, true),
        (true, false, true, false, true, false),
        (false, true, true, false, true, false),
        (true, true, false, false, true, false),
        (true, false, false, true, true, true),
        (true, false, false, true, false, true),
    ] {
        let pin_count = if compile_only { 1 } else { 2 };
        let control = PlacementControl::new().pin_region(
            crate::RegionSelector::Nodes(nodes[..pin_count].iter().copied().collect()),
            EpId(0),
        );
        let provider = |offers, compile_only| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(offers);
            provider.compiled_regions_only = compile_only;
            provider.host_work_failure =
                (!cost_requested).then_some("priority-only placement requested lowered work");
            Arc::new(provider)
        };
        let prefix = if pinned { &members[..2] } else { &members };
        let mut prefix = offer(prefix, 40);
        if !priced {
            prefix.lowered_work = None;
        }
        let mut primary_offers = vec![prefix];
        if independent {
            primary_offers.push(offer(&members[2..], 100));
        }
        let first = provider(primary_offers, compile_only);
        let second = provider(vec![offer(&members[2..], 5)], false);
        let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut planner = PlacementPlanner::new(vec![
            EpCandidate::new(EpId(0), first.clone(), hardware.clone()),
            EpCandidate::new(EpId(1), second.clone(), hardware.clone()),
        ])
        .with_control(control);
        if cost_requested {
            planner = planner.with_cost_model(model.clone());
        }
        let plan = planner.plan(&graph, Some(&weights), &limits);
        if can_compare && crate::session_build::hetero_placement_env_enabled(true) {
            let plan = plan.expect("the closed pinned region leaves unpinned alternatives open");
            let [prefix, tail] = plan.heterogeneous.partitions.as_slice() else {
                panic!("expected the pinned region and the selected unpinned offer");
            };
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(prefix.nodes, nodes[..2]);
            assert_eq!(prefix.ep, EpId(0));
            assert_eq!(tail.nodes, nodes[2..]);
            assert_eq!(tail.ep, EpId(1));
            assert_eq!(plan.heterogeneous.transfers.len(), 1);
            assert_eq!(
                plan.total_estimated_time,
                priced.then_some(Duration::from_micros(64))
            );
            assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
        } else if compile_only {
            assert!(
                matches!(plan, Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                    if placement_summary.contains("no compatible closed Host offer")
                        && placement_summary.contains("ai.onnx::Relu"))
            );
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
        }
        assert!(first.compiled_host_claims.lock().unwrap().is_empty());
        assert!(second.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn compile_only_host_pin_can_use_an_ordinary_native_cpu_registration() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let compiles = Arc::new(AtomicUsize::new(0));
    let head = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Neg",
                requires_retained: false,
                compiled: compiles.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let cpu = cpu_slot(0).provider;
    assert!(cpu.host_region_compiler().is_none());
    let extra_cpu = cpu_slot(1).provider;
    let mut optional = AcceleratorEp::new(vec!["Neg", "Relu"]);
    optional.device = DeviceId::cpu();
    let optional = Arc::new(optional);
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu.clone())
                .then(extra_cpu)
                .then(head.clone())
                .then(optional),
        )
        .placement_control(
            PlacementControl::new()
                .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(2)),
        )
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            result.is_err(),
            "the pinned provider cannot cover Relu alone"
        );
        assert_eq!(compiles.load(Ordering::SeqCst), 0);
        return;
    }
    let mut session = result.expect("the CPU registration can compile the region left by the pin");
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(nodes[0], EpId(2)), (nodes[1], EpId(0))])
    );
    assert_eq!(plan.transfers.len(), 1);
    assert!(std::ptr::eq(session.exec.memory_owner(), cpu.as_ref()));
    assert_eq!(plan.host_compiler_forks.len(), 1);
    assert_eq!(plan.host_compiler_forks[0].ep, EpId(0));
    assert!(cpu.host_region_compiler().is_none());
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    let planner = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), cpu.clone()),
        EpCandidate::from_provider(EpId(2), head.clone()),
    ]);
    assert!(planner.lowered_cover_cost(&graph, plan).is_ok());
    let replacement = cpu_slot(0);
    let stale_planner = PlacementPlanner::new(vec![
        EpCandidate::from_provider(EpId(0), replacement.provider.clone()),
        EpCandidate::from_provider(EpId(2), head.clone()),
    ]);
    let stale = "Host compiler fork on EpId(0) lost its original registration";
    let error = stale_planner.lowered_cover_cost(&graph, plan).unwrap_err();
    assert!(error.to_string().contains(stale), "{error}");
    let error = SessionPlan::build(
        plan.clone(),
        &graph,
        &weights,
        &[
            ProviderPlacement {
                ep: EpId(2),
                provider: head,
            },
            replacement,
        ],
        &cpu,
        None,
        &limits,
    )
    .err()
    .expect("another CPU at the same EpId cannot use the bound compiler");
    assert!(error.to_string().contains(stale), "{error}");
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
pub(super) fn authored_compile_only_host_pin_can_use_an_ordinary_native_cpu() {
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
    let head = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                op: "Unsqueeze",
                requires_retained: false,
                compiled: compiled.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let cpu = cpu_slot(0).provider;
    let build = |source: &Graph, control| {
        crate::InferenceSession::builder()
            .model_graph(source.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(cpu.clone()).then(head.clone()))
            .placement_control(control)
            .build()
    };
    let shadowed = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([expand].into()), EpId(1))
        .phase_override(
            crate::PhaseKind::General,
            crate::PhasePlacementOverride {
                pinned_regions: vec![(
                    crate::RegionSelector::TopologicalSlice { start: 0, end: 1 },
                    EpId(0),
                )],
                ..Default::default()
            },
        );
    let mut shadowed = build(&graph, shadowed).expect("the effective pin is to the ordinary CPU");
    assert!(
        !shadowed
            .placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover()
    );
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
    let input = Tensor::from_f32(&[2], &[-2., 3.]).unwrap();
    assert_eq!(
        shadowed.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., 3.]
    );
    let unmatched = PlacementControl::new().pin_region(
        crate::RegionSelector::Workload(nxrt_cost_model::WorkloadClass::General),
        EpId(1),
    );
    let mut unmatched =
        build(&graph, unmatched).expect("an unmatched workload pin keeps ordinary placement");
    assert!(
        !unmatched
            .placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover()
    );
    assert_eq!(
        unmatched.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., 3.]
    );
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
    for (index, selector) in [
        crate::RegionSelector::Workload(nxrt_cost_model::WorkloadClass::ElementwiseOrNorm),
        crate::RegionSelector::TopologicalSlice { start: 0, end: 1 },
        crate::RegionSelector::ValueRegion(x),
        crate::RegionSelector::Nodes([expand].into()),
    ]
    .into_iter()
    .enumerate()
    {
        let workload = matches!(selector, crate::RegionSelector::Workload(_));
        let mut source = graph.clone();
        // Only Unsqueeze is elementwise here. Relu would match the same pin.
        if workload {
            source.node_mut(relu).set_op_type("Identity");
        }
        let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let result = build(
            &source,
            PlacementControl::new().pin_region(selector, EpId(1)),
        );
        if !crate::session_build::hetero_placement_env_enabled(true) {
            let error = result
                .err()
                .expect("the pinned Host cannot cover the second operator");
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("no compatible closed Host offer")
                    && placement_summary.contains(if workload { "ai.onnx::Identity" } else { "ai.onnx::Relu" })),
                "{error}"
            );
            assert_eq!(compiled.load(Ordering::SeqCst), 0);
            continue;
        }
        let mut session = result.expect("the requested Host pin requires a compiled split");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(expand, EpId(1)), (relu, EpId(0))])
        );
        assert_eq!(plan.transfers.len(), 1);
        assert!(Arc::ptr_eq(session.exec.allocation_provider(), &cpu));
        assert_eq!(session.graph().opset_import(""), Some(11));
        assert!(
            matches!(session.graph().node(expand).attr("axes"), Some(Attribute::Ints(axes)) if axes == &[0])
        );
        assert_eq!(session.graph().node(expand).inputs(), &[Some(x)]);
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        assert_eq!(compiled.load(Ordering::SeqCst), index + 1);
        let outputs = session.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].shape, [1, 2]);
        assert_eq!(
            outputs[0].to_vec_f32(),
            [if workload { -2. } else { 0. }, 3.]
        );
    }
}
