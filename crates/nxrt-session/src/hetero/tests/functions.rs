use super::*;

#[test]
fn dormant_function_catalog_does_not_trigger_leaf_legalization() {
    let mut graph = build_chain(&["Neg", "Relu"]);
    graph.set_opset_import("custom.domain", 1);
    graph.model_functions = kept_fused_add_relu_graph(true).model_functions;
    let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
    let probes = ProbeLog::default();
    provider.probes = Some(probes.clone());
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(provider),
    }];
    let limits = OnnxLoadLimits::default();
    let (source, changed) =
        nxrt_executor::legalize_for_placement(&graph, &providers, &limits, executor_owns_node)
            .unwrap();
    assert!(!changed);
    assert_eq!(source.model_functions.len(), 2);
    assert!(probes.lock().unwrap().is_empty());

    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(graph.num_nodes()).unwrap(),
        ..limits
    };
    assert!(matches!(
        nxrt_executor::legalize_for_placement(&graph, &providers, &limited, executor_owns_node),
        Err(nxrt_executor::PreparationError::Load(
            nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                ..
            }
        ))
    ));
}

#[test]
fn dormant_function_catalog_keeps_compile_only_regions_eligible() {
    let mut graph = build_chain(&["Neg", "Relu"]);
    graph.set_opset_import("custom.domain", 1);
    graph.model_functions = kept_fused_add_relu_graph(true).model_functions;
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                .then(linked_compile_only_cpu(&weights, limits)),
        )
        .placement_control(PlacementControl::new())
        .build()
        .expect("declarations alone must not force compile-only providers onto a leaf path");
    let plan = session.heterogeneous_plan().unwrap();
    let [region] = plan.partitions.as_slice() else {
        panic!("expected one closed CPU region");
    };
    assert_eq!(region.ep, EpId(0));
    assert!(plan.is_compiled_host_cover());
    assert_eq!(session.graph().model_functions.len(), 2);
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
}

#[test]
fn region_legalization_counts_inherited_calls_in_nested_graphs() {
    let wrap = |then_branch, public_inputs| {
        let mut graph = Graph::new();
        graph.set_opset_import("", 17);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        if public_inputs {
            graph.set_inputs(vec![x, condition]);
        }
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        graph.set_outputs(vec![y]);
        let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
        let mut else_branch = build_chain(&["Identity"]);
        else_branch.set_inputs(Vec::new());
        graph.set_subgraph(node, "then_branch", then_branch);
        graph.set_subgraph(node, "else_branch", else_branch);
        (graph, node)
    };
    let mut grandchild = kept_fused_add_relu_graph(true);
    grandchild.set_inputs(Vec::new());
    let catalog = std::mem::take(&mut grandchild.model_functions);
    let (mut child, inner) = wrap(grandchild, false);
    child.model_functions = catalog;
    let (graph, outer) = wrap(child, true);
    let providers = [cpu_slot(0)];
    let (source, changed) = nxrt_executor::legalize_for_placement(
        &graph,
        &providers,
        &OnnxLoadLimits::default(),
        executor_owns_node,
    )
    .unwrap();
    assert!(changed);
    assert!(source.model_functions.is_empty());
    let child = &source.subgraphs()[&(outer, "then_branch".into())];
    let grandchild = &child.subgraphs()[&(inner, "then_branch".into())];
    assert_eq!(grandchild.model_functions.len(), 2);
    assert_eq!(op_count(grandchild, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(grandchild, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(grandchild, "Add"), 1);
    assert_eq!(op_count(grandchild, "Relu"), 1);
}

#[test]
fn nested_function_legalization_counts_one_catalog_per_inheriting_child() {
    let template = kept_fused_add_relu_graph(false);
    let function_cost = |g: &Graph| {
        g.model_functions
            .values()
            .map(|f| f.declaration.node.len() + f.body.num_nodes())
            .sum::<usize>()
    };
    let mut provider = AcceleratorEp::new(vec![]);
    provider.claim_only = vec!["FusedAddRelu"];
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(provider),
    }];
    let attributes = ["then_branch", "else_branch"];
    for inheriting in 0..=attributes.len() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 17);
        graph.set_opset_import("custom.domain", 1);
        graph.model_functions.clone_from(&template.model_functions);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
        graph.set_inputs(vec![x, condition]);
        graph.set_outputs(vec![y]);
        let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
        let inherited_cost = function_cost(&graph);
        let mut budget = graph.num_nodes() + inherited_cost;
        let local = ModelFunctionKey::new("custom.domain", "LocalOnly", "");
        for (index, attribute) in attributes.into_iter().enumerate() {
            let mut branch = template.clone();
            branch.set_inputs(Vec::new());
            if index < inheriting {
                branch.model_functions.clear();
                budget += inherited_cost;
            } else {
                branch
                    .model_functions
                    .insert(local.clone(), add_relu_body("LocalOnly", None));
            }
            budget += branch.num_nodes() + function_cost(&branch);
            graph.set_subgraph(owner, attribute, branch);
        }
        let legalize = |max_nodes, max_depth| {
            nxrt_executor::legalize_for_placement(
                &graph,
                &providers,
                &OnnxLoadLimits {
                    expanded_nodes: std::num::NonZeroUsize::new(max_nodes).unwrap(),
                    nesting_depth: std::num::NonZeroUsize::new(max_depth).unwrap(),
                    ..OnnxLoadLimits::default()
                },
                executor_owns_node,
            )
        };
        assert!(matches!(
            legalize(budget - 1, 2),
            Err(nxrt_executor::PreparationError::Load(
                nxrt_loader::LoaderError::LoadLimit {
                    limit: "expanded_nodes",
                    maximum,
                    ..
                }
            )) if maximum == budget - 1
        ));
        if inheriting == attributes.len() {
            assert!(matches!(
                legalize(budget, 1),
                Err(nxrt_executor::PreparationError::Load(
                    nxrt_loader::LoaderError::LoadLimit {
                        limit: "nesting_depth",
                        maximum: 1,
                        requested: 2,
                    }
                ))
            ));
        }
        let (source, changed) = legalize(budget, 2)
            .expect("the budget funds the source and each actual inherited copy");
        assert!(!changed);
        assert_eq!(source.model_functions.len(), 1);
        for (index, attribute) in attributes.into_iter().enumerate() {
            let branch = &source.subgraphs()[&(owner, attribute.into())];
            assert_eq!(op_count(branch, "FusedAddRelu"), 1);
            assert_eq!(
                branch.model_functions.len(),
                1 + usize::from(index >= inheriting)
            );
            assert_eq!(
                branch.model_functions.contains_key(&local),
                index >= inheriting
            );
        }
    }
}

#[test]
fn live_function_legalization_only_probes_function_calls() {
    let mut graph = kept_fused_add_relu_graph(true);
    let result = graph.outputs()[0];
    let absolute = graph.create_named_value("absolute", DataType::Float32, static_shape([4]));
    graph.set_outputs(vec![absolute]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Abs",
        vec![Some(result)],
        vec![absolute],
    ));
    let probes = ProbeLog::default();
    let mut provider = AcceleratorEp::new(vec![]);
    provider.must_not_probe = vec!["Add", "Relu", "Abs"];
    provider.probes = Some(probes.clone());
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: Arc::new(provider),
    }];

    let (source, changed) = nxrt_executor::legalize_for_placement(
        &graph,
        &providers,
        &OnnxLoadLimits::default(),
        executor_owns_node,
    )
    .expect("leaf admission of neighboring operators belongs to placement");
    assert!(changed);
    assert_eq!(probes.lock().unwrap().len(), 2);
    assert_eq!(op_count(&source, "Add"), 1);
    assert_eq!(op_count(&source, "Relu"), 1);
    assert_eq!(op_count(&source, "Abs"), 1);
    assert!(!nxrt_executor::contains_model_function_calls(&source));
}

#[test]
fn legacy_placement_expands_calls_without_a_compatible_leaf_owner() {
    let source = kept_fused_add_relu_graph(false);
    let mut compiler = AcceleratorEp::new(vec![]);
    compiler.claim_only = vec!["FusedAddRelu"];
    compiler.compiled_regions_only = true;
    let probes = ProbeLog::default();
    compiler.probes = Some(probes.clone());
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(compiler),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(AcceleratorEp::new(vec!["Add", "Relu"])),
        },
    ];
    let cover = plan(&source, &providers, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(cover.node_placement.len(), 2);
    assert!(cover.node_placement.values().all(|&owner| owner == EpId(1)));
    assert!(probes.lock().unwrap().is_empty());
}

#[test]
fn controlled_leaf_placement_expands_calls_only_excluded_providers_can_retain() {
    let source = kept_fused_add_relu_graph(false);
    let call = source.nodes().keys().next().unwrap();
    let probes = ProbeLog::default();
    let mut native_call = AcceleratorEp::new(vec![]);
    native_call.claim_only = vec!["FusedAddRelu"];
    native_call.probes = Some(probes.clone());
    let candidates = vec![
        EpCandidate::from_provider(EpId(0), Arc::new(native_call)),
        EpCandidate::from_provider(EpId(1), Arc::new(AcceleratorEp::new(vec!["Add", "Relu"]))),
    ];
    let limits = OnnxLoadLimits::default();
    let planner = PlacementPlanner::new(candidates.clone());
    let unrestricted = planner.plan(&source, None, &limits).unwrap();
    assert_eq!(
        unrestricted.heterogeneous.node_placement,
        HashMap::from([(call, EpId(0))])
    );
    probes.lock().unwrap().clear();

    for control in [
        PlacementControl::new().exclude_ep(EpId(0)),
        PlacementControl::new().require_exclusive(EpId(1)),
    ] {
        let selected = PlacementPlanner::new(candidates.clone())
            .with_control(control)
            .plan(&source, None, &limits)
            .expect("a disallowed function owner must not block portable fallback");
        assert_eq!(selected.heterogeneous.node_placement.len(), 2);
        assert!(
            selected
                .heterogeneous
                .node_placement
                .values()
                .all(|&owner| owner == EpId(1))
        );
    }
    let result = PlacementPlanner::new(candidates)
        .with_control(
            PlacementControl::new()
                .exclude_ep(EpId(0))
                .exclude_ep(EpId(1)),
        )
        .plan(&source, None, &limits);
    assert!(matches!(
        result,
        Err(SessionError::UnsupportedOp { reason, .. }) if reason.contains("excluded by PlacementControl")
    ));
    assert!(probes.lock().unwrap().is_empty());
}

#[test]
fn independent_region_discovery_is_lazy_and_preserves_sparse_source_order() {
    use nxrt_ep_api::source_region::{
        NativeLeafDecline, independent_cover_gap, independent_source_regions,
    };
    let mut graph = build_chain(&["Abs", "Relu", "Neg", "Neg"]);
    let [first, removed, third, last] = graph.topological_order().unwrap().try_into().unwrap();
    graph.remove_node(removed);
    let probes = ProbeLog::default();
    let mut provider = AcceleratorEp::claim_only(vec!["Abs"]);
    provider.probes = Some(probes.clone());
    let ep = &provider as &dyn ExecutionProvider;
    // A terminal assignment stops at the first live refusal.
    let (gap, reason) = independent_cover_gap(&graph, ep).unwrap().unwrap();
    assert_eq!(gap, third);
    assert!(matches!(reason, NativeLeafDecline::Provider(_)));
    assert_eq!(
        probes
            .lock()
            .unwrap()
            .iter()
            .map(|(_, id)| *id)
            .collect::<Vec<_>>(),
        [first, third]
    );
    probes.lock().unwrap().clear();

    // The same discovery can skip a rejected slot, retain a structural
    // region and stop on the first executable offer without probing a tail.
    let mut regions = independent_source_regions(
        &graph,
        [last, first, removed],
        [ep, ep, ep].into_iter(),
        |node, slot| {
            if slot == 0 {
                NativeLeafNodePolicy::Excluded("caller exclusion".into())
            } else if node.id() == last {
                NativeLeafNodePolicy::ExecutorOwned
            } else {
                NativeLeafNodePolicy::ProbeProvider
            }
        },
    );
    let (node, mut offers) = regions.next().unwrap().unwrap();
    assert_eq!(node.id(), last);
    assert!(
        matches!(offers.next().unwrap(), Err(NativeLeafDecline::Excluded(reason)) if reason == "caller exclusion")
    );
    assert!(offers.next().unwrap().unwrap().executor_owned());
    let (_, mut choices) = regions.next().unwrap().unwrap();
    assert!(probes.lock().unwrap().is_empty());
    assert!(choices.any(|choice| choice.is_ok()));
    assert!(
        matches!(regions.next(), Some(Err(EpError::KernelFailed(message))) if message.contains("missing source node"))
    );
    assert_eq!(
        probes
            .lock()
            .unwrap()
            .iter()
            .map(|(_, id)| *id)
            .collect::<Vec<_>>(),
        [first]
    );
}

#[test]
fn legacy_adapter_reserves_ordinary_source_for_closed_region_compilers() {
    use nxrt_ep_api::abi::NativeLeafDecline;

    let mut graph = build_chain(&["Relu", "RuntimeMarker", "EPContext", "EPContext", "Neg"]);
    let [source, runtime, interchange, wrong_domain, artifact] =
        graph.topological_order().unwrap().try_into().unwrap();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    graph.set_opset_import(nxrt_ir::EP_CONTEXT_DOMAIN, 1);
    graph.node_mut(runtime).set_domain(nxrt_ir::RUNTIME_DOMAIN);
    graph
        .node_mut(interchange)
        .set_domain(nxrt_ir::EP_CONTEXT_DOMAIN);
    graph.node_mut(artifact).set_runtime_artifact(Arc::new(()));

    let mut provider = AcceleratorEp::claim_only(vec!["Relu", "RuntimeMarker", "EPContext", "Neg"]);
    provider.compiled_regions_only = true;
    let probes = ProbeLog::default();
    provider.probes = Some(probes.clone());
    for node in [source, wrong_domain] {
        for policy in [
            NativeLeafNodePolicy::ProbeProvider,
            NativeLeafNodePolicy::AtOpset(29),
        ] {
            assert!(matches!(
                independent_offer(&graph, node, &provider, policy),
                Err(NativeLeafDecline::ClosedSourceRequired)
            ));
        }
    }
    assert!(probes.lock().unwrap().is_empty());
    for node in [runtime, interchange, artifact] {
        assert!(
            independent_offer(&graph, node, &provider, NativeLeafNodePolicy::ProbeProvider).is_ok(),
            "runtime node #{node:?} must reach provider validation"
        );
    }
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let mut denied = Vec::new();
    let offers = ports
        .offer_native_leaf_regions(
            &provider,
            [],
            |_| NativeLeafNodePolicy::ProbeProvider,
            |node, reason| {
                assert_eq!(reason, CLOSED_SOURCE_REGION_REQUIRED);
                denied.push(node);
            },
        )
        .unwrap();
    let NativeLeafRegionOffers::Partial(offers) = offers else {
        panic!("an ordinary source node cannot enter a compatibility offer");
    };
    assert_eq!(denied, [source, wrong_domain]);
    assert_eq!(
        offers
            .into_iter()
            .flat_map(|offer| offer.node_ids)
            .collect::<Vec<_>>(),
        [runtime, interchange, artifact]
    );
    assert_eq!(
        probes
            .lock()
            .unwrap()
            .iter()
            .map(|&(_, node)| node)
            .collect::<Vec<_>>(),
        [
            runtime,
            interchange,
            artifact,
            runtime,
            interchange,
            artifact
        ]
    );
}

#[test]
fn legacy_singleton_uses_the_explicit_opset_without_changing_its_source() {
    let mut graph = build_chain(&["Relu"]);
    graph.set_opset_import("", 11);
    let node = graph.topological_order().unwrap()[0];
    let mut provider = AcceleratorEp::claim_only(vec!["Relu"]);
    provider.required_leaf_opset = Some(29);
    assert!(matches!(
        independent_offer(&graph, node, &provider, NativeLeafNodePolicy::ProbeProvider),
        Err(nxrt_ep_api::abi::NativeLeafDecline::Provider(reason))
            if reason == "fixture requires opset 29, got 11"
    ));
    let accepted =
        independent_offer(&graph, node, &provider, NativeLeafNodePolicy::AtOpset(29)).unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let claim = accepted.into_claim(&view).unwrap();
    assert_eq!(claim.node_ids, [node]);
    assert_eq!(claim.input_values, graph.inputs());
    assert_eq!(claim.output_values, graph.outputs());
    assert_eq!(graph.effective_opset(graph.node(node)), Some(11));
}

#[test]
fn selected_device_rejects_symbolic_strings_introduced_by_function_expansion() {
    let name = "StringRoundTrip";
    let domain = "fixture.functions";
    let mut body = Graph::new();
    body.set_opset_import("", 29);
    body.set_opset_import("ai.onnx.ml", 1);
    let body_shape = vec![nxrt_ir::Dim::Symbolic(body.intern_symbol("count"))];
    let x = body.create_named_value("X", DataType::Int64, body_shape.clone());
    let text = body.create_named_value("text", DataType::String, body_shape.clone());
    let y = body.create_named_value("Y", DataType::Int64, body_shape);
    body.set_inputs(vec![x]);
    body.set_outputs(vec![y]);
    for (input, output) in [(x, text), (text, y)] {
        let mut mapper = Node::new(NodeId(0), "CategoryMapper", vec![Some(input)], vec![output]);
        mapper.set_domain("ai.onnx.ml");
        mapper
            .attributes
            .insert("cats_int64s".into(), Attribute::Ints(vec![-1, 2]));
        mapper.attributes.insert(
            "cats_strings".into(),
            Attribute::Strings(vec![b"negative".to_vec(), b"positive".to_vec()]),
        );
        body.insert_node(mapper);
    }

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("ai.onnx.ml", 1);
    graph.set_opset_import(domain, 1);
    let shape = vec![nxrt_ir::Dim::Symbolic(graph.intern_symbol("count"))];
    let input = graph.create_named_value("x", DataType::Int64, shape.clone());
    let output = graph.create_named_value("y", DataType::Int64, shape);
    graph.set_inputs(vec![input]);
    graph.set_outputs(vec![output]);
    let mut call = Node::new(NodeId(0), name, vec![Some(input)], vec![output]);
    call.set_domain(domain);
    graph.insert_node(call);
    graph.model_functions.insert(
        ModelFunctionKey::new(domain, name, ""),
        ModelFunction {
            declaration: onnx::FunctionProto {
                name: name.into(),
                domain: domain.into(),
                input: vec!["X".into()],
                output: vec!["Y".into()],
                opset_import: vec![
                    onnx::OperatorSetIdProto {
                        domain: String::new(),
                        version: 29,
                    },
                    onnx::OperatorSetIdProto {
                        domain: "ai.onnx.ml".into(),
                        version: 1,
                    },
                ],
                ..Default::default()
            },
            body,
        },
    );
    let weights = weights();
    let mut host = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_provider(cpu_slot(0).provider)
        .build()
        .unwrap();
    let x = Tensor::from_i64(&[2], &[-1, 2]).unwrap();
    assert_eq!(host.run(&[("x", &x)]).unwrap()[0].to_vec_i64(), [-1, 2]);

    let mut then_branch = graph.clone();
    then_branch.set_inputs(Vec::new());
    let mut conditional = Graph::new();
    for (domain, opset) in graph.opset_imports() {
        conditional.set_opset_import(domain.clone(), *opset);
    }
    conditional.model_functions = std::mem::take(&mut then_branch.model_functions);
    let shape = vec![nxrt_ir::Dim::Symbolic(conditional.intern_symbol("count"))];
    let x = conditional.create_named_value("x", DataType::Int64, shape.clone());
    let y = conditional.create_named_value("y", DataType::Int64, shape);
    let condition = conditional.create_named_value("condition", DataType::Bool, static_shape([]));
    conditional.set_inputs(vec![x, condition]);
    conditional.set_outputs(vec![y]);
    let owner = conditional.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![y]));
    let mut else_branch = Graph::new();
    else_branch.set_opset_import("", 29);
    let shape = vec![nxrt_ir::Dim::Symbolic(else_branch.intern_symbol("count"))];
    let x = else_branch.create_named_value("x", DataType::Int64, shape.clone());
    let y = else_branch.create_named_value("y", DataType::Int64, shape);
    else_branch.set_outputs(vec![y]);
    else_branch.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
    conditional.set_subgraph(owner, "then_branch", then_branch);
    conditional.set_subgraph(owner, "else_branch", else_branch);

    for source in [graph, conditional] {
        let mut device = AcceleratorEp::new(vec!["CategoryMapper", "Identity"]);
        device.device = DeviceId::new(DeviceType::Custom(42), 0);
        let error = crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_provider(Arc::new(device))
            .build()
            .err()
            .expect("symbolic managed strings cannot run on the selected Device");
        assert!(
            matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
                if op_type == "CategoryMapper" && reason.contains("managed tensor(string)")),
            "{error}"
        );
    }
}

#[test]
fn closed_host_regions_expand_portable_functions_privately() {
    let graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let candidates = || {
        [(0, 1.0e6), (1, 2.0e6)]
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
            .collect()
    };
    let offers =
        HostRegionOffers::query(&graph, weights.clone(), None, candidates(), &limits).unwrap();
    assert_eq!(offers.offers().len(), 2);
    for offer in offers.offers() {
        assert_eq!(offer.claim().node_ids, [call]);
        assert_eq!(offer.claim().output_values, graph.outputs());
        let [add, relu] = offer
            .claim()
            .lowered_work
            .as_deref()
            .expect("price the two lowered kernels, not the source call")
        else {
            panic!("expected exactly Add and Relu work");
        };
        assert_eq!((add.bytes_moved, relu.bytes_moved), (48, 32));
        assert_eq!((add.flops, relu.flops), (Some(4), Some(4)));
        assert_eq!((add.launch_count, relu.launch_count), (0, 0));
    }
    let selected = offers
        .search(PlacementCostModel::new(), PlacementControl::new(), |_| {
            Ok(true)
        })
        .unwrap();
    assert_eq!(selected.plan().partitions[0].ep, EpId(1));
    let mut session = selected.into_session().unwrap();
    assert_eq!(op_count(session.graph(), "OuterFusedAddRelu"), 1);
    assert_eq!(session.graph().opset_import(""), Some(17));
    let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., 1., 5., 80.]
    );

    let mut random = kept_fused_add_relu_graph(false);
    let function = random.model_functions.values_mut().next().unwrap();
    let relu = function.body.topological_order().unwrap()[1];
    function
        .body
        .node_mut(relu)
        .set_op_type("RandomUniformLike");
    let offers =
        HostRegionOffers::query(&random, weights.clone(), None, candidates(), &limits).unwrap();
    assert!(
        offers.offers().is_empty(),
        "function expansion must not hide stateful random work in a stateless region"
    );
}

#[test]
fn compile_only_host_placement_accepts_a_closed_offer_for_a_live_function() {
    let graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let mut profile = DeviceProfile::new("synthetic host profile");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    profile.compute_throughput.set(DataType::Float32, 1.0e6);
    profile.launch_overhead = Some(Duration::ZERO);
    let mut cost_model = PlacementCostModel::new();
    cost_model.set_hardware_profile(
        DeviceKey::cpu(),
        EpHardwareProfile::from_device_profile(profile)
            .with_dispatch_overhead(Duration::from_micros(3)),
    );
    for (model, expected) in [
        (None, None),
        (Some(cost_model), Some(Duration::from_micros(83))),
    ] {
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                    .then(linked_compile_only_cpu(&weights, limits)),
            )
            .placement_control(PlacementControl::new());
        if let Some(model) = model {
            builder = builder.placement_cost_model(model);
        }
        let mut session = builder
            .build()
            .expect("compile-only Host placement must try the original function's closed offer");
        let plan = session.heterogeneous_plan().unwrap();
        let [region] = plan.partitions.as_slice() else {
            panic!("expected a closed Host cover of the original call");
        };
        assert_eq!(region.ep, EpId(0));
        assert_eq!(region.nodes, [call]);
        assert!(plan.is_compiled_host_cover());
        assert_eq!(op_count(session.graph(), "OuterFusedAddRelu"), 1);
        let report = session.placement_plan().unwrap();
        assert_eq!(report.total_estimated_time, expected);
        assert!(!report.selected_by_region_cost);
        let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 1., 5., 80.]
        );
    }
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                .then(linked_compile_only_cpu(&weights, limits)),
        )
        .placement_control(PlacementControl::new().pin_region(
            crate::RegionSelector::TopologicalSlice { start: 1, end: 2 },
            EpId(1),
        ))
        .build();
    assert!(
        matches!(result, Err(SessionError::UnsupportedOp { .. })),
        "a pin that only matches after expansion must not be silently ignored"
    );
}

#[test]
pub(super) fn explicit_source_pins_keep_live_functions_in_a_closed_host_cover() {
    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let activated = graph.outputs()[0];
    let y = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(activated)], vec![y]));
    graph.set_outputs(vec![y]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    let control =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([call].into()), EpId(1));
    let build = |order| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(control.clone())
            .build()
    };
    let order = if mixed {
        let restricted = |op, requires_retained| {
            Arc::new(
                CpuExecutionProvider::initialized_with_resources(Default::default())
                    .unwrap()
                    .with_host_region_compiler(Arc::new(SubsetCompiler {
                        native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                        op,
                        requires_retained,
                        compiled: Arc::new(Default::default()),
                        fail_compile: Arc::new(Default::default()),
                        work_requests: None,
                    })),
            )
        };
        let error = build(
            crate::ExecutionProviderOrder::new(restricted("Neg", true))
                .then(restricted("Abs", false)),
        )
        .err()
        .expect("the pinned owner cannot offer the function");
        assert!(
            matches!(&error, SessionError::UnsupportedOp { op_type, reason, .. }
                if op_type == "Add" && reason.contains(CLOSED_SOURCE_REGION_REQUIRED)),
            "expected legacy legalization to report the expanded function: {error}"
        );
        crate::ExecutionProviderOrder::new(restricted("Neg", true))
            .then(restricted("OuterFusedAddRelu", false))
    } else {
        crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
            .then(linked_compile_only_cpu(&weights, limits))
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let mut session =
        build(order).expect("reserving the pinned function call lets the first provider offer Neg");
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(plan.node_placement[&call], EpId(1));
    assert_eq!(plan.node_placement[&neg], EpId(u32::from(!mixed)));
    assert_eq!(plan.transfers.len(), usize::from(mixed));
    assert_eq!(op_count(session.graph(), "OuterFusedAddRelu"), 1);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let input = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
}

#[test]
pub(super) fn source_function_cover_can_use_installed_or_forked_host_compilers() {
    let mut graph = kept_fused_add_relu_graph(true);
    let call = graph.nodes().keys().next().unwrap();
    let tail_input = graph.outputs()[0];
    let y = graph.create_named_value("negative", DataType::Float32, static_shape([4]));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(tail_input)], vec![y]));
    graph.set_outputs(vec![y]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let forks = Arc::new(AtomicUsize::new(0));
    let mut cpu = AcceleratorEp::new(vec!["Neg"]);
    cpu.device = DeviceId::cpu();
    cpu.host_compiler_forks = Some(forks.clone());
    let cpu = Arc::new(cpu);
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
    let mut unused = AcceleratorEp::new(vec![]);
    unused.device = DeviceId::cpu();
    let unused = Arc::new(unused);
    let build_controlled = |source: &Graph,
                            cpu: Arc<dyn ExecutionProvider>,
                            extra: Arc<dyn ExecutionProvider>,
                            limits,
                            control| {
        crate::InferenceSession::builder()
            .model_graph(source.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu)
                    .then(head.clone())
                    .then(extra),
            )
            .load_limits(limits)
            .placement_control(control)
            .build()
    };
    let pinned =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([call].into()), EpId(1));
    let build_with_extra = |source: &Graph, cpu, extra, limits| {
        build_controlled(source, cpu, extra, limits, pinned.clone())
    };
    let build = |source: &Graph, cpu: Arc<dyn ExecutionProvider>, limits| {
        build_with_extra(source, cpu, unused.clone(), limits)
    };
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(8).unwrap(),
        ..limits
    };
    assert!(matches!(
        build(&graph, cpu.clone(), limited),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    assert_eq!(forks.load(Ordering::SeqCst), 0);
    assert_eq!(compiles.load(Ordering::SeqCst), 0);
    let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let result = build(&graph, cpu.clone(), limits);
    let mut two_call_graph = graph.clone();
    let bias = graph.node(call).inputs()[1];
    two_call_graph.node_mut(neg).set_op_type("Second");
    two_call_graph.node_mut(neg).set_domain("custom.domain");
    two_call_graph.set_node_inputs(neg, vec![Some(tail_input), bias]);
    two_call_graph.model_functions.insert(
        ModelFunctionKey::new("custom.domain", "Second", ""),
        add_relu_body("Second", None),
    );
    let domain = "fixture.neg";
    let mut custom_graph = two_call_graph.clone();
    custom_graph.set_opset_import(domain, 1);
    let output =
        custom_graph.create_named_value("custom_tail", DataType::Float32, static_shape([4]));
    let mut custom = Node::new(NodeId(0), "Neg", vec![Some(y)], vec![output]);
    custom.set_domain(domain);
    let custom = custom_graph.insert_node(custom);
    custom_graph.set_outputs(vec![output]);
    let mut extra = AcceleratorEp::new(vec![]);
    extra.device = DeviceId::cpu();
    extra.compiled_regions_only = true;
    extra.host_model_paths = Some(ModelPathLog::default());
    extra.host_offers = Some(vec![SourceRegionClaim {
        node_ids: vec![custom],
        input_values: vec![y],
        output_values: vec![output],
        lowered_work: None,
    }]);
    extra.compiled_host_source_domain = Some(domain);
    extra.return_host_artifact = true;
    let extra = Arc::new(extra);
    let installed = linked_compile_only_cpu(&weights, limits);
    let pinned_custom =
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([custom].into()), EpId(2));
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(result.is_err());
        assert!(
            build(&two_call_graph, cpu.clone(), limits).is_err(),
            "the pinned provider cannot cover both calls alone"
        );
        assert!(build_with_extra(&custom_graph, cpu, extra.clone(), limits).is_err());
        assert!(build_with_extra(&custom_graph, installed.clone(), extra.clone(), limits).is_err());
        assert!(
            build_controlled(
                &custom_graph,
                installed.clone(),
                extra.clone(),
                limits,
                PlacementControl::new(),
            )
            .is_err()
        );
        assert!(
            build_controlled(
                &custom_graph,
                installed,
                extra.clone(),
                limits,
                pinned_custom
            )
            .is_err()
        );
        assert!(extra.compiled_host_claims.lock().unwrap().is_empty());
        assert_eq!(forks.load(Ordering::SeqCst), 0);
        assert_eq!(compiles.load(Ordering::SeqCst), 0);
        return;
    }
    let mut session = result.unwrap_or_else(|error| {
        panic!("Native CPU can compile the pinned function's tail: {error}")
    });
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 2);
    let plan = session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(call, EpId(1)), (neg, EpId(0))])
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, tail_input);
    let allocation_owner: Arc<dyn ExecutionProvider> = cpu.clone();
    assert!(Arc::ptr_eq(
        session.exec.allocation_provider(),
        &allocation_owner
    ));
    assert_eq!(session.graph().node(call).op_type, "OuterFusedAddRelu");
    assert_eq!(session.graph().opset_import(""), Some(17));
    assert_eq!(session.graph().opset_import("custom.domain"), Some(1));
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
    assert_eq!(forks.load(Ordering::SeqCst), 1);
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    let x = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [-0., -1., -5., -80.]
    );
    for (retains_call, expected) in [(false, "(Add, node#"), (true, "(OuterFusedAddRelu, node#")] {
        let mut unavailable = AcceleratorEp::new(vec!["Neg"]);
        unavailable.device = DeviceId::cpu();
        unavailable.host_compiler_forks = Some(forks.clone());
        unavailable.host_compiler_fork_failure = Some("fixture optional Host compiler unavailable");
        if retains_call {
            unavailable.claim_only = vec!["OuterFusedAddRelu"];
        }
        let error = build(&graph, Arc::new(unavailable), limits)
            .err()
            .expect("the declined fork must leave the normal legalization diagnostics");
        let message = error.to_string();
        assert!(
            message.contains("cannot satisfy PlacementControl::pin_region")
                && message.contains(expected),
            "{error}"
        );
    }
    assert_eq!(forks.load(Ordering::SeqCst), 3);
    assert_eq!(compiles.load(Ordering::SeqCst), 1);

    // The registered source and a private audit retaining Second fit. The
    // ordinary audit must still charge expansion of the unpinned call.
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    for (source, compiler, peer, control) in [
        (
            &two_call_graph,
            cpu.clone() as Arc<dyn ExecutionProvider>,
            unused.clone(),
            pinned.clone(),
        ),
        (&custom_graph, cpu.clone(), extra.clone(), pinned.clone()),
        (
            &custom_graph,
            installed.clone(),
            extra.clone(),
            pinned.clone(),
        ),
        (
            &custom_graph,
            installed.clone(),
            extra.clone(),
            PlacementControl::new(),
        ),
        (
            &custom_graph,
            installed.clone(),
            extra.clone(),
            pinned_custom.clone(),
        ),
    ] {
        let limited = OnnxLoadLimits {
            expanded_nodes: (1..30)
                .filter_map(std::num::NonZeroUsize::new)
                .find(|&bound| {
                    nxrt_executor::validate_portable_function_expansion_with_retained(
                        source,
                        &OnnxLoadLimits {
                            expanded_nodes: bound,
                            ..limits
                        },
                        &HashSet::from([neg]),
                    )
                    .is_ok()
                })
                .expect("the pinned call can expand with the unpinned call retained"),
            ..limits
        };
        assert!(nxrt_executor::validate_portable_function_expansion(source, &limited).is_err());
        assert!(matches!(
            build_controlled(source, compiler, peer, limited, control),
            Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                maximum,
                ..
            })) if maximum == limited.expanded_nodes.get()
        ));
    }
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 5);
    assert_eq!(forks.load(Ordering::SeqCst), 3);
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert!(
        extra
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    let mut two = build(&two_call_graph, cpu.clone(), limits)
        .expect("the CPU compiler can offer the unpinned call beside the pinned call");
    let plan = two.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(call, EpId(1)), (neg, EpId(0))])
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, tail_input);
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 1);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
    assert_eq!(forks.load(Ordering::SeqCst), 4);
    assert_eq!(compiles.load(Ordering::SeqCst), 2);
    assert_eq!(two.graph().node(call).op_type, "OuterFusedAddRelu");
    assert_eq!(two.graph().node(neg).op_type, "Second");
    assert_eq!(two.graph().opset_import(""), Some(17));
    assert_eq!(two.graph().opset_import("custom.domain"), Some(1));
    assert_eq!(
        two.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., 0., 15., 60.]
    );

    let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let audits = PORTABLE_HOST_SOURCE_AUDITS.get();
    for (peer, forked, pinned_call, control) in [
        (
            cpu.clone() as Arc<dyn ExecutionProvider>,
            true,
            true,
            pinned.clone(),
        ),
        (installed.clone(), false, true, pinned.clone()),
        (installed.clone(), false, false, PlacementControl::new()),
        (installed, false, false, pinned_custom.clone()),
    ] {
        let pins = control.pinned_regions.clone();
        let mut custom_session =
            build_controlled(&custom_graph, peer.clone(), extra.clone(), limits, control)
                .unwrap_or_else(|error| {
                    panic!("custom source, forked={forked}, pins={pins:?}: {error}")
                });
        let plan = custom_session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([
                (call, EpId(u32::from(pinned_call))),
                (neg, EpId(0)),
                (custom, EpId(2))
            ])
        );
        assert_eq!(plan.transfers.len(), 1 + usize::from(pinned_call));
        assert!(Arc::ptr_eq(
            custom_session.exec.allocation_provider(),
            &peer
        ));
        assert_eq!(plan.host_compiler_forks.len(), usize::from(forked));
        assert_eq!(custom_session.graph().opset_import(domain), Some(1));
        assert_eq!(custom_session.graph().node(custom).domain(), domain);
        assert_eq!(
            custom_session.graph().node(call).op_type,
            "OuterFusedAddRelu"
        );
        assert_eq!(custom_session.graph().node(neg).op_type, "Second");
        assert_eq!(
            custom_session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [-1., 0., -15., -60.]
        );
    }
    assert_eq!(extra.compiled_host_claims.lock().unwrap().len(), 4);
    assert_eq!(PORTABLE_HOST_SOURCE_AUDITS.get(), audits + 4);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
    let compiled = compiles.load(Ordering::SeqCst);
    let fork_count = forks.load(Ordering::SeqCst);
    let queries = extra.host_model_paths.as_ref().unwrap();
    let query_count = queries.lock().unwrap().len();
    let error = build_controlled(
        &custom_graph,
        cpu.clone(),
        extra.clone(),
        limits,
        pinned_custom,
    )
    .err()
    .expect("a custom-only pin must not authorize an ordinary compiler fork");
    assert!(
        matches!(&error, SessionError::UnsupportedOp { domain: unsupported, op_type, .. } if unsupported == domain && op_type == "Neg"),
        "{error}"
    );
    assert_eq!(queries.lock().unwrap().len(), query_count);
    assert_eq!(forks.load(Ordering::SeqCst), fork_count);
    assert_eq!(extra.compiled_host_claims.lock().unwrap().len(), 4);
    assert_eq!(compiles.load(Ordering::SeqCst), compiled);
    let error = build(&custom_graph, cpu, limits)
        .err()
        .expect("declaring a custom domain alone does not authorize a cover");
    assert!(error.to_string().contains("(Add, node#"), "{error}");
    assert_eq!(compiles.load(Ordering::SeqCst), compiled);
}

#[test]
fn live_function_host_placement_checks_the_cumulative_session_expansion_budget() {
    let graph = kept_fused_add_relu_graph(false);
    let weights = weights();
    let compiler_limits = OnnxLoadLimits::default();
    let build = |source, providers, max_nodes, control| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(providers)
            .load_limits(OnnxLoadLimits {
                expanded_nodes: std::num::NonZeroUsize::new(max_nodes).unwrap(),
                ..compiler_limits
            })
            .placement_control(control)
            .build()
    };
    let single =
        || crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, compiler_limits));
    assert!(matches!(
        build(graph.clone(), single(), 8, PlacementControl::new()),
        Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
            limit: "expanded_nodes",
            maximum: 8,
            ..
        }))
    ));
    assert!(build(graph.clone(), single(), 17, PlacementControl::new()).is_ok());

    if !crate::session_build::hetero_placement_env_enabled(true) {
        return;
    }
    let mut multi = graph;
    let first = multi.nodes().keys().next().unwrap();
    let input = multi.outputs()[0];
    let bias = multi.node(first).inputs()[1];
    let output = multi.create_named_value("second", DataType::Float32, static_shape([4]));
    let mut call = Node::new(NodeId(0), "Second", vec![Some(input), bias], vec![output]);
    call.set_domain("custom.domain");
    let second = multi.insert_node(call);
    multi.set_outputs(vec![output]);
    multi.model_functions.insert(
        ModelFunctionKey::new("custom.domain", "Second", ""),
        add_relu_body("Second", None),
    );
    let provider = |op| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(
                        weights.clone(),
                        compiler_limits,
                    ),
                    op,
                    requires_retained: false,
                    compiled: Arc::new(Default::default()),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: None,
                })),
        )
    };
    let order =
        || crate::ExecutionProviderOrder::new(provider("FusedAddRelu")).then(provider("Second"));
    for control in [
        PlacementControl::new(),
        PlacementControl::new()
            .pin_region(crate::RegionSelector::Nodes([first].into()), EpId(0))
            .pin_region(crate::RegionSelector::Nodes([second].into()), EpId(1)),
    ] {
        assert!(matches!(
            build(multi.clone(), order(), 17, control.clone()),
            Err(SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                maximum: 17,
                ..
            }))
        ));
        let mut session = build(multi.clone(), order(), 30, control).unwrap();
        let plan = session.heterogeneous_plan().unwrap();
        let [prefix, tail] = plan.partitions.as_slice() else {
            panic!("expected two disjoint compile-only Host offers");
        };
        assert_eq!(
            (prefix.ep, prefix.nodes.as_slice()),
            (EpId(0), &[first][..])
        );
        assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(1), &[second][..]));
        let x = Tensor::from_f32(&[4], &[-2., 4., -5., 100.]).unwrap();
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., 0., 15., 60.]
        );
    }
}

#[test]
fn exclusive_native_cpu_retains_a_verified_gguf_call_within_the_source_budget() {
    use nxrt_ir::{dequantize_packed::Format, gguf_functions};

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 32]));
    let w = graph.create_named_value("packed", DataType::Uint8, static_shape([34]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 1]));
    graph.add_input(x);
    graph.add_output(y);
    let mut bytes = vec![0, 0x3c];
    bytes.extend([2; 32]);
    graph.set_initializer(
        w,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Uint8,
            vec![34],
            bytes,
        ))),
    );
    let declaration = gguf_functions::packed_mul_mat(Format::Q8_0, 1, 32).unwrap();
    let mut node = Node::new(
        NodeId(0),
        &declaration.name,
        vec![Some(x), Some(w)],
        vec![y],
    );
    node.set_domain(&declaration.domain);
    node.overload.clone_from(&declaration.overload);
    node.version = Some(gguf_functions::VERSION);
    let call = graph.insert_node(node);
    let mut function =
        nxrt_loader::build_model_function(&declaration, Some(12), Arc::from([])).unwrap();
    function.declaration = declaration;
    let source_nodes =
        graph.num_nodes() + function.declaration.node.len() + function.body.num_nodes();
    graph.model_functions.insert(function.key(), function);
    graph.refresh_model_function_specializations();
    assert!(
        graph
            .node(call)
            .verified_function_specialization()
            .is_some()
    );
    let limits = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(source_nodes).unwrap(),
        ..OnnxLoadLimits::default()
    };
    assert!(matches!(
        nxrt_executor::validate_portable_function_expansion(&graph, &limits),
        Err(nxrt_executor::PreparationError::Load(
            nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                maximum,
                ..
            }
        )) if maximum == source_nodes
    ));

    let weights = weights();
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
                .then(linked_compile_only_cpu(&weights, limits)),
        )
        .load_limits(limits)
        .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
        .build()
        .expect("the verified native call does not expand");
    let plan = session.heterogeneous_plan().unwrap();
    let [region] = plan.partitions.as_slice() else {
        panic!("expected one closed Host offer over the packed projection");
    };
    assert_eq!((region.ep, region.nodes.as_slice()), (EpId(1), &[call][..]));
    assert!(plan.is_compiled_host_cover());
    let input = Tensor::from_f32(&[1, 32], &[1.; 32]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [64.]
    );
}

#[test]
fn closed_host_work_does_not_price_a_live_function_as_a_standard_kernel() {
    let mut graph = build_chain(&["Relu"]);
    let call = graph.nodes().keys().next().unwrap();
    graph.node_mut(call).set_overload("local");
    let body = build_chain(&["Neg"]);
    graph.model_functions.insert(
        ModelFunctionKey::new("", "Relu", "local"),
        ModelFunction {
            declaration: onnx::FunctionProto {
                name: "Relu".into(),
                overload: "local".into(),
                input: vec![body.value(body.inputs()[0]).name.clone().unwrap()],
                output: vec![body.value(body.outputs()[0]).name.clone().unwrap()],
                opset_import: vec![onnx::OperatorSetIdProto {
                    domain: String::new(),
                    version: 17,
                }],
                ..Default::default()
            },
            body,
        },
    );
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let query = |source: &Graph| {
        HostRegionOffers::query(
            source,
            weights.clone(),
            None,
            vec![EpCandidate::from_provider(
                EpId(0),
                linked_compile_only_cpu(&weights, limits),
            )],
            &limits,
        )
        .unwrap()
    };
    let offers = query(&graph);
    let [offer] = offers.offers() else {
        panic!("expected a closed offer containing the retained call");
    };
    assert_eq!(offer.claim().node_ids, [call]);
    assert!(offer.claim().lowered_work.is_none());

    graph.node_mut(call).set_overload("");
    let offers = query(&graph);
    let [offer] = offers.offers() else {
        panic!("expected a closed offer containing the standard Relu");
    };
    let [relu] = offer.claim().lowered_work.as_deref().unwrap() else {
        panic!("an unused overload must not obscure the live Relu's work");
    };
    assert_eq!(relu.bytes_moved, 32);
}

#[test]
fn closed_host_regions_reject_malformed_calls_and_decline_graph_bodies() {
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let query = |graph: &Graph| {
        HostRegionOffers::query(
            graph,
            weights.clone(),
            None,
            vec![EpCandidate::from_provider(
                EpId(0),
                linked_compile_only_cpu(&weights, limits),
            )],
            &limits,
        )
    };
    for kind in ["input", "output"] {
        let mut graph = kept_fused_add_relu_graph(false);
        let call = graph.nodes().keys().next().unwrap();
        let extra = graph.create_named_value("extra", DataType::Float32, static_shape([4]));
        if kind == "input" {
            graph.add_input(extra);
            graph.push_input(call, Some(extra));
        } else {
            graph.add_output(extra);
            graph.push_output(call, Some(extra));
        }
        let error = query(&graph)
            .err()
            .expect("excess actuals must not produce an offer");
        assert!(
            error
                .to_string()
                .contains(&format!("remove the extra {kind}(s)")),
            "{error}"
        );
    }

    let mut nested = kept_fused_add_relu_graph(false);
    let body = &mut nested.model_functions.values_mut().next().unwrap().body;
    let [add, relu] = body.topological_order().unwrap().try_into().unwrap();
    let captured = body.node(add).outputs()[0].unwrap();
    let captured_name = body.value(captured).name.clone().unwrap();
    let bias_name = body.value(body.inputs()[1]).name.clone().unwrap();
    let result = body.outputs()[0];
    body.remove_node(relu);
    let condition = body.create_named_value("condition", DataType::Bool, static_shape([]));
    body.set_initializer(
        condition,
        WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
            DataType::Bool,
            vec![],
            vec![1],
        ))),
    );
    let owner = body.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![result],
    ));
    for attribute in ["then_branch", "else_branch"] {
        let mut branch = Graph::new();
        branch.set_opset_import("", 17);
        branch.set_opset_import("custom.domain", 1);
        let x =
            branch.create_named_value(captured_name.clone(), DataType::Float32, static_shape([4]));
        let y = branch.create_named_value("branch_result", DataType::Float32, static_shape([4]));
        branch.set_outputs(vec![y]);
        let mut node = if attribute == "then_branch" {
            let bias =
                branch.create_named_value(bias_name.clone(), DataType::Float32, static_shape([4]));
            Node::new(
                NodeId(0),
                "FusedAddRelu",
                vec![Some(x), Some(bias), Some(x)],
                vec![y],
            )
        } else {
            Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y])
        };
        if attribute == "then_branch" {
            node.set_domain("custom.domain");
        }
        branch.insert_node(node);
        body.set_subgraph(owner, attribute, branch);
    }
    let offers = query(&nested).expect("decline before trying the unsupported graph body");
    assert!(offers.offers().is_empty());

    use onnx::attribute_proto::AttributeType;
    for default_kind in [AttributeType::Graph, AttributeType::Undefined] {
        let mut graph = kept_fused_add_relu_graph(false);
        let function = graph.model_functions.values_mut().next().unwrap();
        let relu = function.body.topological_order().unwrap()[1];
        function.body.node_mut(relu).attributes_mut().insert(
            "body".into(),
            Attribute::Ref {
                name: "body".into(),
                kind: AttributeType::Undefined,
            },
        );
        function
            .declaration
            .attribute_proto
            .push(onnx::AttributeProto {
                name: "body".into(),
                r#type: default_kind as i32,
                g: Some(onnx::GraphProto {
                    node: vec![onnx::NodeProto {
                        op_type: "FusedAddRelu".into(),
                        domain: "custom.domain".into(),
                        input: vec!["X".into(), "B".into(), "X".into()],
                        output: vec!["branch_result".into()],
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            });
        let offers = query(&graph).expect("decline before binding a graph-valued default");
        assert!(offers.offers().is_empty());
    }
}

#[test]
fn whole_region_legalizes_local_calls_before_kernel_admission() {
    let source = kept_fused_add_relu_graph(true);
    let x = Tensor::from_f32(&[4], &[2., 4., -2., 5.]).unwrap();
    let expected = reference(&primitive_add_relu_graph(), &[("x", &x)]);
    for probe in [true, false] {
        for ordered in [false, true] {
            let mut provider = AcceleratorEp::new(vec!["Add", "Relu"]);
            provider.probe_kernels = probe;
            let provider: Arc<dyn ExecutionProvider> = Arc::new(provider);
            let mut session = if ordered {
                crate::session_build::build_ordered_with_mode(
                    source.clone(),
                    weights(),
                    crate::ExecutionProviderOrder::new(provider.clone()).then(cpu_slot(1).provider),
                    false,
                    false,
                    None,
                    None,
                    &OnnxLoadLimits::default(),
                )
            } else {
                crate::session_build::build_with_mode(
                    source.clone(),
                    weights(),
                    provider.clone(),
                    false,
                    false,
                    None,
                    None,
                    &OnnxLoadLimits::default(),
                )
            }
            .unwrap_or_else(|e| panic!("ordered={ordered} probe={probe}: {e}"));
            assert!(
                Arc::ptr_eq(session.single().unwrap().provider(), &provider),
                "a portable local function must not force fallback (ordered={ordered}, probe={probe})"
            );
            assert_eq!(op_count(session.graph(), "Add"), 1);
            assert_eq!(op_count(session.graph(), "Relu"), 1);
            assert_byte_identical(&session.run(&[("x", &x)]).unwrap(), &expected);
        }
    }
}

#[test]
fn whole_region_preserves_expansion_budget_for_portable_calls() {
    let limits = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(1).unwrap(),
        ..OnnxLoadLimits::default()
    };
    let error = crate::session_build::build_with_mode(
        kept_fused_add_relu_graph(true),
        weights(),
        Arc::new(AcceleratorEp::new(vec!["Add", "Relu"])),
        false,
        false,
        None,
        None,
        &limits,
    )
    .err()
    .expect("the expanded body exceeds one node");
    assert!(
        matches!(
            &error,
            SessionError::Load(nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                ..
            })
        ),
        "{error}"
    );
}
