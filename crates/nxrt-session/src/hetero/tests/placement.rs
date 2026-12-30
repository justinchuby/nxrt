use super::*;

// ---------------------------------------------------------------------------
// Thread-3 Phase 3: default-path classification + fail-closed execution guard.
// ---------------------------------------------------------------------------

#[test]
fn classify_homogeneous_graph_is_single_provider() {
    // The accelerator claims every op, so the whole graph collapses onto ep#0
    // with no cross-device transfers: the caller keeps its single-EP path.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Abs", "Neg"]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::SingleProvider(ep) => assert_eq!(ep, EpId(0)),
        other => panic!("expected SingleProvider, got {other:?}"),
    }
}

#[test]
fn classify_whole_session_cpu_fallback_is_single_provider() {
    // The accelerator claims nothing, so every node lands on the CPU EP: this is
    // the existing whole-session fallback shape, and it must NOT be flagged as
    // heterogeneous (so the guard lets the byte-identical fallback proceed).
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    match classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap() {
        PlacementDecision::SingleProvider(ep) => assert_eq!(ep, EpId(1)),
        other => panic!("expected SingleProvider, got {other:?}"),
    }
}

#[test]
fn classify_mixed_graph_is_heterogeneous() {
    // Relu/Neg on the accelerator, Abs on CPU: a genuine per-op split.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Neg"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let explicit = plan(&graph, &providers, &limits).unwrap();
    match classify_placement(&graph, &providers, &limits).unwrap() {
        PlacementDecision::Heterogeneous(plan) => {
            assert_eq!(plan.node_placement, explicit.node_placement);
            assert_eq!(plan.partitions, explicit.partitions);
            assert_eq!(plan.transfers, explicit.transfers);
            assert!(!plan.transfers.is_empty(), "a split needs transfers");
            let eps: std::collections::HashSet<_> = plan.node_placement.values().copied().collect();
            assert_eq!(eps.len(), 2, "nodes must span both providers");
        }
        other => panic!("expected Heterogeneous, got {other:?}"),
    }
}

#[test]
fn placement_source_borrows_dormant_catalog_and_still_checks_limits() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    graph.model_functions = kept_fused_add_relu_graph(false).model_functions;
    let providers = [cpu_slot(0)];
    let prepare = |limits: &OnnxLoadLimits| {
        nxrt_executor::placement_source(&graph, &providers, limits, executor_owns_node)
    };
    let (source, expanded) = prepare(&OnnxLoadLimits::default()).unwrap();
    assert!(!expanded);
    assert!(std::ptr::eq(source.as_ref(), &graph));
    let limited = OnnxLoadLimits {
        expanded_nodes: std::num::NonZeroUsize::new(graph.num_nodes()).unwrap(),
        ..OnnxLoadLimits::default()
    };
    assert!(matches!(
        prepare(&limited),
        Err(nxrt_executor::PreparationError::Load(
            nxrt_loader::LoaderError::LoadLimit {
                limit: "expanded_nodes",
                ..
            }
        ))
    ));
}

#[test]
fn mixed_placement_keeps_the_original_source_without_function_expansion() {
    let limits = OnnxLoadLimits::default();
    for ordered in [false, true] {
        let graph = build_chain(&["Relu", "Abs", "Neg"]);
        let first = graph.nodes().keys().next().unwrap();
        let original = std::ptr::from_ref(graph.node(first));
        let input = Tensor::from_f32(&[4], &[-2., 1., -3., 4.]).unwrap();
        let expected = reference(&graph, &[("x", &input)]);
        let primary = accel_slot(0, vec!["Relu"]).provider;
        let mut session = if ordered {
            crate::session_build::build_ordered_with_mode(
                graph,
                weights(),
                crate::ExecutionProviderOrder::new(primary)
                    .then(accel_slot(1, vec!["Abs"]).provider),
                false,
                true,
                Some(cpu_slot(2).provider),
                None,
                &limits,
            )
        } else {
            crate::session_build::build_with_heterogeneous_enabled(
                graph,
                weights(),
                primary,
                None,
                &limits,
            )
        }
        .unwrap();
        let plan = &session.routing().unwrap().program.plan;
        assert_eq!(plan.partitions.len(), if ordered { 3 } else { 2 });
        assert!(std::ptr::eq(original, session.graph().node(first)));
        let output = session.run(&[("x", &input)]).unwrap();
        assert_eq!(output[0].as_bytes(), expected[0].as_bytes());
    }
}

#[test]
fn ordered_session_prefers_first_whole_graph_provider() {
    use crate::{ExecutionProviderOrder, InferenceSession};

    let graph = build_chain(&["Relu", "Abs"]);
    let order = || {
        let mut whole = AcceleratorEp::new(vec!["Relu", "Abs"]);
        whole.device.index = 1;
        ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
            .then(Arc::new(whole))
            .then(cpu_slot(2).provider)
    };
    let ir_session = InferenceSession::from_graph_with_providers(
        graph.clone(),
        weights(),
        Path::new("."),
        order(),
        None,
    )
    .unwrap();
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
    let bytes_session = InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .execution_providers(order())
        .build()
        .unwrap();
    let tensor = Tensor::from_f32(&[4], &[-2.0, 1.0, -3.0, 4.0]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    for mut session in [ir_session, bytes_session] {
        assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
        assert!(session.heterogeneous_placement_report().is_none());
        assert_eq!(
            session.run(&inputs).unwrap()[0].as_bytes(),
            expected[0].as_bytes()
        );
    }
}

#[test]
fn ordered_session_can_select_a_whole_provider_for_symbolic_shapes() {
    let mut graph = build_chain(&["Relu", "Abs"]);
    let n = graph.create_symbol(Some("n".into()));
    let values = graph.values().iter().map(|(id, _)| id).collect::<Vec<_>>();
    for id in values {
        graph
            .value_mut(id)
            .set_shape(vec![nxrt_ir::Dim::Symbolic(n)]);
    }
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Relu"]).provider)
        .then(cpu_slot(1).provider);
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        None,
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::cpu());
    assert!(session.heterogeneous_placement_report().is_none());
    let input = Tensor::from_f32(&[3], &[-1.0, 3.0, 2.0]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        &[0.0, 3.0, 2.0]
    );
}

#[test]
fn ordered_session_selects_a_host_provider_for_the_whole_string_graph() {
    let mut secondary = AcceleratorEp::new(vec!["Neg", "StringConcat"]);
    secondary.device.index = 1;
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Neg"]).provider)
        .then(Arc::new(secondary));
    let mut session = crate::InferenceSession::from_graph_with_providers(
        string_then_numeric_graph(),
        weights(),
        Path::new("."),
        order,
        Some(cpu_slot(2).provider),
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
    assert!(session.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    let text =
        Tensor::from_strings(vec![4], ["a", "b", "", "z"].map(String::from).to_vec()).unwrap();
    let output = session.run(&[("x", &x), ("text", &text)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![-1., -2., -3., -4.]);
    assert_eq!(output[1].as_strings().unwrap(), &["aa", "bb", "", "zz"]);
}

#[test]
fn ordered_executor_keeps_automatic_cuda_string_split_but_not_in_strict_mode() {
    let order = || {
        let mut cuda = AcceleratorEp::new(vec!["Neg"]);
        cuda.device = DeviceId::new(DeviceType::Cuda, 0);
        cuda.enable_candidate_recovery();
        crate::ExecutionProviderOrder::new(Arc::new(cuda))
            .then(accel_slot(1, vec!["StringConcat"]).provider)
    };
    let graph = string_then_numeric_graph();
    let exec = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let report = exec.heterogeneous_placement_report().unwrap();
    assert!(report.contains("1 node(s) on cpu_ep"), "{report}");
    assert!(report.contains("1 node(s) on accel_ep"), "{report}");
    let error = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        true,
        false,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("strict CUDA must reject managed strings instead of probing host providers");
    assert!(matches!(
        error,
        crate::error::SessionError::HeterogeneousPlacementRequired { .. }
    ));
}

fn if_with_captured_inputs(cond_name: &str, then_branch: Graph, else_branch: Graph) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let cond = graph.create_named_value(cond_name, DataType::Bool, vec![]);
    let output = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    graph.add_input(cond);
    graph.add_output(output);
    let node = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
    for (attribute, mut branch) in [("then_branch", then_branch), ("else_branch", else_branch)] {
        branch.set_inputs(vec![]);
        branch.clear_opset_imports();
        graph.set_subgraph(node, attribute, branch);
    }
    graph
}

#[test]
fn whole_source_boundary_requires_captured_initializers_once_across_branches() {
    let mut graph = if_with_captured_inputs("cond", build_chain(&["Abs"]), build_chain(&["Neg"]));
    let x = graph.inputs()[0];
    let cond = graph.inputs()[1];
    graph.set_inputs(vec![cond]);
    graph.set_initializer(x, inline_f32(&[4], &[1.; 4]));
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let mut claim =
        SourceRegionClaim::from_membership(&view, &view.nodes().collect::<Vec<_>>(), |_| true);
    assert_eq!(claim.input_values, [cond, x]);
    claim.input_values.reverse();
    assert_eq!(ports.classify_boundary(&claim), SourceBoundary::ExactWhole);
    assert_eq!(claim.input_values, [x, cond]);
    claim.input_values.remove(0);
    assert_eq!(ports.classify_boundary(&claim), SourceBoundary::Incomplete);
}

#[test]
fn ordered_session_probes_even_the_unselected_nested_branch() {
    let mut graph = if_with_captured_inputs(
        "outer",
        if_with_captured_inputs("inner", build_chain(&["Abs"]), build_chain(&["Neg"])),
        build_chain(&["Abs"]),
    );
    let inner = graph.create_named_value("inner", DataType::Bool, vec![]);
    graph.add_input(inner);
    let mut secondary = AcceleratorEp::new(vec!["Abs", "Neg"]);
    secondary.device.index = 1;
    let order = crate::ExecutionProviderOrder::new(accel_slot(0, vec!["Abs"]).provider)
        .then(Arc::new(secondary));
    let mut session = crate::InferenceSession::from_graph_with_providers(
        graph,
        weights(),
        Path::new("."),
        order,
        None,
    )
    .unwrap();
    assert_eq!(session.device_id(), DeviceId::new(DeviceType::Mlx, 1));
    assert!(session.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let outer = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    for (inner, expected) in [(1, [1., 2., 3., 4.]), (0, [1., -2., 3., -4.])] {
        let inner = Tensor::from_raw(DataType::Bool, vec![], &[inner]).unwrap();
        let output = session
            .run(&[("x", &x), ("outer", &outer), ("inner", &inner)])
            .unwrap();
        assert_eq!(output[0].to_vec_f32(), expected);
    }
}

#[test]
fn ordered_executor_uses_explicit_fallback_for_an_unsplittable_sequence_graph() {
    let mut graph = build_chain(&["Neg"]);
    let value = graph.outputs()[0];
    let sequence = graph.create_value(DataType::Float32, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(value)],
        vec![sequence],
    ));
    let output = graph.create_named_value("len", DataType::Int64, vec![]);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceLength",
        vec![Some(sequence)],
        vec![output],
    ));
    graph.set_outputs(vec![output]);
    let order = || {
        crate::ExecutionProviderOrder::new(accel_slot(0, vec![]).provider)
            .then(accel_slot(1, vec![]).provider)
    };
    let error = crate::session_build::build_ordered_with_mode(
        graph.clone(),
        weights(),
        order(),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .err()
    .expect("an ineligible split must not introduce an implicit CPU provider");
    assert!(matches!(
        error,
        crate::error::SessionError::OrderedProviderDeclined { .. }
    ));
    let mut executor = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order(),
        false,
        true,
        Some(cpu_slot(2).provider),
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(executor.device_id(), DeviceId::cpu());
    assert!(executor.heterogeneous_placement_report().is_none());
    let x = Tensor::from_f32(&[4], &[1., 2., 3., 4.]).unwrap();
    assert_eq!(
        executor.run(&[("x", &x)]).unwrap()[0].as_bytes(),
        &1_i64.to_ne_bytes()
    );
}

#[test]
fn ordered_session_uses_compiled_host_offers_after_whole_provider_declines() {
    check_ordered_host_offers(None, Default::default());
}

#[test]
fn ordered_session_keeps_host_region_cover_after_discrete_decline() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (fallback, fail_compile) in [
        (None, false),
        (None, true),
        (Some(cpu_slot(3).provider), false),
    ] {
        let mut device = AcceleratorEp::new(vec![]);
        device.device = DeviceId::new(DeviceType::Custom(42), 0);
        let host_providers: Vec<_> = nodes
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                let node = graph.node(id);
                let mut host = AcceleratorEp::new(vec![]);
                host.host_model_paths = Some(ModelPathLog::default());
                host.host_offers = Some(vec![SourceRegionClaim {
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    lowered_work: None,
                }]);
                host.return_host_artifact = !fail_compile || i == 0;
                Arc::new(host)
            })
            .collect();
        let order = host_providers.iter().fold(
            crate::ExecutionProviderOrder::new(Arc::new(device)),
            |order, host| order.then(host.clone()),
        );
        let built = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            true,
            fallback.clone(),
            None,
            &OnnxLoadLimits::default(),
        );
        if fail_compile {
            let error = built
                .err()
                .expect("an accepted Host Compile failure is terminal");
            assert!(
                error.to_string().contains("recorded model source path"),
                "{error}"
            );
            assert_eq!(
                host_providers[1].compiled_host_claims.lock().unwrap().len(),
                1
            );
            continue;
        }
        let mut session = built
            .expect("a declined discrete candidate must not hide a complete Host region cover");
        if let Some(fallback) = &fallback {
            assert!(Arc::ptr_eq(session.allocation_provider(), fallback));
            assert!(session.routing().is_none());
            for host in &host_providers {
                assert_eq!(
                    host.host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    1
                );
                assert!(host.compiled_host_claims.lock().unwrap().is_empty());
            }
        } else {
            let routes = session.routing().expect("retain the declared Host regions");
            let [first, second] = routes.program.plan.partitions.as_slice() else {
                panic!("expected exactly two Host regions");
            };
            for (i, region) in [first, second].into_iter().enumerate() {
                assert_eq!(region.ep, EpId(i as u32 + 1));
                assert_eq!(region.nodes, [nodes[i]]);
                assert!(matches!(
                    region.execution,
                    PartitionExecution::CompiledHost(_)
                ));
                assert_eq!(
                    host_providers[i].compiled_host_claims.lock().unwrap().len(),
                    1
                );
            }
        }
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_host_cover_prefers_a_valid_whole_offer_over_its_fragments() {
    let mut graph = build_chain(&["Neg", "Relu", "Tanh"]);
    let nodes = graph.topological_order().unwrap();
    let intermediate = graph.node(nodes[0]).output_values().next().unwrap();
    let rows = graph.intern_symbol("private_rows");
    graph.value_mut(intermediate).set_shape(vec![rows.into()]);
    let cache = GraphViewCache::build(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let indices: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
    };
    let [head, tail] = [offer(&nodes[..2]), offer(&nodes[2..])];
    let provider = |slot, offers| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        ProviderPlacement {
            ep: EpId(slot),
            provider: Arc::new(provider),
        }
    };
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    for (symbolic_port, earlier_region) in [(false, false), (true, false), (false, true)] {
        let mut whole = offer(&nodes);
        if symbolic_port {
            whole.output_values.push(intermediate);
        }
        let mut providers = Vec::new();
        if earlier_region {
            providers.push(provider(0, vec![head.clone()]));
        }
        let offers = if symbolic_port {
            vec![whole, head.clone(), tail.clone()]
        } else {
            vec![head.clone(), tail.clone(), whole]
        };
        providers.push(provider(1, offers));
        let plan = OrderedHostSource::new(&Arc::new(graph.clone()), &weights, &limits, None)
            .plan(&mut providers, Default::default(), None)
            .unwrap()
            .expect("complete Host cover");
        let selected: Vec<_> = plan
            .partitions
            .iter()
            .map(|region| (region.ep, region.nodes.as_slice()))
            .collect();
        let expected = if symbolic_port || earlier_region {
            vec![
                (EpId(u32::from(!earlier_region)), &nodes[..2]),
                (EpId(1), &nodes[2..]),
            ]
        } else {
            vec![(EpId(1), nodes.as_slice())]
        };
        assert_eq!(
            selected, expected,
            "symbolic_port={symbolic_port}, earlier_region={earlier_region}"
        );
    }
}

#[test]
fn priority_host_covers_skip_unusable_overlapping_offers() {
    #[derive(Debug)]
    enum Cut {
        SymbolicPort,
        OverflowingPort,
        RepeatedSymbol,
        Unification,
        Derivation,
    }

    let weights = weights();
    let limits = OnnxLoadLimits::default();
    for cut in [
        Cut::SymbolicPort,
        Cut::OverflowingPort,
        Cut::RepeatedSymbol,
        Cut::Unification,
        Cut::Derivation,
    ] {
        let mut graph = build_chain(&["Neg", "Relu", "Tanh", "Abs", "Relu"]);
        let nodes = graph.topological_order().unwrap();
        let rows = graph.intern_symbol("private_rows");
        let value = graph.node(nodes[0]).output_values().next().unwrap();
        graph.value_mut(value).set_shape(match cut {
            Cut::OverflowingPort => static_shape([usize::MAX / size_of::<f32>() + 1]),
            _ => vec![rows.into()],
        });
        let splits_relation = !matches!(cut, Cut::SymbolicPort | Cut::OverflowingPort);
        if splits_relation {
            let other = if matches!(cut, Cut::RepeatedSymbol) {
                rows
            } else {
                graph.intern_symbol("related_rows")
            };
            let value = graph.node(nodes[2]).output_values().next().unwrap();
            graph.value_mut(value).set_shape(vec![other.into()]);
            match cut {
                Cut::Unification => graph.symbol_unifications.push((rows, other)),
                Cut::Derivation => graph.symbol_derivations.push((rows, other)),
                _ => {}
            }
        }
        let cache = source_view_cache(&graph).unwrap();
        let view = nxrt_ir::GraphView::new(&graph, &cache);
        let offer = |members: &[NodeId]| {
            let indices: Vec<_> = members
                .iter()
                .map(|&id| view.node_index(id).unwrap())
                .collect();
            SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
        };
        let head_len = if splits_relation { 4 } else { 2 };
        let bad = offer(&nodes[..if splits_relation { 2 } else { 1 }]);
        let head = offer(&nodes[..head_len]);
        let tail = nodes[head_len..]
            .iter()
            .map(|id| offer(std::slice::from_ref(id)))
            .collect();
        let provider = |slot, offers| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_offers = Some(offers);
            ProviderPlacement {
                ep: EpId(slot),
                provider: Arc::new(provider),
            }
        };
        let providers = [provider(0, vec![bad.clone(), head]), provider(1, tail)];
        let graph = Arc::new(graph);
        for ordered in [true, false] {
            let mut providers = providers.clone();
            let plan = if ordered {
                OrderedHostSource::new(&graph, &weights, &limits, None).plan(
                    &mut providers,
                    Default::default(),
                    None,
                )
            } else {
                plan_automatic_host_cover(
                    &graph,
                    &mut providers,
                    &weights,
                    &limits,
                    None,
                    Default::default(),
                    None,
                )
                .map(AutomaticHostCover::into_plan)
            }
            .unwrap_or_else(|error| panic!("ordered={ordered}, cut={cut:?}: {error}"))
            .expect("complete compiled Host cover");
            assert!(plan.is_compiled_host_cover());
            assert_eq!(plan.partitions[0].nodes, nodes[..head_len]);
            assert!(
                nodes[head_len..]
                    .iter()
                    .all(|id| plan.node_placement[id] == EpId(1))
            );
        }
        let mut providers = [provider(0, vec![bad]), providers[1].clone()];
        let prepare = || panic!("a rejected {cut:?} offer cannot request fallback preparation");
        assert!(matches!(
            plan_automatic_host_cover(
                &graph,
                &mut providers,
                &weights,
                &limits,
                None,
                Default::default(),
                Some(&prepare),
            )
            .unwrap(),
            AutomaticHostCover::NoRetainedRegion
        ));
    }
}

#[test]
fn priority_host_cover_recovers_from_an_incomplete_greedy_prefix() {
    let graph = Arc::new(build_chain(&["Neg", "Relu", "Tanh", "Abs"]));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let order = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let indices: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
    };
    for (ordered, alternate, exclusive, independent_tail) in [
        (true, Some(0), false, true),
        (false, Some(0), false, true),
        (true, Some(1), false, true),
        (false, Some(1), false, true),
        (true, Some(2), false, true),
        (true, None, false, true),
        (true, Some(0), true, true),
        (false, Some(0), true, true),
        (true, Some(0), false, false),
    ] {
        let mut primary = AcceleratorEp::new(vec![]);
        let primary_queries = ModelPathLog::default();
        primary.host_model_paths = Some(primary_queries.clone());
        let mut first = vec![offer(&order[..2])];
        if alternate == Some(0) && !exclusive && independent_tail {
            first.extend((1..80).map(|bytes| SourceRegionClaim {
                lowered_work: Some(Arc::from([KernelStructure::from_bytes(bytes)])),
                ..offer(&order[..2])
            }));
        }
        if let Some(alternate) = alternate {
            first.push(offer(&order[alternate..=alternate]));
        }
        primary.host_offers = Some(first);

        let mut terminal = AcceleratorEp::new(vec![]);
        terminal.device = DeviceId::cpu();
        let terminal_queries = ModelPathLog::default();
        terminal.host_model_paths = Some(terminal_queries.clone());
        // The residual Abs is valid only for the retained query. Recovery
        // must not use it to complete a different set of source cuts.
        terminal.host_retained_offers = Some(if alternate == Some(2) {
            Vec::new()
        } else {
            vec![offer(&order[3..])]
        });
        terminal.host_offers = Some(if independent_tail {
            vec![offer(&order[1..]), offer(&order), offer(&order[..1])]
        } else {
            vec![offer(&order[1..3]), offer(&order[..1])]
        });
        terminal.exclusive_host = exclusive;
        let terminal = Arc::new(terminal);
        let calls = std::cell::Cell::new(0);
        let prepare = || -> Result<Option<Arc<dyn ExecutionProvider>>> {
            calls.set(calls.get() + 1);
            Ok(Some(terminal.clone()))
        };
        let mut providers = [
            ProviderPlacement {
                ep: EpId(0),
                provider: Arc::new(primary),
            },
            ProviderPlacement {
                ep: EpId(1),
                provider: terminal.clone(),
            },
        ];
        let result = if ordered {
            OrderedHostSource::new(&graph, &weights, &limits, None).plan(
                &mut providers,
                Default::default(),
                Some((HostTerminal::Configured, &prepare)),
            )
        } else {
            plan_automatic_host_cover(
                &graph,
                &mut providers,
                &weights,
                &limits,
                None,
                Default::default(),
                Some(&prepare),
            )
            .map(AutomaticHostCover::into_plan)
        };
        if alternate == Some(0) && !exclusive && independent_tail {
            let plan = result
                .unwrap()
                .expect("the issued offers form a mixed cover");
            let [head, tail] = plan.partitions.as_slice() else {
                panic!("recovery must preserve the earliest provider's contribution");
            };
            assert_eq!(head.ep, EpId(0));
            assert_eq!(head.nodes, order[..1]);
            assert_eq!(tail.ep, EpId(1));
            assert_eq!(tail.nodes, order[1..]);
            assert!(plan.is_compiled_host_cover());
            assert!(Arc::ptr_eq(plan.legalized_graph.as_ref().unwrap(), &graph));
        } else if ordered && exclusive {
            assert!(
                matches!(result, Err(SessionError::UnsupportedOp { reason, .. })
                    if reason.contains("requires exclusive graph ownership")
                        && reason.contains("cannot complete another provider's retained regions"))
            );
        } else {
            assert!(matches!(result, Err(SessionError::UnsupportedOp { .. })));
        }
        let queried_terminal = !ordered || !exclusive;
        assert_eq!(calls.get(), usize::from(queried_terminal));
        assert_eq!(primary_queries.lock().unwrap().len(), 1);
        assert_eq!(
            terminal_queries.lock().unwrap().len(),
            usize::from(queried_terminal)
                + usize::from(matches!(alternate, Some(0 | 1)) && !exclusive),
        );
        assert!(terminal.compiled_host_claims.lock().unwrap().is_empty());
    }
}

#[test]
fn host_completion_recovers_when_the_greedy_cover_exposes_a_symbolic_edge() {
    let mut graph = build_chain(&["Relu", "Neg"]);
    let ids = graph.topological_order().unwrap();
    let intermediate = graph.node(ids[0]).output_values().next().unwrap();
    let rows = graph.intern_symbol("rows");
    graph.value_mut(intermediate).set_shape(vec![rows.into()]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let nodes: Vec<_> = view.nodes().collect();
    let offer = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |index| members.contains(&index))
    };
    let host = cpu_slot(0);
    let claims = [offer(&nodes[..1]), offer(&nodes[1..]), offer(&nodes)];
    let validate =
        |candidate: &[&SourceRegionClaim]| validate_host_completion(&graph, &host, &[], candidate);
    let selected = select_closed_host_offers(
        &ports,
        &[],
        &HashSet::new(),
        claims.iter(),
        Some((&graph, HostCompletion::ValidateGreedy(&validate))),
    )
    .unwrap();
    assert_eq!(
        selected,
        [&claims[2]],
        "a complete greedy cover is not valid when it exposes a symbolic edge"
    );
    validate(&selected).unwrap();

    let selected = select_closed_host_offers(
        &ports,
        &[],
        &HashSet::new(),
        claims[..2].iter(),
        Some((&graph, HostCompletion::ValidateGreedy(&validate))),
    )
    .unwrap();
    assert_eq!(selected, [&claims[0], &claims[1]]);
    let error = validate(&selected).unwrap_err();
    assert!(error.to_string().contains("symbolic shape"), "{error}");
}

#[test]
fn host_completion_does_not_rescan_disjoint_incomplete_offers() {
    let graph = build_chain(&["Neg", "Relu", "Abs"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let offers = view
        .nodes()
        .take(2)
        .map(|node| SourceRegionClaim::from_membership(&view, &[node], |member| member == node))
        .collect::<Vec<_>>();
    let visits = std::cell::Cell::new(0);
    let selected = select_closed_host_offers(
        &ports,
        &[],
        &HashSet::new(),
        offers.iter().inspect(|_| visits.set(visits.get() + 1)),
        Some((
            &graph,
            HostCompletion::ValidateGreedy(&|_| panic!("the offers cannot complete the cover")),
        )),
    )
    .unwrap();
    assert_eq!(selected, offers.iter().collect::<Vec<_>>());
    assert_eq!(visits.get(), offers.len());
}

#[test]
fn host_completion_does_not_spend_trials_on_repeated_prefixes() {
    let graph = build_chain(&["Neg", "Relu", "Abs"]);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let ports = OrtGraphView::new(&view);
    let nodes: Vec<_> = view.nodes().collect();
    let claim = |members: &[nxrt_ir::NodeIndex]| {
        SourceRegionClaim::from_membership(&view, members, |index| members.contains(&index))
    };
    let mut offers = vec![claim(&nodes[..2]); 80];
    for (index, offer) in offers.iter_mut().enumerate().skip(1) {
        offer.lowered_work = Some(Arc::from([KernelStructure::from_bytes(index as u64)]));
    }
    offers.extend([claim(&nodes[..1]), claim(&nodes[1..])]);
    let selected = select_closed_host_offers(
        &ports,
        &[],
        &HashSet::new(),
        offers.iter(),
        Some((&graph, HostCompletion::ValidateGreedy(&|_| Ok(())))),
    )
    .unwrap();
    let ids = graph.topological_order().unwrap();
    assert_eq!(
        selected
            .iter()
            .map(|offer| offer.node_ids.as_slice())
            .collect::<Vec<_>>(),
        [&ids[..1], &ids[1..]],
        "identical dead-end invocations must not hide a complete cover",
    );
}

#[test]
fn priority_host_recovery_tries_the_gap_before_optional_cuts() {
    let graph = Arc::new(build_chain(&["Relu"; 19]));
    let nodes = graph.topological_order().unwrap();
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let indices: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
    };
    let mut primary = AcceleratorEp::new(vec![]);
    primary.host_model_paths = Some(ModelPathLog::default());
    let mut offers = vec![offer(&nodes[..2]), offer(&nodes[..1])];
    for pair in nodes[2..nodes.len() - 1].chunks_exact(2) {
        offers.extend([offer(pair), offer(&pair[..1]), offer(&pair[1..])]);
    }
    primary.host_offers = Some(offers);

    let mut terminal = AcceleratorEp::new(vec![]);
    terminal.host_model_paths = Some(ModelPathLog::default());
    terminal.host_retained_offers = Some(vec![]);
    terminal.host_offers = Some(vec![offer(&nodes[1..])]);
    let mut providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(primary),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(terminal),
        },
    ];
    let plan = OrderedHostSource::new(&graph, &weights(), &OnnxLoadLimits::default(), None)
        .plan(&mut providers, Default::default(), None)
        .unwrap()
        .expect("recovery must try the only offer for the gap within the trial limit");
    let [head, tail] = plan.partitions.as_slice() else {
        panic!("the unique complete cover uses both providers");
    };
    assert_eq!(head.ep, EpId(0));
    assert_eq!(head.nodes, nodes[..1]);
    assert_eq!(tail.ep, EpId(1));
    assert_eq!(tail.nodes, nodes[1..]);
}

#[test]
fn priority_host_recovery_keeps_pivot_order_when_deduplicating_invocations() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let input = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(input);
    let nodes: Vec<_> = (0..9)
        .map(|index| {
            let output =
                graph.create_named_value(format!("y{index}"), DataType::Float32, static_shape([4]));
            graph.add_output(output);
            graph.insert_node(Node::new(
                NodeId(0),
                "Relu",
                vec![Some(input)],
                vec![output],
            ))
        })
        .collect();
    let graph = Arc::new(graph);
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let offer = |members: &[NodeId]| {
        let indices: Vec<_> = members
            .iter()
            .map(|&id| view.node_index(id).unwrap())
            .collect();
        SourceRegionClaim::from_membership(&view, &indices, |index| indices.contains(&index))
    };
    let greedy = offer(&[nodes[0], nodes[8]]);
    let repeat = SourceRegionClaim {
        lowered_work: Some(Arc::from([KernelStructure::from_bytes(16)])),
        ..greedy.clone()
    };
    let flexible = nodes[1..7].iter().map(|&id| offer(&[id]));
    let mut primary = AcceleratorEp::new(Vec::new());
    primary.host_model_paths = Some(ModelPathLog::default());
    primary.host_offers = Some(
        [greedy, repeat, offer(&nodes[..1])]
            .into_iter()
            .chain(flexible.clone())
            .collect(),
    );
    let gap = offer(&nodes[7..]);
    let mut other_order = gap.clone();
    other_order.output_values.reverse();
    let mut terminal = AcceleratorEp::new(Vec::new());
    terminal.host_model_paths = Some(ModelPathLog::default());
    terminal.host_retained_offers = Some(Vec::new());
    terminal.host_offers = Some([gap, other_order].into_iter().chain(flexible).collect());
    let mut providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(primary),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(terminal),
        },
    ];
    // Moving node 0 ahead of the mandatory gap after deduplication would
    // spend the trial budget on all the flexible choices below its dead end.
    let plan = OrderedHostSource::new(&graph, &weights(), &OnnxLoadLimits::default(), None)
        .plan(&mut providers, Default::default(), None)
        .unwrap()
        .expect("dropping estimate variants must not make the valid cover unreachable");
    assert_eq!(
        plan.node_placement,
        nodes
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, EpId(u32::from(index >= 7))))
            .collect()
    );
}

#[test]
fn ordered_host_selection_preserves_custom_context_preparation() {
    let mut primary = AcceleratorEp::new(vec!["Neg"]);
    primary.device = DeviceId::cpu();
    primary.handles_ep_context = true;
    primary.host_model_paths = Some(ModelPathLog::default());
    let primary = Arc::new(primary);
    let owner: Arc<dyn ExecutionProvider> = primary.clone();
    let mut session = crate::session_build::build_ordered_with_mode(
        build_chain(&["Neg"]),
        weights(),
        crate::ExecutionProviderOrder::new(owner.clone()).then(cpu_slot(1).provider),
        false,
        true,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
    assert!(
        primary
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty()
    );
    let input = Tensor::from_f32(&[4], &[1., -2., 3., -4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-1., 2., -3., 4.]
    );
}

#[test]
fn ordered_whole_selection_distinguishes_incomplete_and_invalid_earlier_offers() {
    let graph = build_chain(&["Neg", "Relu"]);
    let id = graph.topological_order().unwrap()[0];
    let node = graph.node(id);
    let whole = cpu_slot(1).provider;
    for invalid in [false, true] {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(vec![SourceRegionClaim {
            node_ids: if invalid { vec![id, id] } else { vec![id] },
            input_values: node.input_values().collect(),
            output_values: node.output_values().collect(),
            lowered_work: None,
        }]);
        let provider = Arc::new(provider);
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            crate::ExecutionProviderOrder::new(provider.clone()).then(whole.clone()),
            false,
            true,
            None,
            None,
            &OnnxLoadLimits::default(),
        );
        assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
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
        if invalid {
            let error = result.err().expect("invalid claims cannot grant a retry");
            assert!(
                matches!(&error, SessionError::Ep(nxrt_ep_api::EpError::KernelFailed(message))
                if message.contains("accel_ep") && message.contains("is repeated")),
                "{error}"
            );
        } else {
            let plan = result.unwrap();
            assert!(plan.single().is_some());
            assert!(Arc::ptr_eq(plan.allocation_provider(), &whole));
        }
    }
}

#[test]
fn ordered_session_accepts_a_whole_host_offer_after_a_previous_registration_declines() {
    let graph = build_chain(&["Neg"]);
    let (id, node) = graph.nodes().iter().next().unwrap();
    let offer = SourceRegionClaim {
        node_ids: vec![id],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: None,
    };
    let limits = OnnxLoadLimits::default();
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (hetero_enabled, fail_compile) in [(false, false), (true, false), (true, true)] {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(vec![offer.clone()]);
        provider.return_host_artifact = !fail_compile;
        let provider = Arc::new(provider);
        let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
            .then(provider.clone());
        let result = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights(),
            order,
            false,
            hetero_enabled,
            Some(cpu_slot(2).provider),
            None,
            &limits,
        );
        assert_eq!(
            provider.compiled_host_claims.lock().unwrap().as_slice(),
            std::slice::from_ref(&offer)
        );
        if fail_compile {
            let error = result
                .err()
                .expect("an accepted compile failure is terminal");
            assert!(error.to_string().contains("recorded model source path"));
            continue;
        }
        let mut plan = result.unwrap();
        let routes = plan
            .routing()
            .expect("retain the declared whole Host offer");
        let [region] = routes.program.plan.partitions.as_slice() else {
            panic!("expected exactly one compiled Host region");
        };
        assert_eq!(region.ep, EpId(1));
        assert!(matches!(
            region.execution,
            PartitionExecution::CompiledHost(_)
        ));
        assert!(routes.program.plan.transfers.is_empty());
        assert_eq!(
            plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [1., -2., 3., -4.]
        );
    }

    let mut fallback = AcceleratorEp::new(vec!["Neg"]);
    fallback.device = DeviceId::cpu();
    fallback.host_model_paths = Some(ModelPathLog::default());
    fallback.host_offers = Some(vec![offer]);
    let fallback = Arc::new(fallback);
    let order = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
        .then(Arc::new(AcceleratorEp::new(vec![])));
    let mut plan = crate::session_build::build_ordered_with_mode(
        graph,
        weights(),
        order,
        false,
        true,
        Some(fallback.clone()),
        None,
        &limits,
    )
    .unwrap();
    assert!(
        plan.single().is_some(),
        "an appended-only offer must not win"
    );
    assert!(
        fallback
            .host_model_paths
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .is_empty(),
        "the fallback cannot supply the first offer"
    );
    assert!(fallback.compiled_host_claims.lock().unwrap().is_empty());
    assert_eq!(
        plan.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [1., -2., 3., -4.]
    );
}

#[test]
fn automatic_whole_host_offer_binds_once_without_ordinary_preparation() {
    let graph = build_chain(&["Neg"]);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let (node_id, node) = graph.nodes().iter().next().unwrap();
    let offer = SourceRegionClaim {
        node_ids: vec![node_id],
        input_values: node.input_values().collect(),
        output_values: node.output_values().collect(),
        lowered_work: None,
    };
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for hetero_enabled in [true, false] {
        for (closed, compile_ok) in [(true, true), (false, true), (true, false), (false, false)] {
            let forks = Arc::new(AtomicUsize::new(0));
            let mut fallback = AcceleratorEp::new(vec!["Neg"]);
            fallback.device = DeviceId::cpu();
            fallback.host_compiler_forks = Some(forks.clone());

            let mut provider = AcceleratorEp::new(vec!["Neg"]);
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.host_source_addresses = Some(Mutex::default());
            provider.host_offers = Some(vec![offer.clone()]);
            provider.compiled_regions_only = closed;
            provider.host_search_events = Some(Mutex::default());
            provider.return_host_artifact = compile_ok;
            // Re-entering ordinary preparation would trigger both a decline
            // and a failed rollback, even though the compiler accepted Neg.
            provider.legacy_optimizer_decline = Some("unexpected ordinary preparation");
            provider.host_rollback_failure = true;
            provider.automatic_host_fallback = Some(Arc::new(fallback));
            let provider = Arc::new(provider);
            let result = crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                crate::ExecutionProviderOrder::new(provider.clone()),
                false,
                hetero_enabled,
                None,
                None,
                &limits,
            );
            assert_eq!(forks.load(Ordering::Relaxed), 0);
            let events = provider
                .host_search_events
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .clone();
            assert!(!events.contains(&"whole decline"), "{events:?}");
            assert_eq!(
                provider
                    .host_model_paths
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .len(),
                2
            );
            assert_eq!(provider.compiled_host_claims.lock().unwrap().len(), 1);
            if !compile_ok {
                let error = result
                    .err()
                    .expect("a failed accepted compilation is terminal");
                assert!(
                    error.to_string().contains("recorded model source path"),
                    "{error}"
                );
                continue;
            }
            let mut plan = result.unwrap();
            let owner: Arc<dyn ExecutionProvider> = provider.clone();
            assert!(Arc::ptr_eq(plan.allocation_provider(), &owner));
            let routes = plan.routing().expect("reuse the complete Host offer");
            assert!(routes.program.build.extracted_fallback.is_none());
            let source = routes.program.plan.legalized_graph.as_ref().unwrap();
            let address = std::ptr::from_ref(source.as_ref()).addr();
            assert_eq!(
                *provider
                    .host_source_addresses
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap(),
                [address, address],
            );
            assert_eq!(routes.program.plan.partitions.len(), 1);
            assert_eq!(routes.program.plan.partitions[0].ep, EpId(0));
            assert!(routes.program.plan.transfers.is_empty());
            assert_eq!(
                plan.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [1., -2., 3., -4.]
            );
        }
    }
}

#[test]
fn session_keeps_a_complete_multi_region_host_cover_on_one_provider() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new().unwrap();
    let ledger = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, ledger).unwrap())
        .unwrap();
    let mut graph = build_chain(&["Neg", "Relu"]);
    graph.add_output(graph.inputs()[0]);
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
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for ordered in [false, true] {
        let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
        fallback.device = DeviceId::cpu();
        let fallback: Arc<dyn ExecutionProvider> = Arc::new(fallback);
        // This provider can compile the two source offers, but does not
        // accept them as a whole graph or as standalone leaf kernels.
        let mut provider = AcceleratorEp::new(vec![]);
        provider.inner = CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_source_addresses = Some(Mutex::default());
        provider.host_offers = Some(offers.clone());
        provider.return_host_artifact = true;
        provider.automatic_host_fallback = Some(fallback.clone());
        let provider = Arc::new(provider);
        let order = if ordered {
            let mut declined = AcceleratorEp::new(vec![]);
            declined.device = DeviceId::new(DeviceType::Mlx, 1);
            crate::ExecutionProviderOrder::new(Arc::new(declined)).then(provider.clone())
        } else {
            crate::ExecutionProviderOrder::new(provider.clone())
        };
        let build = |hetero_enabled| {
            crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                order.clone(),
                false,
                hetero_enabled,
                Some(fallback.clone()),
                None,
                &limits,
            )
        };
        let owner: Arc<dyn ExecutionProvider> = provider.clone();
        if ordered {
            let whole = cpu_slot(1).provider;
            let plan = crate::session_build::build_ordered_with_mode(
                graph.clone(),
                weights.clone(),
                crate::ExecutionProviderOrder::new(provider.clone()).then(whole),
                false,
                false,
                None,
                None,
                &limits,
            )
            .unwrap();
            assert!(Arc::ptr_eq(plan.allocation_provider(), &owner));
            let selected = &plan
                .routing()
                .expect("first registration covers both nodes")
                .program
                .plan;
            assert_eq!(selected.partitions.len(), 2);
            assert!(
                selected
                    .partitions
                    .iter()
                    .all(|part| part.ep == EpId(0) && part.is_compiled_host())
            );
            assert_eq!(
                std::mem::take(&mut *provider.compiled_host_claims.lock().unwrap()),
                offers
            );
        }
        for hetero_enabled in [false, true] {
            let source_addresses = provider.host_source_addresses.as_ref().unwrap();
            source_addresses.lock().unwrap().clear();
            let mut plan = build(hetero_enabled).unwrap_or_else(|error| {
                panic!("ordered={ordered}, hetero={hetero_enabled}: {error}")
            });
            let routes = plan.routing().expect("retain the selected Host regions");
            let source = routes.program.plan.legalized_graph.as_deref().unwrap();
            assert_eq!(
                *source_addresses.lock().unwrap(),
                [std::ptr::from_ref(source).addr(); 3],
                "the selected offer and both Compiles must use the exact discovery graph",
            );
            assert_eq!(routes.program.plan.partitions.len(), 2);
            assert!(routes.program.plan.transfers.is_empty());
            assert!(routes.program.plan.partitions.iter().all(|region| {
                region.ep == EpId(u32::from(ordered))
                    && matches!(region.execution, PartitionExecution::CompiledHost(_))
            }));
            assert_eq!(plan.device_id(), provider.device_id());
            assert_eq!(
                std::mem::take(&mut *provider.compiled_host_claims.lock().unwrap()),
                offers
            );
            assert!(Arc::ptr_eq(plan.allocation_provider(), &owner));
            let slot = ProviderPlacement {
                ep: EpId(u32::from(ordered)),
                provider: provider.clone(),
            };
            let error = routes
                .program
                .plan
                .clone()
                .into_session(&graph, &Arc::new(WeightStore::new()), &[slot], &limits)
                .and_then(|mut session| session.run(&[("x", &input)]))
                .expect_err(
                    "ordinary placement must retain the initializer store used for discovery",
                );
            assert!(
                error
                    .to_string()
                    .contains("initializer store from discovery"),
                "{error}"
            );
            let output = plan.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].to_vec_f32(), [1., 0., 3., 0.]);
            assert_eq!(output[1].to_vec_f32(), input.to_vec_f32());
            assert!(output[1].managed_allocation_identity().is_some());
        }
    }

    // The appended fallback's own offers must not win the ordered split
    // search by themselves; the ordinary whole-session fallback still works.
    let mut fallback = AcceleratorEp::new(vec!["Neg", "Relu"]);
    fallback.device = DeviceId::cpu();
    fallback.host_model_paths = Some(ModelPathLog::default());
    fallback.host_offers = Some(offers);
    fallback.automatic_host_fallback = Some(cpu_slot(3).provider);
    let fallback = Arc::new(fallback);
    let ordered = crate::ExecutionProviderOrder::new(Arc::new(AcceleratorEp::new(vec![])))
        .then(Arc::new(AcceleratorEp::new(vec![])));
    for hetero_enabled in [false, true] {
        let mut plan = crate::session_build::build_ordered_with_mode(
            graph.clone(),
            weights.clone(),
            ordered.clone(),
            false,
            hetero_enabled,
            Some(fallback.clone()),
            None,
            &limits,
        )
        .unwrap();
        assert!(plan.single().is_some());
        assert!(fallback.compiled_host_claims.lock().unwrap().is_empty());
        assert_eq!(
            fallback
                .host_model_paths
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .len(),
            0,
            "a completion-only fallback cannot offer the first region"
        );
        assert_eq!(
            plan.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn ordered_host_resources_allow_compiled_offers_without_funding_an_unused_fallback() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, Tier};
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager};
    let manager = ProcessMemoryManager::new().unwrap();
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1 << 20,
        0,
    )));
    let memory = CpuMemoryResources::default()
        .with_buffer_memory(CpuBufferMemory::governed(&manager, books.clone()).unwrap())
        .unwrap();
    let cpu = CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
    let resources = nxrt_ep_api::resources::ExecutionResources::new(
        cpu.resource_domain().unwrap().clone(),
        Vec::new(),
    )
    .unwrap();
    check_ordered_host_offers(Some(Arc::new(resources)), memory);
    drop(cpu);
    assert_eq!(books.used(Tier::Host), 0);
}
