use super::*;

#[test]
pub(super) fn controlled_compile_only_hosts_select_closed_custom_source_offers() {
    let (graph, [inv, neg]) = custom_inverse_negation_graph();
    let inverse = graph.node(inv).outputs()[0].unwrap();
    let weights = weights();
    let limits = OnnxLoadLimits::default();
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
    let order = crate::ExecutionProviderOrder::new(provider("linalg_inv", false))
        .then(provider("Neg", false));
    let build = |control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order.clone())
            .placement_control(control)
            .build()
    };
    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let cpu = cpu_slot(0).provider;
    let mut exclusive_source = graph.clone();
    exclusive_source.set_opset_import("", 17);
    let exclusive = |owner: Arc<dyn ExecutionProvider>| {
        crate::InferenceSession::builder()
            .model_graph(exclusive_source.clone(), weights.clone())
            .execution_providers(crate::ExecutionProviderOrder::new(cpu.clone()).then(owner))
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build()
    };
    let owner: Arc<dyn ExecutionProvider> = linked_compile_only_cpu(&weights, limits);
    let mut exclusive_session =
        exclusive(owner.clone()).expect("the required Host compiler can cover the authored source");
    let plan = exclusive_session.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(inv, EpId(1)), (neg, EpId(1))])
    );
    assert!(plan.transfers.is_empty());
    assert!(Arc::ptr_eq(
        exclusive_session.exec.allocation_provider(),
        &owner
    ));
    assert_eq!(exclusive_session.graph().opset_import(""), Some(17));
    assert_eq!(
        exclusive_session.graph().node(inv).domain(),
        nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN
    );
    let x = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
    assert_eq!(
        exclusive_session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [-0.5, 0., 0., -0.25]
    );
    let error = exclusive(provider("linalg_inv", false))
        .err()
        .expect("the standalone registration must not complete an exclusive cover");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("EpId(1)") && placement_summary.contains("ai.onnx::Neg")),
        "{error}"
    );
    assert_eq!(compiled.load(Ordering::SeqCst), 0);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);

    let mut authored = graph.clone();
    authored.set_opset_import("", 17);
    let authored = crate::InferenceSession::builder()
        .model_graph(authored, weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(cpu.clone()).then(provider("linalg_inv", false)),
        )
        .placement_control(
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([inv].into()), EpId(1)),
        )
        .build();
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            matches!(authored, Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                if placement_summary.contains("no compatible closed Host offer")
                    && placement_summary.contains("ai.onnx::Neg"))
        );
        let error = build(PlacementControl::new())
            .err()
            .expect("the two partial offers cannot form a homogeneous cover");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("NXRT_HETERO=0 forbids mixed covers")),
            "{error}"
        );
        assert_eq!(compiled.load(Ordering::SeqCst), 0);

        let all_host = linked_compile_only_cpu(&weights, limits);
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(provider("Neg", false)).then(all_host.clone()),
            )
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([inv].into()), EpId(1)),
            )
            .build()
            .expect("one pinned Host can compile the complete custom source under opt-out");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(plan.node_placement[&inv], EpId(1));
        assert_eq!(plan.node_placement[&neg], EpId(1));
        assert!(plan.transfers.is_empty());
        assert_eq!(compiled.load(Ordering::SeqCst), 0);
        let input = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0.5, 0., 0., -0.25]
        );
        assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
        return;
    }

    let mut authored =
        authored.expect("the ordinary CPU can compile the tail of the authored custom cover");
    let plan = authored.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(inv, EpId(1)), (neg, EpId(0))])
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, inverse);
    assert!(Arc::ptr_eq(authored.exec.allocation_provider(), &cpu));
    let domain = nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN;
    assert_eq!(authored.graph().node(inv).domain(), domain);
    assert_eq!(authored.graph().opset_import(domain), Some(1));
    assert_eq!(authored.graph().opset_import(""), Some(17));
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    assert_eq!(compiled.load(Ordering::SeqCst), 1);
    let input = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
    assert_eq!(
        authored.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0.5, 0., 0., -0.25]
    );

    for (run, control) in [
        PlacementControl::new(),
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([inv].into()), EpId(0)),
    ]
    .into_iter()
    .enumerate()
    {
        let mut session =
            build(control).expect("a custom source operator can enter a closed Host cover");
        let plan = session.heterogeneous_plan().unwrap();
        let [head, tail] = plan.partitions.as_slice() else {
            panic!("expected closed inverse and negation regions");
        };
        assert!(plan.is_compiled_host_cover());
        assert_eq!((head.ep, head.nodes.as_slice()), (EpId(0), &[inv][..]));
        assert_eq!((tail.ep, tail.nodes.as_slice()), (EpId(1), &[neg][..]));
        let [edge] = plan.transfers.as_slice() else {
            panic!("only the inverse can cross the Host region boundary");
        };
        assert_eq!(
            (edge.value, edge.from_ep, edge.to_ep),
            (inverse, EpId(0), EpId(1))
        );
        assert_eq!(
            session.graph().node(inv).domain(),
            nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN
        );
        let input = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [-0.5, 0., 0., -0.25]
        );
        assert_eq!(compiled.load(Ordering::SeqCst), 1 + 2 * (run + 1));
    }

    let mut recovered = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights.clone())
        .execution_providers(
            crate::ExecutionProviderOrder::new(provider("linalg_inv", true))
                .then(provider("Neg", false)),
        )
        .placement_control(
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(1)),
        )
        .build()
        .expect("reserving the pinned Neg lets the first provider offer the inverse");
    let plan = recovered.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.node_placement,
        HashMap::from([(inv, EpId(0)), (neg, EpId(1))])
    );
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, inverse);
    let input = Tensor::from_f32(&[2, 2], &[2., 0., 0., 4.]).unwrap();
    assert_eq!(
        recovered.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [-0.5, 0., 0., -0.25]
    );
    let error = build(
        PlacementControl::new().pin_region(crate::RegionSelector::Nodes([inv].into()), EpId(1)),
    )
    .err()
    .expect("no eligible provider can offer the pinned inverse");
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("no compatible closed Host offer")
                && placement_summary.contains("(pkg.torch.aten::linalg_inv) pinned to EpId(1)")),
        "{error}"
    );
    assert_eq!(compiled.load(Ordering::SeqCst), 7);
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
}

#[test]
pub(super) fn costed_compile_only_hosts_select_unpriced_fused_offers_by_priority() {
    let graph = build_chain(&["Relu", "Relu", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let limits = OnnxLoadLimits::default();
    let weights = weights();
    let compiles = [
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    ];
    let work_requests = Arc::new(AtomicUsize::new(0));
    let make_host = |op, count: &Arc<AtomicUsize>| {
        Arc::new(
            CpuExecutionProvider::initialized_with_resources(Default::default())
                .unwrap()
                .with_host_region_compiler(Arc::new(SubsetCompiler {
                    native: nxrt_executor::NativeGraphCompiler::new(weights.clone(), limits),
                    op,
                    requires_retained: false,
                    compiled: count.clone(),
                    fail_compile: Arc::new(Default::default()),
                    work_requests: Some(work_requests.clone()),
                })),
        )
    };
    let preferred = make_host("Relu", &compiles[0]);
    let alternate = make_host("Relu", &compiles[1]);
    let tail = make_host("Neg", &compiles[2]);
    let order = crate::ExecutionProviderOrder::new(preferred.clone())
        .then(alternate.clone())
        .then(tail.clone());
    let builder = |order, control| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(control)
    };
    let build = |order, control| {
        builder(order, control)
            .placement_cost_model(PlacementCostModel::new())
            .build()
    };
    let counts = || {
        compiles
            .each_ref()
            .map(|count| count.load(Ordering::SeqCst))
    };
    let pin = PlacementControl::new()
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1));
    let full_pin = pin
        .clone()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([nodes[2]].into()), EpId(2));
    let budgeted = full_pin
        .clone()
        .max_device_bytes(EpId(1), 32)
        .max_device_bytes(EpId(2), 32);
    let result = build(order.clone(), PlacementControl::new());
    if !crate::session_build::hetero_placement_env_enabled(true) {
        let unpriced = builder(order.clone(), PlacementControl::new()).build();
        for result in [result, unpriced] {
            let error = result.err().expect("a split-only cover must decline");
            assert!(
                matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                    if placement_summary.contains("forbids mixed covers")),
                "{error}"
            );
        }
        assert!(builder(order.clone(), budgeted).build().is_err());
        assert_eq!(counts(), [0; 3]);
        assert_eq!(work_requests.load(Ordering::SeqCst), 0);

        let order = order.then(linked_compile_only_cpu(&weights, limits));
        let whole = PlacementControl::new().max_device_bytes(EpId(3), 32);
        let mut selected = builder(order.clone(), whole.clone())
            .build()
            .expect("an exact-fit whole cover should run with mixed placement disabled");
        let plan = selected.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover() && plan.transfers.is_empty());
        assert!(plan.partitions.iter().all(|part| part.ep == EpId(3)));
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            selected.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., -2., 0., -4.]
        );
        let error = builder(order, whole.max_device_bytes(EpId(3), 31))
            .build()
            .err()
            .expect("the homogeneous alternative must also fit its ceiling");
        assert!(error.to_string().contains("exceeds its budget of 31 bytes"));
        return;
    }
    let mut session =
        result.expect("a compiled cohort can place closed offers without a leaf baseline");
    let plan = session.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    let [first, second] = plan.heterogeneous.partitions.as_slice() else {
        panic!("keep the preferred fused offer and the tail closed");
    };
    assert_eq!((first.ep, first.nodes.as_slice()), (EpId(0), &nodes[..2]));
    assert_eq!((second.ep, second.nodes.as_slice()), (EpId(2), &nodes[2..]));
    assert_eq!(plan.total_estimated_time, None);
    assert_eq!(counts(), [1, 0, 1]);
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., -2., 0., -4.]
    );

    let reversed = crate::ExecutionProviderOrder::new(alternate.clone())
        .then(preferred.clone())
        .then(tail.clone());
    let priced_requests = work_requests.load(Ordering::SeqCst);
    assert!(priced_requests > 0);
    {
        let reversed = builder(reversed.clone(), PlacementControl::new())
            .build()
            .expect(
                "an explicit default control should use closed-cover priority without a cost model",
            );
        let plan = reversed.placement_plan().unwrap();
        assert!(plan.heterogeneous.is_compiled_host_cover());
        let [first, second] = plan.heterogeneous.partitions.as_slice() else {
            panic!("priority should retain the two closed offers");
        };
        assert_eq!((first.ep, first.nodes.as_slice()), (EpId(0), &nodes[..2]));
        assert_eq!((second.ep, second.nodes.as_slice()), (EpId(2), &nodes[2..]));
        assert_eq!(plan.total_estimated_time, None);
        assert_eq!(work_requests.load(Ordering::SeqCst), priced_requests);
    }
    assert_eq!(counts(), [1, 1, 2]);

    let idle_compiles = Arc::new(AtomicUsize::new(0));
    let budget_order = crate::ExecutionProviderOrder::new(make_host("Identity", &idle_compiles))
        .then(preferred)
        .then(alternate)
        .then(tail);
    for (ceiling, head_owner, head_compiles) in [(32, EpId(1), [1, 0]), (31, EpId(2), [0, 1])] {
        let before = counts();
        let control = PlacementControl::new().max_device_bytes(EpId(1), ceiling);
        let mut selected = builder(budget_order.clone(), control)
            .build()
            .expect("search whole offers for a cover that fits the ceiling");
        let plan = selected.placement_plan().unwrap();
        assert!(plan.heterogeneous.is_compiled_host_cover());
        assert_eq!(
            plan.heterogeneous
                .partitions
                .iter()
                .map(|part| (part.ep, part.nodes.as_slice()))
                .collect::<Vec<_>>(),
            [(head_owner, &nodes[..2]), (EpId(3), &nodes[2..])]
        );
        assert_eq!(
            counts(),
            [
                before[0] + head_compiles[0],
                before[1] + head_compiles[1],
                before[2] + 1
            ]
        );
        assert_eq!(idle_compiles.load(Ordering::SeqCst), 0);
        assert_eq!(
            selected.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., -2., 0., -4.]
        );
    }

    for (control, compare) in [
        (pin.clone(), false),
        (full_pin.clone(), false),
        (pin.clone(), true),
    ] {
        let requests_before = work_requests.load(Ordering::SeqCst);
        let before = counts();
        let result = if compare {
            build(order.clone(), control)
        } else {
            builder(order.clone(), control).build()
        };
        let mut pinned = result.expect("the closed offer can satisfy the pins");
        let plan = pinned.placement_plan().unwrap();
        assert!(plan.heterogeneous.is_compiled_host_cover());
        assert_eq!(plan.heterogeneous.partitions[0].nodes, nodes[..2]);
        assert_eq!(plan.heterogeneous.partitions[0].ep, EpId(1));
        assert!(matches!(
            plan.partitions[0].rationale,
            crate::PlacementRationale::PinnedByCaller { .. }
        ));
        assert_eq!(plan.total_estimated_time, None);
        assert_eq!(counts(), [before[0], before[1] + 1, before[2] + 1]);
        let requests = work_requests.load(Ordering::SeqCst);
        if compare {
            assert!(requests > requests_before);
        } else {
            assert_eq!(
                requests, requests_before,
                "priority does not need lowered work"
            );
        }
        assert_eq!(
            pinned.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., -2., 0., -4.]
        );
    }

    let before = counts();
    let leaf_probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for ep in [EpId(1), EpId(2)] {
        let error = builder(order.clone(), budgeted.clone().max_device_bytes(ep, 31))
            .build()
            .err()
            .expect("reject the over-budget pinned owner before either Compile");
        let message = error.to_string();
        assert!(message.contains(&format!("EpId({})", ep.0)), "{message}");
        assert!(message.contains("requires 32 bytes"), "{message}");
        assert!(
            message.contains("exceeds its budget of 31 bytes"),
            "{message}"
        );
        assert_eq!(counts(), before);
    }
    let mut budgeted = builder(order.clone(), budgeted)
        .build()
        .expect("each pinned owner fits its exact modeled ceiling");
    let plan = budgeted.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(
        plan.heterogeneous
            .partitions
            .iter()
            .map(|part| (part.ep, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [(EpId(1), &nodes[..2]), (EpId(2), &nodes[2..])]
    );
    assert_eq!(counts(), [before[0], before[1] + 1, before[2] + 1]);
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
        leaf_probes
    );
    assert_eq!(
        budgeted.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., -2., 0., -4.]
    );
    drop(budgeted);

    let before_split = counts();
    let split_pin = pin
        .clone()
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0));
    let mut split = build(order.clone(), split_pin).unwrap();
    let plan = split.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| (part.ep, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [
            (EpId(0), &nodes[..1]),
            (EpId(1), &nodes[1..2]),
            (EpId(2), &nodes[2..]),
        ]
    );
    assert_eq!(counts(), before_split.map(|count| count + 1));
    assert_eq!(
        split.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., -2., 0., -4.]
    );
    drop(split);

    let before = counts();
    let unsupported_pin = pin
        .clone()
        .pin_region(crate::RegionSelector::Nodes([nodes[2]].into()), EpId(0));
    let error = build(order.clone(), unsupported_pin).err().unwrap();
    assert!(
        matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("no compatible closed Host offer covers source node")
                && placement_summary.contains("Neg")),
        "{error}"
    );
    assert_eq!(counts(), before);
    for (control, expected) in [
        (
            PlacementControl::new().max_device_bytes(EpId(0), 32),
            EpId(0),
        ),
        (
            PlacementControl::new().max_device_bytes(EpId(0), 31),
            EpId(1),
        ),
        (full_pin.max_device_bytes(EpId(0), 0), EpId(1)),
    ] {
        for mut selected in [
            build(order.clone(), control.clone()).unwrap(),
            builder(order.clone(), control).build().unwrap(),
        ] {
            let report = selected.placement_plan().unwrap();
            assert!(report.heterogeneous.is_compiled_host_cover());
            assert_eq!(report.heterogeneous.node_placement[&nodes[0]], expected);
            assert_eq!(report.heterogeneous.node_placement[&nodes[1]], expected);
            assert_eq!(report.heterogeneous.node_placement[&nodes[2]], EpId(2));
            assert_eq!(
                report.ep_summaries[0].assigned_activation_bytes,
                if expected == EpId(0) { 32 } else { 0 }
            );
            assert_eq!(
                selected.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
                [0., -2., 0., -4.]
            );
        }
    }
    assert_eq!(counts(), [before[0] + 2, before[1] + 4, before[2] + 6]);
    assert_eq!(
        crate::placement::SCORED_SOURCE_LEAF_PROBES.get(),
        leaf_probes
    );
    let before_budget_decline = counts();
    let before_work = work_requests.load(Ordering::SeqCst);
    let error = build(order.clone(), pin.clone().max_device_bytes(EpId(1), 31))
        .err()
        .expect("an over-budget partial pin cannot be moved to another owner");
    let message = error.to_string();
    assert!(message.contains("requires 32 bytes"), "{message}");
    assert!(message.contains("EpId(1)"), "{message}");
    assert!(
        message.contains("exceeds its budget of 31 bytes"),
        "{message}"
    );
    assert_eq!(counts(), before_budget_decline);
    assert_eq!(work_requests.load(Ordering::SeqCst), before_work);

    let admitted = builder(order.clone(), pin.clone().max_device_bytes(EpId(1), 32))
        .build()
        .expect("an exact-fit partial pin can use the fused offer as issued");
    assert_eq!(
        admitted.heterogeneous_plan().unwrap().node_placement[&nodes[1]],
        EpId(1)
    );
    assert_eq!(
        counts(),
        [
            before_budget_decline[0],
            before_budget_decline[1] + 1,
            before_budget_decline[2] + 1
        ]
    );
    drop(admitted);

    let before_legacy = counts();
    let mut legacy = AcceleratorEp::new(vec!["Relu", "Neg"]);
    legacy.device = DeviceId::cpu();
    legacy.host_model_paths = Some(ModelPathLog::default());
    let legacy_queries = legacy.host_model_paths.as_ref().unwrap().clone();
    let order = order.then(Arc::new(legacy));
    let work_before_budget = work_requests.load(Ordering::SeqCst);
    let legacy_queries_before = legacy_queries.lock().unwrap().len();
    let rejected = builder(order.clone(), pin.clone().max_device_bytes(EpId(1), 31))
        .build()
        .err()
        .expect("the pinned Host's required footprint cannot fit in 31 bytes");
    assert!(
        matches!(&rejected, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
            if placement_summary.contains("required Host assignment already exceeds")
                && placement_summary.contains("EpId(1)")
                && placement_summary.contains("exceeds its budget of 31 bytes")),
        "{rejected}"
    );
    assert_eq!(counts(), before_legacy);
    assert_eq!(legacy_queries.lock().unwrap().len(), legacy_queries_before);
    assert!(
        builder(order.clone(), pin.clone().max_device_bytes(EpId(3), 32))
            .build()
            .is_err(),
        "a ceiling on a standalone candidate still uses the existing resource path"
    );
    assert_eq!(counts(), before_legacy);
    assert_eq!(legacy_queries.lock().unwrap().len(), legacy_queries_before);
    let mut budgeted = builder(order.clone(), pin.clone().max_device_bytes(EpId(1), 32))
        .build()
        .expect("the pinned Host's fused offer fits the ceiling");
    let report = budgeted.placement_plan().unwrap();
    assert!(report.heterogeneous.is_compiled_host_cover());
    assert_eq!(report.ep_summaries[1].budget_bytes, Some(32));
    assert_eq!(report.heterogeneous.partitions[0].nodes, nodes[..2]);
    assert_eq!(report.heterogeneous.partitions[0].ep, EpId(1));
    assert_eq!(
        budgeted.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., -2., 0., -4.]
    );
    assert_eq!(work_requests.load(Ordering::SeqCst), work_before_budget);
    assert_eq!(
        counts(),
        [before_legacy[0], before_legacy[1] + 1, before_legacy[2] + 1]
    );
    let before_pinned = counts();
    let mut pinned = build(order.clone(), pin).expect("the pinned Host has no standalone path");
    let plan = pinned.heterogeneous_plan().unwrap();
    assert!(plan.is_compiled_host_cover());
    assert_eq!(
        plan.partitions
            .iter()
            .map(|part| (part.ep, part.nodes.as_slice()))
            .collect::<Vec<_>>(),
        [(EpId(1), &nodes[..2]), (EpId(2), &nodes[2..])]
    );
    assert_eq!(
        pinned.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [0., -2., 0., -4.]
    );
    assert_eq!(
        counts(),
        [before_pinned[0], before_pinned[1] + 1, before_pinned[2] + 1]
    );
    let after_pinned = counts();
    let default = builder(order.clone(), PlacementControl::new())
        .build()
        .unwrap();
    assert!(
        !default
            .placement_plan()
            .unwrap()
            .heterogeneous
            .is_compiled_host_cover()
    );
    let fallback = build(order, PlacementControl::new()).unwrap();
    let plan = fallback.placement_plan().unwrap();
    assert!(!plan.heterogeneous.is_compiled_host_cover());
    assert!(
        nodes
            .iter()
            .all(|node| plan.heterogeneous.node_placement[node] == EpId(3))
    );
    assert_eq!(counts(), after_pinned);
}

#[test]
fn host_budget_search_recovers_a_fitting_cover_around_partial_pins() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, bias, added, y] = ["x", "bias", "added", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.set_initializer(bias, inline_f32(&[4], &[1., 2., 3., 4.]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(bias)],
        vec![added],
    ));
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(added)], vec![y]));
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let order = crate::ExecutionProviderOrder::new(linked_compile_only_cpu(&weights, limits))
        .then(linked_compile_only_cpu(&weights, limits));
    let build = |order: crate::ExecutionProviderOrder, budget| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights.clone())
            .execution_providers(order)
            .placement_control(
                PlacementControl::new()
                    .pin_region(crate::RegionSelector::Nodes([relu].into()), EpId(1))
                    .max_device_bytes(EpId(1), budget),
            )
            .build()
    };
    if !crate::session_build::hetero_placement_env_enabled(true) {
        let error = build(order.clone(), 32)
            .err()
            .expect("the pin fixes the whole Host cover when mixing is disabled");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("required Host assignment already exceeds")
                    && placement_summary.contains("requires 48 bytes")
                    && placement_summary.contains("exceeds its budget of 32 bytes")),
            "{error}"
        );
        let mut session =
            build(order, 48).expect("the required Host cover fits at the modeled ceiling");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(add, EpId(1)), (relu, EpId(1))])
        );
        assert!(plan.transfers.is_empty());
        let report = session.placement_plan().unwrap();
        assert_eq!(report.ep_summaries[1].budget_bytes, Some(48));
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 4., 0., 8.]
        );
        return;
    }

    let mut standalone = AcceleratorEp::new(vec!["Add", "Relu"]);
    standalone.device = DeviceId::cpu();
    standalone.host_model_paths = Some(ModelPathLog::default());
    standalone.host_offers = Some(vec![]);
    let standalone = Arc::new(standalone);
    for order in [order.clone(), order.then(standalone.clone())] {
        let result =
            build(order.clone(), 48).expect("the original fused cover fits the larger ceiling");
        let plan = result.heterogeneous_plan().unwrap();
        let [whole] = plan.partitions.as_slice() else {
            panic!("the initial cover should retain one fused offer");
        };
        assert_eq!(
            (whole.ep, whole.nodes.as_slice()),
            (EpId(1), &[add, relu][..])
        );
        drop(result);

        let mut result =
            build(order, 32).expect("retry around the pin to find the fitting mixed cover");
        let plan = result.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            HashMap::from([(add, EpId(0)), (relu, EpId(1))])
        );
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            result.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 4., 0., 8.]
        );
    }
    assert!(standalone.compiled_host_claims.lock().unwrap().is_empty());
}

#[test]
fn mixed_host_ceiling_requires_region_owned_publication() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    let weights = weights();
    let audit = Arc::new(RegionAudit::default());
    let mut first = AcceleratorEp::new(vec![]);
    first.device = DeviceId::cpu();
    first.audit = Some(audit.clone());
    first.compiled_regions_only = true;
    first.host_model_paths = Some(ModelPathLog::default());
    first.host_offers = Some(vec![]);
    let owner: Arc<dyn ExecutionProvider> = Arc::new(first);
    let order = crate::ExecutionProviderOrder::new(owner.clone())
        .then(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .then(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()));
    let control = PlacementControl::new()
        .max_device_bytes(EpId(0), 0)
        .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(1))
        .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(2));
    let build = |source| {
        crate::InferenceSession::builder()
            .model_graph(source, weights.clone())
            .execution_providers(order.clone())
            .placement_control(control.clone())
            .build()
    };

    let input = graph.inputs()[0];
    let output = graph.outputs()[0];
    let mut with_initializer = graph.clone();
    let bias = with_initializer.create_named_value("bias", DataType::Float32, static_shape([4]));
    with_initializer.set_initializer(bias, inline_f32(&[4], &[1.; 4]));
    with_initializer.set_outputs(vec![output, bias]);
    assert!(!host_regions_publish_all_outputs(&with_initializer));
    for extra in [input, output] {
        let mut copy = graph.clone();
        copy.set_outputs(vec![output, extra]);
        assert!(!host_regions_publish_all_outputs(&copy));
        assert!(build(copy).is_err(), "a separate output copy has no budget");
    }

    let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    let session = build(graph);
    if !crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            session.is_err(),
            "a ceiling must not enable mixed placement"
        );
        return;
    }
    let mut session = session.unwrap();
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
    let plan = session.placement_plan().unwrap();
    assert!(plan.heterogeneous.is_compiled_host_cover());
    assert_eq!(plan.ep_summaries[0].node_count, 0);
    assert_eq!(plan.ep_summaries[0].budget_bytes, Some(0));
    assert!(Arc::ptr_eq(session.exec.allocation_provider(), &owner));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
        [1., 0., 3., 0.]
    );
    assert_eq!(audit.allocations.load(Ordering::Relaxed), 0);
}

#[test]
fn host_cover_search_respects_effective_capacity_without_caller_ceilings() {
    let graph = build_chain(&["Neg"]);
    let id = graph.topological_order().unwrap()[0];
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let offer = SourceRegionClaim {
        node_ids: vec![id],
        input_values: graph.inputs().into(),
        output_values: graph.outputs().into(),
        lowered_work: None,
    };
    let candidate = |ep, offers, capacity| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.compiled_regions_only = true;
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        provider.return_host_artifact = true;
        if let Some(capacity) = capacity {
            provider.hardware_profile =
                Some(EpHardwareProfile::new("bounded Host").with_memory_capacity_bytes(capacity));
        }
        let provider = Arc::new(provider);
        (
            EpCandidate::from_provider(EpId(ep), provider.clone()),
            provider,
        )
    };
    let plan = |candidates| PlacementPlanner::new(candidates).plan(&graph, Some(&weights), &limits);
    for (capacity, remaining, effective, expected) in [
        (32, None, 32, EpId(1)),
        (31, Some(64), 31, EpId(2)),
        (64, Some(31), 31, EpId(2)),
    ] {
        let (idle, allocator) = candidate(0, vec![], None);
        let (mut preferred, capped) = candidate(1, vec![offer.clone()], Some(capacity));
        if let Some(remaining) = remaining {
            preferred = preferred.with_remaining_device_bytes(remaining);
        }
        let (fallback, alternate) = candidate(2, vec![offer.clone()], None);
        let providers = [&idle, &preferred, &fallback].map(|candidate| ProviderPlacement {
            ep: candidate.ep,
            provider: candidate.provider.clone(),
        });
        let selected = plan(vec![idle, preferred, fallback])
            .expect("a capacity should reject only covers that exceed it");
        assert!(selected.heterogeneous.is_compiled_host_cover());
        assert_eq!(selected.heterogeneous.node_placement[&id], expected);
        assert_eq!(selected.ep_summaries[1].budget_bytes, Some(effective));
        assert!(capped.compiled_host_claims.lock().unwrap().is_empty());
        assert!(alternate.compiled_host_claims.lock().unwrap().is_empty());

        let allocator: Arc<dyn ExecutionProvider> = allocator;
        let mut compiled = SessionPlan::build(
            selected.heterogeneous,
            &graph,
            &weights,
            &providers,
            &allocator,
            None,
            &limits,
        )
        .unwrap();
        assert_eq!(
            compiled.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., -2., 3., -4.]
        );
        assert_eq!(
            capped.compiled_host_claims.lock().unwrap().len(),
            usize::from(expected == EpId(1))
        );
        assert_eq!(
            alternate.compiled_host_claims.lock().unwrap().len(),
            usize::from(expected == EpId(2))
        );
    }

    // An effective ceiling on the first CPU applies to that slot, even
    // when it is also the default allocator for a possible mixed plan.
    for (capacity, expected) in [(32, EpId(0)), (31, EpId(1))] {
        let (first, _) = candidate(0, vec![offer.clone()], Some(capacity));
        let (second, _) = candidate(1, vec![offer.clone()], None);
        let selected = plan(vec![first, second]).unwrap();
        assert!(selected.heterogeneous.is_compiled_host_cover());
        assert_eq!(selected.heterogeneous.node_placement[&id], expected);
        assert_eq!(selected.ep_summaries[0].budget_bytes, Some(capacity));
    }
    let (bounded_allocator, _) = candidate(0, vec![], Some(1 << 20));
    let (preferred, _) = candidate(1, vec![offer], None);
    let selected = plan(vec![bounded_allocator, preferred]).unwrap();
    assert_eq!(selected.heterogeneous.node_placement[&id], EpId(1));
}

#[test]
fn unpinned_host_placement_uses_closed_covers_only_for_comparable_requested_costs() {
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
    #[derive(Debug, PartialEq, Eq)]
    enum Case {
        Calibrated,
        Tied,
        LowerBound,
        Unknown,
        NoModel,
        Budgeted,
        MissingOffer,
        CompileOnlyTail,
        CompileOnlyTailMissingBaseline,
    }
    for case in [
        Case::Calibrated,
        Case::Tied,
        Case::LowerBound,
        Case::Unknown,
        Case::NoModel,
        Case::Budgeted,
        Case::MissingOffer,
        Case::CompileOnlyTail,
        Case::CompileOnlyTailMissingBaseline,
    ] {
        let query = enabled && !matches!(case, Case::NoModel | Case::Budgeted);
        let compiled =
            query && matches!(case, Case::Calibrated | Case::Tied | Case::CompileOnlyTail);
        let compile_only_tail = matches!(
            case,
            Case::CompileOnlyTail | Case::CompileOnlyTailMissingBaseline
        );
        let missing_baseline = matches!(
            case,
            Case::MissingOffer | Case::CompileOnlyTailMissingBaseline
        );
        let provider = |bytes: [u64; 2], first: bool| {
            let compile_only = compile_only_tail && !first;
            let mut provider =
                AcceleratorEp::new(if compile_only || (compiled && !compile_only_tail) {
                    vec![]
                } else {
                    vec!["Neg", "Relu"]
                });
            provider.compiled_regions_only = compile_only;
            let mut profile = EpHardwareProfile::from_device_profile(if case == Case::Unknown {
                DeviceProfile::new("uncalibrated Host memory")
            } else {
                profile.clone()
            });
            if case != Case::LowerBound {
                profile = profile.with_dispatch_overhead(Duration::ZERO);
            }
            if case == Case::Budgeted && !first {
                profile = profile.with_memory_capacity_bytes(1 << 20);
            }
            provider.hardware_profile = Some(profile);
            provider.device = DeviceId::cpu();
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.return_host_artifact = true;
            provider.host_work_failure =
                Some("work requested without complete independent coverage");
            provider.host_offers = Some(
                nodes
                    .iter()
                    .zip(bytes)
                    .filter(|&(id, _)| {
                        if compile_only {
                            *id == nodes[1]
                        } else {
                            !missing_baseline || !first || *id == nodes[0]
                        }
                    })
                    .map(|(&id, bytes)| {
                        let node = graph.node(id);
                        SourceRegionClaim {
                            node_ids: vec![id],
                            input_values: node.input_values().collect(),
                            output_values: node.output_values().collect(),
                            lowered_work: (case != Case::MissingOffer || first).then(|| {
                                Arc::from([KernelStructure::from_bytes(bytes)
                                    .with_flops(0)
                                    .with_launch_count(0)])
                            }),
                        }
                    })
                    .collect(),
            );
            Arc::new(provider)
        };
        let neg = provider(
            if case == Case::Tied {
                [10, 15]
            } else {
                [10, 200]
            },
            true,
        );
        let relu = provider(
            if case == Case::Tied {
                [10, 15]
            } else {
                [200, 15]
            },
            false,
        );
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(crate::ExecutionProviderOrder::new(neg.clone()).then(relu.clone()))
            .placement_control(PlacementControl::new());
        if case != Case::NoModel {
            builder = builder.placement_cost_model(model.clone());
        }
        let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = builder.build().unwrap();
        let plan = session.placement_plan().unwrap();
        assert_eq!(
            plan.heterogeneous.is_compiled_host_cover(),
            compiled,
            "{case:?}"
        );
        if compiled {
            assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
            let ranked = matches!(case, Case::Calibrated | Case::CompileOnlyTail);
            assert_eq!(plan.heterogeneous.node_placement[&nodes[0]], EpId(0));
            assert_eq!(
                plan.heterogeneous.node_placement[&nodes[1]],
                EpId(u32::from(ranked))
            );
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(if ranked { 44 } else { 25 }))
            );
            assert!(!plan.has_lower_bound_estimates);
            assert_eq!(plan.selected_by_region_cost, ranked);
            assert!(plan.partitions.iter().all(|partition| {
                partition.rationale
                    == if ranked {
                        crate::PlacementRationale::CheaperRegionCover
                    } else {
                        crate::PlacementRationale::DeclaredHostCover
                    }
            }));
        } else {
            for provider in [neg, relu] {
                assert_eq!(
                    provider
                        .host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    usize::from(query),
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
fn cost_aware_host_placement_can_use_an_ordinary_native_cpu_fork() {
    let mut profile = DeviceProfile::new("calibrated Host arithmetic");
    profile.memory_bandwidth = MemoryBandwidth::from_samples([(1, 1.0e6)]);
    profile.compute_throughput.set(DataType::Float32, 1.0e6);
    profile.launch_overhead = Some(Duration::ZERO);
    let mut model = PlacementCostModel::new();
    model.set_hardware_profile(
        DeviceKey::cpu(),
        EpHardwareProfile::from_device_profile(profile)
            .with_dispatch_overhead(Duration::from_micros(3)),
    );
    for (connected, calibrated, pinned) in [
        (false, true, false),
        (true, true, false),
        (false, false, false),
        (false, true, true),
        (true, true, true),
        (false, false, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [x, a, y] = ["x", "a", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([4])));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![a, y]);
        let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![a]));
        let relu_input = if connected { a } else { x };
        let relu = graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(relu_input)],
            vec![y],
        ));
        let cpu = cpu_slot(0).provider;
        let mut fast = AcceleratorEp::new(vec![]);
        fast.device = DeviceId::cpu();
        fast.compiled_regions_only = true;
        fast.host_model_paths = Some(ModelPathLog::default());
        fast.host_offers = Some(vec![SourceRegionClaim {
            node_ids: vec![relu],
            input_values: vec![relu_input],
            output_values: vec![y],
            lowered_work: Some(Arc::from([KernelStructure::from_bytes(1)
                .with_flops(0)
                .with_launch_count(0)])),
        }]);
        fast.return_host_artifact = true;
        let fast = Arc::new(fast);
        let control = PlacementControl::new();
        let control = if pinned {
            control.pin_region(crate::RegionSelector::Nodes([neg].into()), EpId(0))
        } else {
            control
        };
        let before = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph, weights())
            .execution_providers(crate::ExecutionProviderOrder::new(cpu.clone()).then(fast.clone()))
            .placement_control(control)
            .placement_cost_model(if calibrated {
                model.clone()
            } else {
                PlacementCostModel::new()
            })
            .build()
            .unwrap();
        let report = session.placement_plan().unwrap();
        let selected =
            !connected && calibrated && crate::session_build::hetero_placement_env_enabled(true);
        assert_eq!(report.heterogeneous.is_compiled_host_cover(), selected);
        assert_eq!(report.selected_by_region_cost, selected);
        assert_eq!(report.heterogeneous.node_placement[&neg], EpId(0));
        assert_eq!(
            report.heterogeneous.node_placement[&relu],
            EpId(u32::from(selected))
        );
        assert!(report.heterogeneous.transfers.is_empty());
        assert_eq!(
            fast.compiled_host_claims.lock().unwrap().len(),
            usize::from(selected)
        );
        if selected {
            assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), before);
            assert_eq!(report.total_estimated_time, Some(Duration::from_micros(39)));
            assert!(std::ptr::eq(session.exec.memory_owner(), cpu.as_ref()));
            if pinned {
                assert!(matches!(
                    report.partitions[0].rationale,
                    crate::PlacementRationale::PinnedByCaller { .. }
                ));
            }
        }
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        let outputs = session.run(&[("x", &input)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), [1., -2., 3., -4.]);
        assert_eq!(
            outputs[1].to_vec_f32(),
            if connected {
                [1., 0., 3., 0.]
            } else {
                [0., 2., 0., 4.]
            }
        );
    }
}

#[test]
fn host_placement_preserves_standalone_when_a_compiler_fork_is_unavailable_or_unneeded() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
    for (fully_pinned, failure) in [
        (false, None),
        (false, Some("the optional compiler context is unavailable")),
        (true, None),
    ] {
        let probes = Arc::new(AtomicUsize::new(0));
        let mut provider = AcceleratorEp::new(vec!["Neg", "Relu"]);
        provider.device = DeviceId::cpu();
        provider.host_compiler_forks = (fully_pinned || failure.is_some()).then(|| probes.clone());
        provider.host_compiler_fork_failure = failure;
        let provider = Arc::new(provider);
        let control = PlacementControl::new();
        let control = if fully_pinned {
            control
                .pin_region(crate::RegionSelector::Nodes([nodes[0]].into()), EpId(0))
                .pin_region(crate::RegionSelector::Nodes([nodes[1]].into()), EpId(1))
        } else {
            control
        };
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(provider.clone()).then(provider),
            )
            .placement_control(control)
            .placement_cost_model(PlacementCostModel::new())
            .build()
            .expect("unavailable optional compilers must leave standalone placement available");
        assert!(
            !session
                .placement_plan()
                .unwrap()
                .heterogeneous
                .is_compiled_host_cover()
        );
        if fully_pinned {
            let report = session.placement_plan().unwrap();
            assert_eq!(
                report.heterogeneous.node_placement,
                HashMap::from([(nodes[0], EpId(0)), (nodes[1], EpId(1))])
            );
        }
        assert_eq!(
            probes.load(Ordering::SeqCst),
            usize::from(
                failure.is_some() && crate::session_build::hetero_placement_env_enabled(true)
            )
        );
        let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [1., 0., 3., 0.]
        );
    }
}

#[test]
fn exclusive_host_program_competes_with_mixed_covers_without_donating_regions() {
    let provider = |offers, exclusive, compile_only| {
        let mut provider = AcceleratorEp::new(vec![]);
        provider.device = DeviceId::cpu();
        provider.host_model_paths = Some(ModelPathLog::default());
        provider.host_offers = Some(offers);
        provider.exclusive_host = exclusive;
        provider.compiled_regions_only = compile_only;
        Arc::new(provider)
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
    for (len, whole_bytes, compile_only, expected) in [
        (2, Some(10), false, Some(([EpId(2), EpId(2)], 10))),
        (2, Some(10), true, Some(([EpId(2), EpId(2)], 10))),
        (2, Some(300), false, Some(([EpId(0), EpId(1)], 79))),
        (2, None, false, None),
        (2, None, true, Some(([EpId(0), EpId(1)], 79))),
        (12, Some(10), false, Some(([EpId(2), EpId(2)], 10))),
    ] {
        let mut ops = vec!["Relu"; len];
        ops[0] = "Neg";
        let graph = build_chain(&ops);
        let cache = source_view_cache(&graph).unwrap();
        let view = nxrt_ir::GraphView::new(&graph, &cache);
        let members: Vec<_> = view.nodes().collect();
        let nodes = graph.topological_order().unwrap();
        let offer = |members: &[nxrt_ir::NodeIndex], bytes| {
            let mut offer =
                SourceRegionClaim::from_membership(&view, members, |n| members.contains(&n));
            offer.lowered_work = Some(Arc::from([KernelStructure::from_bytes(bytes)
                .with_flops(0)
                .with_launch_count(0)]));
            offer
        };
        let independent = |head, rest| {
            members
                .iter()
                .enumerate()
                .map(|(i, member)| {
                    offer(
                        std::slice::from_ref(member),
                        if i == 0 { head } else { rest },
                    )
                })
                .collect()
        };
        let first = provider(independent(30, 200), false, false);
        let second = provider(independent(200, 30), false, false);
        let mut extra_output = offer(&members, 2);
        extra_output
            .output_values
            .extend(graph.node(nodes[0]).output_values());
        let mut exclusive_offers = vec![offer(&members[1..], 1), extra_output];
        if let Some(bytes) = whole_bytes {
            exclusive_offers.push(offer(&members, bytes));
        }
        let exclusive = provider(exclusive_offers, true, compile_only);
        let candidates = [first, second, exclusive]
            .into_iter()
            .enumerate()
            .map(|(i, provider)| EpCandidate::new(EpId(i as u32), provider, hardware.clone()))
            .collect();
        let plan = PlacementPlanner::new(candidates)
            .with_cost_model(model.clone())
            .plan(&graph, Some(&weights), &limits);
        if let Some((owners, micros)) =
            expected.filter(|_| crate::session_build::hetero_placement_env_enabled(true))
        {
            let plan = plan.expect("select the cheapest compatible complete cover");
            assert!(plan.heterogeneous.is_compiled_host_cover());
            assert_eq!(
                nodes
                    .iter()
                    .map(|node| plan.heterogeneous.node_placement[node])
                    .collect::<Vec<_>>(),
                std::iter::once(owners[0])
                    .chain(std::iter::repeat_n(owners[1], len - 1))
                    .collect::<Vec<_>>(),
                "owner selection on the {len}-node graph"
            );
            assert_eq!(
                plan.total_estimated_time,
                Some(Duration::from_micros(micros))
            );
            assert_eq!(
                plan.heterogeneous.transfers.len(),
                usize::from(owners[0] != owners[1])
            );
        } else {
            assert!(matches!(plan, Err(SessionError::UnsupportedOp { .. })));
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
pub(super) fn compile_only_host_placement_preserves_covers_without_exclusive_offers() {
    let (_dir, path) = crate::plugin_provider::domain_tests::compile_device_fixture(
        "exclusive-host-declines-whole",
        "plugin_device_profile.c",
    );
    // SAFETY: this test owns the fixture and the counter callback fills
    // the three supplied slots without retaining the pointer.
    let image = unsafe { libloading::Library::new(&path) }.unwrap();
    let stats =
        unsafe { image.get::<unsafe extern "C" fn(*mut usize)>(b"fixture_build_stats\0") }.unwrap();
    let counts = || {
        let mut counters = [0; 3];
        unsafe { stats(counters.as_mut_ptr()) };
        (counters[1], counters[2])
    };
    let weights = weights();
    let cpu = linked_compile_only_cpu(&weights, OnnxLoadLimits::default());
    let exclusive = Arc::new(
        crate::PluginExecutionProvider::new(
            crate::plugin_interop::NativePluginSpec::host(
                path,
                Some("host-add".into()),
                "fixture",
                "cpu",
                Default::default(),
                crate::plugin_interop::PluginPlacement::Exclusive,
            )
            .unwrap(),
            cpu.clone(),
        )
        .unwrap(),
    );
    assert!(exclusive.requires_exclusive_graph_claim());
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let probes = crate::placement::SCORED_SOURCE_LEAF_PROBES.get();
    for (graph, private_body, calibrated) in [
        (primitive_add_relu_graph(), false, false),
        (primitive_add_relu_graph(), false, true),
        (fixed_private_if_graph(), true, false),
        (fixed_private_if_graph(), true, true),
    ] {
        let (capabilities, compiles) = counts();
        let mut builder = crate::InferenceSession::builder()
            .model_graph(graph, weights.clone())
            .execution_providers(
                crate::ExecutionProviderOrder::new(exclusive.clone()).then(cpu.clone()),
            )
            .placement_control(PlacementControl::new());
        if calibrated {
            builder = builder.placement_cost_model(PlacementCostModel::new());
        }
        let mut session = builder
            .build()
            .expect("a declined exclusive offer cannot block a single-provider Host cover");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert!(plan.partitions.iter().all(|region| region.ep == EpId(1)));
        assert!(plan.transfers.is_empty());
        let actual = if private_body {
            assert_eq!(plan.partitions.len(), 1);
            session
                .run(&[("x", &input), ("condition", &condition)])
                .unwrap()
        } else {
            session.run(&[("x", &input)]).unwrap()
        };
        assert_eq!(
            actual[0].to_vec_f32(),
            if private_body {
                [0., 2., 0., 4.]
            } else {
                [0., 0., 7., 0.]
            }
        );
        assert!(counts().0 > capabilities);
        assert_eq!(
            counts().1,
            compiles,
            "never compile partial exclusive claims"
        );
    }

    let graph = primitive_add_relu_graph();
    let [add, relu] = graph.topological_order().unwrap().try_into().unwrap();
    let compiled_add = Arc::new(AtomicUsize::new(0));
    let add_host = Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(SubsetCompiler {
                native: nxrt_executor::NativeGraphCompiler::new(
                    weights.clone(),
                    Default::default(),
                ),
                op: "Add",
                requires_retained: false,
                compiled: compiled_add.clone(),
                fail_compile: Arc::new(Default::default()),
                work_requests: None,
            })),
    );
    let counts_before_pin = counts();
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights)
        .execution_providers(
            crate::ExecutionProviderOrder::new(exclusive)
                .then(add_host)
                .then(cpu),
        )
        .placement_control(
            PlacementControl::new().pin_region(crate::RegionSelector::Nodes([add].into()), EpId(1)),
        )
        .build();
    if crate::session_build::hetero_placement_env_enabled(true) {
        let mut session = result.expect("a pin rules out the exclusive provider, not the cover");
        let plan = session.heterogeneous_plan().unwrap();
        assert!(plan.is_compiled_host_cover());
        assert_eq!(
            plan.node_placement,
            [(add, EpId(1)), (relu, EpId(2))].into()
        );
        assert_eq!(plan.transfers.len(), 1);
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_f32(),
            [0., 0., 7., 0.]
        );
        assert_eq!(compiled_add.load(Ordering::SeqCst), 1);
    } else {
        let error = result
            .err()
            .expect("the pinned provider lacks a complete cover");
        assert!(
            matches!(&error, SessionError::HeterogeneousExecutionUnsupported { placement_summary }
                if placement_summary.contains("no compatible closed Host offer") && placement_summary.contains("Relu")),
            "{error}"
        );
        assert_eq!(compiled_add.load(Ordering::SeqCst), 0);
    }
    assert_eq!(
        counts(),
        counts_before_pin,
        "the pin excludes the whole-only EP"
    );
    assert_eq!(crate::placement::SCORED_SOURCE_LEAF_PROBES.get(), probes);
}

#[test]
fn partial_pins_respect_exclusive_host_ownership() {
    let graph = build_chain(&["Neg", "Relu"]);
    let nodes = graph.topological_order().unwrap();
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
    let pin = |index| crate::RegionSelector::Nodes([nodes[index]].into());
    let ordinary_pin = PlacementControl::new().pin_region(pin(0), EpId(0));
    let exclusive_pin = ordinary_pin.clone().phase_override(
        crate::PhaseKind::General,
        crate::PhasePlacementOverride {
            pinned_regions: vec![(pin(0), EpId(2))],
            ..Default::default()
        },
    );
    let conflicting = ordinary_pin.clone().pin_region(pin(1), EpId(2));
    let mixed = crate::session_build::hetero_placement_env_enabled(true);
    for (control, priced, budgeted, expected) in [
        (
            ordinary_pin.clone(),
            true,
            None,
            mixed.then_some([EpId(0), EpId(1)]),
        ),
        (exclusive_pin.clone(), true, None, Some([EpId(2), EpId(2)])),
        (conflicting, true, None, None),
        (ordinary_pin.clone(), false, None, None),
        (exclusive_pin, true, Some(EpId(0)), None),
        (ordinary_pin.exclude_ep(EpId(1)), true, Some(EpId(2)), None),
    ] {
        let provider = |ep, bytes: [u64; 2], exclusive| {
            let mut provider = AcceleratorEp::new(vec![]);
            provider.device = DeviceId::cpu();
            provider.hardware_profile = Some(if budgeted == Some(ep) {
                hardware.clone().with_memory_capacity_bytes(1 << 20)
            } else {
                hardware.clone()
            });
            provider.host_model_paths = Some(ModelPathLog::default());
            provider.return_host_artifact = true;
            provider.exclusive_host = exclusive;
            provider.host_offers = Some(
                nodes
                    .iter()
                    .zip(bytes)
                    .map(|(&id, bytes)| {
                        let node = graph.node(id);
                        SourceRegionClaim {
                            node_ids: vec![id],
                            input_values: node.input_values().collect(),
                            output_values: node.output_values().collect(),
                            lowered_work: priced.then(|| {
                                Arc::from([KernelStructure::from_bytes(bytes)
                                    .with_flops(0)
                                    .with_launch_count(0)])
                            }),
                        }
                    })
                    .collect(),
            );
            Arc::new(provider)
        };
        let first = provider(EpId(0), [40, 300], false);
        let second = provider(EpId(1), [300, 20], false);
        let exclusive = provider(EpId(2), [5, 5], true);
        let built = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(first.clone())
                    .then(second.clone())
                    .then(exclusive.clone()),
            )
            .placement_cost_model(model.clone())
            .placement_control(control)
            .build();
        if let Some(expected) = expected {
            let mut session = built.expect("effective pins determine legal Host cover owners");
            let plan = session.heterogeneous_plan().unwrap();
            assert!(plan.is_compiled_host_cover());
            assert_eq!(
                nodes
                    .iter()
                    .map(|id| plan.node_placement[id])
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                plan.transfers.len(),
                usize::from(expected[0] != expected[1])
            );
            let report = session.placement_plan().unwrap();
            assert_eq!(report.selected_by_region_cost, expected[0] != expected[1]);
            let pinned = report
                .partitions
                .iter()
                .find(|region| region.nodes.contains(&nodes[0]))
                .unwrap();
            assert!(matches!(
                pinned.rationale,
                crate::PlacementRationale::PinnedByCaller { .. }
            ));
            for (index, provider) in [first, second, exclusive].into_iter().enumerate() {
                let ep = EpId(index as u32);
                assert_eq!(
                    provider.compiled_host_claims.lock().unwrap().len(),
                    expected.iter().filter(|&&owner| owner == ep).count()
                );
                if !expected.contains(&ep) {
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
            }
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [1., 0., 3., 0.]
            );
        } else {
            assert!(matches!(built, Err(SessionError::UnsupportedOp { .. })));
            for (index, provider) in [first, second, exclusive].into_iter().enumerate() {
                assert!(provider.compiled_host_claims.lock().unwrap().is_empty());
                assert_eq!(
                    provider
                        .host_model_paths
                        .as_ref()
                        .unwrap()
                        .lock()
                        .unwrap()
                        .len(),
                    usize::from(!priced && mixed && index < 2)
                );
            }
        }
    }
}

#[test]
fn unpinned_host_placement_keeps_required_provider_preparation_for_ineligible_candidates() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut expand = Node::new(NodeId(0), "Unsqueeze", vec![Some(x)], vec![y]);
    expand
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![0]));
    graph.insert_node(expand);
    let mut primary = AcceleratorEp::new(vec!["Unsqueeze"]);
    // This source-version provider can handle the original axes attribute.
    primary.inner = CpuExecutionProvider::for_ort_plugin().unwrap();
    primary.inner.initialize(&EpConfig::default()).unwrap();
    primary.device = DeviceId::cpu();
    primary.host_model_paths = Some(ModelPathLog::default());
    primary.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    let primary = Arc::new(primary);
    let mut other = AcceleratorEp::new(vec![]);
    other.device = DeviceId::cpu();
    other.host_model_paths = Some(ModelPathLog::default());
    other.hardware_profile = Some(
        EpHardwareProfile::from_device_profile(DeviceProfile::new("bounded Host compiler"))
            .with_memory_capacity_bytes(1 << 20),
    );
    let other = Arc::new(other);
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(primary.clone()).then(other.clone()),
        )
        .placement_control(PlacementControl::new())
        .placement_cost_model(PlacementCostModel::new())
        .build()
        .unwrap();
    assert!(session.exec.adopted_native_host_program());
    assert_eq!(
        *primary.host_root_rewrite_limits.lock().unwrap(),
        [(true, false)]
    );
    for provider in [primary, other] {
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
    let x = Tensor::from_f32(&[2], &[-1., 3.]).unwrap();
    let output = session.run(&[("x", &x)]).unwrap();
    assert_eq!(output[0].shape, [1, 2]);
    assert_eq!(output[0].to_vec_f32(), [-1., 3.]);
}

#[test]
fn unpinned_host_placement_rejects_malformed_source_before_offer_discovery() {
    let mut graph = build_chain(&["Relu"]);
    let id = graph.nodes().keys().next().unwrap();
    graph.node_mut(id).set_domain("missing.import");
    let mut provider = AcceleratorEp::new(vec!["Relu"]);
    provider.device = DeviceId::cpu();
    provider.host_model_paths = Some(ModelPathLog::default());
    let provider = Arc::new(provider);
    let result = crate::InferenceSession::builder()
        .model_graph(graph, weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(provider.clone()).then(provider.clone()),
        )
        .placement_control(PlacementControl::new())
        .placement_cost_model(PlacementCostModel::new())
        .build();
    let error = result.err().expect("a node must declare its domain import");
    if crate::session_build::hetero_placement_env_enabled(true) {
        assert!(
            error.to_string().contains("no corresponding opset_import"),
            "{error}"
        );
    }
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

#[test]
fn exclusive_host_placement_preserves_export_and_reports_selected_compile_failure() {
    let graph = build_chain(&["Relu"]);
    for handles_ep_context in [true, false] {
        let mut provider = AcceleratorEp::new(vec!["Relu"]);
        provider.device = DeviceId::cpu();
        provider.handles_ep_context = handles_ep_context;
        let queries = ModelPathLog::default();
        provider.host_model_paths = Some(queries.clone());
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(cpu_slot(0).provider).then(Arc::new(provider)),
            )
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build();
        if handles_ep_context {
            let mut session = result.unwrap();
            assert!(
                !session
                    .placement_plan()
                    .unwrap()
                    .heterogeneous
                    .is_compiled_host_cover()
            );
            assert!(queries.lock().unwrap().is_empty());
            let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
            assert_eq!(
                session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
                [0., 2., 0., 4.]
            );
        } else {
            let error = result
                .err()
                .expect("a failed selected Compile must not use leaf kernels");
            assert!(
                matches!(
                    &error,
                    SessionError::RegionBuild {
                        provider, region, source: nxrt_ep_api::EpError::KernelFailed(message),
                    } if provider == "accel_ep"
                        && region.contains("ai.onnx::Relu@29")
                        && message == "recorded model source path"
                ),
                "{error}"
            );
            assert_eq!(queries.lock().unwrap().len(), 2);
        }
    }
}

#[test]
fn explicit_host_placement_probes_only_the_assigned_root() {
    let graph = build_chain(&["Relu"]);
    let node = graph.nodes().keys().next().unwrap();
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    for (decline, fail_compile) in [(false, false), (true, false), (false, true)] {
        let unused_probes = Arc::new(AtomicUsize::new(0));
        let mut unused = AcceleratorEp::new(vec!["Relu"]);
        unused.device = DeviceId::cpu();
        unused.host_root_probes = Some(unused_probes.clone());
        unused.host_root_failure = Some("unassigned Host root was probed");
        unused.unavailable_kernel = true;

        let chosen_probes = Arc::new(AtomicUsize::new(0));
        let mut chosen = AcceleratorEp::new(if decline { vec![] } else { vec!["Relu"] });
        if decline {
            chosen.claim_only.push("Relu");
        }
        chosen.device = DeviceId::cpu();
        chosen.host_root_probes = Some(chosen_probes.clone());
        chosen.host_root_failure = fail_compile.then_some("assigned Host root failed to compile");
        let result = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_providers(
                crate::ExecutionProviderOrder::new(Arc::new(unused)).then(Arc::new(chosen)),
            )
            .placement_control(PlacementControl::new().require_exclusive(EpId(1)))
            .build();
        assert_eq!(unused_probes.load(Ordering::Relaxed), 0);
        assert_eq!(chosen_probes.load(Ordering::Relaxed), 1);
        if fail_compile {
            let error = result.err().expect("an accepted failure must be terminal");
            assert!(
                error
                    .to_string()
                    .contains("assigned Host root failed to compile"),
                "{error}"
            );
            continue;
        }
        let mut session = result.unwrap();
        assert_eq!(session.exec.adopted_native_host_program(), !decline);
        assert_eq!(
            session
                .placement_plan()
                .unwrap()
                .heterogeneous
                .node_placement[&node],
            EpId(1)
        );
        assert_eq!(
            session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
            [0., 2., 0., 4.]
        );
    }
}

#[test]
fn forwarding_only_placement_does_not_probe_an_unassigned_root() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let value = graph.create_named_value("x", DataType::Float32, static_shape([1]));
    graph.add_input(value);
    graph.add_output(value);
    let probes = Arc::new(AtomicUsize::new(0));
    let mut excluded = AcceleratorEp::new(vec![]);
    excluded.device = DeviceId::cpu();
    excluded.host_root_probes = Some(probes.clone());
    excluded.host_root_failure = Some("a forwarding-only plan did not assign this provider");
    let mut session = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights())
        .execution_providers(
            crate::ExecutionProviderOrder::new(Arc::new(excluded)).then(cpu_slot(1).provider),
        )
        .placement_control(PlacementControl::new().exclude_ep(EpId(0)))
        .build()
        .unwrap();
    assert!(
        session
            .placement_plan()
            .unwrap()
            .heterogeneous
            .node_placement
            .is_empty()
    );
    assert_eq!(probes.load(Ordering::Relaxed), 0);
    let x = Tensor::from_f32(&[1], &[3.]).unwrap();
    assert_eq!(session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);

    let weights = weights();
    let mut exclusive = crate::InferenceSession::builder()
        .model_graph(graph, weights.clone())
        .execution_provider(linked_compile_only_cpu(&weights, OnnxLoadLimits::default()))
        .placement_control(PlacementControl::new().require_exclusive(EpId(0)))
        .build()
        .unwrap();
    assert_eq!(exclusive.run(&[("x", &x)]).unwrap()[0].to_vec_f32(), [3.]);
}

#[test]
fn assigned_host_root_prepares_the_expanded_plan_without_changing_it() {
    let mut graph = build_chain(&["DropBody"]);
    graph.set_opset_import("custom.domain", 1);
    let call = graph.nodes().keys().next().unwrap();
    graph.node_mut(call).set_domain("custom.domain");
    let mut body = build_chain(&["Dropout"]);
    let dropout = body.nodes().keys().next().unwrap();
    body.set_node_outputs(dropout, vec![Some(body.outputs()[0]), None]);
    let function = ModelFunction {
        declaration: onnx::FunctionProto {
            domain: "custom.domain".into(),
            name: "DropBody".into(),
            input: vec!["x".into()],
            output: vec!["t0".into()],
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            ..Default::default()
        },
        body,
    };
    graph.model_functions.insert(function.key(), function);
    let mut provider = AcceleratorEp::new(vec!["Dropout"]);
    provider.device = DeviceId::cpu();
    provider.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    let provider = Arc::new(provider);
    let weights = weights();
    let limits = OnnxLoadLimits::default();
    let plan = PlacementPlanner::new(vec![EpCandidate::from_provider(EpId(0), provider.clone())])
        .with_control(PlacementControl::new().require_exclusive(EpId(0)))
        .plan(&graph, Some(&weights), &limits)
        .unwrap();
    let expanded = plan
        .heterogeneous
        .legalized_graph
        .as_ref()
        .expect("planner expands DropBody");
    let expanded_node = expanded.nodes().values().next().unwrap();
    assert_eq!(expanded_node.op_type, "Dropout");
    assert_eq!(expanded_node.outputs().len(), 2);
    assert!(expanded_node.outputs()[1].is_none());
    let mut session = crate::session_build::build_ordered(
        graph,
        weights,
        crate::ExecutionProviderOrder::new(provider.clone()),
        None,
        None,
        crate::SessionRuntimePolicy::default(),
        Default::default(),
        false,
        &limits,
        None,
        None,
        Some(&plan.heterogeneous),
        true,
    )
    .unwrap();
    assert!(session.adopted_native_host_program());
    let owner: Arc<dyn ExecutionProvider> = provider.clone();
    assert!(Arc::ptr_eq(session.allocation_provider(), &owner));
    assert_eq!(
        *provider.host_root_output_arities.lock().unwrap(),
        [vec![1]]
    );
    assert!(expanded_node.outputs()[1].is_none());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        session.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [-1., 2., -3., 4.]
    );
}

#[test]
fn private_host_root_retains_the_exact_prepared_resource_envelope() {
    use nxrt_ep_api::resources::{ExecutionResources, ResourceDomain};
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
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap());
    let resources =
        Arc::new(ExecutionResources::new(cpu.resource_domain().unwrap().clone(), vec![]).unwrap());
    let graph = build_chain(&["Relu"]);
    let build = |provider: Arc<dyn ExecutionProvider>, resources| {
        crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(provider)
            .execution_resources(resources)
            .build()
    };
    let mut session = build(cpu.clone(), resources.clone()).unwrap();
    assert!(session.exec.adopted_native_host_program());
    let actual = session
        .exec
        .single()
        .unwrap()
        .execution_resources()
        .unwrap();
    assert!(Arc::ptr_eq(actual, &resources));
    let input = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let outputs = session.run(&[("x", &input)]).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), [0., 2., 0., 4.]);
    assert!(outputs[0].managed_allocation_identity().is_some());

    let funding = cpu
        .resource_domain()
        .unwrap()
        .funding(DeviceKey::HOST)
        .unwrap();
    session.validate_temporary_host_arena(&funding).unwrap();
    let ticket = session.begin_temporary_host_arena(&funding, 1).unwrap();
    let error = session
        .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 1,
        })
        .err()
        .expect("an observer cannot reset a graph in a private Host arena");
    assert!(error.to_string().contains("original Host arena"), "{error}");
    session.finish_temporary_host_arena(ticket).unwrap();

    // Native decode names its Host twice and funds verification separately.
    let mut decode = crate::InferenceSession::builder()
        .model_graph(graph.clone(), weights())
        .execution_provider(cpu.clone())
        .cpu_fallback_provider(cpu.clone())
        .sibling_executor_storage(
            crate::SiblingStoragePolicy::from_host_provider(cpu.as_ref()).unwrap(),
        )
        .execution_resources(resources.clone())
        .build()
        .unwrap();
    assert!(decode.exec.adopted_native_host_program());
    assert!(decode.enable_verify_sibling().unwrap());
    let verify = decode.verify_exec.as_ref().unwrap();
    assert!(std::ptr::eq(verify.graph(), decode.exec.graph()));
    assert!(Arc::ptr_eq(
        verify.single().unwrap().execution_resources().unwrap(),
        &resources
    ));
    decode.validate_temporary_host_arena(&funding).unwrap();
    let output = decode.run(&[("x", &input)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), [0., 2., 0., 4.]);
    assert!(output[0].managed_allocation_identity().is_some());

    // The inner CPU can fund its arena. The wrapper advertises the same
    // domain but supplies no proof for the output copies it now owns.
    let mut unproven = AcceleratorEp::new(vec!["Relu"]);
    unproven.inner = CpuExecutionProvider::initialized_with_resources(memory.clone()).unwrap();
    unproven.device = DeviceId::cpu();
    unproven.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    let mut private = build(Arc::new(unproven), resources.clone()).unwrap();
    assert!(private.exec.adopted_native_host_program());
    let error = private.validate_temporary_host_arena(&funding).unwrap_err();
    assert!(
        error.to_string().contains("session output allocator"),
        "{error}"
    );
    assert!(private.begin_temporary_host_arena(&funding, 1).is_err());
    private.ensure_original_host_arena().unwrap();
    assert_eq!(
        private.run(&[("x", &input)]).unwrap()[0].as_bytes(),
        outputs[0].as_bytes()
    );

    let foreign = Arc::new(ExecutionResources::new(ResourceDomain::new(&manager), vec![]).unwrap());
    let error = build(cpu, foreign)
        .err()
        .expect("a foreign domain must be rejected");
    assert!(
        error.to_string().contains("different model domains"),
        "{error}"
    );

    let mut wrapped = AcceleratorEp::new(vec!["Relu"]);
    wrapped.inner = CpuExecutionProvider::initialized_with_resources(memory).unwrap();
    wrapped.device = DeviceId::cpu();
    wrapped.host_compiler_forks = Some(Arc::new(AtomicUsize::new(0)));
    wrapped.host_root_probes = Some(Arc::new(AtomicUsize::new(0)));
    wrapped.host_root_foreign_leaf = true;
    let error = build(Arc::new(wrapped), resources)
        .err()
        .expect("a root leaf cannot discard a prepared envelope");
    assert!(
        matches!(&error, SessionError::Ep(EpError::KernelFailed(reason))
            if reason.contains("no governed model domain")),
        "{error}"
    );
}

#[test]
fn private_host_root_honors_the_optional_rewrite_limit() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, a, b, sum, y] = ["x", "a", "b", "sum", "y"]
        .map(|name| graph.create_named_value(name, DataType::Int64, static_shape([2])));
    graph.add_input(x);
    graph.add_output(y);
    graph.set_initializer(a, inline_i64(&[2], &[1, -2]));
    graph.set_initializer(b, inline_i64(&[2], &[3, 5]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(sum)],
        vec![y],
    ));
    let input = Tensor::from_i64(&[2], &[2, -5]).unwrap();
    {
        let mut session = crate::InferenceSession::builder()
            .model_graph(graph.clone(), weights())
            .execution_provider(crate::session_build::auto_detect_cpu_ep().unwrap())
            .build()
            .unwrap();
        assert!(session.exec.adopted_native_host_program());
        assert!(session.graph().is_initializer(sum));
        assert_eq!(session.graph().num_nodes(), 1);
        assert_eq!(
            session.run(&[("x", &input)]).unwrap()[0].to_vec_i64(),
            [6, -2]
        );
    }
}
