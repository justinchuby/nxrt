use super::*;

#[test]
fn atomic_qmoe_shared_source_conflict_keeps_complete_bank_resident_and_executes_cpu() {
    let (mut graph, weights) = complete_qmoe_weight_delivery_fixture();
    let qmoe = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "SelectedQuantizedExperts")
        .unwrap()
        .clone();
    let x = qmoe.inputs()[0].unwrap();
    let router = qmoe.inputs()[1].unwrap();
    let x_values: Vec<f32> = (0..64).map(|i| i as f32 * 0.03125 - 1.).collect();
    let router_values = [
        9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9.,
    ];
    for (value, dims, data) in [
        (x, vec![4, 16], x_values.as_slice()),
        (router, vec![4, 4], router_values.as_slice()),
    ] {
        while let Some(index) = graph.inputs().iter().position(|input| *input == value) {
            graph.remove_input(index);
        }
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                dims,
                data.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            ))),
        );
    }
    let scales = qmoe.inputs()[3].unwrap();
    let scales_meta = graph.value(scales).clone();
    let observed = graph.create_value(scales_meta.dtype(), scales_meta.shape().to_vec());
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(scales)],
        vec![observed],
    ));
    graph.set_opset_import("", 29);
    graph.add_output(observed);
    let mut reference = crate::session_build::build(
        graph.clone(),
        weights.clone(),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let expected: Vec<_> = reference
        .run(&[])
        .unwrap()
        .iter()
        .map(|tensor| tensor.to_vec_f32())
        .collect();
    assert!(expected[0].iter().all(|v| v.is_finite()));
    assert!(expected[0].iter().any(|v| v.abs() > 1e-5));
    let mut observer = WeightDeliveryEp::new(true, Arc::new(std::sync::Mutex::new(Vec::new())));
    observer.native_metadata_observer = Some(true);
    let observer = Arc::new(observer);
    let mut exec = crate::session_build::build(
        graph.clone(),
        weights,
        observer.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(
        exec.weight_handles.is_empty(),
        "one shared-source conflict must keep the entire atomic bank resident"
    );
    assert!(
        exec.plan
            .iter()
            .all(|plan| !plan.has_lazy_bindings && !plan.routed_residency)
    );
    let banks = super::super::build::finalized_expert_banks(
        &graph,
        &test_selected_node_contracts(&graph, observer.as_ref()),
        &exec.weight_handles,
        &exec.expert_region_candidates,
    )
    .unwrap();
    assert_eq!(banks.len(), 1);
    assert!(!banks[0].group().members.contains(&x));
    assert!(!banks[0].group().members.contains(&router));
    assert!(matches!(
        banks[0].delivery(),
        nxrt_ep_api::ExpertBankDelivery::Resident
    ));
    assert!(banks[0].lazy_members().is_none());
    for _ in 0..2 {
        let actual: Vec<_> = exec
            .run(&[])
            .unwrap()
            .iter()
            .map(|tensor| tensor.to_vec_f32())
            .collect();
        assert_eq!(actual, expected);
    }
    assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
}

/// This intentionally exercises the host ChildExecutor. Whole-graph EP claim
/// execution is a separate mandatory graph_kernel_tests acceptance boundary.
#[test]
fn nested_if_captured_external_qmoe_conflict_is_resident_and_preserves_scope() {
    let (flat, weights) = complete_qmoe_weight_delivery_fixture();
    let original = flat
        .nodes()
        .values()
        .find(|node| node.op_type == "SelectedQuantizedExperts")
        .unwrap()
        .clone();
    let scales = original.inputs()[3].unwrap();
    let scale_metadata = flat.value(scales).clone();
    let expected_echo: Vec<f32> = weights
        .bytes(&flat.initializers()[&scales])
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let mut graph = Graph::new();
    graph.ir_version = flat.ir_version;
    graph.set_opset_imports(flat.opset_imports().clone());
    graph.set_opset_import(String::new(), 29);
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let condition = graph.create_named_value("condition", DataType::Bool, vec![]);
    let x = graph.create_named_value("X", DataType::Float32, static_shape([4, 16]));
    let router = graph.create_named_value("router", DataType::Float32, static_shape([4, 4]));
    graph.set_inputs(vec![condition, x, router]);
    let mut root_banks = HashMap::new();
    for (&value, weight) in flat.initializers() {
        let name = flat.value(value).name.as_ref().unwrap().clone();
        let root = graph.create_named_value(
            &name,
            weight.dtype(),
            static_shape(weight.dims().iter().copied()),
        );
        graph.set_initializer(root, weight.clone());
        root_banks.insert(name, root);
    }
    let y = graph.create_named_value("selected", DataType::Float32, static_shape([4, 16]));
    let echo = graph.create_named_value(
        "scale_echo",
        scale_metadata.dtype(),
        scale_metadata.shape().to_vec(),
    );
    graph.set_outputs(vec![y, echo]);
    let owner = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![y, echo],
    ));
    for (attribute, negative) in [("then_branch", false), ("else_branch", true)] {
        let mut body = flat.clone();
        // GraphProto bodies inherit imports; no made-up body-level model table.
        body.clear_opset_imports();
        while !body.inputs().is_empty() {
            body.remove_input(0);
        }
        body.clear_initializers();
        let qmoe = body.nodes().keys().next().unwrap();
        assert_eq!(qmoe, owner, "overlapping local NodeIds must not mix scopes");
        body.node_mut(qmoe).set_version(None); // inherit private revision 1
        let source_y = body.node(qmoe).outputs()[0].unwrap();
        let scale_echo = body.create_named_value(
            "nested_scale_echo_value",
            scale_metadata.dtype(),
            scale_metadata.shape().to_vec(),
        );
        let mut identity = Node::new(NodeId(0), "Identity", vec![Some(scales)], vec![scale_echo]);
        identity.name = "nested_scale_echo".into();
        identity.version = Some(29);
        body.insert_node(identity);
        let result = if negative {
            let result =
                body.create_named_value("negative_y", DataType::Float32, static_shape([4, 16]));
            body.insert_node(Node::new(
                NodeId(0),
                "Neg",
                vec![Some(source_y)],
                vec![result],
            ));
            result
        } else {
            source_y
        };
        body.set_outputs(vec![result, scale_echo]);
        assert!(!body.required_outer_names().is_empty());
        graph
            .node_mut(owner)
            .attributes_mut()
            .insert(attribute.into(), Attribute::Graph(Box::new(body.clone())));
        graph.set_subgraph(owner, attribute, body);
    }
    let mut reference = crate::session_build::build(
        flat,
        weights.clone(),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut observer = WeightDeliveryEp::new(true, Arc::new(std::sync::Mutex::new(Vec::new())));
    observer.native_metadata_observer = Some(true);
    let observer = Arc::new(observer);
    let mut exec = crate::session_build::build(
        graph,
        weights.clone(),
        observer.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let assert_run = |exec: &mut Executor, reference: &mut Executor, selected: bool, shift: f32| {
        let values: Vec<f32> = (0..64).map(|i| i as f32 * 0.03125 - 1. + shift).collect();
        let input = Tensor::from_f32(&[4, 16], &values).unwrap();
        let router = Tensor::from_f32(
            &[4, 4],
            &[
                9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9.,
            ],
        )
        .unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(selected)]).unwrap();
        let expected = reference
            .run(&[("X", &input), ("router", &router)])
            .unwrap()[0]
            .to_vec_f32();
        let expected: Vec<_> = expected
            .into_iter()
            .map(|v| if selected { v } else { -v })
            .collect();
        assert!(expected.iter().all(|v| v.is_finite()));
        assert!(expected.iter().any(|v| v.abs() > 1e-5));
        let actual = exec
            .run(&[
                ("condition", &condition),
                ("X", &input),
                ("router", &router),
            ])
            .unwrap();
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_eq!(actual[1].to_vec_f32(), expected_echo);
        expected
    };
    let a = assert_run(&mut exec, &mut reference, true, 0.);
    let b = assert_run(&mut exec, &mut reference, false, 0.5);
    let invalid = Tensor::from_f32(&[4, 15], &[0.25; 60]).unwrap();
    let router_input = Tensor::from_f32(&[4, 4], &[1.; 16]).unwrap();
    let condition_input = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    assert!(
        exec.run(&[
            ("condition", &condition_input),
            ("X", &invalid),
            ("router", &router_input)
        ])
        .is_err()
    );
    let again = assert_run(&mut exec, &mut reference, true, 0.25);
    assert!(a.iter().zip(&b).any(|(a, b)| (a - b).abs() > 1e-4));
    assert!(
        a.iter().zip(&again).any(|(a, b)| (a - b).abs() > 1e-4),
        "last A must rebind its current values, not replay first A"
    );
    assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
    for attribute in ["then_branch", "else_branch"] {
        let child = &exec.subgraph_execs[&(owner, attribute.into())];
        assert!(child.runs > 0 && !child.compiled.is_empty());
        for compiled in &child.compiled {
            let child_exec = compiled.direct();
            assert!(Arc::ptr_eq(child_exec.weights(), &weights));
            assert_eq!(child_exec.graph.opset_imports()[""], 29);
            assert_eq!(child_exec.graph.opset_imports()[nxrt_ir::RUNTIME_DOMAIN], 1);
            assert_eq!(
                child_exec.graph.initializers().len(),
                root_banks.len(),
                "every external bank must really close as an immutable child initializer"
            );
            assert_eq!(child_exec.expert_region_candidates.len(), root_banks.len());
            assert!(
                child_exec
                    .expert_region_candidates
                    .values()
                    .all(|catalog| catalog.is_pageable()),
                "fallback must be caused by the shared consumer, not missing geometry/backing"
            );
            assert!(
                child_exec.graph.initializers().keys().any(|local| *local
                    != root_banks[child_exec.graph.value(*local).name.as_ref().unwrap()])
            );
            assert!(child_exec.weight_handles.is_empty());
            assert!(child_exec.residency_plan().is_empty());
            assert!(
                child_exec
                    .plan
                    .iter()
                    .all(|plan| !plan.has_lazy_bindings && !plan.routed_residency)
            );
            let banks = super::super::build::finalized_expert_banks(
                &child_exec.graph,
                &test_selected_node_contracts(&child_exec.graph, observer.as_ref()),
                &child_exec.weight_handles,
                &child_exec.expert_region_candidates,
            )
            .unwrap();
            assert_eq!(banks.len(), 1);
            assert_eq!(
                banks[0].group().members.len(),
                root_banks.len(),
                "activation/router captures are not weight members"
            );
            assert!(matches!(
                banks[0].delivery(),
                nxrt_ep_api::ExpertBankDelivery::Resident
            ));
            assert!(banks[0].lazy_members().is_none());
            for (&local, weight) in child_exec.graph.initializers() {
                let name = child_exec.graph.value(local).name.as_ref().unwrap();
                let parent = root_banks[name];
                assert_eq!(weight, &exec.graph.initializers()[&parent]);
                let provenance = weights
                    .external_mmap_provenance(&exec.graph.initializers()[&parent])
                    .expect("real external parent mapping remains live");
                assert_eq!(
                    child_exec.weights().external_mmap_provenance(weight),
                    Some(provenance)
                );
                assert!(banks[0].group().members.contains(&local));
            }
        }
    }
    let queries = observer.native_delivery_queries.lock().unwrap();
    assert!(
        queries
            .iter()
            .any(|(name, op, version, _)| name == "nested_scale_echo"
                && op == "Identity"
                && *version == 29)
    );
    assert!(
        !queries
            .iter()
            .any(|(name, _, version, _)| name == "nested_scale_echo" && *version != 29)
    );
    assert!(
        queries
            .iter()
            .any(|(_, op, version, _)| op == "SelectedQuantizedExperts" && *version == 1)
    );
}

#[test]
fn claimed_graph_preserves_host_mapping_without_pager_or_leaf_fallback() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let bank = [2f32, -1., 3., 4.];
    let path = std::env::temp_dir().join(format!(
        "claimed-host-mapping-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut bytes = vec![0u8; 16];
    bytes.extend(bank.iter().flat_map(|v| v.to_ne_bytes()));
    std::fs::write(&path, bytes).unwrap();
    graph.set_initializer(
        w,
        WeightRef::External {
            path: path.clone(),
            offset: 16,
            length: 16,
            dtype: DataType::Float32,
            dims: vec![2, 2],
        },
    );
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    let mut weights = WeightStore::new();
    weights.map_external(&path).unwrap();
    let weights = Arc::new(weights);
    let (mapping_id, offset, len) = weights
        .external_mmap_provenance(&graph.initializers()[&w])
        .unwrap();
    let source = GraphMappingWitness {
        region: nxrt_ep_api::ExternalMmapRegion {
            mapping_id,
            offset,
            len,
        },
        pointer: weights.bytes(&graph.initializers()[&w]).unwrap().as_ptr() as usize,
    };
    let observations = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut provider = WeightDeliveryEp::new(true, observations.clone());
    provider.native_metadata_observer = Some(true);
    provider.graph_mapping = Some(source);
    let provider = Arc::new(provider);
    let declaration = provider.weight_delivery(graph.node(node), 18);
    assert!(declaration.input(1).borrows_host_mapping());
    let mut exec = crate::session_build::build(
        graph,
        weights.clone(),
        provider.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(exec.plan.len(), 1);
    assert!(exec.plan[0].graph_kernel && exec.plan[0].has_lazy_bindings);
    for input in [[1f32, 2., 3., 4.], [-2., 1., 0.5, -3.], [1., 2., 3., 4.]] {
        let expected: Vec<f32> = (0..2)
            .flat_map(|r| {
                (0..2).map(move |c| input[r * 2] * bank[c] + input[r * 2 + 1] * bank[2 + c])
            })
            .collect();
        assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| v.abs() > 1.));
        let tensor = Tensor::from_f32(&[2, 2], &input).unwrap();
        let output = exec
            .run(&[("x", &tensor)])
            .expect("an accepted host-mapping graph must execute without asking for a pager");
        assert_eq!(output[0].to_vec_f32(), expected);
    }
    let events = observations.lock().unwrap();
    assert!(events.contains(&"graph.mapped.claim"));
    assert_eq!(
        events
            .iter()
            .filter(|&&e| e == "graph.mapped.compile")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|&&e| e == "graph.mapped.execute")
            .count(),
        3
    );
    assert!(!events.contains(&"graph.mapped.forbidden_page"));
    drop(events);
    assert_eq!(
        weights.external_mmap_provenance(&exec.graph.initializers()[&w]),
        Some((mapping_id, offset, len))
    );
    drop(exec);
    drop(provider);
    drop(weights);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn grouped_external_bank_keeps_bias_and_shared_consumer_resident_across_route_changes() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([2, 1]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 2, 2]));
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 1, 2]));
    let echo = graph.create_named_value("echo", DataType::Float32, static_shape([2, 2, 2]));
    graph.add_input(x);
    graph.add_input(routes);
    graph.add_output(y);
    graph.add_output(echo);
    let bank = [1f32, 2., 3., 4., 5., 6., 7., 8.];
    let biases = [1f32, -1., 2., -2.];
    let path = std::env::temp_dir().join(format!(
        "grouped-delivery-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut payload = vec![0u8; 16];
    for f in bank.iter().chain(&biases) {
        payload.extend_from_slice(&f.to_ne_bytes());
    }
    std::fs::write(&path, payload).unwrap();
    for (value, offset, length, dims) in [(w, 16, 32, vec![2, 2, 2]), (bias, 48, 16, vec![2, 2])] {
        graph.set_initializer(
            value,
            WeightRef::External {
                path: path.clone(),
                offset,
                length,
                dtype: DataType::Float32,
                dims,
            },
        );
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(w), Some(routes), Some(bias)],
        vec![y],
    ));
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(w)], vec![echo]));
    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    let store = Arc::new(store);
    let original = store
        .external_mmap_provenance(&graph.initializers()[&w])
        .unwrap();
    let mut observer = WeightDeliveryEp::new(true, Arc::new(std::sync::Mutex::new(Vec::new())));
    observer.native_metadata_observer = Some(true);
    let observer = Arc::new(observer);
    let mut exec = crate::session_build::build(
        graph.clone(),
        store.clone(),
        observer.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let declarations = test_selected_node_contracts(&graph, observer.as_ref());
    let groups = super::super::build::finalized_expert_banks(
        &graph,
        &declarations,
        &exec.weight_handles,
        &exec.expert_region_candidates,
    )
    .unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].group().members, vec![w, bias]);
    assert!(matches!(
        groups[0].delivery(),
        nxrt_ep_api::ExpertBankDelivery::Resident
    ));
    assert!(exec.weight_handles.is_empty());
    assert!(
        exec.plan
            .iter()
            .all(|p| !p.has_lazy_bindings && !p.routed_residency)
    );
    for (input, selected) in [
        ([1f32, 2., 3., 4.], [0i64, 1]),
        ([2., -1., 1., 3.], [1, 0]),
        ([1., 2., 3., 4.], [0, 1]),
    ] {
        let xv = Tensor::from_f32(&[2, 2], &input).unwrap();
        let rv = Tensor::from_i64(&[2, 1], &selected).unwrap();
        let expected: Vec<_> = (0..2)
            .flat_map(|row| {
                (0..2).map(move |col| {
                    let e = selected[row] as usize;
                    input[row * 2] * bank[e * 4 + col]
                        + input[row * 2 + 1] * bank[e * 4 + 2 + col]
                        + biases[e * 2 + col]
                })
            })
            .collect();
        assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| v.abs() > 1.));
        let outputs = exec.run(&[("x", &xv), ("routes", &rv)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), expected);
        assert_eq!(outputs[1].to_vec_f32(), bank);
    }
    let bad = Tensor::from_i64(&[2, 1], &[0, 2]).unwrap();
    let xv = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.]).unwrap();
    assert!(exec.run(&[("x", &xv), ("routes", &bad)]).is_err());
    let good = Tensor::from_i64(&[2, 1], &[0, 1]).unwrap();
    assert_eq!(
        exec.run(&[("x", &xv), ("routes", &good)]).unwrap()[0].to_vec_f32(),
        [8., 9., 45., 48.]
    );
    assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        store
            .external_mmap_provenance(&graph.initializers()[&w])
            .unwrap(),
        original
    );
    drop(exec);
    drop(store);
    std::fs::remove_file(path).unwrap();
}
