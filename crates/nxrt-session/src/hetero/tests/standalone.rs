use super::*;

fn onnx_tensor_type(dims: &[i64]) -> onnx::TypeProto {
    use onnx::tensor_shape_proto::{Dimension, dimension::Value as DV};
    onnx::TypeProto {
        value: Some(onnx::type_proto::Value::TensorType(
            onnx::type_proto::Tensor {
                elem_type: 1,
                shape: Some(onnx::TensorShapeProto {
                    dim: dims
                        .iter()
                        .map(|&n| Dimension {
                            value: Some(DV::DimValue(n)),
                            ..Default::default()
                        })
                        .collect(),
                }),
            },
        )),
        ..Default::default()
    }
}

fn onnx_value_info(name: &str, dims: &[i64]) -> onnx::ValueInfoProto {
    onnx::ValueInfoProto {
        name: name.to_string(),
        r#type: Some(onnx_tensor_type(dims)),
        ..Default::default()
    }
}

fn onnx_f32_initializer(name: &str, data: &[f32]) -> onnx::TensorProto {
    onnx::TensorProto {
        name: name.to_string(),
        data_type: 1,
        dims: vec![data.len() as i64],
        raw_data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ..Default::default()
    }
}

fn onnx_node(op: &str, inputs: &[&str], outputs: &[&str]) -> onnx::NodeProto {
    onnx::NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

fn onnx_call(op: &str, domain: &str, inputs: &[&str], outputs: &[&str]) -> onnx::NodeProto {
    let mut node = onnx_node(op, inputs, outputs);
    node.domain = domain.to_string();
    node
}

fn onnx_float_attr(name: &str, value: f32) -> onnx::AttributeProto {
    onnx::AttributeProto {
        name: name.to_string(),
        r#type: onnx::attribute_proto::AttributeType::Float as i32,
        f: Some(value),
        ..Default::default()
    }
}

fn onnx_ref_attr(name: &str, ref_attr_name: &str) -> onnx::AttributeProto {
    onnx::AttributeProto {
        name: name.to_string(),
        ref_attr_name: ref_attr_name.to_string(),
        r#type: onnx::attribute_proto::AttributeType::Float as i32,
        ..Default::default()
    }
}

fn onnx_call_with_attrs(
    op: &str,
    domain: &str,
    inputs: &[&str],
    outputs: &[&str],
    attributes: Vec<onnx::AttributeProto>,
) -> onnx::NodeProto {
    let mut node = onnx_call(op, domain, inputs, outputs);
    node.attribute = attributes;
    node
}

fn attributed_leaky_relu_model_bytes() -> Vec<u8> {
    let mut body = onnx_node("LeakyRelu", &["X"], &["Y"]);
    body.attribute = vec![onnx_ref_attr("alpha", "alpha")];
    let func = onnx::FunctionProto {
        name: "ParamLeakyRelu".to_string(),
        domain: "custom.domain".to_string(),
        input: vec!["X".to_string()],
        output: vec!["Y".to_string()],
        attribute: vec!["alpha".to_string()],
        node: vec![body],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        ..Default::default()
    };
    let graph = onnx::GraphProto {
        input: vec![onnx_value_info("x", &[4])],
        output: vec![onnx_value_info("y", &[4])],
        node: vec![onnx_call_with_attrs(
            "ParamLeakyRelu",
            "custom.domain",
            &["x"],
            &["y"],
            vec![onnx_float_attr("alpha", 0.25)],
        )],
        ..Default::default()
    };
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![
            onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            },
            onnx::OperatorSetIdProto {
                domain: "custom.domain".to_string(),
                version: 1,
            },
        ],
        graph: Some(graph),
        functions: vec![func],
        ..Default::default()
    }
    .encode_to_vec()
}

fn fused_add_relu_model_bytes() -> Vec<u8> {
    let func = onnx::FunctionProto {
        name: "FusedAddRelu".to_string(),
        domain: "custom.domain".to_string(),
        input: vec!["X".to_string(), "B".to_string()],
        output: vec!["Y".to_string()],
        node: vec![
            onnx_node("Add", &["X", "B"], &["sum"]),
            onnx_node("Relu", &["sum"], &["Y"]),
        ],
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        ..Default::default()
    };
    let graph = onnx::GraphProto {
        input: vec![onnx_value_info("x", &[4])],
        output: vec![onnx_value_info("y", &[4])],
        initializer: vec![onnx_f32_initializer("b", &[1.0, -3.0, 10.0, -20.0])],
        node: vec![onnx_call(
            "FusedAddRelu",
            "custom.domain",
            &["x", "b"],
            &["y"],
        )],
        ..Default::default()
    };
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![
            onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            },
            onnx::OperatorSetIdProto {
                domain: "custom.domain".to_string(),
                version: 1,
            },
        ],
        graph: Some(graph),
        functions: vec![func],
        ..Default::default()
    }
    .encode_to_vec()
}

#[test]
fn partition_assembly_keeps_assignments_without_leaf_admission() {
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let boundary = graph.node(nodes[1]).output_values().next().unwrap();
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let placement = HashMap::from([
        (nodes[0], EpId(0)),
        (nodes[1], EpId(0)),
        (nodes[2], EpId(1)),
    ]);

    let plan = plan_assigned(Cow::Borrowed(&graph), false, &providers, |node| {
        placement.get(&node).copied()
    })
    .unwrap();
    assert_eq!(plan.node_placement, placement);
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.partitions[0].nodes, nodes[..2]);
    assert_eq!(plan.partitions[0].outputs, [boundary]);
    assert_eq!(plan.partitions[1].nodes, nodes[2..]);
    assert_eq!(plan.partitions[1].inputs, [boundary]);
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, boundary);
}

#[test]
fn priority_placement_selects_provider_offers_before_querying_fallback() {
    let graph = build_chain(&["Neg", "Relu", "Abs", "Neg"]);
    let nodes = graph.topological_order().unwrap();
    let probes = Arc::new(Mutex::new(Vec::new()));
    let mut primary = AcceleratorEp::new(vec!["Relu", "Abs"]);
    primary.probes = Some(probes.clone());
    let primary_device = primary.device;
    let mut fallback = AcceleratorEp::new(vec!["Relu", "Abs", "Neg"]);
    fallback.device.index = 1;
    fallback.probes = Some(probes.clone());
    fallback.must_not_probe = vec!["Relu", "Abs"];
    let fallback_device = fallback.device;
    let providers = vec![
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::new(primary),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::new(fallback),
        },
    ];
    let PlacementDecision::Heterogeneous(plan) =
        classify_placement(&graph, &providers, &OnnxLoadLimits::default()).unwrap()
    else {
        panic!("expected the uncovered Neg to be assigned to the fallback");
    };
    assert_eq!(plan.partitions[0].nodes, nodes[..1]);
    assert_eq!(plan.partitions[0].ep, EpId(1));
    assert_eq!(plan.partitions[1].nodes, nodes[1..3]);
    assert_eq!(plan.partitions[1].ep, EpId(0));
    assert_eq!(plan.partitions[2].nodes, nodes[3..]);
    assert_eq!(plan.partitions[2].ep, EpId(1));
    assert_eq!(
        *probes.lock().unwrap(),
        [
            (primary_device, nodes[0]),
            (primary_device, nodes[1]),
            (primary_device, nodes[2]),
            (primary_device, nodes[3]),
            (fallback_device, nodes[0]),
            (fallback_device, nodes[3]),
        ],
    );
}

#[test]
fn priority_offers_preserve_earlier_regions_without_closing_a_cycle() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    let mut value = |name| graph.create_named_value(name, DataType::Float32, static_shape([4]));
    let (x, a, b, sum, product) = (
        value("x"),
        value("a"),
        value("b"),
        value("sum"),
        value("product"),
    );
    graph.add_input(x);
    graph.add_output(sum);
    graph.add_output(product);
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![a]));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![b]));
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![sum],
    ));
    let mul = graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(a), Some(b)],
        vec![product],
    ));
    let providers = vec![accel_slot(0, vec!["Relu", "Add"]), cpu_slot(1)];
    let limits = OnnxLoadLimits::default();
    let plan = plan(&graph, &providers, &limits).unwrap();
    let actual: Vec<_> = plan
        .partitions
        .iter()
        .map(|part| (part.ep, part.nodes.as_slice()))
        .collect();
    assert_eq!(
        actual,
        [
            (EpId(1), &[neg][..]),
            (EpId(0), &[relu, add][..]),
            (EpId(1), &[mul][..])
        ],
    );
    assert_eq!(plan.partitions[1].inputs, [x, b]);
    assert_eq!(plan.partitions[1].outputs, [a, sum]);

    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let view = OrtGraphView::new(&view);
    let offers = [
        SourceRegionClaim {
            node_ids: vec![neg, mul],
            input_values: vec![x, a],
            output_values: vec![b, product],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![neg],
            input_values: Vec::new(),
            output_values: vec![b],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![neg],
            input_values: vec![x],
            output_values: Vec::new(),
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![neg],
            input_values: vec![x],
            output_values: vec![b],
            lowered_work: None,
        },
        SourceRegionClaim {
            node_ids: vec![mul],
            input_values: vec![a, b],
            output_values: vec![product],
            lowered_work: None,
        },
    ];
    let offers = ClosedHostOffers::new(&view, offers.into());
    assert_eq!(
        offers.iter().count(),
        3,
        "incomplete offers cannot enter recovery"
    );
    let selected = select_closed_host_offers(
        &view,
        &plan.partitions[1..2],
        &HashSet::from([relu, add]),
        offers.iter(),
        None,
    )
    .unwrap();
    assert_eq!(
        selected
            .iter()
            .map(|offer| offer.node_ids.as_slice())
            .collect::<Vec<_>>(),
        [&[neg][..], &[mul][..]],
    );
    assert_eq!(selected[0].output_values, [b]);

    let tensor = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    let inputs = [("x", &tensor)];
    let expected = reference(&graph, &inputs);
    let actual = execute(&plan, &graph, &weights(), &providers, &inputs, &limits).unwrap();
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
}

#[test]
fn exact_device_claims_reject_invalid_indivisible_cuts() {
    let graph = build_chain(&["Neg", "Relu", "Tanh"]);
    let topo = graph.topological_order().unwrap();
    let [first, middle, last] = topo.as_slice() else {
        panic!("expected three source nodes");
    };
    let cache = source_view_cache(&graph).unwrap();
    let view = nxrt_ir::GraphView::new(&graph, &cache);
    let host: &[&[NodeId]] = &[&[*middle]];
    let claims =
        crate::InferenceSession::exact_device_claims(&view, host, &[&[*first], &[*last]]).unwrap();
    assert_eq!(claims[0].node_ids, [*first]);
    assert_eq!(claims[1].node_ids, [*last]);

    let invalid: &[(&[&[NodeId]], &str)] = &[
        (&[], "at least one Device region"),
        (&[&[*first], &[]], "Device region #1 has no source nodes"),
        (
            &[&[*first], &[NodeId(u32::MAX)]],
            "Device region #1 names absent source node",
        ),
        (&[&[*first], &[*first]], "appears more than once"),
        (&[&[*first]], "does not cover source node"),
        (&[&[*first, *last]], "form a cycle"),
    ];
    for (device, reason) in invalid {
        let error = crate::InferenceSession::exact_device_claims(&view, host, device)
            .expect_err("an invalid exact cover must not reach Device offer discovery");
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn selected_regions_must_cover_each_source_node_once() {
    let graph = build_chain(&["Relu", "Abs"]);
    let nodes = graph.topological_order().unwrap();
    let first_output = graph.node(nodes[0]).output_values().next().unwrap();
    let first = Partition {
        execution: PartitionExecution::Extracted,
        ep: EpId(0),
        device: DeviceId::cpu(),
        nodes: vec![nodes[0]],
        inputs: graph.inputs().to_vec(),
        outputs: vec![first_output],
    };
    let second = Partition {
        nodes: vec![nodes[1]],
        inputs: vec![first_output],
        outputs: graph.outputs().to_vec(),
        ..first.clone()
    };

    let plan = plan_selected_regions(&graph, vec![first.clone(), second]).unwrap();
    assert_eq!(plan.partitions.len(), 2, "do not re-group selected regions");
    let incomplete = plan_selected_regions(&graph, vec![first.clone()]).unwrap_err();
    assert!(incomplete.to_string().contains("no selected region covers"));
    let conflicting = Partition {
        ep: EpId(1),
        ..first.clone()
    };
    let overlap = plan_selected_regions(&graph, vec![first, conflicting]).unwrap_err();
    assert!(overlap.to_string().contains("more than once"));
}

#[test]
fn selected_regions_cannot_hide_cross_provider_edges() {
    let graph = build_chain(&["Relu", "Abs"]);
    let nodes = graph.topological_order().unwrap();
    let boundary = graph.node(nodes[0]).output_values().next().unwrap();
    let producer = Partition {
        execution: PartitionExecution::Extracted,
        ep: EpId(0),
        device: DeviceId::cpu(),
        nodes: vec![nodes[0]],
        inputs: graph.inputs().to_vec(),
        outputs: vec![boundary],
    };
    let consumer = Partition {
        execution: PartitionExecution::Extracted,
        ep: EpId(1),
        device: DeviceId::new(DeviceType::Mlx, 0),
        nodes: vec![nodes[1]],
        inputs: vec![boundary],
        outputs: graph.outputs().to_vec(),
    };

    let valid = plan_selected_regions(&graph, vec![consumer.clone(), producer.clone()]).unwrap();
    assert_eq!(valid.transfers.len(), 1);
    assert_eq!(valid.transfers[0].value, boundary);
    let omitted_input = Partition {
        inputs: vec![],
        ..consumer.clone()
    };
    let error = plan_selected_regions(&graph, vec![producer.clone(), omitted_input]).unwrap_err();
    assert!(error.to_string().contains("missing from the input ports"));
    let extra_input = Partition {
        inputs: vec![boundary, graph.inputs()[0]],
        ..consumer.clone()
    };
    let error = plan_selected_regions(&graph, vec![producer.clone(), extra_input]).unwrap_err();
    assert!(error.to_string().contains("not read by this region"));
    let omitted_graph_output = Partition {
        outputs: vec![],
        ..consumer.clone()
    };
    let error =
        plan_selected_regions(&graph, vec![producer.clone(), omitted_graph_output]).unwrap_err();
    assert!(error.to_string().contains("region #1 on EpId(1)"));
    assert!(error.to_string().contains("missing from the output ports"));
    let omitted_output = Partition {
        outputs: vec![],
        ..producer
    };
    let error = plan_selected_regions(&graph, vec![omitted_output, consumer]).unwrap_err();
    assert!(error.to_string().contains("missing from the output ports"));
}

#[test]
fn pure_cpu_single_partition() {
    // Accelerator supports nothing; every node lands on the CPU EP as one
    // partition, with no cross-device transfers.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec![]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(1));
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&out, &reference(&graph, &[("x", &x)]));
}

#[test]
fn kept_function_declined_by_assignment_ep_is_inlined_and_runs() {
    let bytes = fused_add_relu_model_bytes();
    let keep = |node: &Node,
                _opset: u64,
                _dtypes: &[DataType],
                _function: &nxrt_ir::onnx::FunctionProto,
                _local_calls: bool| node.op_type == "FusedAddRelu";
    let (graph, store) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &bytes,
        ".",
        &keep,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("filtered load keeps synthetic fused function");
    assert_eq!(
        op_count(&graph, "FusedAddRelu"),
        1,
        "load-time keep predicate should leave the fused function call in the graph"
    );
    let (reference_graph, reference_store) = nxrt_loader::load_model_bytes_with_weights(
        &bytes,
        ".",
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("unfiltered load inlines function body");
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan
        .legalized_graph
        .as_ref()
        .expect("fused function should be legalized");

    assert_eq!(op_count(legalized, "FusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
    assert_eq!(op_count(legalized, "Relu"), 1);
    assert!(
        plan.node_placement
            .iter()
            .any(|(&node, &ep)| legalized.node(node).op_type == "Relu" && ep == EpId(0)),
        "primitive body ops should be repartitioned after legalization"
    );

    let x = Tensor::from_f32(&[4], &[-2.0, 4.0, -5.0, 100.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &store,
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut reference_exec = crate::session_build::build(
        reference_graph,
        reference_store,
        cpu_slot(0).provider,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference_exec.run(&[("x", &x)]).unwrap();
    assert_byte_identical(&hetero, &reference);
}

#[test]
fn attribute_parameterized_kept_function_binds_during_legalization() {
    let bytes = attributed_leaky_relu_model_bytes();
    let keep = |node: &Node,
                _opset: u64,
                _dtypes: &[DataType],
                _function: &nxrt_ir::onnx::FunctionProto,
                _local_calls: bool| node.op_type == "ParamLeakyRelu";
    let (graph, _store) = nxrt_loader::load_model_bytes_with_weights_filtered(
        &bytes,
        ".",
        &keep,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .expect("filtered load keeps synthetic attributed function");
    assert_eq!(op_count(&graph, "ParamLeakyRelu"), 1);
    let function = graph
        .model_functions
        .get(&ModelFunctionKey::new(
            "custom.domain",
            "ParamLeakyRelu",
            "",
        ))
        .expect("model-local function catalog should retain metadata");
    assert_eq!(function.declaration.attribute, vec!["alpha".to_string()]);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default())
        .expect("formal attributes should bind during legalization");
    let legalized = plan.legalized_graph.as_ref().unwrap();
    let leaky = legalized
        .nodes()
        .iter()
        .find(|(_, node)| node.op_type == "LeakyRelu")
        .map(|(_, node)| node)
        .expect("function body should be present");
    assert_eq!(
        leaky.attr("alpha").and_then(Attribute::as_float),
        Some(0.25)
    );
}

#[test]
fn nested_kept_functions_legalize_to_fixpoint() {
    let graph = kept_fused_add_relu_graph(true);
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan
        .legalized_graph
        .as_ref()
        .expect("nested fused functions should be legalized");

    assert_eq!(op_count(legalized, "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "InnerFusedAddRelu"), 0);
    assert_eq!(op_count(legalized, "Add"), 1);
    assert_eq!(op_count(legalized, "Relu"), 1);

    let x = Tensor::from_f32(&[4], &[-2.0, 4.0, -5.0, 100.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference(&primitive_add_relu_graph(), &[("x", &x)]);
    assert_byte_identical(&hetero, &reference);
}

#[test]
fn mixed_session_owns_its_identity_and_borrows_no_region_for_bookkeeping() {
    use nxrt_ep_api::executor_artifacts::ExecutorInstanceId;

    let graph = build_chain(&["Relu", "Abs"]);
    let weights = weights();
    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let owner = cpu_slot(2).provider;
    let limits = OnnxLoadLimits::default();
    let build = || {
        SessionPlan::build(
            plan(&graph, &providers, &limits).unwrap(),
            &graph,
            &weights,
            &providers,
            &owner,
            None,
            &limits,
        )
        .unwrap()
    };
    let mut first = build();
    let second = build();
    let id = first.instance_id();
    assert_ne!(id, ExecutorInstanceId::UNSCOPED);
    assert_ne!(id, second.instance_id());
    assert_eq!(first.native_regions().count(), 2);
    for region in first.native_regions().chain(second.native_regions()) {
        assert_ne!(id, region.instance_id());
        assert_ne!(second.instance_id(), region.instance_id());
    }
    assert!(Arc::ptr_eq(first.weights(), &weights));
    assert!(std::ptr::addr_eq(first.memory_owner(), owner.as_ref()));
    let mut session = crate::InferenceSession::from_region_plan(second);
    assert!(!session.main_exec_workspace_lane_pinned());
    session.set_main_exec_pin_workspace_lane(true);
    assert!(session.main_exec_workspace_lane_pinned());
    assert!(
        session
            .exec
            .native_regions()
            .all(|r| r.workspace_lane_pinned())
    );
    assert!(first.native_regions().all(|r| !r.workspace_lane_pinned()));
    session.set_main_exec_pin_workspace_lane(false);
    assert!(
        session
            .exec
            .native_regions()
            .all(|r| !r.workspace_lane_pinned())
    );
    let owners = Arc::strong_count(&owner);
    let allocator = session.host_tensor_allocator().unwrap();
    assert_eq!(Arc::strong_count(&owner), owners + 1);
    drop(session);
    let payload = allocator.from_f32(&[1], &[7.]).unwrap();
    drop(allocator);
    assert_eq!(payload.to_vec_f32(), [7.]);
    assert!(first.require_persistent_mut("test").is_err());
    assert!(!first.reset_device_graph().unwrap());
    let x = Tensor::from_f32(&[4], &[-1., 2., -3., 4.]).unwrap();
    assert_eq!(
        first.run(&[("x", &x)]).unwrap()[0].to_vec_f32(),
        [0., 2., 0., 4.]
    );
    assert_eq!(first.instance_id(), id);
}

#[test]
fn mixed_plan_uses_one_legalized_graph_for_metadata_and_binding_diagnostics() {
    let graph = kept_fused_add_relu_graph(true);
    let mut plan = crate::session_build::build_with_heterogeneous_enabled(
        graph,
        weights(),
        accel_slot(0, vec!["Relu"]).provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let Some(execution) = plan.routing() else {
        panic!("Add should stay on Host while Relu runs on the other provider");
    };
    assert!(std::ptr::eq(plan.graph(), execution.graph()));
    assert!(plan.single().is_none());
    assert!(
        plan.native_regions()
            .any(|region| region.device_id().is_host_accessible())
    );
    assert!(
        plan.native_regions()
            .all(|region| region.graph().num_nodes() > 0)
    );
    assert_eq!(op_count(plan.graph(), "OuterFusedAddRelu"), 0);
    assert_eq!(op_count(plan.graph(), "Relu"), 1);
    assert_eq!(plan.pin_fixed_capacity_kv_capture_symbols(), 0);

    let mut binding = plan
        .native_regions()
        .find(|region| region.device_id().is_host_accessible())
        .unwrap()
        .allocate_device_binding_fixed_strides(
            String::new(),
            "y".into(),
            DataType::Float32,
            vec![1, 1, 1, 1],
            vec![1, 1, 1, 1],
        )
        .unwrap();
    let unchanged = 1f32.to_le_bytes();
    binding.write_bytes(0, &unchanged).unwrap();
    let positions = 0_i64.to_le_bytes();
    let inputs = [
        (
            "past",
            crate::HostTensorRef::new(DataType::Float32, &[1, 1, 2, 1], &[0; 8]).unwrap(),
        ),
        (
            "positions",
            crate::HostTensorRef::new(DataType::Int64, &[1, 1], &positions).unwrap(),
        ),
    ];
    let error = plan
        .run_with_caller_sized_kv_tails(
            &inputs,
            std::slice::from_mut(&mut binding),
            &[("past", "y")],
            "positions",
            false,
            None,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("terminal output 'y' from 'past' has no caller-sized compact declaration"),
        "{error}"
    );
    assert_eq!(binding.read_bytes_range(0, 4).unwrap(), unchanged);
}

#[test]
fn overloaded_model_function_legalizes_by_exact_identity() {
    let mut graph = kept_fused_add_relu_graph(false);
    let mut selected = graph.model_functions.values().next().unwrap().clone();
    graph.model_functions.clear();

    let mut other = selected.clone();
    other.declaration.overload = "other".to_string();
    let other_nodes: Vec<_> = other.body.nodes().keys().collect();
    for node_id in other_nodes {
        let mut node = other.body.node_mut(node_id);
        if node.op_type == "Relu" {
            node.set_op_type("Abs".to_string());
        }
    }
    selected.declaration.overload = "selected".to_string();
    let graph_nodes: Vec<_> = graph.nodes().keys().collect();
    for node_id in graph_nodes {
        let mut node = graph.node_mut(node_id);
        if node.op_type == "FusedAddRelu" {
            node.set_overload("selected".to_string());
        }
    }
    graph.model_functions.insert(other.key(), other);
    graph.model_functions.insert(selected.key(), selected);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();
    let legalized = plan.legalized_graph.as_ref().unwrap();
    assert_eq!(op_count(legalized, "Relu"), 1);
    assert_eq!(op_count(legalized, "Abs"), 0);
}

#[test]
fn claimed_function_stays_kept_when_assigned_provider_supports_it() {
    let graph = kept_fused_add_relu_graph(false);
    let providers = vec![claim_only_slot(0, vec!["FusedAddRelu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert!(
        plan.legalized_graph.is_none(),
        "single-provider-supported fused function should not be decomposed"
    );
    assert_eq!(plan.partitions.len(), 1);
    let fused_node = plan.partitions[0].nodes[0];
    assert_eq!(graph.node(fused_node).op_type, "FusedAddRelu");
    assert_eq!(plan.partitions[0].ep, EpId(0));
}

#[test]
fn fully_accelerator_single_partition() {
    // Accelerator supports every op; one partition on the Mlx device. Only the
    // graph input must be staged host->Mlx.
    let graph = build_chain(&["Relu", "Abs", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Abs", "Neg"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(plan.partitions[0].ep, EpId(0));
    assert_eq!(plan.partitions[0].device, DeviceId::new(DeviceType::Mlx, 0));
    // Graph-input staging belongs to the partition executor, not the
    // cross-provider transfer plan.
    assert!(plan.transfers.is_empty());

    let x = Tensor::from_f32(&[4], &[-1.0, 2.0, -3.0, 4.0]).unwrap();
    let out = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&out, &reference(&graph, &[("x", &x)]));
}

#[test]
fn mixed_multiple_partition_boundaries() {
    // Relu(accel) -> Abs(cpu) -> Sqrt(accel) -> Neg(cpu): four partitions and
    // three device crossings, plus the host->accel input transfer.
    let graph = build_chain(&["Relu", "Abs", "Sqrt", "Neg"]);
    let providers = vec![accel_slot(0, vec!["Relu", "Sqrt"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    assert_eq!(plan.partitions.len(), 4, "each op is its own partition");
    let eps: Vec<_> = plan.partitions.iter().map(|p| p.ep).collect();
    assert_eq!(eps, vec![EpId(0), EpId(1), EpId(0), EpId(1)]);

    let x = Tensor::from_f32(&[4], &[1.0, 4.0, 9.0, 16.0]).unwrap();
    let hetero = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let reference = reference(&graph, &[("x", &x)]);
    assert_byte_identical(&hetero, &reference);

    // --- Mutation probe 1: misplace execution order (drop the topological
    // guarantee). Running a consumer partition before its producer leaves a
    // boundary input unmaterialized, so execution must fail. ---------------
    let mut misordered = plan.clone();
    misordered.partitions.reverse();
    let broken = execute(
        &misordered,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    );
    assert!(
        broken.is_err(),
        "reversing partition order must break execution (topological order is load-bearing)"
    );

    // --- Mutation probe 2: drop a boundary transfer by clearing a producer
    // partition's outputs, so the downstream partition never receives it. ---
    let mut dropped = plan.clone();
    dropped.partitions[0].outputs.clear();
    let broken2 = execute(
        &dropped,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    );
    assert!(
        broken2.is_err(),
        "dropping a boundary transfer must break execution"
    );

    // --- Restore: the unmutated plan is byte-identical again. --------------
    let restored = execute(
        &plan,
        &graph,
        &weights(),
        &providers,
        &[("x", &x)],
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_byte_identical(&restored, &reference);

    // --- Oracle self-check: a single flipped bit is detected. --------------
    let mut corrupted = reference.clone();
    let mut bytes = corrupted[0].as_bytes().to_vec();
    bytes[0] ^= 0x01;
    corrupted[0] = Tensor::from_raw(DataType::Float32, vec![4], &bytes).unwrap();
    assert_ne!(
        hetero[0].as_bytes(),
        corrupted[0].as_bytes(),
        "oracle must detect a one-bit difference"
    );
}

#[test]
fn standalone_transfer_admission_agrees_across_placement_modes() {
    let graph = build_chain(&["Neg", "Relu", "Neg"]);
    let order = graph.topological_order().unwrap();
    let limits = OnnxLoadLimits::default();
    let slot = |id, op, device| {
        let mut provider = AcceleratorEp::new(vec![op]);
        provider.device = device;
        ProviderPlacement {
            ep: EpId(id),
            provider: Arc::new(provider),
        }
    };
    let private = DeviceId::new(DeviceType::Custom(24), 0);
    let shared = DeviceId::new(DeviceType::Mlx, 0);
    for (from, to, supported) in [
        (private, DeviceId::new(DeviceType::Custom(25), 0), false),
        (private, private, false),
        (private, shared, false),
        (shared, private, false),
        (private, DeviceId::cpu(), true),
        (shared, DeviceId::new(DeviceType::Mlx, 1), true),
    ] {
        let slots = [slot(0, "Neg", from), slot(1, "Relu", to)];
        let assigned = plan_assigned(Cow::Borrowed(&graph), false, &slots, |node| {
            Some(EpId(u32::from(node == order[1])))
        });
        let classified = classify_placement(&graph, &slots, &limits).map(|decision| {
            let PlacementDecision::Heterogeneous(plan) = decision else {
                panic!("a split must retain both providers");
            };
            *plan
        });
        for result in [plan(&graph, &slots, &limits), classified, assigned] {
            if supported {
                assert_eq!(result.unwrap().transfers.len(), 2);
            } else {
                assert!(
                    matches!(result,
                        Err(SessionError::HeterogeneousExecutionUnsupported { placement_summary })
                            if placement_summary.contains("unsupported standalone transfer")
                                && placement_summary.contains("EpId(0)")
                                && placement_summary.contains("EpId(1)")
                    ),
                    "{from:?} to {to:?} requires an explicit copy contract"
                );
            }
        }
    }
}

#[test]
fn fan_out_boundary_transfer_is_deduplicated() {
    // Relu(accel) produces `y`; `y` fans out to Abs(cpu) and Neg(cpu), which are
    // two separate CPU partitions on the same device. The Mlx->CPU transfer of
    // `y` must be materialized exactly once, not once per consumer.
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
    let a = graph.create_named_value("a", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Abs", vec![Some(y)], vec![a]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(y)], vec![b]));
    graph.add_output(a);
    graph.add_output(b);

    let providers = vec![accel_slot(0, vec!["Relu"]), cpu_slot(1)];
    let plan = plan(&graph, &providers, &OnnxLoadLimits::default()).unwrap();

    // Three partitions: {Relu}@Mlx, {Abs}@cpu, {Neg}@cpu.
    assert_eq!(plan.partitions.len(), 3);
    let cpu_dev = DeviceId::cpu();
    let mlx = DeviceId::new(DeviceType::Mlx, 0);
    // Exactly one transfer of `y` onto the CPU device (fan-out dedup), plus one
    // host->Mlx transfer of `x`.
    let y_to_cpu: Vec<_> = plan
        .transfers
        .iter()
        .filter(|t| t.value == y && t.to == cpu_dev)
        .collect();
    assert_eq!(
        y_to_cpu.len(),
        1,
        "fan-out value must be transferred to CPU exactly once"
    );
    assert_eq!(y_to_cpu[0].from, mlx);
    assert_eq!(plan.transfers.iter().filter(|t| t.value == x).count(), 0);

    let mut missing_transfer = plan.clone();
    missing_transfer.transfers.clear();
    let mut missing_owner = plan.clone();
    missing_owner
        .node_placement
        .remove(&graph.value(y).producer().unwrap());
    let mut wrong_source = plan.clone();
    wrong_source.transfers[0].from = DeviceId::cuda(0);
    let mut wrong_destination = plan.clone();
    wrong_destination.transfers[0].to = DeviceId::cuda(0);
    let mut duplicate = plan.clone();
    duplicate.transfers.push(plan.transfers[0]);
    let mut wrong_provider = plan.clone();
    // Keep the copy itself legal so only the provider check can reject it.
    let other_cpu = DeviceId::new(DeviceType::Cpu, 1);
    for part in &mut wrong_provider.partitions {
        if part.ep == plan.transfers[0].to_ep {
            part.device = other_cpu;
        }
    }
    wrong_provider.transfers[0].to = other_cpu;
    for (invalid, problem) in [
        (wrong_source, "does not match the selected device"),
        (wrong_destination, "does not match the selected device"),
        (duplicate, "duplicate transfer"),
        (wrong_provider, "no longer uses its selected device"),
        (missing_transfer, "missing planned transfer"),
        (missing_owner, "has no selected provider"),
    ] {
        let error = SessionPlan::build(
            invalid,
            &graph,
            &weights(),
            &providers,
            &providers[0].provider,
            None,
            &OnnxLoadLimits::default(),
        )
        .err()
        .expect("invalid boundary rejected at preparation");
        assert!(error.to_string().contains(problem), "{error}");
    }
    let mut executor = SessionPlan::build(
        plan,
        &graph,
        &weights(),
        &providers,
        &providers[0].provider,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    let slots = &executor.routing().unwrap().program.slots;
    assert_eq!(
        executor.routing().unwrap().program.steps[1].release_after,
        [RegionRelease::Resident(
            y,
            EpId(0),
            slots.get(y, EpId(0)).unwrap()
        )]
    );
    assert_eq!(
        executor.routing().unwrap().program.steps[2].release_after,
        [RegionRelease::Resident(
            y,
            EpId(1),
            slots.get(y, EpId(1)).unwrap()
        )]
    );
    for data in [[-1., 2., -3., 4.], [7., -5., 3., 0.]] {
        let x_val = Tensor::from_f32(&[4], &data).unwrap();
        let out = executor.run(&[("x", &x_val)]).unwrap();
        assert_byte_identical(&out, &reference(&graph, &[("x", &x_val)]));
        assert_eq!(executor.routing().unwrap().last_transfer_count(), 1);
        for owner in [EpId(0), EpId(1)] {
            assert_eq!(executor.routing().unwrap().last_release_count(y, owner), 1);
        }
    }
}

#[test]
fn device_ports_forward_only_same_owner_outputs_in_the_submitted_prefix() {
    let mut graph = Graph::new();
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let a = graph.create_named_value("a", DataType::Float32, static_shape([2]));
    let b = graph.create_named_value("b", DataType::Float32, static_shape([3]));
    let c = graph.create_named_value("c", DataType::Float32, static_shape([2]));
    let ep = EpId(1);
    let mut produced = HashMap::new();
    let first = DevicePorts::plan(5, ep, &[x], &[a, b], &mut produced);
    let next = DevicePorts::plan(6, ep, &[b], &[c], &mut produced);
    let last = DevicePorts::plan(7, ep, &[a, c], &[], &mut produced);
    let other = DevicePorts::plan(8, EpId(2), &[a], &[], &mut produced);
    assert_eq!(first.forwarded(0, 5), None);
    assert_eq!(next.forwarded(0, 5), Some((0, 1)));
    assert_eq!(last.forwarded(0, 5), Some((0, 0)));
    assert_eq!(last.forwarded(1, 5), Some((1, 0)));
    // A shorter submission must bind earlier results as residents.
    assert_eq!(last.forwarded(0, 6), None);
    assert_eq!(last.forwarded(1, 6), Some((0, 0)));
    assert_eq!(last.forwarded(1, 7), None);
    assert_eq!(other.forwarded(0, 5), None);
}

#[test]
fn ordered_dispatch_requires_ready_inputs_and_no_early_device_release() {
    let device = EpId(1);
    let mut input = RegionInput {
        slot: RegionSlot(0),
        name: "x".into(),
        owner: device,
        value: ValueId(0),
        source: InputSource::Resident,
    };
    let check = |input: &RegionInput, releases: &[RegionRelease]| {
        can_share_fence(device, releases, std::slice::from_ref(input))
    };
    assert!(check(&input, &[]));
    assert!(check(
        &input,
        &[RegionRelease::Resident(ValueId(1), EpId(0), RegionSlot(0))]
    ));
    assert!(!check(
        &input,
        &[RegionRelease::DevicePort(ValueId(1), device, RegionSlot(1))]
    ));
    let private = RegionRelease::DevicePort(ValueId(1), device, RegionSlot(1));
    input.source = InputSource::External;
    assert!(check(&input, &[]));
    assert!(!check(&input, &[private]));
    input.source = InputSource::Resident;
    input.owner = EpId(0);
    assert!(!check(&input, &[]));
}
