use super::*;

pub(super) fn cpu_slot(ep: u32) -> ProviderPlacement {
    let mut inner = CpuExecutionProvider::new().unwrap();
    inner.initialize(&EpConfig::default()).unwrap();
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(inner),
    }
}

pub(super) fn accel_slot(ep: u32, allowed: Vec<&'static str>) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::new(allowed)),
    }
}

pub(super) fn async_accel_slot(
    ep: u32,
    allowed: Vec<&'static str>,
    waits: Arc<AtomicUsize>,
) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AsyncAcceleratorEp::new(allowed, waits)),
    }
}

pub(super) fn claim_only_slot(ep: u32, allowed: Vec<&'static str>) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::claim_only(allowed)),
    }
}

pub(super) fn device_sized_slot(ep: u32) -> ProviderPlacement {
    ProviderPlacement {
        ep: EpId(ep),
        provider: Arc::new(AcceleratorEp::device_sized(vec!["RuntimeSized"])),
    }
}

pub(super) fn weights() -> Arc<WeightStore> {
    Arc::new(WeightStore::new())
}

/// Build a unary op chain `x -> op0 -> op1 -> ... -> out`.
pub(super) fn build_chain(ops: &[&str]) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let mut current = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(current);
    for (i, op) in ops.iter().enumerate() {
        let out = graph.create_named_value(format!("t{i}"), DataType::Float32, static_shape([4]));
        graph.insert_node(Node::new(NodeId(0), *op, vec![Some(current)], vec![out]));
        current = out;
    }
    graph.add_output(current);
    graph
}

pub(super) fn unique_chain_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let relu = graph.create_named_value("relu", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![relu]));
    let unique = graph.create_named_value("unique", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unique",
        vec![Some(relu)],
        vec![unique],
    ));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(unique)],
        vec![output],
    ));
    graph.add_output(output);
    graph
}

/// Reference execution: the whole graph on a single CPU EP.
pub(super) fn reference(graph: &Graph, inputs: &[(&str, &Tensor)]) -> Vec<Tensor> {
    let ep = cpu_slot(0).provider;
    let mut exec = crate::session_build::build(
        graph.clone(),
        weights(),
        ep,
        None,
        None,
        &OnnxLoadLimits::default(),
    )
    .unwrap();
    exec.run(inputs).unwrap()
}

pub(super) fn assert_byte_identical(a: &[Tensor], b: &[Tensor]) {
    assert_eq!(a.len(), b.len(), "output arity differs");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.as_bytes(),
            y.as_bytes(),
            "output {i} is not byte-identical (f32 bits differ)"
        );
    }
}

pub(super) fn inline_f32(dims: &[usize], data: &[f32]) -> WeightRef {
    WeightRef::Inline(
        TensorData::from_raw(
            DataType::Float32,
            dims.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .into(),
    )
}

pub(super) fn inline_i64(dims: &[usize], data: &[i64]) -> WeightRef {
    WeightRef::Inline(
        TensorData::from_raw(
            DataType::Int64,
            dims.to_vec(),
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .into(),
    )
}

pub(super) fn add_relu_body(name: &str, inner_call: Option<&str>) -> ModelFunction {
    let mut body = Graph::new();
    body.set_opset_import(String::new(), 29);
    let x = body.create_named_value("X", DataType::Float32, static_shape([4]));
    let b = body.create_named_value("B", DataType::Float32, static_shape([4]));
    body.add_input(x);
    body.add_input(b);
    let y = body.create_named_value("Y", DataType::Float32, static_shape([4]));
    match inner_call {
        Some(inner) => {
            let mut call = Node::new(NodeId(0), inner, vec![Some(x), Some(b)], vec![y]);
            call.set_domain("custom.domain");
            body.insert_node(call);
        }
        None => {
            let sum = body.create_named_value("sum", DataType::Float32, static_shape([4]));
            body.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(x), Some(b)],
                vec![sum],
            ));
            body.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
        }
    }
    body.add_output(y);
    ModelFunction {
        declaration: onnx::FunctionProto {
            domain: "custom.domain".to_string(),
            name: name.to_string(),
            input: vec!["X".to_string(), "B".to_string()],
            output: vec!["Y".to_string()],
            opset_import: vec![onnx::OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            }],
            ..Default::default()
        },
        body,
    }
}

pub(super) fn kept_fused_add_relu_graph(nested: bool) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    graph.set_opset_import("custom.domain", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.set_initializer(b, inline_f32(&[4], &[1.0, -3.0, 10.0, -20.0]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    let op = if nested {
        "OuterFusedAddRelu"
    } else {
        "FusedAddRelu"
    };
    let mut fused = Node::new(NodeId(0), op, vec![Some(x), Some(b)], vec![y]);
    fused.set_domain("custom.domain");
    graph.insert_node(fused);
    graph.add_output(y);
    if nested {
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "OuterFusedAddRelu", ""),
            add_relu_body("OuterFusedAddRelu", Some("InnerFusedAddRelu")),
        );
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "InnerFusedAddRelu", ""),
            add_relu_body("InnerFusedAddRelu", None),
        );
    } else {
        graph.model_functions.insert(
            ModelFunctionKey::new("custom.domain", "FusedAddRelu", ""),
            add_relu_body("FusedAddRelu", None),
        );
    }
    graph
}

pub(super) fn primitive_add_relu_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    graph.add_input(x);
    let b = graph.create_named_value("b", DataType::Float32, static_shape([4]));
    graph.set_initializer(b, inline_f32(&[4], &[1.0, -3.0, 10.0, -20.0]));
    let sum = graph.create_named_value("sum", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(b)],
        vec![sum],
    ));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([4]));
    graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(sum)], vec![y]));
    graph.add_output(y);
    graph
}

pub(super) fn linked_compile_only_cpu(
    weights: &Arc<WeightStore>,
    limits: OnnxLoadLimits,
) -> Arc<CpuExecutionProvider> {
    Arc::new(
        CpuExecutionProvider::initialized_with_resources(Default::default())
            .unwrap()
            .with_host_region_compiler(Arc::new(nxrt_executor::NativeGraphCompiler::new(
                weights.clone(),
                limits,
            ))),
    )
}

pub(super) fn assert_host_owner(plan: &HeterogeneousPlan, ep: EpId) {
    assert!(plan.is_compiled_host_cover());
    assert!(!plan.partitions.is_empty());
    assert!(plan.partitions.iter().all(|part| part.ep == ep));
    assert!(plan.transfers.is_empty());
}

// Artifact tests need a provider-prepared program, not the session's public source graph.
pub(super) fn prepared_cpu_graph(
    mut source: Graph,
    cpu: &dyn ExecutionProvider,
    weights: &Arc<WeightStore>,
    resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
) -> Graph {
    cpu.optimize_graph(
        &mut source,
        &crate::PreparationOptions::Fixed.pass_context(weights),
        resources,
        Default::default(),
    )
    .unwrap();
    assert!(source.nodes().values().all(Node::has_runtime_artifact));
    source
}

pub(super) fn custom_inverse_negation_graph() -> (Graph, [NodeId; 2]) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import(nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN, 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let inverse = graph.create_named_value("inverse", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut inv = Node::new(NodeId(0), "linalg_inv", vec![Some(x)], vec![inverse]);
    inv.set_domain(nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN);
    let inv = graph.insert_node(inv);
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(inverse)], vec![y]));
    (graph, [inv, neg])
}

pub(super) fn fixed_private_if_graph() -> Graph {
    let mut graph = build_chain(&["Relu"]);
    graph.set_opset_import("", 11);
    let captured = graph.outputs()[0];
    graph.value_mut(captured).set_name(Some("captured".into()));
    let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
    graph.add_input(condition);
    graph.set_outputs(vec![output]);
    let owner = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![output],
    ));
    for (name, op) in [("then_branch", "Identity"), ("else_branch", "Neg")] {
        let mut body = Graph::new();
        let capture = body.create_named_value("captured", DataType::Float32, static_shape([4]));
        let result = body.create_named_value("result", DataType::Float32, static_shape([4]));
        let expanded = body.create_named_value("expanded", DataType::Float32, static_shape([4, 1]));
        let squeezed = body.create_named_value("squeezed", DataType::Float32, static_shape([4]));
        for (op, from, to) in [
            ("Unsqueeze", capture, expanded),
            ("Squeeze", expanded, squeezed),
        ] {
            let mut node = Node::new(NodeId(0), op, vec![Some(from)], vec![to]);
            node.attributes
                .insert("axes".into(), Attribute::Ints(vec![1]));
            body.insert_node(node);
        }
        body.insert_node(Node::new(NodeId(0), op, vec![Some(squeezed)], vec![result]));
        body.add_output(result);
        graph.set_subgraph(owner, name, body);
    }
    graph
}

pub(super) fn private_symbolic_host_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let count = graph.intern_symbol("count");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let coords = graph.create_named_value(
        "coords",
        DataType::Int64,
        vec![nxrt_ir::Dim::Static(1), nxrt_ir::Dim::Symbolic(count)],
    );
    let y = graph.create_named_value("y", DataType::Int64, static_shape([2]));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    graph.insert_node(Node::new(NodeId(0), "NonZero", vec![Some(x)], vec![coords]));
    graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(coords)], vec![y]));
    graph
}

pub(super) fn op_count(graph: &Graph, op: &str) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|(_, node)| node.op_type == op)
        .count()
}

pub(super) fn state_graph() -> (Graph, ValueId, ValueId) {
    let mut graph = build_chain(&["Relu"]);
    let activated = graph.outputs()[0];
    let past = graph.create_named_value("past", DataType::Float32, static_shape([4]));
    let present = graph.create_named_value("present", DataType::Float32, static_shape([4]));
    graph.add_input(past);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(activated), Some(past)],
        vec![present],
    ));
    (graph, present, activated)
}

pub(super) fn string_then_numeric_graph() -> Graph {
    let mut graph = build_chain(&["Neg"]);
    graph.set_opset_import(String::new(), 29);
    let input = graph.create_named_value("text", DataType::String, static_shape([4]));
    graph.add_input(input);
    let joined = graph.create_named_value("joined", DataType::String, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(0),
        "StringConcat",
        vec![Some(input), Some(input)],
        vec![joined],
    ));
    graph.add_output(joined);
    graph
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn deferred_device_graph() -> (Graph, NodeId) {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("fixture", 1);
    let [x, y] =
        ["x", "y"].map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
    graph.set_inputs(vec![x]);
    graph.set_outputs(vec![y]);
    let mut node = Node::new(NodeId(0), "Deferred", vec![Some(x)], vec![y]);
    node.set_domain("fixture");
    let writer = graph.insert_node(node);

    (graph, writer)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn deferred_device_host_relu_graph() -> (Graph, [NodeId; 2]) {
    let (mut graph, writer) = deferred_device_graph();
    let deferred = graph.outputs()[0];
    let y = graph.create_named_value("relu", DataType::Float32, static_shape([1]));
    let relu = graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(deferred)], vec![y]));
    graph.set_outputs(vec![y]);
    (graph, [writer, relu])
}

pub(super) fn private_symbolic_host_graph_with_negation() -> (Graph, [NodeId; 3]) {
    let mut graph = private_symbolic_host_graph();
    let input = graph.inputs()[0];
    graph.value_mut(input).set_shape(static_shape([1]));
    let [nonzero, shape] = graph.topological_order().unwrap().try_into().unwrap();
    let negated = graph.create_named_value("negated", DataType::Float32, static_shape([1]));
    let neg = graph.insert_node(Node::new(
        NodeId(0),
        "Neg",
        vec![Some(input)],
        vec![negated],
    ));
    graph.replace_input(nonzero, 0, Some(negated));
    (graph, [neg, nonzero, shape])
}
