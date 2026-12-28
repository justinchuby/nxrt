use std::sync::Arc;

use nxrt_ep_api::abi::{LegacyOrtEp, NativePluginSpec, PluginPlacement, is_plugin_fused_node};
use nxrt_ep_api::{EpConfig, EpId, SourceRegionClaim};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::graph_rewrite::{OptimizerError, PassContext};
use nxrt_ir::onnx::{FunctionProto, NodeProto, OperatorSetIdProto};
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, ModelFunction, Node, NodeId, TensorData, WeightRef,
    static_shape,
};
use nxrt_session::hetero::{
    HostRegionOffers, ProviderPlacement, execute, plan_with_host_region_discovery,
    plan_with_selected_host_regions,
};
use nxrt_session::{
    EpCandidate, ExecutionProviderOrder, InferenceSession, OnnxLoadLimits, PlacementControl,
    PluginExecutionProvider, RegionSelector, SessionError, Tensor,
};

struct InlineInitializers;

impl nxrt_ir::graph_rewrite::InitializerResolver for InlineInitializers {
    fn bytes<'a>(&'a self, weight: &'a WeightRef) -> Option<&'a [u8]> {
        match weight {
            WeightRef::Inline(tensor) => Some(&tensor.data),
            _ => None,
        }
    }
}

#[test]
#[allow(
    clippy::result_large_err,
    reason = "The session builder and placement predicate both return SessionError by value."
)]
fn host_offers_compile_only_when_placement_accepts_them() -> Result<(), Box<dyn std::error::Error>>
{
    let path = nxrt_ort_testkit::find_plugin_cdylib(env!("CARGO_PKG_NAME"))
        .ok_or("could not locate the shared mock plugin; build nxrt-ep-shared-mock-plugin")?;
    // SAFETY: this test loads the matching workspace mock and its exact counter signature.
    let image = unsafe { libloading::Library::new(&path)? };
    let compiled =
        unsafe { image.get::<unsafe extern "C" fn() -> usize>(b"nxrt_ep_compiled_node_count\0")? };
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let make_plugin =
        |placement| -> Result<Arc<PluginExecutionProvider>, Box<dyn std::error::Error>> {
            let spec = NativePluginSpec::host(
                path.clone(),
                Some("nxrt_mock_compile_only".into()),
                "nxrt_shared_mock_ep",
                "cpu",
                Default::default(),
                placement,
            )?;
            Ok(Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?))
        };
    let plugin = make_plugin(PluginPlacement::AllowCpuFallback)?;
    let exclusive = make_plugin(PluginPlacement::Exclusive)?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut value = |name| graph.create_named_value(name, DataType::Float32, static_shape([2]));
    let (a, b, weight, sum, product, neg, extra) = (
        value("a"),
        value("b"),
        value("weight"),
        value("sum"),
        value("product"),
        value("neg"),
        value("extra"),
    );
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(neg);
    graph.add_output(extra);
    graph.set_initializer(
        weight,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [4_f32, 5.].map(f32::to_le_bytes).concat(),
        ))),
    );
    let first = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(weight)],
        vec![sum],
    ));
    let second = graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(sum), Some(b)],
        vec![product],
    ));
    let cpu_node = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(product)], vec![neg]));
    let unselected = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![extra],
    ));
    let before = unsafe { compiled() };
    let offers = SourceRegionClaim::query(plugin.as_ref(), &graph, &InlineInitializers, None)?;
    assert_eq!(offers.len(), 2);
    let offer = offers
        .into_iter()
        .find(|offer| offer.node_ids == [first, second])
        .expect("plugin must offer the whole two-node region");
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: plugin,
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: cpu.clone(),
        },
    ];
    let exclusive_providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: exclusive.clone(),
        },
        providers[1].clone(),
    ];
    let limits = OnnxLoadLimits::default();
    let weights = Arc::new(Default::default());
    let runtime_inputs = [a, b];
    let a = Tensor::from_f32(&[2], &[1., 2.])?;
    let b = Tensor::from_f32(&[2], &[2., 3.])?;
    let inputs = [("a", &a), ("b", &b)];

    let claim = SourceRegionClaim::query(exclusive.as_ref(), &graph, &InlineInitializers, None)?
        .into_iter()
        .find(|offer| offer.node_ids == [first, second])
        .expect("exclusive plugin must still offer the two-node region during discovery");
    let Err(error) = plan_with_selected_host_regions(
        &graph,
        &exclusive_providers,
        vec![(EpId(0), claim)],
        &weights,
        None,
        &limits,
    ) else {
        panic!("exclusive Host offers cannot share a cover");
    };
    assert!(
        error
            .to_string()
            .contains("requires exclusive graph ownership"),
        "{error}"
    );
    assert_eq!(unsafe { compiled() }, before);

    let mut missing_output = offer.clone();
    missing_output.output_values.clear();
    let Err(error) = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(0), missing_output)],
        &weights,
        None,
        &limits,
    ) else {
        panic!("a selected Host region must expose its escaping output");
    };
    assert!(error.to_string().contains("missing from the output ports"));

    let mut reordered = offer.clone();
    reordered.input_values.reverse();
    let invalid = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(0), reordered)],
        &weights,
        None,
        &limits,
    )?;
    let Err(error) = execute(&invalid, &graph, &weights, &providers, &inputs, &limits) else {
        panic!("Compile must not silently change a selected input order");
    };
    assert!(
        error
            .to_string()
            .contains("did not reproduce the selected Host claim")
    );
    assert_eq!(unsafe { compiled() }, before);

    let plan = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(0), offer)],
        &weights,
        None,
        &limits,
    )?;
    assert_eq!(plan.node_placement[&cpu_node], EpId(1));
    assert_eq!(plan.node_placement[&unselected], EpId(1));
    assert!(plan.transfers.is_empty(), "CPU shares the plugin allocator");
    assert_eq!(unsafe { compiled() }, before);
    let mut changed_source = graph.clone();
    changed_source
        .value_mut(graph.inputs()[0])
        .set_name(Some("other_input".into()));
    let outputs = execute(
        &plan,
        &changed_source,
        &weights,
        &providers,
        &inputs,
        &limits,
    )?;
    assert_eq!(unsafe { compiled() } - before, 2);
    assert_eq!(outputs[0].to_vec_f32(), [-10., -21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);

    let discovered = plan_with_host_region_discovery(&graph, &providers, &weights, &limits)?;
    assert_eq!(
        unsafe { compiled() } - before,
        2,
        "discovery must not compile"
    );
    assert_eq!(discovered.node_placement[&unselected], EpId(0));
    assert_eq!(discovered.node_placement[&cpu_node], EpId(1));
    assert!(discovered.transfers.is_empty());
    let replacement = Arc::new(Default::default());
    let error = execute(
        &discovered,
        &graph,
        &replacement,
        &providers,
        &inputs,
        &limits,
    )
    .expect_err("discovery must bind the initializer store before invoking the plugin");
    assert!(
        error
            .to_string()
            .contains("initializer store from discovery")
    );
    assert_eq!(unsafe { compiled() } - before, 2);

    let outputs = execute(&discovered, &graph, &weights, &providers, &inputs, &limits)?;
    assert_eq!(unsafe { compiled() } - before, 5);
    assert_eq!(outputs[0].to_vec_f32(), [-10., -21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);

    let build_exclusive = |graph| {
        InferenceSession::from_graph_with_provider(
            graph,
            weights.clone(),
            std::path::Path::new("."),
            exclusive.clone(),
            None,
        )
    };
    for incomplete in [
        graph.clone(),
        graph.isolate_region(&[cpu_node], &[product], &[neg])?,
    ] {
        let Err(SessionError::Optimize(OptimizerError::ProviderDeclined { reason, .. })) =
            build_exclusive(incomplete)
        else {
            panic!("exclusive Host placement must decline the uncovered Neg");
        };
        assert!(reason.contains("did not claim node"));
        assert!(reason.contains("Neg"));
        assert_eq!(unsafe { compiled() } - before, 5);
    }

    let legacy = LegacyOrtEp::load(
        &path,
        &EpConfig {
            options: [(
                "legacy.registration_name".into(),
                "nxrt_mock_compile_only".into(),
            )]
            .into(),
        },
    )?;
    let order = ExecutionProviderOrder::new(Arc::new(legacy))
        .then(exclusive.clone())
        .then(providers[1].provider.clone());
    let mut fallback = InferenceSession::from_graph_with_providers(
        graph.clone(),
        weights.clone(),
        std::path::Path::new("."),
        order,
        None,
    )?;
    assert!(!fallback.graph().nodes().values().any(is_plugin_fused_node));
    let outputs = fallback.run(&inputs)?;
    assert_eq!(outputs[0].to_vec_f32(), [-10., -21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);
    assert_eq!(unsafe { compiled() } - before, 5);

    let mut complete = graph.isolate_region(
        &[first, second, unselected],
        &[runtime_inputs[0], runtime_inputs[1], weight],
        &[product, extra],
    )?;
    complete.set_inputs(runtime_inputs.to_vec());
    let comparison_graph = complete.clone();
    let mut invalid =
        plan_with_host_region_discovery(&complete, &exclusive_providers, &weights, &limits)?;
    let branch = complete.isolate_region(&[unselected], &runtime_inputs, &[extra])?;
    let extracted = nxrt_session::hetero::plan(&branch, &exclusive_providers[1..], &limits)?;
    *invalid
        .partitions
        .iter_mut()
        .find(|region| region.nodes == [unselected])
        .expect("independent plugin branch") = extracted
        .partitions
        .into_iter()
        .next()
        .expect("one extracted CPU branch");
    invalid.node_placement.insert(unselected, EpId(1));
    let Err(error) = execute(
        &invalid,
        &complete,
        &weights,
        &exclusive_providers,
        &inputs,
        &limits,
    ) else {
        panic!("mutating a Host plan must not bypass provider exclusivity");
    };
    assert!(
        error
            .to_string()
            .contains("requires exclusive graph ownership"),
        "{error}"
    );
    assert_eq!(unsafe { compiled() } - before, 5);

    let outputs = build_exclusive(complete.clone())?.run(&inputs)?;
    assert_eq!(unsafe { compiled() } - before, 8);
    assert_eq!(outputs[0].to_vec_f32(), [10., 21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);

    let mut body = Graph::new();
    body.set_opset_import("", 29);
    let x = body.create_named_value("x", DataType::Float32, static_shape([2]));
    let y = body.create_named_value("y", DataType::Float32, static_shape([2]));
    body.add_input(x);
    body.add_output(y);
    body.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
    let function = ModelFunction {
        declaration: FunctionProto {
            domain: "test.local".into(),
            name: "Double".into(),
            input: vec!["x".into()],
            output: vec!["y".into()],
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 29,
            }],
            node: vec![NodeProto {
                op_type: "Add".into(),
                input: vec!["x".into(), "x".into()],
                output: vec!["y".into()],
                ..Default::default()
            }],
            ..Default::default()
        },
        body,
    };
    complete.set_opset_import("test.local", 1);
    let doubled = complete.create_named_value("doubled", DataType::Float32, static_shape([2]));
    complete.add_output(doubled);
    let mut call = Node::new(
        NodeId(0),
        "Double",
        vec![Some(runtime_inputs[0])],
        vec![doubled],
    );
    call.set_domain("test.local");
    complete.insert_node(call);
    complete.model_functions.insert(function.key(), function);
    // Keep the call for the plugin to decline; normal ingress would inline it first.
    for pass in exclusive_providers[0].provider.custom_passes() {
        pass.run(&mut complete, &PassContext::new())?;
    }
    assert!(complete.nodes().values().all(is_plugin_fused_node));
    assert_eq!(
        unsafe { compiled() } - before,
        12,
        "only the complete cover after expanding Double should compile"
    );

    let spec = NativePluginSpec::host(
        path.clone(),
        Some("nxrt_mock_compile_only".into()),
        "nxrt_shared_mock_ep",
        "cpu",
        Default::default(),
        PluginPlacement::AllowCpuFallback,
    )?;
    let plugin = Arc::new(PluginExecutionProvider::new(
        spec,
        providers[1].provider.clone(),
    )?);
    let mut automatic = InferenceSession::from_graph_with_provider(
        graph.clone(),
        weights.clone(),
        std::path::Path::new("."),
        plugin.clone(),
        None,
    )?;
    if std::env::var("NXRT_HETERO").as_deref() == Ok("0") {
        assert!(automatic.heterogeneous_placement_report().is_none());
    } else {
        let report = automatic
            .heterogeneous_placement_report()
            .expect("default Host mixed plan");
        assert!(report.contains("0 cross-provider transfer(s)"));
        assert!(report.contains("borrowing shared Host boundaries"));
        assert!(report.ends_with("ops forced onto a fallback provider: ai.onnx::Neg"));
    }
    assert_eq!(unsafe { compiled() } - before, 15);
    let outputs = automatic.run(&inputs)?;
    assert_eq!(outputs[0].to_vec_f32(), [-10., -21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);

    let distinct_fallback = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let mut selected = InferenceSession::from_graph_with_provider(
        graph,
        weights,
        std::path::Path::new("."),
        plugin,
        Some(distinct_fallback),
    )?;
    assert!(selected.heterogeneous_placement_report().is_none());
    assert_eq!(unsafe { compiled() } - before, 18);
    let outputs = selected.run(&inputs)?;
    assert_eq!(outputs[0].to_vec_f32(), [-10., -21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);

    let fixture = FileModel::new()?;
    let spec = NativePluginSpec::host(
        path,
        Some("nxrt_mock_compile_only".into()),
        "nxrt_shared_mock_ep",
        "cpu",
        Default::default(),
        PluginPlacement::AllowCpuFallback,
    )?;
    let provider = Arc::new(PluginExecutionProvider::new(
        spec,
        providers[1].provider.clone(),
    )?);
    let mut loaded = InferenceSession::builder()
        .model(fixture.0.join("model.onnx"))
        .execution_provider(provider.clone())
        .build()?;
    if std::env::var("NXRT_HETERO").as_deref() == Ok("0") {
        assert!(loaded.heterogeneous_placement_report().is_none());
    } else {
        let report = loaded
            .heterogeneous_placement_report()
            .expect("file-backed Host mixed plan");
        assert!(report.contains("0 cross-provider transfer(s)"));
        assert!(report.contains("borrowing shared Host boundaries"));
        assert!(report.ends_with("ops forced onto a fallback provider: ai.onnx::Neg"));
    }
    assert_eq!(unsafe { compiled() } - before, 20);
    let a = Tensor::from_f32(&[129], &[1.; 129])?;
    let b = Tensor::from_f32(&[129], &[2.; 129])?;
    let outputs = loaded.run(&[("a", &a), ("b", &b)])?;
    assert_eq!(outputs[0].to_vec_f32(), [-10.; 129]);
    assert_eq!(outputs[1].to_vec_f32(), [5.; 129]);
    drop(loaded);
    fixture.remove()?;

    let weights = Arc::new(Default::default());
    let plugin = &exclusive_providers[0];
    let selected_ep = EpId(17);
    let offers = HostRegionOffers::query(
        &comparison_graph,
        Arc::clone(&weights),
        None,
        vec![EpCandidate::from_provider(
            selected_ep,
            plugin.provider.clone(),
        )],
        &limits,
    )?;
    assert!(
        offers
            .offers()
            .iter()
            .all(|offer| offer.claim().lowered_work.is_none())
    );
    let cover = offers.search(
        Default::default(),
        nxrt_session::PlacementControl::new().require_exclusive(selected_ep),
        |_| Ok(true),
    )?;
    assert_eq!(unsafe { compiled() } - before, 20);
    drop(offers);
    drop(weights);
    drop(comparison_graph);
    let mut session = cover.into_session()?;
    assert_eq!(unsafe { compiled() } - before, 23);
    assert_eq!(
        session
            .outputs()
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        ["product", "extra"],
    );
    let outputs = session.run(&inputs)?;
    assert_eq!(unsafe { compiled() } - before, 23);
    assert_eq!(outputs[0].to_vec_f32(), [10., 21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);
    let a = Tensor::from_f32(&[2], &[3., -2.])?;
    let b = Tensor::from_f32(&[2], &[2., 3.])?;
    let outputs = session.run(&[("a", &a), ("b", &b)])?;
    assert_eq!(outputs[0].to_vec_f32(), [14., 9.]);
    assert_eq!(outputs[1].to_vec_f32(), [5., 1.]);
    assert_eq!(unsafe { compiled() } - before, 23);

    check_host_cover_storage_context(provider.clone(), &providers[1])?;

    let mut automatic = InferenceSession::from_graph_with_provider(
        private_nonzero_graph(),
        Arc::new(Default::default()),
        std::path::Path::new("."),
        provider,
        None,
    )?;
    if std::env::var("NXRT_HETERO").as_deref() != Ok("0") {
        let report = automatic
            .heterogeneous_placement_report()
            .expect("a private CPU intermediate must not prevent a compiled Host split");
        assert!(report.contains("0 cross-provider transfer(s)"));
        assert!(report.contains("ai.onnx::NonZero"));
    }
    let x = Tensor::from_f32(&[4], &[1., 0., 0., 1.])?;
    assert_eq!(automatic.run(&[("x", &x)])?[0].to_vec_f32(), [2., 4.]);
    let x = Tensor::from_f32(&[4], &[1., 1., 0., 1.])?;
    assert_eq!(automatic.run(&[("x", &x)])?[0].to_vec_f32(), [2., 6.]);
    Ok(())
}

fn check_host_cover_storage_context(
    plugin: Arc<PluginExecutionProvider>,
    exact_host: &ProviderPlacement,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let [x, sum, negated, y] = ["x", "sum", "negated", "y"]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([2])));
    graph.add_input(x);
    graph.add_output(y);
    let add = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(x)],
        vec![sum],
    ));
    let neg = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(sum)], vec![negated]));
    let mul = graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(negated), Some(x)],
        vec![y],
    ));
    let plugin_ep = EpId(0);
    let host_ep = exact_host.ep;
    let control = PlacementControl::new()
        .pin_region(RegionSelector::Nodes([add, mul].into()), plugin_ep)
        .pin_region(RegionSelector::Nodes([neg].into()), host_ep);
    let independent_host = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    for (cpu, expected_copies) in [
        (exact_host.provider.clone(), Vec::new()),
        (
            independent_host,
            vec![(sum, plugin_ep, host_ep), (negated, host_ep, plugin_ep)],
        ),
    ] {
        assert_eq!(cpu.device_id(), exact_host.provider.device_id());
        let offers = HostRegionOffers::query_with_control(
            &graph,
            Arc::new(Default::default()),
            None,
            vec![
                EpCandidate::from_provider(plugin_ep, plugin.clone()),
                EpCandidate::from_provider(host_ep, cpu),
            ],
            &OnnxLoadLimits::default(),
            control.clone(),
        )?;
        #[allow(
            clippy::result_large_err,
            reason = "Host cover admission callbacks use the session's error type"
        )]
        let cover = offers.search(Default::default(), control.clone(), |_| Ok(true))?;
        let plan = cover.plan();
        assert_eq!(plan.partitions.len(), 3);
        assert_eq!(plan.node_placement[&add], plugin_ep);
        assert_eq!(plan.node_placement[&neg], host_ep);
        assert_eq!(plan.node_placement[&mul], plugin_ep);
        assert_eq!(
            plan.transfers
                .iter()
                .map(|edge| (edge.value, edge.from_ep, edge.to_ep))
                .collect::<Vec<_>>(),
            expected_copies
        );
        let mut session = cover.into_session()?;
        for (x, y) in [([1., -2.], [-2., -8.]), ([3., 0.], [-18., 0.])] {
            let x = Tensor::from_f32(&[2], &x)?;
            assert_eq!(session.run(&[("x", &x)])?[0].to_vec_f32(), y);
        }
    }
    Ok(())
}

fn private_nonzero_graph() -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let count = graph.intern_symbol("nonzeros");
    let x = graph.create_named_value("x", DataType::Float32, static_shape([4]));
    let coordinates = graph.create_named_value(
        "coordinates",
        DataType::Int64,
        vec![Dim::Static(1), Dim::Symbolic(count)],
    );
    let dimensions = graph.create_named_value("dimensions", DataType::Int64, static_shape([2]));
    let cast = graph.create_named_value("cast", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2]));
    graph.add_input(x);
    graph.add_output(y);
    for (op, input, output) in [
        ("NonZero", x, coordinates),
        ("Shape", coordinates, dimensions),
    ] {
        graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
    }
    let mut node = Node::new(NodeId(0), "Cast", vec![Some(dimensions)], vec![cast]);
    node.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float32.to_onnx())),
    );
    graph.insert_node(node);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(cast), Some(cast)],
        vec![y],
    ));
    graph
}

struct FileModel(std::path::PathBuf);

impl FileModel {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let path = std::env::temp_dir().join(format!("nxrt-host-region-{}", std::process::id()));
        std::fs::create_dir(&path)?;
        let fixture = Self(path);
        let model = onnx_std::textproto::to_binary(
            r#"
            ir_version: 10 opset_import { version: 29 }
            graph {
              name: "host-region-with-sidecar"
              initializer {
                name: "weight" data_type: 1 dims: 129 data_location: EXTERNAL
                external_data { key: "location" value: "weights.bin" }
                external_data { key: "offset" value: "0" }
                external_data { key: "length" value: "516" }
              }
              input { name: "a" type { tensor_type { elem_type: 1 shape { dim { dim_value: 129 } } } } }
              input { name: "b" type { tensor_type { elem_type: 1 shape { dim { dim_value: 129 } } } } }
              output { name: "product" type { tensor_type { elem_type: 1 shape { dim { dim_value: 129 } } } } }
              output { name: "sum" type { tensor_type { elem_type: 1 shape { dim { dim_value: 129 } } } } }
              node { op_type: "Add" input: "a" input: "weight" output: "sum" }
              node { op_type: "Neg" input: "sum" output: "neg" }
              node { op_type: "Mul" input: "neg" input: "b" output: "product" }
            }
        "#,
        )?;
        std::fs::write(fixture.0.join("model.onnx"), model)?;
        std::fs::write(
            fixture.0.join("weights.bin"),
            [4_f32; 129].map(f32::to_le_bytes).concat(),
        )?;
        Ok(fixture)
    }

    fn remove(&self) -> std::io::Result<()> {
        std::fs::remove_file(self.0.join("weights.bin"))?;
        std::fs::remove_file(self.0.join("model.onnx"))?;
        std::fs::remove_dir(&self.0)
    }
}

impl Drop for FileModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0.join("weights.bin"));
        let _ = std::fs::remove_file(self.0.join("model.onnx"));
        let _ = std::fs::remove_dir(&self.0);
    }
}
