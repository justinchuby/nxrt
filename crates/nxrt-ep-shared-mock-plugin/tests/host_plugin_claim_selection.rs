use nxrt_ep_api::EpId;
use nxrt_ep_api::abi::{NativePluginSpec, PluginPlacement, is_plugin_fused_node};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::sync::Arc;

#[test]
fn cost_declined_host_regions_do_not_compile() -> Result<(), Box<dyn std::error::Error>> {
    let library = nxrt_ort_testkit::find_plugin_cdylib(env!("CARGO_PKG_NAME"))
        .ok_or("could not locate the shared mock plugin; build nxrt-ep-shared-mock-plugin")?;
    // SAFETY: the matching workspace mock exports this exact counter signature.
    let image = unsafe { libloading::Library::new(&library)? };
    let compiled =
        unsafe { image.get::<unsafe extern "C" fn() -> usize>(b"nxrt_ep_compiled_node_count\0")? };
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let mut value = |name| graph.create_named_value(name, DataType::Float32, static_shape([2]));
    let (a, b, small, intermediate, large) = (
        value("a"),
        value("b"),
        value("small"),
        value("intermediate"),
        value("large"),
    );
    graph.add_input(a);
    graph.add_input(b);
    graph.add_output(small);
    graph.add_output(large);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(a), Some(b)],
        vec![small],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "Mul",
        vec![Some(a), Some(b)],
        vec![intermediate],
    ));
    graph.insert_node(Node::new(
        NodeId(2),
        "Mul",
        vec![Some(intermediate), Some(b)],
        vec![large],
    ));
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let build = |cutoff| -> Result<InferenceSession, Box<dyn std::error::Error>> {
        let spec = NativePluginSpec::host(
            library.clone(),
            Some("nxrt_mock_compile_only".into()),
            "nxrt_shared_mock_ep",
            "cpu",
            Default::default(),
            PluginPlacement::AllowCpuFallback,
        )?;
        let provider =
            PluginExecutionProvider::new(spec, cpu.clone())?.with_fusion_min_net_score(cutoff);
        Ok(InferenceSession::builder()
            .model_graph(graph.clone(), Default::default())
            .execution_provider(Arc::new(provider))
            .option("optimization", "none")
            .option("opset_conversion", "none")
            .build()?)
    };

    let before = unsafe { compiled() };
    let mut fallback = build(i64::MAX)?;
    assert_eq!(unsafe { compiled() }, before);
    assert!(fallback.heterogeneous_placement_report().is_none());
    assert!(!fallback.graph().nodes().values().any(is_plugin_fused_node));
    let a = Tensor::from_f32(&[2], &[2., 3.])?;
    let b = Tensor::from_f32(&[2], &[4., 5.])?;
    let inputs = [("a", &a), ("b", &b)];
    let outputs = fallback.run(&inputs)?;
    assert_eq!(outputs[0].to_vec_f32(), [6., 8.]);
    assert_eq!(outputs[1].to_vec_f32(), [32., 75.]);

    // The current Host cost model prices a single Add below this cutoff and
    // two connected Muls above it, including the per-region ABI overhead.
    let mut mixed = build(1_000)?;
    assert_eq!(unsafe { compiled() } - before, 2);
    if std::env::var("NXRT_HETERO").as_deref() == Ok("0") {
        assert!(mixed.heterogeneous_placement_report().is_none());
        assert_eq!(
            mixed
                .graph()
                .nodes()
                .values()
                .filter(|n| is_plugin_fused_node(n))
                .count(),
            1
        );
    } else {
        let report = mixed
            .heterogeneous_placement_report()
            .expect("static Host offers should use the default mixed-region runner");
        assert!(report.ends_with("ops forced onto a fallback provider: ai.onnx::Add"));
        assert!(!mixed.graph().nodes().values().any(is_plugin_fused_node));
    }
    let outputs = mixed.run(&inputs)?;
    assert_eq!(outputs[0].to_vec_f32(), [6., 8.]);
    assert_eq!(outputs[1].to_vec_f32(), [32., 75.]);

    let mut whole = build(0)?;
    let plan = whole
        .heterogeneous_plan()
        .expect("both accepted offers form one provider's compiled cover");
    assert_eq!(plan.partitions.len(), 2);
    assert_eq!(plan.node_placement.len(), graph.num_nodes());
    assert!(plan.node_placement.values().all(|&ep| ep == EpId(0)));
    assert!(plan.transfers.is_empty());
    assert!(!whole.graph().nodes().values().any(is_plugin_fused_node));
    assert_eq!(unsafe { compiled() } - before, 5);
    let outputs = whole.run(&inputs)?;
    assert_eq!(outputs[0].to_vec_f32(), [6., 8.]);
    assert_eq!(outputs[1].to_vec_f32(), [32., 75.]);
    Ok(())
}
