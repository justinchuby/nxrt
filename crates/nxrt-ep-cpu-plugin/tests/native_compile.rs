use nxrt_ep_api::abi::{NativePluginSpec, PluginPlacement};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use nxrt_session::{InferenceSession, PluginExecutionProvider, Tensor};
use std::path::PathBuf;
use std::sync::Arc;

mod cdylib_resolve;

#[test]
fn native_cpu_plugin_executes_a_region_and_a_singleton() -> Result<(), Box<dyn std::error::Error>> {
    let path = cdylib_resolve::find_cpu_plugin_cdylib_optional()
        .ok_or("could not locate the CPU plugin; build nxrt-ep-cpu-plugin")?;
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    for (ops, expected) in [(&["Abs"][..], [2., 3.]), (&["Abs", "Neg"][..], [-2., -3.])] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let mut input = graph.create_named_value("x", DataType::Float32, static_shape([2]));
        graph.add_input(input);
        for &op in ops {
            let output = graph.create_value(DataType::Float32, static_shape([2]));
            graph.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
            input = output;
        }
        graph.value_mut(input).set_name(Some("y".into()));
        graph.add_output(input);
        let spec = NativePluginSpec::host(
            path.clone(),
            None,
            "cpu_ep",
            "cpu",
            Default::default(),
            PluginPlacement::Exclusive,
        )?;
        let plugin = Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?);
        let mut session = InferenceSession::builder()
            .model_graph(graph, Default::default())
            .execution_provider(plugin)
            .build()?;
        // The source graph stays visible. Inspect the prepared assignment
        // to distinguish a compiled plugin region from CPU fallback.
        assert_eq!(session.graph().num_nodes(), ops.len());
        assert_plugin_region(&session, ops.len());
        let input = Tensor::from_f32(&[2], &[-2., 3.])?;
        assert_eq!(session.run(&[("x", &input)])?[0].to_vec_f32(), expected);
    }
    legacy_cpu_region_uses_the_lowered_kernels(path, cpu)
}

fn assert_plugin_region(session: &InferenceSession, nodes: usize) {
    let region = session
        .execution_region(0)
        .expect("expected a compiled Host region");
    assert_eq!(region.provider, "cpu_ep");
    assert_eq!(region.source_nodes, Some(nodes));
    assert!(session.execution_region(1).is_none());
}

fn legacy_cpu_region_uses_the_lowered_kernels(
    path: PathBuf,
    cpu: Arc<CpuExecutionProvider>,
) -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: this test uses the matching workspace plugin and counter signature.
    let image = unsafe { libloading::Library::new(&path)? };
    let compiled =
        unsafe { image.get::<unsafe extern "C" fn() -> usize>(b"nxrt_ep_compiled_node_count\0")? };
    let spec = NativePluginSpec::host(
        path,
        None,
        "cpu_ep",
        "cpu",
        Default::default(),
        PluginPlacement::Exclusive,
    )?;
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let mut softmax = Node::new(NodeId(0), "Softmax", vec![Some(x)], vec![y]);
    softmax.attributes.insert("axis".into(), Attribute::Int(1));
    graph.insert_node(softmax);
    let before = unsafe { compiled() };
    let mut session = InferenceSession::builder()
        .model_graph(graph, Default::default())
        .execution_provider(Arc::new(PluginExecutionProvider::new(spec, cpu)?))
        .build()?;
    assert_eq!(session.graph().opset_import(""), Some(11));
    assert_eq!(session.graph().num_nodes(), 1);
    assert_plugin_region(&session, 1);
    assert!(
        unsafe { compiled() } - before > 1,
        "expected private Softmax decomposition"
    );
    let input = Tensor::from_f32(&[1, 2, 2], &[0.; 4])?;
    let output = session.run(&[("x", &input)])?;
    assert_eq!(output[0].shape, [1, 2, 2]);
    assert_eq!(output[0].to_vec_f32(), [0.25; 4]);
    Ok(())
}
