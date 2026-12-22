use std::sync::Arc;

use nxrt_ep_api::abi::{HostPluginPlacement, NativePluginSpec};
use nxrt_ep_api::{EpId, SourceRegionClaim};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use nxrt_session::hetero::{
    ProviderPlacement, execute, plan_with_host_region_discovery, plan_with_selected_host_regions,
};
use nxrt_session::{OnnxLoadLimits, PluginExecutionProvider, Tensor};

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
fn selected_host_offer_compiles_once_and_executes_with_a_cpu_region()
-> Result<(), Box<dyn std::error::Error>> {
    let path = nxrt_ort_testkit::find_plugin_cdylib(env!("CARGO_PKG_NAME"))
        .ok_or("could not locate the shared mock plugin; build nxrt-ep-shared-mock-plugin")?;
    // SAFETY: this test loads the matching workspace mock and its exact counter signature.
    let image = unsafe { libloading::Library::new(&path)? };
    let compiled =
        unsafe { image.get::<unsafe extern "C" fn() -> usize>(b"nxrt_ep_compiled_node_count\0")? };
    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
        Default::default(),
    )?);
    let spec = NativePluginSpec::host(
        path,
        Some("nxrt_mock_compile_only".into()),
        "nxrt_shared_mock_ep",
        "cpu",
        Default::default(),
        HostPluginPlacement::Exclusive,
    )?;
    let plugin = Arc::new(PluginExecutionProvider::new(spec, cpu.clone())?);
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
    let offers = SourceRegionClaim::query(plugin.as_ref(), &graph, &InlineInitializers)?;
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
            provider: cpu,
        },
    ];
    let limits = OnnxLoadLimits::default();
    let weights = Arc::new(Default::default());
    let a = Tensor::from_f32(&[2], &[1., 2.])?;
    let b = Tensor::from_f32(&[2], &[2., 3.])?;
    let inputs = [("a", &a), ("b", &b)];

    let mut missing_output = offer.clone();
    missing_output.output_values.clear();
    let Err(error) = plan_with_selected_host_regions(
        &graph,
        &providers,
        vec![(EpId(0), missing_output)],
        &limits,
    ) else {
        panic!("a selected Host region must expose its escaping output");
    };
    assert!(error.to_string().contains("missing from the output ports"));

    let mut reordered = offer.clone();
    reordered.input_values.reverse();
    let invalid =
        plan_with_selected_host_regions(&graph, &providers, vec![(EpId(0), reordered)], &limits)?;
    let Err(error) = execute(&invalid, &graph, &weights, &providers, &inputs, &limits) else {
        panic!("Compile must not silently change a selected input order");
    };
    assert!(
        error
            .to_string()
            .contains("did not reproduce the selected Host claim")
    );
    assert_eq!(unsafe { compiled() }, before);

    let plan =
        plan_with_selected_host_regions(&graph, &providers, vec![(EpId(0), offer)], &limits)?;
    assert_eq!(plan.node_placement[&cpu_node], EpId(1));
    assert_eq!(plan.node_placement[&unselected], EpId(1));
    assert_eq!(plan.transfers.len(), 1);
    assert_eq!(plan.transfers[0].value, product);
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
    assert_eq!(discovered.transfers.len(), 1);
    let outputs = execute(&discovered, &graph, &weights, &providers, &inputs, &limits)?;
    assert_eq!(unsafe { compiled() } - before, 5);
    assert_eq!(outputs[0].to_vec_f32(), [-10., -21.]);
    assert_eq!(outputs[1].to_vec_f32(), [3., 5.]);
    Ok(())
}
