//! Exercise real ingress lowering before comparing CPU output with recorded ORT results.
use super::{Case, InputData};
use nxrt_ir::{DataType, Graph, Node, static_shape};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};

pub(super) fn run(case: &Case, mut node: Node) -> Vec<Vec<f32>> {
    let name = case.name;
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    graph.set_opset_import("com.microsoft", 1);
    let mut slots = vec![None; case.inputs.iter().map(|i| i.slot + 1).max().unwrap()];
    let mut feeds = Vec::new();
    for input in &case.inputs {
        let key = format!("input_{}", input.slot);
        let t = match &input.data {
            InputData::F32(v) => Tensor::from_f32(&input.shape, v),
            InputData::I32(v) => {
                let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                Tensor::from_raw(DataType::Int32, input.shape.clone(), &bytes)
            }
        }
        .unwrap();
        let id = graph.create_named_value(
            key.as_str(),
            t.dtype,
            static_shape(input.shape.iter().copied()),
        );
        graph.add_input(id);
        slots[input.slot] = Some(id);
        feeds.push((key, t));
    }
    node.set_inputs(slots);
    node.set_outputs(
        case.outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let id = graph.create_named_value(
                    format!("output_{index}").as_str(),
                    DataType::Float32,
                    static_shape(output.shape.iter().copied()),
                );
                graph.add_output(id);
                Some(id)
            })
            .collect(),
    );
    graph.insert_node(node);
    let mut session = InferenceSession::builder()
        .model_graph(graph, std::sync::Arc::new(nxrt_loader::WeightStore::new()))
        .device(DevicePreference::Cpu)
        .build()
        .unwrap_or_else(|err| panic!("lower {name}: {err}"));
    assert!(
        session
            .graph()
            .nodes()
            .values()
            .all(|n| n.domain() != "com.microsoft")
    );
    let feeds: Vec<_> = feeds.iter().map(|(key, t)| (key.as_str(), t)).collect();
    let results = session
        .run(&feeds)
        .unwrap_or_else(|err| panic!("run {name}: {err}"));
    assert_eq!(results.len(), case.outputs.len(), "{name}");
    results
        .iter()
        .zip(&case.outputs)
        .map(|(t, expected)| {
            assert_eq!(t.shape, expected.shape, "{name}");
            t.try_as_slice_f32().unwrap().to_vec()
        })
        .collect()
}
