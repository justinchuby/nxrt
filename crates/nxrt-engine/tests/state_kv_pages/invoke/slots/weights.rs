//! Only an ONNX file and its external weight. No workflow or package.
use super::*;
use nxrt_loader::proto::onnx::{NodeProto, StringStringEntryProto, TensorProto};
use prost::Message;
use std::fs;

pub(super) fn sum_graph() -> anyhow::Result<Graph> {
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let shape = vec![1.into(), 1.into(), 1.into(), 2.into()];
    let a = graph.input("current", DataType::Float32, shape.clone())?;
    let b = graph.input("delta", DataType::Float32, shape)?;
    let sum = graph.ops().add(&a, &b)?;
    graph.output("total", &sum)?;
    Ok(graph.finish()?)
}

// Drive both an ordinary tensor graph and an opaque graph from the same
// external initializer. Each use affects the history observed by the reader.
pub(super) fn with_bias(graph: Graph, input: &str) -> anyhow::Result<Vec<u8>> {
    let mut model = nxrt_loader::encoder::encode_model_proto(&nxrt_loader::Model::new(&graph))?;
    let g = model.graph.as_mut().unwrap();
    for port in g.node.iter_mut().flat_map(|n| &mut n.input) {
        if port == input {
            *port = "incremented".into();
        }
    }
    // State admission checks the original (pre-inference) tensor contract.
    let mut info = g
        .input
        .iter()
        .find(|port| port.name == input)
        .unwrap()
        .clone();
    info.name = "incremented".into();
    g.value_info.push(info);
    g.initializer.push(TensorProto {
        name: "offset".into(),
        dims: vec![2],
        data_type: 1,
        data_location: 1,
        external_data: vec![StringStringEntryProto {
            key: "location".into(),
            value: "bias.bin".into(),
        }],
        ..Default::default()
    });
    g.node.insert(
        0,
        NodeProto {
            op_type: "Add".into(),
            input: vec![input.into(), "offset".into()],
            output: vec!["incremented".into()],
            ..Default::default()
        },
    );
    Ok(model.encode_to_vec())
}

fn write(graph: Graph, port: &str) -> anyhow::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    fs::write(root.path().join("model.onnx"), with_bias(graph, port)?)?;
    fs::write(
        root.path().join("bias.bin"),
        [0.5f32, 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    Ok(root)
}

#[test]
fn bare_external_weights_work_without_state_setup() -> anyhow::Result<()> {
    let root = write(sum_graph()?, "delta")?;
    let (graph, weights) = nxrt_loader::load_model_ir_with_weights(
        root.path().join("model.onnx"),
        &Default::default(),
    )?;
    assert!(graph.model_metadata_props.is_empty());
    let mut session = InferenceSession::builder()
        .execution_providers(cpu()?)
        .model_graph(graph, weights)
        .build()?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let result = session.run(&[("current", &row), ("delta", &row)])?;
    assert_eq!(result[0].to_vec_f32(), [2.5, 5.]);
    Ok(())
}

#[test]
fn bare_external_weights_branch_before_or_after_explicit_binding() -> anyhow::Result<()> {
    let root = write(pair_graph()?, "x")?;
    let (graph, weights) = nxrt_loader::load_model_ir_with_weights(
        root.path().join("model.onnx"),
        &Default::default(),
    )?;
    assert!(graph.model_metadata_props.is_empty());
    let owner = KvOwner::dense(4.try_into()?);
    let owners = [("a", owner.clone()), ("b", owner)];
    let mut raw = InvocationSession::new(graph.clone(), weights.clone(), cpu()?, &owners)?;
    let mut managed = InvocationSession::new(graph, weights, cpu()?, &owners)?.bind_slots(&PAIR)?;
    let input = raw.empty("a")?;
    let first = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let prefix = raw.invoke(&[("x", &first)], &[("a", &input), ("b", &input)])?;
    assert_eq!(prefix.tensor("z")?.to_vec_f32(), [2.5, 5.]);
    let a = prefix.state("a_out")?;
    let b = prefix.state("b_out")?;
    let head = StateSlots::start(&[("first", a.clone()), ("second", b.clone())])?;
    let base = head.pin()?;
    let fork = base.fork();
    for (branch, x) in [(&head, 3f32), (&fork, 7.)] {
        let row = Tensor::from_f32(&[1, 1, 1, 2], &[x, 4.])?;
        let feeds = [("x", &row)];
        let explicit = raw.invoke(&feeds, &[("a", a), ("b", b)])?;
        let bound = managed.run(branch.reserve(&branch.version()?)?, &feeds)?;
        assert_eq!(
            explicit.tensor("z")?.to_vec_f32(),
            bound.outputs["z"].as_tensor().unwrap().to_vec_f32()
        );
        for (output, slot) in [("a_out", "first"), ("b_out", "second")] {
            let manual = explicit.state(output)?.export()?;
            let committed = bound.state.get().get(slot)?.export()?;
            for (left, right) in manual.into_iter().zip(committed) {
                assert_eq!(left.to_vec_f32(), [1.5, 3., x + 0.5, 5.]);
                assert_eq!(left.to_vec_f32(), right.to_vec_f32());
            }
        }
    }
    assert_eq!(
        base.get().get("first")?.export()?[0].to_vec_f32(),
        [1.5, 3.]
    );
    Ok(())
}

#[test]
fn mapped_bias_runs_before_append_and_survives_the_source_session() -> anyhow::Result<()> {
    let root = write(native::reload()?.0, "v")?;
    let (graph, weights) = nxrt_loader::load_model_ir_with_weights(
        root.path().join("model.onnx"),
        &Default::default(),
    )?;
    use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 8.try_into()?,
    };
    let admitted = NativeStateGraph::new(graph.clone(), &[input]).map_err(anyhow::Error::msg)?;
    let plan = admitted.plan().kv().unwrap();
    assert_eq!(plan.direct_appends().count(), 0);
    let (_, _, inputs) = plan.prefix_appends().next().expect("immutable row bias");
    assert!(
        inputs
            .feeds()
            .map(|f| (f.name, f.axis))
            .eq([("k", 2), ("v", 2)])
    );

    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?));
    let open = |providers| -> anyhow::Result<_> {
        Ok(InvocationSession::new(
            graph.clone(),
            weights.clone(),
            providers,
            &[("kv_tensor_0", owner.clone())],
        )?)
    };
    let mut rows = open(cpu()?)?;
    assert!(rows.row_provider().is_some());
    let mut tensor = open(ExecutionProviderOrder::new(Arc::new(
        CpuExecutionProvider::for_ort_plugin()?,
    )))?;
    assert!(tensor.row_provider().is_none());
    let empty = tensor.empty("kv_tensor_0")?;
    let next = step(&mut tensor, &empty, 1.)?.state("next")?.clone();
    drop(tensor);
    let before = counts.calls();
    let out = step(&mut rows, &next, 5.)?;
    assert!(!rows.has_tensor_projection());
    assert_eq!(counts.calls(), (before.0, before.1, before.2 + 1));
    assert_eq!(out.tensor("context")?.to_vec_f32(), [3.5, 7., 3.5, 7.]);
    let [k, v] = out.state("next")?.export()?;
    assert_eq!(k.to_vec_f32(), [1., 1., 5., 1.]);
    assert_eq!(v.to_vec_f32(), [1.5, 3., 5.5, 11.]);
    Ok(())
}
