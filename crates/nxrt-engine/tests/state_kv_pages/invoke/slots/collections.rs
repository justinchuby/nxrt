//! A streaming classifier returns ordinary ONNX collections alongside a
//! recurrent sum. Only the sum participates in state publication.
use super::*;
use nxrt_ir::{
    Attribute, Node, NodeId,
    onnx::{TypeProto, type_proto},
};
use nxrt_mobius::state::{BundleField, BundleSpec};
use nxrt_session::{
    SessionOutput,
    map_sequence::{MapKeys, MapValuesRef},
    state::{BundleOwner, CollectionType, TensorLink},
};

fn sequence(element: TypeProto) -> TypeProto {
    TypeProto {
        value: Some(type_proto::Value::SequenceType(Box::new(
            type_proto::Sequence {
                elem_type: Some(Box::new(element)),
            },
        ))),
        ..Default::default()
    }
}

fn float_type() -> TypeProto {
    TypeProto {
        value: Some(type_proto::Value::TensorType(type_proto::Tensor {
            elem_type: DataType::Float32.to_onnx(),
            shape: None,
        })),
        ..Default::default()
    }
}

fn classifier(keys: DataType) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 12,
        max_inline_bytes: 64,
    });
    let state = g.bundle_input(
        "accumulator",
        BundleSpec {
            schema: "test.classification".into(),
            fields: vec![BundleField {
                name: "sum".into(),
                dtype: DataType::Float32,
                shape: vec![2.into()],
            }],
        },
    )?;
    let x = g.input("features", DataType::Float32, vec![2.into()])?;
    let mut op = g.ops();
    let old = state.read(&mut op)?;
    let sum = op.add(&old[0], &x)?;
    let next = state.replace(&mut op, &[("sum", &sum)])?;
    g.output("scores", &sum)?;
    g.bundle_output("next", &next)?;
    let mut graph = g.finish()?;
    graph.set_opset_import("ai.onnx.ml", 5);
    let scores = graph.outputs()[0];
    let next = graph.outputs()[1];
    let scalar = float_type();
    let map = TypeProto {
        value: Some(type_proto::Value::MapType(Box::new(type_proto::Map {
            key_type: keys.to_onnx(),
            value_type: Some(Box::new(scalar.clone())),
        }))),
        ..Default::default()
    };
    let mut output = |name: &str, ty| {
        let id = graph.create_named_value(name, DataType::Undefined, vec![]);
        graph.value_mut(id).set_declared_type(Some(ty));
        id
    };
    let maps = output("predictions", sequence(map));
    let vectors = output("vectors", sequence(scalar));
    let mut zip = Node::new(NodeId(0), "ZipMap", vec![Some(scores)], vec![maps]);
    zip.set_domain("ai.onnx.ml");
    zip.attributes.insert(
        "classlabels_strings".into(),
        Attribute::Strings(vec![b"z".to_vec(), b"a".to_vec()]),
    );
    graph.insert_node(zip);
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(scores)],
        vec![vectors],
    ));
    graph.set_outputs(vec![maps, next, scores, vectors]);
    Ok(graph)
}

fn open(keys: DataType, owner: &BundleOwner) -> anyhow::Result<InvocationSession> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&classifier(keys)?))?;
    let (g, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    Ok(InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("accumulator", owner.clone())],
    )?)
}

fn verify(
    maps: &SessionOutput,
    vectors: &SessionOutput,
    scores: &SessionOutput,
    expected: [f32; 2],
) -> anyhow::Result<()> {
    let maps = maps.as_map_sequence().unwrap();
    assert!(matches!(maps.keys(), MapKeys::String(keys) if keys == &["a", "z"]));
    assert_eq!(maps.values_at(0).unwrap(), [expected[1], expected[0]]);
    let map = maps.at(-1)?;
    assert!(matches!(map.values(), MapValuesRef::Float32(v) if v == [expected[1], expected[0]]));
    let scores = scores.as_tensor().unwrap();
    assert_eq!(scores.to_vec_f32(), expected);
    let seq = vectors.as_sequence().unwrap();
    assert_eq!(seq.length(), 1);
    assert_eq!(seq.at(0)?.as_bytes()?, scores.as_bytes());
    Ok(())
}

#[test]
fn chained_classifier_links_only_tensors_and_publishes_one_complete_cut() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let session = open(DataType::String, &owner)?;
    let seed = session.initial_fields(
        "accumulator",
        vec![("sum", Tensor::from_f32(&[2], &[1., 2.])?)],
    )?;
    let mut stage = session.bind_slots(&[binding("carry", "accumulator", Some("next"))])?;
    let head = StateSlots::start(&[("carry", seed)])?;
    let base = head.version()?;
    let features = Tensor::from_f32(&[2], &[3., 5.])?;
    let first = [("features", &features)];
    let link = |output| {
        [TensorLink {
            output,
            input: "features",
        }]
    };

    for output in ["predictions", "vectors"] {
        let pending = stage.stage(head.reserve(&base)?, &first)?;
        let err = pending.then(&mut stage, &link(output), &[]).err().unwrap();
        assert!(
            err.to_string().contains(output) && err.to_string().contains("features"),
            "{err}"
        );
        assert_eq!(head.version()?, base);
    }
    let first_pass = stage.stage(head.reserve(&base)?, &first)?;
    let pair = first_pass.then(&mut stage, &link("scores"), &[])?;
    // Retain the pair as one cut, advance, then recover the pair. Its
    // second call reads the first call's state and ordinary scores.
    let attempt = pair.retain(2.try_into()?);
    assert_eq!(attempt.steps().get(), 1);
    let selected = attempt
        .advance(&mut stage, &first)?
        .publish(1.try_into()?)?;
    assert_eq!(selected.state.version().epoch(), 1);
    assert_eq!(
        selected.state.get().get("carry")?.export_fields()?[0]
            .1
            .to_vec_f32(),
        [8., 14.]
    );
    let out = selected.outputs;
    verify(
        &out["predictions"],
        &out["vectors"],
        &out["scores"],
        [8., 14.],
    )
}

#[test]
fn collections_follow_the_selected_step_without_becoming_feedback() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let mut session = open(DataType::String, &owner)?;
    assert!(matches!(
        session.outputs()[0].kind,
        InvocationType::Collection(CollectionType::MapSequence {
            key: DataType::String
        })
    ));
    let seed = session.initial_fields(
        "accumulator",
        vec![("sum", Tensor::from_f32(&[2], &[1., 2.])?)],
    )?;
    let x = Tensor::from_f32(&[2], &[3., 5.])?;
    let feeds = [("features", &x)];
    let raw = session.invoke(&feeds, &[("accumulator", &seed)])?;
    assert!(raw.tensor("predictions").is_err());
    assert!(raw.state("predictions").is_err());
    let bindings = [binding("carry", "accumulator", Some("next"))];
    let mut step = session.bind_slots(&bindings)?;
    let head = StateSlots::start(&[("carry", seed)])?;
    let base = head.version()?;
    let ticket = head.reserve(&base)?;
    let cancel = ticket.cancellation();
    let trial = step.stage(ticket, &feeds)?;
    assert!(trial.inspect()?["predictions"].as_map_sequence().is_some());
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(trial.inspect().is_err());
    assert!(trial.publish().is_err());
    assert_eq!(head.version()?, base);
    let attempt = step
        .stage(head.reserve(&base)?, &feeds)?
        .retain(2.try_into()?)
        .advance(
            &mut step,
            StateInputs::ScopedHost(&[("features", x.borrow_host()?)]),
        )?;
    assert_eq!(
        attempt.inspect(2.try_into()?)?["predictions"]
            .as_map_sequence()
            .unwrap()
            .values_at(0)
            .unwrap(),
        [12., 7.]
    );
    let published = attempt.publish(1.try_into()?)?;
    drop(step);
    assert_eq!(
        published.state.get().get("carry")?.export_fields()?[0]
            .1
            .to_vec_f32(),
        [4., 7.]
    );
    let out = published.outputs;
    verify(
        &out["predictions"],
        &out["vectors"],
        &out["scores"],
        [4., 7.],
    )?;
    verify(
        raw.output("predictions")?,
        raw.output("vectors")?,
        raw.output("scores")?,
        [4., 7.],
    )
}

#[test]
fn mismatched_key_type_never_publishes_the_successor() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let s = open(DataType::Int64, &owner)?;
    let seed = s.initial_fields(
        "accumulator",
        vec![("sum", Tensor::from_f32(&[2], &[0., 0.])?)],
    )?;
    let head = StateSlots::start(&[("carry", seed)])?;
    let base = head.version()?;
    let mut step = s.bind_slots(&[binding("carry", "accumulator", Some("next"))])?;
    let x = Tensor::from_f32(&[2], &[3., 5.])?;
    let error = step
        .run(head.reserve(&base)?, &[("features", &x)])
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("predictions") && error.contains("Int64") && error.contains("String"),
        "{error}"
    );
    assert_eq!(head.version()?, base);
    Ok(())
}

#[test]
fn only_declared_standard_operators_can_accompany_the_state_graph() -> anyhow::Result<()> {
    use nxrt_ir::state::NativeStateGraph;
    let mut g = classifier(DataType::String)?;
    let reject = |g: Graph, expected: &str| {
        let message = NativeStateGraph::new(g, &[]).err().unwrap();
        assert!(message.contains(expected), "{message}");
    };
    g.set_opset_import("ai.onnx.ml", 6);
    reject(g.clone(), "opset 6");
    g.remove_opset_import("ai.onnx.ml");
    reject(g.clone(), "ZipMap");
    g.set_opset_import("ai.onnx.ml", 5);
    g.set_opset_import("vendor.invalid", 1);
    reject(g, "vendor.invalid");
    Ok(())
}

pub(super) fn collection_reader(owner: &KvOwner) -> anyhow::Result<InvocationSession> {
    let mut graph = reader_graph()?;
    let context = graph.outputs()[0];
    let seq = graph.create_named_value("trace", DataType::Undefined, vec![]);
    graph
        .value_mut(seq)
        .set_declared_type(Some(sequence(float_type())));
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(context)],
        vec![seq],
    ));
    graph.add_output(seq);
    Ok(InvocationSession::new(
        graph,
        Default::default(),
        cpu()?,
        &[("bank", owner.clone())],
    )?)
}

#[test]
fn sequence_consumers_keep_attention_and_the_full_result_together() -> anyhow::Result<()> {
    let store = pool(8)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    assert!(reader_session(owner.clone())?.row_provider().is_some());
    let mut reader = collection_reader(&owner)?;
    assert!(reader.has_tensor_projection());
    let x = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    let bank = reader.initial("bank", [x.try_clone()?, x])?;
    let before = store.live_page_counts()?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let result = reader.invoke(&[("query", &q)], &[("bank", &bank)])?;
    assert_eq!(store.live_page_counts()?, before);
    let context = result.tensor("result")?;
    assert_eq!(context.to_vec_f32(), [3., 4., 3., 4.]);
    assert_eq!(
        result
            .output("trace")?
            .as_sequence()
            .unwrap()
            .at(0)?
            .as_bytes()?,
        context.as_bytes()
    );
    Ok(())
}
