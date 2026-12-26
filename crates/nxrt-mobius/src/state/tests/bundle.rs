//! One native state version couples ordinary ONNX math and explicit Philox.
use super::*;
use nxrt_ir::{
    TensorData,
    state::{DOMAIN, NativeStateGraph, VERSION, uses_state_domain, validate_native_schema},
};

fn spec() -> BundleSpec {
    let carry = |name: &str| BundleField {
        name: name.into(),
        dtype: DataType::Float32,
        shape: vec![1.into(); 3],
    };
    BundleSpec {
        schema: "example.lstm.philox.v1".into(),
        fields: vec![
            carry("h"),
            carry("c"),
            BundleField {
                name: "stream".into(),
                dtype: DataType::Uint32,
                shape: vec![6.into()],
            },
        ],
    }
}

fn joint() -> Result<Graph> {
    let mut g = builder();
    // Deliberately collide with the tensor projection's preferred name.
    let x = g.input("state_field_0", DataType::Float32, vec![1.into(); 3])?;
    let previous = g.bundle_input("prior", spec())?;
    let mut op = g.ops();
    let old = previous.read(&mut op)?;
    let weights = op.constant(&TensorData::from_raw(
        DataType::Float32,
        vec![1, 4, 1],
        [0f32, 0., 0., 0.25].map(f32::to_le_bytes).concat(),
    ))?;
    let cell = op.onnx_multi(
        "LSTM",
        3,
        &[
            (&x).into(),
            (&weights).into(),
            (&weights).into(),
            Input::Missing,
            Input::Missing,
            (&old[0]).into(),
            (&old[1]).into(),
        ],
        &[("hidden_size", Attribute::Int(1))],
    )?;
    let (draw, stream) = op.philox_draw(&old[2], &[4], RngDistribution::Raw)?;
    let next = previous.replace(
        &mut op,
        &[("h", &cell[1]), ("c", &cell[2]), ("stream", &stream)],
    )?;
    let current = next.read(&mut op)?;
    let before = previous.read(&mut op)?;
    let score = op.add(&current[0], &current[1])?;
    let past = op.add(&before[0], &before[1])?;
    g.output("score", &score)?;
    g.bundle_output("next", &next)?;
    g.output("draw", &draw)?;
    g.output("past", &past)?;
    let component = g.finish_component()?;
    assert!(component.state_groups().is_empty());
    Ok(component.into_parts().0)
}

fn reload(g: &Graph) -> Graph {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(g)).unwrap();
    nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap()
}

fn words(t: &Tensor) -> Vec<u32> {
    t.as_bytes()
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}

#[test]
fn opaque_lstm_and_philox_round_trip_and_resume_together() -> Result<()> {
    let g = reload(&joint()?);
    assert!(g.model_metadata_props.is_empty());
    assert_eq!(g.opset_import(DOMAIN), Some(VERSION));
    let root = g.inputs()[1];
    let next = g.outputs()[1];
    let source = NativeStateGraph::new(g, &[]).unwrap();
    let plan = source.plan().schema();
    assert_eq!(plan.bundle_spec(root), Some(&spec()));
    assert_eq!(plan.bundle_spec(next), Some(&spec()));
    assert!(plan.version(root).unwrap().updated);
    assert_eq!(plan.version(next).unwrap().root, root);
    assert!(!plan.version(next).unwrap().updated);
    assert_eq!(source.plan().bundle_ops().len(), 4);
    assert_eq!(source.graph().inputs().len(), 2);
    let flat = source.lower().unwrap();
    assert!(!uses_state_domain(&flat.graph));
    assert_eq!(flat.graph.inputs()[1..], flat.bundle_ports[&root]);
    assert_eq!(flat.graph.outputs()[1..4], flat.bundle_ports[&next]);
    let names = flat
        .graph
        .inputs()
        .iter()
        .map(|&id| flat.graph.value(id).name.clone().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names[0], "state_field_0");
    let mut run = session(reload(&flat.graph));
    let zero = Tensor::zeros(DataType::Float32, vec![1; 3]).unwrap();
    let stream = Tensor::zeros(DataType::Uint32, vec![6]).unwrap();
    let mut step = |x: f32, h: &Tensor, c: &Tensor, rng: &Tensor| {
        let x = Tensor::from_f32(&[1; 3], &[x]).unwrap();
        let feeds = names
            .iter()
            .zip([&x, h, c, rng])
            .map(|(s, t)| (s.as_str(), t))
            .collect::<Vec<_>>();
        run.run(&feeds).unwrap()
    };
    let first = step(1., &zero, &zero, &stream);
    let second = step(2., &first[1], &first[2], &first[3]);
    let branch = step(-2., &first[1], &first[2], &first[3]);
    let (mut h, mut c) = (0f32, 0f32);
    for (i, output) in [&first, &second].into_iter().enumerate() {
        assert!((output[5].to_vec_f32()[0] - (h + c)).abs() < 2e-5);
        c = 0.5 * c + 0.5 * (0.25 * (i as f32 + 1. + h)).tanh();
        h = 0.5 * c.tanh();
        for (value, want) in output[..3].iter().zip([h + c, h, c]) {
            assert!((value.to_vec_f32()[0] - want).abs() < 2e-5);
        }
        assert_eq!(words(&output[3]), [i as u32 + 1, 0, 0, 0, 0, 0]);
    }
    assert_eq!(
        words(&first[4]),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
    assert_eq!(
        words(&second[4]),
        [0xf8e4cca4, 0x5cb200db, 0xb1a574eb, 0x097eff67]
    );
    assert_eq!(words(&branch[4]), words(&second[4]));
    assert_ne!(branch[0].as_bytes(), second[0].as_bytes());
    Ok(())
}

#[test]
fn equal_shapes_cannot_hide_field_order_or_schema_changes() -> Result<()> {
    let mut g = builder();
    let mut bad = spec();
    bad.fields[1].name = "h".into();
    assert!(g.bundle_input("prior", bad).is_err());
    let state = g.bundle_input("prior", spec())?;
    let mut op = g.ops();
    let old = state.read(&mut op)?;
    assert!(state.replace(&mut op, &[("h", &old[0])]).is_err());
    assert!(
        state
            .replace(
                &mut op,
                &[("c", &old[1]), ("h", &old[0]), ("stream", &old[2])]
            )
            .is_err()
    );
    assert!(
        state
            .replace(
                &mut op,
                &[("h", &old[2]), ("c", &old[1]), ("stream", &old[0])]
            )
            .is_err()
    );
    let mut foreign = builder();
    assert!(state.read(&mut foreign.ops()).is_err());
    let next = state.replace(
        &mut op,
        &[("h", &old[0]), ("c", &old[1]), ("stream", &old[2])],
    )?;
    g.bundle_output("copy", &next)?;
    let graph = reload(&g.finish()?);
    let writer = graph.value(graph.outputs()[0]).producer().unwrap();
    for (name, value) in [
        (
            "fields",
            Attribute::Strings(vec![b"c".to_vec(), b"h".to_vec(), b"stream".to_vec()]),
        ),
        ("fields", Attribute::Strings(vec![b"h".to_vec(); 3])),
        ("schema", Attribute::String(b"other".to_vec())),
        ("extra", Attribute::Int(0)),
    ] {
        let mut corrupt = graph.clone();
        corrupt
            .node_mut(writer)
            .attributes_mut()
            .insert(name.into(), value);
        assert!(validate_native_schema(&corrupt).is_err());
    }
    let mut wrong = graph.clone();
    wrong.set_opset_import(DOMAIN, VERSION + 1);
    assert!(validate_native_schema(&wrong).is_err());
    let mut wrong = graph.clone();
    wrong.node_mut(writer).set_op_type("UnknownUpdate");
    assert!(validate_native_schema(&wrong).is_err());
    // Change only the replacement use, keeping the original read typed.
    let mut dtype = joint()?;
    let node = dtype.value(dtype.outputs()[1]).producer().unwrap();
    let output = dtype.node(node).inputs()[1].unwrap();
    dtype
        .value_mut(output)
        .set_tensor_facts(DataType::Float32, vec![2.into()]);
    assert!(validate_native_schema(&dtype).is_err());
    Ok(())
}

#[test]
fn sibling_replacements_keep_repeated_fields_and_public_outputs() -> Result<()> {
    let mut g = builder();
    let mut schema = spec();
    schema.schema = "example.pair.v1".into();
    schema.fields.pop();
    let root = g.bundle_input("pair", schema)?;
    let mut op = g.ops();
    let old = root.read(&mut op)?;
    let sum = op.add(&old[0], &old[1])?;
    let both = root.replace(&mut op, &[("h", &sum), ("c", &sum)])?;
    let swap = root.replace(&mut op, &[("h", &old[1]), ("c", &old[0])])?;
    g.bundle_output("swapped", &swap)?;
    g.output("sum", &sum)?;
    g.bundle_output("repeated", &both)?;
    let graph = reload(&g.finish()?);
    let mut bad = graph.clone();
    let node = bad.value(bad.outputs()[0]).producer().unwrap();
    bad.node_mut(node).set_domain("");
    bad.node_mut(node).set_op_type("Identity");
    assert!(validate_native_schema(&bad).is_err());
    let flat = NativeStateGraph::new(graph, &[]).unwrap().lower().unwrap();
    let graph = reload(&flat.graph);
    let names = graph
        .inputs()
        .iter()
        .map(|&id| graph.value(id).name.clone().unwrap())
        .collect::<Vec<_>>();
    let mut run = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let a = Tensor::from_f32(&[1; 3], &[2.]).unwrap();
    let b = Tensor::from_f32(&[1; 3], &[7.]).unwrap();
    let out = run.run(&[(&names[0], &a), (&names[1], &b)]).unwrap();
    assert_eq!(
        out.iter().map(|t| t.to_vec_f32()[0]).collect::<Vec<_>>(),
        [7., 2., 9., 9., 9.]
    );
    Ok(())
}

#[test]
fn symbolic_tuple_aliases_are_local_to_the_graph_and_invariant_across_versions() -> Result<()> {
    let mut g = builder();
    let a = g.symbol("batch")?;
    let b = g.symbol("other")?;
    let pair = |h, c| BundleSpec {
        schema: "example.pair.v1".into(),
        fields: [("h", h), ("c", c)]
            .map(|(name, n)| BundleField {
                name: name.into(),
                dtype: DataType::Float32,
                shape: vec![n],
            })
            .into(),
    };
    let spec = pair(a, a);
    assert!(spec.check_compatible(&pair(b, b)).is_ok());
    for incompatible in [pair(a, b), pair(b, a), pair(1.into(), 1.into())] {
        assert!(spec.check_compatible(&incompatible).is_err());
        assert!(incompatible.check_compatible(&spec).is_err());
    }
    let unknown = Dim::Symbolic(nxrt_ir::SymbolId(999));
    assert!(g.bundle_input("prior", pair(unknown, unknown)).is_err());
    let state = g.bundle_input("prior", spec)?;
    let x = g.input("x", DataType::Float32, vec![b])?;
    let mut op = g.ops();
    let old = state.read(&mut op)?;
    assert!(state.replace(&mut op, &[("h", &x), ("c", &x)]).is_err());
    let next = state.replace(&mut op, &[("h", &old[0]), ("c", &old[1])])?;
    g.bundle_output("next", &next)?;
    let mut graph = reload(&g.finish()?);
    let x = graph.inputs()[1];
    let writer = graph.value(graph.outputs()[0]).producer().unwrap();
    assert!(validate_native_schema(&graph).is_ok());
    for i in [1, 2] {
        graph.replace_input(writer, i, Some(x));
    }
    assert!(
        validate_native_schema(&graph)
            .unwrap_err()
            .contains("original dimension symbols")
    );
    Ok(())
}

#[test]
fn weight_binding_preserves_the_state_schema_and_returned_lineage() -> Result<()> {
    // Each candidate is valid in isolation and has identical public names,
    // IDs and nominal types. Only the schema or the chosen writer differs.
    let build = |revision: &str, branch: usize| -> Result<Graph> {
        let mut g = builder();
        let mut signature = spec();
        signature.schema = revision.to_owned();
        let left = g.bundle_input("left", signature.clone())?;
        let right = g.bundle_input("right", signature)?;
        let mut op = g.ops();
        let lhs = left.read(&mut op)?;
        let rhs = right.read(&mut op)?;
        let next = [&left, &right][branch].replace(
            &mut op,
            &[("h", &lhs[0]), ("c", &rhs[1]), ("stream", &lhs[2])],
        )?;
        g.bundle_output("next", &next)?;
        g.finish()
    };
    for (revision, branch) in [("pair.v1", 0), ("pair.v2", 0), ("pair.v1", 1)] {
        let original = build("pair.v1", 0)?;
        let candidate = build(revision, branch)?;
        assert_eq!(original.inputs(), candidate.inputs());
        assert_eq!(original.outputs(), candidate.outputs());
        let bound = ComponentArtifact::from_graph(original)
            .bind_weights(|_| Ok::<_, MobiusError>((candidate, Arc::new(WeightStore::new()))));
        if revision == "pair.v1" && branch == 0 {
            bound?;
        } else {
            assert!(
                bound
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("changed public port identity")
            );
        }
    }
    Ok(())
}
