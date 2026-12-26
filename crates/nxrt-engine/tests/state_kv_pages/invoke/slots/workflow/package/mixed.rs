//! A fixed carry supplies Q and K. Attention produces the next carry.
//! Neither single-family executor can own this graph by itself.
use super::*;
use nxrt_ir::state::{
    NativeKvInput, NativeStateGraph, inspect_kv, inspect_native, uses_state_domain,
};
use nxrt_mobius::state::{BundleField, BundleSpec};
use nxrt_session::state::{BundleOwner, StateOwner};

const SHAPE: [usize; 4] = [1, 1, 1, 2];

fn bytes() -> anyhow::Result<Vec<u8>> {
    model(false)
}

fn model(dynamic_rows: bool) -> anyhow::Result<Vec<u8>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 12,
        max_inline_bytes: 0,
    });
    let mut shape = SHAPE.map(Into::into);
    if dynamic_rows {
        shape[2] = g.symbol("chunk")?;
    }
    let carry = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.feedback.v1".into(),
            fields: ["context", "last"]
                .map(|name| BundleField {
                    name: name.into(),
                    dtype: DataType::Float32,
                    shape: shape.into(),
                })
                .into(),
        },
    )?;
    // Compete for the preferred projection names. Interleave port types.
    let x = g.input("kv_tensor_0", DataType::Float32, shape.into())?;
    let history = g.kv_state_input("history")?;
    let mut op = g.ops();
    let old = carry.read(&mut op)?;
    let cache = history.append(&mut op, &old[1], &x)?;
    let context = cache.attention(&mut op, &old[0], None)?;
    let next = carry.replace(&mut op, &[("context", &context), ("last", &x)])?;
    g.kv_state_output("extended", &cache)?;
    g.output("state_field_0", &context)?;
    g.bundle_output("next", &next)?;
    Ok(nxrt_loader::encode_model(&nxrt_loader::Model::new(
        &g.finish()?,
    ))?)
}

fn row(data: [f32; 2]) -> anyhow::Result<Tensor> {
    Ok(Tensor::from_f32(&SHAPE, &data)?)
}

fn initial() -> anyhow::Result<Vec<(&'static str, Tensor)>> {
    Ok(vec![
        ("context", row([-1., -1.])?),
        ("last", row([0., 0.])?),
    ])
}

fn second(x: [f32; 2]) -> [f32; 2] {
    // First keys [0,0] and [1,2]. Query [1,2]. Compare to a scalar oracle.
    let weight = 1. / (1. + (-5.0f64 / 2f64.sqrt()).exp());
    std::array::from_fn(|i| {
        let previous = (i + 1) as f64;
        (previous + weight * (f64::from(x[i]) - previous)) as f32
    })
}

fn close(actual: &[f32], expected: [f32; 2]) {
    assert_eq!(actual.len(), 2);
    for (&x, y) in actual.iter().zip(expected) {
        assert!((x - y).abs() < 2e-5, "{actual:?} vs {expected:?}");
    }
}

#[test]
fn one_plan_proves_fixed_feeds_and_rejects_partial_or_malformed_claims() -> anyhow::Result<()> {
    let graph = nxrt_loader::load_model_ir_bytes(&bytes()?, &Default::default())?;
    let [carry, x, history] = <[_; 3]>::try_from(graph.inputs())?;
    let [extended, y, next] = <[_; 3]>::try_from(graph.outputs())?;
    let binding = NativeKvInput {
        input: history,
        capacity: 2.try_into()?,
    };
    assert!(inspect_kv(&graph, &[binding]).is_err());
    assert!(inspect_native(&graph, &[]).is_err());
    let reject = |bad: Graph| assert!(inspect_native(&bad, &[binding]).is_err());
    let writer = graph.value(next).producer().unwrap();
    let append = graph.value(extended).producer().unwrap();
    let key = graph.node(append).inputs()[1].unwrap();
    for (node, index, foreign) in [
        (writer, 0, history),
        (append, 0, carry),
        (append, 1, carry),
        (writer, 1, history),
    ] {
        let mut bad = graph.clone();
        bad.replace_input(node, index, Some(foreign));
        reject(bad);
    }
    // An internal annotation alone cannot vouch for row geometry.
    let mut bad = graph.clone();
    let fake = bad.create_named_value("unproven", DataType::Float32, SHAPE.map(Into::into).into());
    bad.insert_node(nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "Identity",
        vec![Some(key)],
        vec![fake],
    ));
    bad.replace_input(append, 1, Some(fake));
    reject(bad);

    let admitted = NativeStateGraph::new(graph, &[binding]).map_err(anyhow::Error::msg)?;
    let plan = admitted.plan();
    assert_eq!(plan.schema().version(extended).unwrap().root, history);
    assert_eq!(plan.schema().version(next).unwrap().root, carry);
    assert_eq!(plan.bundle_ops().len(), 2);
    assert_eq!(plan.kv().unwrap().direct_appends().count(), 0);
    assert!(uses_state_domain(admitted.graph()));
    assert!(admitted.kv_row_region().is_none());
    let flat = admitted.lower().map_err(anyhow::Error::msg)?;
    assert!(!uses_state_domain(&flat.graph));
    let inputs = flat.graph.inputs();
    assert_eq!(&inputs[..2], flat.bundle_ports[&carry]);
    assert_eq!(inputs[2], x);
    assert_eq!(inputs[3..], flat.kv_ports[&history]);
    let outputs = flat.graph.outputs();
    assert_eq!(outputs[..2], flat.kv_ports[&extended]);
    assert_eq!(outputs[2], y);
    assert_eq!(&outputs[3..], flat.bundle_ports[&next]);
    Ok(())
}

#[test]
fn mixed_successors_cross_sessions_and_publish_together() -> anyhow::Result<()> {
    let model = bytes()?;
    let store = pool(16)?;
    for owner in [
        KvOwner::dense(2.try_into()?),
        KvOwner::with_store(2.try_into()?, Arc::new(store.clone())),
    ] {
        let bindings: [(&str, StateOwner); 2] = [
            ("history", owner.into()),
            ("prior", BundleOwner::new().into()),
        ];
        let open = || -> anyhow::Result<_> {
            let (g, w) =
                nxrt_loader::load_model_ir_bytes_with_weights(&model, ".", &Default::default())?;
            assert!(g.model_metadata_props.is_empty());
            Ok(InvocationSession::new(g, w, cpu()?, &bindings)?)
        };
        let mut raw = open()?;
        assert!(raw.row_provider().is_none());
        let empty = raw.empty("history")?;
        let seed = raw.initial_fields("prior", initial()?)?;
        let a = row([1., 2.])?;
        let out = raw.invoke(
            &[("kv_tensor_0", &a)],
            &[("history", &empty), ("prior", &seed)],
        )?;
        drop(raw);
        let history = out.state("extended")?;
        let carry = out.state("next")?;
        assert_eq!(history.history()?.length, 1);
        assert_eq!(carry.export_fields()?[0].1.to_vec_f32(), [1., 2.]);
        let mut bound = open()?.bind_slots(&[
            binding("a", "history", Some("extended")),
            binding("b", "prior", Some("next")),
        ])?;
        let head = StateSlots::start(&[("a", history.clone()), ("b", carry.clone())])?;
        let base = head.pin()?;
        let reserve = || head.reserve(base.version());
        let x = row([3., 4.])?;
        let feeds = [("kv_tensor_0", &x)];
        assert!(bound.stage_kv_chunk(reserve()?, &feeds).is_err());
        let ticket = reserve()?;
        let cancel = ticket.cancellation();
        let pending = bound.stage(ticket, &feeds)?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        assert!(pending.publish().is_err());
        assert_eq!(head.version()?, *base.version());
        let committed = bound.run(reserve()?, &feeds)?;
        close(
            &committed.outputs["state_field_0"].to_vec_f32(),
            second([3., 4.]),
        );
        let state = committed.state.get();
        let [k, v] = state.get("a")?.export()?;
        assert_eq!(k.to_vec_f32(), [0., 0., 1., 2.]);
        assert_eq!(v.to_vec_f32(), [1., 2., 3., 4.]);
        let fields = state.get("b")?.export_fields()?;
        close(&fields[0].1.to_vec_f32(), second([3., 4.]));
        assert_eq!(fields[1].1.to_vec_f32(), [3., 4.]);
        let version = head.version()?;
        assert!(bound.run(head.reserve(&version)?, &feeds).is_err());
        assert_eq!(head.version()?, version);
        assert_eq!(base.get().get("a")?.history()?.length, 1);
        let mut branch = open()?;
        let other = branch.invoke(
            &[("kv_tensor_0", &row([-4., 6.])?)],
            &[("prior", carry), ("history", history)],
        )?;
        close(
            &other.tensor("state_field_0")?.to_vec_f32(),
            second([-4., 6.]),
        );
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn direct_append_cannot_cut_across_a_fixed_replacement() -> anyhow::Result<()> {
    let (mut graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes()?, ".", &Default::default())?;
    let writer = graph.value(graph.outputs()[0]).producer().unwrap();
    graph.replace_input(writer, 1, Some(graph.inputs()[1]));
    let owners: [(&str, StateOwner); 2] = [
        ("prior", BundleOwner::new().into()),
        ("history", KvOwner::dense(4.try_into()?).into()),
    ];
    let session = InvocationSession::new(graph, weights, cpu()?, &owners)?;
    let head = StateSlots::start(&[
        ("a", session.empty("history")?),
        ("b", session.initial_fields("prior", initial()?)?),
    ])?;
    let mut bound = session.bind_slots(&[
        binding("a", "history", Some("extended")),
        binding("b", "prior", Some("next")),
    ])?;
    let base = head.version()?;
    let x = row([1., 2.])?;
    let feeds = [("kv_tensor_0", &x)];
    let error = bound
        .stage_kv_chunk(head.reserve(&base)?, &feeds)
        .err()
        .unwrap();
    assert!(error.to_string().contains("full bundle"), "{error}");
    assert_eq!(head.version()?, base);
    bound.run(head.reserve(&base)?, &feeds)?;
    Ok(())
}

#[test]
fn moved_archive_replays_a_mixed_graph_from_a_shared_cut() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let doc: serde_json::Value = serde_yaml::from_str(
        r#"
schema_version: v2
pipeline:
  workflow:
    inputs:
      x: {contract: {dtype: float32, shape: [1,1,1,2]}, role: {kind: opaque}, source: {kind: application, name: x}}
    outputs:
      result: {contract: {dtype: float32, shape: [1,1,1,2]}, role: tensor, stage: pre_adapter}
    components:
      step: {implementation: {kind: onnx, artifact: step.onnx}}
    slot_groups:
      coupled:
        recovery: {branch_access: allowed}
        binding:
          slots:
            history:
              value_type: {domain: pkg.nxrt.state, name: KVCache}
              initializer: empty
              bindings: {step: {input: history, successor: extended}}
            carry:
              value_type: {domain: pkg.nxrt.state, name: TensorBundle}
              initializer: required
              bindings: {step: {input: prior, successor: next}}
    steps:
      - {kind: invoke, component: step, inputs: {kv_tensor_0: x}, outputs: {state_field_0: y}}
      - {kind: emit, value: y, output: result, mode: replace}
"#,
    )?;
    fs::write(source.path().join("step.onnx"), bytes()?)?;
    save(source.path(), &doc)?;
    let path = dest.path().join("feedback.nxrtpackage");
    pack(source.path(), &path)?;
    source.close()?;
    let mut opts = options(Arc::new(Mappings::default()))?;
    opts.capacity = 2.try_into()?;
    let mut program = ManagedWorkflow::open_package(&path, None, opts)?;
    let seed = program.initial_fields("carry", initial()?)?;
    let mut state = program.start(&[("carry", seed)])?;
    let feeds = |x: [f32; 2]| -> anyhow::Result<nxrt_engine::PipelineTensors> {
        Ok([("x".into(), Value::from_slice_f32(&x, &[1, 1, 1, 2])?)]
            .into_iter()
            .collect())
    };
    program.run_tensors(&mut state, feeds([1., 2.])?)?;
    let mut fork = program.fork(&state)?;
    for (s, x) in [(&mut state, [3., 4.]), (&mut fork, [-4., 6.])] {
        let output = program.run_tensors(s, feeds(x)?)?;
        close(&output["result"].to_vec_f32()?, second(x));
        assert!(program.run_tensors(s, feeds([10., 11.])?).is_err());
        assert_eq!(s.turn(), 2);
        close(&s.export_fields("carry")?[0].1.to_vec_f32(), second(x));
        let [k, v] = s.export_kv("history")?;
        assert_eq!(k.to_vec_f32(), [0., 0., 1., 2.]);
        assert_eq!(v.to_vec_f32(), [1., 2., x[0], x[1]]);
    }
    Ok(())
}

#[test]
fn mixed_dynamic_row_operands_bind_the_actual_tuple_before_dispatch() -> anyhow::Result<()> {
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&model(true)?, ".", &Default::default())?;
    let owners: [(&str, StateOwner); 2] = [
        ("history", KvOwner::dense(2.try_into()?).into()),
        ("prior", BundleOwner::new().into()),
    ];
    let mut s = InvocationSession::new(graph, weights, cpu()?, &owners)?;
    let empty = s.empty("history")?;
    let field = |n| Tensor::zeros(DataType::Float32, vec![1, 1, n, 2]);
    assert!(
        s.initial_fields("prior", vec![("context", field(2)?), ("last", field(1)?)])
            .is_err()
    );
    let init = |n| -> anyhow::Result<_> {
        Ok(s.initial_fields("prior", vec![("context", field(n)?), ("last", field(n)?)])?)
    };
    let [one, two, three] = [init(1)?, init(2)?, init(3)?];
    let mut run = |carry, x: &Tensor| -> anyhow::Result<_> {
        Ok(s.invoke(
            &[("kv_tensor_0", x)],
            &[("prior", carry), ("history", &empty)],
        )?)
    };
    let mismatch = run(&two, &field(1)?).err().unwrap();
    assert!(
        mismatch.to_string().contains("must match state extent"),
        "{mismatch}"
    );
    assert!(run(&three, &field(3)?).is_err());
    for (carry, rows) in [(&two, 2), (&one, 1), (&two, 2)] {
        let out = run(carry, &field(rows)?)?;
        assert_eq!(out.state("extended")?.history()?.length, rows);
        assert_eq!(
            out.state("next")?.export_fields()?[0].1.shape,
            [1, 1, rows, 2]
        );
    }
    Ok(())
}
