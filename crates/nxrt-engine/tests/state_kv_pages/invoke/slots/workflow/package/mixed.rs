//! A fixed carry supplies Q and K. Attention produces the next carry.
//! Neither single-family executor can own this graph by itself.
#[path = "mixed/placement.rs"]
mod placement;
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
    let nxrt_ir::state::KvRowPartition {
        regions,
        replacements,
        waves,
        ..
    } = admitted.partition_kv_rows().unwrap();
    let [(region, wiring)] = regions.as_slice() else {
        panic!("one row program")
    };
    assert!(waves[0].projections.is_none());
    assert!(std::ptr::eq(region.plan(), plan.kv().unwrap()));
    assert_eq!(
        region.nodes(),
        &[append, admitted.graph().value(y).producer().unwrap()]
    );
    assert_eq!(region.fields().len(), 2);
    assert_eq!(wiring.history, history);
    assert_eq!(wiring.successor, Some(extended));
    assert_eq!(wiring.outputs, [y]);
    use nxrt_ir::state::KvRowOperand::{Computed, Feed};
    assert_eq!(
        replacements[&next],
        [Computed(y), Feed("kv_tensor_0".into())]
    );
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
    for paged in [false, true] {
        let counts = Arc::new(StoreCounts::default());
        let owner = if paged {
            KvOwner::with_store(2.try_into()?, counts.observe(store.clone()))
        } else {
            KvOwner::dense(2.try_into()?)
        };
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
        assert_eq!(raw.row_provider().is_some(), paged);
        assert_eq!(raw.has_tensor_projection(), !paged);
        let empty = raw.empty("history")?;
        let seed = raw.initial_fields("prior", initial()?)?;
        let mut bytes = [0_u8; 16];
        let offset = bytes.as_ptr().align_offset(align_of::<f32>());
        let shape = SHAPE;
        let mut invoke = |source: &[u8]| -> anyhow::Result<_> {
            let view = nxrt_session::HostTensorRef::new(DataType::Float32, &shape, source)?;
            Ok(raw.invoke(
                StateInputs::ScopedHost(&[("kv_tensor_0", view)]),
                &[("history", &empty), ("prior", &seed)],
            )?)
        };
        if paged && align_of::<f32>() > 1 {
            let err = invoke(&bytes[offset + 1..]).err().unwrap();
            assert!(format!("{err:#}").contains("unaligned"), "{err:#}");
            assert_eq!(store.live_page_counts()?, (0, 0));
        }
        bytes[offset..offset + 8].copy_from_slice(row([1., 2.])?.try_as_host_bytes()?);
        let out = invoke(&bytes[offset..])?;
        // The same public feed becomes both a KV row and a retained field.
        // Recycle the padded frame before observing either state.
        bytes.fill(0);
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
        assert!(bound.stage_append_chunk(reserve()?, &feeds).is_err());
        let ticket = reserve()?;
        let cancel = ticket.cancellation();
        let pending = bound.stage(ticket, &feeds)?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        assert!(pending.publish().is_err());
        assert_eq!(head.version()?, *base.version());
        let committed = bound.run(reserve()?, &feeds)?;
        close(
            &committed.outputs["state_field_0"]
                .as_tensor()
                .unwrap()
                .to_vec_f32(),
            second([3., 4.]),
        );
        if paged {
            // Empty import, zero exports and three private appends (one cancelled).
            assert_eq!(counts.calls(), (1, 0, 3));
        }
        let state = committed.state.get();
        let [k, v] = state.get("a")?.export()?;
        assert_eq!(k.to_vec_f32(), [0., 0., 1., 2.]);
        assert_eq!(v.to_vec_f32(), [1., 2., 3., 4.]);
        if paged {
            assert_eq!(counts.calls(), (1, 1, 3));
        }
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
        .stage_append_chunk(head.reserve(&base)?, &feeds)
        .err()
        .unwrap();
    assert!(error.to_string().contains("full bundle"), "{error}");
    assert_eq!(head.version()?, base);
    bound.run(head.reserve(&base)?, &feeds)?;
    Ok(())
}

fn manifest() -> anyhow::Result<serde_json::Value> {
    Ok(serde_yaml::from_str(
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
    )?)
}

fn feeds(x: [f32; 2]) -> anyhow::Result<nxrt_engine::PipelineTensors> {
    Ok([("x".into(), Value::from_slice_f32(&x, &[1, 1, 1, 2])?)]
        .into_iter()
        .collect())
}

#[test]
fn moved_archive_replays_a_mixed_graph_from_a_shared_cut() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let doc = manifest()?;
    fs::write(source.path().join("step.onnx"), bytes()?)?;
    save(source.path(), &doc)?;
    let path = dest.path().join("feedback.nxrtpackage");
    pack(source.path(), &path)?;
    source.close()?;
    replay_archive(&path, None, (0, 0, 0))?;
    // Use a real paged owner both with and without the Native row extension.
    replay_archive(&path, Some(cpu()?), (1, 2, 3))?;
    replay_archive(
        &path,
        Some(ExecutionProviderOrder::new(Arc::new(
            CpuExecutionProvider::for_ort_plugin()?,
        ))),
        (4, 5, 0),
    )?;
    Ok(())
}

fn replay_archive(
    path: &std::path::Path,
    providers: Option<ExecutionProviderOrder>,
    expected: (usize, usize, usize),
) -> anyhow::Result<()> {
    let mut opts = options(Arc::new(Mappings::default()))?;
    opts.capacity = 2.try_into()?;
    let counts = Arc::new(StoreCounts::default());
    if let Some(order) = providers {
        opts.resources = order.into();
        let owner = KvOwner::with_store(opts.capacity, counts.observe(pool(12)?));
        opts.owners.insert("history".into(), owner.into());
    }
    let mut program = ManagedWorkflow::open_package(path, None, opts)?;
    let seed = program.initial_fields("carry", initial()?)?;
    let mut state = program.start(&[("carry", seed)])?;
    program.run_tensors(&mut state, feeds([1., 2.])?)?;
    let checkpoint = program.checkpoint(&state)?;
    let mut refused = Vec::new();
    assert!(
        program
            .write_checkpoint(&checkpoint, [1; 32], &mut refused, Default::default())
            .unwrap_err()
            .to_string()
            .contains("private")
    );
    assert!(refused.is_empty());
    let mut first = program.fork_for_promotion(&state)?;
    let mut second_choice = program.fork_for_promotion(&state)?;
    for (s, x) in [(&mut first, [3., 4.]), (&mut second_choice, [-4., 6.])] {
        let output = program.run_tensors(s, feeds(x)?)?;
        close(&output["result"].to_vec_f32()?, second(x));
        assert!(program.run_tensors(s, feeds([10., 11.])?).is_err());
        assert_eq!(s.turn(), 2);
        close(&s.export_fields("carry")?[0].1.to_vec_f32(), second(x));
        let [k, v] = s.export_kv("history")?;
        assert_eq!(k.to_vec_f32(), [0., 0., 1., 2.]);
        assert_eq!(v.to_vec_f32(), [1., 2., x[0], x[1]]);
    }
    program.promote(&mut state, &second_choice)?;
    assert!(program.promote(&mut state, &first).is_err());
    drop((first, second_choice));
    // Three invocations, two explicit exports, no retries or extra KV I/O at selection.
    assert_eq!(counts.calls(), expected);
    assert_eq!(state.turn(), 2);
    close(
        &state.export_fields("carry")?[0].1.to_vec_f32(),
        second([-4., 6.]),
    );
    assert_eq!(
        state.export_kv("history")?[1].to_vec_f32(),
        [1., 2., -4., 6.]
    );
    // At capacity, replace only the last input. Both saved fields and
    // the original KV row must come from turn one, even after promotion.
    assert_eq!(checkpoint.turn(), 1);
    let mut replay = program.fork_for_replay(&state, &checkpoint)?;
    let stale = program.fork_for_replay(&state, &checkpoint)?;
    let x = [7., -3.];
    let result = program.run_tensors(&mut replay, feeds(x)?)?;
    close(&result["result"].to_vec_f32()?, second(x));
    assert_eq!(
        state.export_kv("history")?[1].to_vec_f32(),
        [1., 2., -4., 6.]
    );
    program.promote(&mut state, &replay)?;
    assert_eq!(state.turn(), 2);
    assert!(program.promote(&mut state, &stale).is_err());
    assert_eq!(
        state.export_kv("history")?[1].to_vec_f32(),
        [1., 2., 7., -3.]
    );
    close(&state.export_fields("carry")?[0].1.to_vec_f32(), second(x));
    Ok(())
}

#[test]
fn migrate_fixed_feedback_and_history_across_independent_loads() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    fs::write(root.path().join("step.onnx"), bytes()?)?;
    let mut doc = manifest()?;
    save(root.path(), &doc)?;
    let mut producer = ManagedWorkflow::open_package(root.path(), None, options(Arc::default())?)?;
    let seed = producer.initial_fields("carry", initial()?)?;
    let mut state = producer.start(&[("carry", seed)])?;
    producer.run_tensors(&mut state, feeds([1., 2.])?)?;
    doc["pipeline"]["workflow"]["slot_groups"]["coupled"]["binding"]["slots"]["history"]["initializer"] =
        json!("required");
    save(root.path(), &doc)?;
    let mut opts = options(Arc::default())?;
    let counts = Arc::new(StoreCounts::default());
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(16.try_into()?, counts.observe(pool(8)?)).into(),
    );
    let unproven = ManagedWorkflow::open_package(root.path(), None, opts)?;
    let err = unproven
        .plan_migration(&mut state, 32)
        .err()
        .expect("unproven store");
    assert!(format!("{err:#}").contains("exact KV import"), "{err:#}");
    assert_eq!(counts.calls(), (0, 0, 0));

    let mut consumer = ManagedWorkflow::open_package(root.path(), None, options(Arc::default())?)?;
    assert!(consumer.plan_handoff(&mut state).is_err());
    let private = consumer.plan_resume(&mut state, 32).err().unwrap();
    assert!(
        private.to_string().contains("checkpoint-enabled"),
        "{private:#}"
    );
    let plan = consumer.plan_migration(&mut state, 32)?;
    assert_eq!(
        plan.migrated_slots().collect::<Vec<_>>(),
        [("carry", 16), ("history", 16)]
    );
    plan.install()?;
    drop(producer);
    let x = [3., 4.];
    let result = consumer.run_tensors(&mut state, feeds(x)?)?;
    close(&result["result"].to_vec_f32()?, second(x));
    close(&state.export_fields("carry")?[0].1.to_vec_f32(), second(x));
    assert_eq!(
        state.export_kv("history")?[1].to_vec_f32(),
        [1., 2., 3., 4.]
    );
    Ok(())
}

#[test]
fn handoff_moves_one_complete_cut_without_moving_payloads() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let archives = tempfile::tempdir()?;
    fs::write(root.path().join("step.onnx"), bytes()?)?;
    let counts = Arc::new(StoreCounts::default());
    let store = pool(12)?;
    let owner = KvOwner::with_store(2.try_into()?, counts.observe(store.clone()));
    let carry = BundleOwner::new();
    let open = |name: &str, init: &str, access: &str, kv: &KvOwner| -> anyhow::Result<_> {
        let mut doc = manifest()?;
        let group = &mut doc["pipeline"]["workflow"]["slot_groups"]["coupled"];
        group["binding"]["slots"]["history"]["initializer"] = json!(init);
        group["recovery"]["branch_access"] = json!(access);
        save(root.path(), &doc)?;
        let path = archives.path().join(format!("{name}.nxrtpackage"));
        pack(root.path(), &path)?;
        let mut opts = options(Arc::default())?;
        opts.owners.insert("history".into(), kv.clone().into());
        opts.owners.insert("carry".into(), carry.clone().into());
        ManagedWorkflow::open_package(&path, None, opts)
    };
    let mut producer = open("a", "empty", "allowed", &owner)?;
    let seed = producer.initial_fields("carry", initial()?)?;
    let mut state = producer.start(&[("carry", seed)])?;
    producer.run_tensors(&mut state, feeds([1., 2.])?)?;
    let mut sibling = producer.fork(&state)?;
    let wrong = open(
        "foreign",
        "required",
        "allowed",
        &KvOwner::dense(2.try_into()?),
    )?;
    // The fixed bundle validates first, then the wrong KV owner must
    // leave both values and the original execution right intact.
    let error = wrong.plan_handoff(&mut state).err().expect("foreign owner");
    assert!(format!("{error:#}").contains("foreign KVCache owner"));
    assert!(producer.plan_handoff(&mut state).is_err());
    assert!(
        open("empty", "empty", "allowed", &owner)?
            .plan_handoff(&mut state)
            .is_err()
    );
    assert_eq!(state.turn(), 1);
    let mut consumer = open("b", "required", "allowed", &owner)?;
    let plan = consumer.plan_handoff(&mut sibling)?;
    assert_eq!(plan.host_copy_bytes(), 0);
    plan.install()?;
    assert_eq!(sibling.turn(), 0);
    assert!(
        producer
            .run_tensors(&mut sibling, feeds([3., 4.])?)
            .is_err()
    );
    let x = [3., 4.];
    let result = producer.run_tensors(&mut state, feeds(x)?)?;
    close(&result["result"].to_vec_f32()?, second(x));
    drop(producer);
    let y = [-4., 6.];
    let result = consumer.run_tensors(&mut sibling, feeds(y)?)?;
    close(&result["result"].to_vec_f32()?, second(y));
    assert_eq!((state.turn(), sibling.turn()), (2, 1));
    assert_eq!(counts.calls(), (1, 0, 3));
    assert_eq!(counts.exported_bytes(), 0);

    let restricted = open("c", "required", "denied", &owner)?;
    restricted.plan_handoff(&mut state)?.install()?;
    assert!(consumer.plan_handoff(&mut state).is_err());
    assert!(consumer.plan_migration(&mut state, u64::MAX).is_err());
    assert!(restricted.fork(&state).is_err());
    let next = open("d", "required", "denied", &owner)?;
    next.plan_handoff(&mut state)?.install()?;
    assert!(next.fork(&state).is_err());
    for (s, row) in [(&state, x), (&sibling, y)] {
        close(&s.export_fields("carry")?[0].1.to_vec_f32(), second(row));
        assert_eq!(
            s.export_kv("history")?[1].to_vec_f32(),
            [1., 2., row[0], row[1]]
        );
    }
    drop((state, sibling));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn mixed_dynamic_row_operands_bind_the_actual_tuple_before_dispatch() -> anyhow::Result<()> {
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&model(true)?, ".", &Default::default())?;
    let counts = Arc::new(StoreCounts::default());
    let owners: [(&str, StateOwner); 2] = [
        (
            "history",
            KvOwner::with_store(2.try_into()?, counts.observe(pool(12)?)).into(),
        ),
        ("prior", BundleOwner::new().into()),
    ];
    let mut s = InvocationSession::new(graph, weights, cpu()?, &owners)?;
    assert!(s.row_provider().is_some());
    assert!(!s.has_tensor_projection());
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
    assert_eq!(counts.calls(), (1, 0, 0));
    for (carry, rows, want) in [
        (&one, 1, (1, 0, 1)),
        (&two, 2, (2, 1, 1)),
        (&one, 1, (2, 1, 2)),
        (&two, 2, (3, 2, 2)),
    ] {
        let out = run(carry, &field(rows)?)?;
        assert_eq!(counts.calls(), want);
        assert_eq!(out.state("extended")?.history()?.length, rows);
        assert_eq!(
            out.state("next")?.export_fields()?[0].1.shape,
            [1, 1, rows, 2]
        );
    }
    Ok(())
}

// No tensor inputs or outputs. One history and two alternative successors
// of the same tuple. The KV result is deliberately in the middle.
fn hidden_context(transform: bool) -> anyhow::Result<Vec<u8>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let rows = g.symbol("rows")?;
    let shape = vec![1.into(), 1.into(), rows, 2.into()];
    let carry = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.internal.v1".into(),
            fields: ["q", "k", "v"]
                .map(|name| BundleField {
                    name: name.into(),
                    dtype: DataType::Float32,
                    shape: shape.clone(),
                })
                .into_iter()
                .chain([BundleField {
                    name: "tag".into(),
                    dtype: DataType::Int64,
                    shape: vec![],
                }])
                .collect(),
        },
    )?;
    let history = g.kv_state_input("history")?;
    let mut op = g.ops();
    let fields = carry.read(&mut op)?;
    let extended = history.append(&mut op, &fields[1], &fields[2])?;
    let context = extended.attention(&mut op, &fields[0], None)?;
    let result = if transform {
        op.unary("Neg", &context)?
    } else {
        context
    };
    let next = carry.replace(
        &mut op,
        &[
            ("q", &result),
            ("k", &fields[1]),
            ("v", &result),
            ("tag", &fields[3]),
        ],
    )?;
    let alternate = carry.replace(
        &mut op,
        &[
            ("q", &fields[0]),
            ("k", &result),
            ("v", &fields[2]),
            ("tag", &fields[3]),
        ],
    )?;
    g.bundle_output("next", &next)?;
    g.kv_state_output("extended", &extended)?;
    g.bundle_output("alternate", &alternate)?;
    Ok(nxrt_loader::encode_model(&nxrt_loader::Model::new(
        &g.finish()?,
    ))?)
}

#[test]
fn internal_context_and_unrelated_scalar_survive_dispatch_and_fallback() -> anyhow::Result<()> {
    for transform in [false, true] {
        let counts = Arc::new(StoreCounts::default());
        let owners: [(&str, StateOwner); 2] = [
            (
                "history",
                KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?)).into(),
            ),
            ("prior", BundleOwner::new().into()),
        ];
        let (graph, weights) = nxrt_loader::load_model_ir_bytes_with_weights(
            &hidden_context(transform)?,
            ".",
            &Default::default(),
        )?;
        let mut s = InvocationSession::new(graph, weights, cpu()?, &owners)?;
        assert!(s.row_provider().is_some());
        let past = s.empty("history")?;
        for n in [1, 2, 1] {
            let shape = [1, 1, n, 2];
            let prior = s.initial_fields(
                "prior",
                vec![
                    ("q", Tensor::zeros(DataType::Float32, shape.into())?),
                    ("k", Tensor::from_f32(&shape, &vec![1.; 2 * n])?),
                    ("v", Tensor::from_f32(&shape, &vec![3.; 2 * n])?),
                    ("tag", Tensor::from_i64(&[], &[53])?),
                ],
            )?;
            let out = s.invoke(&[], &[("prior", &prior), ("history", &past)])?;
            let t = out.state("next")?.export_fields()?;
            assert_eq!(
                t[0].1.to_vec_f32(),
                vec![if transform { -3. } else { 3. }; 2 * n]
            );
            assert_eq!(t[0].1.as_bytes(), t[2].1.as_bytes());
            assert_eq!(t[1].1.to_vec_f32(), vec![1.; 2 * n]);
            assert_eq!(t[3].1.to_vec_i64(), [53]);
            let alt = out.state("alternate")?.export_fields()?;
            assert_eq!(alt[0].1.to_vec_f32(), vec![0.; 2 * n]);
            assert_eq!(alt[1].1.as_bytes(), t[0].1.as_bytes());
            assert_eq!(out.state("extended")?.history()?.length, n);
        }
        assert!(s.has_tensor_projection());
        assert_eq!(counts.calls(), (2, 1, 2));
    }
    Ok(())
}

#[test]
fn failed_mixed_append_never_replays_or_publishes_either_slot() -> anyhow::Result<()> {
    let store = one_row_pool()?;
    let counts = Arc::new(StoreCounts::default());
    let owners: [(&str, StateOwner); 2] = [
        (
            "history",
            KvOwner::with_store(8.try_into()?, counts.observe(store.clone())).into(),
        ),
        ("prior", BundleOwner::new().into()),
    ];
    let (graph, weights) = nxrt_loader::load_model_ir_bytes_with_weights(
        &hidden_context(false)?,
        ".",
        &Default::default(),
    )?;
    let s = InvocationSession::new(graph, weights, cpu()?, &owners)?;
    let head = StateSlots::start(&[
        ("a", s.empty("history")?),
        (
            "b",
            s.initial_fields(
                "prior",
                vec![
                    ("q", row([1., 2.])?),
                    ("k", row([3., 4.])?),
                    ("v", row([5., 6.])?),
                    ("tag", Tensor::from_i64(&[], &[17])?),
                ],
            )?,
        ),
    ])?;
    let mut step = s.bind_slots(&[
        binding("b", "prior", Some("alternate")),
        binding("a", "history", Some("extended")),
    ])?;
    step.run(head.reserve(&head.version()?)?, &[])?;
    let version = head.version()?;
    let failed = step.run(head.reserve(&version)?, &[]);
    assert!(failed.is_err());
    assert!(!step.session().has_tensor_projection());
    assert_eq!(counts.calls(), (1, 0, 2));
    assert_eq!(head.version()?, version);
    let base = head.pin()?;
    assert_eq!(base.get().get("a")?.history()?.length, 1);
    assert_eq!(
        base.get().get("b")?.export_fields()?[1].1.to_vec_f32(),
        [5., 6.]
    );
    assert_eq!(
        base.get().get("b")?.export_fields()?[0].1.to_vec_f32(),
        [1., 2.]
    );
    assert_eq!(store.live_page_counts()?, (1, 0));
    Ok(())
}

#[test]
fn one_feed_reaches_both_the_tensor_producer_and_paged_kernel() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 64,
    });
    let shape = SHAPE.map(Into::into);
    let history = g.kv_state_input("history")?;
    let prior = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.projected.v1".into(),
            fields: ["query", "value"]
                .map(|name| BundleField {
                    name: name.into(),
                    dtype: DataType::Float32,
                    shape: shape.into(),
                })
                .into(),
        },
    )?;
    let x = g.input("x", DataType::Float32, shape.into())?;
    let mut op = g.ops();
    let bias = op.constant(&nxrt_ir::TensorData::from_raw(
        DataType::Float32,
        vec![2],
        [0.5f32, -1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
    ))?;
    let v = op.add(&x, &bias)?;
    let fields = prior.read(&mut op)?;
    let extended = history.append(&mut op, &x, &v)?;
    let y = extended.attention(&mut op, &fields[0], None)?;
    let next = prior.replace(&mut op, &[("query", &y), ("value", &v)])?;
    g.kv_state_output("extended", &extended)?;
    g.bundle_output("next", &next)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    let counts = Arc::new(StoreCounts::default());
    let owners: [(&str, StateOwner); 2] = [
        ("prior", BundleOwner::new().into()),
        (
            "history",
            KvOwner::with_store(8.try_into()?, counts.observe(pool(8)?)).into(),
        ),
    ];
    let mut s = InvocationSession::new(graph, weights, cpu()?, &owners)?;
    assert!(s.row_provider().is_some());
    let mut cache = s.empty("history")?;
    let mut carry = s.initial_fields(
        "prior",
        vec![("query", row([0., 0.])?), ("value", row([0., 0.])?)],
    )?;
    for x in [[-0.5, 1.], [3.5, 7.]] {
        let out = s.invoke(
            StateInputs::ScopedHost(&[("x", row(x)?.borrow_host()?)]),
            &[("prior", &carry), ("history", &cache)],
        )?;
        cache = out.state("extended")?.clone();
        carry = out.state("next")?.clone();
    }
    assert!(!s.has_tensor_projection());
    assert_eq!(counts.calls(), (1, 0, 2));
    let [k, v] = cache.export()?;
    assert_eq!(k.to_vec_f32(), [-0.5, 1., 3.5, 7.]);
    assert_eq!(v.to_vec_f32(), [0., 0., 4., 6.]);
    let tuple = carry.export_fields()?;
    // First context is zero so the second query gives equal weights.
    assert_eq!(tuple[0].1.to_vec_f32(), [2., 3.]);
    assert_eq!(tuple[1].1.to_vec_f32(), [4., 6.]);
    Ok(())
}

#[test]
fn moved_package_keeps_growing_positions_with_their_pages() -> anyhow::Result<()> {
    for mode in ["empty", "required", "zero"] {
        run_position_package(mode)?;
    }
    Ok(())
}

fn run_position_package(mode: &str) -> anyhow::Result<()> {
    use super::super::super::coordinates;
    let source = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let mut doc = manifest()?;
    let workflow = &mut doc["pipeline"]["workflow"];
    let slots = &mut workflow["slot_groups"]["coupled"]["binding"]["slots"];
    slots["history"]["bindings"]["step"] = json!({"input":"kv","successor":"next"});
    slots["carry"]["bindings"]["step"] = json!({"input":"coordinates","successor":"extended"});
    slots["carry"]["initializer"] = json!(mode);
    workflow["inputs"]["ids"] = json!({"contract":{"dtype":"int32","shape":[1,1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"ids"}});
    workflow["inputs"]["values"] = workflow["inputs"]["x"].clone();
    workflow["inputs"]["values"]["source"]["name"] = json!("values");
    workflow["steps"][0]["inputs"] = json!({"q":"x","k":"x","v":"values","ids":"ids"});
    workflow["steps"][0]["outputs"] = json!({"y":"y"});
    fs::write(
        source.path().join("step.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&coordinates::model()?))?,
    )?;
    save(source.path(), &doc)?;
    let path = dest.path().join("positions.nxrtpackage");
    pack(source.path(), &path)?;
    source.close()?;

    let mut opts = options(Arc::new(Mappings::default()))?;
    opts.capacity = 2.try_into()?;
    let counts = StoreCounts::chunks();
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, counts.observe(pool(8)?)).into(),
    );
    if mode == "zero" {
        refuses(&path, None, opts, "fixed-shape TensorBundle");
        return Ok(());
    }
    let mut program = ManagedWorkflow::open_package(&path, None, opts)?;
    let seed = program.initial_fields(
        "carry",
        vec![("rows", Tensor::zeros(DataType::Int32, vec![1, 0])?)],
    );
    let mut head = if mode == "empty" {
        assert!(seed.is_err());
        program.start(&[])?
    } else {
        assert!(program.start(&[]).is_err());
        program.start(&[("carry", seed?)])?
    };
    let request = |position: i32, v: f32| -> anyhow::Result<_> {
        let mut args = feeds([0., 0.])?;
        args.insert(
            "values".into(),
            Value::from_slice_f32(&[v, 0.], &[1, 1, 1, 2])?,
        );
        args.insert(
            "ids".into(),
            Value::from_raw_bytes(position.to_le_bytes().to_vec(), &[1, 1], DataType::Int32)?,
        );
        Ok(args)
    };
    program.run_tensors(&mut head, request(4, 3.)?)?;
    let mut fork = program.fork(&head)?;
    for (s, pos, want) in [(&mut head, 1, 7.), (&mut fork, 6, 5.)] {
        let result = program.run_tensors(s, request(pos, 7.)?)?;
        assert_eq!(result["result"].to_vec_f32()?, [want, 0.]);
        assert!(program.run_tensors(s, request(9, 11.)?).is_err());
        assert_eq!(s.turn(), 2);
        assert_eq!(
            s.export_fields("carry")?[0].1.as_bytes(),
            [4i32, pos].map(i32::to_le_bytes).concat()
        );
        assert_eq!(s.export_bytes("history")?, 32);
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn cold_restart_rebinds_mixed_slots_after_package_relocation() -> anyhow::Result<()> {
    const CHILD: &str = "NXRT_TEST_COLD_RESTART_DIRECTORY";
    let digest = [42; 32];
    let limits = nxrt_engine::WorkflowStateFileLimits::default();
    if let Some(dir) = std::env::var_os(CHILD) {
        let root = std::path::Path::new(&dir);
        let mut opts = options(Arc::default())?;
        let store = pool(16)?;
        opts.owners.insert(
            "history".into(),
            KvOwner::with_store(opts.capacity, Arc::new(store.clone())).into(),
        );
        let mut p =
            ManagedWorkflow::open_package(root.join("moved.nxrtpackage").as_path(), None, opts)?;
        let file = fs::read(root.join("committed"))?;
        let mut input = file.as_slice();
        assert!(p.read_checkpoint([43; 32], &mut input, limits).is_err());
        assert_eq!(input.len(), file.len() - 40);
        let live = store.live_page_counts()?;
        let mut wrong_slot = file.clone();
        let pattern = br#""name":"history""#;
        let start = wrong_slot
            .windows(pattern.len())
            .position(|s| s == pattern)
            .unwrap();
        wrong_slot[start + 8] = b'x';
        let mut input = wrong_slot.as_slice();
        let error = p.read_checkpoint(digest, &mut input, limits).err().unwrap();
        assert!(error.to_string().contains("history"), "{error:#}");
        let payload = u64::from_le_bytes(file[48..56].try_into()?) as usize;
        assert_eq!(input.len(), payload + 32);
        let mut corrupt = file.clone();
        corrupt[file.len() - 33] ^= 1;
        for bad in [
            corrupt,
            file[..file.len() - 1].to_vec(),
            [file.as_slice(), &[0]].concat(),
        ] {
            assert!(
                p.read_checkpoint(digest, &mut bad.as_slice(), limits)
                    .is_err()
            );
            assert_eq!(store.live_page_counts()?, live);
        }
        let mut state = p.read_checkpoint(digest, &mut file.as_slice(), limits)?;
        assert_eq!(state.turn(), 1);
        let x = [3., 4.];
        let output = p.run_tensors(&mut state, feeds(x)?)?;
        close(&output["result"].to_vec_f32()?, second(x));
        close(&state.export_fields("carry")?[0].1.to_vec_f32(), second(x));
        assert_eq!(
            state.export_kv("history")?[1].to_vec_f32(),
            [1., 2., 3., 4.]
        );
        // A different capacity belongs to the destination. Refuse before
        // reading a single tensor and keep the independent run intact.
        let mut two = Vec::new();
        p.write_checkpoint(&p.checkpoint(&state)?, digest, &mut two, limits)?;
        let mut small = options(Arc::default())?;
        small.capacity = 1.try_into()?;
        let target = ManagedWorkflow::open_package(&root.join("moved.nxrtpackage"), None, small)?;
        let mut input = two.as_slice();
        let error = target
            .read_checkpoint(digest, &mut input, limits)
            .err()
            .unwrap();
        assert!(format!("{error:#}").contains("capacity"), "{error:#}");
        assert_eq!(
            input.len(),
            u64::from_le_bytes(two[48..56].try_into()?) as usize + 32
        );
        assert_eq!(state.turn(), 2);
        println!("mixed slots verified");
        return Ok(());
    }
    let dest = committed_mixed_package(digest, limits)?;
    let test = "invoke::slots::workflow::package::mixed::cold_restart_rebinds_mixed_slots_after_package_relocation";
    let child = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, dest.path())
        .output()?;
    assert!(
        child.status.success()
            && String::from_utf8_lossy(&child.stdout).contains("mixed slots verified"),
        "{child:?}"
    );
    // The synthetic checkpoint travels separately from the immutable model.
    if let Some(directory) = std::env::var_os("NXRT_TEST_COLD_RESTART_EXPORT") {
        let root = std::path::Path::new(&directory);
        fs::create_dir(root)?;
        for name in ["moved.nxrtpackage", "committed"] {
            fs::copy(dest.path().join(name), root.join(name))?;
        }
    }
    Ok(())
}

fn pack_resumable(root: &Path, archive: &Path) -> anyhow::Result<()> {
    let mut doc = manifest()?;
    doc["pipeline"]["workflow"]["slot_groups"]["coupled"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    fs::write(root.join("step.onnx"), bytes()?)?;
    save(root, &doc)?;
    pack(root, archive)
}

fn committed_mixed_package(
    digest: [u8; 32],
    limits: nxrt_engine::WorkflowStateFileLimits,
) -> anyhow::Result<tempfile::TempDir> {
    let source = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let path = dest.path().join("feedback.nxrtpackage");
    pack_resumable(source.path(), &path)?;
    source.close()?;
    let mut p = ManagedWorkflow::open_package(&path, None, options(Arc::default())?)?;
    let seed = p.initial_fields("carry", initial()?)?;
    let mut state = p.start(&[("carry", seed)])?;
    p.run_tensors(&mut state, feeds([1., 2.])?)?;
    let cut = p.checkpoint(&state)?;
    let target = dest.path().join("committed");
    let n = p.save_checkpoint(&cut, digest, &target, limits)?;
    let file = fs::read(&target)?;
    assert_eq!(file.len() as u64, n);
    assert!(
        p.save_checkpoint(
            &cut,
            digest,
            &target,
            nxrt_engine::WorkflowStateFileLimits {
                max_bytes: n - 1,
                ..limits
            }
        )
        .is_err()
    );
    assert_eq!(fs::read(&target)?, file);
    drop((cut, state, p));
    fs::rename(path, dest.path().join("moved.nxrtpackage"))?;
    Ok(dest)
}

#[test]
fn restore_budget_covers_bundle_fields_and_kv_scratch_before_reading() -> anyhow::Result<()> {
    let digest = [14; 32];
    let dir = committed_mixed_package(digest, Default::default())?;
    let file = fs::read(dir.path().join("committed"))?;
    let pages = pool(8)?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(pages.clone())).into(),
    );
    let p = ManagedWorkflow::open_package(&dir.path().join("moved.nxrtpackage"), None, opts)?;
    // Two 2-float fields, one 2-row page, and one live row of staging.
    let mut limits = nxrt_engine::WorkflowStateFileLimits {
        max_restore_slot_host_bytes: Some(16 + 32 + 16 - 1),
        ..Default::default()
    };
    let payload = u64::from_le_bytes(file[48..56].try_into()?);
    let mut inventory = file.as_slice();
    let estimate = p.estimate_checkpoint_restore(digest, &mut inventory, limits)?;
    assert_eq!(inventory.len() as u64, payload + 32);
    assert!(!estimate.fits_limit());
    assert_eq!(estimate.host.retained_bytes, 48);
    assert_eq!(estimate.host.scratch_bytes, 16);
    assert_eq!(
        estimate
            .groups
            .values()
            .map(|g| g.import_bytes)
            .sum::<u64>(),
        32
    );
    assert_eq!(pages.live_page_counts()?, (0, 0));
    assert!(
        p.estimate_checkpoint_restore([13; 32], &mut file.as_slice(), limits)
            .is_err()
    );
    let mut reader = file.as_slice();
    let err = p
        .read_checkpoint(digest, &mut reader, limits)
        .err()
        .unwrap();
    assert!(
        format!("{err:#}").contains("48 retained and 16 scratch"),
        "{err:#}"
    );
    assert_eq!(
        reader.len() as u64,
        u64::from_le_bytes(file[48..56].try_into()?) + 32
    );
    assert_eq!(pages.live_page_counts()?, (0, 0));
    limits.max_restore_slot_host_bytes = Some(64);
    let state = p.read_checkpoint(digest, &mut file.as_slice(), limits)?;
    assert_eq!(state.turn(), 1);
    assert_eq!(pages.live_page_counts()?, (1, 0));
    drop(state);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn kv_stream_failure_preserves_the_mixed_cut_and_never_retries_io() -> anyhow::Result<()> {
    struct FailOnce {
        remaining: usize,
        failed: bool,
    }
    impl std::io::Write for FailOnce {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            assert!(!self.failed, "must not retry a failed buffered write");
            if self.remaining == 0 {
                self.failed = true;
                return Err(std::io::Error::other("injected storage failure"));
            }
            let written = self.remaining.min(bytes.len());
            self.remaining -= written;
            Ok(written)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let digest = [9; 32];
    let limits = Default::default();
    let dir = committed_mixed_package(digest, limits)?;
    let file = fs::read(dir.path().join("committed"))?;
    assert_eq!(&file[..8], b"NXRTWS04");
    let pages = pool(8)?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(pages.clone())).into(),
    );
    let p = ManagedWorkflow::open_package(&dir.path().join("moved.nxrtpackage"), None, opts)?;
    let mut old = file.clone();
    old[..8].copy_from_slice(b"NXRTWS03");
    let mut reader = old.as_slice();
    let err = p
        .read_checkpoint(digest, &mut reader, limits)
        .err()
        .unwrap();
    assert!(err.to_string().contains("NXRTWS04"), "{err:#}");
    assert_eq!(reader.len(), old.len() - 8);
    let state = p.read_checkpoint(digest, &mut file.as_slice(), limits)?;
    let cut = p.checkpoint(&state)?;
    let live = pages.live_page_counts()?;
    // The KV slot is last. Fail one byte before the trailing checksum.
    let end = file.len() - 33;
    let mut writer = FailOnce {
        remaining: end,
        failed: false,
    };
    let error = p
        .write_checkpoint(&cut, digest, &mut writer, limits)
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        writer.failed
            && message.contains("history")
            && message.contains("injected storage failure"),
        "{message}"
    );
    let error = p
        .read_checkpoint(digest, &mut &file[..end], limits)
        .err()
        .unwrap();
    let message = format!("{error:#}");
    assert!(
        message.contains("history") && message.contains("read exact KV row 0"),
        "{message}"
    );
    assert_eq!(pages.live_page_counts()?, live);
    let mut retry = Vec::new();
    p.write_checkpoint(&cut, digest, &mut retry, limits)?;
    assert_eq!(
        retry, file,
        "rebinding from dense to paged preserves the whole file"
    );
    Ok(())
}

#[test]
fn resume_paged_package_into_one_contiguous_bank_preserves_the_committed_cut() -> anyhow::Result<()>
{
    resume_contiguous(cpu()?)
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires the Drift Metal plugin and bridge"]
fn resume_paged_package_on_metal_with_contiguous_history() -> anyhow::Result<()> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    resume_contiguous(ExecutionProviderOrder::new(crate::replica::metal()?))
}

fn resume_contiguous(providers: ExecutionProviderOrder) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("direct.nxrtpackage");
    pack_resumable(tempfile::tempdir()?.path(), &archive)?;
    let pages = pool(4)?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(pages.clone())).into(),
    );
    let mut source = ManagedWorkflow::open_package(&archive, None, opts)?;
    let mut oracle = ManagedWorkflow::open_package(&archive, None, options(Arc::default())?)?;
    let start = |p: &ManagedWorkflow| p.start(&[("carry", p.initial_fields("carry", initial()?)?)]);
    let mut state = start(&source)?;
    let mut reference = start(&oracle)?;
    for x in [[1., 2.], [3., 4.], [-4., 6.]] {
        source.run_tensors(&mut state, feeds(x)?)?;
        oracle.run_tensors(&mut reference, feeds(x)?)?;
    }
    compare_mixed_cut(&state, &reference, 3)?;
    let (bank, ledger) = contiguous(16, 256);
    let mut opts = options(Arc::default())?;
    opts.resources = providers.into();
    opts.owners.insert("history".into(), bank.owner().into());
    let mut dest = ManagedWorkflow::open_package(&archive, None, opts)?;
    // Three rows, two carry fields and the retained output still count.
    assert!(dest.plan_resume(&mut state, 71).is_err());
    let plan = dest.plan_resume(&mut state, 72)?;
    assert_eq!((plan.host_copy_bytes(), plan.kv_staging_bytes()), (72, 0));
    assert_eq!(ledger.used(Tier::Host), 0);
    drop(plan);

    let next = [2., -1.];
    let one = NonZeroUsize::MIN;
    let pending = source
        .attempt(&mut state, one, GenerationControl::new())?
        .advance_resumed(&mut dest, feeds(next)?, 72)?;
    assert_eq!(ledger.used(Tier::Host), 256);
    drop(pending);
    assert_eq!(ledger.used(Tier::Host), 0);
    compare_mixed_cut(&state, &reference, 3)?;
    let outputs = source
        .attempt(&mut state, one, GenerationControl::new())?
        .advance_resumed(&mut dest, feeds(next)?, 72)?
        .publish(one)?;
    let expected = oracle.run_tensors(&mut reference, feeds(next)?)?;
    close(
        &outputs[0]["result"].to_vec_f32()?,
        expected["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&state, &reference, 4)?;
    assert_eq!(pages.live_page_counts()?, (0, 0));
    assert!(source.fork(&state).is_err());
    drop(dest.fork(&state)?);

    // Return to the original page pool. Four live rows still cost 64 bytes
    // to copy, even when no intermediate Host tensor is needed.
    assert!(source.plan_resume(&mut state, 87).is_err());
    let plan = source.plan_resume(&mut state, 88)?;
    assert_eq!((plan.host_copy_bytes(), plan.kv_staging_bytes()), (88, 0));
    drop(plan);
    let last = [-2., 5.];
    let pending = dest
        .attempt(&mut state, one, GenerationControl::new())?
        .advance_resumed(&mut source, feeds(last)?, 88)?;
    drop(pending);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    assert_eq!(ledger.used(Tier::Host), 256);
    compare_mixed_cut(&state, &reference, 4)?;
    let outputs = dest
        .attempt(&mut state, one, GenerationControl::new())?
        .advance_resumed(&mut source, feeds(last)?, 88)?
        .publish(one)?;
    assert_eq!(ledger.used(Tier::Host), 0);
    let expected = oracle.run_tensors(&mut reference, feeds(last)?)?;
    close(
        &outputs[0]["result"].to_vec_f32()?,
        expected["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&state, &reference, 5)?;
    drop(state);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn checkpoint_fork_shares_local_owners_and_retries_a_full_destination() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let archive = dest.path().join("fork.nxrtpackage");
    pack_resumable(root.path(), &archive)?;
    let start = |p: &ManagedWorkflow| p.start(&[("carry", p.initial_fields("carry", initial()?)?)]);
    let pages = pool(8)?;
    let owner = KvOwner::with_store(16.try_into()?, Arc::new(pages.clone()));
    let carry = BundleOwner::new();
    let scope = ProcessorAllocationScope::standalone(4 * 1024 * 1024);
    let shared = || -> anyhow::Result<_> {
        let mut opts = options(Arc::default())?;
        opts.scope = scope.clone();
        opts.owners.insert("history".into(), owner.clone().into());
        opts.owners.insert("carry".into(), carry.clone().into());
        ManagedWorkflow::open_package(&archive, None, opts)
    };
    let saved = {
        let mut first = shared()?;
        let mut state = start(&first)?;
        first.run_tensors(&mut state, feeds([1., 2.])?)?;
        first.checkpoint(&state)?
    };
    let mut peer = shared()?;
    let fork = peer.plan_checkpoint_fork(&saved, 0)?;
    assert_eq!(fork.host_footprint()?.retained_bytes, 0);
    assert_eq!(
        fork.slot_group_transfers().next().unwrap()?.1.shared_slots,
        2
    );
    let mut sibling = fork.fork()?;
    assert_eq!(pages.live_page_counts()?, (1, 0));
    use nxrt_engine::managed::{ManagedWorkflowState, SlotScope};
    let retained = ManagedWorkflowState::slot_retention(&[&sibling], &[&saved], SlotScope::All)?;
    assert_eq!(retained.additional_bytes(), 0);
    assert_eq!(retained.combined.shared_bytes, retained.live.unique_bytes);

    let full = limited_pool(1, nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2))?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(full.clone())).into(),
    );
    let mut target = ManagedWorkflow::open_package(&archive, None, opts)?;
    let mut blocker = start(&target)?;
    target.run_tensors(&mut blocker, feeds([5., 6.])?)?;
    let plan = target.plan_checkpoint_fork(&saved, 40)?;
    assert_eq!(plan.host_copy_bytes(), 40);
    assert_eq!(plan.kv_staging_bytes(), 0);
    let (_, group) = plan.slot_group_estimates().next().unwrap()?;
    assert_eq!((group.bundle_copies, group.kv_row_loans), (1, 1));
    let error = plan.fork().err().unwrap();
    assert!(format!("{error:#}").contains("history"), "{error:#}");
    assert_eq!(full.live_page_counts()?, (1, 0));
    drop(blocker);
    let mut recovered = target.plan_checkpoint_fork(&saved, 40)?.fork()?;
    let separate = ManagedWorkflowState::slot_retention(
        &[&recovered],
        &[&saved],
        SlotScope::Group("coupled"),
    )?;
    assert_eq!(separate.additional_bytes(), retained.live.unique_bytes);
    assert_eq!(separate.combined.shared_bytes, 0);
    let both =
        ManagedWorkflowState::slot_retention(&[&recovered, &sibling], &[&saved], SlotScope::All)?;
    assert_eq!(both.additional_bytes(), 0);
    drop(saved);
    compare_mixed_cut(&recovered, &sibling, 1)?;
    let next = [3., 4.];
    let want = peer.run_tensors(&mut sibling, feeds(next)?)?;
    let got = target.run_tensors(&mut recovered, feeds(next)?)?;
    close(
        &got["result"].to_vec_f32()?,
        want["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&recovered, &sibling, 2)?;
    drop((recovered, sibling));
    assert_eq!(full.live_page_counts()?, (0, 0));
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn live_resume_shares_a_cut_and_retries_owner_migration() -> anyhow::Result<()> {
    live_resume(cpu()?)
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires the Drift Metal plugin and bridge"]
fn live_resume_from_cpu_through_metal_back_to_paged_rows() -> anyhow::Result<()> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    live_resume(ExecutionProviderOrder::new(crate::replica::metal()?))
}

fn live_resume(providers: ExecutionProviderOrder) -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let archive = dest.path().join("live.nxrtpackage");
    pack_resumable(root.path(), &archive)?;
    let pages = limited_pool(2, nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2))?;
    let history = KvOwner::with_store(16.try_into()?, Arc::new(pages.clone()));
    let carry = BundleOwner::new();
    let scope = ProcessorAllocationScope::standalone(4 * 1024 * 1024);
    let shared = || -> anyhow::Result<_> {
        let mut opts = options(Arc::default())?;
        opts.scope = scope.clone();
        opts.owners.insert("history".into(), history.clone().into());
        opts.owners.insert("carry".into(), carry.clone().into());
        Ok(opts)
    };
    let mut first = ManagedWorkflow::open_package(root.path(), None, shared()?)?;
    let mut opts = shared()?;
    opts.resources = providers.into();
    let mut second = ManagedWorkflow::open_package(&archive, None, opts)?;
    let mut oracle = ManagedWorkflow::open_package(&archive, None, options(Arc::default())?)?;
    let start = |p: &ManagedWorkflow| p.start(&[("carry", p.initial_fields("carry", initial()?)?)]);
    let mut state = start(&first)?;
    let mut reference = start(&oracle)?;
    let seed = [1., 2.];
    first.run_tensors(&mut state, feeds(seed)?)?;
    oracle.run_tensors(&mut reference, feeds(seed)?)?;
    let old = first.checkpoint(&state)?;
    assert!(second.plan_migration(&mut state, 100).is_err());
    let fork = first.fork(&state)?;
    use nxrt_engine::managed::{
        ManagedWorkflowState,
        SlotScope::{All, Group, Slot},
    };
    let shared = ManagedWorkflowState::slot_storage(&[&state, &fork], Slot("carry"))?;
    let coupled = ManagedWorkflowState::slot_storage(&[&state, &fork], Group("coupled"))?;
    assert_eq!(
        coupled,
        ManagedWorkflowState::slot_storage(&[&state, &fork], All)?
    );
    assert_eq!((coupled.logical_bytes, coupled.referenced_bytes), (64, 96));
    assert_eq!((coupled.unique_bytes, coupled.saved_bytes()), (48, 48));
    assert_eq!((coupled.unique_units, coupled.shared_units), (3, 3));
    assert_eq!((shared.logical_bytes, shared.unique_bytes), (32, 16));
    assert_eq!(shared.shared_units, 2);
    drop(fork);
    let plan = second.plan_resume(&mut state, 0)?;
    assert_eq!(plan.host_copy_bytes(), 0);
    assert_eq!(plan.migrated_slots().count(), 0);
    assert_eq!(plan.kv_staging_bytes(), 0);
    assert_eq!(
        plan.slot_group_transfers()
            .collect::<anyhow::Result<Vec<_>>>()?,
        [(
            "coupled",
            nxrt_engine::managed::SlotGroupTransfer {
                shared_slots: 2,
                shared_bytes: 32,
                ..Default::default()
            }
        )]
    );
    plan.install()?;
    assert_eq!(pages.live_page_counts()?, (1, 0));
    assert!(first.fork(&state).is_err());
    assert!(second.fork_for_replay(&state, &old).is_err());
    compare_mixed_cut(&state, &reference, 1)?;
    let input = [3., 4.];
    let got = second.run_tensors(&mut state, feeds(input)?)?;
    let want = oracle.run_tensors(&mut reference, feeds(input)?)?;
    close(
        &got["result"].to_vec_f32()?,
        want["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&state, &reference, 2)?;
    assert_eq!(pages.live_page_counts()?, (1, 1));
    drop((old, first));

    // Occupy the only destination page. The carry stages before the KV import.
    let full = limited_pool(1, nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2))?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(full.clone())).into(),
    );
    let mut blocked = ManagedWorkflow::open_package(&archive, None, opts)?;
    let mut blocker = start(&blocked)?;
    blocked.run_tensors(&mut blocker, feeds(seed)?)?;
    // Two pairs of two floats, two two-float fields and a retained output.
    let short = blocked.plan_resume(&mut state, 55).err().unwrap();
    assert!(
        short.to_string().contains("56 Host payload bytes"),
        "{short:#}"
    );
    let plan = blocked.plan_resume(&mut state, 56)?;
    assert_eq!(plan.kv_staging_bytes(), 0);
    assert_eq!(
        plan.slot_group_transfers()
            .collect::<anyhow::Result<Vec<_>>>()?,
        [(
            "coupled",
            nxrt_engine::managed::SlotGroupTransfer {
                migrated_slots: 2,
                host_copy_bytes: 48,
                kv_staging_bytes: 0,
                ..Default::default()
            }
        ),]
    );
    assert_eq!(
        plan.migrated_slots().collect::<Vec<_>>(),
        [("carry", 16), ("history", 32)]
    );
    let (name, group) = plan.slot_group_estimates().next().unwrap()?;
    assert_eq!(name, "coupled");
    assert_eq!((group.bundle_copies, group.kv_row_loans), (1, 1));
    assert_eq!(group.host.retained_bytes, 48);
    assert_eq!(group.host.scratch_bytes, 0);
    assert_eq!(plan.host_footprint()?.retained_bytes, 56);
    let error = plan.install().expect_err("full pool must reject import");
    assert!(format!("{error:#}").contains("history"), "{error:#}");
    assert_eq!(full.live_page_counts()?, (1, 0));
    compare_mixed_cut(&state, &reference, 2)?;
    drop(second.fork(&state)?);

    let rows = pool(4)?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(rows.clone())).into(),
    );
    let mut last = ManagedWorkflow::open_package(&archive, None, opts)?;
    last.plan_resume(&mut state, 56)?.install()?;
    drop(second);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    compare_mixed_cut(&state, &reference, 2)?;
    let next = [-4., 6.];
    let want = oracle.run_tensors(&mut reference, feeds(next)?)?;
    let got = last.run_tensors(&mut state, feeds(next)?)?;
    assert!(rows.invocation_bytes_read() > 0);
    close(
        &got["result"].to_vec_f32()?,
        want["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&state, &reference, 3)
}

#[test]
fn resume_waits_for_a_successful_turn_before_transferring_authority() -> anyhow::Result<()> {
    resume_attempt(cpu()?)
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires the Drift Metal plugin and bridge"]
fn metal_resume_can_be_cancelled_after_dispatch_then_retried_on_cpu() -> anyhow::Result<()> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    resume_attempt(ExecutionProviderOrder::new(crate::replica::metal()?))
}

fn resume_attempt(providers: ExecutionProviderOrder) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let archive = dir.path().join("attempt.nxrtpackage");
    pack_resumable(tempfile::tempdir()?.path(), &archive)?;
    let open = |pages: &PagedKvStore, order: ExecutionProviderOrder| {
        let mut opts = options(Arc::default())?;
        opts.resources = order.into();
        opts.owners.insert(
            "history".into(),
            KvOwner::with_store(opts.capacity, Arc::new(pages.clone())).into(),
        );
        ManagedWorkflow::open_package(&archive, None, opts)
    };
    let source_pages = pool(4)?;
    let mut source = open(&source_pages, cpu()?)?;
    let mut oracle = ManagedWorkflow::open_package(&archive, None, options(Arc::default())?)?;
    let seed = |p: &mut ManagedWorkflow| -> anyhow::Result<_> {
        let mut state = p.start(&[("carry", p.initial_fields("carry", initial()?)?)])?;
        p.run_tensors(&mut state, feeds([1., 2.])?)?;
        Ok(state)
    };
    let mut state = seed(&mut source)?;
    let mut reference = seed(&mut oracle)?;
    let old = source.checkpoint(&state)?;
    let one = NonZeroUsize::MIN;
    let x = [3., 4.];
    // A two-row page fits both the imported cut and its first forward.
    let spare = one_page()?;
    let mut fits = open(&spare, cpu()?)?;
    let pending = source
        .attempt(&mut state, one, GenerationControl::new())?
        .advance_resumed(&mut fits, feeds(x)?, 40)?;
    assert_eq!(spare.live_page_counts()?, (1, 0));
    drop(pending);
    assert_eq!(spare.live_page_counts()?, (0, 0));
    compare_mixed_cut(&state, &reference, 1)?;

    // A one-row page fits the import alone. The private forward must fail.
    let tight = one_row_pool()?;
    let mut blocked = open(&tight, cpu()?)?;
    let err = source
        .attempt(&mut state, one, GenerationControl::new())?
        .advance_resumed(&mut blocked, feeds(x)?, 40)
        .err()
        .unwrap();
    let reason = format!("{err:#}");
    assert!(
        reason.contains("invoke managed graph step") && reason.contains("need 1 pages, have 0"),
        "{reason}"
    );
    assert_eq!(tight.live_page_counts()?, (0, 0));
    compare_mixed_cut(&state, &reference, 1)?;

    let target_pages = pool(4)?;
    let mut target = open(&target_pages, providers)?;
    let control = GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |at| {
        if at == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let pending =
        source
            .attempt(&mut state, one, control)?
            .advance_resumed(&mut target, feeds(x)?, 40)?;
    let preview = pending.inspect(one, "result")?;
    assert_eq!(preview.bytes.len(), 8);
    let pair = std::array::from_fn(|i| {
        f32::from_ne_bytes(preview.bytes[4 * i..4 * i + 4].try_into().unwrap())
    });
    assert_eq!(target_pages.live_page_counts()?, (1, 0));
    let err = pending.publish(one).err().unwrap();
    assert!(err.is::<nxrt_engine::GenerationCancelled>(), "{err:#}");
    assert_eq!(target_pages.live_page_counts()?, (0, 0));
    drop(source.fork_for_replay(&state, &old)?);
    compare_mixed_cut(&state, &reference, 1)?;

    // Retry the same input explicitly on the original worker.
    let retry = source.run_tensors(&mut state, feeds(x)?)?;
    let expected = oracle.run_tensors(&mut reference, feeds(x)?)?;
    close(&retry["result"].to_vec_f32()?, pair);
    close(
        &retry["result"].to_vec_f32()?,
        expected["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&state, &reference, 2)?;
    drop(old);

    let next = [-4., 6.];
    let control = GenerationControl::new();
    let outputs = source
        .attempt(&mut state, one, control.clone())?
        .advance_resumed(&mut target, feeds(next)?, 56)?
        .publish(one)?;
    assert!(!control.cancel());
    assert_eq!(outputs.len(), 1);
    assert!(source.fork(&state).is_err());
    drop(target.fork(&state)?);
    assert_eq!(source_pages.live_page_counts()?, (0, 0));
    let expected = oracle.run_tensors(&mut reference, feeds(next)?)?;
    close(
        &outputs[0]["result"].to_vec_f32()?,
        expected["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&state, &reference, 3)?;
    drop(state);
    assert_eq!(target_pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn mixed_checkpoint_survives_projection_pressure_and_returns_to_rows() -> anyhow::Result<()> {
    round_trip_under_pressure(ExecutionProviderOrder::new(Arc::new(
        CpuExecutionProvider::for_ort_plugin()?,
    )))
}

#[test]
#[cfg(target_os = "macos")]
#[ignore = "requires a trusted Drift Metal plugin"]
fn mixed_checkpoint_survives_metal_pressure_and_returns_to_cpu() -> anyhow::Result<()> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    round_trip_under_pressure(ExecutionProviderOrder::new(crate::replica::metal()?))
}

// The checkpoint describes one logical cut. No page, execution plan or provider
// survives either change of owner.
fn round_trip_under_pressure(providers: ExecutionProviderOrder) -> anyhow::Result<()> {
    let digest = [42; 32];
    let limits = nxrt_engine::WorkflowStateFileLimits::default();
    let dir = committed_mixed_package(digest, limits)?;
    let archive = dir.path().join("moved.nxrtpackage");
    let first = fs::read(dir.path().join("committed"))?;
    let pages = limited_pool(2, nxrt_kv::LayerTensorConfig::with_widths(1, 2, 2))?;
    let mut opts = options(Arc::default())?;
    opts.resources = providers.into();
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(pages.clone())).into(),
    );
    let mut projected = ManagedWorkflow::open_package(&archive, None, opts)?;
    let mut head = projected.read_checkpoint(digest, &mut first.as_slice(), limits)?;
    let peer = projected.read_checkpoint(digest, &mut first.as_slice(), limits)?;
    assert_eq!(pages.live_page_counts()?, (2, 0));

    // The first writer can fill the free row without another page.
    // Keep it pinned so the next writer really needs a private tail.
    let mut longer = projected.fork(&head)?;
    let other = [8., -1.];
    let advanced = projected.run_tensors(&mut longer, feeds(other)?)?;
    close(&advanced["result"].to_vec_f32()?, second(other));
    assert_eq!(pages.live_page_counts()?, (2, 1));
    let x = [3., 4.];
    let failure = projected
        .run_tensors(&mut head, feeds(x)?)
        .err()
        .expect("no private page");
    assert!(
        format!("{failure:#}").contains("release a page"),
        "{failure:#}"
    );
    assert_eq!(pages.live_page_counts()?, (2, 1));
    for old in [&head, &peer] {
        assert_eq!(old.turn(), 1);
        for (_, value) in old.export_fields("carry")? {
            assert_eq!(value.to_vec_f32(), [1., 2.]);
        }
        let [k, v] = old.export_kv("history")?;
        assert_eq!(k.to_vec_f32(), [0., 0.]);
        assert_eq!(v.to_vec_f32(), [1., 2.]);
    }
    drop(peer);
    let output = projected.run_tensors(&mut head, feeds(x)?)?;
    close(&output["result"].to_vec_f32()?, second(x));
    assert_eq!(head.turn(), 2);
    assert_eq!(pages.live_page_counts()?, (2, 0));
    assert_eq!(
        longer.export_kv("history")?[1].to_vec_f32(),
        [1., 2., other[0], other[1]]
    );
    drop((advanced, longer));
    let mut saved = Vec::new();
    projected.write_checkpoint(&projected.checkpoint(&head)?, digest, &mut saved, limits)?;
    drop((output, head, projected));
    assert_eq!(pages.live_page_counts()?, (0, 0));

    let rows = pool(4)?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "history".into(),
        KvOwner::with_store(opts.capacity, Arc::new(rows.clone())).into(),
    );
    let mut cpu = ManagedWorkflow::open_package(&archive, None, opts)?;
    let mut restored = cpu.read_checkpoint(digest, &mut saved.as_slice(), limits)?;
    let mut dense = ManagedWorkflow::open_package(&archive, None, options(Arc::default())?)?;
    let mut reference = dense.read_checkpoint(digest, &mut first.as_slice(), limits)?;
    dense.run_tensors(&mut reference, feeds(x)?)?;
    compare_mixed_cut(&restored, &reference, 2)?;

    let next = [-4., 6.];
    let want = dense.run_tensors(&mut reference, feeds(next)?)?;
    let got = cpu.run_tensors(&mut restored, feeds(next)?)?;
    assert!(rows.invocation_bytes_read() > 0, "CPU must read paged rows");
    close(
        &got["result"].to_vec_f32()?,
        want["result"].to_vec_f32()?.try_into().unwrap(),
    );
    compare_mixed_cut(&restored, &reference, 3)
}

fn compare_mixed_cut(
    restored: &nxrt_engine::managed::ManagedWorkflowState,
    reference: &nxrt_engine::managed::ManagedWorkflowState,
    turn: u64,
) -> anyhow::Result<()> {
    assert_eq!(restored.turn(), turn);
    assert_eq!(reference.turn(), turn);
    for (got, want) in restored
        .export_kv("history")?
        .iter()
        .zip(reference.export_kv("history")?)
    {
        assert_eq!(got.to_vec_f32(), want.to_vec_f32());
    }
    let fields = restored.export_fields("carry")?;
    assert_eq!(fields.len(), 2);
    for ((name, got), (expected, want)) in fields.iter().zip(reference.export_fields("carry")?) {
        assert_eq!(name, &expected);
        close(&got.to_vec_f32(), want.to_vec_f32().try_into().unwrap());
    }
    Ok(())
}
