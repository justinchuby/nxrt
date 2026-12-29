//! One stochastic recurrence through named calls, slots and packaged execution.
use super::*;
use nxrt_engine::managed::WorkflowMoveError;
use nxrt_mobius::state::{BundleField, BundleSpec, RngDistribution};
use nxrt_session::state::{BundleOwner, FixedPoolAllocation, SlotRecovery};

fn source(schema: &str) -> anyhow::Result<Vec<u8>> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1000,
        max_inline_bytes: 4096,
    });
    let field = |name: &str| BundleField {
        name: name.into(),
        dtype: DataType::Float32,
        shape: vec![1.into()],
    };
    let state = g.bundle_input(
        "prior",
        BundleSpec {
            schema: schema.into(),
            fields: vec![
                field("sum"),
                field("last"),
                BundleField {
                    name: "rng".into(),
                    dtype: DataType::Uint32,
                    shape: vec![6.into()],
                },
            ],
        },
    )?;
    let x = g.input("x", DataType::Float32, vec![1.into()])?;
    let mut op = g.ops();
    let old = state.read(&mut op)?;
    let sum = op.add(&old[0], &x)?;
    let (draw, stream) = op.philox_draw(&old[2], &[4], RngDistribution::Raw)?;
    let next = state.replace(&mut op, &[("sum", &sum), ("last", &x), ("rng", &stream)])?;
    let sibling = state.replace(
        &mut op,
        &[("sum", &old[1]), ("last", &old[0]), ("rng", &old[2])],
    )?;
    g.output("score", &sum)?;
    g.bundle_output("next", &next)?;
    g.output("random", &draw)?;
    g.bundle_output("sibling", &sibling)?;
    Ok(nxrt_loader::encode_model(&nxrt_loader::Model::new(
        &g.finish()?,
    ))?)
}

fn open(bytes: &[u8], owner: &BundleOwner) -> anyhow::Result<InvocationSession> {
    let (g, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(bytes, ".", &Default::default())?;
    assert!(g.model_metadata_props.is_empty());
    Ok(InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("prior", owner.clone())],
    )?)
}

fn seed() -> anyhow::Result<Vec<(&'static str, Tensor)>> {
    Ok(vec![
        ("sum", Tensor::from_f32(&[1], &[2.])?),
        ("last", Tensor::from_f32(&[1], &[1.])?),
        ("rng", Tensor::zeros(DataType::Uint32, vec![6])?),
    ])
}

fn verify(fields: Vec<(String, Tensor)>, sum: f32, last: f32, counter: u32) {
    assert_eq!(
        fields.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        ["sum", "last", "rng"]
    );
    assert_eq!(fields[0].1.to_vec_f32(), [sum]);
    assert_eq!(fields[1].1.to_vec_f32(), [last]);
    assert_eq!(
        fields[2].1.as_bytes(),
        [counter, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
    );
}

#[test]
fn bundle_refusal_releases_earlier_fields_and_preserves_the_source() -> anyhow::Result<()> {
    let bytes = source("example.step.v1")?;
    let original = open(&bytes, &BundleOwner::new())?.initial_fields("prior", seed()?)?;
    let target = open(&bytes, &BundleOwner::new())?.shared_state_input("prior")?;
    let (allocator, _, memory) = staging_allocator(32)?;
    // The two scalar fields fit, but their 24-byte RNG sibling cannot.
    let held = allocator.zeros(DataType::Float32, vec![2])?;
    assert!(original.export_fields_in(&allocator).is_err());
    assert_eq!(memory.retained_bytes(), 0);
    assert!(
        target
            .plan_migration(&original)?
            .unwrap()
            .stage(&allocator)
            .is_err()
    );
    assert_eq!(memory.retained_bytes(), 0);
    assert!(target.zeroed_fields(&allocator).is_err());
    assert_eq!(memory.retained_bytes(), 0);
    verify(original.export_fields()?, 2., 1., 0);
    drop(held);
    memory.trim_idle(u64::MAX)?;

    verify(original.export_fields_in(&allocator)?, 2., 1., 0);
    memory.trim_idle(u64::MAX)?;
    let migrated = target
        .plan_migration(&original)?
        .unwrap()
        .stage(&allocator)?;
    target.validate(&migrated)?;
    verify(
        migrated.export_fields_in(&HostTensorAllocator::standalone())?,
        2.,
        1.,
        0,
    );
    drop(migrated);
    memory.trim_idle(u64::MAX)?;
    let zero = target.zeroed_fields(&allocator)?;
    verify(
        zero.export_fields_in(&HostTensorAllocator::standalone())?,
        0.,
        0.,
        0,
    );
    Ok(())
}

#[test]
fn named_bundle_authority_survives_teardown_and_branches() -> anyhow::Result<()> {
    let bytes = source("example.step.v1")?;
    let owner = BundleOwner::new();
    let mut a = open(&bytes, &owner)?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(
        InvocationSession::new(
            graph.clone(),
            weights.clone(),
            cpu()?,
            &[("x", owner.clone())]
        )
        .is_err()
    );
    assert!(
        InvocationSession::new(
            graph,
            weights,
            cpu()?,
            &[("prior", KvOwner::dense(8.try_into()?))]
        )
        .is_err()
    );
    let mut b = open(&bytes, &owner)?;
    let shared = a
        .shared_state_input("prior")?
        .intersect(b.shared_state_input("prior")?)?;
    assert_eq!(shared.bundle_spec().unwrap().schema, "example.step.v1");
    assert!(a.empty("prior").is_err());
    let mut swapped = seed()?;
    swapped.swap(0, 1);
    assert!(a.initial_fields("prior", swapped).is_err());
    let mut partial = seed()?;
    partial.pop();
    assert!(shared.initial_fields(partial).is_err());
    for t in [
        Tensor::zeros(DataType::Float32, vec![6])?,
        Tensor::zeros(DataType::Uint32, vec![1, 6])?,
    ] {
        let mut wrong = seed()?;
        wrong[2].1 = t;
        assert!(shared.initial_fields(wrong).is_err());
    }
    let start = shared.initial_fields(seed()?)?;
    assert!(start.export().is_err());
    assert!(start.history().is_err());
    let x = Tensor::from_f32(&[1], &[3.])?;
    let first = a.invoke(&[("x", &x)], &[("prior", &start)])?;
    drop(a);
    assert_eq!(first.tensor("score")?.to_vec_f32(), [5.]);
    assert_eq!(
        &first.tensor("random")?.as_bytes()[..4],
        &0x6627e8d5u32.to_le_bytes()
    );
    verify(first.state("sibling")?.export_fields()?, 1., 2., 0);
    let next = first.state("next")?.clone();
    drop(first);
    verify(next.export_fields()?, 5., 3., 1);
    let mut exported = next.export_fields()?;
    exported[0].1.unique_host_bytes_mut()?.fill(0);
    exported[2].1.unique_host_bytes_mut()?.fill(0);
    verify(next.export_fields()?, 5., 3., 1);
    let second = b.invoke(&[("x", &x)], &[("prior", &next)])?;
    let y = Tensor::from_f32(&[1], &[-4.])?;
    let fork = b.invoke(&[("x", &y)], &[("prior", &next)])?;
    verify(second.state("next")?.export_fields()?, 8., 3., 2);
    verify(fork.state("next")?.export_fields()?, 1., -4., 2);
    assert_eq!(
        second.tensor("random")?.as_bytes(),
        fork.tensor("random")?.as_bytes()
    );
    verify(start.export_fields()?, 2., 1., 0);
    for mut wrong in [
        open(&bytes, &BundleOwner::new())?,
        open(&source("example.step.v2")?, &owner)?,
    ] {
        assert!(wrong.invoke(&[("x", &x)], &[("prior", &next)]).is_err());
        assert!(
            shared
                .clone()
                .intersect(wrong.shared_state_input("prior")?)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn mixed_trajectory_retains_fixed_versions_at_whole_calls() -> anyhow::Result<()> {
    let bytes = source("example.step.v1")?;
    let session = open(&bytes, &BundleOwner::new())?;
    let start = session.initial_fields("prior", seed()?)?;
    let mut fixed = session.bind_slots(&[binding("carry", "prior", Some("next"))])?;
    let mut kv = pair(&KvOwner::dense(4.try_into()?))?.bind_slots(&PAIR)?;
    let head = StateSlots::start(&[
        ("carry", start),
        ("first", kv.session().empty("a")?),
        ("second", kv.session().empty("b")?),
    ])?;
    let x = Tensor::from_f32(&[1], &[3.])?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    let feeds = [("x", &x)];
    let base = head.pin()?;
    let reserve = || head.reserve(base.version());
    assert!(fixed.stage_append_chunk(reserve()?, &feeds).is_err());
    let pending = fixed.stage(reserve()?, &feeds)?.retain(2.try_into()?);
    assert_eq!(pending.cancellation().cancel(), WriteOutcome::Aborted);
    assert!(pending.publish(1.try_into()?).is_err());
    assert!(
        fixed
            .stage(reserve()?, &feeds)?
            .retain(2.try_into()?)
            .limit_snapshots(0)?
            .advance(&mut fixed, &feeds)
            .is_err()
    );
    assert_eq!(head.version()?, *base.version());
    let rolling = fixed
        .stage(reserve()?, &feeds)?
        .retain(3.try_into()?)
        .limit_snapshots(0)?
        .advance_replacing_tip(&mut fixed, &feeds)?
        .advance_replacing_tip(&mut fixed, &feeds)?;
    assert_eq!(rolling.retained_snapshots(), 0);
    assert_eq!(rolling.steps().get(), 3);
    assert_eq!(
        rolling.retained_steps().collect::<Vec<_>>(),
        [3.try_into()?]
    );
    assert_eq!(
        rolling.inspect(rolling.steps())?["score"]
            .as_tensor()
            .unwrap()
            .to_vec_f32(),
        [11.]
    );
    assert!(rolling.advance_replacing_tip(&mut fixed, &feeds).is_err());
    assert_eq!(head.version()?, *base.version());
    let attempt = fixed
        .stage(reserve()?, &feeds)?
        .retain(3.try_into()?)
        .advance(&mut kv, &[("x", &row)])?
        .advance(&mut fixed, &feeds)?;
    assert_eq!(
        attempt.recovery(2.try_into()?, "carry")?,
        SlotRecovery::Retained
    );
    assert_eq!(
        attempt.inspect(3.try_into()?)?["score"]
            .as_tensor()
            .unwrap()
            .to_vec_f32(),
        [8.]
    );
    // The fixed snapshot at step 1 is still needed by step 2.
    let bytes = attempt.slot_retention()?.additional_bytes();
    assert!(bytes > 0);
    assert_eq!(attempt.earliest_retained_within(bytes)?.get(), 1);
    assert_eq!(attempt.earliest_retained_within(bytes - 1)?.get(), 3);
    let attempt = attempt.retain_steps(|step| step.get() == 2)?;
    assert!(attempt.inspect(1.try_into()?).is_err());
    assert_eq!(attempt.retained_snapshots(), 1);
    assert_eq!(attempt.slot_retention()?.additional_bytes(), bytes);
    assert_eq!(attempt.earliest_retained_within(bytes)?.get(), 2);
    let cut = attempt.publish(2.try_into()?)?;
    let state = cut.state.get();
    verify(state.get("carry")?.export_fields()?, 5., 3., 1);
    for name in ["first", "second"] {
        assert_eq!(state.get(name)?.history()?.length, 1);
        assert_eq!(base.get().get(name)?.history()?.length, 0);
    }
    verify(base.get().get("carry")?.export_fields()?, 2., 1., 0);
    Ok(())
}

fn bundle_document() -> anyhow::Result<serde_json::Value> {
    Ok(serde_yaml::from_str(
        r#"
schema_version: v2
pipeline:
  workflow:
    inputs:
      x: {contract: {dtype: float32, shape: [1]}, role: {kind: opaque}, source: {kind: application, name: x}}
    outputs:
      total: {contract: {dtype: float32, shape: [1]}, role: tensor, stage: pre_adapter}
    components:
      step: {implementation: {kind: onnx, artifact: step.onnx}}
    slot_groups:
      history:
        recovery: {branch_access: allowed}
        binding:
          slots:
            carry:
              value_type: {domain: pkg.nxrt.state, name: TensorBundle}
              initializer: required
              bindings:
                step: {input: prior, successor: next}
    steps:
      - {kind: invoke, component: step, inputs: {x: x}, outputs: {score: result}}
      - {kind: emit, value: result, output: total, mode: replace}
"#,
    )?)
}

#[test]
fn application_empty_bundle_needs_no_kv_limit() -> anyhow::Result<()> {
    use nxrt_engine::application::{ApplicationSession, Argument, Inputs};
    let root = tempfile::tempdir()?;
    let graph = super::super::super::coordinates::features_graph(false, true)?;
    fs::write(
        root.path().join("step.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
    )?;
    let mut doc = bundle_document()?;
    let workflow = &mut doc["pipeline"]["workflow"];
    workflow["inputs"]["x"]["contract"]["shape"] = json!([3, 2]);
    workflow["outputs"]["total"]["contract"]["shape"] = json!([3, 2]);
    workflow["slot_groups"]["history"]["binding"]["slots"]["carry"]["initializer"] = json!("empty");
    workflow["steps"][0]["inputs"] = json!({"features":"x"});
    workflow["steps"][0]["outputs"] = json!({"also_visible":"result"});
    save(root.path(), &doc)?;
    let mut app = ApplicationSession::open(root.path(), Default::default())?;
    let frames = [1., 2., 3., 4., 5., 6.];
    let input = Argument::Tensor(Tensor::from_f32(&[3, 2], &frames)?);
    let out = app.run(Inputs::from([("x".into(), input)]))?;
    assert_eq!(out["total"].to_vec_f32(), frames);
    Ok(())
}

#[test]
fn moved_scan_package_starts_from_declared_zeros_and_forks_after_a_chunk() -> anyhow::Result<()> {
    use nxrt_mobius::builder::ScanAxis::Forward;
    let limits = Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    };
    let mut body = GraphBuilder::new(limits);
    let h = body.input("h", DataType::Float32, vec![1.into()])?;
    let frame = body.input("frame", DataType::Float32, vec![1.into()])?;
    let sum = body.ops().add(&h, &frame)?;
    body.output("updated", &sum)?;

    let mut g = GraphBuilder::new(limits);
    let carry = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.scan.v1".into(),
            fields: vec![BundleField {
                name: "sum".into(),
                dtype: DataType::Float32,
                shape: vec![1.into()],
            }],
        },
    )?;
    let x = g.input("x", DataType::Float32, vec![3.into(), 1.into()])?;
    let mut op = g.ops();
    let old = carry.read(&mut op)?;
    let scan = op.tensor_scan(&[&old[0]], &[(&x, Forward(0))], &[], body)?;
    let total = &scan.carried[0];
    let next = carry.replace(&mut op, &[("sum", total)])?;
    g.output("score", total)?;
    g.bundle_output("next", &next)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;

    let source_dir = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    fs::write(source_dir.path().join("step.onnx"), &bytes)?;
    let mut doc = bundle_document()?;
    let workflow = &mut doc["pipeline"]["workflow"];
    workflow["inputs"]["x"]["contract"]["shape"] = json!([3, 1]);
    workflow["slot_groups"]["history"]["binding"]["slots"]["carry"]["initializer"] = json!("zero");
    save(source_dir.path(), &doc)?;
    let zip = clean.path().join("scan.nxrtpackage");
    pack(source_dir.path(), &zip)?;
    source_dir.close()?;

    let owner = BundleOwner::new();
    let mut opts = options(Default::default())?;
    opts.owners.insert("carry".into(), owner.clone().into());
    let mut program = ManagedWorkflow::open_package(&zip, None, opts)?;
    let seed = || -> anyhow::Result<_> { Ok(vec![("sum", Tensor::from_f32(&[1], &[7.])?)]) };
    assert!(program.initial_fields("carry", seed()?).is_err());
    let raw = open(&bytes, &owner)?;
    let supplied = raw.initial_fields("prior", seed()?)?;
    assert!(program.start(&[("carry", supplied)]).is_err());
    let mut state = program.start(&[])?;
    let feeds = |values: [f32; 3]| -> anyhow::Result<nxrt_engine::PipelineTensors> {
        Ok([("x".into(), Value::from_slice_f32(&values, &[3, 1])?)]
            .into_iter()
            .collect())
    };
    let out = program.run_tensors(&mut state, feeds([1., 2., 3.])?)?;
    assert_eq!(out["total"].to_vec_f32()?, [6.]);
    let mut branch = program.fork(&state)?;
    program.run_tensors(&mut state, feeds([2., 2., 2.])?)?;
    program.run_tensors(&mut branch, feeds([-1., 0., -2.])?)?;
    assert_eq!(state.export_fields("carry")?[0].1.to_vec_f32(), [12.]);
    assert_eq!(branch.export_fields("carry")?[0].1.to_vec_f32(), [3.]);
    assert_eq!(
        program.start(&[])?.export_fields("carry")?[0]
            .1
            .to_vec_f32(),
        [0.]
    );

    let mut engine = generation::open(&zip)?;
    for (id, expected) in [("a", 6.), ("a", 12.), ("b", 6.)] {
        let turn =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_session_id(id)
                .with_input("x", Value::from_slice_f32(&[1., 2., 3.], &[3, 1])?);
        assert_eq!(
            engine.run_pipeline(turn)?["total"].to_vec_f32()?,
            [expected]
        );
    }
    Ok(())
}

#[test]
fn checkpoint_streams_validated_bundle_fields() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 32,
    });
    let n = g.symbol("frames")?;
    let prior = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.audio.v1".into(),
            fields: vec![
                BundleField {
                    name: "samples".into(),
                    dtype: DataType::Float32,
                    shape: vec![n],
                },
                BundleField {
                    name: "valid".into(),
                    dtype: DataType::Bool,
                    shape: vec![n],
                },
            ],
        },
    )?;
    let mut op = g.ops();
    let values = prior.read(&mut op)?;
    let next = prior.replace(&mut op, &[("samples", &values[0]), ("valid", &values[1])])?;
    g.bundle_output("next", &next)?;
    g.output("samples_out", &values[0])?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let session = open(&bytes, &BundleOwner::new())?;
    let target = session.shared_state_input("prior")?;
    let (allocator, ledger, memory) = staging_allocator(10)?;
    let mut payload = [0, 0, 128, 63, 0, 0, 0, 64, 1, 2, 9];
    let mut reader = payload.as_slice();
    let err = target
        .read_bundle_fields(&[&[2], &[3]], &allocator, &mut reader)
        .err()
        .unwrap();
    assert!(err.to_string().contains("extent"), "{err}");
    assert_eq!(reader, payload);
    assert!(target.check_bundle_shapes(&[&[2]]).is_err());
    assert!(target.check_bundle_shapes(&[&[2, 1], &[2]]).is_err());
    assert!(
        target
            .check_bundle_shapes(&[&[usize::MAX], &[usize::MAX]])
            .is_err()
    );

    let shapes: &[&[usize]] = &[&[2], &[2]];
    let err = target
        .read_bundle_fields(shapes, &allocator, &mut reader)
        .err()
        .unwrap();
    assert!(err.to_string().contains("valid"), "{err}");
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(ledger.used(Tier::Host), 0);

    payload[9] = 0;
    let mut reader = payload.as_slice();
    target.check_bundle_shapes(shapes)?;
    let value = target.read_bundle_fields(shapes, &allocator, &mut reader)?;
    assert_eq!(reader, &[9]);
    let mut output = Vec::new();
    value.write_bundle_fields(&mut output)?;
    assert_eq!(output, &payload[..10]);
    Ok(())
}

#[test]
fn checkpoint_streams_recurrence_and_rng_without_a_second_tensor_set() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("step.onnx"), source("example.step.v1")?)?;
    let mut doc = bundle_document()?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots", "version":"1"});
    save(dir.path(), &doc)?;
    let (allocator, ledger, memory) = staging_allocator(32)?;
    let mut opts = options(Arc::default())?;
    opts.allocator = allocator.clone();
    let program = ManagedWorkflow::open_package(dir.path(), None, opts)?;
    let original = program.initial_fields("carry", seed()?)?;
    let state = program.start(&[("carry", original.clone())])?;
    let checkpoint = program.checkpoint(&state)?;
    let digest = [29; 32];
    let limits = Default::default();
    let held = allocator.zeros(DataType::Float32, vec![8])?;
    assert!(
        state.export_fields("carry").is_err(),
        "an independent copy would exceed the grant"
    );
    let mut file = Vec::new();
    program.write_checkpoint(&checkpoint, digest, &mut file, limits)?;
    let payload = &file[file.len() - 32 - 32..file.len() - 32];
    let expected = seed()?
        .into_iter()
        .flat_map(|(_, t)| t.as_bytes().to_vec())
        .collect::<Vec<_>>();
    assert_eq!(payload, expected);
    drop(held);
    memory.trim_idle(u64::MAX)?;

    // A short final RNG field must release both earlier scalar allocations.
    let err = program
        .read_checkpoint(digest, &mut &file[..file.len() - 33], limits)
        .err()
        .unwrap();
    assert!(format!("{err:#}").contains("rng"), "{err:#}");
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(ledger.used(Tier::Host), 0);
    let restored = program.read_checkpoint(digest, &mut file.as_slice(), limits)?;
    assert_eq!(ledger.used(Tier::Host), 32);
    let mut retry = Vec::new();
    program.write_checkpoint(&program.checkpoint(&restored)?, digest, &mut retry, limits)?;
    assert_eq!(retry, file);
    verify(original.export_fields()?, 2., 1., 0);
    drop(restored);
    memory.trim_idle(u64::MAX)?;
    assert_eq!(ledger.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn moved_bundle_package_requires_a_seed_and_replays_the_selected_version() -> anyhow::Result<()> {
    let source_dir = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let bytes = source("example.step.v1")?;
    fs::write(source_dir.path().join("step.onnx"), &bytes)?;
    let doc = bundle_document()?;
    save(source_dir.path(), &doc)?;
    let zip = clean.path().join("step.nxrtpackage");
    pack(source_dir.path(), &zip)?;
    source_dir.close()?;

    let opts = || options(Arc::new(Mappings::default()));
    let mut program = ManagedWorkflow::open_package(&zip, None, opts()?)?;
    assert!(program.start(&[]).is_err());
    let initial = program.initial_fields("carry", seed()?)?;
    let mut state = program.start(&[("carry", initial.clone())])?;
    assert_eq!(state.export_bytes("carry")?, 32);
    assert!(state.export_bytes("missing").is_err());
    let feeds = |x| -> anyhow::Result<nxrt_engine::PipelineTensors> {
        Ok([("x".into(), Value::from_slice_f32(&[x], &[1])?)]
            .into_iter()
            .collect())
    };
    let out = program.run_tensors(&mut state, feeds(3.)?)?;
    assert_eq!(out["total"].to_vec_f32()?, [5.]);
    let mut fork = program.fork(&state)?;
    program.run_tensors(&mut state, feeds(2.)?)?;
    program.run_tensors(&mut fork, feeds(-3.)?)?;
    verify(state.export_fields("carry")?, 7., 2., 2);
    verify(fork.export_fields("carry")?, 2., -3., 2);
    verify(initial.export_fields()?, 2., 1., 0);

    let owner = BundleOwner::new();
    let mut raw = open(&bytes, &owner)?;
    let zero = raw
        .shared_state_input("prior")?
        .zeroed_fields(&HostTensorAllocator::standalone())?;
    verify(zero.export_fields()?, 0., 0., 0);
    let seed = raw.initial_fields("prior", seed()?)?;
    let x = Tensor::from_f32(&[1], &[3.])?;
    let out = raw.invoke(&[("x", &x)], &[("prior", &seed)])?;
    drop(raw);
    let handoff = out.state("next")?.clone();
    assert!(program.start(&[("carry", handoff.clone())]).is_err());
    let mut options = opts()?;
    options.owners.insert("carry".into(), owner.clone().into());
    let mut joined = ManagedWorkflow::open_package(&zip, None, options)?;
    let mut resumed = joined.start(&[("carry", handoff)])?;

    // Handoff needs no payload allocation. Only exports from that branch
    // and its children must now fit the receiving workflow's budget.
    let (receiving, _, memory) = staging_allocator(32)?;
    let mut options = opts()?;
    options.allocator = receiving.clone();
    options.owners.insert("carry".into(), owner.into());
    let destination = ManagedWorkflow::open_package(&zip, None, options)?;
    let mut transferred = joined.fork(&resumed)?;
    let held = receiving.zeros(DataType::Float32, vec![2])?;
    let plan = destination.plan_handoff(&mut transferred)?;
    assert_eq!(plan.host_copy_bytes(), 0);
    plan.install()?;
    assert!(transferred.export_fields("carry").is_err());
    let child = destination.fork(&transferred)?;
    assert!(child.export_fields("carry").is_err());
    assert_eq!(transferred.turn(), 0);
    verify(resumed.export_fields("carry")?, 5., 3., 1);
    drop(held);
    memory.trim_idle(u64::MAX)?;
    let fields = child.export_fields("carry")?;
    for (_, tensor) in &fields {
        assert!(Arc::ptr_eq(
            tensor.host_tensor_allocator()?.provider(),
            receiving.provider()
        ));
    }
    verify(fields, 5., 3., 1);
    joined.run_tensors(&mut resumed, feeds(2.)?)?;
    verify(resumed.export_fields("carry")?, 7., 2., 2);
    Ok(())
}

#[test]
fn dynamic_philox_replays_across_sessions_and_shape_changes() -> anyhow::Result<()> {
    use nxrt_mobius::state::{PhiloxSeed, RngState};
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 512,
        max_inline_bytes: 4096,
    });
    let stream = g.rng_input("prior")?;
    let n = g.symbol("n")?;
    let like = g.input("like", DataType::Float32, vec![n])?;
    let (draw, next) = g
        .ops()
        .rng_draw_like(&stream, &like, RngDistribution::Raw)?;
    g.output("draw", &draw)?;
    g.rng_output("next", &next)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let owner = BundleOwner::new();
    let mut first = open(&bytes, &owner)?;
    assert!(first.empty("prior").is_err());
    let words = PhiloxSeed::new(0).root();
    let seed = Tensor::from_raw(
        DataType::Uint32,
        vec![6],
        &words.map(u32::to_le_bytes).concat(),
    )?;
    let start = first.initial_fields("prior", vec![(RngState::FIELD, seed)])?;
    let shape = |n| Tensor::zeros(DataType::Float32, vec![n]);
    let four = first.invoke(&[("like", &shape(4)?)], &[("prior", &start)])?;
    drop(first);
    let mut second = open(&bytes, &owner)?;
    let empty = second.invoke(&[("like", &shape(0)?)], &[("prior", four.state("next")?)])?;
    assert_eq!(empty.tensor("draw")?.shape, [0]);
    let one = second.invoke(&[("like", &shape(1)?)], &[("prior", empty.state("next")?)])?;
    let five = second.invoke(&[("like", &shape(5)?)], &[("prior", &start)])?;
    let expected = [
        0x6627e8d5u32,
        0xe169c58d,
        0xbc57ac4c,
        0x9b00dbd8,
        0xf8e4cca4,
    ]
    .map(u32::to_le_bytes)
    .concat();
    assert_eq!(four.tensor("draw")?.as_bytes(), &expected[..16]);
    assert_eq!(one.tensor("draw")?.as_bytes(), &expected[16..]);
    assert_eq!(five.tensor("draw")?.as_bytes(), expected);
    for (state, counter) in [
        (&start, 0u32),
        (four.state("next")?, 1),
        (empty.state("next")?, 1),
        (one.state("next")?, 2),
        (five.state("next")?, 2),
    ] {
        assert_eq!(state.export_bytes()?, 6 * 4);
        let fields = state.export_fields()?;
        assert_eq!(fields[0].0, RngState::FIELD);
        assert_eq!(
            fields[0].1.as_bytes(),
            [counter, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
        );
    }
    Ok(())
}

#[test]
fn explicit_stream_cannot_hide_a_second_advancing_generator() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 512,
        max_inline_bytes: 4096,
    });
    let stream = g.rng_input("prior")?;
    let (sample, next) = g.ops().rng_draw(&stream, &[4], RngDistribution::Uniform)?;
    let hidden = g.ops().onnx(
        "RandomUniformLike",
        &[(&sample).into()],
        &[("seed", nxrt_ir::Attribute::Float(7.))],
    )?;
    g.output("hidden", &hidden)?;
    g.rng_output("next", &next)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let err = open(&bytes, &BundleOwner::new())
        .err()
        .expect("a seed cannot rewind an implicit cursor on cancellation");
    assert!(err.to_string().contains("implicit node state"), "{err:#}");
    assert!(err.to_string().contains("explicit state ports"), "{err:#}");
    Ok(())
}

fn fixed_pair_graph() -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 12,
        max_inline_bytes: 0,
    });
    let spec = BundleSpec {
        schema: "scalar.v1".into(),
        fields: vec![BundleField {
            name: "sum".into(),
            dtype: DataType::Float32,
            shape: vec![1.into()],
        }],
    };
    let left = g.bundle_input("prior", spec.clone())?;
    let right = g.bundle_input("other", spec)?;
    let x = g.input("x", DataType::Float32, vec![1.into()])?;
    let mut op = g.ops();
    let a = left.read(&mut op)?;
    let b = right.read(&mut op)?;
    let sum = op.add(&a[0], &x)?;
    let second = op.add(&b[0], &x)?;
    let next = left.replace(&mut op, &[("sum", &sum)])?;
    let sibling = right.replace(&mut op, &[("sum", &second)])?;
    g.bundle_output("updated", &sibling)?;
    g.output("score", &sum)?;
    g.bundle_output("next", &next)?;
    Ok(g.finish()?)
}

fn fixed_resources(
    order: nxrt_session::ExecutionProviderOrder,
    device_inputs: usize,
    host: HostTensorAllocator,
) -> nxrt_session::SessionResources {
    pool_resources(order, device_inputs, host, FixedPoolAllocation::Eager)
}

fn pool_resources(
    order: nxrt_session::ExecutionProviderOrder,
    device_inputs: usize,
    host: HostTensorAllocator,
    allocation: FixedPoolAllocation,
) -> nxrt_session::SessionResources {
    use nxrt_ep_api::state_region::FeedbackCapacity;
    use nxrt_session::state::ResidentTransferLimits;
    nxrt_session::SessionResources::from(order).fixed_bundle_feedback(
        allocation,
        FeedbackCapacity {
            banks: 2,
            lanes: 1,
            max_buffer_bytes: 24,
        },
        ResidentTransferLimits {
            host_staging: 12,
            device_inputs,
        },
        host,
    )
}

#[test]
fn fixed_reuse_requires_every_root_even_with_the_same_owner() -> anyhow::Result<()> {
    let counter = crate::negotiation::fixed::Counter::default();
    let resources = fixed_resources(counter.order()?, 12, HostTensorAllocator::standalone());
    let owner = BundleOwner::new();
    let mut call = InvocationSession::new(
        fixed_pair_graph()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        resources,
        &[("other", owner.clone()), ("prior", owner)],
    )?;
    let scalar = |n| Tensor::from_f32(&[1], &[n]);
    let a = call.initial_fields("prior", vec![("sum", scalar(1.)?)])?;
    let b = call.initial_fields("other", vec![("sum", scalar(10.)?)])?;
    let x = scalar(2.)?;
    let first = call.invoke(&[("x", &x)], &[("other", &b), ("prior", &a)])?;
    let second = call.invoke(
        &[("x", &x)],
        &[("prior", first.state("next")?), ("other", &b)],
    )?;
    assert_eq!(second.tensor("score")?.to_vec_f32(), [5.]);
    assert_eq!(
        second.state("updated")?.export_fields()?[0].1.to_vec_f32(),
        [12.]
    );
    assert_eq!(counter.seeds.load(Ordering::Relaxed), 2);
    Ok(())
}

#[test]
fn fixed_package_maps_reversed_successors_and_retries_a_failed_readback() -> anyhow::Result<()> {
    run_fixed_package(false, FixedPoolAllocation::Eager)
}

#[test]
fn fixed_package_switches_components_by_logical_slot_without_host_staging() -> anyhow::Result<()> {
    run_fixed_package(true, FixedPoolAllocation::Eager)
}

#[test]
fn fixed_package_defers_all_pools_until_invoked_and_retries_first_bind() -> anyhow::Result<()> {
    run_fixed_package(true, FixedPoolAllocation::OnDemand)
}

#[test]
fn scoped_package_releases_before_switch_and_retries_from_the_published_cut() -> anyhow::Result<()>
{
    run_fixed_package(true, FixedPoolAllocation::Scoped)?;
    run_fixed_package(false, FixedPoolAllocation::Scoped)
}

fn fixed_pair_package(switched: bool) -> anyhow::Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    let dst = tempfile::tempdir()?;
    let zip = dst.path().join("pair.nxrtpackage");
    fs::write(
        root.path().join("step.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&fixed_pair_graph()?))?,
    )?;
    let mut doc = bundle_document()?;
    let slots = &mut doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"];
    slots["aux"] = slots["carry"].clone();
    slots["aux"]["bindings"]["step"] = json!({"input":"other","successor":"updated"});
    if switched {
        slots["carry"]["bindings"]["peer"] = json!({"input":"other","successor":"updated"});
        slots["aux"]["bindings"]["peer"] = json!({"input":"prior","successor":"next"});
        fs::copy(root.path().join("step.onnx"), root.path().join("peer.onnx"))?;
        doc["pipeline"]["workflow"]["components"]["peer"] =
            json!({"implementation":{"kind":"onnx","artifact":"peer.onnx"}});
    }
    let second = if switched { "peer" } else { "step" };
    // Consume the ordinary result while the private pair stays on Device.
    doc["pipeline"]["workflow"]["steps"] = json!([
        {"kind":"invoke","component":"step","inputs":{"x":"x"},"outputs":{"score":"mid"}},
        {"kind":"invoke","component":second,"inputs":{"x":"mid"},"outputs":{"score":"result"}},
        {"kind":"emit","value":"result","output":"total","mode":"replace"}
    ]);
    save(root.path(), &doc)?;
    pack(root.path(), &zip)?;
    root.close()?;
    Ok(dst)
}

fn run_fixed_package(switched: bool, allocation: FixedPoolAllocation) -> anyhow::Result<()> {
    use crate::negotiation::fixed::Counter;
    let dst = fixed_pair_package(switched)?;
    let zip = dst.path().join("pair.nxrtpackage");
    let counter = Counter::default();
    let open = |order, device_inputs| -> anyhow::Result<_> {
        let mut opts = options(Arc::new(Mappings::default()))?;
        opts.resources = pool_resources(order, device_inputs, opts.allocator.clone(), allocation);
        ManagedWorkflow::open_package(&zip, None, opts)
    };
    for (order, limit, reason) in [
        (cpu()?, 12, "no fixed bundle compiler"),
        (Counter::default().order()?, 11, "12 new Device input bytes"),
    ] {
        let err = open(order, limit).err().unwrap();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
    }
    let count = if switched { 2 } else { 1 };
    let deferred = allocation != FixedPoolAllocation::Eager;
    if deferred {
        counter.no_factory.store(true, Ordering::Relaxed);
        let err = open(counter.order()?, 12).err().unwrap();
        assert!(
            format!("{err:#}").contains("no on-demand movable feedback factory"),
            "{err:#}"
        );
        counter.no_factory.store(false, Ordering::Relaxed);
    }
    let mut program = open(counter.order()?, 12)?;
    let binds_before_park = if deferred { count + 1 } else { 0 };
    assert_eq!(
        counter.prepared.load(Ordering::Relaxed),
        if deferred { count } else { 0 }
    );
    assert_eq!(
        counter.eager.load(Ordering::Relaxed),
        if deferred { 0 } else { count }
    );
    assert_eq!(counter.rebinds.load(Ordering::Relaxed), 0);
    let seed = |name, n| program.initial_fields(name, vec![("sum", Tensor::from_f32(&[1], &[n])?)]);
    let mut state = program.start(&[("carry", seed("carry", 1.)?), ("aux", seed("aux", 10.)?)])?;
    let feeds = || -> anyhow::Result<nxrt_engine::PipelineTensors> {
        Ok([("x".into(), Value::from_slice_f32(&[2.], &[1])?)]
            .into_iter()
            .collect())
    };
    if deferred {
        assert!(program.park_fixed_feedback().is_empty());
        counter.refuse_bind.store(1, Ordering::Relaxed);
        let err = program.run_tensors(&mut state, feeds()?).err().unwrap();
        assert!(
            format!("{err:#}").contains("pool funding refused"),
            "{err:#}"
        );
        assert_eq!(state.turn(), 0);
        assert_eq!(counter.seeds.load(Ordering::Relaxed), 0);
        assert_eq!(counter.stages.load(Ordering::Relaxed), 0);
        assert!(program.park_fixed_feedback().is_empty());
        // Retain the original factory even if an individual kernel
        // cannot issue another one.
        counter.no_factory.store(true, Ordering::Relaxed);
    }
    if allocation == FixedPoolAllocation::Scoped {
        // A failed intermediate read must not wake the next component.
        counter.fail.store(true, Ordering::Relaxed);
        let err = program.run_tensors(&mut state, feeds()?).err().unwrap();
        assert!(
            format!("{err:#}").contains("second field transfer failed"),
            "{err:#}"
        );
        assert_eq!(counter.rebinds.load(Ordering::Relaxed), 2);
        assert_eq!(state.turn(), 0);
        assert_eq!(state.export_fields("carry")?[0].1.to_vec_f32(), [1.]);
        assert_eq!(state.export_fields("aux")?[0].1.to_vec_f32(), [10.]);
        assert!(program.park_fixed_feedback().is_empty());

        for expected in if switched { [15., 25.] } else { [6., 16.] } {
            let out = program.run_tensors(&mut state, feeds()?)?;
            assert_eq!(out["total"].to_vec_f32()?, [expected]);
            assert!(program.park_fixed_feedback().is_empty());
        }
        // One bind, seed and read per contiguous chain, including
        // the failed read. No peer may extend a scoped bank's lifetime.
        assert_eq!(counter.rebinds.load(Ordering::Relaxed), 2 * count + 2);
        assert_eq!(counter.seeds.load(Ordering::Relaxed), 2 * count + 1);
        assert_eq!(counter.reads.load(Ordering::Relaxed), 2 * count + 1);
        assert_eq!(counter.offers.load(Ordering::Relaxed), 0);
        if switched {
            let second = counter.rebinds.load(Ordering::Relaxed) + 2;
            counter.refuse_bind.store(second, Ordering::Relaxed);
            let err = program.run_tensors(&mut state, feeds()?).err().unwrap();
            assert!(
                format!("{err:#}").contains("pool funding refused"),
                "{err:#}"
            );
            assert_eq!(state.turn(), 2);
            assert_eq!(state.export_fields("carry")?[0].1.to_vec_f32(), [16.]);
            assert_eq!(state.export_fields("aux")?[0].1.to_vec_f32(), [25.]);
            let out = program.run_tensors(&mut state, feeds()?)?;
            assert_eq!(out["total"].to_vec_f32()?, [45.]);
            assert_eq!(state.turn(), 3);
        }
        return Ok(());
    }
    for expected in if switched { [15., 25.] } else { [6., 16.] } {
        let out = program.run_tensors(&mut state, feeds()?)?;
        assert_eq!(out["total"].to_vec_f32()?, [expected]);
    }
    // Reversing slot order at both the component and turn boundaries
    // costs no new seed while the complete cut is still available.
    assert_eq!(counter.seeds.load(Ordering::Relaxed), 1);
    assert_eq!(counter.stages.load(Ordering::Relaxed), 4);
    assert_eq!(counter.reads.load(Ordering::Relaxed), 2);
    counter.fail.store(true, Ordering::Relaxed);
    let err = program.run_tensors(&mut state, feeds()?).err().unwrap();
    assert!(
        format!("{err:#}").contains("second field transfer failed"),
        "{err:#}"
    );
    assert_eq!(state.export_fields("carry")?[0].1.to_vec_f32(), [16.]);
    assert_eq!(state.export_fields("aux")?[0].1.to_vec_f32(), [25.]);
    let out = program.run_tensors(&mut state, feeds()?)?;
    assert_eq!(
        out["total"].to_vec_f32()?,
        [if switched { 45. } else { 36. }]
    );
    assert_eq!(state.export_fields("carry")?[0].1.to_vec_f32(), [36.]);
    assert_eq!(state.export_fields("aux")?[0].1.to_vec_f32(), [45.]);
    // The failed final forward displaced the previous replica. Only
    // retry needs a new upload, from the unchanged published cut.
    assert_eq!(counter.seeds.load(Ordering::Relaxed), 2);
    assert_eq!(
        counter.offers.load(Ordering::Relaxed),
        if switched { 6 } else { 0 }
    );
    assert_eq!(counter.reads.load(Ordering::Relaxed), 4);
    assert_eq!(counter.stages.load(Ordering::Relaxed), 8);

    assert_eq!(counter.rebinds.load(Ordering::Relaxed), binds_before_park);
    let pools = program.park_fixed_feedback();
    assert_eq!(pools.len(), count);
    assert_eq!(pools["step"].bank_bytes, 16);
    assert!(program.park_fixed_feedback().is_empty());
    // Fail the last binding. A partial private chain never reaches
    // workflow publication, and retry only provisions missing pools.
    counter
        .refuse_bind
        .store(binds_before_park + count, Ordering::Relaxed);
    let turn = state.turn();
    let err = program.run_tensors(&mut state, feeds()?).err().unwrap();
    assert!(
        format!("{err:#}").contains("pool funding refused"),
        "{err:#}"
    );
    assert_eq!(state.turn(), turn);
    assert_eq!(state.export_fields("carry")?[0].1.to_vec_f32(), [36.]);
    assert_eq!(state.export_fields("aux")?[0].1.to_vec_f32(), [45.]);
    assert_eq!(
        counter.stages.load(Ordering::Relaxed),
        8 + usize::from(switched)
    );
    assert_eq!(counter.reads.load(Ordering::Relaxed), 4);
    let out = program.run_tensors(&mut state, feeds()?)?;
    assert_eq!(
        out["total"].to_vec_f32()?,
        [if switched { 85. } else { 76. }]
    );
    assert_eq!(state.turn(), turn + 1);
    assert_eq!(
        counter.rebinds.load(Ordering::Relaxed),
        binds_before_park + count + 1
    );
    assert_eq!(counter.reads.load(Ordering::Relaxed), 5);
    Ok(())
}

#[test]
fn fixed_checkpoint_selection_reuses_only_the_exact_device_pair() -> anyhow::Result<()> {
    use crate::negotiation::fixed::Counter;
    let dst = fixed_pair_package(true)?;
    for displaced in [false, true] {
        let counter = Counter::default();
        let mut opts = options(Arc::new(Mappings::default()))?;
        opts.resources = fixed_resources(counter.order()?, 12, opts.allocator.clone());
        let mut p =
            ManagedWorkflow::open_package(&dst.path().join("pair.nxrtpackage"), None, opts)?;
        let seed = |name, n| p.initial_fields(name, vec![("sum", Tensor::from_f32(&[1], &[n])?)]);
        let mut parent = p.start(&[("carry", seed("carry", 1.)?), ("aux", seed("aux", 10.)?)])?;
        let feeds = || -> anyhow::Result<nxrt_engine::PipelineTensors> {
            Ok([("x".into(), Value::from_slice_f32(&[2.], &[1])?)]
                .into_iter()
                .collect())
        };
        let mut trial = p.fork_for_promotion(&parent)?;
        let output = p.run_tensors(&mut trial, feeds()?)?;
        assert_eq!(output["total"].to_vec_f32()?, [15.]);
        let selected = if displaced {
            let pin = p.checkpoint(&trial)?;
            p.run_tensors(&mut trial, feeds()?)?;
            pin
        } else {
            trial
                .into_checkpoint()
                .map_err(WorkflowMoveError::into_error)?
        };
        let traffic = || {
            [
                counter.seeds.load(Ordering::Relaxed),
                counter.stages.load(Ordering::Relaxed),
                counter.reads.load(Ordering::Relaxed),
                counter.offers.load(Ordering::Relaxed),
            ]
        };
        let before = traffic();
        p.promote_checkpoint(&mut parent, selected)
            .map_err(WorkflowMoveError::into_error)?;
        assert_eq!(parent.turn(), 1);
        assert_eq!(traffic(), before);
        let output = p.run_tensors(&mut parent, feeds()?)?;
        assert_eq!(output["total"].to_vec_f32()?, [25.]);
        assert_eq!(traffic()[0], 1 + usize::from(displaced));
        assert_eq!(traffic()[1], before[1] + 2);
        assert_eq!(traffic()[2], before[2] + 1);
        assert_eq!(parent.export_fields("carry")?[0].1.to_vec_f32(), [16.]);
        assert_eq!(parent.export_fields("aux")?[0].1.to_vec_f32(), [25.]);
    }
    Ok(())
}

#[test]
fn private_slot_frame_flushes_at_consumer_changes_and_discards_failed_chains() -> anyhow::Result<()>
{
    use nxrt_session::state::{SlotBinding, SlotFrame, StateSlots};
    let counter = crate::negotiation::fixed::Counter::default();
    let owners = [("prior", BundleOwner::new()), ("other", BundleOwner::new())];
    let bind = |resources| -> anyhow::Result<_> {
        Ok(InvocationSession::new(
            fixed_pair_graph()?,
            Arc::new(nxrt_loader::WeightStore::new()),
            resources,
            &owners,
        )?
        .bind_slots(&[
            SlotBinding {
                slot: "b",
                input: "other",
                successor: Some("updated"),
            },
            SlotBinding {
                slot: "a",
                input: "prior",
                successor: Some("next"),
            },
        ])?)
    };
    let device = bind(fixed_resources(
        counter.order()?,
        12,
        HostTensorAllocator::standalone(),
    ))?;
    let cpu = bind(cpu()?.into())?;
    let seed = |name, n| -> anyhow::Result<_> {
        Ok(cpu
            .session()
            .initial_fields(name, vec![("sum", Tensor::from_f32(&[1], &[n])?)])?)
    };
    let base = Arc::new(StateSlots::new(&[
        ("a", seed("prior", 1.)?),
        ("b", seed("other", 10.)?),
    ])?);
    let mut components = BTreeMap::from([("device".into(), device), ("host".into(), cpu)]);
    let x = Tensor::from_f32(&[1], &[2.])?;
    let feeds = [("x", &x)];
    let start = SlotFrame::new(&mut components, base.clone());
    let (one, _) = start.apply("device", &feeds)?;
    let (two, _) = one.apply("device", &feeds)?;
    assert_eq!(counter.reads.load(Ordering::Relaxed), 0);
    assert!(two.apply("device", &[("unknown", &x)]).is_err());
    assert_eq!(counter.reads.load(Ordering::Relaxed), 0);
    let mut active = SlotFrame::new(&mut components, base.clone());
    for (name, expected, reads) in [
        ("device", 3., 0),
        ("device", 5., 0),
        ("host", 7., 1),
        ("device", 9., 1),
    ] {
        let (next, outputs) = active.apply(name, &feeds)?;
        assert_eq!(
            outputs["score"].as_tensor().unwrap().to_vec_f32(),
            [expected]
        );
        assert_eq!(counter.reads.load(Ordering::Relaxed), reads);
        active = next;
    }
    let cut = active.finish()?;
    assert_eq!(counter.reads.load(Ordering::Relaxed), 2);
    assert_eq!(counter.seeds.load(Ordering::Relaxed), 3);
    assert_eq!(cut.get("b")?.export_fields()?[0].1.to_vec_f32(), [18.]);
    assert_eq!(base.get("b")?.export_fields()?[0].1.to_vec_f32(), [10.]);
    Ok(())
}

fn fixed_frame_group(
    pool: &crate::negotiation::fixed::Counter,
    other: &crate::negotiation::fixed::Counter,
    limited: HostTensorAllocator,
) -> anyhow::Result<(
    BTreeMap<String, nxrt_session::state::BoundInvocation>,
    Arc<nxrt_session::state::StateSlots>,
)> {
    use crate::negotiation::fixed::Counter;
    use nxrt_session::state::{SlotBinding, StateSlots};
    let owner = BundleOwner::new();
    let prepare =
        |ep: &Counter, second: &str, right: &BundleOwner, host, allocation| -> anyhow::Result<_> {
            Ok(InvocationSession::new(
                fixed_pair_graph()?,
                Arc::new(nxrt_loader::WeightStore::new()),
                pool_resources(ep.order()?, 12, host, allocation),
                &[("prior", owner.clone()), ("other", right.clone())],
            )?
            .bind_slots(&[
                SlotBinding {
                    slot: "a",
                    input: "prior",
                    successor: Some("next"),
                },
                SlotBinding {
                    slot: second,
                    input: "other",
                    successor: Some("updated"),
                },
            ])?)
        };
    let bind =
        |ep, second, right, host| prepare(ep, second, right, host, FixedPoolAllocation::Eager);
    let host = HostTensorAllocator::standalone();
    let source = bind(pool, "b", &owner, host.clone())?;
    let seed = |n| -> anyhow::Result<_> {
        Ok(source
            .session()
            .initial_fields("prior", vec![("sum", Tensor::from_f32(&[1], &[n])?)])?)
    };
    let base = Arc::new(StateSlots::new(&[
        ("a", seed(1.)?),
        ("b", seed(10.)?),
        ("c", seed(100.)?),
    ])?);
    let components = BTreeMap::from([
        ("src".into(), source),
        (
            "scoped".into(),
            prepare(pool, "b", &owner, host.clone(), FixedPoolAllocation::Scoped)?,
        ),
        (
            "foreign_scoped".into(),
            prepare(
                pool,
                "b",
                &BundleOwner::new(),
                host.clone(),
                FixedPoolAllocation::Scoped,
            )?,
        ),
        ("peer".into(), bind(pool, "b", &owner, host.clone())?),
        (
            "foreign".into(),
            bind(pool, "b", &BundleOwner::new(), host.clone())?,
        ),
        ("limited".into(), bind(pool, "b", &owner, limited)?),
        ("overlap".into(), bind(pool, "c", &owner, host.clone())?),
        ("decline".into(), bind(other, "b", &owner, host)?),
    ]);
    Ok((components, base))
}

#[test]
fn scoped_switch_checks_owners_and_preserves_retained_peer_reuse() -> anyhow::Result<()> {
    use crate::negotiation::fixed::Counter;
    use nxrt_session::state::SlotFrame;
    use std::sync::atomic::Ordering::Relaxed;
    let pool = Counter::default();
    let (mut components, base) =
        fixed_frame_group(&pool, &pool, HostTensorAllocator::standalone())?;
    let x = Tensor::from_f32(&[1], &[2.])?;
    let feeds = [("x", &x)];
    for (from, to) in [("scoped", "foreign"), ("src", "foreign_scoped")] {
        let (frame, _) = SlotFrame::new(&mut components, base.clone()).apply(from, &feeds)?;
        let err = frame.apply(to, &feeds).err().unwrap();
        assert!(
            err.to_string().contains("foreign TensorBundle owner"),
            "{err}"
        );
        assert_eq!(pool.reads.load(Relaxed), 0);
        assert_eq!(pool.offers.load(Relaxed), 0);
    }
    let mut frame = SlotFrame::new(&mut components, base.clone());
    for (name, reads) in [("src", 0), ("scoped", 1), ("src", 2), ("peer", 2)] {
        frame = frame.apply(name, &feeds)?.0;
        assert_eq!(pool.reads.load(Relaxed), reads);
    }
    let cut = frame.finish()?;
    assert_eq!(pool.offers.load(Relaxed), 1);
    assert_eq!(pool.reads.load(Relaxed), 3);
    assert_eq!(cut.get("a")?.export_fields()?[0].1.to_vec_f32(), [9.]);
    assert_eq!(cut.get("b")?.export_fields()?[0].1.to_vec_f32(), [18.]);
    Ok(())
}

#[test]
fn fixed_frame_checks_group_authority_and_receiver_budget_before_dispatch() -> anyhow::Result<()> {
    use crate::negotiation::fixed::Counter;
    use nxrt_session::state::SlotFrame;
    use std::sync::atomic::Ordering::Relaxed;
    let pool = Counter::default();
    let other = Counter::default();
    let (limited, _, memory) = staging_allocator(4)?;
    let (mut components, base) = fixed_frame_group(&pool, &other, limited)?;
    let x = Tensor::from_f32(&[1], &[2.])?;
    let feeds = [("x", &x)];
    let mut run = |name: &str| -> anyhow::Result<_> {
        let (frame, _) = SlotFrame::new(&mut components, base.clone()).apply("src", &feeds)?;
        Ok(frame.apply(name, &feeds)?.0.finish()?)
    };
    let err = run("foreign").err().unwrap();
    assert!(
        err.to_string().contains("foreign TensorBundle owner"),
        "{err}"
    );
    assert_eq!(pool.offers.load(Relaxed), 0);
    let err = run("limited").err().unwrap();
    assert!(
        matches!(
            err.downcast_ref::<nxrt_session::SessionError>(),
            Some(nxrt_session::SessionError::CheckpointAllocation { index: 1, .. })
        ),
        "{err}"
    );
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(pool.offers.load(Relaxed), 1);
    assert_eq!(pool.reads.load(Relaxed), 0);
    assert_eq!(pool.stages.load(Relaxed), 2);
    // Partial overlap must preserve b and take c from the original cut.
    let cut = run("overlap")?;
    for (name, value) in [("a", 5.), ("b", 12.), ("c", 102.)] {
        assert_eq!(cut.get(name)?.export_fields()?[0].1.to_vec_f32(), [value]);
    }
    assert_eq!(pool.offers.load(Relaxed), 1);
    assert_eq!(pool.reads.load(Relaxed), 2);
    let cut = run("decline")?;
    assert_eq!(other.offers.load(Relaxed), 1);
    assert_eq!(pool.reads.load(Relaxed), 3);
    assert_eq!(other.seeds.load(Relaxed), 1);
    assert_eq!(other.reads.load(Relaxed), 1);
    assert_eq!(cut.get("b")?.export_fields()?[0].1.to_vec_f32(), [14.]);
    assert_eq!(base.get("b")?.export_fields()?[0].1.to_vec_f32(), [10.]);
    Ok(())
}

#[test]
fn fixed_frame_resumes_only_exact_peer_snapshots_across_turns() -> anyhow::Result<()> {
    use crate::negotiation::fixed::Counter;
    use nxrt_session::state::{SlotFrame, StateSlots};
    use std::sync::atomic::Ordering::Relaxed;
    let pool = Counter::default();
    let other = Counter::default();
    let (limited, _, memory) = staging_allocator(4)?;
    let (mut components, base) = fixed_frame_group(&pool, &other, limited)?;
    let x = Tensor::from_f32(&[1], &[2.])?;
    let feeds = [("x", &x)];
    let (first, _) = SlotFrame::new(&mut components, base.clone()).apply("src", &feeds)?;
    let cut = first.finish()?;
    // A foreign reader cannot use the matching names to access the bank.
    let err = SlotFrame::new(&mut components, cut.clone())
        .apply("foreign", &feeds)
        .err()
        .unwrap();
    assert!(
        err.to_string().contains("foreign TensorBundle owner"),
        "{err}"
    );
    assert_eq!(pool.offers.load(Relaxed), 0);
    let err = SlotFrame::new(&mut components, cut.clone())
        .apply("limited", &feeds)
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            nxrt_session::SessionError::CheckpointAllocation { index: 1, .. }
        ),
        "{err}"
    );
    assert_eq!(memory.retained_bytes(), 0);
    assert_eq!(pool.offers.load(Relaxed), 1);
    assert_eq!(pool.stages.load(Relaxed), 1);

    // Preserve the producer across a dropped receiver and a retry from a
    // separate slot map sharing the exact same immutable snapshots.
    let fork = Arc::new((*cut).clone());
    drop(SlotFrame::new(&mut components, fork).apply("peer", &feeds)?);
    assert_eq!(pool.reads.load(Relaxed), 1);
    let retry = SlotFrame::new(&mut components, cut.clone())
        .apply("peer", &feeds)?
        .0
        .finish()?;
    assert_eq!(retry.get("b")?.export_fields()?[0].1.to_vec_f32(), [14.]);
    assert_eq!(pool.seeds.load(Relaxed), 1);
    assert_eq!(pool.offers.load(Relaxed), 3);
    assert_eq!(pool.reads.load(Relaxed), 2);

    // No single bank stands for this tuple. The receiver has b and the
    // producer has a. Neither authorizes reuse of the other field.
    let mixed = Arc::new(StateSlots::new(&[
        ("a", cut.get("a")?.clone()),
        ("b", retry.get("b")?.clone()),
    ])?);
    let next = SlotFrame::new(&mut components, mixed)
        .apply("peer", &feeds)?
        .0
        .finish()?;
    assert_eq!(pool.seeds.load(Relaxed), 2);
    assert_eq!(pool.offers.load(Relaxed), 3);
    assert_eq!(next.get("a")?.export_fields()?[0].1.to_vec_f32(), [5.]);
    assert_eq!(next.get("b")?.export_fields()?[0].1.to_vec_f32(), [16.]);

    // A different pool may decline. Seed from the requested Host cut.
    let declined = SlotFrame::new(&mut components, cut.clone())
        .apply("decline", &feeds)?
        .0
        .finish()?;
    assert_eq!(other.offers.load(Relaxed), 1);
    assert_eq!(other.seeds.load(Relaxed), 1);
    assert_eq!(declined.get("b")?.export_fields()?[0].1.to_vec_f32(), [14.]);
    assert_eq!(cut.get("b")?.export_fields()?[0].1.to_vec_f32(), [12.]);
    Ok(())
}

#[test]
fn parked_fixed_invocation_rechecks_capacity_and_keeps_a_retryable_factory() -> anyhow::Result<()> {
    use crate::negotiation::fixed::Counter;
    use std::sync::atomic::Ordering::Relaxed;
    let pool = Counter::default();
    let owner = BundleOwner::new();
    let mut call = InvocationSession::new(
        fixed_pair_graph()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        fixed_resources(pool.order()?, 12, HostTensorAllocator::standalone()),
        &[("prior", owner.clone()), ("other", owner)],
    )?;
    let a = call.initial_fields("prior", vec![("sum", Tensor::from_f32(&[1], &[1.])?)])?;
    let b = call.initial_fields("other", vec![("sum", Tensor::from_f32(&[1], &[10.])?)])?;
    let x = Tensor::from_f32(&[1], &[2.])?;
    let feeds = [("x", &x)];
    let first = call.invoke(&feeds, &[("prior", &a), ("other", &b)])?;
    let roots = [
        ("prior", first.state("next")?),
        ("other", first.state("updated")?),
    ];
    pool.no_factory.store(true, Relaxed);
    assert!(call.park_fixed_feedback().is_none());
    let second = call.invoke(&feeds, &roots)?;
    assert_eq!(pool.seeds.load(Relaxed), 1);
    assert_eq!(pool.rebinds.load(Relaxed), 0);
    pool.no_factory.store(false, Relaxed);
    let released = call.park_fixed_feedback().unwrap();
    assert_eq!((released.bank_bytes, released.staging_bytes), (16, 8));
    let next = [
        ("prior", second.state("next")?),
        ("other", second.state("updated")?),
    ];
    pool.oversize.store(true, Relaxed);
    let err = call.invoke(&feeds, &next).err().unwrap();
    assert!(err.to_string().contains("buffer limit"), "{err}");
    assert_eq!(pool.seeds.load(Relaxed), 1);
    assert_eq!(pool.stages.load(Relaxed), 2);
    assert!(call.park_fixed_feedback().is_none());
    pool.oversize.store(false, Relaxed);
    let third = call.invoke(&feeds, &next)?;
    assert_eq!(third.tensor("score")?.to_vec_f32(), [7.]);
    assert_eq!(
        third.state("updated")?.export_fields()?[0].1.to_vec_f32(),
        [16.]
    );
    assert_eq!(pool.seeds.load(Relaxed), 2);
    assert_eq!(pool.rebinds.load(Relaxed), 2);
    Ok(())
}

#[test]
fn rewind_and_continue_keeps_paged_kv_recurrence_and_rng_on_one_writer() -> anyhow::Result<()> {
    let bytes = source("example.step.v1")?;
    let session = open(&bytes, &BundleOwner::new())?;
    let start = session.initial_fields("prior", seed()?)?;
    let mut fixed = session.bind_slots(&[binding("carry", "prior", Some("next"))])?;
    let store = pool(16)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let mut kv = pair(&owner)?.bind_slots(&PAIR)?;
    let head = StateSlots::start(&[
        ("carry", start),
        ("first", kv.session().empty("a")?),
        ("second", kv.session().empty("b")?),
    ])?;
    let x = Tensor::from_f32(&[1], &[3.])?;
    let correction = Tensor::from_f32(&[1], &[-2.])?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    let discarded = Tensor::from_f32(&[1, 1, 1, 2], &[-7., -8.])?;
    let base = head.pin()?;
    let mut attempt = fixed
        .stage(head.reserve(base.version())?, &[("x", &x)])?
        .retain(5.try_into()?)
        .limit_snapshots(1)?
        .advance(&mut kv, &[("x", &row)])?
        .advance(&mut fixed, &[("x", &x)])?
        .advance(&mut kv, &[("x", &discarded)])?;
    let selected = 2.try_into()?;
    let discarded_draw = attempt.inspect(3.try_into()?)?["random"]
        .as_tensor()
        .unwrap()
        .as_bytes()
        .to_vec();
    assert_eq!(attempt.retained_snapshots(), 1);
    assert_eq!(
        attempt.recovery(selected, "first")?,
        SlotRecovery::ExactPrefix { rows: 1 }
    );
    attempt.rewind(selected)?;
    assert_eq!(attempt.retained_snapshots(), 0);
    assert_eq!(attempt.tip_step(), selected);
    assert_eq!(head.version()?, *base.version());
    assert!(head.reserve(base.version()).is_err());
    let attempt = attempt.advance_replacing_tip(&mut fixed, &[("x", &correction)])?;
    assert!(attempt.retained_steps().map(|s| s.get()).eq([1, 5]));
    assert_eq!(attempt.retained_snapshots(), 1);
    let cut = attempt.publish(5.try_into()?)?;
    assert_eq!(
        cut.outputs["random"].as_tensor().unwrap().as_bytes(),
        discarded_draw
    );
    assert_eq!(cut.outputs["score"].as_tensor().unwrap().to_vec_f32(), [3.]);
    verify(cut.state.get().get("carry")?.export_fields()?, 3., -2., 2);
    for name in ["first", "second"] {
        assert_eq!(cut.state.get().get(name)?.history()?.length, 1);
        assert_eq!(base.get().get(name)?.history()?.length, 0);
    }
    verify(base.get().get("carry")?.export_fields()?, 2., 1., 0);
    assert_eq!(head.version()?.epoch(), base.version().epoch() + 1);
    Ok(())
}

#[test]
fn restart_releases_full_pool_and_restores_recurrence_and_draws() -> anyhow::Result<()> {
    let session = open(&source("example.step.v1")?, &BundleOwner::new())?;
    let start = session.initial_fields("prior", seed()?)?;
    let mut fixed = session.bind_slots(&[binding("carry", "prior", Some("next"))])?;
    // Two slots, only one page per slot. Dispatching before releasing
    // the private tip would require another two pages.
    let store = pool(2)?;
    let owner = KvOwner::with_store(4.try_into()?, Arc::new(store.clone()));
    let mut kv = pair(&owner)?.bind_slots(&PAIR)?;
    let head = StateSlots::start(&[
        ("carry", start),
        ("first", kv.session().empty("a")?),
        ("second", kv.session().empty("b")?),
    ])?;
    let base = head.pin()?;
    let bad = Tensor::from_f32(&[1], &[97.])?;
    let good = Tensor::from_f32(&[1], &[3.])?;
    let old = Tensor::from_f32(&[1, 1, 1, 2], &[11., 12.])?;
    let new = Tensor::from_f32(&[1, 1, 1, 2], &[4., 5.])?;
    let trial = fixed
        .stage(head.reserve(base.version())?, &[("x", &bad)])?
        .retain(5.try_into()?)
        .limit_snapshots(1)?
        .advance(&mut kv, &[("x", &old)])?
        .advance(&mut fixed, &[("x", &bad)])?;
    let first_draw = trial.inspect(1.try_into()?)?["random"]
        .as_tensor()
        .unwrap()
        .as_bytes()
        .to_vec();
    assert_eq!(trial.retained_snapshots(), 1);
    let trial = trial.advance_from_base(&mut kv, &[("x", &new)])?;
    assert_eq!(trial.retained_snapshots(), 0);
    assert!(trial.retained_steps().map(|s| s.get()).eq([4]));
    assert!(trial.inspect(1.try_into()?).is_err());
    assert!(head.reserve(base.version()).is_err());
    let trial = trial.advance(&mut fixed, &[("x", &good)])?;
    assert_eq!(trial.retained_snapshots(), 0);
    assert_eq!(head.version()?, *base.version());
    let result = trial.publish(5.try_into()?)?;
    assert_eq!(
        result.outputs["random"].as_tensor().unwrap().as_bytes(),
        first_draw
    );
    assert_eq!(result.state.version().epoch(), base.version().epoch() + 1);
    verify(result.state.get().get("carry")?.export_fields()?, 5., 3., 1);
    for name in ["first", "second"] {
        assert_eq!(result.state.get().get(name)?.history()?.length, 1);
        assert_eq!(base.get().get(name)?.history()?.length, 0);
    }
    assert_eq!(
        result.state.get().get("first")?.export()?[0].as_bytes(),
        new.as_bytes()
    );
    drop((result, head));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
