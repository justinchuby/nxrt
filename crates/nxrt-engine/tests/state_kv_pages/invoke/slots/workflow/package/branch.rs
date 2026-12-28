//! Same ONNX bytes through raw and packaged invocation. Both attention
//! readers observe one successor. Only the caller chooses a branch.
use super::*;
use nxrt_engine::managed::ManagedWorkflowState;

fn manifest() -> anyhow::Result<serde_json::Value> {
    Ok(serde_yaml::from_str(
        r#"
schema_version: v2
pipeline:
  workflow:
    inputs:
      k: {contract: {dtype: float32, shape: [1,1,1,2]}, role: {kind: opaque}, source: {kind: application, name: k}}
      v: {contract: {dtype: float32, shape: [1,1,1,2]}, role: {kind: opaque}, source: {kind: application, name: v}}
      q: {contract: {dtype: float32, shape: [1,2,1,2]}, role: {kind: opaque}, source: {kind: application, name: q}}
      q2: {contract: {dtype: float32, shape: [1,2,1,2]}, role: {kind: opaque}, source: {kind: application, name: q2}}
    outputs:
      mean: {contract: {dtype: float32, shape: [1,2,1,2]}, role: tensor, stage: pre_adapter}
      weighted: {contract: {dtype: float32, shape: [1,2,1,2]}, role: tensor, stage: pre_adapter}
    components:
      step: {implementation: {kind: onnx, artifact: step.onnx}}
    slot_groups:
      history:
        recovery: {branch_access: allowed}
        binding:
          slots:
            prefix:
              value_type: {domain: pkg.nxrt.state, name: KVCache}
              initializer: empty
              bindings:
                step: {input: kv_tensor_0, successor: next}
    steps:
      - {kind: invoke, component: step, inputs: {k: k, v: v, q: q, q2: q2}, outputs: {context: first, second: other}}
      - {kind: emit, value: first, output: mean, mode: replace}
      - {kind: emit, value: other, output: weighted, mode: replace}
"#,
    )?)
}

fn compare(
    raw: &mut InvocationSession,
    prefix: &StateValue,
    program: &mut ManagedWorkflow,
    state: &mut ManagedWorkflowState,
    rows: &[f32],
) -> anyhow::Result<StateValue> {
    let x = *rows.last().unwrap();
    let out = step(raw, prefix, x)?;
    let feeds = [
        ("k".into(), Value::from_slice_f32(&[x, 1.], &[1, 1, 1, 2])?),
        (
            "v".into(),
            Value::from_slice_f32(&[x, 2. * x], &[1, 1, 1, 2])?,
        ),
        ("q".into(), Value::from_slice_f32(&[0.; 4], &[1, 2, 1, 2])?),
        (
            "q2".into(),
            Value::from_slice_f32(&[1., 0., -1., 0.], &[1, 2, 1, 2])?,
        ),
    ]
    .into_iter()
    .collect();
    let result = program.run_tensors(state, feeds)?;
    for (port, output, signs) in [
        ("context", "mean", [0., 0.]),
        ("second", "weighted", [1., -1.]),
    ] {
        let expected = signs
            .into_iter()
            .flat_map(|sign| {
                let weight = |r: f32| (sign * f64::from(r) / 2f64.sqrt()).exp();
                let total: f64 = rows.iter().map(|&r| weight(r)).sum();
                let avg = rows.iter().map(|&r| weight(r) * f64::from(r)).sum::<f64>() / total;
                [avg, 2. * avg]
            })
            .collect::<Vec<_>>();
        for values in [out.tensor(port)?.to_vec_f32(), result[output].to_vec_f32()?] {
            assert_eq!(values.len(), expected.len());
            for (got, want) in values.iter().zip(&expected) {
                assert!(
                    (f64::from(*got) - want).abs() < 2e-5,
                    "{port} {rows:?}: {got} vs {want}"
                );
            }
        }
    }
    let next = out.state("next")?;
    for pair in [next.export()?, state.export_kv("prefix")?] {
        for (i, t) in pair.iter().enumerate() {
            let expected = rows
                .iter()
                .flat_map(|&r| [r, if i == 0 { 1. } else { 2. * r }])
                .collect::<Vec<_>>();
            assert_eq!(t.shape, [1, 1, rows.len(), 2]);
            assert_eq!(t.to_vec_f32(), expected);
        }
    }
    Ok(next.clone())
}

#[test]
fn one_native_artifact_branches_on_rows_and_tensor_projection() -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let path = source.path().join("step.onnx");
    let (graph, _) = native::reload()?;
    let original = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?;
    fs::write(&path, &original)?;
    let (graph, weights) = nxrt_loader::load_model_ir_with_weights(&path, &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    // Load the graph first. Add the manifest only to distribute these bytes.
    save(source.path(), &manifest()?)?;
    let zip = clean.path().join("branch.nxrtpackage");
    pack(source.path(), &zip)?;
    source.close()?;

    // The tensor executor must derive its projection from the native graph.
    // There is no alternate graph or external projection in this package.
    let mut archive = onnx_model_package::archive::PackageArchive::open(
        fs::File::open(&zip)?,
        Default::default(),
    )?;
    assert_eq!(archive.members().count(), 2);
    assert!(archive.contains("inference_metadata.json"));
    assert_eq!(
        archive.read("step.onnx", original.len().try_into()?)?,
        original
    );
    drop(archive);

    // Cross the paths so every result compares independent implementations.
    for direct in [true, false] {
        let store = pool(24)?;
        let paged = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
        let dense = KvOwner::dense(16.try_into()?);
        let tensor = || -> anyhow::Result<_> {
            Ok(ExecutionProviderOrder::new(Arc::new(
                CpuExecutionProvider::for_ort_plugin()?,
            )))
        };
        let (owner, other) = if direct {
            (paged, dense)
        } else {
            (dense, paged)
        };
        let mut raw = InvocationSession::new(
            graph.clone(),
            weights.clone(),
            if direct { cpu()? } else { tensor()? },
            &[("kv_tensor_0", owner)],
        )?;
        assert_eq!(raw.row_provider().is_some(), direct);
        let mut opts = options(Arc::default())?;
        if direct {
            opts.resources = tensor()?.into();
        }
        opts.owners.insert("prefix".into(), other.into());
        let mut program = ManagedWorkflow::open_package(&zip, None, opts)?;
        let mut base = program.start(&[])?;
        let empty = raw.empty("kv_tensor_0")?;
        let prefix = compare(&mut raw, &empty, &mut program, &mut base, &[1.])?;
        for x in [3., 7.] {
            let mut branch = program.fork(&base)?;
            let next = compare(&mut raw, &prefix, &mut program, &mut branch, &[1., x])?;
            compare(&mut raw, &next, &mut program, &mut branch, &[1., x, 4.])?;
            assert_eq!(base.export_kv("prefix")?[1].to_vec_f32(), [1., 2.]);
            assert_eq!(prefix.export()?[1].to_vec_f32(), [1., 2.]);
        }
        assert_eq!(raw.has_tensor_projection(), !direct);
        drop((prefix, base));
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn repeated_entrypoint_hands_off_pages_between_rows_and_tensor_execution() -> anyhow::Result<()> {
    round_trip(ExecutionProviderOrder::new(Arc::new(
        CpuExecutionProvider::for_ort_plugin()?,
    )))
}

#[test]
#[ignore = "requires a trusted Host-accessible Metal plugin"]
fn repeated_entrypoint_round_trip_on_metal() -> anyhow::Result<()> {
    round_trip(ExecutionProviderOrder::new(crate::replica::metal()?))
}

fn round_trip(providers: ExecutionProviderOrder) -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let (graph, _) = native::reload()?;
    fs::write(
        source.path().join("step.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
    )?;
    let mut doc = manifest()?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"]["prefix"]["initializer"] =
        json!("required");
    save(source.path(), &doc)?;
    let zip = clean.path().join("stages.nxrtpackage");
    pack(source.path(), &zip)?;
    source.close()?;

    let mut raw = InvocationSession::new(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[("kv_tensor_0", KvOwner::dense(16.try_into()?))],
    )?;
    let pages = pool(24)?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "prefix".into(),
        KvOwner::with_store(16.try_into()?, Arc::new(pages.clone())).into(),
    );
    opts.resources = opts
        .resources
        .ep_context_resolver(|_, _| panic!("unexpected tensor build for direct execution"));
    let builds = Arc::new(AtomicUsize::new(0));
    let seen = builds.clone();
    let tensor =
        nxrt_session::SessionResources::from(providers).ep_context_resolver(move |_, _| {
            seen.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        });
    let entries = [
        ManagedEntrypoint::default(),
        ManagedEntrypoint {
            resources: Some(&tensor),
            ..Default::default()
        },
    ];
    let [mut direct, mut projected]: [_; 2] =
        ManagedWorkflow::open_package_group(&zip, &entries, opts)?
            .try_into()
            .ok()
            .unwrap();
    let empty = raw.empty("kv_tensor_0")?;
    let initial = direct.initial_kv("prefix", empty.export()?)?;
    let mut state = direct.start(&[("prefix", initial)])?;
    let prefix = compare(&mut raw, &empty, &mut direct, &mut state, &[1.])?;
    let prefix = compare(&mut raw, &prefix, &mut direct, &mut state, &[1., 2.])?;
    let mut sibling = direct.fork(&state)?;
    let transfer = projected.plan_handoff(&mut state)?;
    assert_eq!(transfer.host_copy_bytes(), 0);
    transfer.install()?;
    let next = compare(&mut raw, &prefix, &mut projected, &mut state, &[1., 2., 3.])?;
    assert_eq!(pages.live_page_counts()?, (2, 1));
    assert_eq!(builds.load(Ordering::Relaxed), 1);
    let transfer = direct.plan_handoff(&mut state)?;
    assert_eq!(transfer.host_copy_bytes(), 0);
    transfer.install()?;
    compare(&mut raw, &next, &mut direct, &mut state, &[1., 2., 3., 4.])?;
    compare(&mut raw, &prefix, &mut direct, &mut sibling, &[1., 2., 7.])?;
    drop((state, sibling, direct, projected));
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn managed_package_context_matches_the_invoked_graph_and_restores_opaque_updates()
-> anyhow::Result<()> {
    use nxrt_engine::{EpContextApproval, managed::ManagedPreparation};
    use onnx_model_package::SelectionRequest;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    fs::create_dir(&root)?;
    let (graph, input) = native::reload()?;
    fs::write(
        root.join("step.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?,
    )?;
    save(&root, &manifest()?)?;
    let (_, wrapper, mut target) = provenance::projected_context(graph.clone(), input.capacity)?;
    target.profile.shape = "one-row".into();
    fs::write(root.join("replay.onnx"), &wrapper)?;
    let mut alternate = target.clone();
    alternate.profile.options.push_str("-other");
    let variant = |model| {
        json!({"variant_directory": ".", "executor_info": {"nxrt": {
            "model_file": model, "prepared_v1": [
                {"target": alternate, "file": "replay.onnx"},
                {"target": target, "file": "replay.onnx"}
            ]
        }}})
    };
    fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&json!({
            "schema_version":"1.0",
            "components":{"step":{"component_name":"step","variants":{
                "source":variant("step.onnx"), "wrong":variant("replay.onnx")
            }}}
        }))?,
    )?;
    let zip = temp.path().join("branch.nxrtpackage");
    pack(&root, &zip)?;
    for path in [&root, &zip] {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let expected = target.clone();
        let bytes = wrapper.clone();
        let policy = ManagedPreparation {
            selection: SelectionRequest::named("wrong"),
            stages: vec![
                nxrt_engine::StagePreparation::embedded(
                    target.profile.clone(),
                    wrapper.len() as u64,
                    move |actual, payload| {
                        assert_eq!(actual, &expected);
                        assert_eq!(payload, bytes);
                        anyhow::ensure!(
                            seen.fetch_add(1, Ordering::Relaxed) > 0,
                            "blocked by test host"
                        );
                        Ok(EpContextApproval::Native)
                    },
                ),
                nxrt_engine::StagePreparation::embedded(
                    alternate.profile.clone(),
                    wrapper.len() as u64,
                    |_, _| panic!("never switch profiles after selecting an exact target"),
                ),
            ],
        };
        let chosen = nxrt_session::SessionResources::from(negotiation::replay_concat()?);
        let conflicting = chosen
            .clone()
            .ep_context_resolver(|_, _| panic!("shadowed resolver"));
        let mut entry = ManagedEntrypoint::default();
        let load = |entry: &ManagedEntrypoint<'_>| {
            ManagedWorkflow::open_package_group(
                path,
                std::slice::from_ref(entry),
                options(Arc::default())?,
            )
        };
        // Explicit policy for another graph or an uninvoked component must
        // fail before any payload is offered to the host.
        entry.prepared.insert("absent", policy);
        let err = load(&entry).err().expect("unknown component");
        assert!(format!("{err:#}").contains("absent"), "{err:#}");
        let policy = entry.prepared.remove("absent").unwrap();
        entry.prepared.insert("step", policy);
        let err = load(&entry).err().expect("wrong graph");
        assert!(format!("{err:#}").contains("workflow invokes"), "{err:#}");
        entry.prepared.get_mut("step").unwrap().selection = SelectionRequest::named("source");
        entry.resources = Some(&conflicting);
        let err = load(&entry).err().expect("two resolvers");
        assert!(
            format!("{err:#}").contains("two context resolvers"),
            "{err:#}"
        );
        entry.components.insert("step", &chosen);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let err = load(&entry).err().expect("host veto");
        assert!(
            format!("{err:#}").contains("blocked by test host"),
            "{err:#}"
        );
        let mut program = load(&entry)?.pop().unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        let mut raw = InvocationSession::new(
            graph.clone(),
            Arc::default(),
            cpu()?,
            &[("kv_tensor_0", KvOwner::dense(input.capacity))],
        )?;
        let mut state = program.start(&[])?;
        let empty = raw.empty("kv_tensor_0")?;
        let prefix = compare(&mut raw, &empty, &mut program, &mut state, &[1.])?;
        compare(&mut raw, &prefix, &mut program, &mut state, &[1., 3.])?;
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
    Ok(())
}
