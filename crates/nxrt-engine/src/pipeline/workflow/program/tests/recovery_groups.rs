use super::*;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::state::{BundleField, BundleSpec};
use nxrt_mobius::builder::{GraphBuilder, Limits as GraphLimits};
use nxrt_session::{ExecutionProviderOrder, state::BundleOwner};

fn session(owner: BundleOwner, write: bool) -> Result<InvocationSession> {
    let mut g = GraphBuilder::new(GraphLimits {
        max_nodes: 12,
        max_inline_bytes: 256,
    });
    let spec = BundleSpec {
        schema: "org.example.matrix.v1".into(),
        fields: vec![BundleField {
            name: "matrix".into(),
            dtype: DataType::Float32,
            shape: static_shape([2, 2]),
        }],
    };
    let prior = g.bundle_input("prior", spec)?;
    let delta = g.input("delta", DataType::Float32, static_shape([2, 2]))?;
    let old = prior.read(&mut g.ops())?;
    let result = g.ops().add(&old[0], &delta)?;
    if write {
        let next = prior.replace(&mut g.ops(), &[("matrix", &result)])?;
        g.bundle_output("next", &next)?;
    }
    g.output("result", &result)?;
    Ok(InvocationSession::new(
        g.finish()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::new()?)),
        &[("prior", owner)],
    )?)
}

fn document() -> Result<Document> {
    let mut text = String::from("schema_version: v3\ndefault: decoder\nstate:\n");
    for slot in ["decoder", "cell", "tail", "encoder"] {
        text.push_str(&format!(
            "  {slot}: {{type: pkg.nxrt.state.TensorBundle, initial: zero}}\n"
        ));
    }
    text.push_str("groups:\n  main: {members: [decoder], fork: true, recover_with: [memory]}\n  memory: {members: [cell], fork: true, recover_with: [end]}\n  end: {members: [tail], fork: true}\ncomponents:\n");
    let mut programs = String::from("programs:\n");
    for name in ["decoder", "cell", "tail", "encoder", "projection"] {
        let (slot, write) = if name == "projection" {
            ("encoder", "")
        } else {
            (name, ", successor: next")
        };
        text.push_str(&format!("  {name}:\n    graph: graphs/{name}.onnx\n    slots:\n      {slot}: {{input: prior{write}}}\n"));
        programs.push_str(&format!(
            "  {name}:
    inputs:
      x: {{dtype: float32, shape: [2, 2]}}
    outputs:
      y: {{dtype: float32, shape: [2, 2]}}
    body:
      - invoke:
          component: {name}
          inputs: {{delta: x}}
          outputs: {{result: value}}
      - emit: {{output: y, value: value}}
"
        ));
    }
    Ok(parse(&(text + &programs), Limits::default())?
        .document()
        .clone())
}
fn sessions() -> Result<Names<InvocationSession>> {
    let mut sessions = Names::new();
    for name in ["decoder", "cell", "tail", "encoder"] {
        let owner = BundleOwner::new();
        if name == "encoder" {
            sessions.insert("projection".into(), session(owner.clone(), false)?);
        }
        sessions.insert(name.into(), session(owner, true)?);
    }
    Ok(sessions)
}
fn bind(
    doc: Document,
    sessions: Names<InvocationSession>,
    initial: Names<StateValue>,
) -> Result<ProgramRuntime> {
    ProgramRuntime::bind_with_state(
        doc.check(Limits::default())?,
        Names::new(),
        sessions,
        initial,
        graph("Add")?.host_tensor_allocator()?,
    )
}
fn arguments(delta: f32) -> Result<Names<Tensor>> {
    Ok([("x".into(), Tensor::from_f32(&[2, 2], &[delta; 4])?)].into())
}
fn run(rt: &mut ProgramRuntime, key: &str, delta: f32) -> Result<Vec<f32>> {
    Ok(rt.run(key, arguments(delta)?, BUDGET, &|| false)?.values["y"].to_vec_f32())
}
fn matrix(slot: &StateValue) -> Result<Vec<f32>> {
    Ok(slot.export_fields()?[0].1.to_vec_f32())
}

#[test]
fn checkpoint_restore_and_fork_follow_only_outgoing_edges() -> Result<()> {
    let mut rt = bind(document()?, sessions()?, Names::new())?;
    let root = rt.checkpoint("decoder")?;
    let memory = rt.checkpoint("cell")?;
    let mut branch = rt.fork("cell")?;
    for name in ["cell", "tail"] {
        assert!(branch.state(name).is_ok());
        assert!(memory.slots.get(name).is_ok());
    }
    for name in ["decoder", "encoder"] {
        assert!(branch.state(name).is_err());
        assert!(memory.slots.get(name).is_err());
        assert!(
            rt.run_branch(&mut branch, name, arguments(2.)?, BUDGET, &|| false)
                .is_err()
        );
    }
    rt.run_branch(&mut branch, "tail", arguments(7.)?, BUDGET, &|| false)?;
    let mut sibling = branch.clone();
    let delta = Arc::new(Tensor::from_f32(&[2, 2], &[3.; 4])?);
    rt.run_branch_shared(
        &mut sibling,
        "tail",
        [("x".into(), delta.clone())].into(),
        BUDGET,
        &|| false,
    )?;
    assert_eq!(matrix(sibling.state("tail")?)?, [10.; 4]);
    assert_eq!(matrix(branch.state("tail")?)?, [7.; 4]);
    assert_eq!(delta.to_vec_f32(), [3.; 4]);
    for name in ["decoder", "cell", "tail", "encoder"] {
        assert_eq!(run(&mut rt, name, 1.)?, [1.; 4]);
    }
    assert_eq!(run(&mut rt, "projection", 2.)?, [3.; 4]);
    rt.restore(&memory)?;
    assert_eq!(matrix(rt.state("decoder")?)?, [1.; 4]);
    for name in ["cell", "tail"] {
        assert_eq!(matrix(rt.state(name)?)?, [0.; 4]);
    }
    rt.restore(&root)?;
    assert_eq!(matrix(rt.state("decoder")?)?, [0.; 4]);
    assert_eq!(matrix(branch.state("tail")?)?, [7.; 4]);
    assert_eq!(run(&mut rt, "projection", 2.)?, [3.; 4]);
    run(&mut rt, "encoder", 5.)?;
    assert_eq!(run(&mut rt, "projection", 2.)?, [8.; 4]);
    Ok(())
}

#[test]
fn incomplete_or_foreign_recurrent_state_never_partially_restores() -> Result<()> {
    let mut rt = bind(document()?, sessions()?, Names::new())?;
    let mut pin = rt.checkpoint("decoder")?;
    let mut values = vec![
        ("decoder", rt.state("decoder")?.clone()),
        ("cell", rt.state("cell")?.clone()),
    ];
    for name in ["decoder", "cell", "tail"] {
        run(&mut rt, name, 3.)?;
    }
    for include_foreign in [false, true] {
        if include_foreign {
            values.push(("tail", rt.state("cell")?.clone()));
        }
        pin.slots = Arc::new(StateSlots::new(&values)?);
        let error = rt.restore(&pin).unwrap_err();
        assert!(format!("{error:#}").contains("state.tail"), "{error:#}");
        for name in ["decoder", "cell", "tail"] {
            assert_eq!(matrix(rt.state(name)?)?, [3.; 4]);
        }
    }
    Ok(())
}

#[test]
fn fork_requires_permission_and_availability_for_every_dependency() -> Result<()> {
    let mut doc = document()?;
    doc.groups.get_mut("end").unwrap().fork = false;
    let rt = bind(doc, sessions()?, Names::new())?;
    assert!(rt.checkpoint("decoder").is_ok());
    assert!(rt.checkpoint("encoder").is_ok());
    for key in ["decoder", "cell", "tail", "encoder"] {
        assert!(rt.fork(key).is_err());
    }
    let mut selected = sessions()?;
    selected.remove("tail");
    let rt = bind(document()?, selected, Names::new())?;
    assert!(rt.checkpoint("decoder").is_err());
    assert!(rt.fork("decoder").is_err());
    Ok(())
}

#[test]
fn initial_state_requires_the_declared_mode_and_all_consumers_agree() -> Result<()> {
    let seed = |s: &InvocationSession| -> Result<Names<StateValue>> {
        let fields = vec![("matrix", Tensor::from_f32(&[2, 2], &[4.; 4])?)];
        Ok([("encoder".into(), s.initial_fields("prior", fields)?)].into())
    };
    let mut doc = document()?;
    let inputs = sessions()?;
    let supplied = seed(&inputs["encoder"])?;
    assert!(bind(doc.clone(), inputs, supplied).is_err());
    doc.state.get_mut("encoder").unwrap().initial = Initial::Required;
    assert!(bind(doc.clone(), sessions()?, Names::new()).is_err());
    let foreign = seed(&session(BundleOwner::new(), true)?)?;
    let error = bind(doc.clone(), sessions()?, foreign).err().unwrap();
    assert!(format!("{error:#}").contains("foreign"), "{error:#}");
    let mut mismatch = sessions()?;
    let supplied = seed(&mismatch["encoder"])?;
    mismatch.insert("projection".into(), session(BundleOwner::new(), false)?);
    let error = bind(doc.clone(), mismatch, supplied).err().unwrap();
    assert!(format!("{error:#}").contains("same owner"), "{error:#}");
    let inputs = sessions()?;
    let supplied = seed(&inputs["encoder"])?;
    let mut rt = bind(doc, inputs, supplied)?;
    assert_eq!(run(&mut rt, "projection", 2.)?, [6.; 4]);
    Ok(())
}

#[test]
fn retained_projection_tracks_source_snapshots_across_decoder_recovery() -> Result<()> {
    let mut rt = bind(document()?, sessions()?, Names::new())?;
    let mut foreign = bind(document()?, sessions()?, Names::new())?;
    let root = rt.checkpoint("decoder")?;
    run(&mut rt, "encoder", 1.)?;
    assert!(
        rt.retain_projection("encoder", arguments(9.)?, BUDGET, &|| false)
            .is_err()
    );
    assert_eq!(matrix(rt.state("encoder")?)?, [1.; 4]);
    let project = |rt: &mut ProgramRuntime| {
        rt.retain_projection("projection", arguments(2.)?, BUDGET, &|| false)
    };
    let consume = |rt: &mut ProgramRuntime, pin: &RetainedProjection| -> Result<Vec<f32>> {
        let result =
            rt.run_with_projection("decoder", Names::new(), pin, &[("y", "x")], BUDGET, &|| {
                false
            })?;
        assert_eq!(result.invocations.iter().sum::<usize>(), 1);
        Ok(result.values["y"].to_vec_f32())
    };
    let pin = project(&mut rt)?;
    assert!(consume(&mut foreign, &pin).is_err());
    assert!(
        rt.run_with_projection(
            "decoder",
            arguments(8.)?,
            &pin,
            &[("y", "x")],
            BUDGET,
            &|| false
        )
        .is_err()
    );
    assert_eq!(consume(&mut rt, &pin)?, [3.; 4]);
    assert_eq!(consume(&mut rt, &pin)?, [6.; 4]);
    rt.restore(&root)?;
    assert_eq!(consume(&mut rt, &pin)?, [3.; 4]);
    run(&mut rt, "encoder", 0.)?;
    assert!(consume(&mut rt, &pin).is_err());
    let fresh = project(&mut rt)?;
    run(&mut rt, "encoder", 5.)?;
    let error = consume(&mut rt, &fresh).unwrap_err();
    assert!(error.to_string().contains("state.encoder"), "{error:#}");
    assert_eq!(matrix(rt.state("decoder")?)?, [3.; 4]);
    let fresh = project(&mut rt)?;
    assert_eq!(consume(&mut rt, &fresh)?, [11.; 4]);
    Ok(())
}
