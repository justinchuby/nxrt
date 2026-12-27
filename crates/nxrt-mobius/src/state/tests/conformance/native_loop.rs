//! Check the actual serialized native model, not only the tensor export.
use super::*;
use nxrt_ir::{Node, NodeId, state::native_schema};
use nxrt_session::{
    ExecutionProviderOrder,
    state::{BundleOwner, InvocationSession, SlotBinding, StateSlots, WriteOutcome},
};

type Check<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn open(graph: &Graph, owner: &BundleOwner) -> Check<InvocationSession> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(graph))?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    let cpu = nxrt_ep_cpu::CpuExecutionProvider::new()?;
    Ok(InvocationSession::new(
        graph,
        weights,
        ExecutionProviderOrder::new(Arc::new(cpu)),
        &[("checkpoint", owner.clone())],
    )?)
}

#[test]
fn loop_cancellation_rolls_back_both_fields_and_the_next_draw() -> Check {
    let model = denoising::native(builder())?;
    let owner = BundleOwner::new();
    let ports = [SlotBinding {
        slot: "solver",
        input: "checkpoint",
        successor: Some("updated"),
    }];
    let mut step = open(&model, &owner)?.bind_slots(&ports)?;
    let init = step.session().initial_fields(
        "checkpoint",
        vec![
            ("latent", float(&[4], &[0., 2., 4., 6.])),
            ("stream", Tensor::zeros(DataType::Uint32, vec![6])?),
        ],
    )?;
    let head = StateSlots::start(&[("solver", init)])?;
    let cold = head.pin()?;
    let sibling = cold.fork();
    let yes = boolean(true);
    let limit = int(&[], &[7]);
    let feeds = [("trips", &limit), ("start", &yes)];
    let ticket = head.reserve(cold.version())?;
    let cancel = ticket.cancellation();
    let attempt = step.stage(ticket, &feeds)?;
    let draws = attempt.inspect()?["draws"]
        .as_tensor()
        .unwrap()
        .as_bytes()
        .to_vec();
    assert_eq!(draws.len(), 32);
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(attempt.publish().is_err());
    drop(step);
    assert_eq!(head.version()?, *cold.version());

    let mut retry = open(&model, &owner)?.bind_slots(&ports)?;
    let done = retry.run(head.reserve(cold.version())?, &feeds)?;
    assert_eq!(done.outputs["draws"].as_tensor().unwrap().shape, [2, 4]);
    assert_eq!(done.outputs["draws"].as_tensor().unwrap().as_bytes(), draws);
    let check = |slots: &StateSlots| -> Check {
        let fields = slots.get("solver")?.export_fields()?;
        assert_eq!(fields[0].1.to_vec_f32(), [-0.5, 2., 1.5, 2.]);
        assert_eq!(
            fields[1].1.as_bytes(),
            [2u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
        );
        Ok(())
    };
    check(done.state.get())?;
    for (bound, start) in [(0, true), (7, false)] {
        let empty = retry.run(
            head.reserve(&head.version()?)?,
            &[("trips", &int(&[], &[bound])), ("start", &boolean(start))],
        )?;
        assert_eq!(empty.outputs["draws"].as_tensor().unwrap().shape, [0, 4]);
        check(empty.state.get())?;
    }
    let once = int(&[], &[1]);
    let one = [("trips", &once), ("start", &yes)];
    for chunk in draws.chunks_exact(16) {
        let out = retry.run(sibling.reserve(&sibling.version()?)?, &one)?;
        assert_eq!(out.outputs["draws"].as_tensor().unwrap().as_bytes(), chunk);
    }
    check(sibling.pin()?.get())?;
    let expected = retry.run(sibling.reserve(&sibling.version()?)?, &one)?;
    let next = retry.run(head.reserve(&head.version()?)?, &one)?;
    let restored = head.reserve(next.state.version())?.restore(&done.state)?;
    let replay = retry.run(head.reserve(&restored)?, &one)?;
    for actual in [next, replay] {
        assert_eq!(
            actual.outputs["draws"].as_tensor().unwrap().as_bytes(),
            expected.outputs["draws"].as_tensor().unwrap().as_bytes()
        );
        for ((_, a), (_, b)) in actual
            .state
            .get()
            .get("solver")?
            .export_fields()?
            .iter()
            .zip(expected.state.get().get("solver")?.export_fields()?)
        {
            assert_eq!(a.as_bytes(), b.as_bytes());
        }
    }
    Ok(())
}

#[test]
fn loop_scope_does_not_admit_captures_or_implicit_draws() -> Check {
    let graph = denoising::native(builder())?;
    let (id, attr) = graph.subgraphs().keys().next().unwrap().clone();
    let mut captured = graph.clone();
    let body = captured.subgraph_mut(id, &attr).unwrap();
    let external = body.create_named_value("checkpoint", DataType::Float32, vec![4.into()]);
    let dst = body.create_named_value("bad", DataType::Float32, vec![4.into()]);
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(external)],
        vec![dst],
    ));
    let e = native_schema(&captured).unwrap_err();
    assert!(e.contains("capture"), "{e}");

    let mut mismatch = graph.clone();
    let body = mismatch.subgraph_mut(id, &attr).unwrap();
    let out = body.outputs()[1];
    body.value_mut(out).set_shape(vec![3.into()]);
    let e = native_schema(&mismatch).unwrap_err();
    assert!(e.contains("carry 0"), "{e}");

    let mut hidden = graph;
    let body = hidden.subgraph_mut(id, &attr).unwrap();
    let x = body.inputs()[2];
    let out = body.create_named_value("noise", DataType::Float32, vec![4.into()]);
    let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![out]);
    random
        .attributes
        .insert("seed".into(), nxrt_ir::Attribute::Float(7.));
    body.insert_node(random);
    let mut outputs = body.outputs().to_vec();
    outputs[1] = out;
    body.set_outputs(outputs);
    let e = open(&hidden, &BundleOwner::new())
        .err()
        .expect("a hidden generator cannot roll back");
    assert!(
        e.to_string().contains("implicit node state") && e.to_string().contains("body"),
        "{e}"
    );
    Ok(())
}

// A two-step solver needs the previous derivative as well as the latent.
// Two independent streams supply the initial noise and each stochastic step.
fn solver(scans: bool, stochastic: bool) -> Check<Graph> {
    let mut g = builder();
    let trips = g.input("trips", DataType::Int64, vec![])?;
    let start = g.input("start", DataType::Bool, vec![])?;
    let spec = BundleSpec {
        schema: "example.solver.v1".into(),
        fields: [
            ("latent", DataType::Float32, vec![4.into()]),
            ("prior", DataType::Float32, vec![4.into()]),
            ("position", DataType::Int64, vec![]),
            ("stream", DataType::Uint32, vec![6.into()]),
        ]
        .into_iter()
        .map(|(name, dtype, shape)| BundleField {
            name: name.into(),
            dtype,
            shape,
        })
        .collect(),
    };
    let mut body = builder();
    body.input("iteration", DataType::Int64, vec![])?;
    let running = body.input("running", DataType::Bool, vec![])?;
    let vars = spec
        .fields
        .iter()
        .map(|f| body.input(&f.name, f.dtype, f.shape.clone()))
        .collect::<Result<Vec<_>>>()?;
    let [x, prior, pos, stream] = vars.as_slice() else {
        unreachable!()
    };
    let mut op = body.ops();
    let (noise, stream) = if stochastic {
        op.philox_draw(stream, &[4], RngDistribution::Uniform)?
    } else {
        (constant(&mut op, &[4], &[0.; 4]), stream.clone())
    };
    let next_pos = op.onnx("Add", &[pos.into(), Input::I64(1)], &[])?;
    let scale = op.cast(&next_pos, DataType::Float32)?;
    let dx = op.sub(&noise, x)?;
    let delta = op.sub(&dx, prior)?;
    let update = op.div(&delta, &scale)?;
    let next = op.add(x, &update)?;
    body.output("keep", &running)?;
    body.output("next", &next)?;
    body.output("derivative", &dx)?;
    body.output("offset", &next_pos)?;
    body.output("counter", &stream)?;
    if scans {
        body.output("noise", &noise)?;
        body.output("step", &next_pos)?;
    }
    let state = g.bundle_input("checkpoint", spec)?;
    let mut op = g.ops();
    let current = state.read(&mut op)?;
    let result = op.tensor_loop(&trips, &start, &current.iter().collect::<Vec<_>>(), body)?;
    let fields = state
        .spec()
        .fields
        .iter()
        .zip(&result.carried)
        .map(|(f, v)| (f.name.as_str(), v))
        .collect::<Vec<_>>();
    let next = state.replace(&mut op, &fields)?;
    g.bundle_output("updated", &next)?;
    if scans {
        g.output("noise", &result.scans[0])?;
        g.output("position", &result.scans[1])?;
    }
    Ok(g.finish()?)
}

#[test]
fn solver_restores_schedule_and_history_across_scan_modes() -> Check {
    let owner = BundleOwner::new();
    let mut init = builder();
    let seed = init.rng_input("checkpoint")?;
    let (latent, next) = init.ops().rng_draw(&seed, &[4], RngDistribution::Uniform)?;
    init.output("latent", &latent)?;
    init.rng_output("next", &next)?;
    let mut init = open(&init.finish()?, &owner)?;
    let streams = PhiloxSeed::new(42).split(&[1.try_into()?, 2.try_into()?])?;
    let words = |input: [u32; 6]| {
        Tensor::from_raw(
            DataType::Uint32,
            vec![6],
            &input.map(u32::to_le_bytes).concat(),
        )
    };
    let seed = init.initial_fields("checkpoint", vec![(RngState::FIELD, words(streams[0])?)])?;
    let start = init.invoke(&[], &[("checkpoint", &seed)])?;
    let mut traced = open(&solver(true, true)?, &owner)?;
    let mut plain = open(&solver(false, true)?, &owner)?;
    let mut deterministic = open(&solver(false, false)?, &owner)?;
    let first = traced.initial_fields(
        "checkpoint",
        vec![
            ("latent", start.tensor("latent")?.clone()),
            ("prior", float(&[4], &[0.; 4])),
            ("position", int(&[], &[0])),
            ("stream", words(streams[1])?),
        ],
    )?;
    fn run(
        s: &mut InvocationSession,
        prior: &nxrt_session::state::StateValue,
        trips: i64,
    ) -> Check<nxrt_session::state::InvocationOutputs> {
        Ok(s.invoke(
            &[("trips", &int(&[], &[trips])), ("start", &boolean(true))],
            &[("checkpoint", prior)],
        )?)
    }
    let full = run(&mut traced, &first, 4)?;
    assert_eq!(full.tensor("position")?.to_vec_i64(), [1, 2, 3, 4]);
    assert_eq!(full.tensor("noise")?.shape, [4, 4]);
    assert_ne!(
        start.tensor("latent")?.as_bytes(),
        &full.tensor("noise")?.as_bytes()[..16]
    );
    let cut = run(&mut plain, &first, 2)?;
    let resumed = run(&mut traced, cut.state("updated")?, 2)?;
    assert_eq!(
        resumed.tensor("noise")?.as_bytes(),
        &full.tensor("noise")?.as_bytes()[32..]
    );
    assert_eq!(resumed.tensor("position")?.to_vec_i64(), [3, 4]);
    let fields = full.state("updated")?.export_fields()?;
    assert_eq!(fields.len(), 4);
    for ((_, a), (_, b)) in fields
        .iter()
        .zip(resumed.state("updated")?.export_fields()?)
    {
        assert_eq!(a.as_bytes(), b.as_bytes());
    }
    let skip = run(&mut deterministic, cut.state("updated")?, 1)?;
    let skipped = skip.state("updated")?.export_fields()?;
    assert_eq!(skipped[2].1.to_vec_i64(), [3]);
    assert_eq!(
        skipped[3].1.as_bytes(),
        cut.state("updated")?.export_fields()?[3].1.as_bytes()
    );
    let retry = run(&mut traced, skip.state("updated")?, 1)?;
    assert_eq!(
        retry.tensor("noise")?.as_bytes(),
        &resumed.tensor("noise")?.as_bytes()[..16]
    );
    Ok(())
}

#[test]
fn loop_controls_and_scans_are_part_of_the_boundary() -> Check {
    let original = solver(true, true)?;
    let mut disconnected = original.clone();
    let (id, key) = original.subgraphs().keys().next().unwrap();
    disconnected.remove_subgraph(*id, key);
    let e = native_schema(&disconnected).unwrap_err();
    assert!(e.contains("indexed body"), "{e}");
    let mut malformed = original.clone();
    let mut inputs = malformed.node(*id).inputs().to_vec();
    inputs.swap(0, 1);
    malformed.set_node_inputs(*id, inputs);
    let e = native_schema(&malformed).unwrap_err();
    assert!(e.contains("input 0"), "{e}");
    let mut mismatch = original.clone();
    let id = mismatch.outputs()[2];
    let other = mismatch.intern_symbol("unrelated");
    mismatch.value_mut(id).set_shape(vec![Dim::Symbolic(other)]);
    let e = native_schema(&mismatch).unwrap_err();
    assert!(e.contains("share"), "{e}");
    let mut nested = original.clone();
    let body = nested.subgraph_values_mut().next().unwrap();
    let node = body.nodes().iter().next().unwrap().0;
    body.set_subgraph(node, "nested", Graph::new());
    assert!(
        native_schema(&nested)
            .unwrap_err()
            .contains("unsupported subgraph")
    );
    Ok(())
}

#[test]
fn body_limits_and_failed_binding_do_not_charge_a_partial_loop() -> Check {
    let body = || -> Result<GraphBuilder> {
        let mut b = builder();
        b.input("iter", DataType::Int64, vec![])?;
        let yes = b.input("yes", DataType::Bool, vec![])?;
        let x = b.input("initial", DataType::Float32, vec![1.into()])?;
        let y = b.ops().onnx("Add", &[(&x).into(), Input::F32(1.)], &[])?;
        b.output("keep", &yes)?;
        b.output("next", &y)?;
        Ok(b)
    };
    let size = body()?.finish()?.num_nodes() + 1;
    for (nodes, bytes) in [(size, 3), (size - 1, 4), (size, 4)] {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: nodes,
            max_inline_bytes: bytes,
        });
        let trips = g.input("n", DataType::Int64, vec![])?;
        let yes = g.input("start", DataType::Bool, vec![])?;
        let x = g.input("x", DataType::Float32, vec![1.into()])?;
        assert!(g.ops().tensor_loop(&yes, &trips, &[&x], body()?).is_err());
        let result = g.ops().tensor_loop(&trips, &yes, &[&x], body()?);
        if bytes < 4 || nodes < size {
            assert!(result.is_err());
            g.output("ordinary", &x)?;
            assert!(g.finish()?.subgraphs().is_empty());
        } else {
            let result = result?;
            assert!(result.scans.is_empty());
            assert!(g.ops().unary("Abs", &x).is_err());
            assert!(g.ops().check_inline_budget(1).is_err());
            g.output("y", &result.carried[0])?;
            assert_eq!(g.finish()?.subgraphs().len(), 1);
        }
    }
    Ok(())
}
