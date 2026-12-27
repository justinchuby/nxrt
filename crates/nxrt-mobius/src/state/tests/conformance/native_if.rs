//! Optional stochastic update with an explicit stream and no hidden draws.
use super::*;
use nxrt_ir::{Node, NodeId, state::native_schema};
use nxrt_session::state::{BundleOwner, SlotBinding, StateSlots, WriteOutcome};

type Check<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn conditional() -> Check<Graph> {
    let mut yes = builder();
    let x = yes.input("x", DataType::Float32, vec![4.into()])?;
    let r = yes.input("r", DataType::Uint32, vec![6.into()])?;
    let idx = yes.input("indices", DataType::Int64, vec![4.into()])?;
    let mut op = yes.ops();
    let selected = op.onnx("Gather", &[(&x).into(), (&idx).into()], &[])?;
    let (bits, next) = op.philox_draw(&r, &[4], RngDistribution::Raw)?;
    let (latent, _) = denoising::denoise(&mut op, &selected, &bits)?;
    yes.output("latent", &latent)?;
    yes.output("stream", &next)?;

    let mut no = builder();
    let x = no.input("x", DataType::Float32, vec![4.into()])?;
    let r = no.input("r", DataType::Uint32, vec![6.into()])?;
    no.output("latent", &x)?;
    no.output("stream", &r)?;

    let mut root = builder();
    let enabled = root.input("enabled", DataType::Bool, vec![])?;
    let indices = root.input("order", DataType::Int64, vec![4.into()])?;
    let checkpoint = root.bundle_input(
        "checkpoint",
        BundleSpec {
            schema: "example.conditional.v1".into(),
            fields: vec![
                BundleField {
                    name: "latent".into(),
                    dtype: DataType::Float32,
                    shape: vec![4.into()],
                },
                BundleField {
                    name: "stream".into(),
                    dtype: DataType::Uint32,
                    shape: vec![6.into()],
                },
            ],
        },
    )?;
    let mut op = root.ops();
    let fields = checkpoint.read(&mut op)?;
    let updated = op.tensor_if(
        &enabled,
        (yes, &[&fields[0], &fields[1], &indices]),
        (no, &[&fields[0], &fields[1]]),
    )?;
    let result =
        checkpoint.replace(&mut op, &[("latent", &updated[0]), ("stream", &updated[1])])?;
    root.bundle_output("updated", &result)?;
    // Exposing a captured value later must preserve its lexical name.
    root.output("before", &fields[0])?;
    Ok(root.finish()?)
}

#[test]
fn only_selected_arm_runs_and_its_draw_commits_with_the_latent() -> Check {
    let graph = conditional()?;
    let owner = BundleOwner::new();
    let slots = [SlotBinding {
        slot: "solver",
        input: "checkpoint",
        successor: Some("updated"),
    }];
    let mut step = open_checkpoint(&graph, &owner)?.bind_slots(&slots)?;
    let initial = [0., 2., 4., 6.];
    let init = step.session().initial_fields(
        "checkpoint",
        vec![
            ("latent", float(&[4], &initial)),
            ("stream", Tensor::zeros(DataType::Uint32, vec![6])?),
        ],
    )?;
    let head = StateSlots::start(&[("solver", init)])?;
    let sibling = head.pin()?.fork();
    let bad = int(&[4], &[10, 1, 2, 3]);
    let yes = boolean(true);
    let no = boolean(false);
    let skipped = step.run(
        head.reserve(&head.version()?)?,
        &[("enabled", &no), ("order", &bad)],
    )?;
    let fields = skipped.state.get().get("solver")?.export_fields()?;
    assert_eq!(fields[0].1.to_vec_f32(), initial);
    assert_eq!(fields[1].1.as_bytes(), [0; 24]);
    let base = skipped.state.version();
    let err = step
        .run(head.reserve(base)?, &[("enabled", &yes), ("order", &bad)])
        .err()
        .expect("selected Gather must fail");
    assert!(err.to_string().contains("Gather"), "{err}");
    assert_eq!(&head.version()?, base);

    let good = int(&[4], &[0, 1, 2, 3]);
    let feeds = [("enabled", &yes), ("order", &good)];
    let ticket = head.reserve(base)?;
    let cancel = ticket.cancellation();
    let staged = step.stage(ticket, &feeds)?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(staged.publish().is_err());
    assert_eq!(&head.version()?, base);
    drop(step);
    let mut retry = open_checkpoint(&graph, &owner)?.bind_slots(&slots)?;
    for branch in [&head, &sibling] {
        let done = retry.run(branch.reserve(&branch.version()?)?, &feeds)?;
        assert_eq!(
            done.outputs["before"].as_tensor().unwrap().to_vec_f32(),
            initial
        );
        let fields = done.state.get().get("solver")?.export_fields()?;
        // The first Philox block has low bits [1, 1, 0, 0].
        assert_eq!(fields[0].1.to_vec_f32(), [1., 2., 1., 2.]);
        assert_eq!(
            fields[1].1.as_bytes(),
            [1u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
        );
    }
    Ok(())
}

#[test]
fn both_arms_need_safe_captures_and_explicit_effects() -> Check {
    let graph = conditional()?;
    let (id, key) = graph
        .subgraphs()
        .keys()
        .find(|(_, k)| k.name == "else_branch")
        .unwrap();
    let body = graph.subgraph(*id, key).unwrap();
    let x = body
        .values()
        .iter()
        .find(|(id, v)| {
            v.is_source()
                && !body.is_initializer(*id)
                && v.tensor_dtype() == Some(DataType::Float32)
        })
        .unwrap()
        .0;
    for name in ["checkpoint", "missing", "order"] {
        let mut malformed = graph.clone();
        malformed
            .subgraph_mut(*id, key)
            .unwrap()
            .value_mut(x)
            .set_name(Some(name.into()));
        let e = native_schema(&malformed).unwrap_err();
        assert!(e.contains("capture") && e.contains(name), "{e}");
    }
    // The two fields have different extents. A shared local symbol
    // cannot bind to both just because each tensor has rank one.
    let mut conflict = graph.clone();
    let arm = conflict.subgraph_mut(*id, key).unwrap();
    let extent = arm.intern_symbol("same");
    for source in body
        .values()
        .iter()
        .filter_map(|(id, v)| (v.is_source() && !body.is_initializer(id)).then_some(id))
    {
        arm.value_mut(source).set_shape(vec![Dim::Symbolic(extent)]);
    }
    let e = native_schema(&conflict).unwrap_err();
    assert!(e.contains("capture"), "{e}");

    let mut overlap = graph.clone();
    let arm = overlap.subgraph_mut(*id, key).unwrap();
    let alias = arm.value(x).name.clone();
    let output = arm.outputs()[0];
    arm.value_mut(output).set_name(alias);
    let e = native_schema(&overlap).unwrap_err();
    assert!(e.contains("distinct names"), "{e}");
    let mut wrong_control = graph.clone();
    let condition = wrong_control.inputs()[0];
    wrong_control.value_mut(condition).set_shape(vec![1.into()]);
    let e = native_schema(&wrong_control).unwrap_err();
    assert!(e.contains("scalar Bool"), "{e}");
    let mut formal = graph.clone();
    formal.subgraph_mut(*id, key).unwrap().add_input(x);
    let e = native_schema(&formal).unwrap_err();
    assert!(e.contains("formal inputs"), "{e}");
    let mut mismatch = graph.clone();
    let out = body.outputs()[0];
    mismatch
        .subgraph_mut(*id, key)
        .unwrap()
        .value_mut(out)
        .set_shape(vec![5.into()]);
    let e = native_schema(&mismatch).unwrap_err();
    assert!(e.contains("result 0"), "{e}");
    let mut missing = graph.clone();
    missing.remove_subgraph(*id, key);
    let e = native_schema(&missing).unwrap_err();
    assert!(e.contains("else_branch"), "{e}");

    // Opening the graph must inspect even the branch we never select.
    let mut hidden = graph.clone();
    let body = hidden.subgraph_mut(*id, key).unwrap();
    let noise = body.create_named_value("noise", DataType::Float32, vec![4.into()]);
    let mut random = Node::new(NodeId(0), "RandomUniformLike", vec![Some(x)], vec![noise]);
    random
        .attributes
        .insert("seed".into(), nxrt_ir::Attribute::Float(7.));
    body.insert_node(random);
    let mut outputs = body.outputs().to_vec();
    outputs[0] = noise;
    body.set_outputs(outputs);
    let e = open_checkpoint(&hidden, &BundleOwner::new())
        .err()
        .expect("implicit branch state must not escape the transaction");
    assert!(
        e.to_string().contains("implicit node state") && e.to_string().contains("else_branch"),
        "{e}"
    );
    Ok(())
}

#[test]
fn charge_both_arms_only_after_valid_binding() -> Check {
    let arm = || -> Result<GraphBuilder> {
        let mut b = builder();
        let x = b.input("x", DataType::Float32, vec![1.into()])?;
        let y = b.ops().onnx("Add", &[(&x).into(), Input::F32(1.)], &[])?;
        b.output("y", &y)?;
        Ok(b)
    };
    let size = 2 * arm()?.finish()?.num_nodes() + 1;
    for (nodes, bytes) in [(size, 7), (size - 1, 8), (size, 8)] {
        let mut root = GraphBuilder::new(Limits {
            max_nodes: nodes,
            max_inline_bytes: bytes,
        });
        let enabled = root.input("enabled", DataType::Bool, vec![])?;
        let x = root.input("x", DataType::Float32, vec![1.into()])?;
        let foreign = builder().input("x", DataType::Float32, vec![1.into()])?;
        let mut op = root.ops();
        assert!(op.tensor_if(&x, (arm()?, &[&x]), (arm()?, &[&x])).is_err());
        for wrong in [&foreign, &enabled] {
            assert!(
                op.tensor_if(&enabled, (arm()?, &[&x]), (arm()?, &[wrong]))
                    .is_err()
            );
        }
        let result = op.tensor_if(&enabled, (arm()?, &[&x]), (arm()?, &[&x]));
        if bytes < 8 || nodes < size {
            assert!(result.is_err());
            root.output("unaffected", &x)?;
            assert!(root.finish()?.subgraphs().is_empty());
        } else {
            let result = result?;
            assert!(op.check_inline_budget(1).is_err());
            assert!(op.unary("Abs", &x).is_err());
            root.output("y", &result[0])?;
            assert_eq!(root.finish()?.subgraphs().len(), 2);
        }
    }
    Ok(())
}

#[test]
fn bypassing_a_reshape_keeps_its_lexical_use_alive() -> Check {
    let arm = || -> Result<GraphBuilder> {
        let mut b = builder();
        let matrix = b.input("matrix", DataType::Float32, vec![2.into(), 2.into()])?;
        b.output("result", &matrix)?;
        Ok(b)
    };
    let mut g = builder();
    let enabled = g.input("enabled", DataType::Bool, vec![])?;
    let x = g.input("x", DataType::Float32, vec![4.into()])?;
    let mut op = g.ops();
    let matrix = op.reshape_to(&x, &[2, 2])?;
    let result = op.tensor_if(&enabled, (arm()?, &[&matrix]), (arm()?, &[&matrix]))?;
    let flat = op.reshape_to(&matrix, &[4])?;
    g.output("chosen", &result[0])?;
    g.output("flat", &flat)?;
    let graph = g.finish()?;
    assert!(graph.required_outer_names().is_empty());
    let deps = graph.captured_inputs_by_node();
    assert_eq!(deps.len(), 1);
    let capture = deps.values().next().unwrap()[0];
    assert_eq!(
        graph.node(graph.value(capture).producer().unwrap()).op_type,
        "Reshape"
    );
    Ok(())
}
