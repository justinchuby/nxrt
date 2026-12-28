//! Optional stochastic update with an explicit stream and no hidden draws.
use super::*;
use nxrt_ir::{Node, NodeId, state::native_schema};
use nxrt_session::state::{BundleOwner, SlotBinding, StateSlots, WriteOutcome};

type Check<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn arms() -> Check<(GraphBuilder, GraphBuilder)> {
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

    Ok((yes, no))
}

fn checkpoint(root: &mut GraphBuilder) -> Check<StateBundle> {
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
    Ok(checkpoint)
}

fn conditional() -> Check<Graph> {
    let (yes, no) = arms()?;
    let mut root = builder();
    let enabled = root.input("enabled", DataType::Bool, vec![])?;
    let indices = root.input("order", DataType::Int64, vec![4.into()])?;
    let checkpoint = checkpoint(&mut root)?;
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

// Only the second iteration gathers and draws. A skipped row must leave
// both fields unchanged. Each builder starts with its own value names.
fn conditional_loop() -> Check<Graph> {
    let (yes, no) = arms()?;
    let mut body = builder();
    let i = body.input("i", DataType::Int64, vec![])?;
    let keep = body.input("continue", DataType::Bool, vec![])?;
    let x = body.input("x", DataType::Float32, vec![4.into()])?;
    let r = body.input("r", DataType::Uint32, vec![6.into()])?;
    let idx = body.input("indices", DataType::Int64, vec![4.into()])?;
    let update = body
        .ops()
        .onnx("Equal", &[(&i).into(), Input::I64(1)], &[])?;
    let result = body
        .ops()
        .tensor_if(&update, (yes, &[&x, &r, &idx]), (no, &[&x, &r]))?;
    body.output("again", &keep)?;
    body.output("latent", &result[0])?;
    body.output("stream", &result[1])?;
    body.output("order", &idx)?;
    body.output("trace", &result[0])?;

    let mut root = builder();
    let trips = root.input("trips", DataType::Int64, vec![])?;
    let start = root.input("start", DataType::Bool, vec![])?;
    let idx = root.input("order", DataType::Int64, vec![4.into()])?;
    let state = checkpoint(&mut root)?;
    let mut op = root.ops();
    let fields = state.read(&mut op)?;
    let step = op.tensor_loop(&trips, &start, &[&fields[0], &fields[1], &idx], body)?;
    let updated = state.replace(
        &mut op,
        &[("latent", &step.carried[0]), ("stream", &step.carried[1])],
    )?;
    root.bundle_output("updated", &updated)?;
    root.output("trace", &step.scans[0])?;
    Ok(root.finish()?)
}

#[test]
fn loop_commits_only_selected_draws_and_rolls_back_a_late_failure() -> Check {
    let graph = conditional_loop()?;
    let owner = BundleOwner::new();
    let ports = [SlotBinding {
        slot: "solver",
        input: "checkpoint",
        successor: Some("updated"),
    }];
    let mut step = open_checkpoint(&graph, &owner)?.bind_slots(&ports)?;
    let initial = [0., 2., 4., 6.];
    let init = step.session().initial_fields(
        "checkpoint",
        vec![
            ("latent", float(&[4], &initial)),
            ("stream", Tensor::zeros(DataType::Uint32, vec![6])?),
        ],
    )?;
    let head = StateSlots::start(&[("solver", init)])?;
    let bad = int(&[4], &[10, 1, 2, 3]);
    let start = boolean(true);
    let one = int(&[], &[1]);
    let short = step.run(
        head.reserve(&head.version()?)?,
        &[("trips", &one), ("start", &start), ("order", &bad)],
    )?;
    assert_eq!(
        short.outputs["trace"].as_tensor().unwrap().to_vec_f32(),
        initial
    );
    let base = short.state.version();
    let three = int(&[], &[3]);
    let e = step
        .run(
            head.reserve(base)?,
            &[("trips", &three), ("start", &start), ("order", &bad)],
        )
        .err()
        .expect("selected invalid index");
    assert!(e.to_string().contains("Gather"), "{e}");
    assert_eq!(&head.version()?, base);

    let good = int(&[4], &[0, 1, 2, 3]);
    let feeds = [("trips", &three), ("start", &start), ("order", &good)];
    let ticket = head.reserve(base)?;
    let cancel = ticket.cancellation();
    let staged = step.stage(ticket, &feeds)?;
    let trace = staged.inspect()?["trace"].as_tensor().unwrap().to_vec_f32();
    let after = [1., 2., 1., 2.];
    assert_eq!(trace, [initial, after, after].concat());
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(staged.publish().is_err());
    drop(step);
    let mut retry = open_checkpoint(&graph, &owner)?.bind_slots(&ports)?;
    let done = retry.run(head.reserve(base)?, &feeds)?;
    assert_eq!(
        done.outputs["trace"].as_tensor().unwrap().to_vec_f32(),
        trace
    );
    let fields = done.state.get().get("solver")?.export_fields()?;
    assert_eq!(fields[0].1.to_vec_f32(), after);
    assert_eq!(
        fields[1].1.as_bytes(),
        [1u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
    );
    Ok(())
}

#[test]
fn nested_branch_cannot_reach_around_a_loop_or_hide_an_implicit_draw() -> Check {
    let mut graph = conditional_loop()?;
    // A direct capture of the outer order tensor would have exactly
    // the expected dtype and extent. The closed loop must still reject it.
    let body = graph.subgraph_values_mut().next().unwrap();
    let (id, _) = body.subgraphs().keys().next().unwrap().clone();
    let arm = body.subgraph_mut(id, &"then_branch".into()).unwrap();
    let idx = arm
        .values()
        .iter()
        .find(|(id, v)| {
            v.is_source() && !arm.is_initializer(*id) && v.tensor_dtype() == Some(DataType::Int64)
        })
        .unwrap()
        .0;
    let name = arm.value(idx).name.clone();
    arm.value_mut(idx).set_name(Some("order".into()));
    let e = native_schema(&graph).unwrap_err();
    assert!(
        e.contains("then_branch") && e.contains("capture") && e.contains("order"),
        "{e}"
    );

    let body = graph.subgraph_values_mut().next().unwrap();
    body.subgraph_mut(id, &"then_branch".into())
        .unwrap()
        .value_mut(idx)
        .set_name(name);
    let arm = body.subgraph_mut(id, &"else_branch".into()).unwrap();
    let x = arm
        .values()
        .iter()
        .find(|(id, v)| {
            v.is_source() && !arm.is_initializer(*id) && v.tensor_dtype() == Some(DataType::Float32)
        })
        .unwrap()
        .0;
    let noise = arm.create_named_value("noise", DataType::Float32, vec![4.into()]);
    arm.insert_node(Node::new(
        NodeId(0),
        "RandomUniformLike",
        vec![Some(x)],
        vec![noise],
    ));
    let mut outputs = arm.outputs().to_vec();
    outputs[0] = noise;
    arm.set_outputs(outputs);
    let e = open_checkpoint(&graph, &BundleOwner::new())
        .err()
        .expect("all scopes need explicit streams");
    let text = e.to_string();
    assert!(
        text.contains("implicit node state")
            && text.contains("body")
            && text.contains("else_branch"),
        "{text}"
    );
    Ok(())
}

fn unary_arm(op: &str) -> Check<GraphBuilder> {
    let mut g = builder();
    let x = g.input("x", DataType::Float32, vec![4.into()])?;
    let y = g.ops().unary(op, &x)?;
    g.output("y", &y)?;
    Ok(g)
}

// No positional edge in the outer arm mentions x. Only the innermost
// readers use it, and its lexical dependency must survive serialization.
fn nested_arm(mut g: GraphBuilder, inner: Option<GraphBuilder>) -> Check<GraphBuilder> {
    let enabled = g.input("enabled", DataType::Bool, vec![])?;
    let x = g.input("x", DataType::Float32, vec![4.into()])?;
    let simple = unary_arm("Identity")?;
    let result = if let Some(inner) = inner {
        g.ops()
            .tensor_if(&enabled, (inner, &[&enabled, &x]), (simple, &[&x]))?
    } else {
        g.ops()
            .tensor_if(&enabled, (unary_arm("Neg")?, &[&x]), (simple, &[&x]))?
    };
    g.output("y", &result[0])?;
    Ok(g)
}

fn loop_arm() -> Check<GraphBuilder> {
    let mut body = builder();
    body.input("iteration", DataType::Int64, vec![])?;
    let keep = body.input("continue", DataType::Bool, vec![])?;
    let x = body.input("x", DataType::Float32, vec![4.into()])?;
    let next = body.ops().unary("Abs", &x)?;
    body.output("keep", &keep)?;
    body.output("next", &next)?;
    let mut g = builder();
    let n = g.input("n", DataType::Int64, vec![])?;
    let start = g.input("start", DataType::Bool, vec![])?;
    let x = g.input("x", DataType::Float32, vec![4.into()])?;
    let step = g.ops().tensor_loop(&n, &start, &[&x], body)?;
    g.output("result", &step.carried[0])?;
    Ok(g)
}

#[test]
fn transitive_tensor_capture_preserves_the_source_across_arms() -> Check {
    let mut g = builder();
    let outer = g.input("outer", DataType::Bool, vec![])?;
    let inner = g.input("inner", DataType::Bool, vec![])?;
    let n = g.input("trips", DataType::Int64, vec![])?;
    let state = checkpoint(&mut g)?;
    let mut op = g.ops();
    let fields = state.read(&mut op)?;
    let x = &fields[0];
    let result = op.tensor_if(
        &outer,
        (nested_arm(builder(), None)?, &[&inner, x]),
        (loop_arm()?, &[&n, &inner, x]),
    )?;
    let next = state.replace(&mut op, &[("latent", &result[0]), ("stream", &fields[1])])?;
    g.bundle_output("updated", &next)?;
    let graph = g.finish()?;
    let owner = BundleOwner::new();
    let mut step = open_checkpoint(&graph, &owner)?.bind_slots(&[SlotBinding {
        slot: "solver",
        input: "checkpoint",
        successor: Some("updated"),
    }])?;
    let x = [-1., 2., -3., 4.];
    let init = step.session().initial_fields(
        "checkpoint",
        vec![
            ("latent", float(&[4], &x)),
            ("stream", Tensor::zeros(DataType::Uint32, vec![6])?),
        ],
    )?;
    let cold = StateSlots::start(&[("solver", init)])?.pin()?;
    for (outer, inner, expected) in [
        (false, false, x),
        (false, true, x.map(f32::abs)),
        (true, false, x),
        (true, true, x.map(|n| -n)),
    ] {
        let head = cold.fork();
        let done = step.run(
            head.reserve(&head.version()?)?,
            &[
                ("outer", &boolean(outer)),
                ("inner", &boolean(inner)),
                ("trips", &int(&[], &[2])),
            ],
        )?;
        assert_eq!(
            done.state.get().get("solver")?.export_fields()?[0]
                .1
                .to_vec_f32(),
            expected
        );
    }
    Ok(())
}

#[test]
fn nested_arms_count_every_node_and_bound_graph_depth() -> Check {
    // Two If owners, two leaves in the inner arm and one outer leaf.
    for max_nodes in [4, 5] {
        let root = GraphBuilder::new(Limits {
            max_nodes,
            max_inline_bytes: 0,
        });
        let result = nested_arm(root, Some(nested_arm(builder(), None)?));
        if max_nodes == 4 {
            assert!(result.err().unwrap().to_string().contains("max_nodes"));
        } else {
            result?.finish()?;
        }
    }
    let mut arm = nested_arm(builder(), None)?;
    for _ in 1..16 {
        arm = nested_arm(builder(), Some(arm))?;
    }
    let e = nested_arm(builder(), Some(arm))
        .err()
        .expect("unbounded control nesting");
    assert!(e.to_string().contains("nesting exceeds 16"), "{e}");
    Ok(())
}

#[test]
fn tensor_export_reserves_nested_names_and_builds_reproducibly() -> Check {
    use nxrt_loader::{Model, encode_model};
    let mut graph = conditional_loop()?;
    assert_eq!(
        encode_model(&Model::new(&graph))?,
        encode_model(&Model::new(&conditional_loop()?))?
    );
    let body = graph.subgraph_values_mut().next().unwrap();
    let arm = body.subgraph_values_mut().next().unwrap();
    let output = arm.outputs()[0];
    arm.value_mut(output).set_name(Some("state_field_0".into()));
    let export = nxrt_ir::state::NativeStateGraph::new(graph, &[])?.lower()?;
    assert!(
        export
            .graph
            .values()
            .values()
            .all(|v| v.name.as_deref() != Some("state_field_0"))
    );
    assert!(export.graph.required_outer_names().is_empty());
    encode_model(&Model::new(&export.graph))?;
    Ok(())
}
