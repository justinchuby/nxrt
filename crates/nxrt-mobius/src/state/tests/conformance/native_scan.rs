//! Explicit recurrent state across variable-size sequence chunks.
use super::*;
use crate::builder::ScanAxis::{Forward, Reverse};
use nxrt_ir::{Attribute, state::native_schema};
use nxrt_session::state::{BundleOwner, SlotBinding, StateSlots, WriteOutcome};

type Check<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn update(trace: bool) -> Check<GraphBuilder> {
    let mut g = builder();
    let h = g.input("prior", DataType::Float32, vec![2.into()])?;
    let x = g.input("frame", DataType::Float32, vec![2.into()])?;
    let indices = g.input("indices", DataType::Int64, vec![2.into()])?;
    let mut op = g.ops();
    let prior = op.onnx("Gather", &[(&h).into(), (&indices).into()], &[])?;
    let next = op.add(&prior, &x)?;
    g.output("next", &next)?;
    if trace {
        g.output("row", &next)?;
        g.output("mirror", &next)?;
    }
    Ok(g)
}

fn checkpoint(g: &mut GraphBuilder) -> Check<StateBundle> {
    let state = g.bundle_input(
        "checkpoint",
        BundleSpec {
            schema: "example.recurrent.v1".into(),
            fields: vec![BundleField {
                name: "hidden".into(),
                dtype: DataType::Float32,
                shape: vec![2.into()],
            }],
        },
    )?;
    Ok(state)
}

fn recurrent(trace: bool) -> Check<Graph> {
    let mut g = builder();
    let t = g.symbol("frames")?;
    let x = g.input("x", DataType::Float32, vec![2.into(), t])?;
    let order = g.input("order", DataType::Int64, vec![t, 2.into()])?;
    let state = checkpoint(&mut g)?;
    let mut op = g.ops();
    let h = state.read(&mut op)?;
    let axes = [Forward(0), Reverse(-1)];
    let result = op.tensor_scan(
        &[&h[0]],
        &[(&x, Forward(-1)), (&order, Reverse(0))],
        if trace { &axes } else { &[] },
        update(trace)?,
    )?;
    let updated = state.replace(&mut op, &[("hidden", &result.carried[0])])?;
    g.bundle_output("updated", &updated)?;
    if trace {
        g.output("rows", &result.scans[0])?;
        g.output("mirror", &result.scans[1])?;
    }
    Ok(g.finish()?)
}

#[test]
fn chunked_scan_retries_the_whole_sequence_and_hands_off_the_final_carry() -> Check {
    let graph = recurrent(true)?;
    let owner = BundleOwner::new();
    let ports = [SlotBinding {
        slot: "stream",
        input: "checkpoint",
        successor: Some("updated"),
    }];
    let mut step = open_checkpoint(&graph, &owner)?.bind_slots(&ports)?;
    let init = step
        .session()
        .initial_fields("checkpoint", vec![("hidden", float(&[2], &[1., 2.]))])?;
    let head = StateSlots::start(&[("stream", init)])?;
    let cold = head.pin()?;
    let split = cold.fork();
    let x = float(&[2, 3], &[1., 2., 3., 10., 20., 30.]);
    // Order is read backwards. Only the final iteration uses index 2.
    let bad = int(&[3, 2], &[2, 1, 1, 0, 1, 0]);
    let e = step
        .run(head.reserve(cold.version())?, &[("x", &x), ("order", &bad)])
        .err()
        .expect("last Gather must fail");
    assert!(e.to_string().contains("Gather"), "{e}");
    assert_eq!(&head.version()?, cold.version());

    let order = int(&[3, 2], &[0, 1, 1, 0, 1, 0]);
    let feeds = [("x", &x), ("order", &order)];
    let ticket = head.reserve(cold.version())?;
    let cancel = ticket.cancellation();
    let staged = step.stage(ticket, &feeds)?;
    let rows = staged.inspect()?["rows"].as_tensor().unwrap().to_vec_f32();
    assert_eq!(rows, [3., 11., 13., 23., 16., 53.]);
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(staged.publish().is_err());
    assert_eq!(&head.version()?, cold.version());
    drop(step);
    let mut retry = open_checkpoint(&graph, &owner)?.bind_slots(&ports)?;
    let done = retry.run(head.reserve(cold.version())?, &feeds)?;
    assert_eq!(done.outputs["rows"].as_tensor().unwrap().to_vec_f32(), rows);
    let mirror = done.outputs["mirror"].as_tensor().unwrap();
    assert_eq!(mirror.shape, [2, 3]);
    assert_eq!(mirror.to_vec_f32(), [16., 13., 3., 53., 23., 11.]);

    let mut first = open_checkpoint(&recurrent(false)?, &owner)?.bind_slots(&ports)?;
    let prefix = first.run(
        split.reserve(&split.version()?)?,
        &[
            ("x", &float(&[2, 1], &[1., 10.])),
            ("order", &int(&[1, 2], &[1, 0])),
        ],
    )?;
    assert!(prefix.outputs.is_empty());
    drop(first);
    let empty = retry.run(
        split.reserve(prefix.state.version())?,
        &[("x", &float(&[2, 0], &[])), ("order", &int(&[0, 2], &[]))],
    )?;
    assert_eq!(empty.outputs["rows"].as_tensor().unwrap().shape, [0, 2]);
    assert_eq!(empty.outputs["mirror"].as_tensor().unwrap().shape, [2, 0]);
    assert_eq!(
        empty.state.get().get("stream")?.export_fields()?[0]
            .1
            .to_vec_f32(),
        [3., 11.]
    );
    let tail = retry.run(
        split.reserve(empty.state.version())?,
        &[
            ("x", &float(&[2, 2], &[2., 3., 20., 30.])),
            ("order", &int(&[2, 2], &[0, 1, 1, 0])),
        ],
    )?;
    assert_eq!(
        tail.outputs["rows"].as_tensor().unwrap().to_vec_f32(),
        rows[2..]
    );
    for state in [tail.state, done.state] {
        assert_eq!(
            state.get().get("stream")?.export_fields()?[0]
                .1
                .to_vec_f32(),
            [16., 53.]
        );
    }
    Ok(())
}

#[test]
fn scan_rejects_bad_boundaries_before_execution() -> Check {
    let graph = recurrent(true)?;
    let (id, key) = graph.subgraphs().keys().next().unwrap().clone();
    for (attr, value) in [
        ("num_scan_inputs", Attribute::Int(0)),
        ("num_scan_inputs", Attribute::Int(i64::MAX)),
        ("scan_input_axes", Attribute::Ints(vec![-3, 0])),
        ("scan_output_axes", Attribute::Ints(vec![0, 2])),
        ("scan_input_directions", Attribute::Ints(vec![1])),
        ("scan_output_directions", Attribute::Ints(vec![0, 2])),
        ("scan_output_axes", Attribute::Int(0)),
        ("directions", Attribute::Ints(vec![0, 1])),
    ] {
        let mut bad = graph.clone();
        bad.node_mut(id).attributes_mut().insert(attr.into(), value);
        let e = native_schema(&bad).unwrap_err();
        assert!(e.contains(attr), "{e}");
    }
    let mut bad = graph.clone();
    let order = bad.inputs()[1];
    bad.value_mut(order).set_shape(vec![5.into(), 2.into()]);
    let e = native_schema(&bad).unwrap_err();
    assert!(e.contains("iteration dimension"), "{e}");
    let mut bad = graph.clone();
    let output = bad.outputs()[2];
    bad.value_mut(output).set_shape(vec![2.into(), 1.into()]);
    let e = native_schema(&bad).unwrap_err();
    assert!(e.contains("Scan output 2"), "{e}");
    let mut bad = graph;
    let body = bad.subgraph_mut(id, &key).unwrap();
    let h = body.outputs()[0];
    body.value_mut(h).set_shape(vec![3.into()]);
    let e = native_schema(&bad).unwrap_err();
    assert!(e.contains("carry 0"), "{e}");
    Ok(())
}

#[test]
fn scan_can_map_an_explicit_field_with_a_nested_branch() -> Check {
    let arm = |op: &str| -> Check<GraphBuilder> {
        let mut g = builder();
        let x = g.input("x", DataType::Float32, vec![])?;
        let y = g.ops().unary(op, &x)?;
        g.output("value", &y)?;
        Ok(g)
    };
    let mut body = builder();
    let x = body.input("scalar", DataType::Float32, vec![])?;
    let mut op = body.ops();
    let positive = op.onnx("Greater", &[(&x).into(), Input::F32(0.)], &[])?;
    let y = op.tensor_if(&positive, (arm("Neg")?, &[&x]), (arm("Identity")?, &[&x]))?;
    body.output("value", &y[0])?;
    let mut g = builder();
    let state = checkpoint(&mut g)?;
    let mut op = g.ops();
    let h = state.read(&mut op)?;
    let map = op.tensor_scan(&[], &[(&h[0], Forward(0))], &[Forward(0)], body)?;
    assert!(map.carried.is_empty());
    let updated = state.replace(&mut op, &[("hidden", &map.scans[0])])?;
    g.bundle_output("updated", &updated)?;
    let mut graph = g.finish()?;
    let owner = BundleOwner::new();
    let mut step = open_checkpoint(&graph, &owner)?.bind_slots(&[SlotBinding {
        slot: "stream",
        input: "checkpoint",
        successor: Some("updated"),
    }])?;
    let init = step
        .session()
        .initial_fields("checkpoint", vec![("hidden", float(&[2], &[1., -2.]))])?;
    let head = StateSlots::start(&[("stream", init)])?;
    let done = step.run(head.reserve(&head.version()?)?, &[])?;
    assert_eq!(
        done.state.get().get("stream")?.export_fields()?[0]
            .1
            .to_vec_f32(),
        [-1., -2.]
    );

    // An implicit generator inside an arm is outside the checkpoint.
    let body = graph.subgraph_values_mut().next().unwrap();
    let arm = body.subgraph_values_mut().next().unwrap();
    let id = arm.value(arm.outputs()[0]).producer().unwrap();
    let node = arm.node(id);
    arm.replace_node(
        id,
        nxrt_ir::Node::new(
            id,
            "RandomUniformLike",
            node.inputs().to_vec(),
            node.output_values().collect(),
        ),
    );
    let err = open_checkpoint(&graph, &owner).err().expect("hidden state");
    assert!(err.to_string().contains("implicit node state"), "{err}");
    Ok(())
}

#[test]
fn rejected_scan_does_not_spend_the_body_budget() -> Check {
    let size = update(false)?.finish()?.num_nodes() + 1;
    let mut g = GraphBuilder::new(Limits {
        max_nodes: size,
        max_inline_bytes: 0,
    });
    let a = g.symbol("a")?;
    let b = g.symbol("b")?;
    let x = g.input("x", DataType::Float32, vec![a, 2.into()])?;
    let order = g.input("order", DataType::Int64, vec![a, 2.into()])?;
    let other = g.input("other", DataType::Int64, vec![b, 2.into()])?;
    let initial = g.input("initial", DataType::Float32, vec![2.into()])?;
    let mut op = g.ops();
    let seq = [(&x, Forward(0)), (&order, Forward(0))];
    for invalid in [
        &[][..],
        &[(&x, Forward(0)), (&other, Forward(0))],
        &[(&x, Reverse(i64::MIN)), (&order, Forward(0))],
    ] {
        assert!(
            op.tensor_scan(&[&initial], invalid, &[], update(false)?)
                .is_err()
        );
    }
    let result = op.tensor_scan(&[&initial], &seq, &[], update(false)?)?;
    assert!(op.unary("Abs", &initial).is_err());
    g.output("result", &result.carried[0])?;
    assert_eq!(g.finish()?.num_nodes(), 1);
    Ok(())
}
