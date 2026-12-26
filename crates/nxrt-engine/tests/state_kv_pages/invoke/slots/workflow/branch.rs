//! A loop joins a tensor carry and two independently versioned histories.
//! The write arm adds a delta and records the result. The empty arm resets
//! just the tensor to the incoming delta and preserves both opaque values.
use super::*;
use nxrt_metadata::{WorkflowBranchOutput, WorkflowNode, WorkflowStep};

fn conditional_history() -> anyhow::Result<WorkflowSpec> {
    let mut w = workflow()?;
    w.inputs.insert(
        "record".into(),
        serde_yaml::from_str(
            r#"
contract: {dtype: int64, shape: []}
role: {kind: opaque}
source: {kind: application, name: record}
"#,
        )?,
    );
    let WorkflowStep::Loop { steps, carried, .. } = &mut w.steps[0] else {
        unreachable!()
    };
    let write = WorkflowStep::Sequence {
        steps: std::mem::take(steps),
    };
    carried[0].next = "selected".into();
    steps.push(WorkflowStep::Branch {
        predicate: "record".into(),
        cases: BTreeMap::from([("1".into(), write)]),
        default: Some(Box::new(WorkflowStep::Sequence { steps: vec![] })),
        outputs: BTreeMap::from([(
            "selected".into(),
            WorkflowBranchOutput {
                cases: BTreeMap::from([("1".into(), "updated".into())]),
                default: Some("increment".into()),
            },
        )]),
    });
    Ok(w)
}

#[test]
fn branch_effects_rejoin_both_slot_chains_before_the_loop_backedge() -> anyhow::Result<()> {
    let w = conditional_history()?;
    let plan = nxrt_metadata::lowering::compile_workflow(w.view()).map_err(anyhow::Error::msg)?;
    let WorkflowNode::Sequence { nodes } = plan.graph() else {
        unreachable!()
    };
    let WorkflowNode::Loop {
        body,
        effects: carried,
        ..
    } = &nodes[0]
    else {
        unreachable!()
    };
    let WorkflowNode::Sequence { nodes: body } = body.as_ref() else {
        unreachable!()
    };
    let WorkflowNode::Branch {
        cases,
        effects: joins,
        ..
    } = &body[0]
    else {
        unreachable!()
    };
    let WorkflowNode::Sequence { nodes: arm } = &cases["1"] else {
        unreachable!()
    };
    let WorkflowNode::Invoke {
        effects: writes, ..
    } = &arm[1]
    else {
        unreachable!()
    };
    assert_eq!(joins.len(), 2);
    for key in ["state:left", "state:right"] {
        let edge = &carried[key];
        let join = &joins[key];
        assert_eq!(edge.incoming, plan.initial_effects()[key]);
        assert_eq!(join.incoming, edge.body_input);
        assert_eq!(join.default.as_ref(), Some(&join.incoming));
        assert_eq!(writes[key].consumes, join.incoming);
        assert_eq!(join.cases["1"], writes[key].produces);
        assert_ne!(join.cases["1"], join.incoming);
        assert_eq!(edge.body_output, join.produces);
    }
    let WorkflowNode::Invoke { effects: reads, .. } = &nodes[1] else {
        unreachable!()
    };
    assert_eq!(reads["state:left"].consumes, carried["state:left"].produces);
    assert!(!reads.contains_key("state:right"));
    Ok(())
}

#[test]
fn skipped_writes_and_cancelled_joins_preserve_exact_mixed_history() -> anyhow::Result<()> {
    let mut w = conditional_history()?;
    // A session carry resumes from the selected branch result or the fork's
    // earlier result. An invocation carry starts at the seed on both paths.
    check_history(&w, [12., 14.], [4., 6.])?;
    let cell = w.state.get_mut("accumulator").unwrap();
    cell.scope = nxrt_metadata::WorkflowStateScope::Invocation;
    cell.release_boundary = Some(nxrt_metadata::StateReleaseBoundary::Invocation);
    check_history(&w, [2., 4.], [2., 4.])
}

fn assert_history(
    state: &nxrt_engine::managed::ManagedWorkflowState,
    sequence: &[f32],
) -> anyhow::Result<()> {
    let expected: Vec<_> = sequence.iter().flat_map(|&x| [x, x]).collect();
    for slot in ["left", "right"] {
        for tensor in state.export_kv(slot)? {
            assert_eq!(tensor.to_vec_f32(), expected, "slot {slot}");
        }
    }
    Ok(())
}

fn check_history(
    w: &WorkflowSpec,
    parent_tail: [f32; 2],
    fork_tail: [f32; 2],
) -> anyhow::Result<()> {
    let turn = |delta, record: bool| -> anyhow::Result<_> {
        Ok(request(delta)?.with_input("record", Value::from_slice_i64(&[i64::from(record)], &[])?))
    };
    let store = pool(64)?;
    let owner = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
    let mut program = bind(w, &owner)?;
    let mut state = program.start(&[])?;
    let first = program.run(&mut state, turn(1., true)?)?;
    assert_eq!(first["average"].to_vec_f32()?, [1.5; 4]);
    let mut fork = program.fork(&state)?;
    let before = store.live_page_counts()?;

    // Keep [1, 2] in both slots while the tensor cell resets to 10.
    let skipped = program.run(&mut state, turn(10., false)?)?;
    assert_eq!(skipped["average"].to_vec_f32()?, [1.5; 4]);
    assert_eq!(state.turn(), 2);
    assert_eq!(store.live_page_counts()?, before);
    for record in [false, true] {
        let control = GenerationControl::new();
        let cancel = control.clone();
        let control = control.with_checkpoint(move |at| {
            if at == GenerationBoundary::AfterBranch {
                assert!(cancel.cancel());
            }
            Ok(())
        });
        let error = program
            .run(
                &mut state,
                turn(100., record)?.with_generation_control(control),
            )
            .err()
            .unwrap();
        assert!(error.is::<nxrt_engine::GenerationCancelled>(), "{error:#}");
        assert_eq!(state.turn(), 2);
        assert_eq!(store.live_page_counts()?, before);
    }
    assert_history(&state, &[1., 2.])?;
    assert_history(&fork, &[1., 2.])?;
    // The session case appends [12, 14] or [4, 6]. Invocation-local cells
    // append [2, 4]. Both retain the original [1, 2] opaque prefix.
    let parent = program.run(&mut state, turn(2., true)?)?;
    let mean = |tail: [f32; 2]| (3. + tail[0] + tail[1]) / 4.;
    assert_eq!(parent["average"].to_vec_f32()?, [mean(parent_tail); 4]);
    assert_history(&state, &[1., 2., parent_tail[0], parent_tail[1]])?;
    drop(state);
    let child = program.run(&mut fork, turn(2., true)?)?;
    assert_eq!(child["average"].to_vec_f32()?, [mean(fork_tail); 4]);
    assert_history(&fork, &[1., 2., fork_tail[0], fork_tail[1]])?;
    drop(fork);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn a_join_cannot_capture_a_value_from_an_unselected_arm() -> anyhow::Result<()> {
    let mut w = conditional_history()?;
    let WorkflowStep::Loop { steps, .. } = &mut w.steps[0] else {
        unreachable!()
    };
    let WorkflowStep::Branch { outputs, .. } = &mut steps[0] else {
        unreachable!()
    };
    outputs.get_mut("selected").unwrap().default = Some("updated".into());
    let store = pool(16)?;
    let owner = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
    let error = bind(&w, &owner)
        .err()
        .expect("updated exists only on the write arm");
    let message = format!("{error:#}");
    assert!(
        message.contains("selected") && message.contains("updated"),
        "{message}"
    );
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
