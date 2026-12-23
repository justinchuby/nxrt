//! Use graph-local names across sessions and one publication scope.
use super::*;
use nxrt_session::state::{SlotBinding, StateConflict, StateSlots, WriteOutcome};

fn binding<'a>(slot: &'a str, input: &'a str, successor: Option<&'a str>) -> SlotBinding<'a> {
    SlotBinding {
        slot,
        input,
        successor,
    }
}

fn pair(owner: &KvOwner) -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 5,
        max_inline_bytes: 64,
    });
    let a = g.kv_state_input("a")?;
    let b = g.kv_state_input("b")?;
    let x = g.input(
        "x",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into(), 2.into()],
    )?;
    let bias = g.ops().constant(&nxrt_ir::TensorData::from_raw(
        DataType::Float32,
        vec![2],
        [1f32, 2.].into_iter().flat_map(f32::to_le_bytes).collect(),
    ))?;
    let left = a.append(&mut g.ops(), &x, &x)?;
    let right = b.append(&mut g.ops(), &x, &x)?;
    let y = left.attention(&mut g.ops(), &x, None)?;
    let z = g.ops().add(&y, &bias)?;
    g.kv_state_output("a_out", &left)?;
    g.output("z", &z)?;
    g.kv_state_output("b_out", &right)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    Ok(InvocationSession::new(
        graph,
        weights,
        cpu()?,
        &[("a", owner.clone()), ("b", owner.clone())],
    )?)
}

const PAIR: [SlotBinding<'static>; 2] = [
    SlotBinding {
        slot: "second",
        input: "b",
        successor: Some("b_out"),
    },
    SlotBinding {
        slot: "first",
        input: "a",
        successor: Some("a_out"),
    },
];

#[test]
fn effects_authorize_only_explicit_matching_successors() -> anyhow::Result<()> {
    let owner = KvOwner::dense(4.try_into()?);
    for invalid in [
        binding("first", "a", Some("b_out")),
        binding("first", "a", Some("z")),
        binding("first", "a", None),
        binding("second", "a", Some("a_out")),
        binding("first", "b", Some("b_out")),
        binding("first", "x", Some("a_out")),
    ] {
        assert!(
            pair(&owner)?.bind_slots(&[PAIR[0], invalid]).is_err(),
            "{invalid:?}"
        );
    }
    assert!(pair(&owner)?.bind_slots(&PAIR[..1]).is_err());
    let mut p = pair(&owner)?.bind_slots(&PAIR)?;
    let empty = p.session().empty("a")?;
    assert!(StateSlots::start(&[("first", empty.clone()), ("first", empty.clone())]).is_err());
    let head = StateSlots::start(&[("first", empty)])?;
    let base = head.pin()?;
    let err = p.run(head.reserve(base.version())?, &[]).err().unwrap();
    assert!(err.to_string().contains("second"), "{err}");
    assert_eq!(head.version()?, *base.version());
    Ok(())
}

#[test]
fn partial_import_and_cancel_cannot_publish_any_slot() -> anyhow::Result<()> {
    let x = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    for limited in [true, false] {
        let store = if limited { one_page()? } else { pool(8)? };
        let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
        let mut p = pair(&owner)?.bind_slots(&PAIR)?;
        let head = StateSlots::start(&[
            ("first", p.session().empty("a")?),
            ("second", p.session().empty("b")?),
        ])?;
        let base = head.pin()?;
        let ticket = head.reserve(base.version())?;
        let receipt = ticket.receipt();
        let cancel = ticket.cancellation();
        let staged = p.stage(ticket, &[("x", &x)]);
        if limited {
            let error = staged.err().expect("a second import exceeds the grant");
            assert!(error.to_string().contains("paged KV"), "{error}");
        } else {
            let pending = staged?;
            assert_eq!(store.live_page_counts()?, (2, 0));
            assert_eq!(head.version()?, *base.version());
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            assert!(matches!(
                pending.publish(),
                Err(nxrt_session::SessionError::StateConflict(
                    StateConflict::Cancelled
                ))
            ));
        }
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert_eq!(store.live_page_counts()?, (0, 0));
        assert_eq!(head.version()?, *base.version());
        for name in ["first", "second"] {
            assert_eq!(head.pin()?.get().get(name)?.history().length, 0);
        }
        if !limited {
            let pending = p.stage(head.reserve(base.version())?, &[("x", &x)])?;
            drop(pending);
            assert_eq!(store.live_page_counts()?, (0, 0));
            let output = p.run(head.reserve(base.version())?, &[("x", &x)])?;
            assert_eq!(output.outputs["z"].to_vec_f32(), [4., 6.]);
            assert_eq!(output.state.version().epoch(), 1);
            assert!(matches!(
                head.reserve(base.version()),
                Err(StateConflict::Stale { .. })
            ));
            for name in ["first", "second"] {
                assert_eq!(output.state.get().get(name)?.history().length, 1);
            }
            let new = head.reserve(output.state.version())?.restore(&base)?;
            assert_eq!(new.epoch(), 2);
            assert_eq!(store.live_page_counts()?, (2, 0));
            drop(output);
            assert_eq!(store.live_page_counts()?, (0, 0));
        }
    }
    Ok(())
}

#[test]
fn renamed_ports_handoff_read_and_fork_at_one_committed_cut() -> anyhow::Result<()> {
    let store = pool(8)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let mut producer = pair(&owner)?.bind_slots(&PAIR)?;
    let head = StateSlots::start(&[
        ("first", producer.session().empty("a")?),
        ("second", producer.session().empty("b")?),
    ])?;
    let x = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let old = producer
        .run(head.reserve(&head.version()?)?, &[("x", &x)])?
        .state;
    drop(producer);
    let fork = old.fork();
    let mut consumer = session(native::reload()?.0, cpu()?, &owner)?.bind_slots(&[binding(
        "first",
        "kv_tensor_0",
        Some("next"),
    )])?;
    assert!(consumer.session().row_provider().is_some());
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    let inputs = [("q", &q), ("q2", &q), ("k", &row), ("v", &row)];
    assert!(consumer.read(&old, &inputs).is_err());
    let ticket = head.reserve(old.version())?;
    let pending = consumer.stage(ticket, &inputs)?;

    let mut g = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let bank = g.kv_state_input("bank")?;
    let query = g.input(
        "query",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into(), 2.into()],
    )?;
    let result = bank.attention(&mut g.ops(), &query, None)?;
    g.output("result", &result)?;
    let mut reader = InvocationSession::new(
        g.finish()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[("bank", owner)],
    )?
    .bind_slots(&[binding("first", "bank", None)])?;
    let read = reader.read(&head.pin()?, &[("query", &q)])?;
    assert_eq!(read.state.version(), old.version());
    assert_eq!(read.outputs["result"].to_vec_f32(), [1., 2., 1., 2.]);
    let committed = pending.publish()?;
    assert_eq!(committed.outputs["context"].to_vec_f32(), [2., 3., 2., 3.]);
    let current = &committed.state;
    assert_eq!(current.get().get("first")?.history().length, 2);
    assert_eq!(current.get().get("second")?.history().length, 1);
    let read = reader.read(current, &[("query", &q)])?;
    assert_eq!(read.outputs["result"].to_vec_f32(), [2., 3., 2., 3.]);
    assert!(
        reader
            .run(head.reserve(current.version())?, &[("query", &q)])
            .is_err()
    );
    assert_eq!(head.version()?, *current.version());
    assert!(matches!(
        fork.reserve(old.version()),
        Err(StateConflict::Foreign)
    ));
    let other = consumer.run(
        fork.reserve(&fork.version()?)?,
        &[("q", &q), ("q2", &q), ("k", &x), ("v", &x)],
    )?;
    assert_eq!(other.outputs["context"].to_vec_f32(), [1., 2., 1., 2.]);
    assert_eq!(old.get().get("first")?.history().length, 1);
    assert_eq!(
        current.get().get("first")?.export()?[1].to_vec_f32(),
        [1., 2., 3., 4.]
    );
    assert_eq!(store.live_page_counts()?, (4, 0));
    Ok(())
}

#[test]
fn only_the_selected_sibling_enters_the_head() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let state = g.kv_state_input("kv_tensor_0")?;
    let shape = vec![1.into(), 1.into(), 1.into(), 2.into()];
    let x = g.input("x", DataType::Float32, shape.clone())?;
    let y = g.input("y", DataType::Float32, shape)?;
    let left = state.append(&mut g.ops(), &x, &x)?;
    let right = state.append(&mut g.ops(), &y, &y)?;
    g.kv_state_output("left", &left)?;
    g.kv_state_output("right", &right)?;
    // Only one output can fit. Importing the unselected sibling would fail.
    let store = one_page()?;
    let owner = KvOwner::with_store(4.try_into()?, Arc::new(store.clone()));
    let mut bound = session(g.finish()?, cpu()?, &owner)?.bind_slots(&[binding(
        "history",
        "kv_tensor_0",
        Some("right"),
    )])?;
    let head = StateSlots::start(&[("history", bound.session().empty("kv_tensor_0")?)])?;
    let x = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let y = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    let results = bound.run(head.reserve(&head.version()?)?, &[("x", &x), ("y", &y)])?;
    assert!(results.outputs.is_empty());
    assert_eq!(
        results.state.get().get("history")?.export()?[0].to_vec_f32(),
        [3., 4.]
    );
    assert_eq!(store.live_page_counts()?, (1, 0));
    Ok(())
}
