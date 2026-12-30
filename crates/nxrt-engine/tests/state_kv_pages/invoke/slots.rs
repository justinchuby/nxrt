//! Use graph-local names across sessions and one publication scope.
use super::*;
use nxrt_session::state::{SlotBinding, StateConflict, StateInputs, StateSlots, WriteOutcome};

fn binding<'a>(slot: &'a str, input: &'a str, successor: Option<&'a str>) -> SlotBinding<'a> {
    SlotBinding {
        slot,
        input,
        successor,
    }
}

fn pair_graph() -> anyhow::Result<Graph> {
    pair_graph_with_rows(Some(1))
}

fn pair_graph_with_rows(rows: Option<usize>) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 5,
        max_inline_bytes: 64,
    });
    let a = g.kv_state_input("a")?;
    let b = g.kv_state_input("b")?;
    let rows = match rows {
        Some(n) => n.into(),
        None => g.symbol("rows")?,
    };
    let x = g.input(
        "x",
        DataType::Float32,
        vec![1.into(), 1.into(), rows, 2.into()],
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
    Ok(g.finish()?)
}

fn pair(owner: &KvOwner) -> anyhow::Result<InvocationSession> {
    pair_with(owner, cpu()?)
}

fn pair_with(
    owner: &KvOwner,
    providers: ExecutionProviderOrder,
) -> anyhow::Result<InvocationSession> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&pair_graph()?))?;
    let (graph, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    assert!(graph.model_metadata_props.is_empty());
    Ok(InvocationSession::new(
        graph,
        weights,
        providers,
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
            assert_eq!(head.pin()?.get().get(name)?.history()?.length, 0);
        }
        if !limited {
            let pending = p.stage(head.reserve(base.version())?, &[("x", &x)])?;
            drop(pending);
            assert_eq!(store.live_page_counts()?, (0, 0));
            let output = p.run(head.reserve(base.version())?, &[("x", &x)])?;
            assert_eq!(
                output.outputs["z"].as_tensor().unwrap().to_vec_f32(),
                [4., 6.]
            );
            assert_eq!(output.state.version().epoch(), 1);
            assert!(matches!(
                head.reserve(base.version()),
                Err(StateConflict::Stale { .. })
            ));
            for name in ["first", "second"] {
                assert_eq!(output.state.get().get(name)?.history()?.length, 1);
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

    let mut reader = reader_session(owner)?.bind_slots(&[binding("first", "bank", None)])?;
    let read = reader.read(&head.pin()?, &[("query", &q)])?;
    assert_eq!(read.state.version(), old.version());
    assert_eq!(
        read.outputs["result"].as_tensor().unwrap().to_vec_f32(),
        [1., 2., 1., 2.]
    );
    let committed = pending.publish()?;
    assert_eq!(
        committed.outputs["context"]
            .as_tensor()
            .unwrap()
            .to_vec_f32(),
        [2., 3., 2., 3.]
    );
    let current = &committed.state;
    assert_eq!(current.get().get("first")?.history()?.length, 2);
    assert_eq!(current.get().get("second")?.history()?.length, 1);
    let read = reader.read(current, &[("query", &q)])?;
    assert_eq!(
        read.outputs["result"].as_tensor().unwrap().to_vec_f32(),
        [2., 3., 2., 3.]
    );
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
    assert_eq!(
        other.outputs["context"].as_tensor().unwrap().to_vec_f32(),
        [1., 2., 1., 2.]
    );
    assert_eq!(old.get().get("first")?.history()?.length, 1);
    assert_eq!(
        current.get().get("first")?.export()?[1].to_vec_f32(),
        [1., 2., 3., 4.]
    );
    assert_eq!(store.live_page_counts()?, (3, 1));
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
    assert!(bound.session().row_provider().is_some());
    let head = StateSlots::start(&[("history", bound.session().empty("kv_tensor_0")?)])?;
    let x = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let y = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    // Even an unobserved write must pass the input guards.
    let base = head.version()?;
    let wrong = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 1])?;
    assert!(
        bound
            .run(head.reserve(&base)?, &[("x", &wrong), ("y", &y)])
            .is_err()
    );
    assert_eq!(head.version()?, base);
    assert_eq!(store.live_page_counts()?, (0, 0));
    let results = bound.run(head.reserve(&base)?, &[("x", &x), ("y", &y)])?;
    assert!(results.outputs.is_empty());
    assert_eq!(
        results.state.get().get("history")?.export()?[0].to_vec_f32(),
        [3., 4.]
    );
    assert_eq!(store.live_page_counts()?, (1, 0));
    Ok(())
}

fn reader_graph() -> anyhow::Result<Graph> {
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
    Ok(g.finish()?)
}

fn reader_session(owner: KvOwner) -> anyhow::Result<InvocationSession> {
    Ok(InvocationSession::new(
        reader_graph()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[("bank", owner)],
    )?)
}

use nxrt_engine::managed::ManagedComponents;
use nxrt_metadata::WorkflowSpec;
use std::collections::BTreeMap;

fn program() -> anyhow::Result<WorkflowSpec> {
    Ok(serde_yaml::from_str(
        r#"
components:
  populate: {implementation: {kind: graph}}
  advance: {implementation: {kind: graph}}
  inspect: {implementation: {kind: graph}}
slot_groups:
  history:
    recovery: {branch_access: allowed, coordinate_with: [aux]}
    binding:
      slots:
        first:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: empty
          bindings:
            populate: {input: a, successor: a_out}
            advance: {input: kv_tensor_0, successor: next}
            inspect: {input: bank}
  aux:
    recovery: {branch_access: allowed}
    binding:
      slots:
        second:
          value_type: {domain: pkg.nxrt.state, name: KVCache}
          initializer: required
          bindings:
            populate: {input: b, successor: b_out}
"#,
    )?)
}

fn executors(owner: &KvOwner) -> anyhow::Result<BTreeMap<String, InvocationSession>> {
    Ok(BTreeMap::from([
        ("populate".into(), pair(owner)?),
        (
            "advance".into(),
            session(native::reload()?.0, cpu()?, owner)?,
        ),
        ("inspect".into(), reader_session(owner.clone())?),
    ]))
}

#[test]
fn managed_components_share_only_authorized_cuts() -> anyhow::Result<()> {
    let store = pool(16)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let mut spec = program()?;
    let sessions = executors(&owner)?;
    let x = Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?;
    let seed = sessions["populate"].initial("b", [x.clone(), x.clone()])?;
    let foreign = pair(&KvOwner::dense(8.try_into()?))?.empty("b")?;
    let mut components = ManagedComponents::bind(spec.view(), sessions)?;
    assert!(components.start(&[]).is_err());
    assert!(components.start(&[("second", foreign)]).is_err());
    assert!(
        components
            .start(&[("second", seed.clone()), ("second", seed.clone())])
            .is_err()
    );
    assert!(
        components
            .start(&[("second", seed.clone()), ("first", seed.clone())])
            .is_err()
    );
    let state = components.start(&[("second", seed.clone())])?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let query = [("query", &q)];
    assert!(components.run("inspect", &state, &query).is_err());
    assert_eq!(state.version()?.epoch(), 0);
    components.run("populate", &state, &[("x", &x)])?;
    let cut = state.version()?;
    assert_eq!(cut.epoch(), 1);
    assert!(components.run("advance", &state, &[]).is_err());
    assert_eq!(state.version()?, cut);
    let fork = state.fork()?;
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?;
    let inputs = [("q", &q), ("q2", &q), ("k", &row), ("v", &row)];
    components.run("advance", &fork, &inputs)?;
    assert_eq!(
        components.run("inspect", &fork, &query)?["result"]
            .as_tensor()
            .unwrap()
            .to_vec_f32(),
        [2., 3., 2., 3.]
    );
    assert_eq!(
        components.run("inspect", &state, &query)?["result"]
            .as_tensor()
            .unwrap()
            .to_vec_f32(),
        [1., 2., 1., 2.]
    );
    assert_eq!(state.version()?, cut);
    spec.slot_groups
        .get_mut("aux")
        .unwrap()
        .recovery
        .branch_access = nxrt_metadata::BranchAccess::Denied;
    let mut other = ManagedComponents::bind(spec.view(), executors(&owner)?)?;
    assert!(other.run("inspect", &state, &query).is_err());
    let denied = other.start(&[("second", seed)])?;
    assert!(denied.fork().is_err());
    assert!(denied.snapshot()?.fork_for_promotion().is_err());
    let error = denied
        .fork_for_replay(&denied.version()?, &denied.snapshot()?)
        .err()
        .unwrap();
    assert!(error.to_string().contains("branch_access"), "{error}");
    drop(denied);
    drop(fork);
    drop(state);
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn managed_admission_checks_actual_graph_type_lineage_and_owner() -> anyhow::Result<()> {
    let owner = KvOwner::dense(8.try_into()?);
    let mut sessions = executors(&owner)?;
    sessions.insert(
        "inspect".into(),
        reader_session(KvOwner::dense(8.try_into()?))?,
    );
    let mut spec = program()?;
    let error = ManagedComponents::bind(spec.view(), sessions)
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("different state owners"),
        "{error:#}"
    );
    for (name, successor) in [("Other", "a_out"), ("KVCache", "z"), ("KVCache", "missing")] {
        let slot = spec
            .slot_groups
            .get_mut("history")
            .unwrap()
            .binding
            .slots
            .get_mut("first")
            .unwrap();
        slot.value_type.name = name.into();
        slot.bindings.get_mut("populate").unwrap().successor = Some(successor.into());
        assert!(ManagedComponents::bind(spec.view(), executors(&owner)?).is_err());
    }
    for (group, id, successor) in [("history", "first", "b_out"), ("aux", "second", "a_out")] {
        spec.slot_groups
            .get_mut(group)
            .unwrap()
            .binding
            .slots
            .get_mut(id)
            .unwrap()
            .bindings
            .get_mut("populate")
            .unwrap()
            .successor = Some(successor.into());
    }
    let error = ManagedComponents::bind(spec.view(), executors(&owner)?)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("descended"), "{error:#}");
    Ok(())
}

#[path = "slots/collections.rs"]
mod collections;

#[path = "slots/recovery.rs"]
mod recovery;

#[path = "slots/weights.rs"]
mod weights;

#[path = "slots/workflow.rs"]
mod workflow;

#[path = "slots/chunk.rs"]
mod chunk;

#[path = "slots/hidden.rs"]
mod hidden;

#[path = "slots/framing.rs"]
mod framing;

#[path = "slots/sequence.rs"]
mod sequence;

#[path = "slots/portable.rs"]
mod portable;

#[path = "slots/coordinates.rs"]
mod coordinates;

#[path = "slots/latent.rs"]
mod latent;

#[path = "slots/segments.rs"]
mod segments;
