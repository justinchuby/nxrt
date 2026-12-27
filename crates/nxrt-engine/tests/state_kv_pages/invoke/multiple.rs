//! Two histories share a producer but have different readers and store limits.
use super::*;
use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
use nxrt_session::state::{SlotBinding, StateSlots, WriteOutcome};

fn graph(read_parent: bool, project: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 16,
        max_inline_bytes: 128,
    });
    let a = g.kv_state_input("a")?;
    let b = g.kv_state_input("b")?;
    let tokens = g.symbol("tokens")?;
    let length = g.symbol("length")?;
    let shape = vec![1.into(), 1.into(), tokens, 2.into()];
    let x = g.input("x", DataType::Float32, shape.clone())?;
    let value = g.input("value", DataType::Float32, shape.clone())?;
    let q = g.input("q", DataType::Float32, shape)?;
    let wide = g.input(
        "wide",
        DataType::Float32,
        vec![1.into(), 2.into(), tokens, 2.into()],
    )?;
    let mask = g.input(
        "mask",
        DataType::Bool,
        vec![1.into(), 1.into(), tokens, length],
    )?;
    let mut op = g.ops();
    let (left, right) = if project {
        let bias = op.constant(&nxrt_ir::TensorData::from_raw(
            DataType::Float32,
            vec![2],
            [1f32, -1.].into_iter().flat_map(f32::to_le_bytes).collect(),
        ))?;
        let k = op.add(&x, &bias)?;
        let left = a.append(&mut op, &k, &value)?;
        let right = b.append(&mut op, &k, &x)?;
        (left, right)
    } else {
        (
            a.append(&mut op, &x, &value)?,
            b.append(&mut op, &value, &x)?,
        )
    };
    let z = right.attention(&mut op, &wide, Some(&mask))?;
    let y = left.attention(&mut op, &q, None)?;
    let extra = if read_parent { &b } else { &right }.attention(&mut op, &wide, None)?;
    g.kv_state_output("b_out", &right)?;
    g.output("y", &y)?;
    g.output("both", &extra)?;
    g.kv_state_output("a_out", &left)?;
    g.output("z", &z)?;
    Ok(g.finish()?)
}

fn open(a: KvOwner, b: KvOwner) -> anyhow::Result<InvocationSession> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph(false, true)?))?;
    let (g, weights) =
        nxrt_loader::load_model_ir_bytes_with_weights(&bytes, ".", &Default::default())?;
    Ok(InvocationSession::new(
        g,
        weights,
        cpu()?,
        &[("b", b), ("a", a)],
    )?)
}

#[test]
fn row_claim_covers_all_nodes_or_declines() -> anyhow::Result<()> {
    for parent in [false, true] {
        let g = graph(parent, true)?;
        let roots = g.inputs()[..2]
            .iter()
            .map(|&input| NativeKvInput {
                input,
                capacity: 8.try_into().unwrap(),
            })
            .collect::<Vec<_>>();
        let admitted = NativeStateGraph::new(g, &roots).map_err(anyhow::Error::msg)?;
        let part = admitted.partition_kv_rows();
        let part = part.expect("independent appends and optional parent read");
        assert!(std::ptr::eq(
            part.plan.as_ref(),
            admitted.plan().kv().unwrap()
        ));
        assert_eq!(part.waves.len(), 1);
        let prefix = part.waves[0].projections.as_ref().unwrap();
        assert_eq!(prefix.nodes().len(), 1);
        assert_eq!(prefix.outputs().len(), 1);
        assert_eq!(part.regions.len(), 2 + usize::from(parent));
        assert_eq!(
            part.regions
                .iter()
                .filter(|(_, w)| w.successor.is_none())
                .count(),
            usize::from(parent)
        );
        for (region, w) in &part.regions {
            assert_eq!(region.appends(), w.successor.is_some());
            if !region.appends() {
                assert_eq!(w.history, roots[1].input);
                assert!(w.projections.is_empty());
                assert_eq!(region.plan().operations().len(), 2);
                continue;
            }
            assert_eq!(w.projections.len(), 1);
            assert_eq!(w.projections[0].1, prefix.outputs()[0]);
            assert_eq!(region.plan().operations().len(), 2 + region.readers());
            assert_eq!(
                region.plan().requirements(w.history),
                part.plan.requirements(w.history)
            );
        }
    }
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(pool(8)?));
    let mixed = open(owner, KvOwner::dense(8.try_into()?))?;
    assert!(mixed.row_provider().is_none());
    assert!(mixed.has_tensor_projection());
    Ok(())
}

fn inputs(t: usize, length: usize) -> anyhow::Result<[Tensor; 5]> {
    Ok([
        Tensor::from_f32(&[1, 1, t, 2], &[2., 3., 4., 5.][..2 * t])?,
        Tensor::from_f32(&[1, 1, t, 2], &[-3., 1., 6., 2.][..2 * t])?,
        Tensor::zeros(DataType::Float32, vec![1, 1, t, 2])?,
        Tensor::zeros(DataType::Float32, vec![1, 2, t, 2])?,
        Tensor::from_raw(
            DataType::Bool,
            vec![1, 1, t, length],
            &(0..t * length)
                .map(|i| u8::from(i % length == length - 1))
                .collect::<Vec<_>>(),
        )?,
    ])
}

fn feeds([x, v, q, w, m]: &[Tensor; 5]) -> [(&str, &Tensor); 5] {
    [("value", v), ("wide", w), ("mask", m), ("q", q), ("x", x)]
}

#[test]
fn shared_key_and_disjoint_readers_match_dense_across_chunks() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(16)?));
    let dense = KvOwner::dense(8.try_into()?);
    let mut direct = open(owner.clone(), owner)?;
    let mut control = open(dense.clone(), dense)?;
    assert!(direct.row_provider().is_some());
    let seed = || Tensor::from_f32(&[1, 1, 1, 2], &[8., 9.]);
    let initial = |s: &InvocationSession| -> anyhow::Result<_> {
        Ok([s.empty("a")?, s.initial("b", [seed()?, seed()?])?])
    };
    let mut past = initial(&direct)?;
    let mut oracle = initial(&control)?;
    for t in [1, 2, 1] {
        let length = past[1].history()?.length + t;
        let data = inputs(t, length)?;
        let run = |s: &mut InvocationSession, [a, b]: &[StateValue; 2]| -> anyhow::Result<_> {
            Ok(s.invoke(&feeds(&data), &[("b", b), ("a", a)])?)
        };
        let (i, e, a) = counts.calls();
        let actual = run(&mut direct, &past)?;
        assert_eq!(
            counts.calls(),
            if t == 1 {
                (i, e, a + 2)
            } else {
                (i + 2, e + 2, a)
            }
        );
        let expected = run(&mut control, &oracle)?;
        for name in ["y", "z", "both"] {
            let y = actual.tensor(name)?;
            let want = expected.tensor(name)?;
            assert_eq!(y.shape, want.shape);
            for (x, v) in y.to_vec_f32().into_iter().zip(want.to_vec_f32()) {
                assert!((x - v).abs() < 1e-5, "{name}: {x} vs {v}");
            }
        }
        for (index, name) in ["a_out", "b_out"].into_iter().enumerate() {
            past[index] = actual.state(name)?.clone();
            oracle[index] = expected.state(name)?.clone();
            assert_eq!(past[index].history()?.length, length - 1 + index);
            for (x, v) in past[index].export()?.iter().zip(oracle[index].export()?) {
                assert_eq!(x.to_vec_f32(), v.to_vec_f32());
            }
        }
    }
    Ok(())
}

#[test]
fn preflight_late_failure_and_cancel_leave_both_slots_unchanged() -> anyhow::Result<()> {
    for limited in [true, false] {
        let store = if limited { one_page()? } else { pool(8)? };
        let counts = Arc::new(StoreCounts::default());
        let owner = KvOwner::with_store(8.try_into()?, counts.observe(store.clone()));
        let s = open(owner.clone(), owner)?;
        assert!(s.row_provider().is_some());
        let head = StateSlots::start(&[("left", s.empty("a")?), ("right", s.empty("b")?)])?;
        let mut bound = s.bind_slots(&SLOTS)?;
        let base = head.pin()?;
        let mut bad = inputs(1, 1)?;
        bad[4] = Tensor::from_raw(DataType::Bool, vec![1, 1, 1, 1], &[2])?;
        let err = bound
            .stage(head.reserve(base.version())?, &feeds(&bad))
            .err()
            .unwrap();
        assert!(err.to_string().contains("0 or 1"), "{err}");
        assert_eq!(counts.calls(), (2, 0, 0));
        let ticket = head.reserve(base.version())?;
        let receipt = ticket.receipt();
        let cancel = ticket.cancellation();
        let data = inputs(1, 1)?;
        let staged = bound.stage(ticket, &feeds(&data));
        if limited {
            let err = staged.err().expect("second append exhausts one page");
            assert!(err.to_string().contains("paged KV"), "{err}");
        } else {
            let pending = staged?;
            assert_eq!(store.live_page_counts()?, (2, 0));
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            assert!(pending.publish().is_err());
        }
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert_eq!(counts.calls(), (2, 0, 2));
        assert_eq!(store.live_page_counts()?, (0, 0));
        assert_eq!(head.version()?, *base.version());
        assert!(!bound.session().has_tensor_projection());
        if !limited {
            let result = bound.run(head.reserve(base.version())?, &feeds(&data))?;
            assert_eq!(result.state.version().epoch(), 1);
            for slot in ["left", "right"] {
                assert_eq!(result.state.get().get(slot)?.history()?.length, 1);
                assert_eq!(base.get().get(slot)?.history()?.length, 0);
            }
        }
    }
    Ok(())
}

const SLOTS: [SlotBinding<'static>; 2] = [
    SlotBinding {
        slot: "left",
        input: "a",
        successor: Some("a_out"),
    },
    SlotBinding {
        slot: "right",
        input: "b",
        successor: Some("b_out"),
    },
];

#[test]
fn chunk_cut_and_capacity_use_the_whole_plan() -> anyhow::Result<()> {
    // Use the actual stores here. The observation wrapper deliberately
    // offers only whole-version recovery.
    let store = pool(12)?;
    let a = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let b = KvOwner::with_store(2.try_into()?, Arc::new(store.clone()));
    let s = InvocationSession::new(
        graph(false, false)?,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[("a", a), ("b", b)],
    )?;
    assert!(s.row_provider().is_some());
    let head = StateSlots::start(&[("left", s.empty("a")?), ("right", s.empty("b")?)])?;
    let mut bound = s.bind_slots(&SLOTS)?;
    let chunk =
        bound.stage_append_chunk(head.reserve(&head.version()?)?, &feeds(&inputs(2, 2)?))?;
    let cut = chunk.publish(1.try_into()?)?;
    let next = bound
        .stage_append_chunk(head.reserve(cut.version())?, &feeds(&inputs(1, 2)?))?
        .publish(1.try_into()?)?;
    for slot in ["left", "right"] {
        assert_eq!(cut.get().get(slot)?.history()?.length, 1);
        assert_eq!(next.get().get(slot)?.history()?.length, 2);
    }
    let live = store.live_page_counts()?;
    let err = bound
        .run(head.reserve(next.version())?, &feeds(&inputs(1, 3)?))
        .err()
        .unwrap();
    assert!(err.to_string().contains("capacity"), "{err}");
    assert_eq!(store.live_page_counts()?, live);
    assert_eq!(head.version()?, *next.version());
    for (name, expected) in [("left", [-3., 1., -3., 1.]), ("right", [2., 3., 2., 3.])] {
        assert_eq!(next.get().get(name)?.export()?[1].to_vec_f32(), expected);
    }
    Ok(())
}

#[test]
fn cloned_inputs_share_only_the_projection_of_the_same_snapshot() -> anyhow::Result<()> {
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(12.try_into()?, counts.observe(pool(32)?));
    let mut s = open(owner.clone(), owner)?;
    let seed = || Tensor::from_f32(&[1, 1, 1, 2], &[8., 9.]);
    let parent = s.initial("a", [seed()?, seed()?])?;
    let sibling = parent.clone();
    assert_eq!(sibling.export_bytes()?, 16);
    assert_eq!((counts.calls(), counts.reads()), ((1, 0, 0), 0));
    let data = inputs(2, 3)?;
    let first = s.invoke(&feeds(&data), &[("a", &parent), ("b", &sibling)])?;
    // One row with two FP32 keys and two FP32 values, exported once.
    assert_eq!(counts.exported_bytes(), 16);
    assert_eq!(counts.calls(), (3, 1, 0));
    let a = first.state("a_out")?;
    let b = first.state("b_out")?;
    // Equal owner, length, and geometry do not make these the same version.
    let next = inputs(2, 5)?;
    let second = s.invoke(&feeds(&next), &[("b", b), ("a", a)])?;
    assert_eq!(counts.exported_bytes(), 16 + 2 * 48);
    assert_eq!(counts.calls(), (5, 3, 0));
    // Clones share no projection cache between calls.
    let retry = s.invoke(&feeds(&data), &[("b", &parent), ("a", &sibling)])?;
    assert_eq!(counts.exported_bytes(), 16 + 2 * 48 + 16);
    assert_eq!(counts.calls(), (7, 4, 0));
    assert_eq!(first.tensor("y")?.as_bytes(), retry.tensor("y")?.as_bytes());
    for (name, tail) in [("a_out", [-3., 1., 6., 2.]), ("b_out", [2., 3., 4., 5.])] {
        let [_, v] = second.state(name)?.export()?;
        assert_eq!(v.to_vec_f32(), [&[8., 9.][..], &tail, &tail].concat());
    }
    Ok(())
}
