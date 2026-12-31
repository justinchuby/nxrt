//! Interior cuts of one graph invocation with proven row-local KV appends.
//! Compare every cut and its first dependent read with a shorter execution.
use super::*;

fn data(rows: usize, width: usize, offset: f32) -> anyhow::Result<Tensor> {
    let floats = (0..2)
        .flat_map(|head| (0..rows * width).map(move |i| offset + (head * 100 + i) as f32))
        .collect::<Vec<_>>();
    Ok(Tensor::from_f32(&[1, 2, rows, width], &floats)?)
}

fn writer(graph: Graph, owner: &KvOwner) -> anyhow::Result<nxrt_session::state::BoundInvocation> {
    Ok(session(graph, cpu()?, owner)?.bind_slots(&[binding(
        "history",
        "kv_tensor_0",
        Some("next"),
    )])?)
}

#[test]
fn every_interior_cut_resumes_without_rejected_rows() -> anyhow::Result<()> {
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
        24,
    ))?;
    let graph = dynamic()?;
    let dense = KvOwner::dense(16.try_into()?);
    let paged = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
    for owner in [&paged, &dense] {
        let mut bound = writer(graph.clone(), owner)?;
        let mut reference = writer(graph.clone(), &dense)?;
        let start = bound
            .session()
            .initial("kv_tensor_0", [data(1, 2, -1.)?, data(1, 3, -1.)?])?;
        let head = StateSlots::start(&[("history", start)])?;
        let original = head.pin()?;
        let feeds = |n, offset| -> anyhow::Result<_> {
            Ok([
                data(n, 2, offset)?,
                data(n, 3, offset)?,
                Tensor::zeros(DataType::Float32, vec![1, 2, n, 2])?,
            ])
        };
        let [k, v, q] = feeds(4, 10.)?;
        let [k1, v1, q1] = feeds(1, -10.)?;
        let mut correction = writer(graph.clone(), owner)?;
        for accepted in 0usize..=4 {
            let branch = original.fork();
            let base = branch.version()?;
            let proposal = bound
                .stage_append_chunk(branch.reserve(&base)?, &[("k", &k), ("q", &q), ("v", &v)])?;
            assert_eq!(proposal.rows().get(), 4);
            let observed = proposal.inspect()?["y"].as_tensor().unwrap().to_vec_f32();
            assert_eq!(branch.version()?, base);
            let cut = if let Some(rows) = NonZeroUsize::new(accepted) {
                let cut = proposal.publish(rows)?;
                assert_eq!(cut.version().epoch(), base.epoch() + 1);
                cut
            } else {
                drop(proposal);
                assert_eq!(branch.version()?, base);
                branch.pin()?
            };
            let serial = StateSlots::start(&[(
                "history",
                reference
                    .session()
                    .initial("kv_tensor_0", original.get().get("history")?.export()?)?,
            )])?;
            let exact = if accepted == 0 {
                serial.pin()?
            } else {
                let [ks, vs, qs] = feeds(accepted, 10.)?;
                let result = reference.run(
                    serial.reserve(&serial.version()?)?,
                    &[("k", &ks), ("q", &qs), ("v", &vs)],
                )?;
                // An unmasked early query can see rejected rows.
                if accepted < 4 {
                    assert!(
                        (observed[0] - result.outputs["y"].as_tensor().unwrap().to_vec_f32()[0])
                            .abs()
                            > 0.1
                    );
                }
                result.state
            };
            let check = |a: &StateSlots, b: &StateSlots| -> anyhow::Result<()> {
                for (actual, want) in a
                    .get("history")?
                    .export()?
                    .iter()
                    .zip(b.get("history")?.export()?)
                {
                    assert_eq!(actual.shape, want.shape);
                    assert_eq!(actual.as_bytes(), want.as_bytes());
                }
                Ok(())
            };
            check(cut.get(), exact.get())?;
            let next = [("k", &k1), ("v", &v1), ("q", &q1)];
            let actual = bound.run(branch.reserve(cut.version())?, &next)?;
            let expected = reference.run(serial.reserve(exact.version())?, &next)?;
            // Apply the same correction across sessions without publishing
            // the verifier's prefix or carrying any of its ordinary outputs.
            let private = original.fork();
            let initial = private.version()?;
            let prefix = bound
                .stage_append_chunk(
                    private.reserve(&initial)?,
                    &[("k", &k), ("q", &q), ("v", &v)],
                )?
                .select_prefix(accepted)?;
            assert!(prefix.inspect()?.is_empty());
            assert!(private.reserve(&initial).is_err());
            let corrected = prefix.then(&mut correction, &[], &next)?;
            assert_eq!(private.version()?, initial);
            let committed = corrected.publish()?;
            assert_eq!(committed.state.version().epoch(), initial.epoch() + 1);
            check(committed.state.get(), expected.state.get())?;
            assert_eq!(
                committed.outputs["y"].as_tensor().unwrap().as_bytes(),
                actual.outputs["y"].as_tensor().unwrap().as_bytes()
            );
            check(actual.state.get(), expected.state.get())?;
            check(cut.get(), exact.get())?;
            for (x, y) in actual.outputs["y"]
                .as_tensor()
                .unwrap()
                .to_vec_f32()
                .into_iter()
                .zip(expected.outputs["y"].as_tensor().unwrap().to_vec_f32())
            {
                assert!((x - y).abs() < 2e-5, "{x} vs {y}");
            }
            assert_eq!(head.version()?, *original.version());
        }
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

fn two_writers(
    owner: &KvOwner,
    other: &KvOwner,
    chained: bool,
    widths: Option<[usize; 2]>,
) -> anyhow::Result<InvocationSession> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let a = g.kv_state_input("a")?;
    let b = g.kv_state_input("b")?;
    let [n, m] = match widths {
        Some(widths) => widths.map(Into::into),
        None => [g.symbol("n")?, g.symbol("m")?],
    };
    let x = g.input(
        "x",
        DataType::Float32,
        vec![1.into(), 1.into(), n, 2.into()],
    )?;
    let y = g.input(
        "y",
        DataType::Float32,
        vec![1.into(), 1.into(), m, 2.into()],
    )?;
    let a = a.append(&mut g.ops(), &x, &x)?;
    let b = b.append(&mut g.ops(), &y, &y)?;
    let b = if chained {
        b.append(&mut g.ops(), &y, &y)?
    } else {
        b
    };
    g.kv_state_output("a_out", &a)?;
    g.kv_state_output("b_out", &b)?;
    Ok(InvocationSession::new(
        g.finish()?,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[("a", owner.clone()), ("b", other.clone())],
    )?)
}

fn batch(xs: &[f32]) -> anyhow::Result<Tensor> {
    Ok(Tensor::from_f32(
        &[1, 1, xs.len(), 2],
        &xs.iter().flat_map(|x| [*x; 2]).collect::<Vec<_>>(),
    )?)
}

#[test]
fn write_only_chunks_append_without_reading_or_exporting_a_prefix() -> anyhow::Result<()> {
    let store = pool(8)?;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(store.clone()));
    let mut session = two_writers(&owner, &owner, false, None)?;
    assert!(session.row_provider().is_some());
    let first = session.initial("a", [batch(&[1., 2., 3.])?, batch(&[4., 5., 6.])?])?;
    let second = session.initial("b", [batch(&[7., 8.])?, batch(&[9., 10.])?])?;
    let initial = store.live_page_counts()?;
    let x = batch(&[11., 12.])?;
    let y = batch(&[13., 14.])?;
    let inputs = [("a", &first), ("b", &second)];
    let out = session.invoke(&[("x", &x), ("y", &y)], &inputs)?;
    assert!(!session.has_tensor_projection());
    assert_eq!(counts.calls(), (2, 0, 2));
    assert_eq!(store.invocation_bytes_read(), 0);
    assert_eq!(store.live_page_counts()?, (5, 3));
    let [ak, av] = out.state("a_out")?.export()?;
    assert_eq!(
        ak.to_vec_f32(),
        batch(&[1., 2., 3., 11., 12.])?.to_vec_f32()
    );
    assert_eq!(
        av.to_vec_f32(),
        batch(&[4., 5., 6., 11., 12.])?.to_vec_f32()
    );
    let [bk, bv] = out.state("b_out")?.export()?;
    assert_eq!(bk.to_vec_f32(), batch(&[7., 8., 13., 14.])?.to_vec_f32());
    assert_eq!(bv.to_vec_f32(), batch(&[9., 10., 13., 14.])?.to_vec_f32());
    drop(out);
    assert_eq!(store.live_page_counts()?, initial);
    // Independent writes need no common width for whole-step publication.
    let shorter = batch(&[15.])?;
    let out = session.invoke(&[("x", &x), ("y", &shorter)], &inputs)?;
    assert_eq!(out.state("a_out")?.history()?.length, 5);
    assert_eq!(out.state("b_out")?.history()?.length, 3);
    assert!(!session.has_tensor_projection());
    assert_eq!(counts.calls(), (2, 2, 4));
    Ok(())
}

#[test]
fn negotiate_chunk_support_per_store_before_any_private_write() -> anyhow::Result<()> {
    for fixed in [false, true] {
        let multi = StoreCounts::chunks();
        let single = Arc::new(StoreCounts::default());
        let a = KvOwner::with_store(8.try_into()?, multi.observe(pool(8)?));
        let b = KvOwner::with_store(8.try_into()?, single.observe(pool(8)?));
        let s = two_writers(&a, &b, false, fixed.then_some([2, 1]))?;
        assert!(s.row_provider().is_some());
        let mut bound = s.bind_slots(&PAIR)?;
        let head = StateSlots::start(&[
            ("first", bound.session().empty("a")?),
            ("second", bound.session().empty("b")?),
        ])?;
        let base = head.version()?;
        let x = batch(&[1., 2.])?;
        let y = batch(&[3.])?;
        let feeds = [("x", &x), ("y", &y)];
        // Independent widths do not authorize a common interior cut.
        assert!(
            bound
                .stage_append_chunk(head.reserve(&base)?, &feeds)
                .is_err()
        );
        assert_eq!(head.version()?, base);
        let out = bound.run(head.reserve(&base)?, &feeds)?;
        assert_eq!(out.state.get().get("first")?.history()?.length, 2);
        assert_eq!(out.state.get().get("second")?.history()?.length, 1);
        assert_eq!(multi.calls(), (1, 0, 1));
        assert_eq!(single.calls(), (1, 0, 1));
        assert!(!bound.session().has_tensor_projection());
        if fixed {
            let unsupported = two_writers(&a, &b, false, Some([1, 2]))?;
            assert!(unsupported.row_provider().is_none());
            assert!(unsupported.has_tensor_projection());
        } else {
            let out = bound.run(head.reserve(out.state.version())?, &[("x", &y), ("y", &x)])?;
            assert_eq!(out.state.get().get("first")?.history()?.length, 3);
            assert_eq!(out.state.get().get("second")?.history()?.length, 3);
            assert!(bound.session().has_tensor_projection());
            assert_eq!(multi.calls(), (2, 1, 1));
            assert_eq!(single.calls(), (2, 1, 1));
        }
    }
    Ok(())
}

#[test]
fn managed_cut_uses_per_slot_starts_and_one_ticket() -> anyhow::Result<()> {
    let store = pool(20)?;
    let dense = KvOwner::dense(16.try_into()?);
    let paged = KvOwner::with_store(16.try_into()?, Arc::new(store.clone()));
    let mut spec = program()?;
    let inspect = spec.components["inspect"].clone();
    spec.components.insert("other".into(), inspect);
    let reader = spec.slot_groups["history"].binding.slots["first"].bindings["inspect"].clone();
    spec.slot_groups
        .get_mut("aux")
        .unwrap()
        .binding
        .slots
        .get_mut("second")
        .unwrap()
        .bindings
        .insert("other".into(), reader);
    let mut sessions = executors(&dense)?;
    sessions.insert("other".into(), reader_session(paged.clone())?);
    sessions.insert("populate".into(), two_writers(&dense, &paged, false, None)?);
    let seed = batch(&[10.])?;
    let seed = sessions["populate"].initial("b", [seed.clone(), seed])?;
    let mut p = ManagedComponents::bind(spec.view(), sessions)?;
    let state = p.start(&[("second", seed)])?;
    let base = state.version()?;
    let x = batch(&[1., 3., 21., 22.])?;
    let y = batch(&[2., 6., 26., 27.])?;
    let feeds = [("x", &x), ("y", &y)];
    let live = store.live_page_counts()?;
    let partial = batch(&[2., 6.])?;
    let error = p
        .stage_append_chunk("populate", &state, &base, &[("x", &x), ("y", &partial)])
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("synchronized"), "{error:#}");
    let rejected = p.stage_append_chunk("populate", &state, &base, &feeds)?;
    assert!(rejected.publish(5.try_into()?).is_err());
    for valid in [0, 2, 3] {
        let chunk = p
            .stage_append_chunk("populate", &state, &base, &feeds)?
            .limit_valid_rows(valid)?;
        assert_eq!(chunk.rows().get(), 4);
        assert_eq!(chunk.valid_rows(), valid);
        assert!(chunk.publish((valid + 1).try_into()?).is_err());
        let chunk = p
            .stage_append_chunk("populate", &state, &base, &feeds)?
            .limit_valid_rows(valid)?;
        assert!(chunk.limit_valid_rows(valid + 1).is_err());
        assert_eq!(state.version()?, base);
        assert_eq!(store.live_page_counts()?, live);
    }
    let cancelled = p.stage_append_chunk("populate", &state, &base, &feeds)?;
    assert_eq!(cancelled.cancellation().cancel(), WriteOutcome::Aborted);
    assert!(cancelled.inspect().is_err());
    assert!(cancelled.publish(2.try_into()?).is_err());
    assert_eq!(state.version()?, base);
    assert_eq!(store.live_page_counts()?, live);
    // Both slots keep their own start. A failed correction or cancellation
    // must release the accepted prefix along with the rejected suffix.
    let two = std::num::NonZeroUsize::new(2).unwrap();
    for cancel in [false, true] {
        let chunk = p.stage_append_chunk("populate", &state, &base, &feeds)?;
        let token = chunk.cancellation();
        let trial = chunk.select_prefix(2, two)?;
        if cancel {
            assert_eq!(token.cancel(), WriteOutcome::Aborted);
            assert!(trial.publish(1.try_into()?).is_err());
        } else {
            assert!(p.advance("populate", trial, &[("x", &x)]).is_err());
        }
        assert_eq!(state.version()?, base);
        assert_eq!(store.live_page_counts()?, live);
    }
    let branch = state.fork()?;
    let initial = branch.version()?;
    let trial = p
        .stage_append_chunk("populate", &branch, &initial, &feeds)?
        .limit_valid_rows(2)?
        .select_prefix(2, two)?;
    let replacement = batch(&[8.])?;
    let trial = p.advance(
        "populate",
        trial,
        &[("x", &replacement), ("y", &replacement)],
    )?;
    assert_eq!(branch.version()?, initial);
    let (committed, _) = trial.publish(two)?;
    assert_eq!(committed.version().epoch(), initial.epoch() + 1);
    let proposal = p.stage_append_chunk(
        "populate",
        &state,
        &base,
        StateInputs::ScopedHost(&[("x", x.borrow_host()?), ("y", y.borrow_host()?)]),
    )?;
    assert_eq!(proposal.rows().get(), 4);
    assert!(proposal.inspect()?.is_empty());
    let saved = proposal.publish(2.try_into()?)?;
    assert_eq!(saved.version().epoch(), base.epoch() + 1);
    assert!(
        p.stage_append_chunk("populate", &state, &base, &feeds)
            .is_err()
    );
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    for (head, first, second) in [(&state, 2., 6.), (&branch, 4., 6.5)] {
        for (component, mean) in [("inspect", first), ("other", second)] {
            assert_eq!(
                p.run(component, head, &[("query", &q)])?["result"]
                    .as_tensor()
                    .unwrap()
                    .to_vec_f32(),
                [mean; 4]
            );
        }
    }
    drop((saved, state, committed, branch));
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn chained_successor_is_not_a_single_append() -> anyhow::Result<()> {
    let owner = KvOwner::dense(16.try_into()?);
    let mut bound = two_writers(&owner, &owner, true, None)?.bind_slots(&PAIR)?;
    let head = StateSlots::start(&[
        ("first", bound.session().empty("a")?),
        ("second", bound.session().empty("b")?),
    ])?;
    let base = head.version()?;
    let x = batch(&[1., 2.])?;
    let feeds = [("x", &x), ("y", &x)];
    let error = bound
        .stage_append_chunk(head.reserve(&base)?, &feeds)
        .err()
        .unwrap();
    assert!(error.to_string().contains("direct append"), "{error}");
    assert_eq!(head.version()?, base);
    let full = bound.run(head.reserve(&base)?, &feeds)?;
    assert_eq!(full.state.get().get("second")?.history()?.length, 4);
    Ok(())
}

#[test]
fn zero_rows_keep_the_writer_and_release_all_proposals_before_commit() -> anyhow::Result<()> {
    use nxrt_session::state::StateHandle;

    let store = pool(8)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let mut verify = two_writers(&owner, &owner, false, None)?.bind_slots(&PAIR)?;
    let a = verify.session().empty("a")?;
    let b = verify
        .session()
        .initial("b", [batch(&[7.])?, batch(&[9.])?])?;
    let slots = StateSlots::new(&[("first", a), ("second", b)])?;
    let head = StateHandle::new(slots.with_carry(3_u64));
    let base = head.pin()?;
    let live = store.live_page_counts()?;
    let x = batch(&[1., 2., 3., 4.])?;
    let feeds = [("x", &x), ("y", &x)];
    let chunk = verify.stage_append_chunk(head.reserve(base.version())?, &feeds)?;
    let cancellation = chunk.cancellation();
    let late = chunk.select_prefix(0)?;
    assert_eq!(store.live_page_counts()?, live);
    assert!(head.reserve(base.version()).is_err());
    assert_eq!(cancellation.cancel(), WriteOutcome::Aborted);
    assert_eq!(head.version()?, *base.version());
    let committed = verify
        .stage_append_chunk(head.reserve(base.version())?, &feeds)?
        .select_prefix(0)?
        .publish_with(4)?;
    assert!(late.publish_with(99).is_err());
    assert!(committed.outputs.is_empty());
    assert_eq!(head.version()?.epoch(), base.version().epoch() + 1);
    assert_eq!(*head.pin()?.get().carry(), 4);
    assert_eq!(*base.get().carry(), 3);
    assert_eq!(committed.state.get().get("first")?.history()?.length, 0);
    assert_eq!(committed.state.get().get("second")?.history()?.length, 1);
    assert_eq!(store.live_page_counts()?, live);
    Ok(())
}

#[test]
fn carry_and_corrected_slots_survive_cancellation_retry_and_promotion() -> anyhow::Result<()> {
    use nxrt_session::state::StateHandle;

    // A checkpoint need not implement Clone. Only its pin is shared.
    #[derive(Debug, PartialEq)]
    struct Cursor {
        next_draw: usize,
        pending: u8,
    }
    let store = pool(32)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let mut verify = two_writers(&owner, &owner, false, None)?.bind_slots(&PAIR)?;
    let mut correct = two_writers(&owner, &owner, false, None)?.bind_slots(&PAIR)?;
    let initial = StateSlots::new(&[
        ("first", verify.session().empty("a")?),
        ("second", verify.session().empty("b")?),
    ])?;
    let head = StateHandle::new(initial.with_carry(Cursor {
        next_draw: 0,
        pending: 1,
    }));
    let base = head.pin()?;
    let (branch, point) = base.fork_for_promotion();
    let x = batch(&[1., 2., 3., 4.])?;
    let y = batch(&[5., 6., 7., 8.])?;
    let replacement = batch(&[9.])?;
    let feeds = [("x", &x), ("y", &y)];
    let fix = [("x", &replacement), ("y", &replacement)];
    let start = branch.version()?;
    let before = store.live_page_counts()?;
    let mut attempt = || -> anyhow::Result<_> {
        let ticket = branch.reserve(&start)?;
        let cancel = ticket.cancellation();
        let cursor = ticket.base().get().carry();
        assert_eq!(cursor.pending, 1);
        let draws = [2, 9, 11, 13];
        let next = Cursor {
            pending: draws[cursor.next_draw + 2],
            next_draw: cursor.next_draw + 3,
        };
        let pending = verify
            .stage_append_chunk(ticket, &feeds)?
            .select_prefix(2)?
            .then(&mut correct, &[], &fix)?;
        Ok((pending, next, cancel))
    };
    let (late, next, cancel) = attempt()?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    // Retry can finish before the cancelled writer returns.
    let (retry, repeated, _) = attempt()?;
    assert_eq!(next, repeated);
    let selected = retry.publish_with(repeated)?;
    assert!(late.publish_with(next).is_err());
    assert_eq!(selected.state.version().epoch(), 1);
    assert_eq!(head.version()?, *base.version());
    assert_eq!(head.pin()?.get().carry().next_draw, 0);
    let promoted = head
        .reserve(point.parent())?
        .promote(&point, &selected.state)?;
    assert_eq!(
        promoted.get().carry(),
        &Cursor {
            next_draw: 3,
            pending: 11
        }
    );
    for (slot, expected) in [("first", [1., 2., 9.]), ("second", [5., 6., 9.])] {
        for tensor in promoted.get().get(slot)?.export()? {
            assert_eq!(tensor.to_vec_f32(), batch(&expected)?.to_vec_f32());
        }
    }
    head.reserve(promoted.version())?.restore(&base)?;
    let restored = head.pin()?;
    assert_eq!(restored.get().carry(), base.get().carry());
    assert_eq!(restored.get().get("first")?.history()?.length, 0);
    assert_eq!(restored.get().get("second")?.history()?.length, 0);
    // A read of an older pin must return its cursor even after restore.
    let mut reader = reader_session(owner)?.bind_slots(&[binding("first", "bank", None)])?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let read = reader.read(&promoted, &[("query", &q)])?;
    assert_eq!(read.state.get().carry().pending, 11);
    assert_eq!(read.state.version(), promoted.version());
    assert_eq!(
        read.outputs["result"].as_tensor().unwrap().to_vec_f32(),
        [4.; 4]
    );
    drop((branch, selected, promoted, read));
    assert_eq!(store.live_page_counts()?, before);
    Ok(())
}

#[test]
fn carry_with_managed_groups_follows_the_pinned_version() -> anyhow::Result<()> {
    let owner = KvOwner::dense(12.try_into()?);
    let open = || -> anyhow::Result<_> {
        let mut sessions = executors(&owner)?;
        sessions.insert("populate".into(), two_writers(&owner, &owner, false, None)?);
        ManagedComponents::bind(program()?.view(), sessions)
    };
    let seed = batch(&[0.])?;
    let second = two_writers(&owner, &owner, false, None)?.initial("b", [seed.clone(), seed])?;
    let mut program = open()?;
    let state = program.start_with_carry(&[("second", second)], 0_u64)?;
    let x = batch(&[1., 3., 13., 15.])?;
    let feeds = [("x", &x), ("y", &x)];
    let two = NonZeroUsize::new(2).unwrap();
    let saved = program
        .stage_append_chunk("populate", &state, &state.version()?, &feeds)?
        .publish_with(two, 2)?;
    // Reject every row, run one replacement, and commit both groups and
    // the new cursor without publishing an intermediate checkpoint.
    let retry = saved.fork()?;
    let base = retry.version()?;
    let trial = program
        .stage_append_chunk("populate", &retry, &base, &feeds)?
        .select_prefix(0, two)?;
    let replacement = batch(&[8.])?;
    let trial = program.advance(
        "populate",
        trial,
        &[("x", &replacement), ("y", &replacement)],
    )?;
    assert_eq!(retry.version()?, base);
    let (corrected, _) = trial.publish_with(two, 3)?;
    assert_eq!(corrected.version().epoch(), base.epoch() + 1);
    let (child, point) = saved.fork_for_promotion()?;
    let trial = program.stage("populate", &child, &child.version()?, two, &feeds)?;
    let replacement = batch(&[2.])?;
    let trial = program.advance(
        "populate",
        trial,
        &[("x", &replacement), ("y", &replacement)],
    )?;
    let (chosen, _) = trial.publish_with(NonZeroUsize::MIN, 6)?;
    let current = state.promote(&point, &chosen)?;
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let query = [("query", &q)];
    for (snapshot, cursor, mean) in [(&saved, 2, 2.), (&corrected, 3, 4.), (&current, 6, 6.)] {
        assert_eq!(*snapshot.carry(), cursor);
        let output = program.read("inspect", snapshot, &query)?;
        for x in output["result"].as_tensor().unwrap().to_vec_f32() {
            assert!((x - mean).abs() < 1e-5);
        }
    }
    assert!(program.read("populate", &saved, &feeds).is_err());
    assert!(open()?.read("inspect", &saved, &query).is_err());
    state.restore(current.version(), &saved)?;
    assert_eq!(*state.snapshot()?.carry(), 2);
    Ok(())
}
