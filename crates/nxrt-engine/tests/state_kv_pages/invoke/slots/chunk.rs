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
            if accepted == 0 {
                drop(proposal);
                assert_eq!(branch.version()?, base);
                continue;
            }
            let cut = proposal.publish(accepted.try_into()?)?;
            assert_eq!(cut.version().epoch(), base.epoch() + 1);
            let serial = StateSlots::start(&[(
                "history",
                reference
                    .session()
                    .initial("kv_tensor_0", original.get().get("history")?.export()?)?,
            )])?;
            let [ks, vs, qs] = feeds(accepted, 10.)?;
            let exact = reference.run(
                serial.reserve(&serial.version()?)?,
                &[("k", &ks), ("q", &qs), ("v", &vs)],
            )?;
            // The unmasked verifier read every row, including the rejected
            // suffix. Even its first query is invalid as committed output.
            if accepted < 4 {
                assert!(
                    (observed[0] - exact.outputs["y"].as_tensor().unwrap().to_vec_f32()[0]).abs()
                        > 0.1
                );
            }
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
            check(cut.get(), exact.state.get())?;
            let next = [("k", &k1), ("v", &v1), ("q", &q1)];
            let actual = bound.run(branch.reserve(cut.version())?, &next)?;
            let expected = reference.run(serial.reserve(exact.state.version())?, &next)?;
            // Apply the same correction across sessions without publishing
            // the verifier's prefix or carrying any of its ordinary outputs.
            let private = original.fork();
            let initial = private.version()?;
            let prefix = bound
                .stage_append_chunk(
                    private.reserve(&initial)?,
                    &[("k", &k), ("q", &q), ("v", &v)],
                )?
                .select_prefix(accepted.try_into()?)?;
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
            check(cut.get(), exact.state.get())?;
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
        let trial = chunk.select_prefix(two, two)?;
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
        .select_prefix(two, two)?;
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
