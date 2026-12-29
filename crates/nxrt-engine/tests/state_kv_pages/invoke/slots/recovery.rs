//! Compare complete retained invocation boundaries to serial execution.
use super::*;
use nxrt_engine::managed::{ManagedState, ManagedTrajectory};
use nxrt_session::state::SlotRecovery;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Execution {
    Dense,
    Mixed,
    Paged,
}

fn setup(
    owner: &KvOwner,
    mode: Execution,
    length: usize,
) -> anyhow::Result<(ManagedComponents, ManagedState)> {
    let mut spec = program()?;
    let reader = spec.components["inspect"].clone();
    spec.components.insert("inspect_aux".into(), reader);
    let reader = spec.slot_groups["history"].binding.slots["first"].bindings["inspect"].clone();
    spec.slot_groups
        .get_mut("aux")
        .unwrap()
        .binding
        .slots
        .get_mut("second")
        .unwrap()
        .bindings
        .insert("inspect_aux".into(), reader);
    let mut sessions = executors(owner)?;
    sessions.insert("inspect_aux".into(), reader_session(owner.clone())?);
    if mode == Execution::Mixed {
        // Force a tensor-only provider on the two-slot component. The
        // same paged store must not infer prefix identity after reimport.
        let tensor = ExecutionProviderOrder::new(Arc::new(CpuExecutionProvider::for_ort_plugin()?));
        sessions.insert("populate".into(), pair_with(owner, tensor)?);
    }
    let rows = mode != Execution::Dense;
    assert_eq!(
        sessions["populate"].row_provider().is_some(),
        mode == Execution::Paged
    );
    assert_eq!(sessions["advance"].row_provider().is_some(), rows);
    assert_eq!(sessions["advance"].has_tensor_projection(), !rows);
    let seed = row(-4.)?;
    let seed = sessions["populate"].initial("b", [seed.clone(), seed])?;
    let mut executor = ManagedComponents::bind(spec.view(), sessions)?;
    let state = executor.start(&[("second", seed)])?;
    for i in 1..=length {
        executor.run("populate", &state, &[("x", &row(i as f32)?)])?;
    }
    Ok((executor, state))
}

fn row(x: f32) -> anyhow::Result<Tensor> {
    Ok(Tensor::from_f32(&[1, 1, 1, 2], &[x, x + 1.])?)
}

fn read(components: &mut ManagedComponents, state: &ManagedState) -> anyhow::Result<[Vec<f32>; 2]> {
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let mut one = |name| -> anyhow::Result<_> {
        Ok(components.run(name, state, &[("query", &q)])?["result"]
            .as_tensor()
            .unwrap()
            .to_vec_f32())
    };
    Ok([one("inspect")?, one("inspect_aux")?])
}

#[test]
fn every_retained_boundary_matches_serial_on_rows_and_tensor_lowering() -> anyhow::Result<()> {
    for mode in [Execution::Dense, Execution::Mixed, Execution::Paged] {
        let store = pool(64)?;
        let owner = if mode != Execution::Dense {
            KvOwner::with_store(12.try_into()?, Arc::new(store.clone()))
        } else {
            KvOwner::dense(12.try_into()?)
        };
        let (mut components, base) = setup(&owner, mode, 1)?;
        let before = read(&mut components, &base)?;
        let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
        for accepted in 0..=4usize {
            let state = base.fork()?;
            let serial = base.fork()?;
            let source = state.snapshot()?;
            let mut attempt: Option<ManagedTrajectory> = None;
            let mut expected = None;
            for i in 1..=4usize {
                let x = row((i * 2) as f32)?;
                let both = [("x", &x)];
                let first = [("q", &q), ("q2", &q), ("k", &x), ("v", &x)];
                let (name, feeds, output) = if i % 2 == 1 {
                    ("advance", first.as_slice(), "context")
                } else {
                    ("populate", both.as_slice(), "z")
                };
                let next = match attempt {
                    None => {
                        components.stage(name, &state, source.version(), 4.try_into()?, feeds)?
                    }
                    Some(previous) => components.advance(name, previous, feeds)?,
                };
                assert_eq!(next.steps().get(), i);
                if i <= accepted {
                    let y = components.run(name, &serial, feeds)?[output]
                        .as_tensor()
                        .unwrap()
                        .to_vec_f32();
                    assert_eq!(
                        next.inspect(next.steps())?[output]
                            .as_tensor()
                            .unwrap()
                            .to_vec_f32(),
                        y
                    );
                    expected = Some((output, y));
                }
                attempt = Some(next);
            }
            assert_eq!(read(&mut components, &state)?, before);
            assert_eq!(state.version()?, *source.version());
            let attempt = attempt.unwrap();
            // Step 3 updates only first. Step 4 replaces both, either
            // through a proven append or an independent tensor import.
            // Step 1 left second untouched. Its first overwrite can
            // always reuse the ticket's base, even on a tensor import.
            assert_eq!(
                attempt.recovery(1.try_into()?, "second")?,
                SlotRecovery::Retained
            );
            let pins = match mode {
                Execution::Dense => 4,
                Execution::Mixed => 3,
                Execution::Paged => 0,
            };
            assert_eq!(attempt.retained_snapshots(), pins);
            let recovery = |direct, rows| {
                if direct {
                    SlotRecovery::ExactPrefix { rows }
                } else {
                    SlotRecovery::Retained
                }
            };
            assert_eq!(
                attempt.recovery(2.try_into()?, "first")?,
                recovery(mode != Execution::Dense, 3)
            );
            assert_eq!(
                attempt.recovery(2.try_into()?, "second")?,
                recovery(mode == Execution::Paged, 3)
            );
            assert_eq!(
                attempt.recovery(3.try_into()?, "first")?,
                recovery(mode == Execution::Paged, 4)
            );
            assert!(attempt.recovery(1.try_into()?, "missing").is_err());
            if let Some((name, y)) = expected {
                let (published, outputs) = attempt.publish(accepted.try_into()?)?;
                assert_eq!(outputs[name].as_tensor().unwrap().to_vec_f32(), y);
                assert_eq!(published.version(), &state.version()?);
                assert_eq!(published.version().epoch(), 1);
                assert_eq!(
                    read(&mut components, &published.fork()?)?,
                    read(&mut components, &serial)?
                );
            } else {
                drop(attempt);
                assert_eq!(state.version()?, *source.version());
            }
            assert_eq!(
                read(&mut components, &state)?,
                read(&mut components, &serial)?
            );
            let current = state.version()?;
            let restored = state.restore(&current, &source)?;
            assert_eq!(restored.epoch(), current.epoch() + 1);
            assert_eq!(read(&mut components, &state)?, before);
            assert!(state.restore(&current, &source).is_err());
            assert!(state.restore(&restored, &base.snapshot()?).is_err());
            assert_eq!(state.version()?, restored);
        }
        drop(base);
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn sparse_boundaries_preserve_joint_state_across_skips_and_imports() -> anyhow::Result<()> {
    check_sparse_boundaries(None)
}

#[test]
fn pruned_boundaries_preserve_prefix_anchors_and_match_serial() -> anyhow::Result<()> {
    // Every step before the tip can be skipped, pruned later or kept.
    for initial_mask in 0..8 {
        check_sparse_boundaries(Some(initial_mask))?;
    }
    Ok(())
}

fn check_sparse_boundaries(initial_mask: Option<usize>) -> anyhow::Result<()> {
    for mode in [Execution::Dense, Execution::Mixed, Execution::Paged] {
        let store = pool(64)?;
        let owner = if mode == Execution::Dense {
            KvOwner::dense(12.try_into()?)
        } else {
            KvOwner::with_store(12.try_into()?, Arc::new(store.clone()))
        };
        let (mut components, base) = setup(&owner, mode, 1)?;
        let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
        let live = store.live_page_counts()?;
        // Every subset of the first three calls. The fourth is always selectable.
        for mask in 0..8usize {
            let staged = initial_mask.unwrap_or(mask);
            if mask & !staged != 0 {
                continue;
            }
            let available = |step: usize| staged & (1 << (step - 1)) != 0;
            let kept = |step: usize| step == 4 || mask & (1 << (step - 1)) != 0;
            for requested in 1..=4usize {
                let state = base.fork()?;
                let serial = base.fork()?;
                let initial = state.version()?;
                let mut attempt = None;
                let mut expected = None;
                for step in 1..=4usize {
                    let x = row(step as f32 * 2.)?;
                    let both = [("x", &x)];
                    let first = [("q", &q), ("q2", &q), ("k", &x), ("v", &x)];
                    let (name, feeds, output) = if step == 1 || step == 4 {
                        ("populate", both.as_slice(), "z")
                    } else {
                        ("advance", first.as_slice(), "context")
                    };
                    attempt = Some(match attempt {
                        None => components.stage(name, &state, &initial, 4.try_into()?, feeds)?,
                        Some(prev) if available(step - 1) => {
                            components.advance(name, prev, feeds)?
                        }
                        Some(prev) => components.advance_replacing_tip(name, prev, feeds)?,
                    });
                    if step <= requested && kept(requested) {
                        expected = Some((output, components.run(name, &serial, feeds)?));
                    }
                }
                let attempt = attempt.unwrap();
                let attempt = if initial_mask.is_some() {
                    let mut visited = Vec::new();
                    let full = attempt.slot_retention()?;
                    let subset = attempt.retain_steps(|step| {
                        visited.push(step.get());
                        kept(step.get())
                    })?;
                    assert!(visited.into_iter().eq((1..=3).filter(|&s| available(s))));
                    let usage = subset.slot_retention()?;
                    assert_eq!(usage.live, full.live);
                    assert!(usage.additional_bytes() <= full.additional_bytes());
                    if mask == 0 {
                        assert_eq!(usage.additional_bytes(), 0);
                        // The paged tensor importer shares unchanged
                        // pages even though it cannot prove lineage.
                        assert_eq!(
                            full.additional_bytes() > 0,
                            staged != 0 && mode == Execution::Dense,
                            "{full:?}"
                        );
                    }
                    subset
                } else {
                    attempt
                };
                assert_eq!(attempt.steps().get(), 4);
                assert!(
                    attempt
                        .retained_steps()
                        .map(|s| s.get())
                        .eq((1..=4).filter(|&s| kept(s)))
                );
                if mask == 0 {
                    assert_eq!(attempt.retained_snapshots(), 0);
                } else if mask == 1 {
                    // On reimport, first needs an anchor for step 1's prefix
                    // and second still needs its unchanged step 1 version.
                    assert_eq!(
                        attempt.retained_snapshots(),
                        if mode == Execution::Paged { 0 } else { 2 }
                    );
                    if mode == Execution::Mixed {
                        assert_eq!(
                            attempt.recovery(1.try_into()?, "first")?,
                            SlotRecovery::ExactPrefix { rows: 2 }
                        );
                    }
                }
                let cut = requested.try_into()?;
                assert_eq!(
                    attempt.latest_retained_at_or_before(cut)?.map(|s| s.get()),
                    (1..=requested).rev().find(|&s| kept(s))
                );
                if let Some((name, outputs)) = expected {
                    let (_, actual) = attempt.publish(cut)?;
                    assert_eq!(
                        actual[name].as_tensor().unwrap().to_vec_f32(),
                        outputs[name].as_tensor().unwrap().to_vec_f32()
                    );
                } else {
                    assert!(attempt.inspect(cut).is_err());
                    assert!(attempt.recovery(cut, "first").is_err());
                    assert!(attempt.publish(cut).is_err());
                    assert_eq!(state.version()?, initial);
                }
                assert_eq!(
                    read(&mut components, &state)?,
                    read(&mut components, &serial)?
                );
            }
            assert_eq!(store.live_page_counts()?, live);
        }
    }
    Ok(())
}

#[test]
fn failed_or_cancelled_attempt_cannot_publish_a_prefix() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let (mut components, state) = setup(&owner, Execution::Paged, 1)?;
    let (mut foreign, _sibling) = setup(&owner, Execution::Paged, 1)?;
    let original = state.snapshot()?;
    let live = store.live_page_counts()?;
    let x = row(3.)?;
    let feeds = [("x", &x)];
    let stage = |components: &mut ManagedComponents, limit: usize| -> anyhow::Result<_> {
        components.stage(
            "populate",
            &state,
            original.version(),
            limit.try_into()?,
            &feeds,
        )
    };
    let pending = stage(&mut components, 2)?;
    assert!(state.restore(original.version(), &original).is_err());
    assert!(pending.inspect(2.try_into()?).is_err());
    assert!(pending.publish(2.try_into()?).is_err());
    let pending = stage(&mut components, 1)?;
    let error = components
        .advance("populate", pending, &feeds)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("limit"), "{error:#}");
    let pending = stage(&mut components, 2)?;
    assert!(components.advance("advance", pending, &[]).is_err());
    let pending = stage(&mut components, 2)?;
    assert!(foreign.advance("populate", pending, &feeds).is_err());
    assert_eq!(store.live_page_counts()?, live);
    let pending = stage(&mut components, 2)?;
    let pending = components.advance("populate", pending, &feeds)?;
    let cancel = pending.cancellation();
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert_eq!(&state.version()?, original.version());
    let restored = state.restore(original.version(), &original)?;
    assert!(pending.inspect(pending.steps()).is_err());
    assert!(pending.publish(1.try_into()?).is_err());
    assert!(stage(&mut components, 2).is_err());
    assert_eq!(store.live_page_counts()?, live);
    assert_eq!(state.version()?, restored);
    components.run("populate", &state, &feeds)?;
    assert_eq!(state.version()?.epoch(), restored.epoch() + 1);
    Ok(())
}

#[test]
fn later_capacity_failure_releases_all_private_versions() -> anyhow::Result<()> {
    let store = pool(16)?;
    let owner = KvOwner::with_store(3.try_into()?, Arc::new(store.clone()));
    let (mut components, state) = setup(&owner, Execution::Paged, 1)?;
    let base = state.version()?;
    let before = read(&mut components, &state)?;
    let live = store.live_page_counts()?;
    let x = row(8.)?;
    let feeds = [("x", &x)];
    // The aux slot already owns one extra seed row. It reaches capacity
    // first even though the other group can still accept the second call.
    let pending = components.stage("populate", &state, &base, 2.try_into()?, &feeds)?;
    let error = components
        .advance("populate", pending, &feeds)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("capacity"), "{error:#}");
    assert_eq!(state.version()?, base);
    assert_eq!(read(&mut components, &state)?, before);
    assert_eq!(store.live_page_counts()?, live);
    components.run("populate", &state, &feeds)?;
    Ok(())
}

#[test]
fn retention_budget_preserves_whole_steps_across_two_slots() -> anyhow::Result<()> {
    let owner = KvOwner::dense(12.try_into()?);
    let (mut components, state) = setup(&owner, Execution::Dense, 1)?;
    let initial = state.version()?;
    let serial = state.fork()?;
    let x = row(2.)?;
    let feeds = [("x", &x)];
    let mut attempt = components.stage("populate", &state, &initial, 5.try_into()?, &feeds)?;
    for _ in 2..=4 {
        attempt = components.advance("populate", attempt, &feeds)?;
    }
    // Two KV pairs of 16 bytes per row. The second slot starts one row
    // ahead. Retaining 3, 2 and 1 costs another 144, 112 and 80 bytes.
    for (bytes, expected) in [(0, 4), (143, 4), (144, 3), (255, 3), (256, 2), (336, 1)] {
        assert_eq!(attempt.earliest_retained_within(bytes)?.get(), expected);
    }
    assert_eq!(state.version()?, initial);
    assert_eq!(attempt.slot_retention()?.additional_bytes(), 336);
    let attempt = attempt.retain_steps(|s| s.get() != 2)?;
    assert_eq!(attempt.earliest_retained_within(224)?.get(), 1);
    let first = attempt.earliest_retained_within(223)?;
    assert_eq!(first.get(), 3);
    let attempt = attempt.retain_steps(|s| s >= first)?;
    assert_eq!(attempt.slot_retention()?.additional_bytes(), 144);
    let attempt = components.advance("populate", attempt, &feeds)?;
    assert_eq!(attempt.earliest_retained_within(223)?.get(), 4);
    for _ in 0..3 {
        components.run("populate", &serial, &feeds)?;
    }
    attempt.publish(first)?;
    assert_eq!(
        read(&mut components, &state)?,
        read(&mut components, &serial)?
    );
    Ok(())
}

#[test]
fn pruning_reuses_the_snapshot_budget_across_imports() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let (mut components, state) = setup(&owner, Execution::Mixed, 1)?;
    let initial = state.version()?;
    let serial = state.fork()?;
    let x = row(3.)?;
    let feeds = [("x", &x)];
    let first = components
        .stage("populate", &state, &initial, 4.try_into()?, &feeds)?
        .limit_snapshots(2)?;
    let second = components.advance("populate", first, &feeds)?;
    assert_eq!(second.retained_snapshots(), 2);
    let before = store.live_page_counts()?.0;
    let usage = second.slot_retention()?;
    assert_eq!(usage.additional_bytes(), 0);
    assert_eq!(second.earliest_retained_within(0)?.get(), 1);
    assert!(usage.combined.logical_bytes > usage.live.logical_bytes);
    let second = second.retain_steps(|_| false)?;
    assert_eq!(second.retained_snapshots(), 0);
    assert_eq!(second.slot_retention()?.combined, usage.live);
    assert_eq!(store.live_page_counts()?.0, before);
    // Another import needs the same two snapshot credits. Never
    // resurrect step 1 when dropping the next tip.
    let third = components.advance("populate", second, &feeds)?;
    assert_eq!(third.retained_snapshots(), 2);
    let fourth = components.advance_replacing_tip("populate", third, &feeds)?;
    assert_eq!(fourth.retained_snapshots(), 2);
    assert!(fourth.retained_steps().map(|s| s.get()).eq([2, 4]));
    let fourth = fourth.retain_steps(|_| true)?;
    assert_eq!(fourth.latest_retained_at_or_before(1.try_into()?)?, None);
    for _ in 0..2 {
        components.run("populate", &serial, &feeds)?;
    }
    assert_eq!(state.version()?, initial);
    fourth.publish(2.try_into()?)?;
    assert_eq!(
        read(&mut components, &state)?,
        read(&mut components, &serial)?
    );
    let version = state.version()?;
    let again = components.stage("populate", &state, &version, 2.try_into()?, &feeds)?;
    let again = components.advance("populate", again, &feeds)?;
    let mut again = again;
    again.cancellation().cancel();
    assert!(again.rewind(2.try_into()?).is_err());
    assert!(again.rewind(1.try_into()?).is_err());
    assert!(again.slot_retention().is_err());
    assert!(again.earliest_retained_within(u64::MAX).is_err());
    assert!(
        again
            .retain_steps(|_| panic!("cancelled decision"))
            .is_err()
    );
    assert_eq!(state.version()?, version);
    Ok(())
}

#[test]
fn recovery_budget_refuses_unproven_prefixes_without_publishing() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(8.try_into()?, Arc::new(store.clone()));
    let (mut components, state) = setup(&owner, Execution::Mixed, 1)?;
    let original = state.version()?;
    let live = store.live_page_counts()?;
    let x = row(3.)?;
    let args = [("x", &x)];
    let pending = components
        .stage("populate", &state, &original, 2.try_into()?, &args)?
        .limit_snapshots(1)?;
    let error = components
        .advance("populate", pending, &args)
        .err()
        .unwrap();
    let reason = format!("{error:#}");
    assert!(
        reason.contains("snapshot limit 1") && reason.contains("exact snapshot"),
        "{reason}"
    );
    assert_eq!(state.version()?, original);
    assert_eq!(store.live_page_counts()?, live);
    let pending = components.stage("populate", &state, &original, 2.try_into()?, &args)?;
    let pending = components.advance("populate", pending, &args)?;
    assert_eq!(pending.retained_snapshots(), 2);
    assert!(pending.limit_snapshots(1).is_err());
    assert_eq!(state.version()?, original);
    assert_eq!(store.live_page_counts()?, live);
    Ok(())
}

#[path = "recovery/prefix.rs"]
mod prefix;

#[test]
fn replay_replaces_two_slot_suffix_only_after_a_complete_retry() -> anyhow::Result<()> {
    for mode in [Execution::Paged, Execution::Mixed] {
        let store = pool(32)?;
        let owner = KvOwner::with_store(5.try_into()?, Arc::new(store.clone()));
        let (mut graph, head) = setup(&owner, mode, 1)?;
        let (mut serial, reference) = setup(&KvOwner::dense(5.try_into()?), Execution::Dense, 1)?;
        let append = |g: &mut ManagedComponents, state: &ManagedState, x| -> anyhow::Result<()> {
            g.run("populate", state, &[("x", &row(x)?)])?;
            Ok(())
        };
        let cut = head.snapshot()?;
        append(&mut graph, &head, -7.)?;
        append(&mut graph, &head, -8.)?;
        let expected = head.version()?;
        let old = read(&mut graph, &head)?;
        let live = store.live_page_counts()?;
        {
            let (trial, _) = head.fork_for_replay(&expected, &cut)?;
            assert_eq!(store.live_page_counts()?, live);
            // The second slot starts one row ahead. Only it overflows.
            for x in [7., 8., 9.] {
                append(&mut graph, &trial, x)?;
            }
            let error = append(&mut graph, &trial, 10.).unwrap_err();
            assert!(format!("{error:#}").contains("capacity"), "{error:#}");
        }
        assert_eq!(store.live_page_counts()?, live);
        assert_eq!(head.version()?, expected);
        assert_eq!(read(&mut graph, &head)?, old);
        let (retry, point) = head.fork_for_replay(&expected, &cut)?;
        for x in [7., 8.] {
            append(&mut graph, &retry, x)?;
            append(&mut serial, &reference, x)?;
        }
        assert_eq!(read(&mut graph, &head)?, old);
        let before = store.live_page_counts()?;
        let held = head.snapshot()?;
        let accepted = head.promote(&point, &retry.snapshot()?)?;
        assert_eq!(accepted.version().epoch(), expected.epoch() + 1);
        assert_eq!(store.live_page_counts()?, before);
        assert_eq!(read(&mut graph, &held.fork()?)?, old);
        assert_ne!(read(&mut graph, &head)?, old);
        for next in [None, Some(9.)] {
            if let Some(x) = next {
                append(&mut graph, &head, x)?;
                append(&mut serial, &reference, x)?;
            }
            for (actual, expected) in read(&mut graph, &head)?
                .into_iter()
                .zip(read(&mut serial, &reference)?)
            {
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.into_iter().zip(expected) {
                    assert!((a - b).abs() < 2e-5, "{a} vs {b}");
                }
            }
        }
        drop((retry, cut, held, accepted, head));
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn nested_selection_reuses_the_leaf_and_leaves_replay_parents_unchanged() -> anyhow::Result<()> {
    for mode in [Execution::Paged, Execution::Mixed] {
        let store = pool(32)?;
        let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
        let (mut graph, root) = setup(&owner, mode, 1)?;
        let original = root.snapshot()?;
        let (child, outer) = original.fork_for_promotion()?;
        let checkpoint = child.snapshot()?;
        graph.run("populate", &child, &[("x", &row(9.)?)])?;
        let prior = read(&mut graph, &child)?;

        // Even restoring the same backing invalidates the outgoing edge.
        let previous = child.snapshot()?;
        let (other, stale) = previous.fork_for_promotion()?;
        let saved = other.snapshot()?;
        let current = child.restore(previous.version(), &previous)?;
        let error = root
            .promote_path(&outer, &[(&child, &stale)], &saved)
            .err()
            .unwrap();
        assert!(matches!(error.downcast_ref::<StateConflict>(),
            Some(StateConflict::PromotionParent { index: 0, cause }) if matches!(**cause, StateConflict::Stale { .. })));
        assert_eq!(&root.version()?, original.version());
        assert_eq!(other.version()?, *saved.version());
        drop((previous, other, saved));

        // Replay replaces 9 with 3. Select that cut even after the leaf
        // advances and leave the child at its original reading.
        let (leaf, inner) = child.fork_for_replay(&current, &checkpoint)?;
        graph.run("populate", &leaf, &[("x", &row(3.)?)])?;
        let chosen = leaf.snapshot()?;
        graph.run("populate", &leaf, &[("x", &row(8.)?)])?;

        let before = store.live_page_counts()?;
        let published = root.promote_path(&outer, &[(&child, &inner)], &chosen)?;
        assert_eq!(published.version().epoch(), original.version().epoch() + 1);
        assert_eq!(store.live_page_counts()?, before);
        assert_eq!(child.version()?, current);
        assert_eq!(read(&mut graph, &child)?, prior);
        assert_ne!(read(&mut graph, &leaf)?, read(&mut graph, &root)?);
        let (mut serial, reference) = setup(&KvOwner::dense(12.try_into()?), Execution::Dense, 1)?;
        serial.run("populate", &reference, &[("x", &row(3.)?)])?;
        assert_eq!(read(&mut graph, &root)?, read(&mut serial, &reference)?);
        assert!(
            root.promote_path(&outer, &[(&child, &inner)], &chosen)
                .is_err()
        );
        assert_eq!(child.version()?, current);
        drop((published, chosen, leaf, child, checkpoint, original, root));
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn nested_winner_promotes_both_slots_at_one_pinned_boundary() -> anyhow::Result<()> {
    // P = 2. The second slot starts one row ahead of the first.
    for length in [0usize, 1, 2, 3, 6] {
        let store = pool(32)?;
        let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
        let (mut graph, parent) = setup(&owner, Execution::Paged, length)?;
        let (mut serial, reference) =
            setup(&KvOwner::dense(12.try_into()?), Execution::Dense, length)?;
        let original = parent.snapshot()?;
        let baseline = store.live_page_counts()?;
        let (child, outer) = original.fork_for_promotion()?;
        let (loser, competing) = original.fork_for_promotion()?;
        assert_eq!(store.live_page_counts()?, baseline);
        let append =
            |graph: &mut ManagedComponents, state: &ManagedState, x| -> anyhow::Result<()> {
                graph.run("populate", state, &[("x", &row(x)?)])?;
                Ok(())
            };
        // Advance one slot through the row plan, then replace both together
        // through the two-slot component at the inner cut.
        let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
        let advance =
            |graph: &mut ManagedComponents, state: &ManagedState, x| -> anyhow::Result<()> {
                let x = row(x)?;
                graph.run(
                    "advance",
                    state,
                    &[("q", &q), ("q2", &q), ("k", &x), ("v", &x)],
                )?;
                Ok(())
            };
        // The first writer needs a new page only at a full boundary.
        let checkout = usize::from(length.is_multiple_of(2));
        advance(&mut graph, &child, 7.)?;
        assert_eq!(store.live_page_counts()?.0, baseline.0 + checkout);
        advance(&mut graph, &loser, -10.)?;
        assert_eq!(store.live_page_counts()?.0, baseline.0 + checkout + 1);
        let rejected = read(&mut graph, &loser)?;
        // Keep the displaced child cut pinned so reclamation cannot
        // hide an allocation during either promotion.
        let intermediate = child.snapshot()?;
        let (leaf, inner) = intermediate.fork_for_promotion()?;
        let pages = store.live_page_counts()?.0;
        append(&mut graph, &leaf, 11.)?;
        // Both stores now have length + 1 rows and can extend partial tails.
        assert_eq!(store.live_page_counts()?.0, pages + 2 * (length % 2));
        let chosen = leaf.snapshot()?;
        append(&mut graph, &leaf, 99.)?;
        let before = store.live_page_counts()?;
        let skipped = parent.promote(&outer, &chosen).err().unwrap();
        assert_eq!(
            skipped.downcast_ref::<StateConflict>(),
            Some(&StateConflict::WrongBranch)
        );
        assert!(parent.promote(&outer, &loser.snapshot()?).is_err());
        assert_eq!(&parent.version()?, original.version());
        let accepted = child.promote(&inner, &chosen)?;
        let promoted = parent.promote(&outer, &accepted)?;
        assert_eq!(promoted.version().epoch(), original.version().epoch() + 1);
        assert_eq!(store.live_page_counts()?, before);
        assert!(parent.promote(&competing, &loser.snapshot()?).is_err());
        assert_eq!(&parent.version()?, promoted.version());
        assert_eq!(read(&mut graph, &loser)?, rejected);
        advance(&mut serial, &reference, 7.)?;
        append(&mut serial, &reference, 11.)?;
        for (actual, expected) in read(&mut graph, &parent)?
            .into_iter()
            .zip(read(&mut serial, &reference)?)
        {
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.into_iter().zip(expected) {
                assert!((a - b).abs() < 2e-5, "prefix {length}: {a} vs {b}");
            }
        }
        assert_ne!(read(&mut graph, &parent)?, read(&mut graph, &leaf)?);
        drop((intermediate, accepted, chosen, leaf, child, loser));
        parent.restore(promoted.version(), &original)?;
        drop(promoted);
        assert_eq!(store.live_page_counts()?, baseline);
        drop((original, parent));
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn rewind_replaces_a_private_suffix_without_reusing_steps_or_credits() -> anyhow::Result<()> {
    for mode in [Execution::Dense, Execution::Mixed, Execution::Paged] {
        let store = pool(64)?;
        let owner = if mode == Execution::Dense {
            KvOwner::dense(12.try_into()?)
        } else {
            KvOwner::with_store(12.try_into()?, Arc::new(store.clone()))
        };
        let (mut components, state) = setup(&owner, mode, 1)?;
        let serial = state.fork()?;
        let base = state.snapshot()?;
        let first = row(3.)?;
        let extra = row(99.)?;
        let corrected = row(-8.)?;
        let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
        let one = [("q", &q), ("q2", &q), ("k", &first), ("v", &first)];
        let mut attempt = components.stage(
            "populate",
            &state,
            base.version(),
            5.try_into()?,
            &[("x", &first)],
        )?;
        attempt = components.advance("advance", attempt, &one)?;
        let pins = attempt.retained_snapshots();
        attempt = components.advance("advance", attempt, &one)?;
        attempt = components.advance("populate", attempt, &[("x", &extra)])?;
        let mut attempt = attempt.retain_steps(|step| step.get() != 3)?;
        assert!(attempt.rewind(3.try_into()?).is_err());
        assert_eq!(attempt.tip_step().get(), 4);
        attempt.rewind(2.try_into()?)?;
        assert_eq!(attempt.steps().get(), 4);
        assert_eq!(attempt.tip_step().get(), 2);
        assert_eq!(attempt.retained_snapshots(), pins);
        assert!(attempt.retained_steps().map(|s| s.get()).eq([1, 2]));
        assert!(attempt.inspect(4.try_into()?).is_err());
        assert_eq!(
            attempt
                .latest_retained_at_or_before(4.try_into()?)?
                .unwrap()
                .get(),
            2
        );
        assert_eq!(state.version()?, *base.version());
        assert!(state.restore(base.version(), &base).is_err());

        let attempt = components.advance("populate", attempt, &[("x", &corrected)])?;
        assert!(attempt.retained_steps().map(|s| s.get()).eq([1, 2, 5]));
        assert!(attempt.inspect(3.try_into()?).is_err());
        assert!(attempt.inspect(4.try_into()?).is_err());
        assert_eq!(
            read(&mut components, &state)?,
            read(&mut components, &serial)?
        );
        components.run("populate", &serial, &[("x", &first)])?;
        components.run("advance", &serial, &one)?;
        let expected = components.run("populate", &serial, &[("x", &corrected)])?;
        let selected = attempt.tip_step();
        let (snapshot, actual) = attempt.publish(selected)?;
        assert_eq!(snapshot.version().epoch(), base.version().epoch() + 1);
        assert_eq!(
            actual["z"].as_tensor().unwrap().as_bytes(),
            expected["z"].as_tensor().unwrap().as_bytes()
        );
        assert_eq!(
            read(&mut components, &state)?,
            read(&mut components, &serial)?
        );

        // A rewind frees retained storage but never buys more executions.
        let original = state.version()?;
        let mut limited = components.stage(
            "populate",
            &state,
            &original,
            2.try_into()?,
            &[("x", &first)],
        )?;
        limited = components.advance("populate", limited, &[("x", &extra)])?;
        limited.rewind(1.try_into()?)?;
        let err = components
            .advance("populate", limited, &[("x", &corrected)])
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains("invocation limit"));
        assert_eq!(state.version()?, original);
    }
    Ok(())
}

#[test]
fn rewind_failure_preserves_every_choice_and_allows_retry() -> anyhow::Result<()> {
    for leaf_only in [false, true] {
        let store = pool(32)?;
        let counts = StoreCounts::with_prefix_forks(if leaf_only { 0 } else { 2 }, leaf_only);
        let owner = KvOwner::with_store(12.try_into()?, counts.observe(store.clone()));
        let (mut components, state) = setup(&owner, Execution::Paged, 1)?;
        let serial = state.fork()?;
        let base = state.version()?;
        let first = row(1.)?;
        let second = row(3.)?;
        let last = row(50.)?;
        let mut attempt = components
            .stage("populate", &state, &base, 4.try_into()?, &[("x", &first)])?
            .limit_snapshots(0)?;
        attempt = components.advance("populate", attempt, &[("x", &second)])?;
        attempt = components.advance("populate", attempt, &[("x", &last)])?;
        let pages = store.live_page_counts()?;
        let err = attempt.rewind(2.try_into()?).unwrap_err();
        if leaf_only {
            assert!(format!("{err:#}").contains("earlier prefixes"), "{err:#}");
        } else {
            assert_eq!(counts.prefix_forks(), 2);
            assert!(format!("{err:#}").contains("second"), "{err:#}");
        }
        assert_eq!(store.live_page_counts()?, pages);
        assert_eq!(attempt.tip_step().get(), 3);
        assert!(attempt.retained_steps().map(|s| s.get()).eq([1, 2, 3]));
        assert!(attempt.inspect(3.try_into()?).is_ok());
        assert_eq!(state.version()?, base);
        for name in ["first", "second"] {
            assert!(matches!(
                attempt.recovery(2.try_into()?, name)?,
                SlotRecovery::ExactPrefix { .. }
            ));
        }
        let mut attempt = attempt.retain_steps(|step| !leaf_only || step.get() > 1)?;
        attempt.rewind(2.try_into()?)?;
        components.run("populate", &serial, &[("x", &first)])?;
        if leaf_only {
            components.run("populate", &serial, &[("x", &second)])?;
        } else {
            // This earlier prefix depends on the recovered child as its new anchor.
            attempt.rewind(1.try_into()?)?;
        }
        let selected = attempt.tip_step();
        attempt.publish(selected)?;
        assert_eq!(
            read(&mut components, &state)?,
            read(&mut components, &serial)?
        );
    }
    Ok(())
}

#[test]
fn restart_matches_serial_and_preserves_limits_across_imports() -> anyhow::Result<()> {
    let store = pool(32)?;
    let owner = KvOwner::with_store(12.try_into()?, Arc::new(store.clone()));
    let (mut program, state) = setup(&owner, Execution::Mixed, 1)?;
    let base = state.snapshot()?;
    let serial = state.fork()?;
    let x = row(99.)?;
    let y = row(-3.)?;
    let bad = [("x", &x)];
    let fix = [("x", &y)];
    let trial = program
        .stage("populate", &state, base.version(), 4.try_into()?, &bad)?
        .limit_snapshots(2)?;
    let trial = program.advance("populate", trial, &bad)?;
    assert_eq!(trial.retained_snapshots(), 2);
    let trial = program.advance_from_base("populate", trial, &fix)?;
    assert_eq!(trial.retained_snapshots(), 0);
    assert!(trial.latest_retained_at_or_before(2.try_into()?)?.is_none());
    let mut trial = program.advance("populate", trial, &bad)?;
    assert_eq!(trial.retained_snapshots(), 2);
    assert!(trial.rewind(1.try_into()?).is_err());
    assert!(trial.retained_steps().map(|s| s.get()).eq([3, 4]));
    let (committed, outputs) = trial.publish(3.try_into()?)?;
    let expected = program.run("populate", &serial, &fix)?;
    assert_eq!(
        outputs["z"].as_tensor().unwrap().as_bytes(),
        expected["z"].as_tensor().unwrap().as_bytes()
    );
    assert_eq!(read(&mut program, &state)?, read(&mut program, &serial)?);
    assert_eq!(committed.version().epoch(), base.version().epoch() + 1);

    let live = store.live_page_counts()?;
    for (limit, reason) in [(2, "invocation limit"), (3, "snapshot limit")] {
        let trial = program
            .stage(
                "populate",
                &state,
                committed.version(),
                limit.try_into()?,
                &bad,
            )?
            .limit_snapshots(0)?;
        let trial = program.advance_from_base("populate", trial, &fix)?;
        let err = program.advance("populate", trial, &bad).err().unwrap();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
        assert_eq!(state.version()?, *committed.version());
        assert_eq!(store.live_page_counts()?, live);
    }
    Ok(())
}

#[test]
fn restart_cancellation_cannot_overwrite_a_base_only_commit() -> anyhow::Result<()> {
    struct Cursor(u64);
    let owner = KvOwner::dense(8.try_into()?);
    let sessions = executors(&owner)?;
    let seed = row(1.)?;
    let seed = sessions["populate"].initial("b", [seed.clone(), seed])?;
    let mut program = ManagedComponents::bind(program()?.view(), sessions)?;
    let state = program.start_with_carry(&[("second", seed)], Cursor(2))?;
    let base = state.snapshot()?;
    let x = row(4.)?;
    let feeds = [("x", &x)];
    let limit = 2.try_into()?;
    let stage =
        |p: &mut ManagedComponents| p.stage("populate", &state, base.version(), limit, &feeds);
    let mut foreign = ManagedComponents::bind(super::program()?.view(), executors(&owner)?)?;
    let trial = stage(&mut program)?;
    let err = foreign
        .advance_from_base("populate", trial, &feeds)
        .err()
        .unwrap();
    assert!(
        format!("{err:#}").contains("foreign managed state"),
        "{err:#}"
    );
    let trial = stage(&mut program)?;
    let trial = program.advance_from_base("populate", trial, &feeds)?;
    assert!(trial.publish_with(1.try_into()?, Cursor(99)).is_err());
    assert_eq!(state.version()?, *base.version());
    let trial = stage(&mut program)?;
    let cancel = trial.cancellation();
    let late = program.advance_from_base("populate", trial, &feeds)?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    let retry = stage(&mut program)?;
    let retry = program.advance("populate", retry, &feeds)?;
    let committed = retry.publish_base_with(Cursor(3))?;
    assert!(late.publish_base_with(Cursor(99)).is_err());
    assert_eq!(base.carry().0, 2);
    assert_eq!(state.snapshot()?.carry().0, 3);
    assert_eq!(state.version()?.epoch(), base.version().epoch() + 1);
    // The rejected writes would have initialized the empty first slot.
    let q = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    assert!(
        program
            .read("inspect", &committed, &[("query", &q)])
            .is_err()
    );
    Ok(())
}
