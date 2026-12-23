use super::*;
use nxrt_engine::native_decode::RecoveryCuts;

#[test]
fn misaligned_checkpoints_restore_32_and_replay_only_the_verified_suffix() -> anyhow::Result<()> {
    let kv = RecoveryCuts::new(std::iter::once(0..=64))?;
    let a = RecoveryCuts::new([64..=64, 0..=0, 32..=32, 40..=40])?;
    let b = RecoveryCuts::new([0..=0, 32..=32, 46..=46, 64..=64])?;
    assert_eq!(a.plan(48).unwrap().direct(), 40);
    assert_eq!(b.plan(48).unwrap().direct(), 46);
    let common = kv.intersect(&a).intersect(&b);
    let plan = common.plan(48).unwrap();
    assert_eq!(plan.matched(), 48);
    assert_eq!(plan.replay(), 32..48);

    let pool = store(34, 2)?;
    let stack = stack_with_capacity(&pool, StateEncoding::Portable, 66)?;
    let group = SharedWeightGroup::new("sparse-hybrid");
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "h".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(2)],
        }],
    )?;
    let mut feedback = recurrent(&group, &spec, "verify")?;
    let mut sibling = recurrent(&group, &spec, "continue")?;
    let head = stack.start(spec.initial(vec![("h", Tensor::from_f32(&[2], &[0., 0.])?)])?)?;
    let base = head.pin()?;
    let xs: Vec<_> = (1..=64).map(|n| 2. * n as f32).collect();
    let mut positions = Vec::new();
    let proposal = stack.stage_sparse(
        head.reserve(base.version())?,
        &xs,
        &common,
        |step, carry, &x| {
            positions.push(step.position());
            assert_eq!(head.version()?, *base.version());
            advance(&mut feedback, step, carry, x)
        },
    )?;
    assert_eq!(proposal.checkpoints(), &[32, 64]);
    assert_eq!(proposal.outputs().len(), 64);
    assert_eq!(proposal.plan(48.try_into()?)?, plan);
    assert!(proposal.plan(65.try_into()?).is_err());
    let per_row = 2 * 2 * (4 + 5) * size_of::<f32>();
    assert_eq!(proposal.bytes_read(), (1..=64).sum::<usize>() * per_row);
    let accepted = proposal.publish_prefix(48.try_into()?, 16)?;
    assert_eq!(accepted.plan, plan);
    assert_eq!(
        accepted.replay_bytes_read,
        (33..=48).sum::<usize>() * per_row
    );
    assert_eq!(positions, (0..64).chain(32..48).collect::<Vec<_>>());
    assert_eq!(accepted.pin.version().epoch(), base.version().epoch() + 1);
    assert_eq!(pool.live_page_counts()?, (24, 0));
    check(&accepted.pin, &xs[..48])?;
    let branch = accepted.pin.fork();
    let next = stack
        .stage(
            branch.reserve(&branch.version()?)?,
            &xs[48..49],
            |step, carry, &x| advance(&mut sibling, step, carry, x),
        )?
        .publish_prefix(NonZeroUsize::MIN)?;
    check(&next, &xs[..49])?;
    check(&head.pin()?, &xs[..48])?;
    drop((base, next, head, accepted, branch));
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn every_sparse_cut_matches_dense_including_a_partial_base_page() -> anyhow::Result<()> {
    let pool = store(12, 2)?;
    let layers = stack(&pool, StateEncoding::ExperimentalV1)?;
    let head = layers.start(0u32)?;
    let run = |step: &mut PagedLayerStep<'_>, carry: &u32, &x: &u32| {
        let next = carry * 2 + x;
        read(step, 0, &[x as f32, 2.])?;
        let out = read(step, 1, &[next as f32, 4., 5.])?;
        Ok((next, out))
    };
    let seed = layers
        .stage(head.reserve(&head.version()?)?, &[1], run)?
        .publish_prefix(NonZeroUsize::MIN)?;
    let xs = [2, 5, 8, 9, 3, 4, 7];
    let checkpoints = RecoveryCuts::new([3..=3, 6..=6])?;
    for n in 1..=xs.len() {
        let exact = seed.fork();
        let dense = layers
            .stage(exact.reserve(&exact.version()?)?, &xs[..n], run)?
            .publish_prefix(n.try_into()?)?;
        let branch = seed.fork();
        let proposal =
            layers.stage_sparse(branch.reserve(&branch.version()?)?, &xs, &checkpoints, run)?;
        assert_eq!(proposal.checkpoints(), &[3, 6, 8]);
        let plan = proposal.plan(n.try_into()?)?;
        let cut = *[1, 3, 6, 8].iter().rev().find(|&&p| p <= n + 1).unwrap();
        assert_eq!(plan.replay(), cut..n + 1);
        let result = proposal.publish_prefix(n.try_into()?, n + 1 - cut)?;
        assert_eq!(result.replay_bytes_read == 0, plan.replay().is_empty());
        assert_eq!(result.pin.get().export()?, dense.get().export()?);
        assert_eq!(result.pin.get().carry(), dense.get().carry());
        assert_eq!(head.version()?, *seed.version());
    }
    assert_eq!(pool.live_page_counts()?, (1, 0));
    Ok(())
}

#[test]
fn failed_replay_keeps_the_base_and_releases_its_lease_for_retry() -> anyhow::Result<()> {
    let pool = store(3, 0)?;
    let layers = stack(&pool, StateEncoding::Portable)?;
    let head = layers.start(0u32)?;
    let base = head.version()?;
    let xs = [(); 6];
    let count = NonZeroUsize::new(4).unwrap();
    for (fault, expected) in [
        ("budget", "needs 4 replay steps"),
        ("divergence", "replay output differs at position 2"),
        ("failure", "injected replay failure"),
        ("cancel", "cancel"),
        ("retry", ""),
    ] {
        let ticket = head.reserve(&base)?;
        let cancel = ticket.cancellation();
        let mut calls = 0;
        let proposal =
            layers.stage_sparse(ticket, &xs, &RecoveryCuts::default(), |step, carry, _| {
                calls += 1;
                read(step, 0, &[1., 2.])?;
                read(step, 1, &[3., 4., 5.])?;
                let mut output = *carry;
                if calls == xs.len() + 3 {
                    match fault {
                        "divergence" => output += 1,
                        "failure" => anyhow::bail!("injected replay failure"),
                        "cancel" => assert_eq!(cancel.cancel(), WriteOutcome::Aborted),
                        _ => {}
                    }
                }
                Ok((carry + 1, output))
            })?;
        assert_eq!(proposal.checkpoints(), &[6]);
        let mut finalized = false;
        let result =
            proposal.publish_prefix_with(count, if fault == "budget" { 3 } else { 4 }, |_, _| {
                finalized = true;
                Ok(())
            });
        assert_eq!(finalized, fault == "retry");
        if fault == "retry" {
            let pin = result?.pin;
            assert_eq!(pin.get().rows(), 4);
            assert_eq!(*pin.get().carry(), 4);
            assert_eq!(pool.live_page_counts()?, (2, 0));
            break;
        }
        let error = result.err().unwrap();
        assert!(format!("{error:#}").contains(expected), "{error:#}");
        assert_eq!(calls, if fault == "budget" { 6 } else { 9 });
        assert_eq!(head.version()?, base);
        assert_eq!(pool.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
fn interval_sweep_agrees_with_enumerated_checkpoint_sets() -> anyhow::Result<()> {
    fn cuts(mask: u32) -> anyhow::Result<RecoveryCuts> {
        RecoveryCuts::new(
            (0..6)
                .rev()
                .filter(|&i| mask & (1 << i) != 0)
                .map(|i| i..=i),
        )
    }
    for x in 0u32..64 {
        for y in 0u32..64 {
            let common = cuts(x)?.intersect(&cuts(y)?);
            for end in 0..=6 {
                let expected = (0..=end).rev().find(|&n| x & y & (1 << n) != 0);
                assert_eq!(common.plan(end).map(|plan| plan.direct()), expected);
            }
        }
    }
    let last = usize::MAX;
    let spans = RecoveryCuts::new([10..=last, last..=last, 0..=8, 6..=12])?;
    assert_eq!(spans.plan(last).unwrap().direct(), last);
    let reversed = std::ops::RangeInclusive::new(7, 6);
    assert!(RecoveryCuts::new([reversed]).is_err());
    Ok(())
}

#[test]
fn compact_attention_coverage_matches_individual_page_checks() -> anyhow::Result<()> {
    for kept_sinks in [0, 1, 3, 10] {
        let mut cache = PagedKvCache::new(2, 8);
        let seq = cache.create_sequence();
        cache.append(seq, 11)?;
        cache.apply_sliding_window_with_sinks(seq, 4, kept_sinks)?;
        for sinks in [0, 1, 2, 5, 11] {
            for window in [0, 1, 3, 4, 5, usize::MAX] {
                let cuts = RecoveryCuts::attention(&cache, seq, sinks, window)?;
                let mut previous = None;
                for end in 0usize..=12 {
                    if cache
                        .validate_attention_cut(
                            seq,
                            end,
                            sinks.min(end),
                            end.saturating_sub(window),
                        )
                        .is_ok()
                    {
                        previous = Some(end);
                    }
                    assert_eq!(
                        cuts.plan(end).map(|plan| plan.direct()),
                        previous,
                        "kept {kept_sinks}, require {sinks} + {window}, cut {end}"
                    );
                }
            }
        }
        cache.remove(seq)?;
        assert!(RecoveryCuts::attention(&cache, seq, 1, 1).is_err());
    }
    Ok(())
}

#[test]
fn sparse_carries_release_skipped_steps_before_the_acceptance_decision() -> anyhow::Result<()> {
    use std::rc::Rc;
    let pool = store(8, 0)?;
    let layers = stack(&pool, StateEncoding::Portable)?;
    let live = Rc::new(());
    let head = layers.start(live.clone())?;
    let cuts = RecoveryCuts::new([4..=4, 8..=8])?;
    let pending = layers.stage_sparse(
        head.reserve(&head.version()?)?,
        &[(); 16],
        &cuts,
        |step, base, _| {
            read(step, 0, &[1., 2.])?;
            read(step, 1, &[3., 4., 5.])?;
            Ok((base.clone(), ()))
        },
    )?;
    assert_eq!(pending.checkpoints(), &[4, 8, 16]);
    // One sentinel, one pinned base and exactly the three staged carries.
    assert_eq!(Rc::strong_count(&live), 5);
    drop(pending);
    assert_eq!(Rc::strong_count(&live), 2);
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}
