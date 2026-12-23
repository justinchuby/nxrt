//! Target sampling against a deterministic draft. A predicted token belongs
//! to logical history, but enters KV only on the next materialization.
use super::*;
use nxrt_engine::{native_decode::RecoveryCuts, sampling::sample_categorical};
use nxrt_session::state::StateHandle;
use rand::{Rng, SeedableRng, rngs::StdRng};

type Pin = VersionPin<PagedBundle<Generation>>;

#[derive(Debug, PartialEq)]
enum Frontier {
    Logits(Vec<f32>),
    Pending(u32),
}

struct Generation {
    h: TensorState,
    rng: StdRng,
    history: Vec<u32>,
    frontier: Frontier,
}

impl Generation {
    fn logits(&self) -> &[f32] {
        let Frontier::Logits(row) = &self.frontier else {
            panic!("consume the selected token before reading new logits")
        };
        row
    }

    fn select(&mut self, token: u32) {
        assert!(matches!(self.frontier, Frontier::Logits(_)));
        self.history.push(token);
        self.frontier = Frontier::Pending(token);
    }
}

fn materialize(
    session: &mut FeedbackSession,
    step: &mut PagedLayerStep<'_>,
    previous: &Generation,
    token: u32,
) -> anyhow::Result<(Generation, Vec<f32>)> {
    let mut history = previous.history.clone();
    match previous.frontier {
        Frontier::Pending(id) => assert_eq!(token, id),
        Frontier::Logits(_) => history.push(token),
    }
    assert_eq!(history.len(), step.position() + 1);
    let (h, row) = advance(session, step, &previous.h, token as f32 + 1.)?;
    Ok((
        Generation {
            history,
            h,
            rng: previous.rng.clone(),
            frontier: Frontier::Logits(row.clone()),
        },
        row,
    ))
}

fn check_same(actual: &Pin, expected: &Pin) -> anyhow::Result<()> {
    let a = actual.get();
    let b = expected.get();
    assert_eq!(a.rows(), b.rows());
    let x = a.carry();
    let y = b.carry();
    assert_eq!(x.history, y.history);
    assert_eq!(x.rng, y.rng);
    assert_eq!(x.frontier, y.frontier);
    assert_eq!(
        x.h.get("h").unwrap().as_bytes(),
        y.h.get("h").unwrap().as_bytes()
    );
    let left = a.export()?;
    let right = b.export()?;
    assert_eq!(left.layers.len(), 2);
    assert_eq!(right.layers.len(), 2);
    for (l, r) in left.layers.iter().zip(right.layers) {
        assert_eq!(l.key, r.key);
        assert_eq!(l.value, r.value);
    }
    Ok(())
}

// The uninterrupted oracle never proposes a suffix, trims or finalizes a cut.
// Select one token at a time and record all draws in its private successor.
fn uninterrupted(
    stack: &PagedLayers,
    session: &mut FeedbackSession,
    seed: &Pin,
) -> anyhow::Result<Pin> {
    let head = seed.fork();
    let mut pin = head.pin()?;
    for pos in 0..2 {
        pin = stack
            .stage(head.reserve(pin.version())?, &[()], |step, prev, _| {
                let mut rng = prev.rng.clone();
                let id = sample_categorical(prev.logits(), rng.random());
                let (mut state, row) = materialize(session, step, prev, id)?;
                if pos == 1 {
                    state.select(sample_categorical(&row, rng.random()));
                }
                state.rng = rng;
                Ok((state, ()))
            })?
            .publish_prefix(NonZeroUsize::MIN)?;
    }
    Ok(pin)
}

fn consume(
    stack: &PagedLayers,
    session: &mut FeedbackSession,
    head: &StateHandle<PagedBundle<Generation>>,
) -> anyhow::Result<Pin> {
    stack
        .stage(head.reserve(&head.version()?)?, &[()], |step, prev, _| {
            let Frontier::Pending(id) = prev.frontier else {
                panic!("missing pending token")
            };
            materialize(session, step, prev, id)
        })?
        .publish_prefix(NonZeroUsize::MIN)
}

#[test]
fn cancelled_sample_after_two_of_four_matches_uninterrupted_generation() -> anyhow::Result<()> {
    let pool = store(16, 2)?;
    let ordinary = stack(&pool, StateEncoding::Portable)?;
    let verify = stack(&pool, StateEncoding::ExperimentalV1)?;
    let group = SharedWeightGroup::new("sampling");
    let spec = TensorStateSpec::new(
        &group,
        vec![TensorSlot {
            name: "h".into(),
            dtype: DataType::Float32,
            shape: vec![StateExtent::Fixed(2)],
        }],
    )?;
    let mut a = recurrent(&group, &spec, "reference")?;
    let mut b = recurrent(&group, &spec, "verify")?;
    let seed = {
        let head = ordinary.start(Generation {
            h: spec.initial(vec![("h", Tensor::from_f32(&[2], &[0., 0.])?)])?,
            rng: StdRng::seed_from_u64(42),
            history: vec![1],
            frontier: Frontier::Pending(1),
        })?;
        consume(&ordinary, &mut a, &head)?
    };
    let reference = uninterrupted(&ordinary, &mut a, &seed)?;
    let expected = reference.get().carry();
    let Frontier::Pending(bonus) = expected.frontier else {
        panic!("no bonus")
    };
    let draft = [expected.history[1], expected.history[2], (bonus + 1) % 6, 5];
    let continuation = consume(&ordinary, &mut a, &reference.fork())?;
    drop((a, ordinary));
    for sparse in [false, true] {
        let head = seed.fork();
        let base = head.pin()?;
        let counts = pool.live_page_counts()?;
        for attempt in ["cancel", "error", "retry"] {
            let ticket = head.reserve(base.version())?;
            let cancel = ticket.cancellation();
            let run = |step: &mut PagedLayerStep<'_>, prev: &Generation, &id: &u32| {
                materialize(&mut b, step, prev, id)
            };
            // Select with a private stream. A rejection leaves exactly one
            // already selected token beyond the materialized prefix.
            let decide = |outputs: &[Vec<f32>]| {
                assert_eq!(outputs.len(), 4);
                let mut rng = base.get().carry().rng.clone();
                let rows = std::iter::once(base.get().carry().logits())
                    .chain(outputs.iter().map(Vec::as_slice));
                for (i, row) in rows.enumerate() {
                    let token = sample_categorical(row, rng.random());
                    if draft.get(i) != Some(&token) {
                        assert_eq!(i, 2);
                        return (NonZeroUsize::new(i).unwrap(), token, rng);
                    }
                }
                unreachable!()
            };
            let mut finalized = 0;
            let mut attach = |carry: &mut Generation, rows: &[Vec<f32>], token, rng| {
                finalized += 1;
                assert_eq!(rows.len(), 2);
                assert_eq!(rows.last().unwrap(), carry.logits());
                assert_eq!(carry.history, expected.history[..3]);
                carry.rng = rng;
                carry.select(token);
                assert_eq!(token, bonus);
                // The callback runs with neither lock held.
                assert_eq!(head.version()?, *base.version());
                assert_eq!(base.get().export()?.sequence_len, 1);
                match attempt {
                    "cancel" => assert_eq!(cancel.cancel(), WriteOutcome::Aborted),
                    "error" => anyhow::bail!("injected sampler failure"),
                    _ => {}
                }
                Ok(())
            };
            let result = if sparse {
                let proposal =
                    verify.stage_sparse(ticket, &draft, &RecoveryCuts::default(), run)?;
                let (cut, token, rng) = decide(proposal.outputs());
                proposal
                    .publish_prefix_with(cut, 2, |carry, rows| attach(carry, rows, token, rng))
                    .map(|p| {
                        assert_eq!(p.plan.replay(), 1..3);
                        p.pin
                    })
            } else {
                let proposal = verify.stage(ticket, &draft, run)?;
                let (cut, token, rng) = decide(proposal.outputs());
                proposal.publish_prefix_with(cut, |carry, rows| attach(carry, rows, token, rng))
            };
            assert_eq!(finalized, 1);
            if attempt == "retry" {
                let pin = result?;
                assert_eq!(
                    cancel.cancel(),
                    WriteOutcome::Published(pin.version().clone())
                );
                assert_eq!(pin.version().epoch(), base.version().epoch() + 1);
                check_same(&pin, &reference)?;
                let next = consume(&verify, &mut b, &head)?;
                check_same(&next, &continuation)?;
                assert_eq!(next.get().rows(), 4);
                assert_eq!(next.get().carry().rng, expected.rng);
            } else {
                let error = result.err().unwrap();
                if attempt == "cancel" {
                    assert!(matches!(
                        error.downcast_ref::<StateConflict>(),
                        Some(StateConflict::Cancelled)
                    ));
                } else {
                    assert!(format!("{error:#}").contains("injected sampler failure"));
                }
                assert_eq!(head.version()?, *base.version());
                check_same(&head.pin()?, &seed)?;
                assert_eq!(pool.live_page_counts()?, counts);
            }
        }
    }
    drop((seed, reference, continuation));
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

// A zero match may still consume the boundary logits and select a correction.
// Dropping the proposal instead would lose that decision.
#[test]
fn first_mismatch_can_commit_a_correction_without_materializing_any_draft() -> anyhow::Result<()> {
    let pool = store(10, 2)?;
    let stack = stack(&pool, StateEncoding::Portable)?;
    let run = |step: &mut PagedLayerStep<'_>, _: &(Vec<f32>, Option<u32>), &x: &f32| {
        read(step, 0, &[x, -x])?;
        let row = read(step, 1, &[x, -x, 1.])?;
        Ok(((row, None), ()))
    };
    for prefill in [false, true] {
        let head = stack.start((vec![0., 1.], None))?;
        if prefill {
            stack
                .stage(head.reserve(&head.version()?)?, &[2.], run)?
                .publish_prefix(NonZeroUsize::MIN)?;
        }
        let base = head.pin()?;
        let checkpoint = base.get().export()?;
        let correct = sample_categorical(&base.get().carry().0, 0.5);
        let draft = [(correct + 1) as f32, 9., 10.];
        for sparse in [false, true] {
            let branch = base.fork();
            let version = branch.version()?;
            let ticket = branch.reserve(&version)?;
            let decide = |old: &(Vec<f32>, Option<u32>)| {
                assert_eq!(old, base.get().carry());
                Ok((vec![], Some(sample_categorical(&old.0, 0.5))))
            };
            let pin = if sparse {
                stack
                    .stage_sparse(ticket, &draft, &RecoveryCuts::default(), run)?
                    .publish_base_with(decide)?
            } else {
                stack
                    .stage(ticket, &draft, run)?
                    .publish_base_with(decide)?
            };
            assert_eq!(pin.version().epoch(), version.epoch() + 1);
            assert_eq!(pin.get().carry(), &(vec![], Some(correct)));
            assert_eq!(pin.get().rows(), base.get().rows());
            let current = pin.get().export()?;
            assert_eq!(current.sequence_len, checkpoint.sequence_len);
            for (a, b) in current.layers.iter().zip(&checkpoint.layers) {
                assert_eq!(a.key, b.key);
                assert_eq!(a.value, b.value);
            }
            assert_eq!(base.get().carry().1, None);
        }
        let invalid = stack
            .stage(head.reserve(base.version())?, &draft, run)?
            .publish_prefix_with(4.try_into()?, |_, _| {
                panic!("invalid cut must not finalize")
            });
        assert!(invalid.is_err());
        let ticket = head.reserve(base.version())?;
        let cancel = ticket.cancellation();
        let staged = stack.stage(ticket, &draft, run)?;
        assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
        assert!(
            staged
                .publish_base_with(|_| panic!("cancelled attempt must not finalize"))
                .is_err()
        );
        assert_eq!(head.version()?, *base.version());
    }
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn late_finalizer_cannot_displace_a_replacement_writer() -> anyhow::Result<()> {
    use std::rc::Rc;
    let pool = store(10, 2)?;
    let stack = stack(&pool, StateEncoding::Portable)?;
    let head = stack.start(0usize)?;
    let base = head.version()?;
    let ticket = head.reserve(&base)?;
    let cancel = ticket.cancellation();
    let loans = Rc::new(());
    let run = |step: &mut PagedLayerStep<'_>, carry: &usize, &token: &usize| {
        read(step, 0, &[1., 2.])?;
        read(step, 1, &[3., 4., 5.])?;
        Ok((carry + token, loans.clone()))
    };
    let pending = stack.stage(ticket, &[1, 2, 3, 4], run)?;
    assert_eq!(Rc::strong_count(&loans), 5);
    let error = pending
        .publish_prefix_with(2.try_into()?, |carry, outputs| {
            assert_eq!(outputs.len(), 2);
            assert_eq!(Rc::strong_count(&loans), 3);
            *carry = 100;
            assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
            let winner = stack
                .stage(head.reserve(&base)?, &[9], run)?
                .publish_prefix(NonZeroUsize::MIN)?;
            assert_eq!(*winner.get().carry(), 9);
            Ok(())
        })
        .err()
        .unwrap();
    assert!(matches!(
        error.downcast_ref::<StateConflict>(),
        Some(StateConflict::Cancelled)
    ));
    assert_eq!(Rc::strong_count(&loans), 1);
    assert_eq!(head.version()?.epoch(), base.epoch() + 1);
    assert_eq!(*head.pin()?.get().carry(), 9);
    assert_eq!(head.pin()?.get().rows(), 1);
    assert_eq!(pool.live_page_counts()?, (1, 0));
    drop(head);
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}
