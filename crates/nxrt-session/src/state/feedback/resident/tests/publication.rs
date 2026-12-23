//! A successful Flush still leaves outputs owned by the pending decision.
use super::*;

#[test]
fn sibling_failure_or_veto_leaves_the_published_output_and_state_together() {
    let (_dir, plan, head) = fixture("output-veto");
    let previous = submit(&plan, reserve(&head), 7)
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    let branch = previous.state.fork();
    let before = previous.state.version();
    let check_previous = || {
        assert_eq!(head.version().unwrap(), *before);
        check(&head.pin().unwrap(), 8.);
        assert_eq!(
            plan.stream().readback(&previous.outputs[0]).unwrap(),
            7f32.to_ne_bytes()
        );
    };

    // The first step has fenced. The sibling writes both outputs and then
    // reports failure. Forward the error from the joint decision.
    let writer = reserve(&head);
    let receipt = writer.receipt();
    let ready = submit(&plan, writer, 8).finish().unwrap();
    let error = ready
        .publish_with_decision(|candidate| {
            candidate.with_readback(0, 4, |bytes| assert_eq!(bytes, 8f32.to_ne_bytes()))?;
            drop(submit(&plan, reserve(&branch), 13).finish()?);
            Ok(StateDecision::Publish)
        })
        .err()
        .unwrap();
    assert!(
        error
            .to_string()
            .contains("failed after writing disposable state"),
        "{error}"
    );
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    check(&branch.pin().unwrap(), 8.);
    check_previous();

    let ready = submit(&plan, reserve(&head), 8).finish().unwrap();
    let result = ready
        .publish_with_decision(|_| Ok(StateDecision::Abort))
        .unwrap();
    assert!(result.is_none());
    check_previous();

    let next = submit(&plan, reserve(&head), 8)
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    check(&next.state, 9.);
    assert_eq!(
        plan.stream().readback(&next.outputs[0]).unwrap(),
        8f32.to_ne_bytes()
    );
    assert_eq!(
        plan.stream().readback(&previous.outputs[0]).unwrap(),
        7f32.to_ne_bytes()
    );
}

#[test]
fn readback_is_bounded_and_cancelled_decisions_cannot_observe_more_outputs() {
    let (_dir, plan, head) = fixture("output-cancel");
    let base = head.version().unwrap();
    for (index, limit, message) in [(1, 4, "ordinary outputs"), (0, 3, "readback limit")] {
        let ready = submit(&plan, reserve(&head), 7).finish().unwrap();
        let error = ready
            .publish_with_decision(|candidate| {
                candidate.with_readback(index, limit, |_| panic!("invalid readback"))?;
                Ok(StateDecision::Publish)
            })
            .err()
            .unwrap();
        assert!(error.to_string().contains(message), "{error}");
    }
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let ready = submit(&plan, ticket, 7).finish().unwrap();
    cancel.cancel();
    assert!(matches!(
        ready.publish_with_decision(|_| panic!("decision after cancellation")),
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    let ticket = reserve(&head);
    let cancel = ticket.cancellation();
    let ready = submit(&plan, ticket, 7).finish().unwrap();
    let result = ready.publish_with_decision(|candidate| {
        let first = candidate.with_readback(0, 4, |_| cancel.cancel());
        assert!(matches!(
            first,
            Err(SessionError::StateConflict(StateConflict::Cancelled))
        ));
        let late = candidate.with_readback(0, 4, |_| panic!("read after cancellation"));
        assert!(matches!(
            late,
            Err(SessionError::StateConflict(StateConflict::Cancelled))
        ));
        Ok(StateDecision::Publish)
    });
    assert!(matches!(
        result,
        Err(SessionError::StateConflict(StateConflict::Cancelled))
    ));
    assert_eq!(head.version().unwrap(), base);
    check(&head.pin().unwrap(), 7.);
}

#[test]
#[cfg(panic = "unwind")]
fn unwinding_during_inspection_releases_the_attempt_and_the_staging_range() {
    let (_dir, plan, head) = fixture("output-unwind");
    let ticket = reserve(&head);
    let receipt = ticket.receipt();
    let ready = submit(&plan, ticket, 7).finish().unwrap();
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ready.publish_with_decision(|candidate| {
            candidate.with_readback(0, 4, |_| panic!("inspection veto"))?;
            Ok(StateDecision::Publish)
        })
    }));
    assert!(failure.is_err());
    assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
    check(&head.pin().unwrap(), 7.);
    let retry = submit(&plan, reserve(&head), 7)
        .finish()
        .unwrap()
        .publish()
        .unwrap();
    check(&retry.state, 8.);
}

#[test]
fn lost_sibling_fence_invalidates_even_an_already_completed_candidate() {
    let (_dir, plan, head) = fixture("output-quarantine");
    let branch = head.pin().unwrap().fork();
    let before = head.version().unwrap();
    let ready = submit(&plan, reserve(&head), 7).finish().unwrap();
    let error = ready
        .publish_with_decision(|_| {
            let failed = submit(&plan, reserve(&branch), 14).finish().err().unwrap();
            assert!(
                failed
                    .to_string()
                    .contains("did not submit resident output")
            );
            // A caller cannot suppress a lost fence by voting to publish.
            Ok(StateDecision::Publish)
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(head.version().unwrap(), before);
}

#[test]
fn independent_pending_reader_does_not_block_a_fenced_publication() {
    let (_dir, plan, head) = fixture("output-overlap");
    let branch = head.pin().unwrap().fork();
    let ready = submit(&plan, reserve(&head), 7).finish().unwrap();
    let pending = submit(&plan, reserve(&branch), 7);
    let committed = ready.publish().unwrap();
    assert!(plan.stream().readback(&committed.outputs[0]).is_err());
    drop(pending.finish().unwrap());
    assert_eq!(
        plan.stream().readback(&committed.outputs[0]).unwrap(),
        7f32.to_ne_bytes()
    );
    check(&committed.state, 8.);
    check(&branch.pin().unwrap(), 7.);
}

#[test]
fn lost_inspection_copy_never_calls_the_reader_or_grants_publication() {
    let (_dir, plugin) = pair_fixture("output-copy", "feedback-read-failure");
    let (plan, head) = paired_plan(plugin, true);
    let base = head.version().unwrap();
    let feed = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let ready = plan
        .warmup(reserve(&head), &[&feed], &mut loans(&plan), 65536)
        .unwrap();
    let error = ready
        .publish_with_decision(|candidate| {
            // Two uploads then one good readback. The fourth transfer writes
            // the Host staging range before reporting lost completion.
            candidate.with_readback(0, 4, |bytes| assert_eq!(bytes, 3f32.to_ne_bytes()))?;
            let copy = candidate.with_readback(0, 4, |_| panic!("unproven readback"));
            assert!(
                copy.unwrap_err()
                    .to_string()
                    .contains("fixture lost completion")
            );
            Ok(StateDecision::Publish)
        })
        .err()
        .unwrap();
    assert!(error.to_string().contains("Quarantined"), "{error}");
    assert_eq!(head.version().unwrap(), base);
}

// Same two Add nodes on the C fixture and the hardware qualification path.
// The old public result stays on independent backing while the private
// fixed-address bank is vetoed, then reused by the retry.
fn fixed_output_veto(plugin: StrictDevicePluginSpec) {
    let (plan, head) = paired_plan(plugin, true);
    let feed = plan.upload_input(1, &2f32.to_ne_bytes()).unwrap();
    let old = plan
        .warmup(reserve(&head), &[&feed], &mut loans(&plan), 65536)
        .unwrap()
        .publish()
        .unwrap();
    let mut cycle = plan
        .prepare_cycle(old.state.get(), &[&feed], &mut loans(&plan), false)
        .unwrap();
    let rejected = cycle
        .run(reserve(&head))
        .unwrap()
        .publish_with_decision(|candidate| {
            candidate.with_readback(0, 4, |bytes| assert_eq!(bytes, 6f32.to_ne_bytes()))?;
            Ok(StateDecision::Abort)
        })
        .unwrap();
    assert!(rejected.is_none());
    assert_eq!(head.version().unwrap(), *old.state.version());
    let read = |value| plan.stream().readback(value).unwrap();
    assert_eq!(read(&old.outputs[0]), 3f32.to_ne_bytes());
    assert_eq!(read(old.state.get().get("x").unwrap()), 4f32.to_ne_bytes());
    let accepted = cycle.run(reserve(&head)).unwrap().publish().unwrap();
    assert_eq!(read(&accepted.outputs[0]), 6f32.to_ne_bytes());
    assert_eq!(
        read(accepted.state.get().get("x").unwrap()),
        10f32.to_ne_bytes()
    );
    assert_eq!(read(&old.outputs[0]), 3f32.to_ne_bytes());
}

#[test]
fn fixed_output_veto_preserves_the_old_result_and_reuses_the_candidate_bank() {
    let (_dir, plugin) = pair_fixture("output-bank", "feedback-feed");
    fixed_output_veto(plugin);
}

#[test]
#[ignore = "requires NVIDIA hardware and a matching trusted NXRT_CUDA_PLUGIN_PATH"]
fn cuda_fixed_output_veto_preserves_the_old_result() {
    fixed_output_veto(cuda_plugin());
}
