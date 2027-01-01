use super::*;

/// Breadcrumbs must not change how a fault is classified.
///
/// [`is_environmental_access_violation_crash`] reads exactly two strings
/// out of stderr -- `panicked at` and `assertion` -- and treats either as
/// "this was a real test failure, do not retry". A stage breadcrumb is
/// written to stderr by three children covered by that classifier, so
/// wording that happened to contain either token would silently convert an
/// environmental crash into a hard failure and spend the retry budget on
/// the wrong verdict. The property is about the text, so it is asserted on
/// the text.
#[test]
fn a_stage_breadcrumb_is_invisible_to_the_crash_classifier() {
    let line = child_stage_line("spmd_parity", "pools-stopped");
    assert!(
        line.starts_with(CHILD_STAGE_MARKER),
        "a breadcrumb has to be greppable in a CI log: {line}"
    );
    assert!(
        !line.contains("panicked at") && !line.contains("assertion"),
        "this breadcrumb reads as a panic to the crash classifier: {line}"
    );
    // The real check: the classifier's verdict on a crash whose stderr is
    // nothing but breadcrumbs must equal its verdict on an empty stderr.
    const MARKER: &str = "NXRT_TEST_RESULT";
    const ACCESS_VIOLATION: i32 = -1_073_741_819;
    let breadcrumbs = format!(
        "{}\n{}\n",
        child_stage_line("spmd_parity", "body-complete"),
        child_stage_line("spmd_parity", "pools-stopped")
    );
    let verdict = |stderr: &str, stdout: &str| {
        crate::test_support::is_environmental_access_violation_crash(
            false,
            Some(ACCESS_VIOLATION),
            stdout,
            stderr,
            MARKER,
        )
    };
    for (stdout, expected) in [("", true), (MARKER, false)] {
        assert_eq!(
            verdict(&breadcrumbs, stdout),
            verdict("", stdout),
            "breadcrumbs changed the verdict for stdout {stdout:?}"
        );
        assert_eq!(verdict(&breadcrumbs, stdout), expected);
    }
}

/// Each site/stage pair has to be distinguishable in a log.
///
/// The whole value of a breadcrumb is answering "which child, and how far
/// did it get" from a CI log carrying all three children's stderr
/// interleaved. A formatter that dropped either field would still be
/// greppable and would still pass the classifier test above while
/// answering neither question.
#[test]
fn a_stage_breadcrumb_names_both_the_site_and_the_stage() {
    let line = child_stage_line("spmd_realized_width", "pools-stopped");
    assert!(line.contains("site=spmd_realized_width"), "{line}");
    assert!(line.contains("stage=pools-stopped"), "{line}");
    assert_ne!(
        child_stage_line("spmd_parity", "pools-stopped"),
        child_stage_line("affinity_defer", "pools-stopped"),
        "two different children produce the same breadcrumb"
    );
    assert_ne!(
        child_stage_line("spmd_parity", "body-complete"),
        child_stage_line("spmd_parity", "pools-stopped"),
        "two different stages of one child produce the same breadcrumb"
    );
}

#[test]
fn spmd_real_multi_op_int4_is_bit_identical_at_odd_worker_count() {
    let baseline = parity_child_output(false);
    let persistent = parity_child_output(true);
    assert_eq!(
        persistent, baseline,
        "odd-worker persistent SPMD output must be byte-identical to flag-OFF \
             across every sequential packed-int4 MatMulNBits op"
    );
}

/// The claim the Linux invariant in [`realized_width_report_with`] rests
/// on: no Linux exit status can be mistaken for the environmental crash.
///
/// That assertion is a tripwire for a condition that cannot occur here, so
/// it can never fire on this host and no mutation of it is catchable. What
/// *is* catchable is the premise — a Linux child exits with `0..=255`, or
/// reports no code at all when signalled, and `STATUS_ACCESS_VIOLATION` is
/// none of those. Proving the premise is what makes the tripwire more than
/// an assertion nobody has tested.
#[test]
fn the_environmental_retry_cannot_trigger_on_a_linux_exit_status() {
    for code in 0..=255i32 {
        assert!(
            !is_environmental_access_violation_crash(false, Some(code), "", "", SPMD_WIDTH_MARKER),
            "exit code {code} was classified as the environmental crash, so the retry \
                 is reachable on Linux and every `attempts == 1` invariant is unsound"
        );
    }
    // A signalled child (SIGSEGV, SIGKILL, the OOM killer) reports no code.
    assert!(
        !is_environmental_access_violation_crash(false, None, "", "", SPMD_WIDTH_MARKER),
        "a signalled child was classified as the environmental crash, which would retry \
             away a real segfault or an OOM kill"
    );
}

#[test]
fn every_realized_placement_has_its_own_wire_code() {
    use crate::decode_spmd::{PlacementBlindSpot, RealizedPlacement};
    let all = [
        RealizedPlacement::OneWorkerPerPhysicalCore,
        RealizedPlacement::SharedCore,
        RealizedPlacement::Unpinned,
        RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryUnsupported),
        RealizedPlacement::Unobservable(PlacementBlindSpot::AffinityQueryFailed),
        RealizedPlacement::Unobservable(PlacementBlindSpot::TopologyUndetected),
    ];
    let codes: std::collections::BTreeSet<&str> = all.iter().map(realized_placement_code).collect();
    // A collision would make two different facts indistinguishable on the
    // wire, and the one that matters is a blind spot colliding with the
    // success code -- exactly the failure this whole apparatus exists to
    // prevent, reintroduced in the serializer.
    assert_eq!(
        codes.len(),
        all.len(),
        "two realized placements share a wire code: {codes:?}"
    );
    assert!(
        !codes.contains("one-per-core")
            || realized_placement_code(&RealizedPlacement::OneWorkerPerPhysicalCore)
                == "one-per-core"
    );
}

#[test]
fn placement_verdict_accepts_only_the_placement_actually_in_force() {
    let pinned = [Some(2), Some(3)];

    // Agreement, including when `/proc` enumerates threads in another
    // order -- there is no thread-to-worker identity to preserve, because
    // `comm` truncation makes the workers indistinguishable by name.
    assert_eq!(
        placement_verdict(&pinned, Some(vec![vec![2], vec![3]])),
        Some(true)
    );
    assert_eq!(
        placement_verdict(&pinned, Some(vec![vec![3], vec![2]])),
        Some(true)
    );

    // The #1792 shape: the pool reports CPUs it is not on.
    assert_eq!(
        placement_verdict(&pinned, Some(vec![vec![2], vec![4]])),
        Some(false)
    );

    // A pin that was reported but never applied: the thread is still free
    // to run anywhere. `Some(false)`, not `None` -- the claim exists and is
    // untrue.
    assert_eq!(
        placement_verdict(&pinned, Some(vec![vec![2], vec![0, 1, 2, 3]])),
        Some(false)
    );

    // Unanswerable, and must not be scored: a partially pinned pool has no
    // single claim (a free worker may sit on a pinned worker's CPU), a
    // wholly unpinned pool makes no claim at all, and a thread count that
    // does not line up means the read raced the pool.
    assert_eq!(
        placement_verdict(&[Some(2), None], Some(vec![vec![2], vec![3]])),
        None
    );
    // The same case with the counts contrived to line up *after* the
    // unpinned slot is dropped. Without this, discarding `None` slots and
    // scoring the pinned subset is indistinguishable from rejecting the
    // pool, because the length check masks it -- and the subset verdict is
    // the dangerous one: it would let a pool with an entirely unplaced
    // worker report an honest placement.
    assert_eq!(
        placement_verdict(&[Some(2), None], Some(vec![vec![2]])),
        None
    );
    assert_eq!(placement_verdict(&[None, None], Some(vec![vec![2]])), None);
    assert_eq!(placement_verdict(&[], Some(vec![])), None);
    assert_eq!(placement_verdict(&pinned, Some(vec![vec![2]])), None);
    assert_eq!(placement_verdict(&pinned, None), None);
}
