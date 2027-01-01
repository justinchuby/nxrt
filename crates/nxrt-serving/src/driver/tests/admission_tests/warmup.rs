use super::*;

/// A lone request with nothing else outstanding must be admitted at once.
///
/// This is the regression that made the "solo fast path" not fast: the loop
/// had no exit for this case except the settle deadline, so every solo
/// generation on a batching-capable engine paid MICROBATCH_MIN_WAIT of
/// first-token latency before taking a path that was supposed to skip the
/// batching machinery entirely.
#[test]
fn a_solo_request_is_admitted_without_waiting_to_settle() {
    assert_eq!(
        admission_step(1, 1, 0, true, false),
        AdmissionStep::Admit,
        "a solo request must not wait out the settle window"
    );
}

/// The same request must still be admitted once the window has closed.
#[test]
fn a_solo_request_is_admitted_after_the_settle_window_too() {
    assert_eq!(admission_step(1, 1, 0, true, true), AdmissionStep::Admit);
}

/// An outstanding sibling holds the batch open to the hard deadline.
#[test]
fn an_outstanding_sibling_holds_the_batch_open() {
    assert_eq!(
        admission_step(1, 2, 0, true, false),
        AdmissionStep::WaitForSibling
    );
    assert_eq!(
        admission_step(1, 2, 0, true, true),
        AdmissionStep::WaitForSibling,
        "a sibling outranks the settle deadline"
    );
}

/// A sibling that stops being outstanding must release the request.
///
/// `saw_pending_sibling` used to latch, so a single transient over-count
/// pinned a lone request to the slow continuous-batch path for the rest of
/// the admission window even after the supposed sibling had drained.
#[test]
fn a_sibling_that_drains_stops_holding_the_batch() {
    assert_eq!(
        admission_step(1, 2, 0, true, false),
        AdmissionStep::WaitForSibling
    );
    // Next iteration: the sibling is gone.
    assert_eq!(
        admission_step(1, 1, 0, true, false),
        AdmissionStep::Admit,
        "the decision must be re-derived, not latched"
    );
}

/// Having just accepted an arrival, wait briefly for its neighbours.
#[test]
fn a_fresh_arrival_waits_out_the_settle_window() {
    assert_eq!(
        admission_step(2, 2, 1, true, false),
        AdmissionStep::WaitToSettle,
        "an arrival suggests more may be in flight"
    );
    assert_eq!(
        admission_step(2, 2, 1, true, true),
        AdmissionStep::Admit,
        "but only until the window closes"
    );
}

/// Queued commands mean more work is available, so do not admit early.
#[test]
fn queued_commands_prevent_the_early_solo_exit() {
    assert_eq!(
        admission_step(1, 1, 0, false, false),
        AdmissionStep::WaitToSettle,
        "a non-empty deferred queue is not a solo request"
    );
}
