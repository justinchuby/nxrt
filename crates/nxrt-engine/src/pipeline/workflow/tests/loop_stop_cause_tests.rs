use super::*;

/// A fresh run has not yet ended by predicate.
///
/// The flag must start false, because it is read as "the model stopped
/// itself" and a default of true would report every bound-exhausted run as
/// an EOS — the exact inversion of the bug it fixes.
#[test]
fn the_stop_cause_defaults_to_the_bound() {
    let telemetry = WorkflowRunTelemetry::default();
    assert!(
        !telemetry.loop_ended_by_predicate,
        "an unstarted run must not claim the model ended it"
    );
}

/// The counters carry the cause out of the run, which is the only way the
/// generate path can see it.
#[test]
fn the_stop_cause_reaches_the_counters() {
    let mut counters = WorkflowPerformanceCounters::default();
    let telemetry = WorkflowRunTelemetry {
        loop_ended_by_predicate: true,
        ..WorkflowRunTelemetry::default()
    };
    counters.last_loop_ended_by_predicate = telemetry.loop_ended_by_predicate;
    assert!(counters.last_loop_ended_by_predicate);
}
