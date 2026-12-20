//! Exercise process-wide startup settings in fresh test processes.
use nxrt_tracer::{TraceContext, prof_span, profile};
use std::path::PathBuf;

#[test]
fn stage_profile_modes() {
    const MODE: &str = "TEST_STAGE_PROFILE_MODE";
    let Ok(mode) = std::env::var(MODE) else {
        for mode in ["off", "aggregate", "timeline", "both", "probes"] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", "stage_profile_modes"])
                .env(MODE, mode)
                .env_remove("NXRT_PROFILE")
                .env_remove("NXRT_TRACE");
            if mode == "probes" {
                command.env("NXRT_PROFILE", "ops-sync,workers,mm");
            }
            if matches!(mode, "aggregate" | "both") {
                command.env("NXRT_PROFILE", "1");
            }
            if matches!(mode, "timeline" | "both") {
                command.env("NXRT_TRACE", "startup.json");
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "mode {mode} failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    };

    if mode == "probes" {
        assert!(!profile::enabled());
        assert!(!profile::tracing_enabled());
        profile::enable_stages();
        assert!(profile::enabled());
        assert_eq!(profile::probes().ops, profile::OpTiming::Sync);
        assert!(profile::probes().workers && profile::probes().mm);
        assert!(!profile::probes().phases);
        return;
    }
    assert_eq!(profile::probes(), &profile::Probes::default());
    let aggregate = matches!(mode.as_str(), "aggregate" | "both");
    let tracing = matches!(mode.as_str(), "timeline" | "both");
    assert_eq!(profile::enabled(), aggregate);
    assert_eq!(profile::tracing_enabled(), tracing);
    profile::record("b", 2_000);
    profile::record("a", 3_000);
    profile::record("b", 4_000);
    let rows = profile::snapshot();
    if aggregate {
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0],
            profile::StageSnapshot {
                stage: "b",
                total_ns: 6_000,
                calls: 2
            }
        );
        assert_eq!(rows[1].stage, "a");
        assert_eq!(
            profile::report(2)
                .lines()
                .nth(2)
                .unwrap()
                .split_whitespace()
                .collect::<Vec<_>>(),
            ["b", "0.006", "2", "3.00", "3.00"]
        );
        assert!(!profile::report(0).contains("inf"));
    } else {
        assert!(rows.is_empty());
    }

    let (runtime, events) = TraceContext::in_memory();
    {
        let mut stage = prof_span!("engine.step", "step" => 3);
        assert_eq!(stage.is_tracing(), tracing);
        stage.set_arg("size", 7_u64);
        let _operator = runtime.span("kernel", "compute");
    }
    assert_eq!(profile::trace_event_count(), usize::from(tracing));
    assert_eq!(
        profile::snapshot()
            .iter()
            .any(|row| row.stage == "engine.step"),
        aggregate
    );
    let doc = profile::trace_document_with(Some(&events));
    assert_eq!(doc["displayTimeUnit"], "ms");
    let timeline = doc["traceEvents"].as_array().unwrap();
    assert_eq!(timeline.len(), 1 + usize::from(tracing));
    assert_eq!(timeline.last().unwrap()["name"], "kernel");
    if tracing {
        let stage = &timeline[0];
        assert_eq!(stage["name"], "engine.step");
        assert_eq!(stage["cat"], "engine");
        assert_eq!(stage["ph"], "X");
        assert_eq!(stage["args"]["step"], 3);
        assert_eq!(stage["args"]["size"], 7);
        assert!(
            stage["args"]["source"]
                .as_str()
                .unwrap()
                .contains("stage_profile.rs:")
        );
        assert_eq!(stage["pid"], timeline[1]["pid"]);
        assert_eq!(stage["tid"], timeline[1]["tid"]);
    }
    profile::reset();
    assert!(profile::snapshot().is_empty());
    assert_eq!(profile::trace_event_count(), 0);
    assert_eq!(events.len(), 1);

    profile::set_trace_path(Some(PathBuf::from("override.json")));
    assert!(profile::tracing_enabled());
    assert_eq!(
        profile::trace_destination(),
        Some(PathBuf::from("override.json"))
    );
    drop(prof_span!("interactive"));
    let span = prof_span!("interrupted");
    profile::set_trace_path(None);
    drop(span);
    assert!(!profile::tracing_enabled());
    assert_eq!(profile::trace_destination(), None);
    assert_eq!(profile::trace_event_count(), 1);
    profile::clear_trace_override();
    assert_eq!(
        profile::trace_destination(),
        tracing.then(|| PathBuf::from("startup.json"))
    );
    assert_eq!(profile::tracing_enabled(), tracing);
}
