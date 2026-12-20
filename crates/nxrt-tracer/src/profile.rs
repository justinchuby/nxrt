//! Process-wide stage timings and Chrome trace events.
//!
//! Set `NXRT_PROFILE=1` for aggregate statistics or `NXRT_TRACE`
//! for a timeline. Add comma-separated probes such as `NXRT_PROFILE=1,ops,mm`
//! to collect additional diagnostics. Both settings are read on first use. A runtime trace
//! destination can override the startup setting independently of aggregation.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::panic::Location;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::time::Instant;

use crate::{ARG_SOURCE, Args, MemoryCollector, TraceContext};

/// Per-operator timing detail, ordered by the amount of instrumentation.
/// Only the last two modes drain the execution provider between nodes.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum OpTiming {
    #[default]
    /// Skip per-node timers.
    Off,
    /// Time host dispatch without waiting for the device.
    Dispatch,
    /// Drain the execution provider after each node.
    Sync,
    /// Drain after each node and group by first output shape.
    Shapes,
}

/// Independent instruments selected at startup. A regular stage profile
/// does not enable any of the higher-cost probes.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Probes {
    /// Per-operator timing detail.
    pub ops: OpTiming,
    /// Executor control flow and subgraph dispatch.
    pub phases: bool,
    /// CPU weight preparation.
    pub mm: bool,
    /// CPU attention phases (requires the GQA instrumentation feature).
    pub gqa: bool,
    /// Per-worker CPU decode timings.
    pub workers: bool,
    /// Plugin dispatch phases (requires the dispatch probe feature).
    pub dispatch: bool,
    /// Speculative decoding phases.
    pub speculative: bool,
    /// Per-step CUDA decoder diagnostics.
    pub cuda_steps: bool,
    /// Source attribution for CUDA raw allocations.
    pub cuda_alloc: bool,
}

impl Probes {
    fn parse(value: &str) -> (bool, Self) {
        let mut stages = false;
        let mut probes = Self::default();
        for name in value.split(',') {
            match name {
                "" | "0" | "false" | "off" => {}
                "1" | "true" | "yes" | "stages" => stages = true,
                "ops" => probes.ops = probes.ops.max(OpTiming::Dispatch),
                "ops-sync" => probes.ops = probes.ops.max(OpTiming::Sync),
                "ops-shapes" => probes.ops = OpTiming::Shapes,
                "phases" => probes.phases = true,
                "mm" => probes.mm = true,
                "gqa" => probes.gqa = true,
                "workers" => probes.workers = true,
                "dispatch" => probes.dispatch = true,
                "spec" => probes.speculative = true,
                "cuda-steps" => probes.cuda_steps = true,
                "cuda-alloc" => probes.cuda_alloc = true,
                unknown => eprintln!(
                    "NXRT_PROFILE: ignoring unknown probe {unknown:?}. Choose comma-separated \
                     stages,ops,ops-sync,ops-shapes,phases,mm,gqa,workers,dispatch,spec,cuda-steps,cuda-alloc"
                ),
            }
        }
        (stages, probes)
    }
}

struct Settings {
    aggregate: AtomicBool,
    probes: Probes,
    startup_path: Option<PathBuf>,
    destination: RwLock<Option<PathBuf>>,
    tracing: AtomicBool,
}

impl Settings {
    fn new(profile: Option<&str>, trace: Option<String>) -> Self {
        let (aggregate, probes) = Probes::parse(profile.unwrap_or_default());
        let path = trace.filter(|s| !s.is_empty()).map(PathBuf::from);
        Self {
            aggregate: AtomicBool::new(aggregate),
            probes,
            startup_path: path.clone(),
            tracing: AtomicBool::new(path.is_some()),
            destination: RwLock::new(path),
        }
    }

    fn set_path(&self, path: Option<PathBuf>) {
        let mut destination = self.destination.write().unwrap_or_else(|e| e.into_inner());
        *destination = path;
        self.tracing.store(destination.is_some(), Ordering::Release);
    }
}

static SETTINGS: LazyLock<Settings> = LazyLock::new(|| {
    Settings::new(
        std::env::var("NXRT_PROFILE").ok().as_deref(),
        std::env::var("NXRT_TRACE").ok(),
    )
});

/// Whether to accumulate wall times and call counts.
#[must_use]
pub fn enabled() -> bool {
    SETTINGS.aggregate.load(Ordering::Relaxed)
}

/// Request stage totals programmatically without replacing selected probes.
pub fn enable_stages() {
    SETTINGS.aggregate.store(true, Ordering::Relaxed);
}

/// Return the process-wide selection without reading the environment again.
#[must_use]
pub fn probes() -> &'static Probes {
    &SETTINGS.probes
}

/// Direct subsequent spans to a timeline, or disable tracing with `None`.
pub fn set_trace_path(path: Option<PathBuf>) {
    SETTINGS.set_path(path);
}

/// Restore the destination selected at startup.
pub fn clear_trace_override() {
    set_trace_path(SETTINGS.startup_path.clone());
}

/// Current timeline output path, including any runtime override.
#[must_use]
pub fn trace_destination() -> Option<PathBuf> {
    SETTINGS
        .destination
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Check the current recording state without locking or copying the path.
#[must_use]
pub fn tracing_enabled() -> bool {
    SETTINGS.tracing.load(Ordering::Acquire)
}

static TIMELINE: LazyLock<(TraceContext, Arc<MemoryCollector>)> =
    LazyLock::new(TraceContext::in_memory);

/// A scoped timer that records its lifetime on drop.
pub struct Span {
    stage: &'static str,
    start: Option<Instant>,
    args: Option<Args>,
    location: &'static Location<'static>,
}

impl Span {
    /// Open a stage. Disabled spans skip the clock and the collector.
    #[must_use]
    #[track_caller]
    pub fn new(stage: &'static str) -> Self {
        let trace = tracing_enabled();
        Self {
            stage,
            start: (trace || enabled()).then(Instant::now),
            args: trace.then(Args::new),
            location: Location::caller(),
        }
    }

    /// Attach a Chrome trace argument when recording a timeline.
    pub fn set_arg(&mut self, key: &'static str, value: impl Into<serde_json::Value>) {
        if let Some(args) = self.args.take() {
            self.args = Some(args.with(key, value));
        }
    }

    /// Whether this span was opened with timeline recording enabled.
    #[must_use]
    pub fn is_tracing(&self) -> bool {
        self.args.is_some()
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        let elapsed = start.elapsed();
        if enabled() {
            record(self.stage, elapsed.as_nanos());
        }
        if let Some(args) = self.args.take()
            && tracing_enabled()
        {
            let category = self.stage.split('.').next().unwrap_or(self.stage);
            let source = format!("{}:{}", self.location.file(), self.location.line());
            TIMELINE.0.complete(
                self.stage,
                category,
                start,
                elapsed,
                Some(args.with(ARG_SOURCE, source)),
            );
        }
    }
}

/// Open a profiling [span](crate::profile::Span) for a static stage name.
#[macro_export]
macro_rules! prof_span {
    ($stage:expr) => {
        $crate::profile::Span::new($stage)
    };
    ($stage:expr, $key:expr => $value:expr) => {{
        let mut span = $crate::profile::Span::new($stage);
        if span.is_tracing() {
            span.set_arg($key, $value);
        }
        span
    }};
}

/// Retained stage events, excluding any separately collected operator events.
#[must_use]
pub fn trace_event_count() -> usize {
    TIMELINE.1.len()
}

/// Export the stage timeline as Chrome trace JSON.
#[must_use]
pub fn trace_document() -> serde_json::Value {
    trace_document_with(None)
}

/// Include independently collected runtime events in the same trace document.
/// Both collectors use the process clock and the same thread lane allocator.
#[must_use]
pub fn trace_document_with(runtime: Option<&MemoryCollector>) -> serde_json::Value {
    let mut events = Vec::new();
    TIMELINE.1.append_json_events(&mut events);
    if let Some(runtime) = runtime {
        runtime.append_json_events(&mut events);
    }
    let mut document = serde_json::json!({"displayTimeUnit": "ms"});
    document["traceEvents"] = serde_json::Value::Array(events);
    document
}

/// Write the stage timeline when a destination is configured.
pub fn write_trace() -> std::io::Result<()> {
    if let Some(path) = trace_destination() {
        std::fs::write(path, serde_json::to_vec(&trace_document())?)?;
    }
    Ok(())
}

/// One stage's accumulated cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageSnapshot {
    /// Static label supplied by the caller.
    pub stage: &'static str,
    /// Sum of measured durations in nanoseconds.
    pub total_ns: u128,
    /// Number of measurements.
    pub calls: u64,
}

static STAGES: Mutex<BTreeMap<&'static str, StageSnapshot>> = Mutex::new(BTreeMap::new());

/// Add a duration in nanoseconds when aggregate profiling is enabled.
pub fn record(stage: &'static str, nanos: u128) {
    if enabled() {
        let mut stages = STAGES.lock().unwrap_or_else(|e| e.into_inner());
        let entry = stages.entry(stage).or_insert(StageSnapshot {
            stage,
            total_ns: 0,
            calls: 0,
        });
        entry.total_ns += nanos;
        entry.calls += 1;
    }
}

/// Return the most expensive stages first, breaking ties by stage name.
#[must_use]
pub fn snapshot() -> Vec<StageSnapshot> {
    let mut rows: Vec<_> = STAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .copied()
        .collect();
    rows.sort_by_key(|row| std::cmp::Reverse(row.total_ns));
    rows
}

/// Render a per-token timing table from the same snapshot used by API callers.
#[must_use]
pub fn report(tokens: u64) -> String {
    let mut out = format!(
        "{:<26} {:>12} {:>10} {:>14} {:>12}\n{}\n",
        "stage",
        "total_ms",
        "calls",
        "us/call",
        "us/token",
        "-".repeat(78)
    );
    for row in snapshot() {
        let micros = row.total_ns as f64 / 1_000.0;
        writeln!(
            out,
            "{:<26} {:>12.3} {:>10} {:>14.2} {:>12.2}",
            row.stage,
            micros / 1_000.0,
            row.calls,
            micros / row.calls as f64,
            micros / tokens.max(1) as f64
        )
        .expect("writing to a String cannot fail");
    }
    out
}

/// Clear aggregate statistics and the stage timeline, preserving configuration.
pub fn reset() {
    STAGES.lock().unwrap_or_else(|e| e.into_inner()).clear();
    TIMELINE.1.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_probes_are_independent_and_compose() {
        assert_eq!(Probes::parse("1"), (true, Probes::default()));
        assert_eq!(Probes::parse("0"), (false, Probes::default()));
        assert_eq!(
            Probes::parse("workers"),
            (
                false,
                Probes {
                    workers: true,
                    ..Probes::default()
                }
            )
        );
        assert_eq!(Probes::parse("ops").1.ops, OpTiming::Dispatch);
        assert_eq!(Probes::parse("ops-sync,ops").1.ops, OpTiming::Sync);
        assert_eq!(
            Probes::parse("ops-shapes,ops-sync,ops").1.ops,
            OpTiming::Shapes
        );
        assert_eq!(Probes::parse("ops,ops-shapes").1.ops, OpTiming::Shapes);
        assert_eq!(
            Probes::parse("ops-typo,mm,mm"),
            (
                false,
                Probes {
                    mm: true,
                    ..Probes::default()
                }
            )
        );
        assert_eq!(
            Probes::parse("stages,phases,mm,gqa,workers,dispatch,spec,cuda-steps,cuda-alloc"),
            (
                true,
                Probes {
                    ops: OpTiming::Off,
                    phases: true,
                    mm: true,
                    gqa: true,
                    workers: true,
                    dispatch: true,
                    speculative: true,
                    cuda_steps: true,
                    cuda_alloc: true
                }
            )
        );
    }

    #[test]
    fn settings_preserve_case_sensitive_profile_and_nonempty_trace() {
        for value in ["1", "true", "yes"] {
            assert!(
                Settings::new(Some(value), None)
                    .aggregate
                    .load(Ordering::Relaxed)
            );
        }
        for value in ["on", "TRUE", " true ", "0", ""] {
            assert!(
                !Settings::new(Some(value), None)
                    .aggregate
                    .load(Ordering::Relaxed)
            );
        }
        assert!(!Settings::new(None, None).aggregate.load(Ordering::Relaxed));
        assert!(
            Settings::new(None, Some(String::new()))
                .startup_path
                .is_none()
        );
    }
}
