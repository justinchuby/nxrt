//! Profile and trace snapshots from the serving runtime and its providers.
pub use nxrt_scheduler::TierSnapshot;
pub use nxrt_tracer::profile::{StageSnapshot, enabled, snapshot, tracing_enabled};

pub use nxrt_engine::runtime_trace::{
    trace_document as perfetto_trace_document, trace_event_count as perfetto_event_count,
};
