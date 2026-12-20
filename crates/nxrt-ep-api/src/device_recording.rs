//! Optional graph-only recording of an already compiled, routed Device plan.

use std::{any::Any, num::NonZeroUsize};

use crate::{Result, TensorMut, TensorView};

/// Unsubmitted or pending recording. Its owner retains the graph, loaded
/// command code and private resources until the issuing submission completes.
pub trait DeviceRecording: Any + Send {
    /// # Safety
    /// Call exactly once, after every entry was successfully recorded. The
    /// caller must retain this object and all operand backing until the
    /// certified stream completes or quarantine them, including on error.
    unsafe fn enqueue(&mut self) -> Result<()>;
}

/// This kernel can record into a partition graph without an eager execution,
/// reading device payloads, or requiring per-entry workspace.
pub trait DeviceRecordingKernel {
    /// Start an empty graph on exactly the supplied active Device stream or
    /// reject it. No device computation may be enqueued here.
    fn begin_recording(&self, stream: NonZeroUsize) -> Result<Box<dyn DeviceRecording>>;

    /// Append this exact checked entry to the same graph, in routed order.
    /// Do not enqueue computation or retain the temporary Rust views.
    ///
    /// # Safety
    /// All views are from the active, certified submission. Backing may
    /// only be used when that submission enqueues and fences this graph.
    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()>;
}
