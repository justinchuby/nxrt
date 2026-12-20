//! Optional graph-only recording of an already compiled, routed Device plan.

use std::{any::Any, num::NonZeroUsize};

use crate::{EpError, Result, TensorMut, TensorView};

/// Native-private identity of a single retained recording attempt.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplaySubmission {
    pub stream: usize,
    pub plan: usize,
    pub slot: u64,
    pub generation: u64,
}

/// One compiled read-only past port and its writable present result.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReplayStatePair {
    pub past: usize,
    pub present: usize,
}

/// Physical capacity derives from a compiled boundary input's element count
/// and the actual typed intermediate. The slot is the compiled buffer sink.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayScratchSpec {
    pub slot: usize,
    pub source_input: usize,
    pub onnx_dtype: i32,
}

/// Unsubmitted or pending recording. Its owner retains the graph, loaded
/// command code and private resources until the issuing submission completes.
pub trait DeviceRecording: Any + Send {
    /// Resume validation and parameter recording on this slot, after the
    /// preceding attempt has been fenced by the Native host.
    ///
    /// # Safety
    /// The identity must come from the current retained submission. All
    /// backing used by the previous executable remains owned by that slot.
    unsafe fn begin_replay(&mut self, _submission: ReplaySubmission) -> Result<()> {
        Err(EpError::KernelFailed(
            "this graph recording cannot be reused; select an explicitly supported retained Device plan".into(),
        ))
    }

    /// # Safety
    /// Call once per certified attempt, after every entry has been recorded.
    /// An invocation-local recording is one-shot. A retained recording must
    /// be fenced on its exact stream and enter `begin_replay` for a new
    /// generation before another enqueue. Keep this object and every operand
    /// alive until the fence or quarantine them, including on error.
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
