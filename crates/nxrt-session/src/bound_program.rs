//! Select one plan for a complete bound execution or recording operation.
use crate::{
    CaptureDecline, DeviceBindingOutputs, DeviceGraphCaptureResult, DeviceGraphReplayResult,
    DeviceIoBinding, InferenceSession, RegionInputs, Result, SessionError, Tensor,
    session_plan::SessionPlan,
};

/// Each target owns its workspace and recordings. Selecting one never builds
/// a sibling and never implicitly falls back to another program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProgramTarget {
    Main,
    /// Single-trip Scan specialization only. Use Main for longer sequences.
    DecodeInline,
    /// Independent speculative execution. Bind separate state destinations.
    Verify,
}

/// Exclusive, allocation-free access to a prepared program. Its plan stays
/// in the owning session, including across a capture decline or replay error.
pub struct BoundProgram<'a>(&'a mut SessionPlan);

impl InferenceSession {
    fn program_mut(&mut self, target: ProgramTarget) -> Option<&mut SessionPlan> {
        match target {
            ProgramTarget::Main => Some(&mut self.exec),
            ProgramTarget::DecodeInline => self.decode_inline_exec.as_deref_mut(),
            ProgramTarget::Verify => self.verify_exec.as_deref_mut(),
        }
    }

    /// Borrow one prepared target. Prepare a sibling with
    /// [Self::enable_decode_inline] or [Self::enable_verify_sibling] first.
    pub fn bound_program(&mut self, target: ProgramTarget) -> Result<BoundProgram<'_>> {
        self.program_mut(target).map(BoundProgram).ok_or_else(|| {
            let action = match target {
                ProgramTarget::Main => "rebuild the session",
                ProgramTarget::DecodeInline => {
                    "call enable_decode_inline and check that it returned true"
                }
                ProgramTarget::Verify => "call enable_verify_sibling first",
            };
            SessionError::Internal(format!(
                "program {target:?} has not been prepared. Please {action}"
            ))
        })
    }

    /// Retire only this target's session recording. Missing siblings have
    /// nothing to reset. Routed recordings remain owned by their lane.
    pub fn reset_program_graph(&mut self, target: ProgramTarget) -> Result<bool> {
        self.program_mut(target)
            .map_or(Ok(false), SessionPlan::reset_device_graph)
    }
}

impl BoundProgram<'_> {
    /// Reserve workspace using this target's actual ports. A deferred
    /// report leaves remaining admission checks to eager execution.
    pub fn prepare(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::WorkspacePreparationReport> {
        self.0.prepare_with_device_bindings(inputs, bindings, None)
    }

    /// Run using current inputs and persistent device bindings.
    pub fn run(
        &mut self,
        inputs: RegionInputs<'_>,
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceBindingOutputs> {
        self.0.run_bound(inputs, bindings, None)
    }

    /// An explicit decline submits no work. A routed program uses a retained
    /// execution lane for recording.
    pub fn try_capture(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<DeviceGraphCaptureResult> {
        self.0.try_capture_with_device_bindings(inputs, bindings)
    }

    /// Only [DeviceGraphReplayResult::NotExecuted] permits an eager retry.
    pub fn replay(&mut self, bindings: &mut [DeviceIoBinding]) -> Result<DeviceGraphReplayResult> {
        self.0.replay_device_graph(bindings)
    }

    pub fn captured_segment_count(&self) -> usize {
        self.0
            .single()
            .map_or(0, |exec| exec.captured_segment_count())
    }

    pub fn capture_segmentation(&self) -> &[CaptureDecline] {
        self.0
            .single()
            .map_or(&[], |exec| exec.capture_segmentation())
    }

    /// Poll only the selected recording owner before consuming its output.
    pub fn check_device_capture_error(&self) -> Result<u32> {
        self.0.check_device_capture_error()
    }
}
