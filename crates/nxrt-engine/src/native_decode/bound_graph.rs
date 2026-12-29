//! One submission policy for persistent decode, verify and paged reader ports.
//! A recording belongs to its selected plan. Only a confirmed pre-submit
//! refusal permits an eager forward with the same inputs.

use super::{
    CaptureDeclineReport, DeviceGraphCaptureResult, DeviceIoBinding, InferenceSession, Tensor,
};
use anyhow::{Result, bail, ensure};
use nxrt_session::{DeviceBindingOutputs, DeviceGraphReplayResult};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum GraphPhase {
    NeedsWarmup,
    Armed,
    Ready,
    Unsupported,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Target {
    Main,
    DecodeInline,
    Verify,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Submission {
    Eager,
    Captured,
    Replayed,
    ExecutedAndRetired,
    Rewarmed,
}

impl GraphPhase {
    /// Advance only after validating the outputs of the submitted forward.
    /// A capture decline sticks even if the subsequent eager attempt fails.
    pub(super) fn run(
        &mut self,
        target: Target,
        session: &mut InferenceSession,
        ports: &mut [DeviceIoBinding],
        expected_outputs: Option<usize>,
        declined: impl FnOnce(CaptureDeclineReport),
    ) -> Result<Submission> {
        let eager = |session: &mut InferenceSession, ports: &mut [DeviceIoBinding]| {
            Ok(match target {
                Target::Main => session.run_with_device_bindings(&[], ports)?,
                Target::DecodeInline => {
                    session.run_decode_inline_with_device_bindings(&[], ports)?
                }
                Target::Verify => session.run_verify_sibling_with_device_bindings(&[], ports)?,
            })
        };
        match self {
            Self::Ready => {
                let replay = match target {
                    Target::Main => session.replay_device_graph(ports),
                    Target::DecodeInline => session.replay_decode_inline_device_graph(ports),
                    Target::Verify => session.replay_verify_sibling_device_graph(ports),
                };
                return self.finish_replay(replay, || eager(session, ports), expected_outputs);
            }
            Self::Armed => {
                let capture = match target {
                    Target::Main => session.try_capture_with_device_bindings(&[], ports),
                    Target::DecodeInline => {
                        session.try_capture_decode_inline_with_device_bindings(&[], ports)
                    }
                    Target::Verify => {
                        session.try_capture_verify_sibling_with_device_bindings(&[], ports)
                    }
                }?;
                match capture {
                    DeviceGraphCaptureResult::Captured(outputs) => {
                        require_bound(&outputs, expected_outputs)?;
                        *self = Self::Ready;
                        return Ok(Submission::Captured);
                    }
                    DeviceGraphCaptureResult::NotCapturable(report) => {
                        *self = Self::Unsupported;
                        declined(report);
                    }
                }
            }
            Self::NeedsWarmup | Self::Unsupported => {}
        }
        let outputs = eager(session, ports)?;
        // Paged readers require a complete bound set even for eager runs.
        // Other eager forwards may also expose optional Host outputs.
        if expected_outputs.is_some() {
            require_bound(&outputs, expected_outputs)?;
        }
        if *self == Self::NeedsWarmup {
            *self = Self::Armed;
        }
        Ok(Submission::Eager)
    }

    fn finish_replay(
        &mut self,
        replay: Result<DeviceGraphReplayResult, nxrt_session::SessionError>,
        eager: impl FnOnce() -> Result<DeviceBindingOutputs>,
        expected_outputs: Option<usize>,
    ) -> Result<Submission> {
        match replay? {
            DeviceGraphReplayResult::Replayed => Ok(Submission::Replayed),
            DeviceGraphReplayResult::ExecutedAndRetired => {
                *self = Self::NeedsWarmup;
                Ok(Submission::ExecutedAndRetired)
            }
            DeviceGraphReplayResult::NotExecuted => {
                require_bound(&eager()?, expected_outputs)?;
                *self = Self::Armed;
                Ok(Submission::Rewarmed)
            }
        }
    }
}

fn require_bound(outputs: &[Option<Tensor>], expected: Option<usize>) -> Result<()> {
    if let Some(count) = expected {
        ensure!(
            outputs.len() == count,
            "paged reader expected {count} bound outputs, got {}. Rebuild the reader with the current output ports",
            outputs.len()
        );
    }
    if let Some(index) = outputs.iter().position(Option::is_some) {
        bail!(
            "bound forward returned output {index} on the host, leaving its device binding stale. Discard this step and rebuild the bindings for the current output shapes."
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Graph, Node, NodeId, static_shape};

    #[test]
    fn only_unsubmitted_replay_can_retry() {
        use DeviceGraphReplayResult::*;
        let mut calls = 0;
        for (outcome, next, event) in [
            (Replayed, GraphPhase::Ready, Submission::Replayed),
            (
                ExecutedAndRetired,
                GraphPhase::NeedsWarmup,
                Submission::ExecutedAndRetired,
            ),
            (NotExecuted, GraphPhase::Armed, Submission::Rewarmed),
        ] {
            let mut phase = GraphPhase::Ready;
            let submission = phase
                .finish_replay(
                    Ok(outcome),
                    || {
                        assert_eq!(outcome, NotExecuted);
                        calls += 1;
                        Ok(vec![None].into())
                    },
                    Some(1),
                )
                .unwrap();
            assert_eq!((phase, submission), (next, event));
        }
        assert_eq!(calls, 1);
        let mut phase = GraphPhase::Ready;
        let error = phase
            .finish_replay(
                Err(nxrt_session::SessionError::Internal("submitted".into())),
                || panic!("must not retry a failed submission"),
                None,
            )
            .unwrap_err();
        assert!(error.to_string().contains("submitted"));
        let error = phase
            .finish_replay(Ok(NotExecuted), || bail!("eager failed"), None)
            .unwrap_err();
        assert!(error.to_string().contains("eager failed"));
        let error = phase
            .finish_replay(
                Ok(NotExecuted),
                || Ok(vec![None, Some(Tensor::from_f32(&[1], &[1.0])?)].into()),
                None,
            )
            .unwrap_err();
        assert!(error.to_string().contains("output 1 on the host"));
        let error = phase
            .finish_replay(Ok(NotExecuted), || Ok(Default::default()), Some(2))
            .unwrap_err();
        assert!(error.to_string().contains("expected 2 bound outputs"));
        assert_eq!(phase, GraphPhase::Ready);
    }

    #[test]
    fn declined_recording_keeps_the_selected_plan_and_current_ports() -> Result<()> {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([1]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
        graph.add_input(x);
        graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![y]));
        graph.add_output(y);
        let mut session = InferenceSession::from_graph(graph)?;
        let mut ports = [
            session.allocate_device_binding(
                "x",
                None::<String>,
                DataType::Float32,
                vec![1],
                vec![1],
            )?,
            session.allocate_device_output_binding("y", DataType::Float32, vec![1], vec![1])?,
        ];
        let mut phase = GraphPhase::NeedsWarmup;
        let mut declines = 0;
        for (input, next) in [
            (1.0f32, GraphPhase::Armed),
            (2., GraphPhase::Unsupported),
            (-3., GraphPhase::Unsupported),
        ] {
            ports[0].write_bytes(0, &input.to_ne_bytes())?;
            let event = phase.run(Target::Main, &mut session, &mut ports, Some(1), |_| {
                declines += 1
            })?;
            assert_eq!(event, Submission::Eager);
            assert_eq!(phase, next);
            assert_eq!(ports[1].read_bytes()?, (-input).to_ne_bytes());
        }
        assert_eq!(declines, 1);
        for target in [Target::DecodeInline, Target::Verify] {
            ports[0].write_bytes(0, &9f32.to_ne_bytes())?;
            assert!(
                phase
                    .run(target, &mut session, &mut ports, None, |_| panic!())
                    .is_err()
            );
            assert_eq!(ports[1].read_bytes()?, 3f32.to_ne_bytes());
        }
        Ok(())
    }
}
