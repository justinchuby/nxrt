//! Transport-independent operations for an engine owner thread.
//!
//! The application owns the queue and the client's response lifetime. The
//! engine owns binding, session dispatch and the commit boundary.
pub mod operation;

use crate::{
    Engine, GenerateRequest, GenerateResult, GenerateTokenCallback, GenerationControl,
    PipelineGenerateRequest, SessionId, TokenBatchSink, ToolCallPolicy,
};

/// Media already prepared for the loaded engine.
pub enum GenerationMedia {
    Tensors(crate::multimodal::MultimodalInput),
    WindowedCpu(Box<crate::multimodal::windowed_image::PreparedWindowedChatImage>),
    WindowedCpuAudio {
        prompt: Box<crate::multimodal::windowed_audio::PreparedWindowedChatAudio>,
        encoded: Vec<u8>,
        reserve_output: bool,
    },
    /// Typed images and videos for the declared CPU media projector, in the
    /// prompt's slot order.
    ProjectedCpu {
        prompt: Box<crate::multimodal::projected_media::PreparedMediaChatPrompt>,
        media: Vec<crate::multimodal::projected_media::EncodedMedia>,
        reserve_output: bool,
    },
}

/// One turn on the engine that owns the optional session. Move the control
/// into this request. Use a cancellation probe rather than cloning the control
/// for a committed Native stream.
pub struct ServingRequest {
    pub request: GenerateRequest,
    pub session_id: Option<SessionId>,
    pub media: Option<GenerationMedia>,
    pub tool_call_policy: ToolCallPolicy,
    pub control: GenerationControl,
}

impl From<GenerateRequest> for ServingRequest {
    fn from(request: GenerateRequest) -> Self {
        Self {
            request,
            session_id: None,
            media: None,
            tool_call_policy: ToolCallPolicy::Disabled,
            control: GenerationControl::new(),
        }
    }
}

/// Optional synchronous observers on the owner thread. The default buffers
/// the result. Supply both token and stream for portable streaming delivery.
#[derive(Default)]
pub struct ServingCallbacks<'a> {
    /// Invoked when the engine accepts the turn.
    pub admitted: Option<&'a mut dyn FnMut()>,
    /// Token delivery for paths without a committed batch sink.
    pub token: Option<&'a mut GenerateTokenCallback<'a>>,
    /// Reserve capacity before Native commits a token batch.
    pub stream: Option<&'a mut dyn TokenBatchSink>,
}

impl Engine {
    /// Serve a single turn. Pass a sink to opt into pre-commit reservations
    /// on eligible Native streams. Other paths use the token callback, even
    /// when a sink is supplied. Buffered callers can observe tokens without
    /// opting into incremental commits. The returned result is terminal.
    ///
    /// Consume committed workflow publications on this owner before starting
    /// the next turn if the application exposes auxiliary workflow outputs.
    pub fn serve(
        &mut self,
        turn: ServingRequest,
        callbacks: ServingCallbacks<'_>,
    ) -> anyhow::Result<GenerateResult> {
        let ServingCallbacks {
            admitted,
            token,
            stream,
        } = callbacks;
        let ServingRequest {
            request,
            session_id,
            media,
            tool_call_policy,
            control,
        } = turn;
        match media {
            Some(GenerationMedia::WindowedCpuAudio {
                prompt,
                encoded,
                reserve_output,
            }) => {
                anyhow::ensure!(
                    session_id.is_none() && stream.is_none() && !tool_call_policy.observes_output(),
                    "single-window CPU audio generation is buffered, stateless and has no tool execution contract; remove streaming, session and tool options"
                );
                anyhow::ensure!(
                    self._prepared_model
                        .as_ref()
                        .is_some_and(|model| std::sync::Arc::ptr_eq(model, &prompt.model)),
                    "prepared audio prompt belongs to a different loaded model; render the prompt with this worker's original template"
                );
                self.generate_single_window_audio_cpu_inner(
                    GenerateRequest {
                        prompt: crate::GeneratePrompt::TokenIds(prompt.tokens),
                        options: request.options,
                    },
                    &encoded,
                    prompt.insertion,
                    Some(control),
                    reserve_output,
                    ServingCallbacks {
                        admitted,
                        token,
                        stream: None,
                    },
                )
            }
            Some(GenerationMedia::ProjectedCpu {
                prompt,
                media,
                reserve_output,
            }) => {
                anyhow::ensure!(
                    session_id.is_none() && stream.is_none() && !tool_call_policy.observes_output(),
                    "projected media generation is buffered, stateless and has no tool execution contract; remove streaming, session and tool options"
                );
                anyhow::ensure!(
                    self._prepared_model
                        .as_ref()
                        .is_some_and(|model| std::sync::Arc::ptr_eq(model, &prompt.model)),
                    "prepared media prompt belongs to a different loaded model; render the prompt with this model's original template"
                );
                self.generate_projected_media_cpu_inner(
                    GenerateRequest {
                        prompt: crate::GeneratePrompt::TokenIds(prompt.tokens),
                        options: request.options,
                    },
                    &media,
                    Some(control),
                    reserve_output,
                    ServingCallbacks {
                        admitted,
                        token,
                        stream: None,
                    },
                )
            }
            Some(GenerationMedia::WindowedCpu(image)) => {
                anyhow::ensure!(
                    session_id.is_none() && !tool_call_policy.observes_output(),
                    "windowed CPU image generation is stateless and has no tool-call execution contract; remove the session and tool options"
                );
                self.generate_prepared_windowed_cpu(
                    *image,
                    request.options,
                    Some(control),
                    admitted,
                    token,
                )
            }
            Some(GenerationMedia::Tensors(input)) => {
                let mut bound = input
                    .bind(
                        PipelineGenerateRequest::new(request)
                            .with_tool_call_policy(tool_call_policy),
                    )?
                    .with_generation_control(control);
                if let Some(id) = session_id {
                    // A named workflow owns both the interpreted state and
                    // the logical position observed by fork and checkpoint.
                    // Whole-turn publication uses the token callback.
                    if !self.has_native_decode_session() {
                        return self.generate_in_workflow_session(id, bound, admitted, token);
                    }
                    bound = bound.with_session_id(id.to_string());
                }
                if let Some(sink) = stream {
                    return self
                        .generate_with_pipeline_stream_callbacks(bound, admitted, token, sink);
                }
                self.generate_with_pipeline_callbacks(bound, admitted, token)
            }
            None => {
                if let Some(sink) = stream
                    && self.has_native_decode_session()
                {
                    return self.generate_committed_batches_with_tool_policy_sink(
                        session_id,
                        request,
                        tool_call_policy,
                        control.into_streaming()?,
                        admitted,
                        sink,
                    );
                }
                match session_id {
                    Some(id) => self.generate_in_session_with_tool_policy_callbacks(
                        id,
                        request,
                        tool_call_policy,
                        Some(control),
                        admitted,
                        token,
                    ),
                    None => self.generate_with_tool_policy_callbacks(
                        request,
                        tool_call_policy,
                        Some(control),
                        admitted,
                        token,
                    ),
                }
            }
        }
    }
}

/// A transport's routing table, indexed by the handles returned by submit.
/// Keep admission and token events separate. A rejected request never owns a row.
pub trait BatchReceiver {
    fn admission(&mut self, admission: crate::ContinuousBatchAdmission);
    fn event(&mut self, event: crate::ContinuousBatchEvent);
}
