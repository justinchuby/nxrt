//! Explicitly committed voice turns and shared native realtime prompting.
use crate::{
    Engine, GenerationControl, TextResources,
    realtime::{RealtimeInput, RealtimeOutput, RealtimeSession, RealtimeTokenBudget},
};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::{
    RealtimeMode, RealtimeSpec,
    realtime::{RealtimeContract, realtime_contract},
};
use nxrt_model_io::{ChatTemplate, TemplateLimits, TokenizationOptions, Tokenizer};
use serde_json::json;
use std::{
    collections::BTreeMap,
    num::{NonZeroU32, NonZeroUsize},
};

#[derive(Clone, Copy)]
pub enum PromptOperation {
    SessionStart,
    UserText,
    ToolResult,
    ResponseStart,
}
impl PromptOperation {
    fn name(self) -> &'static str {
        match self {
            Self::SessionStart => "session_start",
            Self::UserText => "user_text",
            Self::ToolResult => "tool_result",
            Self::ResponseStart => "response_start",
        }
    }
}
pub struct PreparedPrompt {
    pub text: String,
    pub tokens: Vec<u32>,
}
pub struct RealtimePrompts {
    template: ChatTemplate,
    limits: TemplateLimits,
    max_tokens: NonZeroUsize,
}
impl RealtimePrompts {
    pub fn new(spec: &RealtimeSpec, limits: TemplateLimits, max_tokens: NonZeroUsize) -> Self {
        Self {
            template: ChatTemplate::from_source(spec.prompt_template.clone()),
            limits,
            max_tokens,
        }
    }
    /// Render one bounded fragment. The caller owns session settings and tools.
    pub fn prepare(
        &self,
        tokenizer: &Tokenizer,
        contract: &RealtimeContract,
        operation: PromptOperation,
        mut kwargs: BTreeMap<String, serde_json::Value>,
        tools: &str,
    ) -> Result<PreparedPrompt> {
        kwargs.insert("operation".into(), json!(operation.name()));
        let rendered = self.template
            .render_with_limited_kwargs(&[], Some(tools), false, None, &kwargs, self.limits)
            .with_context(|| {
                format!(
                    "render realtime profile '{}' {} prompt; repair realtime.prompt_template or reduce the supplied text/settings",
                    contract.profile(),
                    operation.name()
                )
            })?;
        let tokens = tokenizer
            .encode_with_options(
                &rendered,
                TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .with_context(|| {
                format!(
                    "tokenize realtime {} prompt using the package tokenizer",
                    operation.name()
                )
            })?;
        ensure!(
            tokens.len() <= self.max_tokens.get(),
            "realtime {} prompt has {} tokens, exceeding its {}-token admission budget; shorten text/instructions or increase the configured realtime prompt budget",
            operation.name(),
            tokens.len(),
            self.max_tokens
        );
        Ok(PreparedPrompt {
            text: rendered,
            tokens,
        })
    }
}

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// Mono normalized f32. The capture and playback clocks are independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceFormat {
    pub input_hz: u32,
    pub output_hz: u32,
    pub max_input_samples: usize,
}

#[derive(Clone, Copy)]
pub struct VoiceOptions {
    pub rendering: TemplateLimits,
    pub max_prompt_tokens: NonZeroUsize,
    pub max_output_tokens: NonZeroU32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Ready,
    Listening,
    Committed,
    Responding(u64),
    Failed,
}

/// A playback queue can hold this independently of the model owner.
/// Call discard before flushing hardware, then interrupt the session on its
/// owner thread. A packet already submitted to a speaker cannot be recalled.
#[derive(Clone)]
pub struct Playback(Arc<AtomicBool>);
impl Playback {
    fn new() -> Self {
        Self(Arc::new(AtomicBool::new(true)))
    }
    pub fn discard(&self) {
        self.0.store(false, Ordering::Release);
    }
    pub fn current(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// One native step. An empty nonterminal packet still requires another poll.
pub struct VoicePacket {
    playback: Playback,
    pcm: Vec<f32>,
    pub done: bool,
    pub output_tokens: usize,
    pub output_limit_reached: Option<bool>,
}
impl VoicePacket {
    /// Check immediately before playback. Interrupted and superseded packets
    /// remain invalid even after a later response starts.
    pub fn samples(&self) -> Option<&[f32]> {
        self.playback.current().then_some(&self.pcm)
    }
}

/// One owner and one persistent native session. Each call performs bounded
/// work. Poll only when the player has room for another audio packet.
pub struct VoiceSession<'a> {
    session: RealtimeSession<'a>,
    response: Vec<u32>,
    limit: NonZeroU32,
    format: VoiceFormat,
    phase: Phase,
    playback: Playback,
}

impl<'a> VoiceSession<'a> {
    pub fn open(
        engine: &'a mut Engine,
        options: VoiceOptions,
        control: GenerationControl,
    ) -> Result<Self> {
        let contract = realtime_contract(engine.metadata())
            .map_err(anyhow::Error::msg)?
            .context("select a model with a native realtime profile for voice conversation")?;
        ensure!(
            contract.supports(RealtimeMode::Realtime) && contract.output("audio").is_some(),
            "profile {:?} needs explicit realtime turns and audio output for voice conversation",
            contract.profile()
        );
        let spec = contract.spec();
        let format = VoiceFormat {
            input_hz: spec.input_sample_rate_hz,
            output_hz: spec
                .output_sample_rate_hz
                .context("declare output_sample_rate_hz for playback")?,
            max_input_samples: spec.input_frame_samples,
        };
        let prompts = RealtimePrompts::new(spec, options.rendering, options.max_prompt_tokens);
        let tokenizer = engine
            .workflow_runtime()
            .package_tokenizer()
            .context("voice conversation needs the workflow package tokenizer to render prompts")?;
        let render = |operation| {
            let session = json!({"type":"realtime","instructions":"","output_modalities":["audio"],
                "max_output_tokens":options.max_output_tokens.get(),"tools":[], "tool_choice":"none",
                "audio":{"input":{"format":{"type":"audio/pcm","rate":format.input_hz},"turn_detection":null},
                    "output":{"format":{"type":"audio/pcm","rate":format.output_hz},"voice":null,"language":null}}});
            let kwargs = [
                ("session".into(), session),
                ("mode".into(), json!(RealtimeMode::Realtime)),
                ("text".into(), json!("")),
                ("call_id".into(), json!(null)),
                ("instructions".into(), json!("")),
                ("voice".into(), json!(null)),
                ("language".into(), json!(null)),
                ("transcription_language".into(), json!(null)),
                ("transcription_prompt".into(), json!(null)),
            ]
            .into_iter()
            .collect();
            prompts.prepare(tokenizer, &contract, operation, kwargs, "[]")
        };
        let start = render(PromptOperation::SessionStart)?;
        let response = render(PromptOperation::ResponseStart)?.tokens;
        let (session, initial) = engine.open_realtime_session(
            RealtimeMode::Realtime,
            &start.tokens,
            TextResources::default(),
            control,
        )?;
        ensure!(
            initial.audio.is_empty(),
            "voice profile emitted audio at session start, select a commit-driven profile"
        );
        Ok(Self {
            session,
            response,
            limit: options.max_output_tokens,
            format,
            phase: Phase::Ready,
            playback: Playback::new(),
        })
    }

    pub fn format(&self) -> VoiceFormat {
        self.format
    }

    /// Obtain after the first accepted audio packet and before committing.
    pub fn playback(&self) -> Playback {
        self.playback.clone()
    }

    pub fn push(&mut self, samples: &[f32], control: GenerationControl) -> Result<()> {
        self.live()?;
        ensure!(
            matches!(self.phase, Phase::Ready | Phase::Listening),
            "interrupt or finish playback before submitting another voice turn"
        );
        ensure!(
            !samples.is_empty()
                && samples.len() <= self.format.max_input_samples
                && samples.iter().all(|x| (-1.0..=1.0).contains(x)),
            "supply 1..={} mono samples in [-1,1] at {} Hz",
            self.format.max_input_samples,
            self.format.input_hz
        );
        if self.phase == Phase::Ready {
            self.playback.discard();
            self.playback = Playback::new();
        }
        self.phase = Phase::Failed;
        let out = self.session.step(
            RealtimeInput::Audio(samples),
            RealtimeTokenBudget::Unlimited,
            control,
        )?;
        ensure!(
            out.audio.is_empty(),
            "voice profile emitted audio during capture, use the duplex driver for simultaneous input and output"
        );
        self.phase = Phase::Listening;
        Ok(())
    }

    pub fn commit(&mut self, control: GenerationControl) -> Result<()> {
        self.live()?;
        ensure!(
            self.phase == Phase::Listening,
            "push microphone PCM before committing a voice turn"
        );
        self.phase = Phase::Failed;
        let out = self.session.step(
            RealtimeInput::Commit,
            RealtimeTokenBudget::Unlimited,
            control,
        )?;
        ensure!(
            out.audio.is_empty(),
            "voice profile emitted speech at commit, select an explicit generation profile"
        );
        self.phase = Phase::Committed;
        Ok(())
    }

    /// The first poll starts the response. Each subsequent poll advances it
    /// one quantum with a fresh transaction and the remaining token budget.
    pub fn poll(&mut self, control: GenerationControl) -> Result<VoicePacket> {
        self.live()?;
        let (input, remaining) = match self.phase {
            Phase::Committed => (
                RealtimeInput::Generate(&self.response),
                u64::from(self.limit.get()),
            ),
            Phase::Responding(n) => (RealtimeInput::Poll, n),
            _ => {
                anyhow::bail!("commit a voice turn before polling, stop after its terminal packet")
            }
        };
        self.phase = Phase::Failed;
        self.session
            .step(input, RealtimeTokenBudget::Remaining(remaining), control)
            .and_then(|out| self.packet(out, remaining))
            .inspect_err(|_| self.playback.discard())
    }

    fn packet(&mut self, out: RealtimeOutput, remaining: u64) -> Result<VoicePacket> {
        ensure!(
            out.done || !out.needs_input,
            "voice response requested more input before completion, select an explicit-turn profile"
        );
        let left = remaining
            .checked_sub(u64::try_from(out.output_tokens)?)
            .context("voice profile exceeded its declared token budget")?;
        let exhausted = !out.done && left == 0;
        if exhausted {
            self.cancel_native()?;
        }
        self.phase = if out.done || exhausted {
            Phase::Ready
        } else {
            Phase::Responding(left)
        };
        Ok(VoicePacket {
            playback: self.playback.clone(),
            pcm: out.audio,
            done: out.done || exhausted,
            output_tokens: out.output_tokens,
            output_limit_reached: if exhausted {
                Some(true)
            } else {
                out.output_limit_reached
            },
        })
    }

    /// Cancel capture or generation between native quanta, preserving committed
    /// conversation state. A completed turn can still have queued playback.
    pub fn interrupt(&mut self) -> Result<()> {
        self.playback.discard();
        self.healthy()?;
        if self.phase != Phase::Ready {
            self.phase = Phase::Failed;
            self.cancel_native()?;
            self.phase = Phase::Ready;
        }
        Ok(())
    }

    fn cancel_native(&mut self) -> Result<()> {
        let out = self.session.step(
            RealtimeInput::Cancel,
            RealtimeTokenBudget::Unlimited,
            GenerationControl::default(),
        )?;
        ensure!(
            out.done,
            "native voice cancellation did not finish, reopen the voice session"
        );
        Ok(())
    }

    fn live(&self) -> Result<()> {
        self.healthy()?;
        ensure!(
            self.phase == Phase::Ready || self.playback.current(),
            "playback was discarded, interrupt the voice turn before continuing"
        );
        Ok(())
    }

    fn healthy(&self) -> Result<()> {
        ensure!(
            self.phase != Phase::Failed,
            "a native voice step failed, reopen the session before submitting more audio"
        );
        Ok(())
    }
}
impl Drop for VoiceSession<'_> {
    fn drop(&mut self) {
        self.playback.discard();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    fn options(limit: u32) -> VoiceOptions {
        VoiceOptions {
            rendering: TemplateLimits {
                max_output_bytes: 4096.try_into().unwrap(),
                max_operations: 10_000.try_into().unwrap(),
            },
            max_prompt_tokens: 32.try_into().unwrap(),
            max_output_tokens: limit.try_into().unwrap(),
        }
    }

    // The native fixture accumulates microphone samples. Emit the state only
    // on Generate, then complete on Poll so cancellation has a live tail.
    fn fixture() -> Result<(tempfile::TempDir, Engine)> {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime");
        let dir = tempfile::tempdir()?;
        fs::copy(
            source.join("tokenizer.json"),
            dir.path().join("tokenizer.json"),
        )?;
        let metadata = fs::read_to_string(source.join("inference_metadata.yaml"))?.replace(
            r#"operation == "response_start""#,
            r#"operation == "response_start" and session.output_modalities == ["audio"]"#,
        );
        fs::write(dir.path().join("inference_metadata.yaml"), metadata)?;
        let graph = fs::read_to_string(source.join("model.onnx.textproto"))?
            .replace(r#"node { input: "audio" input: "previous" output: "audio_out" op_type: "Add" }"#,"")
            .replace(r#"node { input: "responding" input: "cancelling" output: "done" op_type: "Or" }"#,
            r#"node { input: "generating" output: "speaking" op_type: "Cast" attribute { name: "to" type: INT i: 7 } }
node { input: "speaking" input: "axis" output: "stop" op_type: "Unsqueeze" }
node { input: "previous" input: "axis" input: "stop" input: "axis" output: "audio_out" op_type: "Slice" }
node { input: "operation" input: "generate" output: "done" op_type: "Greater" }"#)
            .replace(r#"output { name: "audio_out" type { tensor_type { elem_type: 1 shape { dim { dim_param: "samples" }"#,
            r#"output { name: "audio_out" type { tensor_type { elem_type: 1 shape { dim { dim_param: "speech" }"#);
        fs::write(dir.path().join("model.onnx.textproto"), graph)?;
        let engine = Engine::from_dir(dir.path(), crate::fixture_engine_config())?;
        Ok((dir, engine))
    }

    #[test]
    fn committed_turns_interrupt_and_recover_on_one_owner() -> Result<()> {
        let (_dir, mut engine) = fixture()?;
        let mut voice = VoiceSession::open(&mut engine, options(4), GenerationControl::default())?;
        assert_eq!(
            voice.format(),
            VoiceFormat {
                input_hz: 16000,
                output_hz: 24000,
                max_input_samples: 320
            }
        );
        assert!(voice.commit(Default::default()).is_err());
        assert!(voice.poll(Default::default()).is_err());
        for invalid in [&[][..], &[f32::NAN], &[1.01], &[0.; 321]] {
            assert!(voice.push(invalid, Default::default()).is_err());
        }
        voice.push(&[0.25], Default::default())?;
        voice.push(&[0.125], Default::default())?;
        let handle = voice.playback();
        voice.commit(Default::default())?;
        assert!(voice.commit(Default::default()).is_err());
        assert!(voice.push(&[0.25], Default::default()).is_err());
        let first = voice.poll(Default::default())?;
        assert_eq!(first.samples(), Some(&[0.375][..]));
        assert_eq!(first.output_tokens, 2);
        assert!(!first.done);
        assert!(voice.push(&[0.25], Default::default()).is_err());
        std::thread::spawn(move || handle.discard()).join().unwrap();
        assert!(first.samples().is_none());
        assert!(voice.poll(Default::default()).is_err());
        voice.interrupt()?;
        voice.interrupt()?;
        assert!(voice.poll(Default::default()).is_err());
        voice.push(&[0.25], Default::default())?;
        voice.commit(Default::default())?;
        let second = voice.poll(Default::default())?;
        assert_eq!(second.samples(), Some(&[0.625][..]));
        assert!(voice.poll(Default::default())?.done);
        assert!(first.samples().is_none());
        voice.push(&[0.1], Default::default())?;
        assert!(second.samples().is_none());
        voice.playback().discard();
        assert!(voice.push(&[0.1], Default::default()).is_err());
        assert!(voice.commit(Default::default()).is_err());
        voice.interrupt()?;
        assert!(voice.commit(Default::default()).is_err());
        Ok(())
    }

    #[test]
    fn finite_budget_finishes_without_leaking_playback() -> Result<()> {
        let (_dir, mut engine) = fixture()?;
        let mut voice = VoiceSession::open(&mut engine, options(1), GenerationControl::default())?;
        voice.push(&[0.25], Default::default())?;
        voice.commit(Default::default())?;
        let packet = voice.poll(Default::default())?;
        assert!(packet.done);
        assert_eq!(packet.output_tokens, 1);
        assert_eq!(packet.output_limit_reached, Some(true));
        assert_eq!(packet.samples(), Some(&[0.25][..]));
        assert!(voice.poll(Default::default()).is_err());
        drop(voice);
        assert!(packet.samples().is_none());
        Ok(())
    }
}
