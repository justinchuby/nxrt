//! Independent text turns on an existing decoder. Native execution commits
//! prefixes. A transactional workflow can buffer delivery until turn commit.
//! Cancellation stops delivery and never retracts previously committed work.
use super::{
    NoInput, StreamRequest, StreamRun,
    transport::{self, Limits, Payload},
};
use crate::{
    Engine, EngineConfig, FinishReason, GenerateRequest, GenerateToken, GenerationCancelled,
    GenerationControl, ToolCallPolicy, managed::PreparedWorkflowPackage,
    pipeline::StreamingGenerationControl,
};
use anyhow::{Context, Result, ensure};
use std::{
    ops::ControlFlow,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

/// Admit a decoder directory or the default text entry of a managed package.
/// V3 tensor programs use the selected application model's generation view.
pub fn open_decoder(path: &Path, config: EngineConfig) -> Result<Engine> {
    if let Some(package) = PreparedWorkflowPackage::discover(path, None, &config)? {
        package.check_text_generation()?;
        let capacity = package.generation_capacity()?;
        package.into_engine(capacity, None)
    } else {
        Engine::from_dir(path, config)
    }
}

/// Independent turns on a pinned default program or a native decoder.
pub enum DecoderRunner {
    Program(super::StreamRunner<ProgramDecoder>),
    Engine(super::StreamRunner<Engine>),
}

impl DecoderRunner {
    pub fn open(path: &Path, config: EngineConfig) -> Result<Self> {
        let Some(inspection) = nxrt_model_io::program::Inspection::discover(
            path,
            Default::default(),
            &config.onnx_load_limits,
        )?
        else {
            let path = path.to_owned();
            return super::StreamRunner::prepare(move || open_decoder(&path, config), None)
                .map(Self::Engine);
        };
        super::StreamRunner::prepare(move || {
            let entry = inspection.declaration().document().default.clone()
                .context("declare a default logits program or explicitly select a tensor entry")?;
            let selection = super::InspectedModel::from_program(inspection, config)?
                .resolve(Some(&entry), Some(("nxrt.tensor", 1)))?;
            let views = &selection.descriptor().generation;
            let candidates = views.iter()
                .filter_map(|(name, view)| {
                    matches!(view, super::GenerationView::NeedsPreparation { rgb: None, .. }).then_some(name)
                })
                .collect::<Vec<_>>();
            let [name] = candidates.as_slice() else {
                anyhow::bail!("default program {entry:?} needs one available text-only generation interface, select a named token stream for multiple views or image input: {views:?}");
            };
            let interface = (*name).clone();
            let mut model = selection.prepare_tensors()?;
            model.generator(&interface)?;
            Ok(ProgramDecoder { model, interface })
        }, None).map(Self::Program)
    }
}

/// A default logits entry and its unique generation binding.
pub struct ProgramDecoder {
    model: super::TensorModel,
    interface: String,
}

impl ProgramDecoder {
    pub fn generate(
        &mut self,
        text: &str,
        limit: usize,
        sampler: Option<Box<dyn crate::Sampler>>,
    ) -> Result<crate::Utf8Text> {
        ensure!(limit > 0, "set max_new_tokens to a positive decoder limit");
        let budget = self.model.generation_budget()?;
        let mut generator = self.model.generator(&self.interface)?;
        let prompt = generator.encode(text)?;
        generator.generate_text(&prompt, limit, sampler, budget)
    }
}

pub struct ProgramTurn {
    pub prompt: String,
    pub chat: bool,
    pub limit: usize,
    pub output: Limits,
}

impl StreamRequest for ProgramTurn {
    type Model = ProgramDecoder;
    type Input = NoInput;
    type Output = DecoderToken;
    type Outcome = DecoderOutcome;

    fn open<'a>(
        &'a self,
        owner: &'a mut ProgramDecoder,
    ) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        use crate::engine::text_chat;
        ensure!(
            self.limit > 0,
            "set max_new_tokens to a positive decoder limit"
        );
        let budget = owner.model.generation_budget()?;
        let mut generator = owner.model.generator(&owner.interface)?;
        let ids = if self.chat {
            generator.encode_chat(
                &text_chat::history(&self.prompt)?,
                None,
                text_chat::limits(),
            )?
        } else {
            generator.encode(&self.prompt)?
        };
        let mut selector = generator.prepare(&ids, self.limit, Default::default())?;
        let mut ports = transport::open(
            self.output,
            self.output,
            DecoderOutcome::Failed(anyhow::anyhow!("decoder worker stopped, reopen the model")),
        );
        ports.sender.finish();
        Ok(StreamRun::bind(ports, move |mut worker| {
            let control = worker.control();
            let mut published = String::new();
            let result = generator.drive(&ids, self.limit, &mut selector, budget, &|| control.cancelled(),
                |event, tokenizer, visible| {
                    let snapshot = tokenizer.decode(visible)?;
                    // A byte fallback token can end part way through a Unicode scalar.
                    let stable = if event.stopped || visible.len() == self.limit { snapshot.as_str() }
                        else { snapshot.trim_end_matches(char::REPLACEMENT_CHARACTER) };
                    let delta = stable.strip_prefix(&published).context(
                        "tokenizer revised an earlier decoder fragment, use a token stream with replacement snapshots")?;
                    ensure!(delta.len() <= self.output.bytes.get(),
                        "decoder event needs {} bytes, increase output capacity from {}", delta.len(), self.output.bytes);
                    published.push_str(delta);
                    ensure!(worker.publish_interruptible(DecoderToken { id: event.token, text: delta.into() },
                        "decoder token")?.is_continue(), "decoder stream cancelled");
                    Ok(())
                });
            worker.complete(match result {
                Err(_) if control.cancelled() => DecoderOutcome::Cancelled,
                Ok(tokens) => DecoderOutcome::Finished(if tokens.stopped {
                    FinishReason::EosToken
                } else {
                    FinishReason::MaxTokens
                }),
                Err(error) => DecoderOutcome::Failed(error),
            });
        }))
    }
}

enum Authority {
    Native(StreamingGenerationControl),
    Workflow(GenerationControl),
}

/// Single-use authority. A consumer can stop delivery after the workflow
/// commits, even if cancellation can no longer abort the turn.
struct DecoderControl {
    authority: Authority,
    used: AtomicBool,
    stopped: AtomicBool,
}

#[derive(Debug, thiserror::Error)]
#[error("consumer stopped token delivery")]
struct StopDelivery;

fn cancelled(error: &anyhow::Error) -> bool {
    error.is::<GenerationCancelled>() || error.chain().any(|e| e.is::<StopDelivery>())
}

impl DecoderControl {
    fn new(engine: &Engine, control: GenerationControl) -> Result<Self> {
        let authority = if engine.has_native_decode_session() {
            Authority::Native(control.into_streaming()?)
        } else {
            Authority::Workflow(control)
        };
        Ok(Self {
            authority,
            used: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
        })
    }

    fn cancel(&self) {
        self.stopped.store(true, Ordering::Release);
        match &self.authority {
            Authority::Native(control) => {
                control.cancel();
            }
            Authority::Workflow(control) => {
                control.cancel();
            }
        }
    }

    /// Run one independent prompt. Break stops the transfer. Preserve unrelated
    /// failures even when cancellation races an execution or delivery error.
    fn deliver(
        &self,
        engine: &mut Engine,
        request: impl FnOnce(&Engine) -> Result<GenerateRequest>,
        mut sink: impl FnMut(GenerateToken) -> Result<ControlFlow<()>> + Send,
    ) -> Result<ControlFlow<(), FinishReason>> {
        ensure!(
            matches!(self.authority, Authority::Native(_)) == engine.has_native_decode_session()
                && !self.used.swap(true, Ordering::AcqRel),
            "create a fresh request for this engine before streaming"
        );
        let stopped = || self.stopped.load(Ordering::Acquire);
        if stopped() {
            return Ok(ControlFlow::Break(()));
        }
        let request = request(engine)?;
        let mut deliver = |token| {
            if stopped() || sink(token)?.is_break() {
                self.cancel();
                return Err(StopDelivery.into());
            }
            Ok(())
        };
        let result = match &self.authority {
            Authority::Native(control) => engine
                .generate_committed_stream_with_tool_policy_callbacks(
                    None,
                    request,
                    ToolCallPolicy::Disabled,
                    control.clone(),
                    None,
                    Some(&mut deliver),
                ),
            Authority::Workflow(control) => engine.generate_with_control_callbacks(
                request,
                control.clone(),
                None,
                Some(&mut deliver),
            ),
        };
        match result {
            Ok(_) if stopped() => Ok(ControlFlow::Break(())),
            Ok(output) => Ok(ControlFlow::Continue(output.finish_reason)),
            Err(error) if cancelled(&error) => Ok(ControlFlow::Break(())),
            Err(error) => Err(error),
        }
    }
}

/// Compact incremental text. Each lease counts against the output budget.
#[derive(Debug, PartialEq, Eq)]
pub struct DecoderToken {
    pub id: u32,
    pub text: Box<str>,
}
impl Payload for DecoderToken {
    fn retained_bytes(&self) -> usize {
        self.text.len()
    }
}

#[derive(Debug)]
pub enum DecoderOutcome {
    Finished(FinishReason),
    Cancelled,
    Failed(anyhow::Error),
}

/// Bounded delivery for an independent decoder turn. For chat, render the
/// package prompt with Engine::text_chat_prompt on the same owner first.
pub struct DecoderStream {
    pub request: GenerateRequest,
    pub output: Limits,
}

impl StreamRequest for DecoderStream {
    type Model = Engine;
    type Input = NoInput;
    type Output = DecoderToken;
    type Outcome = DecoderOutcome;

    fn open<'a>(&'a self, engine: &'a mut Engine) -> Result<(StreamRun<Self>, impl FnOnce() + 'a)> {
        ensure!(
            self.request.options.max_new_tokens > 0,
            "set max_new_tokens to a positive decoder limit"
        );
        let mut ports = transport::open(
            self.output,
            self.output,
            DecoderOutcome::Failed(anyhow::anyhow!("decoder worker stopped, reopen the model")),
        );
        ports.sender.finish();
        let control = ports.control.clone();
        let authority = DecoderControl::new(
            engine,
            GenerationControl::from_cancellation_probe(move || control.cancelled()),
        )?;
        Ok(StreamRun::bind(ports, move |mut worker| {
            let result = authority.deliver(
                engine,
                |_| Ok(self.request.clone()),
                |token| {
                    let text = token.text.as_str();
                    ensure!(
                        text.len() <= self.output.bytes.get(),
                        "decoder event needs {} bytes, increase output capacity from {}",
                        text.len(),
                        self.output.bytes
                    );
                    worker.publish_interruptible(
                        DecoderToken {
                            id: token.token_id,
                            text: text.into(),
                        },
                        "decoder token",
                    )
                },
            );
            worker.complete(match result {
                Ok(ControlFlow::Continue(reason)) => DecoderOutcome::Finished(reason),
                Ok(ControlFlow::Break(())) => DecoderOutcome::Cancelled,
                Err(error) => DecoderOutcome::Failed(error),
            });
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::{StreamRunner, transport::Delivery};
    use std::{
        num::NonZeroUsize,
        time::{Duration, Instant},
    };

    fn next(run: &mut StreamRun<DecoderStream>) -> Delivery<DecoderToken, DecoderOutcome> {
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                value => return value,
            }
        }
    }

    #[test]
    fn cancel_at_prefill_and_decode_boundaries_then_retry() -> Result<()> {
        use crate::GenerationBoundary;
        use std::sync::{Arc, Mutex, atomic::AtomicUsize, mpsc};

        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = open_decoder(&path, EngineConfig::default())?;
        assert!(engine.has_native_decode_session());
        let turn = || {
            let mut request = GenerateRequest::new("a");
            request.options.max_new_tokens = 3;
            request
        };
        let expected = engine.generate(turn())?.token_ids.to_vec();
        assert_eq!(expected.len(), 3);
        for stop in [1, 2] {
            let (reached, boundary) = mpsc::channel();
            let (resume, stopped) = mpsc::channel();
            let stopped = Mutex::new(stopped);
            let forwards = Arc::new(AtomicUsize::new(0));
            let observed = forwards.clone();
            let control = GenerationControl::new().with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::AfterDecoderForward
                    && observed.fetch_add(1, Ordering::SeqCst) + 1 == stop
                {
                    reached.send(())?;
                    stopped
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(10))?;
                }
                Ok(())
            });
            let request = DecoderControl::new(&engine, control)?;
            let mut ids = Vec::new();
            std::thread::scope(|scope| -> Result<()> {
                let cancel = &request;
                scope.spawn(move || {
                    boundary.recv_timeout(Duration::from_secs(10)).unwrap();
                    cancel.cancel();
                    resume.send(()).unwrap();
                });
                let outcome = request.deliver(
                    &mut engine,
                    |_| Ok(turn()),
                    |token| {
                        ids.push(token.token_id);
                        Ok(ControlFlow::Continue(()))
                    },
                )?;
                assert!(outcome.is_break());
                Ok(())
            })?;
            assert_eq!(forwards.load(Ordering::SeqCst), stop);
            assert_eq!(ids, expected[..stop - 1]);
            assert_eq!(
                engine.generate(turn())?.token_ids.as_ref(),
                expected.as_slice()
            );
        }
        Ok(())
    }

    #[test]
    fn cancel_full_decoder_then_compare_retry_to_direct_call() -> Result<()> {
        let mut runner = StreamRunner::prepare(
            || {
                let path =
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
                open_decoder(&path, EngineConfig::default())
            },
            None,
        )?;
        let turn = || {
            let mut request = GenerateRequest::new("a");
            request.options.max_new_tokens = 3;
            DecoderStream {
                request,
                output: Limits {
                    items: NonZeroUsize::MIN,
                    bytes: NonZeroUsize::new(256).unwrap(),
                },
            }
        };
        let (ids, text, reason) = runner.call(move |engine| {
            let result = engine.generate(turn().request)?;
            Ok((
                result.token_ids.to_vec(),
                result.text.as_str().to_owned(),
                result.finish_reason,
            ))
        })?;
        assert_eq!(ids.len(), 3);
        let mut full = runner.start(turn())?;
        let Delivery::Publication(first) = next(&mut full) else {
            panic!("missing first token")
        };
        assert_eq!(first.id, ids[0]);
        let deadline = Instant::now() + Duration::from_secs(5);
        while full.control.metrics().output.blocked_attempts == 0 {
            assert!(Instant::now() < deadline && full.control.outcome().is_none());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(runner.start(turn()).is_err());
        full.control.cancel();
        assert!(
            matches!(next(&mut full), Delivery::Terminal(outcome) if matches!(&*outcome, DecoderOutcome::Cancelled))
        );
        assert_eq!(full.control.metrics().output.peak_items, 1);
        drop(first);
        let mut retry = runner.start(turn())?;
        let mut actual = String::new();
        for id in ids {
            let Delivery::Publication(token) = next(&mut retry) else {
                panic!("missing retry token")
            };
            assert_eq!(token.id, id);
            actual.push_str(&token.text);
        }
        assert_eq!(actual, text);
        assert!(
            matches!(next(&mut retry), Delivery::Terminal(outcome) if matches!(&*outcome, DecoderOutcome::Finished(r) if *r == reason))
        );
        assert!(matches!(next(&mut retry), Delivery::End));
        Ok(())
    }

    #[test]
    fn delivery_stop_survives_a_workflow_error_boundary() {
        #[derive(Debug)]
        struct DeliveryError(anyhow::Error);
        impl std::fmt::Display for DeliveryError {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("delivery failed after commit")
            }
        }
        impl std::error::Error for DeliveryError {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(self.0.as_ref())
            }
        }
        let wrap =
            |cause: anyhow::Error| anyhow::Error::new(DeliveryError(cause.context("token 0")));
        assert!(cancelled(&wrap(StopDelivery.into())));
        assert!(!cancelled(&wrap(anyhow::anyhow!(
            "consumer stopped token delivery"
        ))));
    }
}
