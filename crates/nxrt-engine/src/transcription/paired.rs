//! Clip-conditioned speech inference. Audio snapshots can serve multiple
//! independent prompts. A text cursor cannot swap its mask or acoustic memory.
pub(crate) mod program;
mod stream;
pub use stream::{SpeechControl, SpeechRequest};
mod pump;
mod source;
mod timing;
pub use pump::{PcmPacket, SpeechEndpoints, SpeechOutcome, SpeechStatus};
mod window;
use crate::managed::{ManagedEntrypoint, ManagedLoadOptions, ManagedWorkflow, ProgramState};
use anyhow::{Context, Result, ensure};
pub use nxrt_metadata::transcription::paired::ID;
use nxrt_metadata::transcription::paired::{self, Alignment, Epoch, Profile};
use nxrt_model_io::{DataType, Tokenizer, Value};
use nxrt_session::Tensor;
use std::path::Path;
use std::sync::Arc;
pub use timing::TimedUnit;
pub use window::{CaptionWindow, SampleUnit, SpeechOptions, SpeechStream};

enum Programs {
    Managed(Box<Managed>),
    Native(Box<program::Native>),
}
struct Managed {
    encoder: ManagedWorkflow,
    decoder: ManagedWorkflow,
    feature_dtype: DataType,
}
enum Source {
    Managed {
        state: Box<ProgramState>,
        conditioning: Value,
    },
    Native {
        owner: Arc<()>,
        hidden: Arc<Tensor>,
        epoch: Option<crate::pipeline::program::BranchState>,
    },
}
enum History {
    Managed {
        state: Box<ProgramState>,
        feedback: crate::pipeline::PipelineTensors,
    },
    Native(
        nxrt_metadata::program::Names<Arc<Tensor>>,
        Option<crate::pipeline::program::BranchState>,
    ),
}

/// Reusable executors for one loaded package.
pub struct SpeechModel {
    programs: Programs,
    profile: Profile,
    frontend: nxrt_preprocess::audio::SpeechFrontend,
    tokenizer: Tokenizer,
    alignment: Tokenizer,
    eos: u32,
    classes: usize,
}
/// One immutable clip. Dropping it releases its acoustic state and timing evidence.
pub struct EncodedAudio {
    source: Source,
    ctc: Value,
    boundaries: Value,
    frames: usize,
}
/// A fresh text history for one prompt. Drop to cancel without touching the clip.
pub struct SpeechCursor<'a> {
    audio: &'a EncodedAudio,
    no_space: Option<bool>,
    history: History,
    position: usize,
    input: Vec<i64>,
    tokens: Vec<u32>,
    stop: Option<Stop>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    End,
    NoSpeech,
    Length,
    /// The workflow committed, but its output violated the decoder ABI.
    /// Restart from the immutable audio snapshot.
    InvalidOutput,
}
impl SpeechCursor<'_> {
    pub fn stop(&self) -> Option<Stop> {
        self.stop
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}
pub(crate) struct SpeechContract {
    pub(crate) profile: Profile,
    classes: usize,
    eos: u32,
}

impl SpeechContract {
    pub(crate) fn read(metadata: &nxrt_metadata::InferenceMetadata) -> Result<Self> {
        let ext = metadata
            .extensions
            .get(paired::ID)
            .context("missing paired speech contract")?;
        ensure!(
            ext.version == paired::VERSION,
            "unsupported paired speech version {:?}, select version {}",
            ext.version,
            paired::VERSION
        );
        let p: Profile = serde_json::from_value(serde_json::to_value(&ext.config)?)?;
        let facts = metadata
            .package
            .as_ref()
            .and_then(|p| p.tokenizer.as_ref())
            .context("missing speech tokenizer facts")?;
        let classes = facts
            .vocab_size
            .context("missing decoder vocabulary size")?;
        let [eos] = facts
            .special_tokens
            .as_ref()
            .context("missing speech controls")?
            .eos_token_id
            .as_slice()
        else {
            anyhow::bail!("expected one end token")
        };
        let eos = *eos;
        p.validate(classes, eos).map_err(anyhow::Error::msg)?;
        let pipeline = metadata
            .pipeline
            .as_ref()
            .context("paired speech requires pipeline.workflow and a decoder program")?;
        let decoder = pipeline
            .selected_workflow(Some(&p.decode_program))
            .map_err(anyhow::Error::msg)?
            .resolved_program();
        p.validate_programs(&pipeline.workflow, &decoder, classes)
            .map_err(anyhow::Error::msg)?;
        Ok(Self {
            profile: p,
            classes,
            eos,
        })
    }

    pub(crate) fn bind(
        self,
        source: nxrt_model_io::InspectedPackage,
        options: ManagedLoadOptions,
    ) -> Result<SpeechModel> {
        let Self {
            profile: p,
            classes,
            eos,
        } = self;
        let capacity = options.capacity.get();
        ensure!(
            capacity >= p.required_capacity(),
            "speech owner capacity must cover at least {} rows",
            p.required_capacity()
        );
        let [mut encoder, decoder]: [_; 2] = ManagedWorkflow::bind_inspected_group(
            source,
            &[
                ManagedEntrypoint::new(None),
                ManagedEntrypoint::new(Some(&p.decode_program)),
            ],
            options,
        )?
        .try_into()
        .ok()
        .context("expected two speech workflows")?;
        encoder.stream_phase_activations();
        let assets = encoder.assets();
        let features = assets
            .directory
            .spec
            .workflow
            .inputs
            .get("input_features")
            .context("missing validated speech feature input")?;
        let feature_dtype =
            nxrt_model_io::dtype::workflow_value_dtype("input_features", &features.contract.dtype)?;
        let tokenizer = assets
            .shared_tokenizer
            .clone()
            .context("speech needs a packaged text tokenizer")?;
        ensure!(
            tokenizer.contiguous_token_id_prefix_len() >= classes,
            "text tokenizer cannot decode the declared vocabulary"
        );
        let a = &p.alignment;

        let alignment = assets
            .tokenizers
            .get(&a.component)
            .cloned()
            .context("missing component alignment tokenizer in package")?;
        ensure!(
            alignment.token_id("▁") == Some(a.blank),
            "alignment blank does not match tokenizer"
        );
        Ok(SpeechModel {
            programs: Programs::Managed(Box::new(Managed {
                feature_dtype,
                encoder,
                decoder,
            })),
            frontend: nxrt_preprocess::audio::SpeechFrontend::new(&p.frontend)?,
            profile: p,
            tokenizer,
            alignment,
            eos,
            classes,
        })
    }
}

impl SpeechModel {
    /// Validate both program contracts before admitting graph or tokenizer assets.
    pub fn open(root: &Path, options: ManagedLoadOptions) -> Result<Self> {
        let source = nxrt_model_io::InspectedPackage::open(root, &options.limits)
            .with_context(|| format!("inspect speech package '{}'", root.display()))?;
        SpeechContract::read(source.metadata())?.bind(source, options)
    }

    pub fn profile(&self) -> &Profile {
        &self.profile
    }
    pub fn languages(&self) -> impl Iterator<Item = &str> {
        self.profile.languages.keys().map(String::as_str)
    }
    pub fn modes(&self) -> impl Iterator<Item = &str> {
        self.profile.modes.keys().map(String::as_str)
    }
    /// Input is already normalized, time-major, with no padding.
    pub fn encode_features(&mut self, mel: &[f32]) -> Result<EncodedAudio> {
        let f = &self.profile.frontend;
        let frames = mel.len() / f.feature_size;
        ensure!(
            (2..=f.frame_limit()).contains(&frames)
                && mel.len() == frames * f.feature_size
                && mel.iter().all(|x| x.is_finite()),
            "invalid log-Mel clip"
        );
        let managed = match &mut self.programs {
            Programs::Native(native) => return native.encode(&self.profile, mel, frames),
            Programs::Managed(managed) => managed,
        };
        let mut state = managed.encoder.start_program()?;
        let n = frames as i64;
        let conditioning = match &self.profile.epoch {
            Epoch::Slots { mask, .. } => mask.as_str(),
            Epoch::Tensors { .. } => "last_hidden_state",
        };
        let features =
            Value::from_f32_slice_as(mel, &[1, n, f.feature_size as i64], managed.feature_dtype)?;
        let mut inputs =
            crate::pipeline::PipelineTensors::from([("input_features".into(), features)]);
        if matches!(self.profile.epoch, Epoch::Slots { .. }) {
            inputs.insert(
                "attention_mask".into(),
                Value::from_raw_bytes(vec![1; frames], &[1, n], DataType::Bool)?,
            );
        }
        let mut out = managed
            .encoder
            .run_program(&mut state, inputs)?
            .into_tensors();
        let mut take = |k: &str| {
            out.remove(k)
                .with_context(|| format!("missing speech output {k}"))
        };
        let conditioning = take(conditioning)?;
        let ctc = take("word_timestamp_logits")?;
        let boundaries = take("word_boundary_logits")?;
        let steps = frames.div_ceil(self.profile.subsampling_factor) as i64;
        ensure!(
            match self.profile.epoch {
                Epoch::Slots { .. } => conditioning.shape() == [1, steps],
                Epoch::Tensors { .. } => matches!(conditioning.shape(), [1,t,_] if *t == steps),
            } && ctc.shape() == [1, steps, self.profile.alignment.classes as i64]
                && boundaries.shape() == [1, n, 2],
            "unexpected speech outputs {:?} {:?} {:?}",
            conditioning.shape(),
            ctc.shape(),
            boundaries.shape()
        );
        Ok(EncodedAudio {
            source: Source::Managed {
                state: Box::new(state),
                conditioning,
            },
            ctc,
            boundaries,
            frames,
        })
    }
    /// Greedy decoding to the package limit. Keep the cursor for optional timing.
    pub fn transcribe<'a>(
        &mut self,
        audio: &'a EncodedAudio,
        language: Option<&str>,
        mode: Option<&str>,
    ) -> Result<SpeechCursor<'a>> {
        self.transcribe_with_control(audio, language, mode, None, || Ok(()))
    }
    /// A caller limit pauses at a committed prefix. The cursor remains usable.
    pub fn transcribe_with_control<'a>(
        &mut self,
        audio: &'a EncodedAudio,
        language: Option<&str>,
        mode: Option<&str>,
        maximum: Option<std::num::NonZeroUsize>,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<SpeechCursor<'a>> {
        let mut cursor = self.start(audio, language, mode)?;
        while maximum.is_none_or(|n| cursor.tokens().len() < n.get()) {
            check()?;
            if self.step(&mut cursor)?.is_none() {
                break;
            }
        }
        Ok(cursor)
    }
    pub fn start<'a>(
        &self,
        audio: &'a EncodedAudio,
        language: Option<&str>,
        mode: Option<&str>,
    ) -> Result<SpeechCursor<'a>> {
        let p = &self.profile;
        let lang = match language {
            Some(l) => *p.languages.get(l).context("unknown speech language")?,
            None => p.auto_language,
        };
        let mode = *p
            .modes
            .get(mode.unwrap_or(&p.default_mode))
            .context("unknown transcript mode")?;
        let input = p
            .prompt_prefix
            .iter()
            .copied()
            .chain([mode, lang])
            .map(i64::from)
            .collect();
        let history = match (&self.programs, &audio.source) {
            (Programs::Native(native), Source::Native { owner, epoch, .. }) => {
                native.check(owner)?;
                History::Native(native.start()?, epoch.clone())
            }
            (Programs::Managed(managed), Source::Managed { state: clip, .. }) => {
                managed.encoder.check_program(clip)?;
                let mut feedback = crate::pipeline::PipelineTensors::new();
                let state = match &p.epoch {
                    Epoch::Slots {
                        immutable_group, ..
                    } => managed
                        .decoder
                        .start_program_with_readers(clip, immutable_group)?,
                    Epoch::Tensors { feedback: ports } => {
                        let spec = &managed.decoder.assets().directory.spec.workflow;
                        for key in ports.keys() {
                            let input = spec
                                .inputs
                                .get(key)
                                .context("missing validated speech carry")?;
                            let shape = input
                                .contract
                                .shape
                                .iter()
                                .map(|d| match d {
                                    nxrt_metadata::TensorDimension::Fixed(n) => *n,
                                    _ => 0,
                                })
                                .collect::<Vec<_>>();
                            feedback.insert(
                                key.clone(),
                                Value::from_raw_bytes(
                                    vec![],
                                    &shape,
                                    nxrt_model_io::dtype::workflow_value_dtype(
                                        key,
                                        &input.contract.dtype,
                                    )?,
                                )?,
                            );
                        }
                        managed.decoder.start_program()?
                    }
                };

                History::Managed {
                    state: Box::new(state),
                    feedback,
                }
            }
            _ => anyhow::bail!("use audio from this speech model"),
        };
        Ok(SpeechCursor {
            audio,
            no_space: language.map(|s| matches!(s, "zh" | "ja")),
            history,
            input,
            position: 0,
            tokens: vec![],
            stop: None,
        })
    }
    fn check_cursor(&self, c: &SpeechCursor<'_>) -> Result<()> {
        match (&self.programs, &c.audio.source, &c.history) {
            (Programs::Native(native), Source::Native { owner, .. }, History::Native(..)) => {
                native.check(owner)
            }
            (
                Programs::Managed(managed),
                Source::Managed { .. },
                History::Managed { state, .. },
            ) => managed.decoder.check_program(state),
            _ => anyhow::bail!("use a cursor from this speech model"),
        }
    }
    /// A failed workflow turn can be retried. If output inspection fails after
    /// a commit, seal this cursor so the same input can never be appended twice.
    pub fn step(&mut self, c: &mut SpeechCursor<'_>) -> Result<Option<u32>> {
        self.check_cursor(c)?;
        ensure!(
            c.stop != Some(Stop::InvalidOutput),
            "invalid decoder output, restart from the encoded clip"
        );
        if c.stop.is_some() {
            return Ok(None);
        }
        let end = c.position + c.input.len();
        let shape = [1, c.input.len() as i64];
        let logits = match (&mut self.programs, &c.audio.source, &mut c.history) {
            (
                Programs::Native(native),
                Source::Native { hidden, .. },
                History::Native(feedback, epoch),
            ) => {
                let (logits, next) =
                    native.decode(&self.profile, hidden, feedback, epoch, c.position, &c.input)?;
                *feedback = next;
                logits
            }
            (
                Programs::Managed(managed),
                Source::Managed { conditioning, .. },
                History::Managed { state, feedback },
            ) => {
                let mut inputs = crate::pipeline::PipelineTensors::from([(
                    "input_ids".into(),
                    Value::from_slice_i64(&c.input, &shape)?,
                )]);
                let borrow = |v: &Value| v.try_alias_clone().unwrap_or_else(|| v.clone_owned());
                match &self.profile.epoch {
                    Epoch::Slots { mask, .. } => {
                        let positions = (c.position as i64..end as i64).collect::<Vec<_>>();
                        inputs.insert(
                            "position_ids".into(),
                            Value::from_slice_i64(&positions, &shape)?,
                        );
                        inputs.insert(mask.clone(), borrow(conditioning)?);
                    }
                    Epoch::Tensors { .. } => {
                        inputs.insert("encoder_hidden_states".into(), borrow(conditioning)?);
                        for (key, value) in feedback.iter() {
                            inputs.insert(key.clone(), borrow(value)?);
                        }
                    }
                }
                let mut output = managed.decoder.run_program(state, inputs)?.into_tensors();

                c.stop = Some(Stop::InvalidOutput);
                for (key, value) in feedback {
                    *value = output.remove(key).with_context(|| {
                        format!("missing feedback {key}, restart from the encoded clip")
                    })?;
                }

                output.remove("logits").context("missing decoder logits")?
            }
            _ => anyhow::bail!("use a cursor from this speech model"),
        };
        c.stop = Some(Stop::InvalidOutput);
        ensure!(
            matches!(logits.shape(), [1, rows, classes] if (*rows == 1 || *rows == shape[1]) && *classes == self.classes as i64),
            "expected final-row or per-token logits for {} tokens and {} classes, got {:?}",
            shape[1],
            self.classes,
            logits.shape()
        );
        let next = logits.argmax_last_row()?;
        c.stop = None;
        c.position = end;
        if next == self.eos || next == self.profile.no_speech {
            c.stop = Some(if next == self.eos {
                Stop::End
            } else {
                Stop::NoSpeech
            });
            return Ok(None);
        }
        c.tokens.push(next);
        c.input.clear();
        c.input.push(next.into());
        if end + 1 >= self.profile.max_length {
            c.stop = Some(Stop::Length)
        }
        Ok(Some(next))
    }
    pub fn text(&self, c: &SpeechCursor<'_>) -> Result<String> {
        self.check_cursor(c)?;
        Ok(self.tokenizer.decode(&c.tokens)?)
    }
}

impl SpeechModel {
    /// Input is mono PCM, normalized to [-1,1]. Supply the actual sample rate.
    /// Resample before pre-emphasis. Do not inject training-time noise.
    pub fn encode(&mut self, pcm: &[f32], sample_rate: u32) -> Result<EncodedAudio> {
        let input = self.frontend.extract(pcm, sample_rate)?;
        self.encode_features(&input)
    }
}
