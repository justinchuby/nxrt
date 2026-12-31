//! Clip-conditioned speech inference. Audio snapshots can serve multiple
//! independent prompts. A text cursor cannot swap its mask or acoustic memory.
mod pump;
mod timing;
pub use pump::{PcmPacket, SpeechEndpoints, SpeechOutcome, SpeechStatus};
mod window;
use crate::managed::{
    ManagedEntrypoint, ManagedLoadOptions, ManagedWorkflow, ManagedWorkflowState,
};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::transcription::paired::{self, Alignment, Profile};
use nxrt_model_io::{DataType, Tokenizer, Value};
use std::path::Path;
pub use timing::TimedUnit;
pub use window::{CaptionWindow, SampleUnit, SpeechOptions, SpeechStream};
/// Reusable executors for one loaded package.
pub struct SpeechModel {
    encoder: ManagedWorkflow,
    decoder: ManagedWorkflow,
    profile: Profile,
    frontend: nxrt_preprocess::audio::SpeechFrontend,
    tokenizer: Tokenizer,
    alignment: Tokenizer,
    eos: u32,
    classes: usize,
}
/// One immutable clip. Dropping it releases its acoustic state and timing evidence.
pub struct EncodedAudio {
    state: ManagedWorkflowState,
    mask: Value,
    ctc: Value,
    boundaries: Value,
    frames: usize,
}
/// A fresh text history for one prompt. Drop to cancel without touching the clip.
pub struct SpeechCursor<'a> {
    audio: &'a EncodedAudio,
    no_space: Option<bool>,
    state: ManagedWorkflowState,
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
impl SpeechModel {
    /// Open an extracted portable workflow directory. Load both entrypoints
    /// together so their read-only acoustic slots share owner identities.
    pub fn open(root: &Path, options: ManagedLoadOptions) -> Result<Self> {
        let capacity = options.capacity.get();
        let [encoder, decoder]: [_; 2] = ManagedWorkflow::open_package_group(
            root,
            &[
                ManagedEntrypoint::new(None),
                ManagedEntrypoint::new(Some("decode")),
            ],
            options,
        )?
        .try_into()
        .ok()
        .context("expected two speech workflows")?;
        let assets = encoder.assets();
        let metadata = assets
            .directory
            .metadata
            .as_ref()
            .context("missing speech metadata")?;
        let ext = metadata
            .extensions
            .get(paired::ID)
            .context("missing paired speech contract")?;
        ensure!(
            ext.version == paired::VERSION,
            "unsupported speech contract version"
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
        p.validate_programs(
            &assets.directory.spec.workflow,
            &decoder.assets().directory.spec.workflow,
            classes,
        )
        .map_err(anyhow::Error::msg)?;
        ensure!(
            capacity >= p.required_capacity(),
            "speech owner capacity must cover at least {} rows",
            p.required_capacity()
        );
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
        Ok(Self {
            encoder,
            decoder,
            frontend: nxrt_preprocess::audio::SpeechFrontend::new(&p.frontend)?,
            profile: p,
            tokenizer,
            alignment,
            eos,
            classes,
        })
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
        let mut state = self.encoder.start(&[])?;
        let n = frames as i64;
        let mut out = self
            .encoder
            .run_tensors(
                &mut state,
                [
                    (
                        "input_features".into(),
                        Value::from_f32_slice_as(
                            mel,
                            &[1, n, f.feature_size as i64],
                            DataType::BFloat16,
                        )?,
                    ),
                    (
                        "attention_mask".into(),
                        Value::from_raw_bytes(vec![1; frames], &[1, n], DataType::Bool)?,
                    ),
                ]
                .into(),
            )?
            .into_tensors();
        let mut take = |k: &str| {
            out.remove(k)
                .with_context(|| format!("missing speech output {k}"))
        };
        let mask = take(&self.profile.epoch.mask)?;
        let ctc = take("word_timestamp_logits")?;
        let boundaries = take("word_boundary_logits")?;
        let steps = frames.div_ceil(self.profile.subsampling_factor) as i64;
        ensure!(
            mask.shape() == [1, steps]
                && ctc.shape() == [1, steps, self.profile.alignment.classes as i64]
                && boundaries.shape() == [1, n, 2],
            "unexpected speech outputs {:?} {:?} {:?}",
            mask.shape(),
            ctc.shape(),
            boundaries.shape()
        );
        Ok(EncodedAudio {
            state,
            mask,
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
        self.encoder.check(&audio.state)?;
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
        let state = self
            .decoder
            .start_with_readers(&audio.state, &p.epoch.immutable_group)?;
        Ok(SpeechCursor {
            audio,
            no_space: language.map(|s| matches!(s, "zh" | "ja")),
            state,
            input,
            position: 0,
            tokens: vec![],
            stop: None,
        })
    }
    /// A failed workflow turn can be retried. If output inspection fails after
    /// a commit, seal this cursor so the same input can never be appended twice.
    pub fn step(&mut self, c: &mut SpeechCursor<'_>) -> Result<Option<u32>> {
        self.decoder.check(&c.state)?;
        ensure!(
            c.stop != Some(Stop::InvalidOutput),
            "invalid decoder output, restart from the encoded clip"
        );
        if c.stop.is_some() {
            return Ok(None);
        }
        let end = c.position + c.input.len();
        let positions = (c.position as i64..end as i64).collect::<Vec<_>>();
        let shape = [1, c.input.len() as i64];
        let inputs = [
            ("input_ids".into(), Value::from_slice_i64(&c.input, &shape)?),
            (
                "position_ids".into(),
                Value::from_slice_i64(&positions, &shape)?,
            ),
            (self.profile.epoch.mask.clone(), c.audio.mask.clone_owned()?),
        ]
        .into();
        let output = self
            .decoder
            .run_tensors(&mut c.state, inputs)?
            .into_tensors();
        c.stop = Some(Stop::InvalidOutput);
        let logits = output.get("logits").context("missing decoder logits")?;
        ensure!(
            logits.shape() == [1, shape[1], self.classes as i64],
            "unexpected logits {:?}",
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
        self.decoder.check(&c.state)?;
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
