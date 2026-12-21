use super::{
    BuildOptions, BuiltQwen2aAudio, ResolvedAudio, bad, build_resolved_qwen2a, opt_size,
    resolve_audio, size,
};
use crate::{Result, gguf::CompanionModelConfig};
use nxrt_loader::GgufIndex;
use nxrt_metadata::{AudioOutputBinding, AudioPreprocessingProgram, AudioTransform};
use serde::Deserialize;
use std::num::NonZeroUsize;

#[derive(Deserialize)]
struct Preprocessor {
    feature_extractor_type: String,
    #[serde(alias = "sample_rate")]
    sampling_rate: u32,
    #[serde(alias = "num_mel_bins")]
    feature_size: usize,
    n_fft: usize,
    hop_length: usize,
    chunk_length: usize,
    n_samples: usize,
    nb_max_frames: usize,
    padding_side: String,
    padding_value: f32,
    dither: f32,
    return_attention_mask: bool,
}

#[derive(Deserialize)]
struct ThinkerSource {
    thinker_config: Thinker,
}

#[derive(Deserialize)]
struct Thinker {
    audio_config: Encoder,
}

#[derive(Deserialize)]
struct Encoder {
    num_mel_bins: usize,
    d_model: usize,
    encoder_layers: usize,
    encoder_attention_heads: usize,
    max_source_positions: usize,
    n_window: usize,
    output_dim: usize,
}

/// One source-checked CPU Qwen2A preprocessing and fixed projector recipe.
/// This does not select a companion role, admit a decoder, or interpret chat
/// tokens. The caller retains the original keyed projector source.
pub struct Qwen2aWindowRecipe {
    frontend: Preprocessor,
    projector: ResolvedAudio,
    options: BuildOptions,
    max_valid_frames: usize,
    output_width: usize,
}

/// Mask-checked compact mel input. Only its originating recipe can build the
/// graph for this input; the caller cannot supply a second frame count.
pub struct Qwen2aWindowInput<'recipe> {
    recipe: &'recipe Qwen2aWindowRecipe,
    shape: [usize; 3],
    values: Vec<f32>,
}

impl Qwen2aWindowRecipe {
    /// Opener, placeholder, and closer from the explicitly admitted thinker.
    /// The caller checks these roles against the actual decoder tokenizer.
    pub fn audio_token_ids(thinker: &CompanionModelConfig) -> Result<[u32; 3]> {
        let config = thinker
            .object()
            .get("thinker_config")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| bad(thinker.origin(), "Qwen2A thinker_config is required"))?;
        let token = |field: &str| {
            config
                .get(field)
                .and_then(serde_json::Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| {
                    bad(
                        thinker.origin(),
                        &format!("thinker_config.{field} requires an original tokenizer ID"),
                    )
                })
        };
        Ok([
            token("audio_start_token_id")?,
            token("audio_token_index")?,
            token("audio_end_token_id")?,
        ])
    }

    pub fn output_width(&self) -> usize {
        self.output_width
    }

    /// Validate explicitly admitted source configs against the actual Qwen2A
    /// projector metadata and weights' declared dimensions. The element
    /// ceiling applies to each padded analysis tensor, not total Host usage.
    pub fn resolve(
        index: &GgufIndex<'_>,
        processor: &CompanionModelConfig,
        thinker: &CompanionModelConfig,
        options: BuildOptions,
        max_analysis_elements: NonZeroUsize,
    ) -> Result<Self> {
        fn typed<T: serde::de::DeserializeOwned>(source: &CompanionModelConfig) -> Result<T> {
            serde_json::from_value(serde_json::Value::Object(source.object().clone()))
                .map_err(|error| bad(source.origin(), &format!("invalid Qwen2A config: {error}")))
        }
        let frontend: Preprocessor = typed(processor)?;
        let ThinkerSource {
            thinker_config: Thinker {
                audio_config: encoder,
            },
        } = typed(thinker)?;
        if frontend.feature_extractor_type != "WhisperFeatureExtractor"
            || frontend.padding_side != "right"
            || frontend.padding_value != 0.0
            || frontend.dither != 0.0
            || !frontend.return_attention_mask
        {
            return Err(bad(
                processor.origin(),
                "Qwen2A needs undithered Whisper features, right zero padding and a valid-sample mask",
            ));
        }
        if frontend.sampling_rate == 0
            || frontend.feature_size == 0
            || frontend.feature_size != encoder.num_mel_bins
            || frontend.n_fft < 2
            || !frontend.n_fft.is_multiple_of(2)
            || frontend.hop_length == 0
            || frontend.hop_length > frontend.n_fft
            || frontend.n_samples <= frontend.n_fft
            || frontend.nb_max_frames.checked_mul(frontend.hop_length) != Some(frontend.n_samples)
            || frontend
                .chunk_length
                .checked_mul(frontend.sampling_rate as usize)
                != Some(frontend.n_samples)
        {
            return Err(bad(
                processor.origin(),
                "inconsistent sample, frame, FFT or mel extent; use the matching original processor and thinker configs",
            ));
        }
        let ceiling = max_analysis_elements.get();
        if frontend.n_samples > ceiling
            || frontend
                .feature_size
                .checked_mul(frontend.nb_max_frames)
                .is_none_or(|n| n > ceiling)
            || frontend
                .feature_size
                .checked_mul(frontend.n_fft / 2 + 1)
                .is_none_or(|n| n > ceiling)
        {
            return Err(bad(
                processor.origin(),
                &format!(
                    "padded Qwen2A waveform, mel or filter bank exceeds the {ceiling}-element analysis limit; use the matching frontend or raise the explicit limit"
                ),
            ));
        }
        let max_valid_frames = encoder
            .n_window
            .checked_mul(2)
            .ok_or_else(|| bad(thinker.origin(), "Qwen2A encoder window overflows"))?;
        if max_valid_frames < 3
            || max_valid_frames > frontend.nb_max_frames
            || max_valid_frames.div_ceil(2) > encoder.max_source_positions
        {
            return Err(bad(
                thinker.origin(),
                "single-window frame extent is inconsistent with the processor or encoder position capacity",
            ));
        }
        for (field, expected) in [
            ("clip.audio.num_mel_bins", encoder.num_mel_bins),
            ("clip.audio.embedding_length", encoder.d_model),
            (
                "clip.audio.attention.head_count",
                encoder.encoder_attention_heads,
            ),
            ("clip.audio.block_count", encoder.encoder_layers),
            ("clip.audio.projection_dim", encoder.output_dim),
        ] {
            if size(index, field)? != expected {
                return Err(bad(
                    field,
                    &format!(
                        "source disagrees with {} (expected {expected}); select the matching original projector",
                        thinker.origin()
                    ),
                ));
            }
        }
        for (field, expected) in [
            ("clip.audio.sample_rate", frontend.sampling_rate as usize),
            ("clip.audio.n_fft", frontend.n_fft),
            ("clip.audio.hop_length", frontend.hop_length),
        ] {
            if opt_size(index, field)?.is_some_and(|declared| declared != expected) {
                return Err(bad(
                    field,
                    &format!(
                        "projector and {} disagree (processor declares {expected}); select matching sources",
                        processor.origin()
                    ),
                ));
            }
        }
        let position = index.tensors.get("a.position_embd.weight").ok_or_else(|| {
            bad(
                "a.position_embd.weight",
                "original position table is required",
            )
        })?;
        if position
            .decoded_shape
            .as_ref()
            .unwrap_or(&position.storage.shape)
            != &[encoder.max_source_positions, encoder.d_model]
        {
            return Err(bad(
                "a.position_embd.weight",
                "table geometry disagrees with the original thinker config",
            ));
        }
        // Prove the existing topology and both monotone frame ceilings at the
        // largest admissible window. Subsequent builds reuse this resolver.
        let projector = resolve_audio(index, options, Some(max_valid_frames))?;
        Ok(Self {
            frontend,
            projector,
            options,
            max_valid_frames,
            output_width: encoder.output_dim,
        })
    }

    /// The output order is features, decoded sample count, valid mel count,
    /// and validity mask. The source count is taken before bounded padding or
    /// trim, so input beyond the supported window cannot be accepted as a clip.
    pub fn preprocessing(&self) -> AudioPreprocessingProgram {
        let p = &self.frontend;
        let transform = |op, input: Option<&str>, output: &str| {
            let mut t = AudioTransform::new(op);
            t.inputs = input.map(|name| vec![name.into()]);
            t.outputs = Some(vec![output.into()]);
            t
        };
        let mut pad = transform("pad", Some("pcm"), "padded");
        pad.mode = Some("fixed_window".into());
        pad.target_length = Some(p.n_samples);
        pad.pad_value = Some(0.0);
        let mut log = transform("log_mel", Some("padded"), "log");
        log.sample_rate = Some(p.sampling_rate);
        log.n_fft = Some(p.n_fft);
        log.win_length = Some(p.n_fft);
        log.hop_length = Some(p.hop_length);
        log.num_mel_bins = Some(p.feature_size);
        log.window = Some("hann".into());
        log.center_padding = Some("reflect".into());
        log.frame_count = Some("hop_floor".into());
        log.projection = Some("power".into());
        log.mel_scale = Some("slaney".into());
        log.log_base = Some("base10".into());
        log.mel_floor_mode = Some("clamp".into());
        log.mel_floor = Some(1e-10);
        let mut normalize = transform("normalize", Some("log"), "mel");
        normalize.mode = Some("whisper_log_mel".into());
        AudioPreprocessingProgram {
            transforms: vec![
                transform("decode", None, "pcm"),
                transform("emit_valid_samples", Some("pcm"), "samples"),
                pad,
                log,
                normalize,
                transform("emit_valid_frames", Some("mel"), "length"),
                transform("emit_validity_mask", Some("mel"), "mask"),
            ],
            outputs: [
                ("features", "mel", "audio_features", "float32"),
                ("samples", "samples", "valid_samples", "int64"),
                ("length", "length", "valid_frames", "int64"),
                ("mask", "mask", "validity_mask", "int64"),
            ]
            .into_iter()
            .map(|(name, source, content, dtype)| AudioOutputBinding {
                name: name.into(),
                source: source.into(),
                content: content.into(),
                dtype: dtype.into(),
                contract: None,
                pad_value: None,
                optional: None,
            })
            .collect(),
        }
    }

    /// Bind one clip's outputs from this recipe's preprocessing program. Check
    /// the complete per-axis feature/mask shapes, both length receipts, and the
    /// right-padded mask before compacting the valid prefix of each mel bin.
    pub fn bind_input<'a>(
        &'a self,
        mel_shape: &[i64],
        mel: &[f32],
        decoded_samples: i64,
        valid_frames: i64,
        mask_shape: &[i64],
        mask: &[i64],
    ) -> Result<Qwen2aWindowInput<'a>> {
        let field = "Qwen2A projector input";
        let samples = usize::try_from(decoded_samples).ok()
            .filter(|&n| n > 0 && n <= self.frontend.n_samples)
            .ok_or_else(|| bad(field, &format!("decoded sample count {decoded_samples} is outside 1..={}; shorten the clip", self.frontend.n_samples)))?;
        let bins = self.frontend.feature_size;
        let padded = self.frontend.nb_max_frames;
        let valid = samples.div_ceil(self.frontend.hop_length);
        if valid > self.max_valid_frames || valid < 3 {
            return Err(bad(
                field,
                &format!(
                    "{valid} valid mel frames cannot feed one nonempty encoder window (3..={}); split longer audio or supply a longer clip",
                    self.max_valid_frames
                ),
            ));
        }
        if Some(bins) != mel_shape.get(1).and_then(|&n| usize::try_from(n).ok())
            || !matches!(mel_shape, [1, _, frames] if usize::try_from(*frames).ok() == Some(padded))
            || bins.checked_mul(padded) != Some(mel.len())
            || !matches!(mask_shape, [1, frames] if usize::try_from(*frames).ok() == Some(padded))
            || mask.len() != padded
            || usize::try_from(valid_frames).ok() != Some(valid)
            || mask
                .iter()
                .enumerate()
                .any(|(i, &v)| v != i64::from(i < valid))
        {
            return Err(bad(
                field,
                &format!(
                    "feature/attention-mask shape or valid length disagrees with the decoded waveform ({valid} valid of {padded} frames in {bins} bins); supply this recipe's complete preprocessing outputs"
                ),
            ));
        }
        let mut values = Vec::new();
        values.try_reserve_exact(bins * valid).map_err(|error| {
            bad(
                field,
                &format!(
                    "allocate compact mel prefix: {error}; reduce the clip or release Host memory"
                ),
            )
        })?;
        for bin in mel.chunks_exact(padded) {
            let prefix = &bin[..valid];
            if prefix.iter().any(|v| !v.is_finite()) {
                return Err(bad(
                    field,
                    "valid mel prefix contains nonfinite features; supply finite waveform data",
                ));
            }
            values.extend_from_slice(prefix);
        }
        Ok(Qwen2aWindowInput {
            recipe: self,
            shape: [1, bins, valid],
            values,
        })
    }
}

impl Qwen2aWindowInput<'_> {
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    pub fn projected_frames(&self) -> usize {
        super::qwen2a_projected_frames(self.shape[2])
    }

    pub fn build_projector(&self) -> Result<BuiltQwen2aAudio> {
        build_resolved_qwen2a(&self.recipe.projector, self.recipe.options, self.shape[2])
    }
}
