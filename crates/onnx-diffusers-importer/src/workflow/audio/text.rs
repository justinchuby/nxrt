//! Stable Audio text and timing inputs.
use super::*;
use crate::recipe::declared_class;
use nxrt_metadata::program::Input;
use nxrt_mobius::models::diffusion::policy::geometry::{audio_window, crop_audio};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AudioIndex {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    scheduler: Declaration,
    vae: Declaration,
    transformer: Declaration,
    projection_model: Declaration,
    tokenizer: Declaration,
    text_encoder: Declaration,
}

pub(in crate::workflow) fn import_text_audio(
    root: &Path,
    o: TokenPipelineOptions,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    ensure!(
        matches!(o.noise, NoiseInput::Supplied)
            && o.batch == 1
            && o.latent_height.is_none()
            && o.latent_width.is_none(),
        "Stable Audio expects one prompt and a seed or noise without spatial dimensions"
    );
    let config = o.config_limits;
    let index: AudioIndex = read_json(&root.join("model_index.json"), config)?;
    let scheduler = declared_class("scheduler", index.scheduler, "diffusers", SCHEDULERS)?;
    declared_class("vae", index.vae, "diffusers", &["AutoencoderOobleck"])?;
    declared_class(
        "transformer",
        index.transformer,
        "diffusers",
        &["StableAudioDiTModel"],
    )?;
    // Diffusers also serializes pipeline-local modules under their pipeline name.
    let library = match index.projection_model.0.as_deref() {
        Some("stable_audio") => "stable_audio",
        _ => "diffusers",
    };
    let projection = Component::read(
        root.join("projection_model"),
        Role::Denoiser,
        declared_class(
            "projection_model",
            index.projection_model,
            library,
            &["StableAudioProjectionModel"],
        )?,
        config,
    )?;
    let encoder = Component::read(
        root.join("text_encoder"),
        Role::TextEncoder,
        declared_class(
            "text_encoder",
            index.text_encoder,
            "transformers",
            &["T5EncoderModel"],
        )?,
        config,
    )?;
    let tokenizer = Component::read(
        root.join("tokenizer"),
        Role::Tokenizer,
        declared_class(
            "tokenizer",
            index.tokenizer,
            "transformers",
            &["T5Tokenizer", "T5TokenizerFast"],
        )?,
        config,
    )?;
    let vocab = encoder.dimension("vocab_size")?;
    let source = usize::try_from(tokenizer.dimension("model_max_length")?)?;
    // A tokenizer may advertise an effectively unlimited range. In that
    // case retain the explicit export bound instead of padding to the budget.
    let capacity = if source > MAX_TEXT_TOKENS / 2 {
        o.t5_tokens
            .context("oversized Stable Audio tokenizer requires --t5-tokens")?
            .get()
            .min(MAX_TEXT_TOKENS / 2)
    } else {
        source
    };
    let length = t5_capacity(&encoder.config, Some(&tokenizer.config), capacity)?.get();
    let default = o.t5_tokens.map_or(length, |n| n.get());
    ensure!(
        (2..=length).contains(&default),
        "requested Stable Audio text length {default} outside 2..={length}"
    );
    let bytes = crate::tokenizer::tokenizer_bytes(
        &root.join("tokenizer"),
        &tokenizer.config,
        config,
        vocab,
        length,
        crate::tokenizer::TokenizerMode::T5,
    )?;
    let t5 = onnx_transformers_importer::import_t5_encoder_checkpoint(
        &root.join("text_encoder"),
        admission.clone(),
        ImportOptions {
            graph_limits: o.graph_limits,
            context_limit: std::num::NonZeroUsize::new(length),
        },
    )?;
    ensure!(
        t5.encoder.max_sequence_length == length,
        "T5 context shorter than requested"
    );
    let tower = TextTower {
        scheduler,
        stage: Stage {
            name: "t5",
            graph: t5.encoder.graph,
            weights: t5.encoder_weights,
        },
        output: t5.encoder.output_name.to_string(),
        length,
        default,
        projection,
        width: encoder.dimension("d_model")?.try_into()?,
        bytes,
        guidance: o.guidance_scale.unwrap_or(7.),
    };
    sample(
        root,
        o.steps,
        config,
        o.weight_limits,
        o.graph_limits,
        admission,
        Some(tower),
    )
}

pub(super) struct Encoder {
    pub(super) bytes: Vec<u8>,
    length: usize,
    default: usize,
    decoded: usize,
    output: String,
}

pub(super) struct TextTower {
    pub(super) scheduler: String,
    stage: Stage,
    output: String,
    length: usize,
    default: usize,
    projection: Component,
    width: usize,
    bytes: Vec<u8>,
    pub(super) guidance: f32,
}

impl TextTower {
    pub(super) fn prepare(
        self,
        decoder: &crate::audio::oobleck::Synthesis,
        frames: usize,
        weights: WeightLimits,
        limits: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<(Vec<Stage>, Encoder)> {
        // Diffusers derives timing from the nominal hop length. Odd decoder
        // strides can shorten the actual audio, so also bound the start index.
        let samples = decoder
            .ratios
            .iter()
            .try_fold(frames, |n, s| n.checked_mul(*s))
            .context("audio duration overflow")?;
        let decoded = nxrt_mobius::models::diffusion::policy::geometry::decoded_samples(
            frames,
            &decoder.ratios,
        )?;
        let dtype = match self.stage.ports()?.outputs[&self.output].dtype.as_str() {
            "float32" => DataType::Float32,
            "float16" => DataType::Float16,
            "bfloat16" => DataType::BFloat16,
            other => anyhow::bail!("unsupported T5 output {other}"),
        };
        let profile = crate::audio::ProjectionInput {
            rate: decoder.sample_rate,
            dtype,
            width: self.width,
        };
        let projection = profile.import(self.projection, weights, limits, admission)?;
        let stages = vec![
            Stage::policy(
                "window",
                audio_window(
                    limits,
                    self.length,
                    crate::tokenizer::T5_EOS,
                    samples,
                    decoded,
                )?,
            ),
            self.stage,
            Stage::learned("projection_model", projection)?,
            Stage::policy(
                "synthesis_window",
                nxrt_mobius::models::diffusion::audio::oobleck::synthesis_window(
                    limits,
                    decoder.latent_channels,
                    &decoder.ratios,
                )?,
            ),
            Stage::policy("crop", crop_audio(limits, decoder.channels)?),
            Stage::policy(
                "select_context",
                nxrt_mobius::models::diffusion::policy::select_context(limits)?,
            ),
        ];

        Ok((
            stages,
            Encoder {
                bytes: self.bytes,
                length: self.length,
                default: self.default,
                decoded,
                output: self.output,
            },
        ))
    }
}
impl Encoder {
    pub(super) fn encode(
        &self,
        body: &mut Body,
        parts: &Components,
        scale: &Value,
    ) -> Result<Conditioning, MetadataError> {
        let ids = body.input(
            "input_ids",
            TensorType {
                dtype: Dtype::Int64,
                shape: vec![Dim::Fixed(2), Dim::Fixed(self.length as u64)],
            },
        )?;
        let negative = body.input(
            "negative_present",
            TensorType {
                dtype: Dtype::Bool,
                shape: vec![],
            },
        )?;
        let control = |n: u64| Input {
            dtype: Dtype::Int64,
            shape: vec![],
            default: Some(Scalar::Number(n.into())),
            present_as: None,
        };
        let length = body.input_spec("t5_tokens", control(self.default as u64))?;
        let start = body.input_spec("start_sample", control(0))?;
        let (samples, present) = body.optional_input(
            "audio_samples",
            TensorType {
                dtype: Dtype::Int64,
                shape: vec![],
            },
            "samples_present",
        )?;
        let full = body.constant(
            "full",
            Constant {
                dtype: Dtype::Int64,
                shape: vec![],
                fill: Scalar::Number((self.decoded as u64).into()),
            },
        )?;
        // The guided arm consumes the complete pair without gathering.
        let indices = body.constant(
            "positive_row",
            Constant {
                dtype: Dtype::Int64,
                shape: vec![Dim::Fixed(1)],
                fill: Scalar::Number(1.into()),
            },
        )?;
        let scale = checked_scale(body, parts, scale)?;
        let extent = body.branch(
            &present,
            |_| Ok(bind([("samples", &samples)])),
            |_| Ok(bind([("samples", &full)])),
        )?;
        let w = body.invoke(
            &parts["window"],
            bind([
                ("input_ids", &ids),
                ("length", &length),
                ("start_sample", &start),
                ("audio_samples", &extent["samples"]),
                ("samples_present", &present),
                ("guidance_scale", &scale),
                ("negative_present", &negative),
            ]),
            [
                "enabled",
                "encode_negative",
                "neg_ids",
                "neg_mask",
                "pos_ids",
                "pos_mask",
                "mask",
                "start",
                "end",
            ]
            .map(String::from),
        )?;
        let encode = |body: &mut Body, ids: &Value, mask: &Value| {
            body.invoke(
                &parts["t5"],
                bind([("input_ids", ids), ("attention_mask", mask)]),
                [self.output.clone()],
            )
        };
        let pos = encode(body, &w["pos_ids"], &w["pos_mask"])?;
        let neg = body.branch(
            &w["encode_negative"],
            |b| encode(b, &w["neg_ids"], &w["neg_mask"]),
            |_| Ok(pos.clone()),
        )?;
        let pair = body.invoke(
            &parts["projection_model"],
            bind([
                ("positive", &pos[&self.output]),
                ("negative", &neg[&self.output]),
                ("mask", &w["mask"]),
                ("negative_present", &negative),
                ("start", &w["start"]),
                ("end", &w["end"]),
            ]),
            ["context".into(), "global".into()],
        )?;
        Ok(Conditioning {
            scale,
            context: pair["context"].clone(),
            global: pair["global"].clone(),
            window: Some(Window {
                enabled: w["enabled"].clone(),
                indices,
                start: w["start"].clone(),
                end: w["end"].clone(),
            }),
        })
    }
}
