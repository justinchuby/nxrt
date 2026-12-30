//! Stable Audio text and timing inputs.
use super::*;
use crate::recipe::declared_class;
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
) -> Result<ModelArtifact<WeightStore>> {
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
        assets: Assets {
            bytes,
            vocab: vocab.try_into()?,
        },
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

pub(super) struct Assets {
    bytes: Vec<u8>,
    vocab: usize,
}
impl Assets {
    pub(super) fn attach(
        self,
        model: ModelAssembly<WeightStore>,
        builder: MetadataBuilder,
    ) -> Result<(ModelAssembly<WeightStore>, MetadataBuilder)> {
        use nxrt_metadata::schema::{
            PreprocessingSpec, TextRow, TextTokenization, TokenizerArtifact,
        };
        let name = "tokenizer.json";
        let mut preprocessing = PreprocessingSpec::default();
        preprocessing.text.insert(
            "input_ids".into(),
            TextTokenization {
                component: "t5".into(),
                tokenizer: name.into(),
                rows: vec![TextRow::NegativePrompt, TextRow::Prompt],
            },
        );
        let builder = builder
            .preprocessing(preprocessing)
            .package(nxrt_metadata::PackageFacts {
                tokenizer: Some(nxrt_metadata::TokenizerFacts {
                    algorithm: Some("unigram".into()),
                    byte_level: false,
                    vocab_size: Some(self.vocab),
                    artifacts: vec![TokenizerArtifact {
                        location: name.into(),
                        format: nxrt_metadata::TokenizerArtifactFormat::HuggingFaceJson,
                    }],
                    special_tokens: None,
                }),
                ..Default::default()
            });
        Ok((model.asset(name, self.bytes.into())?, builder))
    }
}

pub(super) struct TextTower {
    pub(super) scheduler: String,
    stage: Stage,
    output: String,
    length: usize,
    default: usize,
    projection: Component,
    width: usize,
    assets: Assets,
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
    ) -> Result<(Vec<Stage>, Assets, WorkflowBuilder)> {
        // Diffusers derives timing from the nominal hop length. Odd decoder
        // strides can shorten the actual audio, so also bound the start index.
        let samples = decoder
            .ratios
            .iter()
            .try_fold(frames, |n, s| n.checked_mul(*s))
            .context("audio duration overflow")?;
        let decoded = decoder
            .ratios
            .iter()
            .rev()
            .try_fold(frames, |n, s| n.checked_mul(*s)?.checked_sub(s % 2))
            .context("audio sample count overflow")?;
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
        let mut wf = WorkflowBuilder::new()
            .application_input(
                "input_ids",
                "input_ids",
                contract("int64", &[2, self.length])?,
            )
            .runtime_input(
                "negative_present",
                nxrt_metadata::RuntimeInputRole::NegativePromptPresent,
                contract("bool", &[])?,
            );
        wf = t5_control(wf, self.default)?
            .application_input_with_default(
                "start_sample",
                "start_sample",
                contract("int64", &[])?,
                LiteralValue::Scalar(ScalarValue::Integer(0)),
            )
            .optional_application_input(
                "audio_samples",
                "audio_samples",
                contract("int64", &[])?,
                "samples_present",
            );
        wf = noise::extent_default(
            wf,
            "audio_samples",
            "samples_present".into(),
            decoded,
            "requested_audio_samples".into(),
        )?;
        wf = wf
            .step(invoke(
                "window",
                [
                    ("input_ids", "input_ids"),
                    ("length", "t5_tokens"),
                    ("start_sample", "start_sample"),
                    ("audio_samples", "requested_audio_samples"),
                    ("samples_present", "samples_present"),
                    ("guidance_scale", "guidance_scale"),
                    ("negative_present", "negative_present"),
                ],
                [
                    ("enabled", "cfg_enabled"),
                    ("indices", "context_indices"),
                    ("encode_negative", "encode_negative"),
                    ("neg_ids", "neg_ids"),
                    ("neg_mask", "neg_mask"),
                    ("pos_ids", "pos_ids"),
                    ("pos_mask", "pos_mask"),
                    ("mask", "mask"),
                    ("start", "start"),
                    ("end", "end"),
                ],
            ))
            .step(invoke(
                "t5",
                [("input_ids", "pos_ids"), ("attention_mask", "pos_mask")],
                [(self.output.as_str(), "positive")],
            ))
            .step(choose(
                "encode_negative",
                vec![invoke(
                    "t5",
                    [("input_ids", "neg_ids"), ("attention_mask", "neg_mask")],
                    [(self.output.as_str(), "encoded_negative")],
                )],
                vec![],
                [("negative", "encoded_negative", "positive")],
            ))
            .step(invoke(
                "projection_model",
                [
                    ("positive", "positive"),
                    ("negative", "negative"),
                    ("mask", "mask"),
                    ("negative_present", "negative_present"),
                    ("start", "start"),
                    ("end", "end"),
                ],
                [("context", "paired_text"), ("global", "paired_timing")],
            ))
            // Pass through the paired values without an extra gather in guided mode.
            .step(choose(
                "cfg_enabled",
                vec![],
                vec![invoke(
                    "select_context",
                    [
                        ("context", "paired_text"),
                        ("global", "paired_timing"),
                        ("indices", "context_indices"),
                    ],
                    [("text", "single_text"), ("timing", "single_timing")],
                )],
                [
                    ("encoder_hidden_states", "paired_text", "single_text"),
                    ("global_hidden_states", "paired_timing", "single_timing"),
                ],
            ));
        Ok((stages, self.assets, wf))
    }
}
