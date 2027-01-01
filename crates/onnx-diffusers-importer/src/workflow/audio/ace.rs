//! Conditioned dual-time flow sampling and stereo synthesis.
use super::*;
use nxrt_metadata::{
    MetadataError,
    program::{
        Dtype, Names, TensorType,
        builder::{Body, Value as Handle},
    },
};
use nxrt_mobius::assembly::program::tensor_ports;
use nxrt_mobius::models::diffusion::policy::geometry;

/// Package unguided ACE-Step Turbo sampling from supplied noise, context
/// and encoded conditions. The request sets the frame count and may override steps.
pub fn import_conditioned_ace_step(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    sample_ace(
        root,
        count,
        config,
        weights,
        limits,
        admission,
        Source::Conditions,
    )
}

/// Add an embeddings program to the conditions program for a single unpadded
/// caption and lyric sequence. Use the checkpoint silence bank for timbre.
pub fn import_ace_step_from_embeddings(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    sample_ace(
        root,
        count,
        config,
        weights,
        limits,
        admission,
        Source::Embeddings,
    )
}

/// Add a tokens program to the embeddings and conditions programs.
pub fn import_ace_step_from_tokens(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    sample_ace(
        root,
        count,
        config,
        weights,
        limits,
        admission,
        Source::Tokens,
    )
}

/// Add seeded generation from unpadded caption and lyric IDs, a UINT64 seed and an
/// INT64 sample count per channel. The maximum bounds the requested PCM.
pub fn import_seeded_ace_step(
    root: &Path,
    count: usize,
    max_samples: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    sample_ace(
        root,
        count,
        config,
        weights,
        limits,
        admission,
        Source::SeededTokens { max_samples },
    )
}

#[derive(Clone, Copy)]
enum Source {
    SeededTokens { max_samples: usize },
    Conditions,
    Embeddings,
    Tokens,
}

struct Conditioning {
    noise: Handle,
    length: Option<Handle>,
    context: Handle,
    hidden: Handle,
}

impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Conditions => "conditions",
            Self::Embeddings => "embeddings",
            Self::Tokens => "tokens",
            Self::SeededTokens { .. } => "seeded",
        }
    }

    fn prepare(
        self,
        body: &mut Body,
        parts: &sampling::Components,
        inputs: &Names<TensorType>,
    ) -> Result<Conditioning, MetadataError> {
        let [first, second] = match self {
            Source::Conditions => ["context_latents", "encoder_hidden_states"],
            Source::Embeddings => ["text_hidden_states", "lyric_hidden_states"],
            Source::Tokens | Source::SeededTokens { .. } => ["caption_ids", "lyric_ids"],
        };

        let first = body.input(first, inputs[first].clone())?;
        let second = body.input(second, inputs[second].clone())?;
        let (noise, length) = if matches!(self, Source::SeededTokens { .. }) {
            let seed = body.input(
                "seed",
                TensorType {
                    dtype: Dtype::Uint64,
                    shape: vec![],
                },
            )?;
            let n = body.input(
                "audio_samples",
                TensorType {
                    dtype: Dtype::Int64,
                    shape: vec![],
                },
            )?;
            let draw = body.invoke(
                &parts["draw_noise"],
                bind([("seed", &seed), ("audio_samples", &n)]),
                ["samples".into()],
            )?;
            (draw["samples"].clone(), Some(n))
        } else {
            (body.input("noise", inputs["noise"].clone())?, None)
        };
        let (context, hidden) = if matches!(self, Source::Conditions) {
            (first, second)
        } else {
            let (caption, lyrics) = if matches!(self, Source::Embeddings) {
                (first, second)
            } else {
                let encoded = body.invoke(
                    &parts["text_encoder"],
                    bind([("input_ids", &first), ("auxiliary_ids", &second)]),
                    ["hidden_states".into(), "auxiliary_embeddings".into()],
                )?;
                (
                    encoded["hidden_states"].clone(),
                    encoded["auxiliary_embeddings"].clone(),
                )
            };
            let packed = body.invoke(
                &parts["condition_encoder"],
                bind([
                    ("noise", &noise),
                    ("text_hidden_states", &caption),
                    ("lyric_hidden_states", &lyrics),
                ]),
                ["context_latents".into(), "encoder_hidden_states".into()],
            )?;
            (
                packed["context_latents"].clone(),
                packed["encoder_hidden_states"].clone(),
            )
        };

        Ok(Conditioning {
            noise,
            length,
            context,
            hidden,
        })
    }
}

// Local graph symbol IDs have no identity across component boundaries.
fn clip_port(mut port: TensorType, length: &str) -> TensorType {
    port.shape[0] = Dim::Fixed(1);
    if matches!(port.shape[1], Dim::Symbol(_)) {
        port.shape[1] = Dim::Symbol(length.into());
    }
    port
}

fn sample_ace(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
    source: Source,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    ensure!(
        (1..=10000).contains(&count),
        "expected 1 to 10000 flow steps, got {count}"
    );
    // The Turbo pipeline shifts its explicit sigma grid by three.
    let grid = Component::read(
        root.join("scheduler"),
        Role::Scheduler,
        "FlowMatchEulerDiscreteScheduler".into(),
        config,
    )?
    .explicit_flow(3.)?;
    let (dit, turbo, patch) = crate::audio::ace::velocity(
        &root.join("transformer"),
        config,
        weights,
        limits,
        admission.clone(),
    )?;
    ensure!(
        turbo,
        "expected a guidance-distilled ACE-Step Turbo checkpoint, use import_ace_step for standalone velocity"
    );
    let transformer = Stage::learned("transformer", dit)?;
    let (ports, _) = tensor_ports(&transformer.graph, transformer.name)?;
    let decoder = crate::audio::oobleck::decode(
        &root.join("vae"),
        config,
        weights,
        limits,
        admission.clone(),
    )?;
    let width = decoder.latent_channels;
    let state = clip_port(ports["sample"].clone(), "frames");
    ensure!(
        state.shape[2] == Dim::Fixed(width.try_into()?),
        "ACE-Step sample width must match the VAE latent channels, check transformer and vae configs"
    );
    let mut entries = vec![Source::Conditions];
    let mut inputs: Names<TensorType> = Names::from([
        ("noise".into(), state.clone()),
        (
            "context_latents".into(),
            clip_port(ports["context_latents"].clone(), "frames"),
        ),
        (
            "encoder_hidden_states".into(),
            clip_port(ports["encoder_hidden_states"].clone(), "tokens"),
        ),
    ]);
    let mut prefix = vec![];
    let seeded = matches!(source, Source::SeededTokens { .. });

    if let Source::SeededTokens { max_samples } = source {
        prefix.push(Stage::policy(
            "draw_noise",
            geometry::draw_audio_latents(limits, width, patch, &decoder.ratios, max_samples)?,
        ));
        prefix.push(crop_stage(limits, decoder.channels)?);
    }
    if !matches!(source, Source::Conditions) {
        let hop = decoder.ratios.iter().product::<usize>();
        let reference = decoder
            .sample_rate
            .checked_mul(30)
            .context("30-second reference length overflow")?
            .div_ceil(hop);
        let encoder = Stage::learned(
            "condition_encoder",
            crate::audio::ace::conditions(
                &root.join("condition_encoder"),
                config,
                weights,
                limits,
                admission.clone(),
                reference,
            )?,
        )?;
        let (encoder_inputs, encoder_outputs) = tensor_ports(&encoder.graph, encoder.name)?;
        for name in ["context_latents", "encoder_hidden_states"] {
            ensure!(
                encoder_outputs[name].shape[2] == ports[name].shape[2],
                "condition_encoder width for {name} must match the transformer"
            );
        }
        ensure!(
            encoder_inputs["noise"].shape[2] == state.shape[2],
            "timbre width must match the audio latent channels"
        );
        for (key, dim) in [
            ("text_hidden_states", "caption_tokens"),
            ("lyric_hidden_states", "lyric_tokens"),
        ] {
            inputs.insert(key.into(), clip_port(encoder_inputs[key].clone(), dim));
        }
        entries.push(Source::Embeddings);
        if matches!(source, Source::Tokens) || seeded {
            let text = onnx_transformers_importer::import_qwen3_prompt_features(
                &root.join("text_encoder"),
                admission,
                onnx_transformers_importer::ImportOptions {
                    context_limit: None,
                    graph_limits: limits,
                },
            )?;
            let text = Stage {
                name: "text_encoder",
                graph: text.graph,
                weights: text.weights,
            };
            let (text_inputs, text_outputs) = tensor_ports(&text.graph, text.name)?;
            for (output, name) in [
                ("hidden_states", "text_hidden_states"),
                ("auxiliary_embeddings", "lyric_hidden_states"),
            ] {
                ensure!(
                    text_outputs[output].shape[2] == encoder_inputs[name].shape[2],
                    "text_encoder {output} width must match condition_encoder {name}"
                );
            }
            inputs.insert(
                "caption_ids".into(),
                clip_port(text_inputs["input_ids"].clone(), "caption_tokens"),
            );
            inputs.insert(
                "lyric_ids".into(),
                clip_port(text_inputs["auxiliary_ids"].clone(), "lyric_tokens"),
            );
            entries.push(Source::Tokens);
            if seeded {
                entries.push(source);
            }
            prefix.push(text);
        }
        prefix.push(encoder);
    }
    let shape = LatentShape::Packed {
        batch: 1,
        sequence: 1,
        width,
    };
    let f = DataType::Float32;
    let mut layout = GraphBuilder::new(limits);
    let frames = layout.symbol("frames")?;
    let x = layout.input("sample", f, vec![1usize.into(), frames, width.into()])?;
    let y = layout.ops().transpose(&x, &[0, 2, 1])?;
    layout.output("latent", &y)?;
    let mut doc = DocumentBuilder::new();
    let (model, parts) = sampling::register(
        &mut doc,
        transformer,
        prefix.into_iter().chain([
            sampling::index_stage(limits)?,
            Stage::policy("sampling_grid", grid.build(limits, None)?),
            Stage::policy("prepare", shape.prepare(limits, false, f)?),
            Stage::policy("solver", shape.solver(limits, f)?),
            Stage::policy("layout", layout.finish()?),
            Stage::learned("vae", decoder.component)?,
            peak_normalization(limits, decoder.channels)?,
        ]),
    )?;
    let audio = wav(decoder.channels, decoder.sample_rate)?;
    let steps = i64::try_from(count)?;
    doc.default_program(source.name())?;
    for entry in entries {
        doc.program(entry.name(), |body| {
            let (steps, repeat) = sampling::controls(body, steps)?;
            body.output(
                "audio",
                sampling::result(waveform_shape(decoder.channels, "samples")),
            )?;
            let Conditioning {
                noise,
                length,
                context,
                hidden,
            } = entry.prepare(body, &parts, &inputs)?;
            let schedule = body.invoke(
                &parts["sampling_grid"],
                bind([("steps", &steps)]),
                ["rows", "evaluations", "sigma", "source_gain", "noise_gain"].map(String::from),
            )?;
            let sample = sampling::denoise(
                body,
                &parts,
                &schedule,
                &repeat,
                &noise,
                |body, sample, time| {
                    let prediction = body.invoke(
                        &parts["transformer"],
                        bind([
                            ("sample", sample),
                            ("timestep", time),
                            ("timestep_r", time),
                            ("context_latents", &context),
                            ("encoder_hidden_states", &hidden),
                        ]),
                        ["velocity".into()],
                    )?;
                    Ok(prediction["velocity"].clone())
                },
            )?;
            let latent = body.invoke(
                &parts["layout"],
                bind([("sample", &sample)]),
                ["latent".into()],
            )?;
            let decoded = body.invoke(
                &parts["vae"],
                bind([("latent", &latent["latent"])]),
                ["audio".into()],
            )?;
            let wave = if let Some(n) = length {
                body.invoke(
                    &parts["crop"],
                    bind([("wave", &decoded["audio"]), ("audio_samples", &n)]),
                    ["audio".into()],
                )?["audio"]
                    .clone()
            } else {
                decoded["audio"].clone()
            };
            let normalized = body.invoke(
                &parts["normalize"],
                bind([("wave", &wave)]),
                ["audio".into()],
            )?;
            body.emit("audio", &normalized["audio"], Mode::Replace, None)
        })?;
        doc.interface(entry.name(), audio.interface(entry.name())?)?;
    }
    Ok(model.finish_program(doc.finish(Default::default())?)?)
}

fn crop_stage(limits: GraphLimits, channels: usize) -> Result<Stage> {
    let mut g = GraphBuilder::new(limits);
    let samples = g.symbol("samples")?;
    let wave = g.input(
        "wave",
        DataType::Float32,
        vec![1usize.into(), channels.into(), samples],
    )?;
    let end = g.input("audio_samples", DataType::Int64, vec![])?;
    let cropped = geometry::audio_prefix(&mut g.ops(), &wave, &end)?;
    g.output("audio", &cropped)?;
    Ok(Stage::policy("crop", g.finish()?))
}

fn peak_normalization(limits: GraphLimits, channels: usize) -> Result<Stage> {
    let mut g = GraphBuilder::new(limits);
    let samples = g.symbol("samples")?;
    let wave = g.input(
        "wave",
        DataType::Float32,
        vec![1usize.into(), channels.into(), samples],
    )?;
    let mut op = g.ops();
    // For one clip, peak normalization to -1 dBFS also bounds the output.
    let magnitude = op.unary("Abs", &wave)?;
    let peak = op.onnx("ReduceMax", &[(&magnitude).into()], &[])?;
    let denom = op.onnx("Max", &[(&peak).into(), 1e-6f32.into()], &[])?;
    let gain = op.onnx("Div", &[10f32.powf(-1. / 20.).into(), (&denom).into()], &[])?;
    let y = op.mul(&wave, &gain)?;
    g.output("audio", &y)?;
    Ok(Stage::policy("normalize", g.finish()?))
}
