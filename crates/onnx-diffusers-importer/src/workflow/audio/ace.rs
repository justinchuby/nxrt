//! Conditioned dual-time flow sampling and stereo synthesis.
use super::*;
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
) -> Result<ModelArtifact<WeightStore>> {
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

/// Build the conditioning towers and waveform workflow for a single unpadded
/// caption and lyric sequence. Use the checkpoint silence bank for timbre.
pub fn import_ace_step_from_embeddings(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore>> {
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

/// Accept unpadded caption and lyric token IDs along with initial noise.
pub fn import_ace_step_from_tokens(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore>> {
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

/// Generate from unpadded caption and lyric IDs, a UINT64 seed and an
/// INT64 sample count per channel. The maximum bounds the requested PCM.
pub fn import_seeded_ace_step(
    root: &Path,
    count: usize,
    max_samples: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<ModelArtifact<WeightStore>> {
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

enum Source {
    SeededTokens { max_samples: usize },
    Conditions,
    Embeddings,
    Tokens,
}

fn sample_ace(
    root: &Path,
    count: usize,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
    source: Source,
) -> Result<ModelArtifact<WeightStore>> {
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
    let ports = transformer.ports()?;
    let decoder = crate::audio::oobleck::decode(
        &root.join("vae"),
        config,
        weights,
        limits,
        admission.clone(),
    )?;
    let width = decoder.latent_channels;
    let mut state = ports.inputs["sample"].clone();
    ensure!(
        state.shape[2] == TensorDimension::Fixed(width.try_into()?),
        "ACE-Step sample width must match the VAE latent channels, check transformer and vae configs"
    );
    state.shape[0] = TensorDimension::Fixed(1);
    let mut prefix = vec![];
    let seeded = matches!(source, Source::SeededTokens { .. });
    let mut wf = WorkflowBuilder::new();
    if let Source::SeededTokens { max_samples } = source {
        prefix.push(Stage::policy(
            "draw_noise",
            geometry::draw_audio_latents(limits, width, patch, &decoder.ratios, max_samples)?,
        ));
        wf = wf
            .application_input("seed", "seed", contract("uint64", &[])?)
            .application_input("audio_samples", "audio_samples", contract("int64", &[])?)
            .step(invoke(
                "draw_noise",
                [("seed", "seed"), ("audio_samples", "audio_samples")],
                [("samples", "initial_noise")],
            ));
    } else {
        wf = wf.application_input("initial_noise", "noise", state.clone());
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
        let ep = encoder.ports()?;
        for name in ["context_latents", "encoder_hidden_states"] {
            ensure!(
                ep.outputs[name].shape[2] == ports.inputs[name].shape[2],
                "condition_encoder width for {name} must match the transformer"
            );
        }
        ensure!(
            ep.inputs["noise"].shape[2] == state.shape[2],
            "timbre width must match the audio latent channels"
        );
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
            let tp = text.ports()?;
            for (output, name) in [
                ("hidden_states", "text_hidden_states"),
                ("auxiliary_embeddings", "lyric_hidden_states"),
            ] {
                ensure!(
                    tp.outputs[output].shape[2] == ep.inputs[name].shape[2],
                    "text_encoder {output} width must match condition_encoder {name}"
                );
            }
            wf = wf
                .application_input("caption_ids", "caption_ids", tp.inputs["input_ids"].clone())
                .application_input("lyric_ids", "lyric_ids", tp.inputs["auxiliary_ids"].clone())
                .step(invoke(
                    "text_encoder",
                    [("input_ids", "caption_ids"), ("auxiliary_ids", "lyric_ids")],
                    [
                        ("hidden_states", "text_hidden_states"),
                        ("auxiliary_embeddings", "lyric_hidden_states"),
                    ],
                ));
            prefix.push(text);
        } else {
            for name in ["text_hidden_states", "lyric_hidden_states"] {
                wf = wf.application_input(name, name, ep.inputs[name].clone());
            }
        }
        wf = wf.step(invoke(
            "condition_encoder",
            [
                ("noise", "initial_noise"),
                ("text_hidden_states", "text_hidden_states"),
                ("lyric_hidden_states", "lyric_hidden_states"),
            ],
            [
                ("context_latents", "context_latents"),
                ("encoder_hidden_states", "encoder_hidden_states"),
            ],
        ));
        prefix.push(encoder);
    } else {
        for name in ["context_latents", "encoder_hidden_states"] {
            let mut port = ports.inputs[name].clone();
            port.shape[0] = TensorDimension::Fixed(1);
            wf = wf.application_input(name, name, port);
        }
    }
    let wf = scheduled(wf, count, &grid, None, None, "sampling_grid")?;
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
    let (wf, model) = register_stages(
        wf,
        transformer,
        prefix.into_iter().chain([
            Stage::policy("sampling_grid", grid.build(limits, None)?),
            Stage::policy("prepare", shape.prepare(limits, false, f)?),
            Stage::policy("solver", shape.solver(limits, f)?),
            Stage::policy("layout", layout.finish()?),
            Stage::learned("vae", decoder.component)?,
            peak_normalization(limits, decoder.channels, seeded)?,
        ]),
    )?;
    let predict = invoke(
        "transformer",
        [
            ("sample", "sample"),
            ("timestep", "time"),
            ("timestep_r", "time"),
            ("context_latents", "context_latents"),
            ("encoder_hidden_states", "encoder_hidden_states"),
        ],
        [("velocity", "prediction")],
    );
    let mut output = contract("float32", &[1, decoder.channels, 1])?;
    output.shape[2] = TensorDimension::Symbol("samples".into());
    let wf = waveform_output(wf, output, decoder.sample_rate, decoder.channels)?
        .state("state", state_cell(state, "initial_noise"))
        .step(denoising_loop(predict, None, None, false)?)
        .step(invoke(
            "layout",
            [("sample", "state")],
            [("latent", "latent")],
        ))
        .step(invoke(
            "vae",
            [("latent", "latent")],
            [("audio", "decoded")],
        ))
        .step(invoke(
            "normalize",
            std::iter::once(("wave", "decoded"))
                .chain(seeded.then_some(("audio_samples", "audio_samples"))),
            [("audio", "pcm")],
        ))
        .emit("audio", "pcm", WorkflowEmitMode::Replace);
    Ok(model
        .metadata(MetadataBuilder::new().workflow(wf.build()?).build()?)?
        .finish()?)
}

fn peak_normalization(limits: GraphLimits, channels: usize, crop: bool) -> Result<Stage> {
    let mut g = GraphBuilder::new(limits);
    let samples = g.symbol("samples")?;
    let wave = g.input(
        "wave",
        DataType::Float32,
        vec![1usize.into(), channels.into(), samples],
    )?;
    let wave = if crop {
        let end = g.input("audio_samples", DataType::Int64, vec![])?;
        geometry::audio_prefix(&mut g.ops(), &wave, &end)?
    } else {
        wave
    };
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
