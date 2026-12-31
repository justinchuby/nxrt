//! Dual caption inputs and distilled flow guidance for a single NCTHW clip.
use super::*;
use nxrt_mobius::models::diffusion::policy::schedule::{FlowShift, Grid};

pub(super) fn assemble(
    root: &Path,
    index: Index,
    captions: Captions,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    let Captions::States(frames) = captions else {
        bail!("use import_conditioned_video with Llama and CLIP states for HunyuanVideo")
    };
    let (Some(height), Some(width)) = (o.latent_height, o.latent_width) else {
        bail!("specify both latent height and width")
    };
    let extent = [frames, height, width];
    ensure!(!extent.contains(&0), "expected positive video extent");
    let tokens = o
        .t5_tokens
        .context("specify the unpadded caption length")?
        .get();
    ensure!(
        tokens <= MAX_TEXT_TOKENS,
        "video caption exceeds token budget"
    );
    for (name, decl, classes) in [
        ("text_encoder", index.text_encoder, &["LlamaModel"][..]),
        (
            "tokenizer",
            index.tokenizer,
            &["LlamaTokenizerFast", "LlamaTokenizer"][..],
        ),
        (
            "text_encoder_2",
            index.text_encoder_2.context("missing CLIP encoder")?,
            &["CLIPTextModel"][..],
        ),
        (
            "tokenizer_2",
            index.tokenizer_2.context("missing CLIP tokenizer")?,
            &["CLIPTokenizer", "CLIPTokenizerFast"][..],
        ),
    ] {
        recipe::declared_class(name, decl, "transformers", classes)?;
    }
    let cfg = o.config_limits;
    let read = components(root, cfg);
    let model = read(
        "transformer",
        Role::Denoiser,
        index.transformer,
        "HunyuanVideoTransformer3DModel",
    )?;
    let codec = read(
        "vae",
        Role::Autoencoder,
        index.vae,
        "AutoencoderKLHunyuanVideo",
    )?;
    let scheduler = read(
        "scheduler",
        Role::Scheduler,
        index.scheduler,
        "FlowMatchEulerDiscreteScheduler",
    )?;
    let grid = scheduler.sampling_grid(o.steps)?;
    ensure!(
        matches!(
            grid,
            Grid::Flow {
                shift: FlowShift::Fixed(_)
            }
        ),
        "expected a fixed flow shift"
    );
    let time_scale = scheduler.dimension("num_train_timesteps")? as f32;
    let channels = usize::try_from(model.dimension("in_channels")?)?;
    ensure!(
        model.config["guidance_embeds"] == true
            && model.dimension("out_channels")? == channels as u64
            && codec.dimension("latent_channels")? == channels as u64
            && codec.dimension("temporal_compression_ratio")? == 4,
        "expected guidance-distilled video with compatible latent channels and time compression"
    );
    let count = (frames - 1)
        .checked_mul(4)
        .and_then(|v| v.checked_add(1))
        .context("video frame overflow")?;
    let factor = image_expansion(&codec, o.max_output_pixels, [count, height, width])?;
    let image = [count, 3, height * factor, width * factor];
    let joint = usize::try_from(model.dimension("text_embed_dim")?)?;
    let pooled = usize::try_from(model.dimension("pooled_projection_dim")?)?;
    let scale = o.guidance_scale.unwrap_or(6.);
    ensure!(
        (scale * time_scale).is_finite(),
        "expected finite distilled guidance"
    );
    let f = DataType::Float32;
    let limits = o.graph_limits;
    let shape = LatentShape::Volume {
        batch: 1,
        channels,
        frames,
        height,
        width,
    };
    let dims = [1, channels, frames, height, width];
    let (wf, draw) = noise::choice(WorkflowBuilder::new(), limits, &dims)?;
    let wf = scheduled(wf, o.steps, &grid, None, None, "sampling_grid")?;
    let wf = guidance_control(wf, scale)?
        .application_input(
            "encoder_hidden_states",
            "encoder_hidden_states",
            contract("float32", &[1, tokens, joint])?,
        )
        .application_input(
            "pooled_projections",
            "pooled_projections",
            contract("float32", &[1, pooled])?,
        )
        .state(
            "state",
            state_cell(contract("float32", &dims)?, "initial_noise"),
        )
        .step(invoke(
            "distill",
            [("scale", "guidance_scale")],
            [("guidance", "guidance")],
        ));
    let mut g = GraphBuilder::new(limits);
    let scale = g.input("scale", f, vec![])?;
    let embedded = g
        .ops()
        .onnx("Mul", &[(&scale).into(), time_scale.into()], &[])?;
    let embedded = g.ops().reshape_to(&embedded, &[1])?;
    g.output("guidance", &embedded)?;
    let step = grid.step(shape);
    let mut stages = vec![
        draw,
        Stage::policy("sampling_grid", grid.build(limits, None)?),
        Stage::policy("distill", g.finish()?),
        Stage::policy("prepare", shape.prepare_flow(limits, time_scale)?),
        Stage::policy("solver", step.solver(limits, f)?),
    ];
    let primary = Stage::learned(
        "transformer",
        import_hunyuan_video(
            &root.join("transformer"),
            HunyuanVideo::Base,
            VideoGeometry {
                batch: 1,
                text_tokens: tokens,
                extent,
            },
            cfg,
            o.weight_limits,
            limits,
            admission.clone(),
        )?,
    )?;
    let decoder = import_hunyuan_video_decoder(
        &root.join("vae"),
        extent,
        cfg,
        o.weight_limits,
        limits,
        admission,
    )?;
    let mut g = GraphBuilder::new(limits);
    let x = g.input("x", f, dims.map(Into::into).to_vec())?;
    let x = g
        .ops()
        .onnx("Div", &[(&x).into(), decoder.scaling_factor.into()], &[])?;
    g.output("latent", &x)?;
    stages.push(Stage::policy("unscale", g.finish()?));
    stages.push(Stage::learned("vae", decoder.component)?);
    let prediction = invoke(
        "transformer",
        [
            ("sample", "sample"),
            ("timestep", "time"),
            ("encoder_hidden_states", "encoder_hidden_states"),
            ("pooled_projections", "pooled_projections"),
            ("guidance", "guidance"),
        ],
        [("noise_pred", "prediction")],
    );
    let wf = wf.step(denoising_loop(prediction, None, None, false)?);
    finish_video(wf, primary, stages, image, f, limits, None)
}
