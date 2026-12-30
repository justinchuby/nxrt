//! Wan 2.1 text states, shifted flow sampling and causal decode.
use super::*;
use nxrt_mobius::models::diffusion::policy::unipc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scheduler {
    _class_name: String,
    _diffusers_version: Option<String>,
    num_train_timesteps: usize,
    flow_shift: f32,
    use_flow_sigmas: bool,
    prediction_type: String,
    solver_type: String,
    solver_order: usize,
    predict_x0: bool,
    lower_order_final: bool,
    final_sigmas_type: String,
    #[serde(default)]
    disable_corrector: Vec<usize>,
    solver_p: Option<Value>,
    #[serde(default)]
    thresholding: bool,
    #[serde(default)]
    use_beta_sigmas: bool,
    #[serde(default)]
    use_karras_sigmas: bool,
    #[serde(default)]
    use_exponential_sigmas: bool,
    #[serde(default)]
    rescale_betas_zero_snr: bool,
    #[serde(default)]
    steps_offset: usize,
    timestep_spacing: Option<String>,
    trained_betas: Option<Vec<f32>>,
    // The flow grid does not depend on the training beta schedule or clipping parameters.
    #[serde(rename = "beta_schedule")]
    _beta_schedule: Option<String>,
    #[serde(rename = "beta_start")]
    _beta_start: Option<f64>,
    #[serde(rename = "beta_end")]
    _beta_end: Option<f64>,
    #[serde(rename = "sample_max_value")]
    _sample_max_value: Option<f64>,
    #[serde(rename = "dynamic_thresholding_ratio")]
    _threshold_ratio: Option<f64>,
}
fn schedule(config: Value, steps: usize) -> Result<unipc::Flow> {
    let c: Scheduler = serde_json::from_value(config).context("UniPC configuration")?;
    ensure!(
        c.use_flow_sigmas
            && c.prediction_type == "flow_prediction"
            && c.solver_type == "bh2"
            && c.solver_order == 2
            && c.predict_x0
            && c.lower_order_final
            && c.final_sigmas_type == "zero"
            && c.disable_corrector.is_empty()
            && c.solver_p.is_none()
            && !c.thresholding
            && !c.use_beta_sigmas
            && !c.use_karras_sigmas
            && !c.use_exponential_sigmas
            && !c.rescale_betas_zero_snr
            && c.steps_offset == 0
            && c.timestep_spacing.as_deref().unwrap_or("linspace") == "linspace"
            && c.trained_betas.is_none(),
        "expected second-order BH2 UniPC with shifted flow sigmas and a zero endpoint"
    );
    let flow = unipc::Flow {
        training_steps: c.num_train_timesteps,
        shift: c.flow_shift,
    };
    ensure!(
        (1..=flow.max_steps()?).contains(&steps),
        "invalid UniPC step count"
    );
    Ok(flow)
}

fn sample(mut wf: WorkflowBuilder, dims: &[usize], guided: bool) -> Result<WorkflowBuilder> {
    let prep = invoke(
        "prepare",
        [
            ("state", "state"),
            ("schedule", "schedule"),
            ("step", "index"),
        ],
        [("sample", "sample"), ("timestep", "time"), ("row", "row")],
    );
    let (mut body, estimate) = if guided {
        guided_prediction(prep, prediction(), None, "guidance_scale", [])
    } else {
        (vec![prep, prediction()], "prediction")
    };
    body.push(invoke(
        "solver",
        [
            ("state", "state"),
            ("estimate", estimate),
            ("row", "row"),
            ("previous", "previous"),
            ("delta", "delta"),
        ],
        [
            ("next_state", "updated"),
            ("current", "current"),
            ("difference", "difference"),
        ],
    ));
    let mut carried = Vec::new();
    // The initial row has no history terms. Alias the initial noise until the first update.
    for (cell, next) in [
        ("state", "updated"),
        ("previous", "current"),
        ("delta", "difference"),
    ] {
        wf = wf.state(
            cell,
            state_cell(contract("float32", dims)?, "initial_noise"),
        );
        carried.push(WorkflowCarry {
            cell: cell.into(),
            initial: Some("initial_noise".into()),
            next: next.into(),
        });
    }
    Ok(wf.step(sampling_loop(body, carried)?))
}

fn unscale(limits: GraphLimits, dims: [usize; 5], std: &[f32], mean: &[f32]) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let x = g.input("x", DataType::Float32, dims.map(Into::into).to_vec())?;
    let mut op = g.ops();
    let mut channel = |v: &[f32]| {
        op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![v.len(), 1, 1, 1],
            v.iter().copied().flat_map(f32::to_le_bytes).collect(),
        ))
    };
    let gain = channel(std)?;
    let bias = channel(mean)?;
    let scaled = op.mul(&x, &gain)?;
    let latent = op.add(&scaled, &bias)?;
    g.output("latent", &latent)?;
    Ok(g.finish()?)
}

pub(super) fn assemble(
    root: &Path,
    index: Index,
    captions: Captions,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    let (Captions::States(frames) | Captions::Prompt(Some(frames))) = captions else {
        bail!("use import_text_video to specify the Wan latent frame count")
    };
    let (Some(height), Some(width)) = (o.latent_height, o.latent_width) else {
        bail!("specify both latent height and width")
    };
    let encoder_class = recipe::declared_class(
        "text_encoder",
        index.text_encoder,
        "transformers",
        &["UMT5EncoderModel"],
    )?;
    let tokenizer_class = recipe::declared_class(
        "tokenizer",
        index.tokenizer,
        "transformers",
        &["T5TokenizerFast", "T5Tokenizer"],
    )?;
    let cfg = o.config_limits;
    let read = |dir: &str, role, declaration, class: &str| {
        let name = recipe::declared_class(dir, declaration, "diffusers", &[class])?;
        Component::read(root.join(dir), role, name, cfg)
    };
    let model = read(
        "transformer",
        Role::Denoiser,
        index.transformer,
        "WanTransformer3DModel",
    )?;
    let codec = read("vae", Role::Autoencoder, index.vae, "AutoencoderKLWan")?;
    let scheduler = read(
        "scheduler",
        Role::Scheduler,
        index.scheduler,
        "UniPCMultistepScheduler",
    )?;
    let flow = schedule(scheduler.config, o.steps)?;
    let extent = [frames, height, width];
    let profile = crate::video_decoder::wan::profile(codec, extent)?;
    let (std, mean) = profile.statistics();
    let channels = std.len();
    ensure!(
        model.dimension("in_channels")? == channels as u64
            && model.dimension("out_channels")? == channels as u64
            && model.config["image_dim"].is_null(),
        "expected matching text-only Wan latent channels"
    );
    let count = (frames - 1)
        .checked_mul(profile.temporal)
        .and_then(|v| v.checked_add(1))
        .context("video frame overflow")?;
    check_pixels([count, height, width], profile.spatial, o.max_output_pixels)?;
    let image = [count, 3, height * profile.spatial, width * profile.spatial];
    let guided = o.guidance_scale.is_some();
    let batch = if guided { 2 } else { 1 };
    let tokens = o.t5_tokens.map_or(512, |n| n.get());
    ensure!(
        tokens <= MAX_TEXT_TOKENS / batch,
        "video caption batch exceeds token budget"
    );
    let joint = usize::try_from(model.dimension("text_dim")?)?;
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
    let mut wf = step_control(wf, o.steps)?.step(invoke(
        "sampling_grid",
        [("steps", "steps")],
        [("rows", "schedule"), ("evaluations", "count")],
    ));
    let f = DataType::Float32;
    let mut stages = vec![
        draw,
        Stage::policy("sampling_grid", flow.grid(limits)?),
        Stage::policy("prepare", unipc::prepare(shape, limits, guided)?),
        Stage::policy("solver", unipc::update(shape, limits)?),
        Stage::policy("unscale", unscale(limits, dims, std, mean)?),
    ];
    if let Some(scale) = o.guidance_scale {
        ensure!(scale.is_finite(), "expected finite guidance");
        wf = guidance_control(wf, scale)?;
        stages.push(Stage::policy("guidance", shape.guidance(limits, f)?));
    }
    let (wf, assets) = VideoCaption {
        root,
        encoder_class,
        tokenizer_class,
        dimensions: [batch, tokens, joint],
        mask_padding: true,
    }
    .attach(captions, wf, &mut stages, &o, admission.clone())?;
    let primary = Stage::learned(
        "transformer",
        VideoDenoiser::Wan { extent }.import(
            &root.join("transformer"),
            batch,
            cfg,
            o.weight_limits,
            limits,
            admission.clone(),
        )?,
    )?;
    stages.push(Stage::learned(
        "vae",
        profile.build(o.weight_limits, limits, admission)?,
    )?);
    finish_video(
        sample(wf, &dims, guided)?,
        primary,
        stages,
        image,
        f,
        limits,
        assets,
    )
}
