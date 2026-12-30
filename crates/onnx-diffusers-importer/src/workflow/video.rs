//! Single-clip video sampling with a causal, temporally compressed decoder.
use super::*;
mod joint;
mod wan;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    _class_name: String,
    _diffusers_version: Option<String>,
    transformer: Declaration,
    scheduler: Declaration,
    vae: Declaration,
    text_encoder: Declaration,
    tokenizer: Declaration,
    text_encoder_2: Option<Declaration>,
    tokenizer_2: Option<Declaration>,
}

/// Import precomputed caption states with NTCHW noise for CogVideoX or NCTHW
/// noise for Wan 2.1 and HunyuanVideo. The final RGB video is TCHW.
/// Supply negative rows first for CFG. Distilled HunyuanVideo uses a single
/// positive row plus pooled projections and an explicit caption length.
pub fn import_conditioned_video(
    root: &Path,
    frames: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    assemble(root, Captions::States(frames), admission, o)
}

/// Package a single raw-prompt CogVideoX or Wan 2.1 clip with a fixed latent frame count.
pub fn import_text_video(
    root: &Path,
    frames: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    assemble(root, Captions::Prompt(Some(frames)), admission, o)
}

pub(super) enum Captions {
    States(usize),
    Prompt(Option<usize>),
}

pub(super) fn assemble(
    root: &Path,
    captions: Captions,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    ensure!(
        o.batch == 1 && matches!(o.noise, NoiseInput::Supplied),
        "expected one latent clip and seed or noise"
    );
    let cfg = o.config_limits;
    let index: Index = read_json(&root.join("model_index.json"), cfg)?;
    if index._class_name == "HunyuanVideoPipeline" {
        return joint::assemble(root, index, captions, admission, o);
    }
    ensure!(
        index.text_encoder_2.is_none() && index.tokenizer_2.is_none(),
        "unexpected second caption tower"
    );
    if index._class_name == "WanPipeline" {
        return wan::assemble(root, index, captions, admission, o);
    }
    ensure!(
        o.t5_tokens.is_none() && index._class_name == "CogVideoXPipeline",
        "expected CogVideoXPipeline"
    );
    let encoder_class = recipe::declared_class(
        "text_encoder",
        index.text_encoder,
        "transformers",
        &["T5EncoderModel"],
    )?;
    let tokenizer_class = recipe::declared_class(
        "tokenizer",
        index.tokenizer,
        "transformers",
        &["T5Tokenizer", "T5TokenizerFast"],
    )?;
    let read = components(root, cfg);
    let model = read(
        "transformer",
        Role::Denoiser,
        index.transformer,
        "CogVideoXTransformer3DModel",
    )?;
    let codec = read(
        "vae",
        Role::Autoencoder,
        index.vae,
        "AutoencoderKLCogVideoX",
    )?;
    let scheduler = read(
        "scheduler",
        Role::Scheduler,
        index.scheduler,
        "CogVideoXDDIMScheduler",
    )?;
    let grid = scheduler.sampling_grid(o.steps)?;
    let dim = |key| usize::try_from(model.dimension(key)?).context("invalid clip dimension");
    ensure!(
        model.config["ofs_embed_dim"].is_null() && model.config["patch_size_t"].is_null(),
        "expected spatial video patches without offset embeddings"
    );
    let channels = dim("in_channels")?;
    let ratio = dim("temporal_compression_ratio")?;
    ensure!(
        dim("out_channels")? == channels
            && codec.dimension("latent_channels")? == channels as u64
            && codec.dimension("temporal_compression_ratio")? == ratio as u64,
        "incompatible video latent channels or compression"
    );
    let frames = match captions {
        Captions::States(n) | Captions::Prompt(Some(n)) => n,
        Captions::Prompt(None) => {
            let span = dim("sample_frames")? - 1;
            ensure!(
                span.is_multiple_of(ratio),
                "training clip does not align with temporal compression"
            );
            span / ratio + 1
        }
    };
    ensure!(frames % 2 == 1, "expected an odd number of latent frames");
    let (height, width) = match (o.latent_height, o.latent_width) {
        (Some(h), Some(w)) => (h, w),
        (None, None) if matches!(captions, Captions::Prompt(_)) => {
            (dim("sample_height")?, dim("sample_width")?)
        }
        _ => bail!("specify both latent height and width"),
    };
    let count = (frames - 1)
        .checked_mul(ratio)
        .and_then(|v| v.checked_add(1))
        .context("video frame overflow")?;
    let factor = image_expansion(&codec, o.max_output_pixels, [count, height, width])?;
    let tokens = dim("max_text_seq_length")?;
    let batch = if o.guidance_scale.is_some() { 2 } else { 1 };
    let limits = o.graph_limits;
    let shape = LatentShape::FrameMajor {
        batch: 1,
        frames,
        channels,
        height,
        width,
    };
    let dims = [1, frames, channels, height, width];
    let f = DataType::Float32;
    let step = grid.step(shape);
    let mut stages = vec![
        Stage::policy("prepare", step.prepare(limits, batch == 2, f, false)?),
        Stage::policy("solver", step.solver(limits, f)?),
    ];
    let (wf, draw) = noise::choice(WorkflowBuilder::new(), limits, &dims)?;
    stages.push(draw);
    let mut wf = scheduled(wf, o.steps, &grid, None, None, "sampling_grid")?;
    stages.push(Stage::policy("sampling_grid", grid.build(limits, None)?));
    if let Some(scale) = o.guidance_scale {
        ensure!(scale.is_finite(), "expected finite guidance");
        wf = guidance_control(wf, scale)?;
        stages.push(Stage::policy("guidance", shape.guidance(limits, f)?));
    }
    let joint = dim("text_embed_dim")?;
    let (wf, assets) = VideoCaption {
        root,
        encoder_class,
        tokenizer_class,
        dimensions: [batch, tokens, joint],
        mask_padding: false,
    }
    .attach(captions, wf, &mut stages, &o, admission.clone())?;
    let transformer = JointClip {
        model: JointVideoModel::CogVideoX,
        batch,
        frames,
        text_tokens: tokens,
        latent_size: Some([height, width]),
    }
    .import(
        &root.join("transformer"),
        cfg,
        o.weight_limits,
        limits,
        admission.clone(),
    )?;
    let primary = Stage::learned("transformer", transformer)?;
    let decoder = import_cogvideo_decoder(
        &root.join("vae"),
        [frames, height, width],
        cfg,
        o.weight_limits,
        limits,
        admission,
    )?;
    let graph = &decoder.component.graph;
    let dtype = graph
        .value(graph.inputs()[0])
        .tensor_dtype()
        .context("missing VAE dtype")?;
    let mut g = GraphBuilder::new(limits);
    let input = g.input("x", f, dims.map(Into::into).to_vec())?;
    let mut op = g.ops();
    let scaled = op.onnx(
        "Div",
        &[(&input).into(), decoder.scaling_factor.into()],
        &[],
    )?;
    let volume = op.transpose(&scaled, &[0, 2, 1, 3, 4])?;
    let latent = op.cast(&volume, dtype)?;
    g.output("latent", &latent)?;
    stages.push(Stage::policy("unscale", g.finish()?));
    stages.push(Stage::learned("vae", decoder.component)?);
    let image = [count, 3, height * factor, width * factor];
    let wf = wf
        .state(
            "state",
            state_cell(contract("float32", &dims)?, "initial_noise"),
        )
        .step(first_order_loop(
            prediction(),
            o.guidance_scale.map(|_| "guidance_scale"),
            None,
        )?);
    finish_video(wf, primary, stages, image, dtype, limits, assets)
}
fn prediction() -> WorkflowStep {
    invoke(
        "transformer",
        [
            ("sample", "sample"),
            ("timestep", "time"),
            ("encoder_hidden_states", "encoder_hidden_states"),
        ],
        [("noise_pred", "prediction")],
    )
}
fn finish_video(
    wf: WorkflowBuilder,
    primary: Stage,
    mut stages: Vec<Stage>,
    image: [usize; 4],
    dtype: DataType,
    limits: GraphLimits,
    assets: Option<PromptAssets>,
) -> Result<ModelArtifact<WeightStore>> {
    let count = image[0];
    let f = DataType::Float32;
    let mut g = GraphBuilder::new(limits);
    let raw = g.input(
        "video",
        dtype,
        [1, 3, count, image[2], image[3]].map(Into::into).to_vec(),
    )?;
    let mut op = g.ops();
    let squeezed = op.onnx(
        "Squeeze",
        &[(&raw).into(), nxrt_mobius::builder::Input::Ints(&[0])],
        &[],
    )?;
    let ordered = op.transpose(&squeezed, &[1, 0, 2, 3])?;
    let pixels = op.cast(&ordered, f)?;
    g.output("frames", &pixels)?;
    stages.push(Stage::policy("frames", g.finish()?));
    stages.push(transform("pixels", limits, &image, 0.5, 0.5, true)?);
    let (wf, model) = register_stages(wf, primary, stages)?;
    let wf = wf
        .output_raw("video", rgb_output(contract("float32", &image)?, true))
        .step(invoke("unscale", [("x", "state")], [("latent", "latent")]))
        .step(invoke("vae", [("latent", "latent")], [("video", "raw")]))
        .step(invoke(
            "frames",
            [("video", "raw")],
            [("frames", "ordered")],
        ))
        .step(invoke("pixels", [("x", "ordered")], [("y", "rgb")]))
        .emit("video", "rgb", WorkflowEmitMode::Replace);
    finish_image(model, MetadataBuilder::new().workflow(wf.build()?), assets)
}

struct VideoCaption<'a> {
    root: &'a Path,
    encoder_class: String,
    tokenizer_class: String,
    dimensions: [usize; 3],
    mask_padding: bool,
}
impl VideoCaption<'_> {
    fn attach(
        self,
        captions: Captions,
        mut wf: WorkflowBuilder,
        stages: &mut Vec<Stage>,
        o: &TokenPipelineOptions,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<(WorkflowBuilder, Option<PromptAssets>)> {
        let Self {
            root,
            encoder_class,
            tokenizer_class,
            dimensions,
            mask_padding,
        } = self;
        let [batch, tokens, joint] = dimensions;
        if matches!(captions, Captions::States(_)) {
            return Ok((
                wf.application_input(
                    "encoder_hidden_states",
                    "encoder_hidden_states",
                    contract("float32", &dimensions)?,
                ),
                None,
            ));
        }
        ensure!(
            tokens <= MAX_TEXT_TOKENS / batch,
            "video caption batch exceeds token budget"
        );
        let tower = CaptionSource {
            encoder: (root.join("text_encoder"), encoder_class),
            tokenizer: (root.join("tokenizer"), tokenizer_class),
            input: "input_ids",
            asset: "tokenizer.json",
            length: CaptionLength::Fixed(tokens),
            mode: tokenizer::TokenizerMode::T5,
        }
        .load(o, admission, joint)?;
        let ids = contract("int64", &[batch, tokens])?;
        let input = tower.tokenizer.input;
        wf = wf.application_input(input, input, ids.clone());
        let (selected, output) = if mask_padding {
            stages.push(Stage::policy(
                "padding",
                nxrt_mobius::models::diffusion::policy::caption_text(
                    o.graph_limits,
                    tokens,
                    tokenizer::T5_EOS,
                    true,
                )?,
            ));
            wf = wf
                .literal_input(
                    "length",
                    contract("int64", &[])?,
                    LiteralValue::Scalar(ScalarValue::Integer(i64::try_from(tokens)?)),
                )
                .step(invoke(
                    "padding",
                    [("input_ids", input), ("length", "length")],
                    [("tokens", "caption_ids"), ("mask", "mask")],
                ));
            ("caption_ids", "caption")
        } else {
            // CogVideoX calls T5 without a mask. Padding participates in attention.
            wf = wf.literal_input(
                "mask",
                ids,
                LiteralValue::Elements(vec![ScalarValue::Integer(1); batch * tokens]),
            );
            (input, "encoder_hidden_states")
        };
        wf = wf.step(invoke(
            "t5",
            [("input_ids", selected), ("attention_mask", "mask")],
            [(tower.output.as_str(), output)],
        ));
        stages.push(tower.stage);
        if mask_padding {
            // Wan cross attention sees a fixed context with zero vectors after EOS.
            let mut g = GraphBuilder::new(o.graph_limits);
            let caption = g.input(
                "caption",
                DataType::Float32,
                dimensions.map(Into::into).to_vec(),
            )?;
            let mask = g.input("mask", DataType::Int64, vec![batch.into(), tokens.into()])?;
            let mut op = g.ops();
            let mask = op.cast(&mask, DataType::Float32)?;
            let mask = op.onnx(
                "Unsqueeze",
                &[(&mask).into(), nxrt_mobius::builder::Input::Ints(&[-1])],
                &[],
            )?;
            let hidden = op.mul(&mask, &caption)?;
            g.output("hidden", &hidden)?;
            stages.push(Stage::policy("mask_caption", g.finish()?));
            wf = wf.step(invoke(
                "mask_caption",
                [("caption", output), ("mask", "mask")],
                [("hidden", "encoder_hidden_states")],
            ));
        }
        Ok((
            wf,
            Some(PromptAssets {
                copies: 1,
                guided: batch == 2,
                files: vec![tower.tokenizer],
            }),
        ))
    }
}

fn components(
    root: &Path,
    cfg: Limits,
) -> impl Fn(&str, Role, Declaration, &str) -> Result<Component> + '_ {
    move |dir, role, declaration, class| {
        let name = recipe::declared_class(dir, declaration, "diffusers", &[class])?;
        Component::read(root.join(dir), role, name, cfg)
    }
}
