//! Single-clip video sampling with a causal, temporally compressed decoder.
use super::sampling::{self, Components, bind};
use super::*;
use nxrt_metadata::{
    MetadataError,
    program::{
        Constant, Dim, Dtype, Mode, Names, Scalar, TensorType,
        builder::{Body, DocumentBuilder, Value as Handle},
        resolve::ResolvedPackage,
    },
};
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
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
    assemble(root, Captions::States(frames), admission, o)
}

/// Package a single raw-prompt CogVideoX or Wan 2.1 clip with a fixed latent frame count.
pub fn import_text_video(
    root: &Path,
    frames: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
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
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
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
    stages.push(Stage::policy("sampling_grid", grid.build(limits, None)?));
    if let Some(scale) = o.guidance_scale {
        ensure!(scale.is_finite(), "expected finite guidance");
        stages.push(Stage::policy("guidance", shape.guidance(limits, f)?));
    }
    let joint = dim("text_embed_dim")?;
    let caption = VideoCaption {
        root,
        encoder_class,
        tokenizer_class,
        dimensions: [batch, tokens, joint],
        mask_padding: false,
    }
    .attach(captions, &mut stages, &o, admission.clone())?;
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
    Video {
        dims,
        image,
        dtype,
        caption,
        solver: Solver::Single,
    }
    .finish(primary, stages, &o)
}

enum Solver {
    Single,
    UniPc,
    Distilled { pooled: usize },
}
struct Video {
    dims: [usize; 5],
    image: [usize; 4],
    dtype: DataType,
    caption: Caption,
    solver: Solver,
}
struct Caption {
    dimensions: [usize; 3],
    tower: Option<Tower>,
}
struct Tower {
    tokenizer: tokenizer::PromptTokenizer,
    output: String,
    mask_padding: bool,
}
impl Video {
    fn finish(
        self,
        primary: Stage,
        mut stages: Vec<Stage>,
        o: &TokenPipelineOptions,
    ) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
        let limits = o.graph_limits;
        let image = self.image;
        let dtype = self.dtype;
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
        stages.push(sampling::index_stage(limits)?);
        stages.push(Stage::policy(
            "draw_noise",
            noise::draw(limits, &self.dims)?,
        ));
        let guidance = match self.solver {
            Solver::Distilled { .. } => Some(o.guidance_scale.unwrap_or(6.)),
            _ => o.guidance_scale,
        }
        .map(|v| serde_json::Number::from_f64(v.into()).context("expected finite video guidance"))
        .transpose()?;
        if guidance.is_some() {
            stages.push(Stage::policy(
                "finite_guidance",
                nxrt_mobius::models::diffusion::policy::finite_guidance(limits)?,
            ));
        }
        let mut doc = DocumentBuilder::new();
        let (mut model, parts) = sampling::register(&mut doc, primary, stages)?;
        doc.default_program("seeded")?;
        let steps = i64::try_from(o.steps)?;
        for entry in ["seeded", "supplied"] {
            let seeded = entry == "seeded";
            let mut ports = vec![if seeded { "seed" } else { "noise" }, "steps"];
            doc.program(entry, |body| {
                body.output("video", sampling::result(fixed(image)))?;
                let source = sampling::source(body, seeded, &fixed(self.dims))?;
                let (steps, repeat) = sampling::controls(body, steps)?;
                let scale = if let Some(n) = &guidance {
                    ports.push("guidance_scale");
                    Some(sampling::guidance_input(body, n)?)
                } else {
                    None
                };
                let mut conditioning = Names::new();
                if let Solver::Distilled { pooled } = self.solver {
                    ports.push("pooled_projections");
                    conditioning.insert(
                        "pooled_projections".into(),
                        body.input(
                            "pooled_projections",
                            TensorType {
                                dtype: Dtype::Float32,
                                shape: fixed([1, pooled]),
                            },
                        )?,
                    );
                }
                let (caption, mask) = self.caption.inputs(body, &mut ports)?;
                let mut guidance = None;
                if let Some(scale) = scale {
                    let checked = sampling::checked_scale(body, &parts, &scale)?;
                    if matches!(self.solver, Solver::Distilled { .. }) {
                        conditioning.extend(body.invoke(
                            &parts["distill"],
                            bind([("scale", &checked)]),
                            ["guidance".into()],
                        )?);
                    } else {
                        guidance = Some(checked);
                    }
                }
                let initial = sampling::initial_noise(body, &parts, seeded, source)?;
                let outputs = if matches!(self.solver, Solver::UniPc) {
                    &["rows", "evaluations"][..]
                } else {
                    &["rows", "evaluations", "sigma", "source_gain", "noise_gain"][..]
                };
                let schedule = body.invoke(
                    &parts["sampling_grid"],
                    bind([("steps", &steps)]),
                    outputs.iter().copied().map(String::from),
                )?;
                let context = self.caption.encode(body, &parts, caption, mask)?;
                conditioning.insert("encoder_hidden_states".into(), context);
                let predict =
                    |body: &mut Body, sample: &Handle, time: &Handle| -> Result<_, MetadataError> {
                        let mut inputs = conditioning.clone();
                        inputs.extend(bind([("sample", sample), ("timestep", time)]));
                        let pred =
                            body.invoke(&parts["transformer"], inputs, ["noise_pred".into()])?;
                        let prediction = &pred["noise_pred"];
                        if let Some(scale) = &guidance {
                            Ok(body.invoke(
                                &parts["guidance"],
                                bind([("prediction", prediction), ("guidance_scale", scale)]),
                                ["estimate".into()],
                            )?["estimate"]
                                .clone())
                        } else {
                            Ok(prediction.clone())
                        }
                    };
                let denoise = match self.solver {
                    Solver::UniPc => {
                        wan::denoise(body, &parts, &schedule, &repeat, &initial, predict)?
                    }
                    _ => sampling::denoise(body, &parts, &schedule, &repeat, &initial, predict)?,
                };
                let latent = body.invoke(
                    &parts["unscale"],
                    bind([("x", &denoise)]),
                    ["latent".into()],
                )?;
                let raw = body.invoke(&parts["vae"], latent, ["video".into()])?;
                let ordered = body.invoke(&parts["frames"], raw, ["frames".into()])?;
                let rgb = body.invoke(
                    &parts["pixels"],
                    bind([("x", &ordered["frames"])]),
                    ["y".into()],
                )?;
                body.emit("video", &rgb["y"], Mode::Replace, None)
            })?;
            doc.project(
                entry,
                entry,
                ports.into_iter().map(|p| (p, p)),
                [("rgb_tchw_01", "video")],
            )?;
            if let Some(tower) = &self.caption.tower {
                doc.interface(
                    &format!("{entry}_prompts"),
                    nxrt_metadata::program::prompts::PromptRows {
                        tokenizer: tower.tokenizer.file.into(),
                        tokens: tower.tokenizer.input.into(),
                        negative_present: None,
                    }
                    .interface(entry)?,
                )?;
            }
        }
        if let Some(tower) = self.caption.tower {
            model = model.asset(tower.tokenizer.file, tower.tokenizer.bytes.into())?;
        }
        Ok(model.finish_program(doc.finish(Default::default())?)?)
    }
}
fn fixed<const N: usize>(shape: [usize; N]) -> Vec<Dim> {
    shape.map(|n| Dim::Fixed(n as u64)).to_vec()
}

impl Caption {
    fn inputs(
        &self,
        body: &mut Body,
        ports: &mut Vec<&'static str>,
    ) -> Result<(Handle, Option<Handle>), MetadataError> {
        let [batch, tokens, _] = self.dimensions;
        let Some(tower) = &self.tower else {
            ports.push("encoder_hidden_states");
            return Ok((
                body.input(
                    "encoder_hidden_states",
                    TensorType {
                        dtype: Dtype::Float32,
                        shape: fixed(self.dimensions),
                    },
                )?,
                None,
            ));
        };
        ports.push(tower.tokenizer.input);
        let shape = fixed([batch, tokens]);
        let ids = body.input(
            tower.tokenizer.input,
            TensorType {
                dtype: Dtype::Int64,
                shape: shape.clone(),
            },
        )?;
        // CogVideoX includes padding in attention. Wan masks it before and after T5.
        let mask = if tower.mask_padding {
            None
        } else {
            Some(body.constant(
                "attention",
                Constant {
                    dtype: Dtype::Int64,
                    shape,
                    fill: Scalar::Number(1.into()),
                },
            )?)
        };
        Ok((ids, mask))
    }

    fn encode(
        &self,
        body: &mut Body,
        parts: &Components,
        input: Handle,
        mask: Option<Handle>,
    ) -> Result<Handle, MetadataError> {
        let Some(tower) = &self.tower else {
            return Ok(input);
        };
        let (ids, mask) = if let Some(mask) = mask {
            (input, mask)
        } else {
            let pad = body.invoke(
                &parts["padding"],
                bind([("input_ids", &input)]),
                ["tokens".into(), "mask".into()],
            )?;
            (pad["tokens"].clone(), pad["mask"].clone())
        };
        let result = body.invoke(
            &parts["t5"],
            bind([("input_ids", &ids), ("attention_mask", &mask)]),
            [tower.output.clone()],
        )?;
        let context = &result[&tower.output];
        if tower.mask_padding {
            Ok(body.invoke(
                &parts["mask_caption"],
                bind([("caption", context), ("mask", &mask)]),
                ["hidden".into()],
            )?["hidden"]
                .clone())
        } else {
            Ok(context.clone())
        }
    }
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
        stages: &mut Vec<Stage>,
        o: &TokenPipelineOptions,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<Caption> {
        let Self {
            root,
            encoder_class,
            tokenizer_class,
            dimensions,
            mask_padding,
        } = self;
        let [batch, tokens, joint] = dimensions;
        if matches!(captions, Captions::States(_)) {
            return Ok(Caption {
                dimensions,
                tower: None,
            });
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
        if mask_padding {
            stages.push(Stage::policy(
                "padding",
                nxrt_mobius::models::diffusion::policy::masked_caption_prefix(
                    o.graph_limits,
                    tokens,
                )?,
            ));
        }
        stages.push(tower.stage);
        if mask_padding {
            // Wan cross attention sees a fixed context with zero vectors after EOS.
            stages.push(Stage::policy(
                "mask_caption",
                nxrt_mobius::models::diffusion::policy::restore_caption(
                    o.graph_limits,
                    dimensions,
                )?,
            ));
        }
        Ok(Caption {
            dimensions,
            tower: Some(Tower {
                tokenizer: tower.tokenizer,
                output: tower.output.to_string(),
                mask_padding,
            }),
        })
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
