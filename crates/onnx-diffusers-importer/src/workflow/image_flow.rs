//! Class- or caption-conditioned image and video transformers with a framewise RGB codec.
use super::*;
mod text;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Profile {
    Sd3,
    Aura,
    PixArtAlpha,
    PixArtSigma,
    Latte,
    DiT,
}
impl Profile {
    pub(super) fn parse(class: &str) -> Option<Self> {
        Some(match recipe::base_class(class) {
            "StableDiffusion3Pipeline" => Self::Sd3,
            "AuraFlowPipeline" => Self::Aura,
            "PixArtAlphaPipeline" => Self::PixArtAlpha,
            "PixArtSigmaPipeline" => Self::PixArtSigma,
            "DiTPipeline" => Self::DiT,
            "LattePipeline" => Self::Latte,
            _ => return None,
        })
    }
    fn discrete(self) -> bool {
        matches!(
            self,
            Self::PixArtAlpha | Self::PixArtSigma | Self::Latte | Self::DiT
        )
    }
}

fn read_profile<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Profile, D::Error> {
    let class = String::deserialize(d)?;
    Profile::parse(&class)
        .ok_or_else(|| serde::de::Error::custom(format!("unsupported caption pipeline {class}")))
}

pub(super) enum Captions {
    Pipeline,
    Flow(usize),
    Patch(usize),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    #[serde(rename = "_class_name", deserialize_with = "read_profile")]
    profile: Profile,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    transformer: Declaration,
    scheduler: Declaration,
    vae: Declaration,
    text_encoder: Option<Declaration>,
    text_encoder_2: Option<Declaration>,
    text_encoder_3: Option<Declaration>,
    tokenizer: Option<Declaration>,
    tokenizer_2: Option<Declaration>,
    tokenizer_3: Option<Declaration>,
    #[serde(rename = "image_encoder")]
    _image: Option<Declaration>,
    #[serde(rename = "feature_extractor")]
    _features: Option<Declaration>,
}

/// Use the latent grid as a default for request-time pixel dimensions.
/// With guidance, supply negatives followed by positives for each conditioning input.
pub fn import_conditioned_image_flow(
    root: &Path,
    text_tokens: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    assemble(root, Captions::Flow(text_tokens), admission, o)
}

/// DDIM or deterministic DPM-Solver++ with precomputed PixArt or Latte caption states.
pub fn import_conditioned_patch(
    root: &Path,
    text_tokens: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    assemble(root, Captions::Patch(text_tokens), admission, o)
}

pub(super) fn assemble(
    root: &Path,
    captions: Captions,
    admission: Arc<dyn ExternalMappingAdmission>,
    mut o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    let cfg = o.config_limits;
    let index: Index = read_json(&root.join("model_index.json"), cfg)?;
    let profile = index.profile;
    let dit = profile == Profile::DiT;
    let video = profile == Profile::Latte;
    if dit {
        ensure!(
            o.t5_tokens.is_none() && matches!(captions, Captions::Pipeline),
            "DiT requires class labels, omit text conditioning"
        );
    }
    let discrete = profile.discrete();
    let text_tokens = match captions {
        Captions::Pipeline => None,
        Captions::Patch(n) if discrete => Some(n),
        Captions::Flow(n) if !discrete => Some(n),
        _ => bail!("unexpected scheduler family"),
    };
    // Raw prompts and class IDs can select the active rows at request time.
    // Precomputed states still carry their caller-defined batch layout.
    if text_tokens.is_none() {
        o.guidance_scale.get_or_insert(if dit { 4. } else { 1. });
    }
    let edit = o.noise.edit();
    ensure!(
        matches!(o.noise, NoiseInput::Supplied) || (text_tokens.is_none() && edit.is_some()),
        "supply a seed or noise. Editing requires prompts or class IDs"
    );
    ensure!(
        text_tokens.is_none() || o.t5_tokens.is_none(),
        "omit --t5-tokens when providing precomputed text states"
    );
    ensure!(
        (1..=10000).contains(&o.steps)
            && text_tokens.is_none_or(|n| (1..=MAX_TEXT_TOKENS).contains(&n)),
        "invalid flow steps or caption length"
    );
    let classes: &[&str] = match profile {
        Profile::DiT => &["DiTTransformer2DModel"],
        Profile::Sd3 => &["SD3Transformer2DModel"],
        Profile::Aura => &["AuraFlowTransformer2DModel"],
        Profile::PixArtAlpha | Profile::PixArtSigma => crate::patch::PIXART_CLASSES,
        Profile::Latte => &["LatteTransformer3DModel"],
    };
    let sd3 = profile == Profile::Sd3;
    let read = |dir: &str, role, declaration, classes: &[&str]| {
        let class = recipe::declared_class(dir, declaration, "diffusers", classes)?;
        Component::read(root.join(dir), role, class, cfg)
    };
    let model = read(
        "transformer",
        Role::Denoiser,
        index.transformer.clone(),
        classes,
    )?;
    let vae = read(
        "vae",
        Role::Autoencoder,
        index.vae.clone(),
        &["AutoencoderKL"],
    )?;
    let scheduler = read(
        "scheduler",
        Role::Scheduler,
        index.scheduler.clone(),
        if discrete {
            &["DDIMScheduler", crate::schedule::DPM]
        } else {
            &["FlowMatchEulerDiscreteScheduler"]
        },
    )?;
    let midpoint = scheduler.class == crate::schedule::DPM;
    let sampling_grid = || {
        if midpoint {
            scheduler.midpoint_grid(o.steps)
        } else if discrete {
            scheduler.sampling_grid(o.steps)
        } else {
            scheduler.training_flow(!sd3)
        }
    };
    let grid = sampling_grid()?;
    if let Some((_, strength)) = edit {
        grid.edit_steps(o.steps, strength)?;
    }
    let dim = |key| usize::try_from(model.dimension(key)?).context("flow dimension exceeds usize");
    let patch = dim("patch_size")?;
    let channels = dim("in_channels")?;
    let out = if model.config["out_channels"].is_null() {
        channels
    } else {
        dim("out_channels")?
    };
    ensure!(
        (!video && out == channels) || (discrete && Some(out) == channels.checked_mul(2)),
        "expected prediction channels with optional learned variance for PixArt or DiT and required variance for Latte"
    );
    let size = dim("sample_size")?;
    let batch = o.batch;
    let height = o.latent_height.unwrap_or(size);
    let width = o.latent_width.unwrap_or(size);
    ensure!(
        height.is_multiple_of(patch) && width.is_multiple_of(patch),
        "latent grid must divide into complete patches"
    );
    let frames = if video { dim("video_length")? } else { 1 };
    ensure!(!video || batch == 1, "a video output represents one clip");
    let images = batch.checked_mul(frames).context("frame count overflow")?;
    let factor = image_expansion(&vae, o.max_output_pixels, [images, height, width])?;
    let image = [images, 3, height * factor, width * factor];
    let decode = [images, channels, height, width];
    let shape = if video {
        LatentShape::Volume {
            batch,
            channels,
            frames,
            height,
            width,
        }
    } else {
        LatentShape::Spatial {
            batch,
            channels,
            height,
            width,
        }
    };
    let limits = o.graph_limits;
    let f = DataType::Float32;
    let guided = o.guidance_scale.is_some();
    let request_shape = [batch, channels, height, width];
    let max_side = if discrete {
        None
    } else {
        let size = dim("pos_embed_max_size")?;
        let side = if sd3 { size } else { size.isqrt() };
        Some(
            side.checked_mul(patch)
                .and_then(|v| v.checked_mul(factor))
                .context("position bank extent overflow")?,
        )
    };
    let step = grid.step(shape);
    let mut stages = Vec::new();
    let mut wf = WorkflowBuilder::new();
    if let Some(scale) = o.guidance_scale {
        ensure!(scale.is_finite(), "expected finite guidance");
        wf = guidance_control(wf, scale)?;
        stages.push(Stage::policy("guidance", shape.guidance(limits, f)?));
    }
    // Size admission from the joint caption length before drawing noise.
    // Run the encoders only after the schedule validates the actual batch.
    let (text_tokens, assets, caption_steps, image_batch) = if dit {
        let mut port = contract("int64", &[1])?;
        port.shape[0] = TensorDimension::Symbol("label_count".into());
        wf = wf.application_input("class_labels", "class_labels", port);
        (0, None, Vec::new(), ImageBatch::ClassLabels)
    } else if let Some(tokens) = text_tokens {
        (tokens, None, Vec::new(), ImageBatch::Fixed)
    } else {
        let text = text::encode(root, &index, &model, &o, admission.clone(), wf, &mut stages)?;
        wf = text.workflow;
        (
            text.tokens,
            Some(text.assets),
            text.steps,
            ImageBatch::SharedPrompt(text.max_batch),
        )
    };
    let spatial = ImageGeometry {
        batch: if video {
            ImageBatch::ClipFrames(
                std::num::NonZeroUsize::new(frames).context("invalid clip length")?,
            )
        } else {
            image_batch
        },
        channels,
        patch: std::num::NonZeroUsize::new(patch).context("zero patch")?,
        expansion: factor,
        max_pixels: o.max_output_pixels,
        max_side,
        time_id_rows: None,
    };
    let requests = noise::spatial_requests(
        WorkflowBuilder::new(),
        &o,
        request_shape,
        spatial,
        sampling_grid,
        &mut stages,
    )?;
    let prepare_graph = |guided| {
        if midpoint {
            shape.prepare_midpoint(limits, guided)
        } else {
            step.prepare(limits, guided, f, false)
        }
    };
    let solver = if midpoint {
        nxrt_mobius::models::diffusion::policy::edm::discrete_update(shape, limits)?
    } else {
        step.solver(limits, f)?
    };
    stages.extend([
        Stage::policy("prepare", prepare_graph(guided)?),
        Stage::policy("solver", solver),
    ]);
    let mut requests = requests.map_primary_and_latent(|request| {
        scheduled(
            request,
            o.steps,
            &grid,
            Some(spatial),
            edit.map(|(_, s)| s),
            "sampling_grid",
        )
    })?;
    stages.push(Stage::policy(
        "sampling_grid",
        grid.build_with_geometry(
            limits,
            edit.map(|(_, default)| EditStrength::Request { default }),
            Some(spatial),
        )?,
    ));
    if video {
        wf = select_output_frames(wf, &mut stages, limits, frames, false)?;
        stages.push(Stage::policy(
            "latent_frames",
            nxrt_mobius::models::diffusion::policy::latent_frames(limits, channels)?,
        ));
    }
    if dit {
        stages.push(Stage::policy(
            "label_groups",
            nxrt_mobius::models::diffusion::policy::label_groups(
                limits,
                dim("num_embeds_ada_norm")?,
            )?,
        ));
        wf = wf.step(invoke(
            "label_groups",
            [
                ("labels", "class_labels"),
                ("batch", "actual_batch"),
                ("scale", "guidance_scale"),
            ],
            [("enabled", "cfg_enabled"), ("active", "active_labels")],
        ));
    }
    for step in caption_steps {
        wf = wf.step(step);
    }
    let geometry = FlowGeometry {
        batch: batch
            .checked_mul(if guided { 2 } else { 1 })
            .context("guidance batch overflow")?,
        text_tokens,
        rows: height / patch,
        columns: width / patch,
    };
    let (component, positions) = if discrete {
        let kind = if dit {
            PatchImageModel::DiT
        } else if video {
            PatchImageModel::Latte { text_tokens }
        } else {
            PatchImageModel::PixArt { text_tokens }
        };
        kind.bind_transformer(
            &model,
            geometry.batch,
            o.weight_limits,
            limits,
            admission.clone(),
            crate::patch::Prediction::Noise {
                extent: [height, width],
                masked: assets.is_some(),
            },
        )?
    } else {
        let build = if sd3 {
            crate::flow::sd3::prediction
        } else {
            crate::flow::aura::prediction
        };
        build(
            &model,
            geometry,
            o.weight_limits,
            limits,
            admission.clone(),
            true,
        )?
    };
    let mut feeds = vec![("sample", "sample"), ("timestep", "time")];
    if let Some(graph) = positions {
        stages.push(if discrete {
            Stage::policy("patch_positions", graph)
        } else {
            Stage::bind("patch_positions", graph, &component.weights)?
        });
        let mut outputs = vec![("positions", "positions")];
        if video {
            outputs.push(("temporal_positions", "temporal_positions"));
        }
        feeds.extend_from_slice(&outputs);
        wf = wf.step(invoke(
            "patch_positions",
            [("latent", "initial_noise")],
            outputs,
        ));
    }
    let primary = Stage::learned("transformer", component)?;
    for (name, port) in primary.ports()?.inputs {
        let input = match name.as_str() {
            "sample" | "timestep" | "positions" | "temporal_positions" => continue,
            "class_labels" if dit => {
                feeds.push(("class_labels", "active_labels"));
                continue;
            }
            "encoder_hidden_states" => "encoder_hidden_states",
            "encoder_attention_mask" if assets.is_some() => "encoder_attention_mask",
            "pooled_projections" => "pooled_projections",
            _ => bail!("unsupported flow conditioning {name}"),
        };
        if assets.is_none() {
            let mut port = port;
            if input == "encoder_hidden_states" {
                port.shape[1] = TensorDimension::Fixed(i64::try_from(text_tokens)?);
            }
            wf = wf.application_input(input, input, port);
        }
        feeds.push((input, input));
    }
    let (decoder, encoder) = crate::vae::Codec {
        source: &vae,
        channels,
        default_scale: None,
        fixed_grid: None,
        default_shift: (!sd3).then_some(0.),
    }
    .build(
        None,
        o.weight_limits,
        limits,
        admission,
        matches!(o.noise, NoiseInput::ImageEdit { .. }),
        Some(f),
    )?;
    if edit.is_some() {
        requests = edit_initialization(
            requests,
            &mut stages,
            limits,
            decode,
            spatial.batch,
            "initial_noise",
            EditEncoder::bind(encoder, &decoder, image)?,
        )?;
    }
    ensure!(
        sd3 || decoder.shift_factor == 0.,
        "this pipeline requires unshifted VAE latents"
    );
    let scale = decoder.scaling_factor.recip();
    let normalize = if video {
        let mut g = GraphBuilder::new(limits);
        let dims = vec![
            batch.into(),
            channels.into(),
            g.symbol("frames")?,
            g.symbol("height")?,
            g.symbol("width")?,
        ];
        let x = g.input("x", f, dims)?;
        // One clip. Remove the unit batch without fixing the spatial axes.
        let x = g.ops().onnx(
            "Squeeze",
            &[(&x).into(), nxrt_mobius::builder::Input::Ints(&[0])],
            &[],
        )?;
        let y = g.ops().transpose(&x, &[1, 0, 2, 3])?;
        let y = g.ops().onnx("Mul", &[(&y).into(), scale.into()], &[])?;
        g.output("y", &y)?;
        Stage::policy("normalize", g.finish()?)
    } else {
        transform(
            "normalize",
            limits,
            &decode,
            scale,
            decoder.shift_factor,
            false,
        )?
    };
    stages.extend([
        Stage::learned("vae", decoder.component)?,
        normalize,
        transform("pixels", limits, &image, 0.5, 0.5, true)?,
    ]);
    let positive = if guided && (dit || assets.is_some()) {
        stages.push(Stage::policy("prepare_positive", prepare_graph(false)?));
        Some(prepare("prepare_positive"))
    } else {
        None
    };
    let (wf, model) = register_stages(wf, primary, stages)?;
    let prediction = invoke("transformer", feeds, [("noise_pred", "prediction")]);
    let state = noise::latent_contract(&request_shape, spatial.batch)?;
    let mut pixels = spatial_contract(&image, "image", spatial.batch.dynamic())?;
    if video {
        pixels.shape[0] = TensorDimension::Symbol("decoded_frames".into());
    }
    let wf = if midpoint {
        wf.state("previous", state_cell(state.clone(), "initial_noise"))
    } else {
        wf
    };
    let wf = wf
        .state("state", state_cell(state, "initial_noise"))
        .output_raw("image", rgb_output(pixels, video))
        .step(denoising_loop(
            prediction,
            guided.then_some("guidance_scale"),
            positive,
            midpoint,
        )?);
    let (wf, source) = if video {
        // Keep the complete state for all temporal attention. Avoid a full
        // latent gather when the decoder consumes every frame.
        let select = invoke(
            "latent_frames",
            [("latent", "state"), ("selected", "selected_frames")],
            [("frames", "selected_latent")],
        );
        (
            wf.step(choose(
                "decode_subset",
                vec![select],
                vec![],
                [("decode_latent", "selected_latent", "state")],
            )),
            "decode_latent",
        )
    } else {
        (wf, "state")
    };
    let wf = wf
        .step(invoke("normalize", [("x", source)], [("y", "latent")]))
        .step(invoke("vae", [("latent", "latent")], [("image", "raw")]))
        .step(invoke("pixels", [("x", "raw")], [("y", "rgb")]))
        .emit("image", "rgb", WorkflowEmitMode::Replace);
    finish_image(
        model,
        image_programs(
            wf.build()?,
            requests,
            if dit {
                Generation::Class
            } else if video {
                Generation::Video
            } else {
                Generation::Text
            },
        )?,
        assets,
    )
}
