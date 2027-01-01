//! Explicit token and noise inputs for a deterministic reference workflow.
use super::*;
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use nxrt_loader::{ExternalMappingAdmission, WeightStore, bind_graph_keyed_weights};
use nxrt_metadata::program::prompts::PromptLayout;
use nxrt_metadata::{
    BatchLayout, ComponentPorts, LiteralValue, MetadataBuilder, ScalarValue, TensorContract,
    TensorDimension, WorkflowBuilder, WorkflowCarry, WorkflowEmitMode, WorkflowLoopIteration,
    WorkflowOutputRole, WorkflowSpec, WorkflowStep,
};
use nxrt_mobius::{
    assembly::{ModelArtifact, ModelAssembly, tensor_contract},
    builder::{GraphBuilder, Limits as GraphLimits, Value as GraphValue},
    component::ComponentArtifact,
    models::diffusion::policy::{
        LatentShape,
        geometry::{EditSource, ImageBatch, ImageGeometry},
        schedule::EditStrength,
    },
};
use onnx_transformers_importer::{ImportOptions, import_clip_text_conditioning};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub enum NoiseInput {
    /// Supply either FP32 NCHW latents or a UINT64 seed per request.
    Supplied,
    /// One video clip. Batch is the frame count. Interpolate independent noise endpoints.
    FrameWalk,
    /// Frame walk with first-frame self-attention within each independent CFG group.
    AnchoredFrameWalk,
    /// Also exposes source-free generation via `text2image`, `class2image` or `text2video`.
    /// Seed or supplied noise and a clean, scaled NCHW source_latent in scheduler space.
    Edit { strength: f64 },
    /// Also exposes source-free generation via `text2image`, `class2image` or `text2video`.
    /// Also exposes latent editing through `latent2image` or `latent2video`.
    /// FP32 source_image in [0,1] and a seed or supplied noise. Use the VAE posterior mode.
    ImageEdit { strength: f64 },
    /// A request-local UINT32[6] Philox stream. One normal draw covers the batch.
    Philox,
}

impl NoiseInput {
    fn edit(&self) -> Option<(EditSource, f64)> {
        match *self {
            NoiseInput::Edit { strength } => Some((EditSource::Latent, strength)),
            NoiseInput::ImageEdit { strength } => Some((EditSource::Rgb, strength)),
            _ => None,
        }
    }
}

pub struct TokenPipelineOptions {
    pub noise: NoiseInput,
    pub config_limits: Limits,
    pub weight_limits: WeightLimits,
    pub graph_limits: GraphLimits,
    /// Upper bound across every decoded image in the request.
    pub max_output_pixels: usize,
    pub batch: usize,
    /// Optional latent extent for dynamic images. Fixed grids require both axes.
    pub latent_height: Option<usize>,
    /// Same units and default policy as latent_height.
    pub latent_width: Option<usize>,
    /// Default for the scalar steps input. The grid derives the evaluation count.
    pub steps: usize,
    /// Caption length. A default for dynamic text packages and a cap for dynamic token inputs.
    /// For fixed HunyuanVideo states, specify the unpadded text row length.
    pub t5_tokens: Option<std::num::NonZeroUsize>,
    /// Default guidance scale. Dynamic SD text packages default to 1 (positive only).
    /// Dynamic FLUX with guidance embeddings defaults to 3.5 for generation and 7 for editing.
    /// Fixed profiles use Some to enable guidance or supply distilled flow guidance.
    pub guidance_scale: Option<f32>,
}

struct Stage {
    name: &'static str,
    graph: Graph,
    weights: Arc<WeightStore>,
}

impl Stage {
    fn policy(name: &'static str, graph: Graph) -> Self {
        Self {
            name,
            graph,
            weights: Arc::new(WeightStore::new()),
        }
    }
    fn learned(name: &'static str, component: ComponentGraph) -> Result<Self> {
        Self::bind(name, component.graph, &component.weights)
    }
    fn bind(
        name: &'static str,
        graph: Graph,
        source: &nxrt_loader::AdmittedSafeTensors,
    ) -> Result<Self> {
        let (graph, weights) =
            bind_graph_keyed_weights(graph, &source.keyed_files(), None, &Default::default())?;
        Ok(Self {
            name,
            graph,
            weights,
        })
    }
    fn ports(&self) -> Result<ComponentPorts> {
        let ports = |ids: &[nxrt_ir::ValueId]| -> Result<BTreeMap<String, TensorContract>> {
            ids.iter()
                .map(|&id| {
                    let name = self
                        .graph
                        .value(id)
                        .name
                        .clone()
                        .context("missing port name")?;
                    let mut port = tensor_contract(&self.graph, id, BatchLayout::Shared)?;
                    // Symbols are graph-local. The invocation links establish cross-graph constraints.
                    for dim in &mut port.shape {
                        if matches!(dim, TensorDimension::Symbol(_)) {
                            *dim = TensorDimension::Any;
                        }
                    }
                    Ok((name, port))
                })
                .collect()
        };
        Ok(ComponentPorts {
            inputs: ports(self.graph.inputs())?,
            outputs: ports(self.graph.outputs())?,
            ..Default::default()
        })
    }
}

fn invoke<'a>(
    name: &str,
    inputs: impl IntoIterator<Item = (&'a str, &'a str)>,
    outputs: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> WorkflowStep {
    WorkflowStep::Invoke {
        component: name.into(),
        inputs: inputs
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect(),
        outputs: outputs
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect(),
        state_groups: Default::default(),
    }
}

fn contract(dtype: &str, dims: &[usize]) -> Result<TensorContract> {
    Ok(TensorContract {
        dtype: dtype.into(),
        shape: dims
            .iter()
            .map(|&n| Ok(TensorDimension::Fixed(i64::try_from(n)?)))
            .collect::<Result<Vec<_>>>()?,
        batch_layout: BatchLayout::Shared,
        optional: false,
        padding: vec![],
    })
}

fn spatial_contract(
    shape: &[usize; 4],
    prefix: &str,
    dynamic_batch: bool,
) -> Result<TensorContract> {
    let mut port = contract("float32", shape)?;
    if dynamic_batch {
        port.shape[0] = TensorDimension::Symbol("image_batch".into());
    }
    port.shape[2] = TensorDimension::Symbol(format!("{prefix}_height"));
    port.shape[3] = TensorDimension::Symbol(format!("{prefix}_width"));
    Ok(port)
}

// Both frame sequences and stills publish normalized, channel-first RGB.
fn rgb_output(contract: TensorContract, sequence: bool) -> nxrt_metadata::WorkflowOutput {
    nxrt_metadata::WorkflowOutput {
        contract,
        role: if sequence {
            WorkflowOutputRole::Video
        } else {
            WorkflowOutputRole::Image
        },
        family: nxrt_metadata::WorkflowOutputFamily::Materialized,
        value_range: Some(nxrt_metadata::PixelValueRange::ZeroToOne),
        stage: nxrt_metadata::OutputStage::PreAdapter,
        media: None,
    }
}

fn transform(
    name: &'static str,
    limits: GraphLimits,
    shape: &[usize; 4],
    scale: f32,
    shift: f32,
    clip: bool,
) -> Result<Stage> {
    let mut g = GraphBuilder::new(limits);
    let dims = vec![
        g.symbol("batch")?,
        shape[1].into(),
        g.symbol("height")?,
        g.symbol("width")?,
    ];
    let input = g.input("x", DataType::Float32, dims)?;
    let mut op = g.ops();
    let scalar = |v: f32| TensorData::from_raw(DataType::Float32, vec![], v.to_le_bytes().to_vec());
    let factor = op.constant(&scalar(scale))?;
    let mut y = op.mul(&input, &factor)?;
    if shift != 0. {
        let offset = op.constant(&scalar(shift))?;
        y = op.add(&y, &offset)?;
    }
    if clip {
        y = op.onnx("Clip", &[(&y).into(), 0f32.into(), 1f32.into()], &[])?;
    }
    g.output("y", &y)?;
    Ok(Stage::policy(name, g.finish()?))
}

/// Accept pretokenized rows and an explicit noise source. In guided mode all negative
/// rows precede all positive rows. The attention mask is all ones for CLIP.
pub fn import_token_pipeline(
    root: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<DiffusersExport> {
    assemble(root, admission, o, false, None)
}

/// Each source has a single publication format.
pub enum DiffusersExport {
    Program(Box<ModelArtifact<WeightStore, nxrt_metadata::program::resolve::ResolvedPackage>>),
    Workflow(Box<ModelArtifact<WeightStore>>),
}

/// Import a text pipeline or an unconditional waveform or pixel pipeline.
/// Unconditional packages bind a seed or noise without tokenization.
/// The numerical workflow receives padded IDs in negative-first batch order.
pub fn import_diffusers(
    root: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: TokenPipelineOptions,
) -> Result<DiffusersExport> {
    import_with_audio_limit(root, admission, options, None)
}

/// Optionally raise the waveform sample budget beyond the checkpoint default.
pub fn import_with_audio_limit(
    root: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mut options: TokenPipelineOptions,
    max_audio_samples: Option<usize>,
) -> Result<DiffusersExport> {
    #[derive(Deserialize)]
    struct Header {
        _class_name: String,
    }
    let header: Header = read_json(&root.join("model_index.json"), options.config_limits)?;
    let class = header._class_name.as_str();
    ensure!(
        max_audio_samples.is_none() || class == "DanceDiffusionPipeline",
        "an audio sample limit requires DanceDiffusionPipeline"
    );
    if class == "CogVideoXPipeline" {
        return video::assemble(root, video::Captions::Prompt(None), admission, options)
            .map(|model| DiffusersExport::Program(Box::new(model)));
    }
    if let Some(family) = recipe::motion_family(class) {
        let xl = family == Pipeline::StableDiffusionXLPipeline;
        options
            .guidance_scale
            .get_or_insert(if xl { 5. } else { 7.5 });
    }
    if let Some(edit) = recipe::edit_defaults(class) {
        if matches!(options.noise, NoiseInput::Supplied) {
            options.noise = NoiseInput::ImageEdit {
                strength: edit.strength,
            };
        }
        ensure!(
            options.noise.edit().is_some(),
            "{class} requires RGB or latent editing"
        );
        options.guidance_scale = options.guidance_scale.or(edit.guidance);
    }
    if image_flow::Profile::parse(class).is_some() {
        return image_flow::assemble(root, image_flow::Captions::Pipeline, admission, options)
            .map(|model| DiffusersExport::Program(Box::new(model)));
    }
    if class == "StableAudioPipeline" {
        return audio::import_text_audio(root, options, admission)
            .map(|model| DiffusersExport::Program(Box::new(model)));
    }
    if !matches!(class, "DanceDiffusionPipeline" | "DDIMPipeline") {
        return assemble(root, admission, options, true, None);
    }
    ensure!(
        matches!(options.noise, NoiseInput::Supplied)
            && options.latent_height.is_none()
            && options.latent_width.is_none()
            && options.t5_tokens.is_none()
            && options.guidance_scale.is_none(),
        "{class} accepts only a seed or noise without image latent dimensions, text or guidance"
    );
    if class == "DanceDiffusionPipeline" {
        ensure!(
            options.batch == 1,
            "Dance Diffusion generates one clip per request"
        );
        let model = inspect_dance_diffusion(root, options.config_limits)?;
        return model
            .import_with_sample_limit(
                options.steps,
                max_audio_samples.unwrap_or(model.sample_size()),
                options.weight_limits,
                options.graph_limits,
                admission,
            )
            .map(|model| DiffusersExport::Program(Box::new(model)));
    }
    import_ddim(
        root,
        admission,
        PixelOptions {
            steps: options.steps,
            batch: options.batch,
            max_pixels: options.max_output_pixels,
            config_limits: options.config_limits,
            weight_limits: options.weight_limits,
            graph_limits: options.graph_limits,
        },
    )
    .map(|model| DiffusersExport::Program(Box::new(model)))
}

/// Assemble one clip from an SD or SDXL base directory and either a
/// MotionAdapter or a complete UNetMotionModel checkpoint. The batch axis is the ordered frame axis.
/// Only the adapter layout needs base UNet weights. Both noise and RGB use TCHW.
pub fn import_animatediff(
    root: &Path,
    motion: &Path,
    compute: VideoCompute,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: TokenPipelineOptions,
) -> Result<DiffusersExport> {
    assemble(
        root,
        admission,
        options,
        true,
        Some(Adapter::Motion(motion, compute)),
    )
}

enum Adapter<'a> {
    Motion(&'a Path, VideoCompute),
    Control(&'a Path),
}

/// Import a local SD base and a separate ControlNet checkpoint. The caller
/// provides an RGB control image with the prompt on every request.
pub fn import_controlnet(
    root: &Path,
    control: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: TokenPipelineOptions,
) -> Result<DiffusersExport> {
    assemble(
        root,
        admission,
        options,
        true,
        Some(Adapter::Control(control)),
    )
}

fn sample_axis(unet: &Component, axis: usize) -> Option<usize> {
    let size = &unet.config["sample_size"];
    let value = match size.as_array().map(Vec::as_slice) {
        Some(pair @ [_, _]) => &pair[axis],
        _ => size,
    };
    value
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
}

fn assemble(
    root: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    mut o: TokenPipelineOptions,
    with_assets: bool,
    adapter: Option<Adapter<'_>>,
) -> Result<DiffusersExport> {
    let i = inspect_diffusers(root, o.config_limits)?;
    let (motion, control) = match adapter {
        Some(Adapter::Motion(dir, compute)) => (Some((dir, compute)), None),
        Some(Adapter::Control(dir)) => {
            ensure!(
                i.pipeline == Pipeline::StableDiffusionPipeline
                    && !i.inpaint
                    && matches!(o.noise, NoiseInput::Supplied)
                    && i.components[&Role::Denoiser].class == "UNet2DConditionModel",
                "ControlNet requires a spatial SD base with runtime noise or seed"
            );
            o.guidance_scale.get_or_insert(7.5);
            (None, Some(dir))
        }
        None => (None, None),
    };
    if i.inpaint {
        if matches!(o.noise, NoiseInput::Supplied) {
            o.noise = NoiseInput::ImageEdit {
                strength: if i.pipeline == Pipeline::StableDiffusionXLPipeline {
                    0.9999
                } else {
                    1.
                },
            };
        }
        ensure!(
            matches!(o.noise, NoiseInput::ImageEdit { .. }) && motion.is_none(),
            "inpainting requires an RGB source and mask"
        );
    }
    let saved = root.join("unet");
    let motion = if i.components[&Role::Denoiser].class == "UNetMotionModel" {
        ensure!(
            motion.is_none(),
            "saved AnimateDiff pipelines already contain a motion UNet"
        );
        Some((saved.as_path(), VideoCompute::Checkpoint))
    } else {
        motion
    };
    if motion.is_some() {
        ensure!(
            matches!(
                i.pipeline,
                Pipeline::StableDiffusionPipeline | Pipeline::StableDiffusionXLPipeline
            ) && (matches!(o.noise, NoiseInput::Supplied | NoiseInput::Philox)
                || o.noise.edit().is_some())
                && (2..=4096).contains(&o.batch),
            "AnimateDiff requires an SD or SDXL base and supplied or Philox noise or editing for 2 to 4096 frames (set --frames when importing a saved pipeline)"
        );
    }
    let flow = i.pipeline == Pipeline::FluxPipeline;
    let checked = i.components.contains_key(&Role::SafetyChecker);
    ensure!(
        i.add_watermarker != Some(true)
            && checked == i.components.contains_key(&Role::FeatureExtractor),
        "unsupported pipeline or required output processing: {:?}",
        i.requirements
    );
    let edit = o.noise.edit();
    let dynamic = edit.is_some() || matches!(o.noise, NoiseInput::Supplied);
    let text_default = if dynamic && flow {
        let encoder = &i.components[&Role::SecondTextEncoder].config;
        let cap = t5_capacity(
            encoder,
            with_assets.then(|| &i.components[&Role::SecondTokenizer].config),
            512,
        )?;
        let default = o.t5_tokens.unwrap_or(cap);
        ensure!(
            default <= cap,
            "requested T5 length {default} exceeds the source or workflow limit {cap}"
        );
        o.t5_tokens = Some(if with_assets { cap } else { default });
        with_assets.then_some(default.get())
    } else {
        ensure!(
            flow == o.t5_tokens.is_some(),
            "provide --t5-tokens for fixed FLUX profiles only, omit it for SD and SDXL"
        );
        None
    };
    let dynamic_rows = !flow && dynamic;
    if dynamic_rows && with_assets {
        o.guidance_scale.get_or_insert(1.);
    }
    let mut text_guidance = o.guidance_scale;
    if flow {
        let embedded = i.components[&Role::Denoiser].config["guidance_embeds"]
            .as_bool()
            .context("missing flow guidance declaration")?;
        if embedded && dynamic {
            // FluxPipeline and FluxImg2ImgPipeline have distinct defaults.
            // An explicit export value applies to both request programs.
            let generation = *text_guidance.get_or_insert(3.5);
            o.guidance_scale
                .get_or_insert(if edit.is_some() { 7. } else { generation });
        }
        ensure!(
            embedded == o.guidance_scale.is_some() && o.guidance_scale.is_none_or(f32::is_finite),
            "supply finite guidance exactly when the transformer requires an embedding"
        );
    } else if let Some(scale) = o.guidance_scale {
        ensure!(scale.is_finite(), "guidance scale must be finite");
        ensure!(
            dynamic_rows || scale > 1.,
            "use None for unguided generation or a finite scale greater than one"
        );
    }
    let guided = !flow && o.guidance_scale.is_some();
    let layout = dynamic_rows.then_some(if guided {
        PromptLayout::NegativeFirst
    } else {
        PromptLayout::Positive
    });
    let prompt_batch = if dynamic && flow { 1 } else { o.batch };
    let rows = prompt_batch
        .checked_mul(if guided { 2 } else { 1 })
        .context("conditioning batch overflow")?;
    let default_axis = |axis: usize| {
        ensure!(
            dynamic,
            "fixed grids require --latent-height and --latent-width"
        );
        // The packed transformer has no learned spatial extent. This is an
        // export policy default in latent cells, independent of VAE expansion.
        if flow {
            return Ok(128);
        }
        sample_axis(&i.components[&Role::Denoiser], axis).context(
            "missing or invalid UNet sample_size, supply --latent-height and --latent-width",
        )
    };
    let h = o.latent_height.map_or_else(|| default_axis(0), Ok)?;
    let w = o.latent_width.map_or_else(|| default_axis(1), Ok)?;
    let (b, c) = (o.batch, usize::try_from(i.latent_channels)?);
    let factor = image_expansion(
        &i.components[&Role::Autoencoder],
        o.max_output_pixels,
        [o.batch, h, w],
    )?;
    let spatial = LatentShape::Spatial {
        batch: b,
        channels: c,
        height: h,
        width: w,
    };
    let limits = o.graph_limits;
    let f = DataType::Float32;
    let latent = [b, c, h, w];
    let geometry = o.t5_tokens.map(|n| FlowGeometry {
        batch: b,
        text_tokens: n.get(),
        rows: h / 2,
        columns: w / 2,
    });
    let (shape, state_shape) = if let Some(grid) = geometry {
        ensure!(
            grid.text_tokens <= 512 && b.saturating_mul(grid.text_tokens) <= MAX_TEXT_TOKENS,
            "FLUX T5 context exceeds the token budget"
        );
        let packed = spatial.packed()?;
        (packed, vec![b, grid.rows * grid.columns, c * 4])
    } else {
        (spatial, latent.to_vec())
    };
    if matches!(
        o.noise,
        NoiseInput::FrameWalk | NoiseInput::AnchoredFrameWalk
    ) {
        ensure!(
            (2..=4096).contains(&b),
            "FrameWalk batch must contain 2 to 4096 frames"
        );
    }
    let frame_layout = if matches!(o.noise, NoiseInput::AnchoredFrameWalk) {
        ensure!(
            !flow,
            "first-frame attention requires an SD or SDXL UNet. Use FrameWalk for joint flow transformers"
        );
        Some([
            (if guided { 2usize } else { 1usize }).try_into()?,
            b.try_into()?,
        ])
    } else {
        None
    };
    let assets = with_assets.then(|| i.tokenizers(&o)).transpose()?;
    let grid = i.sampling_grid(o.steps)?;
    if let nxrt_mobius::models::diffusion::policy::schedule::Grid::Flow { shift } = &grid {
        shift.at(geometry.map(|grid| grid.rows * grid.columns))
            .with_context(||format!("invalid flow schedule at latent grid {h} by {w}, check the scheduler shift and set --latent-height and --latent-width within its range"))?;
    }
    if let Some((_, strength)) = edit {
        grid.edit_steps(o.steps, strength)?;
    }

    let step = grid.step(shape);
    let shared = motion.is_some() && (dynamic || i.pipeline == Pipeline::StableDiffusionXLPipeline);
    let prepare_graph = |cfg| {
        if i.inpaint {
            step.prepare_inpaint(limits, cfg)
        } else {
            step.prepare(limits, cfg, f, shared)
        }
    };
    let prep = Stage::policy("prepare", prepare_graph(guided)?);
    let mut initial = None;
    let mut frame_limit = None;
    let mut control_stages = Vec::new();
    let mut residuals = Vec::new();
    let denoiser = if let Some(dir) = control {
        let graphs = i.control_graphs(dir, factor, &o, admission.clone())?;
        residuals = graphs.residuals;
        control_stages.extend([
            Stage::bind(
                "control_image_encoder",
                graphs.image,
                &graphs.control.weights,
            )?,
            Stage::policy("control_rows", graphs.rows),
            Stage::learned("controlnet", graphs.control)?,
        ]);
        Stage::learned("unet", graphs.unet)?
    } else if let Some((dir, compute)) = motion {
        let video = VideoUnet {
            compute,
            batch: if guided { 2 } else { 1 },
            frames: b,
            height: h,
            width: w,
            tokens: i.components[&Role::TextEncoder]
                .dimension("max_position_embeddings")?
                .try_into()?,
        };
        let (model, capacity) = video.motion_frames(dir, &o, admission.clone(), &i, dynamic)?;
        frame_limit = Some(capacity);
        Stage::learned("unet", model)?
    } else if let Some(grid) = geometry {
        let (component, pack) = i.components[&Role::Denoiser].build_flow(
            PackedImageModel::Flux,
            grid,
            None,
            o.weight_limits,
            admission.clone(),
            |model| {
                if dynamic {
                    Ok(model.build_spatial(limits, spatial)?)
                } else {
                    Ok((model.build(limits)?, spatial.pack(limits)?.1))
                }
            },
        )?;
        initial = Some(pack);
        Stage::learned("transformer", component)?
    } else {
        Stage::learned(
            "unet",
            i.unet_with_layout(
                None,
                o.weight_limits,
                limits,
                admission.clone(),
                frame_layout,
                Some(f),
            )?,
        )?
    };
    let (decoder, encoder) = i.autoencoder(
        None,
        o.weight_limits,
        limits,
        admission.clone(),
        matches!(o.noise, NoiseInput::ImageEdit { .. }),
        Some(f),
    )?;

    let image = [
        b,
        3,
        h.checked_mul(factor).context("image height overflow")?,
        w.checked_mul(factor).context("image width overflow")?,
    ];

    let encoder = EditEncoder::bind(encoder, &decoder, image)?;
    let vae = Stage::learned("vae", decoder.component)?;
    ensure!(
        denoiser
            .graph
            .value(denoiser.graph.inputs()[0])
            .tensor_dtype()
            == Some(f)
            && vae.graph.value(vae.graph.inputs()[0]).tensor_dtype() == Some(f),
        "this reference workflow requires FP32 graph inputs"
    );
    let max_side = checked.then_some(nxrt_mobius::models::rgb_crop::MAX_SIDE);
    ensure!(
        max_side.is_none_or(|limit| image[2].max(image[3]) <= limit),
        "default image dimensions exceed checker side limit"
    );
    let (checker, checker_limit) = if checked {
        let c = i.checker((!dynamic).then_some(image), &o, admission.clone())?;
        (
            vec![
                Stage::policy("checker_crop", c.crop),
                Stage::bind("checker_decision", c.decision, &c.vision.weights)?,
                Stage::learned("checker", c.vision)?,
            ],
            c.batch_limit,
        )
    } else {
        (vec![], usize::MAX)
    };
    let batch = if let Some(layout) = layout {
        let seq = usize::try_from(
            i.components[&Role::TextEncoder].dimension("max_position_embeddings")?,
        )?;
        ImageBatch::PromptRows {
            layout,
            minimum: if frame_limit.is_some() { 2 } else { 1 },
            limit: MAX_TEXT_TOKENS
                .checked_div(layout.groups())
                .and_then(|n| n.checked_div(seq))
                .context("invalid CLIP length")?
                .min(frame_limit.unwrap_or(usize::MAX))
                .min(checker_limit),
        }
    } else if flow && dynamic {
        ImageBatch::SharedPrompt(MAX_TEXT_TOKENS / o.t5_tokens.context("missing T5 capacity")?)
    } else {
        ImageBatch::Fixed
    };
    ensure!(
        batch.limit().is_none_or(|limit| b <= limit),
        "image batch exceeds the text budget"
    );
    let profile = dynamic.then_some(ImageGeometry {
        batch,
        patch: if flow {
            std::num::NonZeroUsize::new(2).unwrap()
        } else {
            std::num::NonZeroUsize::MIN
        },
        channels: c,
        expansion: factor,
        max_pixels: o.max_output_pixels,
        max_side,
        time_id_rows: (i.pipeline == Pipeline::StableDiffusionXLPipeline)
            .then_some(if dynamic_rows { 1 } else { rows }),
    });
    let mut stages = vec![
        prep,
        denoiser,
        vae,
        Stage::policy("solver", step.solver(limits, f)?),
        transform(
            "normalize",
            limits,
            &latent,
            decoder.scaling_factor.recip(),
            decoder.shift_factor,
            false,
        )?,
        transform("pixels", limits, &image, 0.5, 0.5, true)?,
    ];
    // The temporal UNet sees every frame. Only the spatial decoder and
    // its per-image postprocessing are independent across rows.
    let decode_rows = frame_limit.is_some() && dynamic_rows;
    if decode_rows {
        stages.push(Stage::policy(
            "latent_rows",
            nxrt_mobius::models::diffusion::policy::latent_rows(limits, c)?,
        ));
    }
    stages.extend(checker);
    stages.extend(control_stages);
    if control.is_some() || i.inpaint || (dynamic_rows && !with_assets && motion.is_none()) {
        let profile = profile.context("image conditioning requires dynamic geometry")?;
        let history = grid.uses_history();
        stages.extend([
            sampling::index_stage(limits)?,
            Stage::policy("draw_noise", profile.draw(limits)?),
            Stage::policy(
                "sampling_grid",
                grid.build_with_geometry(
                    limits,
                    edit.map(|(_, default)| EditStrength::Request { default }),
                    Some(profile),
                )?,
            ),
        ]);
        if control.is_some() || matches!(edit, Some((EditSource::Rgb, _))) {
            stages.push(Stage::policy(
                "source_geometry",
                profile.source_geometry(limits, EditSource::Rgb)?,
            ));
        }
        if edit.is_some() && !i.inpaint {
            stages.push(Stage::policy(
                "latent_geometry",
                profile.source_geometry(limits, EditSource::Latent)?,
            ));
            stages.push(Stage::policy(
                "text_grid",
                i.sampling_grid(o.steps)?
                    .build_with_geometry(limits, None, Some(profile))?,
            ));
        }
        if guided {
            stages.extend([
                Stage::policy(
                    "finite_guidance",
                    nxrt_mobius::models::diffusion::policy::finite_guidance(limits)?,
                ),
                Stage::policy("guidance", shape.guidance(limits, f)?),
                Stage::policy("prepare_positive", prepare_graph(false)?),
            ]);
        }
        if history {
            stages.push(Stage::policy("history", shape.linear_multistep(limits)?));
        }
        return unet::Recipe {
            profile,
            latent,
            history,
            checked,
            rows,
            control: control.is_some(),
            residuals,
            assets,
            encoder,
        }
        .finish(root, &i, &o, admission, stages)
        .map(|product| DiffusersExport::Program(Box::new(product)));
    }
    let cell = state_cell(
        if dynamic && flow {
            let mut packed = contract("float32", &state_shape)?;
            packed.shape[0] = TensorDimension::Symbol("image_batch".into());
            packed.shape[1] = TensorDimension::Symbol("patches".into());
            packed
        } else if dynamic {
            spatial_contract(&latent, "latent", dynamic_rows)?
        } else {
            contract("float32", &state_shape)?
        },
        "initial",
    );
    let mut carried = vec![WorkflowCarry {
        cell: "state".into(),
        initial: Some("initial".into()),
        next: "updated".into(),
    }];
    // Only the request front end and latent initialization depend on the mode.
    // Build the learned stages and sampling loop once, even for edit packages.
    let requests = if let Some(profile) = profile {
        let wf = flow_text_inputs(
            WorkflowBuilder::new(),
            &o,
            dynamic,
            text_default,
            &mut stages,
        )?;
        noise::spatial_requests(
            wf,
            &o,
            latent,
            profile,
            || i.sampling_grid(o.steps),
            &mut stages,
        )?
    } else {
        let (wf, noise) = noise::latents(o.noise, limits, latent)?;
        let wf = flow_text_inputs(wf, &o, dynamic, text_default, &mut stages)?;
        stages.push(noise);
        ImageRequests {
            primary: wf,
            generation: None,
            latent: None,
        }
    };
    let mut requests = requests.map_primary_and_latent(|request| {
        scheduled(
            request,
            o.steps,
            &grid,
            profile,
            edit.map(|(_, value)| value),
            "sampling_grid",
        )
    })?;
    if let Some(scale) = o.guidance_scale {
        requests = requests.map_primary_and_latent(|request| guidance_control(request, scale))?;
    }
    if let Some(scale) = text_guidance {
        requests.generation = requests
            .generation
            .map(|text| guidance_control(text, scale))
            .transpose()?;
    }
    let mut prefix = WorkflowBuilder::new();
    if let Some(capacity) = frame_limit.filter(|_| dynamic_rows) {
        prefix = select_output_frames(prefix, &mut stages, limits, capacity, true)?;
    }
    let (conditioned, clip, prediction) = conditioning(
        prefix,
        root,
        &i,
        &o,
        admission,
        TextConditioning {
            layout,
            rows,
            image: (!dynamic).then_some(image),
            zero_omitted: with_assets && guided && i.force_zeros_for_empty_prompt == Some(true),
        },
        &mut stages,
    )?;
    let prediction = vec![prediction];
    let conditioned = conditioned.build()?;
    let wf = WorkflowBuilder::new().state("state", cell.clone());
    let history = grid.uses_history();
    stages.push(Stage::policy(
        "sampling_grid",
        grid.build_with_geometry(
            limits,
            edit.map(|(_, default)| EditStrength::Request { default }),
            profile,
        )?,
    ));
    let mut pixels = if dynamic {
        spatial_contract(&image, "image", batch.dynamic())?
    } else {
        contract("float32", &image)?
    };
    if decode_rows {
        pixels.shape[0] = TensorDimension::Symbol("decoded_frames".into());
    }
    let output_rows = pixels.shape[0].clone();
    let mut workflow = wf.output_raw(
        "image",
        rgb_output(
            pixels,
            motion.is_some()
                || matches!(
                    o.noise,
                    NoiseInput::FrameWalk | NoiseInput::AnchoredFrameWalk
                ),
        ),
    );
    let (mut body, estimate) = if guided {
        stages.push(Stage::policy("guidance", shape.guidance(limits, f)?));
        let single = if dynamic_rows {
            stages.push(Stage::policy("prepare_positive", prepare_graph(false)?));
            Some(prepare("prepare_positive"))
        } else {
            None
        };
        guided_prediction(prepare("prepare"), prediction, single, "guidance_scale", [])
    } else {
        (
            std::iter::once(prepare("prepare"))
                .chain(prediction)
                .collect(),
            "prediction",
        )
    };
    let (base, estimate) = if history {
        stages.push(Stage::policy("history", shape.linear_multistep(limits)?));
        for (name, next) in [
            ("oldest", "older"),
            ("older", "previous"),
            ("previous", "newest"),
        ] {
            workflow = workflow.state(name, cell.clone());
            carried.push(WorkflowCarry {
                cell: name.into(),
                initial: Some("initial".into()),
                next: next.into(),
            });
        }
        body.push(invoke(
            "history",
            [
                ("step", "index"),
                ("state", "state"),
                ("initial", "initial"),
                ("estimate", estimate),
                ("previous", "previous"),
                ("older", "older"),
                ("oldest", "oldest"),
            ],
            [
                ("base", "base"),
                ("corrected", "corrected"),
                ("newest", "newest"),
            ],
        ));
        ("base", "corrected")
    } else {
        ("state", estimate)
    };
    body.push(solve(base, estimate));
    // Append the common prompt steps after validation and before VAE encoding.
    for step in conditioned.steps {
        requests.generation = requests.generation.map(|wf| wf.step(step.clone()));
        requests = requests.step_primary_and_latent(step);
    }
    if edit.is_some() {
        requests = edit_initialization(
            requests,
            &mut stages,
            limits,
            latent,
            batch,
            if flow { "noised" } else { "initial" },
            encoder,
        )?;
    }
    if let Some(graph) = initial {
        stages.push(Stage::policy("pack", graph));
        stages.push(Stage::policy("unpack", spatial.unpack(limits)?));
        let pack = |source| {
            let mut feeds = vec![("latent", source)];
            let mut packed_outputs = vec![("tokens", "initial"), ("grid", "patch_grid")];
            if dynamic {
                feeds.extend([("text_length", "text_length"), ("batch", "actual_batch")]);
                packed_outputs.extend([("cos", "rotary_cos"), ("sin", "rotary_sin")]);
            }
            invoke("pack", feeds, packed_outputs)
        };
        requests = requests.step_primary_and_latent(pack(if edit.is_some() {
            "noised"
        } else {
            "initial_noise"
        }));
        requests.generation = requests.generation.map(|wf| wf.step(pack("initial_noise")));
    } else {
        stages.push(Stage::policy(
            "initialize",
            nxrt_mobius::models::diffusion::policy::schedule::initialize(limits, latent, false)?,
        ));
        let init = invoke(
            "initialize",
            [("noise", "initial_noise"), ("noise_gain", "sigma")],
            [("mixed", "initial")],
        );
        if let Some(text) = requests.generation {
            requests.generation = Some(text.step(init));
        } else {
            requests.primary = requests.primary.step(init);
        }
    }
    let (mut workflow, model) = register_stages(workflow, clip, stages)?;
    workflow = workflow.step(sampling_loop(body, carried)?);
    let source = if flow {
        workflow = workflow.step(invoke(
            "unpack",
            [("tokens", "state"), ("grid", "patch_grid")],
            [("latent", "spatial")],
        ));
        "spatial"
    } else {
        "state"
    };
    workflow = workflow.step(invoke("normalize", [("x", source)], [("y", "latent")]));
    let mut decode = Vec::new();
    let input = if decode_rows {
        decode.push(invoke(
            "latent_rows",
            [
                ("latent", "latent"),
                ("index", "row_index"),
                ("decode_batch_size", "decode_batch_size"),
                ("selected", "selected_frames"),
            ],
            [("row", "row_latent")],
        ));
        "row_latent"
    } else {
        "latent"
    };
    decode.push(invoke("vae", [("latent", input)], [("image", "raw")]));
    decode.push(invoke("pixels", [("x", "raw")], [("y", "rgb")]));
    let emit = |output: &str, value: &str| WorkflowStep::Emit {
        value: value.into(),
        output: output.into(),
        when: None,
        valid_length: None,
        stream: None,
        mode: if decode_rows {
            WorkflowEmitMode::Append
        } else {
            WorkflowEmitMode::Replace
        },
        axis: decode_rows.then_some(0),
    };
    let rgb = if checked {
        let mut flags = contract("bool", &[b])?;
        flags.shape[0] = output_rows;
        workflow = workflow.output("flagged", WorkflowOutputRole::Tensor, flags);
        decode.push(invoke(
            "checker_crop",
            [("rgb", "rgb")],
            [("pixels", "checker_pixels")],
        ));
        decode.push(invoke(
            "checker",
            [("pixels", "checker_pixels")],
            [("pooled", "checker_pooled")],
        ));
        decode.push(invoke(
            "checker_decision",
            [("rgb", "rgb"), ("pooled", "checker_pooled")],
            [("checked", "checked"), ("flagged", "decisions")],
        ));
        decode.push(emit("flagged", "decisions"));
        "checked"
    } else {
        "rgb"
    };
    decode.push(emit("image", rgb));
    if decode_rows {
        workflow = workflow.step(counted_loop(decode, vec![], "decode_count", "row_index")?);
    } else {
        for step in decode {
            workflow = workflow.step(step);
        }
    }
    let mut shared = workflow.build()?;
    shared.inputs = conditioned.inputs;
    let builder = image_programs(
        shared,
        requests,
        if motion.is_some() {
            Generation::Video
        } else {
            Generation::Text
        },
    )?;
    let assets = assets.map(|files| PromptAssets {
        files,
        copies: if dynamic_rows { 1 } else { prompt_batch },
        guided,
    });
    finish_image(model, builder, assets).map(|m| DiffusersExport::Workflow(Box::new(m)))
}

struct EditEncoder {
    stage: Stage,
    image: [usize; 4],
    scale: f32,
    shift: f32,
}

impl EditEncoder {
    fn bind(
        graph: Option<Graph>,
        decoder: &crate::vae::DecoderGraph,
        image: [usize; 4],
    ) -> Result<Option<Self>> {
        graph
            .map(|g| {
                Ok(Self {
                    stage: Stage::bind("encoder", g, &decoder.component.weights)?,
                    image,
                    scale: decoder.scaling_factor,
                    shift: decoder.shift_factor,
                })
            })
            .transpose()
    }

    fn register(
        self,
        stages: &mut Vec<Stage>,
        limits: GraphLimits,
        latent: [usize; 4],
    ) -> Result<()> {
        let Self {
            stage: encoder,
            image,
            scale,
            shift,
        } = self;
        stages.extend([
            transform("scale_rgb", limits, &image, 2., -1., false)?,
            encoder,
            transform(
                "scale_source",
                limits,
                &latent,
                scale,
                -shift * scale,
                false,
            )?,
        ]);
        Ok(())
    }
}

fn edit_initialization(
    mut requests: ImageRequests,
    stages: &mut Vec<Stage>,
    limits: GraphLimits,
    latent: [usize; 4],
    batch: ImageBatch,
    output: &str,
    encoder: Option<EditEncoder>,
) -> Result<ImageRequests> {
    use nxrt_mobius::models::diffusion::policy::schedule;
    stages.push(Stage::policy(
        "add_noise",
        if matches!(batch, ImageBatch::ClipFrames(_)) {
            schedule::initialize_clip(limits, latent)?
        } else {
            schedule::initialize(limits, latent, true)?
        },
    ));
    if let Some(encoder) = encoder {
        encoder.register(stages, limits, latent)?;
        requests.primary = requests
            .primary
            .step(invoke(
                "scale_rgb",
                [("x", "source_image")],
                [("y", "normalized_rgb")],
            ))
            .step(invoke(
                "encoder",
                [("rgb", "normalized_rgb")],
                [("mean", "posterior_mean")],
            ))
            .step(invoke(
                "scale_source",
                [("x", "posterior_mean")],
                [("y", "source_latent")],
            ));
    }
    requests = requests.step_primary_and_latent(invoke(
        "add_noise",
        [
            ("source", "source_latent"),
            ("noise", "edit_noise"),
            ("source_gain", "source_gain"),
            ("noise_gain", "noise_gain"),
        ],
        [("mixed", output)],
    ));
    Ok(requests)
}

struct PromptAssets {
    files: Vec<tokenizer::PromptTokenizer>,
    copies: usize,
    guided: bool,
}

fn finish_image(
    mut model: ModelAssembly<WeightStore>,
    mut builder: MetadataBuilder,
    assets: Option<PromptAssets>,
) -> Result<ModelArtifact<WeightStore>> {
    if let Some(PromptAssets {
        files,
        copies,
        guided,
    }) = assets
    {
        use nxrt_metadata::schema::{PreprocessingSpec, TextRow, TextTokenization};
        let mut preprocessing = PreprocessingSpec::default();
        let mut artifacts = Vec::new();
        let primary = files.first().context("missing primary tokenizer")?;
        let (vocab, unigram) = (primary.vocab, primary.unigram);
        for tokenizer::PromptTokenizer {
            file: name,
            input,
            component,
            bytes,
            ..
        } in files
        {
            let mut rows = vec![TextRow::NegativePrompt; if guided { copies } else { 0 }];
            rows.extend(std::iter::repeat_n(TextRow::Prompt, copies));
            preprocessing.text.insert(
                input.into(),
                TextTokenization {
                    component: component.into(),
                    tokenizer: name.into(),
                    rows,
                },
            );
            model = model.asset(name, bytes.into())?;
            artifacts.push(nxrt_metadata::schema::TokenizerArtifact {
                location: name.into(),
                format: nxrt_metadata::TokenizerArtifactFormat::HuggingFaceJson,
            });
        }
        builder = builder
            .preprocessing(preprocessing)
            .package(nxrt_metadata::PackageFacts {
                tokenizer: Some(nxrt_metadata::TokenizerFacts {
                    algorithm: Some(if unigram { "unigram" } else { "bpe" }.into()),
                    byte_level: !unigram,
                    vocab_size: Some(vocab),
                    artifacts,
                    special_tokens: None,
                }),
                ..Default::default()
            });
    }
    let metadata = builder.build()?;
    Ok(model.metadata(metadata)?.finish()?)
}

/// RGB and latent editing share the schedule and the entire denoising loop.
/// Only the RGB prefix runs the encoder. Source-free generation has its own grid.
struct ImageRequests {
    primary: WorkflowBuilder,
    latent: Option<WorkflowBuilder>,
    generation: Option<WorkflowBuilder>,
}

impl ImageRequests {
    fn map_primary_and_latent(
        mut self,
        f: impl Fn(WorkflowBuilder) -> Result<WorkflowBuilder>,
    ) -> Result<Self> {
        self.primary = f(self.primary)?;
        self.latent = self.latent.map(f).transpose()?;
        Ok(self)
    }

    fn step_primary_and_latent(mut self, step: WorkflowStep) -> Self {
        self.latent = self.latent.map(|wf| wf.step(step.clone()));
        self.primary = self.primary.step(step);
        self
    }
}

enum Generation {
    Text,
    Video,
}

fn image_programs(
    mut shared: WorkflowSpec,
    requests: ImageRequests,
    generation: Generation,
) -> Result<MetadataBuilder> {
    fn prepend(request: WorkflowBuilder, mut tail: WorkflowSpec) -> Result<WorkflowSpec> {
        let mut prefix = request.build()?;
        for (name, input) in prefix.inputs {
            ensure!(
                tail.inputs.insert(name.clone(), input).is_none(),
                "duplicate request input {name}"
            );
        }
        prefix.steps.append(&mut tail.steps);
        tail.steps = prefix.steps;
        Ok(tail)
    }
    let mut builder = MetadataBuilder::new();
    let (generate, edit) = match generation {
        Generation::Video => ("text2video", "latent2video"),
        Generation::Text => ("text2image", "latent2image"),
    };
    for (name, request) in [(generate, requests.generation), (edit, requests.latent)] {
        let Some(request) = request else { continue };
        let mut sibling = shared.clone();
        sibling.components = Default::default();
        sibling.manifest.resident_programs.clear();
        builder = builder.additional_workflow(name, prepend(request, sibling)?);
        shared.manifest.resident_programs.insert(name.into());
    }
    Ok(builder.workflow(prepend(requests.primary, shared)?))
}

const MAX_TEXT_TOKENS: usize = 1_048_576;

struct CaptionTower {
    tokenizer: tokenizer::PromptTokenizer,
    len: usize,
    default: usize,
    stage: Stage,
    output: String,
}

enum CaptionLength {
    Fixed(usize),
    Dynamic { default: usize },
}

struct CaptionSource {
    encoder: (std::path::PathBuf, String),
    tokenizer: (std::path::PathBuf, String),
    input: &'static str,
    asset: &'static str,
    length: CaptionLength,
    mode: tokenizer::TokenizerMode,
}
impl CaptionSource {
    fn load(
        self,
        o: &TokenPipelineOptions,
        admission: Arc<dyn ExternalMappingAdmission>,
        joint: usize,
    ) -> Result<CaptionTower> {
        let Self {
            encoder,
            tokenizer,
            input,
            asset,
            length,
            mode,
        } = self;
        let cfg = o.config_limits;
        let (dir, class) = encoder;
        let encoder = Component::read(dir.clone(), Role::TextEncoder, class, cfg)?;
        ensure!(
            encoder.dimension("d_model")? == joint as u64,
            "T5 width mismatch"
        );
        let (tok, class) = tokenizer;
        let tokenizer = Component::read(tok.clone(), Role::Tokenizer, class, cfg)?;
        let capacity = |limit| {
            t5_capacity(&encoder.config, Some(&tokenizer.config), limit)
                .map(std::num::NonZeroUsize::get)
        };
        let (len, default) = match length {
            CaptionLength::Fixed(n) => {
                ensure!(capacity(n)? == n, "T5 context shorter than requested");
                (n, n)
            }
            CaptionLength::Dynamic { default } => {
                let len = capacity(512)?;
                (
                    len,
                    o.t5_tokens
                        .map_or(default.min(len), std::num::NonZeroUsize::get),
                )
            }
        };
        ensure!(
            (2..=len).contains(&default),
            "requested T5 length {default} outside 2..={len}"
        );
        let vocab = usize::try_from(encoder.dimension("vocab_size")?)?;
        let bytes = tokenizer::tokenizer_bytes(
            &tok,
            &tokenizer.config,
            cfg,
            encoder.dimension("vocab_size")?,
            len,
            mode,
        )?;
        let t5 = onnx_transformers_importer::import_t5_encoder_batch(
            &dir,
            admission,
            ImportOptions {
                graph_limits: o.graph_limits,
                context_limit: std::num::NonZeroUsize::new(len),
            },
            None,
        )?;
        ensure!(
            t5.encoder.max_sequence_length == len,
            "T5 context shorter than requested"
        );

        Ok(CaptionTower {
            tokenizer: tokenizer::PromptTokenizer {
                file: asset,
                input,
                component: "t5",
                unigram: true,
                vocab,
                bytes,
            },
            len,
            default,
            output: t5.encoder.output_name,
            stage: Stage {
                name: "t5",
                graph: t5.encoder.graph,
                weights: t5.encoder_weights,
            },
        })
    }
}

fn t5_capacity(
    encoder: &serde_json::Value,
    tokenizer: Option<&serde_json::Value>,
    limit: usize,
) -> Result<std::num::NonZeroUsize> {
    let capacity = [
        encoder["n_positions"].as_u64(),
        encoder["max_position_embeddings"].as_u64(),
        tokenizer.and_then(|cfg| cfg["model_max_length"].as_u64()),
    ]
    .into_iter()
    .flatten()
    .fold(limit as u64, u64::min);
    std::num::NonZeroUsize::new(capacity as usize).context("empty T5 text context")
}

fn t5_control(workflow: WorkflowBuilder, default: usize) -> Result<WorkflowBuilder> {
    Ok(workflow.application_control(
        "t5_tokens",
        "t5_tokens",
        contract("int64", &[])?,
        nxrt_metadata::RuntimeInputRole::TextSequenceLength,
        LiteralValue::Scalar(ScalarValue::Integer(i64::try_from(default)?)),
    ))
}

/// Bind and bound the variable-length tower before the seeded latent allocation.
fn flow_text_inputs(
    mut workflow: WorkflowBuilder,
    o: &TokenPipelineOptions,
    dynamic: bool,
    text_default: Option<usize>,
    stages: &mut Vec<Stage>,
) -> Result<WorkflowBuilder> {
    let Some(length) = o.t5_tokens.map(|v| v.get()) else {
        return Ok(workflow);
    };
    let mut ids = contract("int64", &[if dynamic { 1 } else { o.batch }, length])?;
    if dynamic && text_default.is_none() {
        ids.shape[1] = TensorDimension::Symbol("text_tokens".into());
    }
    workflow = workflow.application_input("input_ids_2", "input_ids_2", ids);
    let mut feeds = vec![("input_ids", "input_ids_2")];
    let mut outputs = vec![
        ("tokens", "text_tokens"),
        ("mask", "t5_mask"),
        ("text_length", "text_length"),
    ];
    if let Some(default) = text_default {
        workflow = t5_control(workflow, default)?;
        feeds.push(("length", "t5_tokens"));
    }
    if o.guidance_scale.is_some() {
        feeds.push(("guidance_scale", "guidance_scale"));
        outputs.push(("guidance", "embedding_scale"));
    }
    // validate_t5 checks the trailing EOS template and ID at export.
    stages.push(Stage::policy(
        "flow_text",
        nxrt_mobius::models::diffusion::policy::flow_text(
            o.graph_limits,
            length,
            text_default.map(|_| crate::tokenizer::T5_EOS),
            o.guidance_scale.is_some(),
        )?,
    ));
    Ok(workflow.step(invoke("flow_text", feeds, outputs)))
}

struct TextConditioning {
    layout: Option<PromptLayout>,
    rows: usize,
    image: Option<[usize; 4]>,
    zero_omitted: bool,
}

fn conditioning_rows(g: &mut GraphBuilder) -> Result<GraphValue> {
    let rows = g.symbol("conditioning_rows")?;
    Ok(g.input("conditioning_rows", DataType::Int64, vec![rows])?)
}

fn gather_rows(g: &mut GraphBuilder, data: &GraphValue, rows: &GraphValue) -> Result<GraphValue> {
    Ok(g.ops().onnx("Gather", &[data.into(), rows.into()], &[])?)
}

/// Build the request-local encoders once and return the invocation used in each iteration.
fn clip_towers(
    root: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    limits: GraphLimits,
    xl: bool,
    rows: usize,
) -> Result<(
    Stage,
    Option<onnx_transformers_importer::ImportedClipText>,
    usize,
)> {
    let text_options = || ImportOptions {
        graph_limits: limits,
        context_limit: None,
    };
    let tower = |folder: &str| {
        import_clip_text_conditioning(
            &root.join(folder),
            admission.clone(),
            text_options(),
            xl.then_some(std::num::NonZeroUsize::MIN),
        )
    };
    let encoder = tower("text_encoder")?;
    let second = xl.then(|| tower("text_encoder_2")).transpose()?;
    let seq = encoder.max_sequence_length;
    ensure!(
        encoder.projected_width.is_none(),
        "expected a non-projected CLIP text encoder"
    );

    let tokens = rows.checked_mul(seq).context("token shape overflow")?;
    ensure!(
        tokens <= MAX_TEXT_TOKENS,
        "token batch exceeds the reference profile"
    );
    let clip = Stage {
        name: "clip",
        graph: encoder.graph,
        weights: encoder.weights,
    };
    Ok((clip, second, seq))
}

fn clip_context(
    i: &Inventory,
    seq: usize,
    limits: GraphLimits,
    projection: Option<usize>,
    dynamic: bool,
    zero_omitted: bool,
) -> Result<Graph> {
    let f = DataType::Float32;
    if i.pipeline != Pipeline::StableDiffusionXLPipeline {
        let mut join = GraphBuilder::new(limits);
        let map = conditioning_rows(&mut join)?;
        let rows = join.symbol("rows")?;
        let width = usize::try_from(i.components[&Role::TextEncoder].dimension("hidden_size")?)?;
        let encoded = join.input("encoded", f, vec![rows, seq.into(), width.into()])?;
        let context = gather_rows(&mut join, &encoded, &map)?;
        join.output("context", &context)?;
        return Ok(join.finish()?);
    }
    let mut join = GraphBuilder::new(limits);
    let row_dim = join.symbol("rows")?;
    let mut input = |name: &str, role: Role| -> Result<_> {
        let width = usize::try_from(i.components[&role].dimension("hidden_size")?)?;
        Ok(join.input(name, f, vec![row_dim, seq.into(), width.into()])?)
    };
    let a = input("first", Role::TextEncoder)?;
    let b = input("second", Role::SecondTextEncoder)?;
    let context = join.ops().onnx(
        "Concat",
        &[(&a).into(), (&b).into()],
        &[("axis", Attribute::Int(2))],
    )?;

    let context = if let Some(width) = projection {
        let pooled = join.input("projection", f, vec![row_dim, width.into()])?;
        let (context, pooled) = if dynamic {
            let map = conditioning_rows(&mut join)?;
            (
                gather_rows(&mut join, &context, &map)?,
                gather_rows(&mut join, &pooled, &map)?,
            )
        } else {
            (context, pooled)
        };
        let (context, pooled) = if zero_omitted {
            let batch = join.input("batch", DataType::Int64, vec![])?;
            let present = join.input("present", DataType::Bool, vec![])?;
            nxrt_mobius::models::diffusion::policy::mask_negative_conditioning(
                &mut join.ops(),
                &present,
                &context,
                &pooled,
                &batch,
            )?
        } else {
            (context, pooled)
        };
        join.output("pooled", &pooled)?;
        context
    } else {
        context
    };
    join.output("context", &context)?;
    Ok(join.finish()?)
}
fn conditioning(
    prefix: WorkflowBuilder,
    root: &Path,
    i: &Inventory,
    o: &TokenPipelineOptions,
    admission: Arc<dyn ExternalMappingAdmission>,
    TextConditioning {
        layout,
        rows,
        image,
        zero_omitted,
    }: TextConditioning,
    stages: &mut Vec<Stage>,
) -> Result<(WorkflowBuilder, Stage, WorkflowStep)> {
    let xl = i.pipeline == Pipeline::StableDiffusionXLPipeline;
    let limits = o.graph_limits;
    let (clip, second, seq) = clip_towers(root, admission.clone(), limits, xl, rows)?;
    let tokens = rows * seq;
    let t5 = o
        .t5_tokens
        .map(|length| {
            onnx_transformers_importer::import_t5_encoder_checkpoint(
                &root.join("text_encoder_2"),
                admission.clone(),
                ImportOptions {
                    graph_limits: limits,
                    context_limit: Some(length),
                },
            )
        })
        .transpose()?;
    let mut ids_contract = contract("int64", &[rows, seq])?;
    if layout.is_some() {
        ids_contract.shape[0] = TensorDimension::Symbol("prompt_rows".into());
    }
    let mut workflow = prefix.application_input("input_ids", "input_ids", ids_contract.clone());
    if layout.is_none() {
        workflow = workflow.literal_input(
            "mask",
            contract("int64", &[rows, seq])?,
            LiteralValue::Elements(vec![ScalarValue::Integer(1); tokens]),
        );
    }
    let (ids, mask, ids2, geometry) = if let Some(layout) = layout {
        let mut feeds = vec![("ids", "input_ids"), ("batch", "actual_batch")];
        let mut results = vec![
            ("tokens", "clip_ids"),
            ("attention", "clip_mask"),
            ("conditioning_rows", "conditioning_rows"),
        ];
        if matches!(layout, PromptLayout::NegativeFirst) {
            feeds.push(("scale", "guidance_scale"));
            results.push(("enabled", "cfg_enabled"));
        }
        if xl {
            feeds.extend([("ids_2", "input_ids_2"), ("time_ids", "geometry")]);
            results.extend([("tokens_2", "clip_ids_2"), ("geometry", "clip_geometry")]);
        }
        use nxrt_mobius::models::diffusion::policy;
        let selection = if xl && zero_omitted {
            feeds.push(("negative_present", "negative_present"));
            policy::optional_negative_rows(limits, xl)?
        } else {
            policy::guidance_rows(limits, xl, layout)?
        };
        stages.push(Stage::policy("guidance_rows", selection));
        workflow = workflow.step(invoke("guidance_rows", feeds, results));
        ("clip_ids", "clip_mask", "clip_ids_2", "clip_geometry")
    } else {
        ("input_ids", "mask", "input_ids_2", "geometry")
    };
    let first_ids = [("input_ids", ids), ("attention_mask", mask)];
    let mut inputs = BTreeMap::from([
        ("sample".into(), "sample".into()),
        ("timestep".into(), "time".into()),
        ("encoder_hidden_states".into(), "context".into()),
    ]);
    if let Some(t5) = t5 {
        let length = t5.encoder.max_sequence_length;
        ensure!(
            Some(length) == o.t5_tokens.map(|v| v.get()),
            "T5 encoder context shorter than requested"
        );
        let output = t5.encoder.output_name;
        stages.push(Stage {
            name: "t5",
            graph: t5.encoder.graph,
            weights: t5.encoder_weights,
        });
        if o.guidance_scale.is_some() {
            inputs.insert("guidance".into(), "embedding_scale".into());
        }
        workflow = workflow
            .step(invoke(
                "clip",
                first_ids,
                [
                    ("last_hidden_state", "clip_rows"),
                    ("pooler_output", "pooled"),
                ],
            ))
            .step(invoke(
                "t5",
                [("input_ids", "text_tokens"), ("attention_mask", "t5_mask")],
                [(output.as_str(), "context")],
            ));
        inputs.insert("pooled_projections".into(), "pooled".into());
        if image.is_none() {
            inputs.insert("cos".into(), "rotary_cos".into());
            inputs.insert("sin".into(), "rotary_sin".into());
        }
    } else if let Some(second) = second {
        ensure!(
            seq == second.max_sequence_length && second.projected_width.is_some(),
            "SDXL needs matching CLIP sequence lengths and a projected second tower"
        );
        let mut join_inputs = vec![("first", "first_rows"), ("second", "second_rows")];
        let mut join_outputs = vec![("context", "context")];
        let mut pooled_output = "pooled";
        let project = zero_omitted || layout.is_some();
        if project {
            pooled_output = "projection_rows";
            join_inputs.push(("projection", pooled_output));
            join_outputs.push(("pooled", "pooled"));
            if layout.is_some() {
                join_inputs.push(("conditioning_rows", "conditioning_rows"));
            }
            if zero_omitted {
                workflow = workflow.runtime_input(
                    "negative_present",
                    nxrt_metadata::RuntimeInputRole::NegativePromptPresent,
                    contract("bool", &[])?,
                );
                if layout.is_none() {
                    workflow = workflow.literal_input(
                        "actual_batch",
                        contract("int64", &[])?,
                        LiteralValue::Scalar(ScalarValue::Integer(i64::try_from(o.batch)?)),
                    );
                }
                join_inputs.extend([("batch", "actual_batch"), ("present", "negative_present")]);
            }
        }
        let join = clip_context(
            i,
            seq,
            limits,
            second.projected_width.filter(|_| project),
            layout.is_some(),
            zero_omitted,
        )?;
        stages.push(Stage {
            name: "clip2",
            graph: second.graph,
            weights: second.weights,
        });
        stages.push(Stage::policy("join_text", join));
        if let Some(image) = image {
            let size = [image[2], image[3], 0, 0, image[2], image[3]];
            workflow = workflow.literal_input(
                "geometry",
                contract("float32", &[rows, 6])?,
                LiteralValue::Elements(
                    (0..rows)
                        .flat_map(|_| size.map(|n| ScalarValue::Float(n as f64)))
                        .collect(),
                ),
            );
        }
        workflow = workflow
            .application_input("input_ids_2", "input_ids_2", ids_contract)
            .step(invoke("clip", first_ids, [("hidden_states", "first_rows")]))
            .step(invoke(
                "clip2",
                [("input_ids", ids2), ("attention_mask", mask)],
                [
                    ("hidden_states", "second_rows"),
                    ("text_embeds", pooled_output),
                ],
            ))
            .step(invoke("join_text", join_inputs, join_outputs));
        inputs.insert("text_embeds".into(), "pooled".into());
        inputs.insert("time_ids".into(), geometry.into());
    } else if layout.is_some() {
        stages.push(Stage::policy(
            "join_text",
            clip_context(i, seq, limits, None, true, false)?,
        ));
        workflow = workflow
            .step(invoke(
                "clip",
                first_ids,
                [
                    ("last_hidden_state", "clip_context"),
                    ("pooler_output", "pooled"),
                ],
            ))
            .step(invoke(
                "join_text",
                [
                    ("encoded", "clip_context"),
                    ("conditioning_rows", "conditioning_rows"),
                ],
                [("context", "context")],
            ));
    } else {
        workflow = workflow.step(invoke(
            "clip",
            first_ids,
            [
                ("last_hidden_state", "context"),
                ("pooler_output", "pooled"),
            ],
        ));
    }
    let prediction = WorkflowStep::Invoke {
        component: if o.t5_tokens.is_some() {
            "transformer"
        } else {
            "unet"
        }
        .into(),
        inputs,
        outputs: BTreeMap::from([("noise_pred".into(), "prediction".into())]),
        state_groups: Default::default(),
    };
    Ok((workflow, clip, prediction))
}

mod audio;
mod sampling;
pub use audio::{
    import_ace_step_from_embeddings, import_ace_step_from_tokens, import_conditioned_ace_step,
    import_conditioned_stable_audio, import_oobleck_decoder, import_seeded_ace_step,
};
mod noise;

fn register_stages(
    mut workflow: WorkflowBuilder,
    primary: Stage,
    stages: impl IntoIterator<Item = Stage>,
) -> Result<(WorkflowBuilder, ModelAssembly<WeightStore>)> {
    workflow = workflow.onnx_component(
        primary.name,
        format!("{}.onnx", primary.name),
        primary.ports()?,
    );
    let mut model = ModelAssembly::new(
        primary.name,
        ComponentArtifact::from_graph(primary.graph),
        primary.weights,
    );
    for stage in stages {
        workflow =
            workflow.onnx_component(stage.name, format!("{}.onnx", stage.name), stage.ports()?);
        model = model.component(
            stage.name,
            ComponentArtifact::from_graph(stage.graph),
            stage.weights,
        )?;
    }
    Ok((workflow, model))
}

fn image_expansion(
    vae: &Component,
    max_pixels: usize,
    [images, h, w]: [usize; 3],
) -> Result<usize> {
    let levels = vae.config["block_out_channels"]
        .as_array()
        .context("missing VAE resolutions")?
        .len();
    ensure!(
        (1..=16).contains(&levels),
        "expected 1 to 16 VAE resolutions"
    );
    let expansion = 1usize << (levels - 1);
    check_pixels([images, h, w], expansion, max_pixels)?;
    Ok(expansion)
}
fn check_pixels([images, h, w]: [usize; 3], expansion: usize, max_pixels: usize) -> Result<()> {
    let pixels = [images, h, w, expansion, expansion]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .context("output pixel count overflow")?;
    ensure!(
        pixels > 0 && pixels <= max_pixels && pixels <= isize::MAX as usize / 12,
        "requested {pixels} output pixels exceeds the image budget or has invalid geometry"
    );
    Ok(())
}

mod image_flow;
mod spatial;
mod unet;

pub use image_flow::{import_conditioned_image_flow, import_conditioned_patch};
pub(super) mod pixel;
pub(super) mod video;
fn select_output_frames(
    request: WorkflowBuilder,
    stages: &mut Vec<Stage>,
    limits: GraphLimits,
    capacity: usize,
    batched: bool,
) -> Result<WorkflowBuilder> {
    stages.push(Stage::policy(
        "frame_selection",
        nxrt_mobius::models::diffusion::policy::frame_selection(limits, capacity, batched)?,
    ));
    let mut feeds = vec![
        ("frames", "actual_batch"),
        ("count", "requested_frames"),
        ("present", "output_frames_present"),
    ];
    let request = if batched {
        feeds.push(("decode_batch_size", "decode_batch_size"));
        request.application_input_with_default(
            "decode_batch_size",
            "decode_batch_size",
            contract("int64", &[])?,
            LiteralValue::Scalar(ScalarValue::Integer(1)),
        )
    } else {
        request
    };
    Ok(request
        .optional_application_input(
            "output_frames",
            "output_frames",
            contract("int64", &[])?,
            "output_frames_present",
        )
        .step(choose(
            "output_frames_present",
            vec![],
            vec![],
            [("requested_frames", "output_frames", "actual_batch")],
        ))
        .step(invoke(
            "frame_selection",
            feeds,
            [
                ("selected", "selected_frames"),
                ("iterations", "decode_count"),
                ("subset", "decode_subset"),
            ],
        )))
}

fn scheduled(
    wf: WorkflowBuilder,
    default_steps: usize,
    grid: &nxrt_mobius::models::diffusion::policy::schedule::Grid,
    profile: Option<ImageGeometry>,
    strength: Option<f64>,
    component: &'static str,
) -> Result<WorkflowBuilder> {
    let mut inputs = vec![("steps", "steps")];
    let wf = if let Some(default) = strength {
        inputs.push(("strength", "strength"));
        wf.application_input_with_default(
            "strength",
            "strength",
            contract("float32", &[])?,
            LiteralValue::Scalar(ScalarValue::Float(default)),
        )
    } else {
        wf
    };
    if grid.uses_latent_shape() || profile.is_some() {
        inputs.push((
            "latent",
            if strength.is_some() {
                "edit_noise"
            } else {
                "initial_noise"
            },
        ));
    }
    let mut outputs = vec![
        ("rows", "schedule"),
        ("evaluations", "count"),
        ("sigma", "sigma"),
        ("source_gain", "source_gain"),
        ("noise_gain", "noise_gain"),
    ];
    if let Some(image) = profile {
        inputs.extend([
            ("height", "requested_height"),
            ("width", "requested_width"),
            ("height_present", "height_present"),
            ("width_present", "width_present"),
        ]);
        if image.batch.dynamic() {
            inputs.extend([
                ("batch", "requested_batch"),
                ("batch_present", "batch_present"),
            ]);
            outputs.push(("actual_batch", "actual_batch"));
        }
        if image.time_id_rows.is_some() {
            outputs.push(("time_ids", "geometry"));
        }
    }
    Ok(step_control(wf, default_steps)?.step(invoke(component, inputs, outputs)))
}

// Keep intermediates local to each arm. Only the declared results cross
// the branch, including schedule rows needed by multistep solvers.
fn choose(
    predicate: &str,
    yes: Vec<WorkflowStep>,
    no: Vec<WorkflowStep>,
    results: impl IntoIterator<Item = (&'static str, &'static str, &'static str)>,
) -> WorkflowStep {
    WorkflowStep::Branch {
        predicate: predicate.into(),
        cases: BTreeMap::from([
            ("true".into(), WorkflowStep::Sequence { steps: yes }),
            ("false".into(), WorkflowStep::Sequence { steps: no }),
        ]),
        default: None,
        outputs: results
            .into_iter()
            .map(|(out, a, b)| {
                (
                    out.into(),
                    nxrt_metadata::WorkflowBranchOutput {
                        cases: BTreeMap::from([
                            ("true".into(), a.into()),
                            ("false".into(), b.into()),
                        ]),
                        default: None,
                    },
                )
            })
            .collect(),
    }
}

fn guidance_control(wf: WorkflowBuilder, scale: f32) -> Result<WorkflowBuilder> {
    Ok(wf.application_control(
        "guidance_scale",
        "guidance_scale",
        contract("float32", &[])?,
        nxrt_metadata::RuntimeInputRole::GuidanceScale,
        LiteralValue::Scalar(ScalarValue::Float(scale.into())),
    ))
}

fn prepare(name: &str) -> WorkflowStep {
    invoke(
        name,
        [
            ("state", "state"),
            ("schedule", "schedule"),
            ("step", "index"),
        ],
        [("sample", "sample"), ("timestep", "time")],
    )
}

fn solve(base: &str, estimate: &str) -> WorkflowStep {
    invoke(
        "solver",
        [
            ("state", base),
            ("estimate", estimate),
            ("step", "index"),
            ("schedule", "schedule"),
        ],
        [("next_state", "updated")],
    )
}

fn guided_prediction(
    prepare: WorkflowStep,
    prediction: impl IntoIterator<Item = WorkflowStep>,
    positive: Option<WorkflowStep>,
    scale: &str,
    exports: impl IntoIterator<Item = (&'static str, &'static str, &'static str)>,
) -> (Vec<WorkflowStep>, &'static str) {
    let combine = invoke(
        "guidance",
        [("prediction", "prediction"), ("guidance_scale", scale)],
        [("estimate", "guided")],
    );
    let mut guided = vec![prepare];
    guided.extend(prediction);
    let Some(single) = positive else {
        guided.push(combine);
        return (guided, "guided");
    };
    let plain = std::iter::once(single)
        .chain(guided[1..].iter().cloned())
        .collect();
    guided.push(combine);
    let results = std::iter::once(("selected_estimate", "guided", "prediction")).chain(exports);
    (
        vec![choose("cfg_enabled", guided, plain, results)],
        "selected_estimate",
    )
}

fn step_control(wf: WorkflowBuilder, default_steps: usize) -> Result<WorkflowBuilder> {
    Ok(wf
        .application_control(
            "steps",
            "steps",
            contract("int64", &[])?,
            nxrt_metadata::RuntimeInputRole::MaxIterations,
            LiteralValue::Scalar(ScalarValue::Integer(i64::try_from(default_steps)?)),
        )
        .literal_input(
            "repeat",
            contract("bool", &[])?,
            LiteralValue::Scalar(ScalarValue::Bool(true)),
        ))
}
fn state_cell(contract: TensorContract, initial: &str) -> nxrt_metadata::WorkflowStateCell {
    nxrt_metadata::WorkflowStateCell {
        contract,
        class: Default::default(),
        scope: nxrt_metadata::WorkflowStateScope::Invocation,
        initializer: initial.into(),
        recurrence: nxrt_metadata::ShapeRecurrence::Invariant,
        management: Default::default(),
        release_boundary: None,
        service_group: None,
        session: None,
    }
}
fn sampling_loop(body: Vec<WorkflowStep>, carried: Vec<WorkflowCarry>) -> Result<WorkflowStep> {
    counted_loop(body, carried, "count", "index")
}

fn counted_loop(
    body: Vec<WorkflowStep>,
    carried: Vec<WorkflowCarry>,
    count: &str,
    index: &str,
) -> Result<WorkflowStep> {
    Ok(WorkflowStep::Loop {
        setup: vec![],
        steps: body,
        continue_when: "repeat".into(),
        max_iterations: count.into(),
        termination: Default::default(),
        iteration: Some(Box::new(WorkflowLoopIteration {
            locality_group: None,
            value: index.into(),
            contract: contract("int64", &[])?,
        })),
        carried,
        carried_groups: vec![],
    })
}

impl ComponentGraph {
    /// Package a standalone transformer invocation. The caller supplies the
    /// graph inputs by name and owns the scheduler and any surrounding codecs.
    pub fn into_transformer(self) -> Result<ModelArtifact<WeightStore>> {
        self.standalone("transformer")
    }
    /// Package one decoder invocation under the standard VAE component name.
    pub fn into_video_decoder(self) -> Result<ModelArtifact<WeightStore>> {
        self.standalone("vae")
    }
    fn standalone(self, name: &'static str) -> Result<ModelArtifact<WeightStore>> {
        let stage = Stage::learned(name, self)?;
        let ports = stage.ports()?;
        let (mut wf, model) = register_stages(WorkflowBuilder::new(), stage, [])?;
        let mut inputs = BTreeMap::new();
        for (name, port) in ports.inputs {
            wf = wf.application_input(name.clone(), name.clone(), port);
            inputs.insert(name.clone(), name);
        }
        let outputs = ports
            .outputs
            .keys()
            .map(|k| (k.clone(), format!("prediction_{k}")))
            .collect();
        wf = wf.step(WorkflowStep::Invoke {
            component: name.into(),
            inputs,
            outputs,
            state_groups: Default::default(),
        });
        for (name, port) in ports.outputs {
            wf = wf.output(name.clone(), WorkflowOutputRole::Tensor, port);
            wf = wf.emit(
                name.clone(),
                format!("prediction_{name}"),
                WorkflowEmitMode::Replace,
            );
        }
        Ok(model
            .metadata(MetadataBuilder::new().workflow(wf.build()?).build()?)?
            .finish()?)
    }
}
