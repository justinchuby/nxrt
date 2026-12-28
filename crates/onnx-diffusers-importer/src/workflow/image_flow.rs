//! Prompts or precomputed text states to RGB for spatial flow transformers.
use super::*;
mod text;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    _class_name: String,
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

/// Build a fixed latent grid with request-time seed or noise, prompt states and steps.
/// With guidance, supply negatives followed by positives for each conditioning input.
pub fn import_conditioned_image_flow(
    root: &Path,
    text_tokens: usize,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    assemble(root, Some(text_tokens), admission, o)
}

pub(super) fn assemble(
    root: &Path,
    text_tokens: Option<usize>,
    admission: Arc<dyn ExternalMappingAdmission>,
    mut o: TokenPipelineOptions,
) -> Result<ModelArtifact<WeightStore>> {
    ensure!(
        matches!(o.noise, NoiseInput::Supplied) && (text_tokens.is_none() || o.t5_tokens.is_none()),
        "supply a seed or latent noise and explicit text states"
    );
    ensure!(
        (1..=10000).contains(&o.steps)
            && text_tokens.is_none_or(|n| (1..=MAX_TEXT_TOKENS).contains(&n)),
        "invalid flow steps or caption length"
    );
    let cfg = o.config_limits;
    let index: Index = read_json(&root.join("model_index.json"), cfg)?;
    let (class, sd3) = match index._class_name.as_str() {
        "StableDiffusion3Pipeline" => ("SD3Transformer2DModel", true),
        "AuraFlowPipeline" => ("AuraFlowTransformer2DModel", false),
        name => bail!("unsupported conditioned flow pipeline {name}"),
    };
    let read = |dir: &str, role, declaration, name: &str| {
        let class = recipe::declared_class(dir, declaration, "diffusers", &[name])?;
        Component::read(root.join(dir), role, class, cfg)
    };
    let model = read(
        "transformer",
        Role::Denoiser,
        index.transformer.clone(),
        class,
    )?;
    let vae = read("vae", Role::Autoencoder, index.vae.clone(), "AutoencoderKL")?;
    let scheduler = read(
        "scheduler",
        Role::Scheduler,
        index.scheduler.clone(),
        "FlowMatchEulerDiscreteScheduler",
    )?;
    let grid = scheduler.training_flow(!sd3)?;
    let dim = |key| usize::try_from(model.dimension(key)?).context("flow dimension exceeds usize");
    let patch = dim("patch_size")?;
    let channels = dim("in_channels")?;
    if !model.config["out_channels"].is_null() {
        ensure!(
            dim("out_channels")? == channels,
            "flow output channels must match the latent"
        );
    }
    if text_tokens.is_none() {
        let size = dim("sample_size")?;
        o.latent_height.get_or_insert(size);
        o.latent_width.get_or_insert(size);
    }
    let batch = o.batch;
    let height = o.latent_height.context("missing latent height")?;
    let width = o.latent_width.context("missing latent width")?;
    ensure!(
        height.is_multiple_of(patch) && width.is_multiple_of(patch),
        "latent grid must divide into complete patches"
    );
    let factor = image_expansion(&vae, &o, height, width)?;
    let image = [batch, 3, height * factor, width * factor];
    let latent = [batch, channels, height, width];
    let shape = LatentShape::Spatial {
        batch,
        channels,
        height,
        width,
    };
    let limits = o.graph_limits;
    let f = DataType::Float32;
    let guided = o.guidance_scale.is_some();
    let (mut wf, draw) = noise::latents(o.noise, limits, latent)?;
    let mut stages = vec![
        draw,
        Stage::policy("prepare", shape.prepare(limits, guided, f)?),
        Stage::policy("solver", shape.solver(limits, f)?),
    ];
    if let Some(scale) = o.guidance_scale {
        ensure!(scale.is_finite(), "expected finite guidance");
        wf = guidance_control(wf, scale)?;
        stages.push(Stage::policy("guidance", shape.guidance(limits, f)?));
    }
    wf = scheduled(wf, o.steps, &grid, None, None, "sampling_grid")?;
    stages.push(Stage::policy("sampling_grid", grid.build(limits, None)?));
    let (text_tokens, assets) = if let Some(tokens) = text_tokens {
        (tokens, None)
    } else {
        let text = text::encode(root, &index, &model, &o, admission.clone(), wf, &mut stages)?;
        wf = text.workflow;
        (text.tokens, Some(text.assets))
    };
    let geometry = FlowGeometry {
        batch: batch
            .checked_mul(if guided { 2 } else { 1 })
            .context("guidance batch overflow")?,
        text_tokens,
        rows: height / patch,
        columns: width / patch,
    };
    let build = if sd3 {
        crate::flow::sd3::prediction
    } else {
        crate::flow::aura::prediction
    };
    let component = build(&model, geometry, o.weight_limits, limits, admission.clone())?;
    let primary = Stage::learned("transformer", component)?;
    let mut feeds = vec![("sample", "sample"), ("timestep", "time")];
    for (name, port) in primary.ports()?.inputs {
        let input = match name.as_str() {
            "sample" | "timestep" => continue,
            "encoder_hidden_states" => "encoder_hidden_states",
            "pooled_projections" => "pooled_projections",
            _ => bail!("unsupported flow conditioning {name}"),
        };
        if assets.is_none() {
            wf = wf.application_input(input, input, port);
        }
        feeds.push((input, input));
    }
    let (decoder, _) = crate::vae::Codec {
        source: &vae,
        channels,
        default_scale: None,
        fixed_grid: Some([batch, height, width]),
        default_shift: (!sd3).then_some(0.),
    }
    .build(None, o.weight_limits, limits, admission, false, Some(f))?;
    ensure!(
        sd3 || decoder.shift_factor == 0.,
        "AuraFlow requires unshifted VAE latents"
    );
    stages.extend([
        Stage::learned("vae", decoder.component)?,
        transform(
            "normalize",
            limits,
            &latent,
            decoder.scaling_factor.recip(),
            decoder.shift_factor,
            false,
        )?,
        transform("pixels", limits, &image, 0.5, 0.5, true)?,
    ]);
    let (wf, model) = register_stages(wf, primary, stages)?;
    let prediction = invoke("transformer", feeds, [("noise_pred", "prediction")]);
    let wf = wf
        .state(
            "state",
            state_cell(contract("float32", &latent)?, "initial_noise"),
        )
        .output_raw("image", rgb_output(contract("float32", &image)?, false))
        .step(first_order_loop(
            prediction,
            guided.then_some(if assets.is_some() {
                "effective_scale"
            } else {
                "guidance_scale"
            }),
        )?)
        .step(invoke("normalize", [("x", "state")], [("y", "latent")]))
        .step(invoke("vae", [("latent", "latent")], [("image", "raw")]))
        .step(invoke("pixels", [("x", "raw")], [("y", "rgb")]))
        .emit("image", "rgb", WorkflowEmitMode::Replace);
    finish_image(model, MetadataBuilder::new().workflow(wf.build()?), assets)
}
