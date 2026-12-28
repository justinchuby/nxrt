//! Direct pixel diffusion, without a latent codec or a text tower.
use super::*;

pub struct PixelOptions {
    pub steps: usize,
    pub batch: usize,
    pub max_pixels: usize,
    pub config_limits: Limits,
    pub weight_limits: WeightLimits,
    pub graph_limits: GraphLimits,
}

/// Deterministic DDIM with a UINT64 seed or supplied standard normal NCHW noise.
pub fn import_ddim(
    root: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    o: PixelOptions,
) -> Result<ModelArtifact<WeightStore>> {
    let (unet, solver) = read_unet_pair(
        root,
        o.config_limits,
        "DDIMPipeline",
        "UNet2DModel",
        "DDIMScheduler",
    )?;
    let [height, width] = [0, 1].map(|axis| sample_axis(&unet, axis));
    let (height, width) = height
        .zip(width)
        .context("expected positive UNet sample_size or [height, width]")?;
    let pixels = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(o.batch))
        .context("DDIM pixel count overflow")?;
    ensure!(
        pixels > 0 && pixels <= o.max_pixels && pixels <= isize::MAX as usize / 12,
        "DDIM batch requests {pixels} pixels, expected 1 to {} within addressable memory",
        o.max_pixels
    );
    let schedule = solver.sampling_grid(o.steps)?;
    let shape = LatentShape::Spatial {
        batch: o.batch,
        channels: 3,
        height,
        width,
    };
    let dims = [o.batch, 3, height, width];
    let limits = o.graph_limits;
    let (model, patch) =
        crate::unet::pixel(&unet, [height, width], o.weight_limits, limits, admission)?;
    let f = model
        .graph
        .value(model.graph.inputs()[0])
        .tensor_dtype()
        .context("missing UNet sample type")?;
    let primary = Stage::learned("unet", model)?;
    let profile = ImageGeometry {
        batch: ImageBatch::Unconditional,
        channels: 3,
        patch,
        expansion: 1,
        max_pixels: o.max_pixels,
        max_side: None,
        time_id_rows: None,
    };
    let mut stages = vec![Stage::policy("draw_noise", profile.draw(limits)?)];
    let wf = noise::spatial(
        WorkflowBuilder::new(),
        limits,
        dims,
        profile,
        None,
        &mut stages,
    )?;
    let wf = scheduled(wf, o.steps, &schedule, Some(profile), None, "sampling_grid")?;
    stages.extend([
        Stage::policy(
            "sampling_grid",
            schedule.build_with_geometry(limits, None, Some(profile))?,
        ),
        Stage::policy("prepare", shape.prepare(limits, false, f)?),
        Stage::policy("solver", shape.solver(limits, f)?),
        transform("pixels", limits, &dims, 0.5, 0.5, true)?,
    ]);
    let port = spatial_contract(&dims, "latent", true)?;
    let wf = wf
        .state("state", state_cell(port.clone(), "initial_noise"))
        .output_raw("image", rgb_output(port, false));
    let (wf, model) = register_stages(wf, primary, stages)?;
    let body = vec![
        invoke(
            "prepare",
            [
                ("state", "state"),
                ("schedule", "schedule"),
                ("step", "index"),
            ],
            [("sample", "sample"), ("timestep", "time")],
        ),
        invoke(
            "unet",
            [("sample", "sample"), ("timestep", "time")],
            [("noise_pred", "prediction")],
        ),
        invoke(
            "solver",
            [
                ("state", "state"),
                ("estimate", "prediction"),
                ("schedule", "schedule"),
                ("step", "index"),
            ],
            [("next_state", "updated")],
        ),
    ];
    let carry = WorkflowCarry {
        cell: "state".into(),
        initial: Some("initial_noise".into()),
        next: "updated".into(),
    };
    let wf = wf
        .step(sampling_loop(body, vec![carry])?)
        .step(invoke("pixels", [("x", "state")], [("y", "rgb")]))
        .emit("image", "rgb", WorkflowEmitMode::Replace);
    Ok(model
        .metadata(MetadataBuilder::new().workflow(wf.build()?).build()?)?
        .finish()?)
}
