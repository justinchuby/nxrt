//! Direct pixel diffusion, without a latent codec or a text tower.
use super::sampling::{self, Sampling, bind};
use super::*;
use nxrt_metadata::program::{Dim, Mode, builder::DocumentBuilder, resolve::ResolvedPackage};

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
) -> Result<ModelArtifact<WeightStore, ResolvedPackage>> {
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
    let step = schedule.step(shape);
    let stages = [
        sampling::index_stage(limits)?,
        Stage::policy("draw_noise", profile.draw(limits)?),
        Stage::policy(
            "sampling_grid",
            schedule.build_with_geometry(limits, None, Some(profile))?,
        ),
        Stage::policy("prepare", step.prepare(limits, false, f, false)?),
        Stage::policy("solver", step.solver(limits, f)?),
        transform("pixels", limits, &dims, 0.5, 0.5, true)?,
    ];
    let mut doc = DocumentBuilder::new();
    let (model, parts) = sampling::register(&mut doc, primary, stages)?;
    let shape = vec![
        Dim::Symbol("batch_size".into()),
        Dim::Fixed(3),
        Dim::Symbol("rows".into()),
        Dim::Symbol("columns".into()),
    ];
    let axes = [
        ("batch", "batch_present", i64::try_from(o.batch)?),
        ("height", "height_present", i64::try_from(height)?),
        ("width", "width_present", i64::try_from(width)?),
    ];
    let steps = i64::try_from(o.steps)?;
    doc.default_program("seeded")?;
    for entry in ["seeded", "supplied"] {
        doc.program(entry, |body| {
            body.output("image", sampling::result(shape.clone()))?;
            let Sampling {
                initial,
                mut grid,
                repeat,
            } = sampling::inputs(body, &parts["draw_noise"], entry, steps, &shape, &axes)?;
            grid.insert("latent".into(), initial.clone());
            let schedule = body.invoke(
                &parts["sampling_grid"],
                grid,
                [
                    "rows",
                    "evaluations",
                    "sigma",
                    "source_gain",
                    "noise_gain",
                    "actual_batch",
                ]
                .map(String::from),
            )?;
            let rows = &schedule["rows"];
            let final_state = body.repeat_indexed(
                &schedule["evaluations"],
                &repeat,
                bind([("state", &initial)]),
                |body, carry, index| {
                    let step = body.invoke(
                        &parts["index"],
                        bind([("iteration", index)]),
                        ["step".into()],
                    )?;
                    let index = &step["step"];
                    let state = &carry["state"];
                    let sample = body.invoke(
                        &parts["prepare"],
                        bind([("state", state), ("schedule", rows), ("step", index)]),
                        ["sample".into(), "timestep".into()],
                    )?;
                    let noise = body.invoke(
                        &parts["unet"],
                        bind([
                            ("sample", &sample["sample"]),
                            ("timestep", &sample["timestep"]),
                        ]),
                        ["noise_pred".into()],
                    )?;
                    let updated = body.invoke(
                        &parts["solver"],
                        bind([
                            ("state", state),
                            ("estimate", &noise["noise_pred"]),
                            ("step", index),
                            ("schedule", rows),
                        ]),
                        ["next_state".into()],
                    )?;
                    Ok(bind([("state", &updated["next_state"])]))
                },
            )?;
            let image = body.invoke(
                &parts["pixels"],
                bind([("x", &final_state["state"])]),
                ["y".into()],
            )?;
            body.emit("image", &image["y"], Mode::Replace, None)
        })?;
        let source = if entry == "seeded" { "seed" } else { "noise" };
        doc.project(
            entry,
            entry,
            [source, "batch", "width", "height", "steps"].map(|name| (name, name)),
            [("rgb_nchw_01", "image")],
        )?;
    }
    Ok(model.finish_program(doc.finish(Default::default())?)?)
}
