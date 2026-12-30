//! Mask-conditioned UNets have one RGB request program and no unmasked sibling.
use super::*;
use nxrt_mobius::models::diffusion::policy::{geometry::inpaint_mask, schedule};

pub(super) fn request(
    wf: WorkflowBuilder,
    limits: GraphLimits,
    latent: [usize; 4],
    profile: ImageGeometry,
    stages: &mut Vec<Stage>,
) -> Result<ImageRequests> {
    let wf = noise::spatial(
        wf,
        limits,
        latent,
        profile,
        Some(noise::SpatialSource::Edit(EditSource::Rgb)),
        stages,
    )?;
    stages.push(Stage::policy("draw_noise", profile.draw(limits)?));
    Ok(ImageRequests {
        primary: wf.application_input(
            "mask",
            "mask",
            spatial_contract(&[1, 1, 1, 1], "source", true)?,
        ),
        generation: None,
        latent: None,
    })
}

pub(super) fn prepare(name: &str) -> WorkflowStep {
    invoke(
        name,
        [
            ("state", "state"),
            ("schedule", "schedule"),
            ("step", "index"),
            ("mask", "latent_mask"),
            ("masked", "masked_latent"),
        ],
        [("sample", "sample"), ("timestep", "time")],
    )
}

pub(super) fn initialize(
    wf: WorkflowBuilder,
    stages: &mut Vec<Stage>,
    limits: GraphLimits,
    latent: [usize; 4],
    factor: usize,
    encoder: EditEncoder,
) -> Result<WorkflowBuilder> {
    encoder.register(stages, limits, latent)?;
    stages.extend([
        Stage::policy("inpaint_mask", inpaint_mask(limits, factor)?),
        Stage::policy("initialize", schedule::initialize(limits, latent, false)?),
        Stage::policy("add_noise", schedule::initialize(limits, latent, true)?),
    ]);
    let encode = |rgb, mean| invoke("encoder", [("rgb", rgb)], [("mean", mean)]);
    let scaled = |mean, out| invoke("scale_source", [("x", mean)], [("y", out)]);
    Ok(wf
        .step(invoke(
            "scale_rgb",
            [("x", "source_image")],
            [("y", "normalized_rgb")],
        ))
        .step(invoke(
            "inpaint_mask",
            [
                ("rgb", "normalized_rgb"),
                ("mask", "mask"),
                ("strength", "strength"),
            ],
            [
                ("masked_rgb", "masked_rgb"),
                ("latent_mask", "latent_mask"),
                ("full", "full_strength"),
            ],
        ))
        .step(encode("masked_rgb", "masked_mean"))
        .step(scaled("masked_mean", "masked_latent"))
        .step(choose(
            "full_strength",
            vec![invoke(
                "initialize",
                [("noise", "edit_noise"), ("noise_gain", "sigma")],
                [("mixed", "pure")],
            )],
            vec![
                encode("normalized_rgb", "source_mean"),
                scaled("source_mean", "source_latent"),
                invoke(
                    "add_noise",
                    [
                        ("source", "source_latent"),
                        ("noise", "edit_noise"),
                        ("source_gain", "source_gain"),
                        ("noise_gain", "noise_gain"),
                    ],
                    [("mixed", "mixed_source")],
                ),
            ],
            [("initial", "pure", "mixed_source")],
        )))
}
