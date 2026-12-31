//! Run image conditioning once, then supply matching skip residuals per solver evaluation.
use super::*;

pub(super) fn request(
    wf: WorkflowBuilder,
    limits: GraphLimits,
    latent: [usize; 4],
    profile: ImageGeometry,
    stages: &mut Vec<Stage>,
) -> Result<ImageRequests> {
    let primary = noise::spatial(
        wf,
        limits,
        latent,
        profile,
        Some(noise::SpatialSource::Control),
        stages,
    )?;
    stages.push(Stage::policy("draw_noise", profile.draw(limits)?));
    Ok(ImageRequests {
        primary: primary.application_input_with_default(
            "control_scale",
            "control_scale",
            contract("float32", &[])?,
            LiteralValue::Scalar(ScalarValue::Float(1.)),
        ),
        generation: None,
        latent: None,
    })
}

pub(super) fn prediction(
    conditioned: WorkflowBuilder,
    prediction: WorkflowStep,
    residuals: Vec<String>,
) -> Result<(WorkflowBuilder, Vec<WorkflowStep>)> {
    let conditioned = conditioned
        .step(invoke(
            "control_image_encoder",
            [("image", "control_image")],
            [("features", "control_features")],
        ))
        .step(invoke(
            "control_rows",
            [("features", "control_features"), ("enabled", "cfg_enabled")],
            [("condition", "condition")],
        ));
    let mut prediction = prediction;
    let WorkflowStep::Invoke { inputs, .. } = &mut prediction else {
        bail!("expected spatial denoiser invocation")
    };
    let mut control_inputs = inputs.clone();
    control_inputs.insert("condition".into(), "condition".into());
    control_inputs.insert("scale".into(), "control_scale".into());
    let outputs: BTreeMap<_, _> = residuals.into_iter().map(|s| (s.clone(), s)).collect();
    inputs.extend(outputs.clone());
    let control = WorkflowStep::Invoke {
        component: "controlnet".into(),
        inputs: control_inputs,
        outputs,
        state_groups: Default::default(),
    };
    Ok((conditioned, vec![control, prediction]))
}
