//! Bind image requests to declared workflow controls and encode one materialized RGB image.
use super::{GenerateArgs, ProfileArgs, RunProfile, decode_backend_name, load_config};
use anyhow::{Context, Result, ensure};
use nxrt_engine::{Engine, GeneratePrompt, GenerateRequest, PipelineGenerateRequest};
use nxrt_metadata::{
    RuntimeInputRole as Role, SemanticInputRole, TensorDimension as Dim, WorkflowInputSource,
    WorkflowOutputRole, WorkflowSpec,
};
use nxrt_model_io::{DataType, Value};
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, clap::Args, Default)]
pub(crate) struct ImageArgs {
    /// Write a single workflow image to a new PNG file.
    #[arg(long, value_name="PNG", conflicts_with_all=["stream","workflow","images","videos","audio","max_new_tokens","max_context","temperature","top_p","top_k","greedy","no_greedy","stop","raw"])]
    pub(super) output: Option<PathBuf>,
    /// Negative text for workflows with negative prompt rows.
    #[arg(long, requires = "output")]
    negative_prompt: Option<String>,
    /// Request-local unsigned 64-bit seed.
    #[arg(long, requires = "output")]
    seed: Option<u64>,
    /// Sampling steps. Defaults to the package setting.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    steps: Option<i64>,
    /// Finite guidance value for guidance-enabled packages.
    #[arg(long, requires = "output")]
    guidance_scale: Option<f32>,
    /// Width in pixels. Must match fixed output geometry when declared.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    width: Option<i64>,
    /// Height in pixels. Must match fixed output geometry when declared.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    height: Option<i64>,
}

fn control<'a>(spec: &'a WorkflowSpec, role: Role, alias: &str) -> Result<Option<&'a str>> {
    let mut matches = spec.inputs.iter().filter(|(_, input)| match &input.role {
        SemanticInputRole::Runtime {
            role: candidate, ..
        } => role == *candidate,
        SemanticInputRole::Opaque => {
            matches!(&input.source, WorkflowInputSource::Application {name} if name == alias)
        }
    });
    let found = matches.next().map(|(name, _)| name.as_str());
    ensure!(
        matches.next().is_none(),
        "ambiguous workflow input for {alias}"
    );
    Ok(found)
}

impl ImageArgs {
    fn bind(
        &self,
        spec: &WorkflowSpec,
        shape: &[Dim],
        prompt: String,
    ) -> Result<PipelineGenerateRequest> {
        let mut request =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(prompt)));
        if let Some(text) = &self.negative_prompt {
            request = request.with_negative_prompt(text);
        }
        if let Some(seed) = self.seed {
            let name =
                control(spec, Role::Seed, "seed")?.context("workflow does not accept --seed")?;
            request = request.with_input(
                name,
                Value::from_raw_bytes(seed.to_le_bytes().to_vec(), &[], DataType::Uint64)?,
            );
        }
        if let Some(scale) = self.guidance_scale {
            ensure!(scale.is_finite(), "--guidance-scale must be finite");
            let name = control(spec, Role::GuidanceScale, "guidance_scale")?
                .context("workflow does not accept --guidance-scale")?;
            request = request.with_input(name, Value::from_slice_f32(&[scale], &[])?);
        }
        let (h, w) = match shape {
            [Dim::Fixed(1), Dim::Fixed(3), h, w] | [Dim::Fixed(1), h, w, Dim::Fixed(3)] => {
                (Some(h), Some(w))
            }
            _ => (None, None),
        };
        for (role, key, value, dimension) in [
            (Role::MaxIterations, "steps", self.steps, None),
            (Role::Height, "height", self.height, h),
            (Role::Width, "width", self.width, w),
        ] {
            let Some(value) = value else { continue };
            if let Some(Dim::Fixed(n)) = dimension {
                ensure!(
                    value == *n,
                    "workflow fixes {key} at {n} pixels, got {value}"
                );
            }
            if let Some(name) = control(spec, role, key)? {
                request = request.with_input(name, Value::from_slice_i64(&[value], &[])?);
            } else {
                ensure!(
                    matches!(dimension, Some(Dim::Fixed(_))),
                    "workflow does not accept --{key}"
                );
            }
        }
        Ok(request)
    }
}

pub(super) fn render(
    model: &Path,
    args: &GenerateArgs,
    prompt: String,
    path: &Path,
    profiling: &ProfileArgs,
    mut profile: RunProfile,
) -> Result<()> {
    ensure!(
        !path.try_exists()?,
        "refusing to overwrite {}",
        path.display()
    );
    let start = Instant::now();
    let mut engine = Engine::from_dir(model, load_config(args)?)?;
    profile.execution_provider = engine.execution_provider_status();
    profile.decode_backend = Some(decode_backend_name(engine.decode_backend()).to_string());
    profile.phase("model load", start.elapsed());
    let spec = engine
        .package_workflow()
        .context("image generation requires a workflow package")?;
    let mut images = spec
        .outputs
        .iter()
        .filter(|(_, port)| port.role == WorkflowOutputRole::Image);
    let (name, port) = images.next().context("workflow declares no image output")?;
    ensure!(
        images.next().is_none(),
        "workflow declares multiple image outputs"
    );
    let name = name.clone();
    let range = port
        .value_range
        .context("image output lacks a pixel range")?;
    let request = args
        .image_generation
        .bind(spec, &port.contract.shape, prompt)?;
    let start = Instant::now();
    let outputs = engine.run_pipeline_outputs(request)?;
    profile.phase("workflow", start.elapsed());
    let image = outputs
        .aggregate(&name)
        .context("workflow returned no materialized image")?;
    let png =
        nxrt_preprocess::video::encode_rgb_tensor_png(image.as_slice_f32()?, image.shape(), range)?;
    std::fs::File::create_new(path)?.write_all(&png)?;
    profiling.emit(&mut profile)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_metadata::{LiteralValue, ScalarValue, TensorContract, WorkflowBuilder};

    #[test]
    fn bind_roles_and_reject_frozen_or_unknown_overrides() -> Result<()> {
        let workflow = WorkflowBuilder::new()
            .application_control(
                "iterations",
                "n",
                TensorContract::new("int64", []),
                Role::MaxIterations,
                LiteralValue::Scalar(ScalarValue::Integer(4)),
            )
            .application_input("key", "seed", TensorContract::new("uint64", []))
            .build_unexpanded();
        let shape = [1, 3, 128, 192].map(Dim::Fixed);
        let mut args = ImageArgs {
            width: Some(192),
            height: Some(128),
            steps: Some(2),
            seed: Some(u64::MAX),
            ..Default::default()
        };
        let req = args.bind(&workflow, &shape, "prompt".into())?;
        assert_eq!(req.inputs.len(), 2);
        assert_eq!(req.inputs["iterations"].to_vec_i64()?, [2]);
        assert_eq!(req.inputs["key"].as_raw_bytes()?, &u64::MAX.to_le_bytes());
        args.width = Some(128);
        assert!(args.bind(&workflow, &shape, String::new()).is_err());
        args.width = None;
        args.guidance_scale = Some(2.);
        assert!(args.bind(&workflow, &shape, String::new()).is_err());
        args.guidance_scale = Some(f32::NAN);
        assert!(args.bind(&workflow, &shape, String::new()).is_err());
        assert!(
            ImageArgs::default()
                .bind(&workflow, &shape, String::new())?
                .inputs
                .is_empty()
        );
        Ok(())
    }
}
