//! Bind image requests to declared workflow controls and encode materialized RGB images.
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
    /// Write one PNG or a new directory of numbered PNGs for a batch.
    #[arg(long, value_name="PATH", conflicts_with_all=["stream","workflow","images","videos","audio","max_new_tokens","max_context","temperature","top_p","top_k","greedy","no_greedy","stop","raw"])]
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
    /// Requested padded T5 length for packages exposing a text sequence control.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    t5_tokens: Option<i64>,
    /// Number of images to generate together.
    #[arg(long, requires="output", value_parser=clap::value_parser!(i64).range(1..))]
    batch: Option<i64>,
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
        let (batch, h, w) = match shape {
            [b, Dim::Fixed(3), h, w] | [b, h, w, Dim::Fixed(3)] => (Some(b), Some(h), Some(w)),
            _ => (None, None, None),
        };
        for (role, key, value, dimension) in [
            (Role::MaxIterations, "steps", self.steps, None),
            (Role::TextSequenceLength, "t5_tokens", self.t5_tokens, None),
            (Role::BatchSize, "batch", self.batch, batch),
            (Role::Height, "height", self.height, h),
            (Role::Width, "width", self.width, w),
        ] {
            let Some(value) = value else { continue };
            if let Some(Dim::Fixed(n)) = dimension {
                ensure!(value == *n, "workflow fixes {key} at {n}, got {value}");
            }
            if let Some(name) = control(spec, role, key)? {
                request = request.with_input(name, Value::from_slice_i64(&[value], &[])?);
            } else {
                ensure!(
                    matches!(dimension, Some(Dim::Fixed(_))),
                    "workflow does not accept --{}",
                    key.replace('_', "-")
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
    write_images(path, image, range)?;
    profiling.emit(&mut profile)?;
    Ok(())
}

fn write_images(path: &Path, image: &Value, range: nxrt_metadata::PixelValueRange) -> Result<()> {
    let mut shape = image.shape().to_vec();
    let count = usize::try_from(*shape.first().context("missing image batch axis")?)?;
    let values = image.as_slice_f32()?;
    ensure!(
        count > 0 && !values.is_empty() && values.len().is_multiple_of(count),
        "invalid image batch {shape:?}"
    );
    shape[0] = 1;
    if count > 1 {
        std::fs::create_dir(path)?;
    }
    for (index, row) in values.chunks_exact(values.len() / count).enumerate() {
        let png = nxrt_preprocess::video::encode_rgb_tensor_png(row, &shape, range)?;
        let file = if count == 1 {
            path.to_owned()
        } else {
            path.join(format!("{index:04}.png"))
        };
        std::fs::File::create_new(file)?.write_all(&png)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_metadata::{LiteralValue, ScalarValue, TensorContract, WorkflowBuilder};

    #[test]
    fn writes_separate_batch_images_without_overwriting() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("images");
        let pixels = Value::from_slice_f32(&[0., 0., 0., 1., 1., 1.], &[2, 3, 1, 1])?;
        let range = nxrt_metadata::PixelValueRange::ZeroToOne;
        write_images(&path, &pixels, range)?;
        let first = std::fs::read(path.join("0000.png"))?;
        let second = std::fs::read(path.join("0001.png"))?;
        assert!(first.starts_with(b"\x89PNG") && second.starts_with(b"\x89PNG"));
        assert_ne!(first, second);
        assert!(write_images(&path, &pixels, range).is_err());
        Ok(())
    }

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
            .application_control(
                "count",
                "images",
                TensorContract::new("int64", []),
                Role::BatchSize,
                LiteralValue::Scalar(ScalarValue::Integer(1)),
            )
            .application_control(
                "context_width",
                "context_width",
                TensorContract::new("int64", []),
                Role::TextSequenceLength,
                LiteralValue::Scalar(ScalarValue::Integer(64)),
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
        args.t5_tokens = Some(32);
        assert_eq!(
            args.bind(&workflow, &shape, String::new())?.inputs["context_width"].to_vec_i64()?,
            [32]
        );
        args.batch = Some(2);
        assert!(args.bind(&workflow, &shape, String::new()).is_err());
        let mut variable = shape.clone();
        variable[0] = Dim::Symbol("images".into());
        let request = args.bind(&workflow, &variable, String::new())?;
        assert_eq!(request.inputs["count"].to_vec_i64()?, [2]);
        args.batch = None;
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
