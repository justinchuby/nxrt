//! End-to-end proof that an imported ComfyUI workflow executes on the generic
//! workflow runtime.
//!
//! The package under `tests/fixtures/comfyui_workflows/txt2img_sd15` carries a
//! ComfyUI API-format `workflow.json`, the canonical `inference_metadata.yaml`
//! the importer lowered it into, tiny ONNX components in the ABI that metadata
//! references, and `reference.json`: an independent numpy simulation of what the
//! emitted metadata says should happen.
//!
//! Nothing in this file executes diffusion. It converts, loads, runs, and
//! compares. Every step of the loop — schedule, guidance, solver, decode — is
//! performed by the generic workflow engine from the metadata alone.

use std::path::PathBuf;

use nxrt_engine::application::{ApplicationModel, Argument, Inputs, Tensor, TensorEntry};

fn model() -> anyhow::Result<ApplicationModel> {
    ApplicationModel::open_tensors(
        &package(),
        Default::default(),
        TensorEntry::Program("main".into()),
    )
}

fn package() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/comfyui_workflows/txt2img_sd15")
}

fn reference() -> serde_json::Value {
    let path = package().join("reference.json");
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference.json")).expect("json")
}

fn floats(reference: &serde_json::Value, key: &str) -> Vec<f32> {
    reference[key]
        .as_array()
        .expect("array")
        .iter()
        .map(|value| value.as_f64().expect("float") as f32)
        .collect()
}

fn tokens(reference: &serde_json::Value, key: &str) -> Vec<i64> {
    reference[key]
        .as_array()
        .expect("array")
        .iter()
        .map(|value| value.as_i64().expect("int"))
        .collect()
}

/// Build the request the emitted metadata declares, by SSA value name.
fn request(
    prompt: &[i64],
    negative: &[i64],
    seed: i64,
    guidance: f32,
    steps: usize,
) -> anyhow::Result<Inputs> {
    Ok([
        (
            "request.input_ids".into(),
            Argument::Tensor(Tensor::from_i64(&[1, prompt.len()], prompt)?),
        ),
        (
            "request.negative_input_ids".into(),
            Argument::Tensor(Tensor::from_i64(&[1, negative.len()], negative)?),
        ),
        (
            "request.max_iterations".into(),
            Argument::Tensor(Tensor::from_i64(&[1], &[i64::try_from(steps)?])?),
        ),
        (
            "request.seed".into(),
            Argument::Tensor(Tensor::from_i64(&[1], &[seed])?),
        ),
        (
            "request.guidance_scale".into(),
            Argument::Tensor(Tensor::from_f32(&[1], &[guidance])?),
        ),
    ]
    .into())
}

/// The imported workflow runs to an image, and the image is the one the
/// metadata's own semantics predict.
#[test]
fn imported_comfyui_workflow_produces_the_referenced_image() -> anyhow::Result<()> {
    let reference = reference();
    let prompt = tokens(&reference, "prompt_tokens");
    let negative = tokens(&reference, "negative_tokens");
    let seed = reference["seed"].as_i64().expect("seed");
    let guidance = reference["guidance_scale"].as_f64().expect("guidance") as f32;
    let steps = reference["steps"].as_u64().expect("steps") as usize;
    // The reference is computed in double precision, so the bound is float32
    // execution error rather than an exact match. Any structural mis-wiring —
    // a swapped conditioning branch, an off-by-one schedule index, guidance
    // applied after the solver — moves these values by order 0.1, not 1e-3.
    let tolerance = reference["tolerance"].as_f64().expect("tolerance") as f32;

    let mut engine = model()?;
    let outputs = engine.run(request(&prompt, &negative, seed, guidance, steps)?)?;

    assert_eq!(outputs["image"].shape.as_slice(), [1, 3, 4, 4]);
    let produced = outputs["image"].to_vec_f32();
    let expected = floats(&reference, "image");
    assert_eq!(produced.len(), expected.len());
    for (index, (actual, expected)) in produced.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "image element {index}: {actual} != {expected}"
        );
    }

    let latent = outputs["latent"].to_vec_f32();
    for (index, (actual, expected)) in latent.iter().zip(&floats(&reference, "latent")).enumerate()
    {
        assert!(
            (actual - expected).abs() <= tolerance,
            "latent element {index}: {actual} != {expected}"
        );
    }
    Ok(())
}

/// Guidance is not decoration: the scale the ComfyUI graph declared reaches the
/// loop, and changing it changes the image.
#[test]
fn guidance_scale_reaches_the_converted_loop() -> anyhow::Result<()> {
    let reference = reference();
    let prompt = tokens(&reference, "prompt_tokens");
    let negative = tokens(&reference, "negative_tokens");
    let steps = reference["steps"].as_u64().expect("steps") as usize;
    let mut engine = model()?;

    let guided = engine.run(request(&prompt, &negative, 7, 7.5, steps)?)?["image"].to_vec_f32();
    let unguided = engine.run(request(&prompt, &negative, 7, 0.0, steps)?)?["image"].to_vec_f32();
    assert!(
        guided
            .iter()
            .zip(&unguided)
            .any(|(left, right)| (left - right).abs() > 1e-4),
        "a guidance scale that never reaches the denoiser would leave the image unchanged"
    );

    // Guidance of exactly zero keeps only the unconditional branch, so it must
    // equal conditioning the single pass on the negative prompt instead.
    let negative_only =
        engine.run(request(&negative, &negative, 7, 0.0, steps)?)?["image"].to_vec_f32();
    for (index, (left, right)) in unguided.iter().zip(&negative_only).enumerate() {
        assert!(
            (left - right).abs() <= 1e-5,
            "element {index}: zero guidance must select the unconditional branch"
        );
    }
    Ok(())
}

/// The seed the ComfyUI graph declared drives a reproducible draw.
#[test]
fn the_converted_workflow_is_seed_deterministic() -> anyhow::Result<()> {
    let reference = reference();
    let prompt = tokens(&reference, "prompt_tokens");
    let negative = tokens(&reference, "negative_tokens");
    let steps = reference["steps"].as_u64().expect("steps") as usize;
    let mut engine = model()?;

    let first = engine.run(request(&prompt, &negative, 11, 7.5, steps)?)?["image"].to_vec_f32();
    let again = engine.run(request(&prompt, &negative, 11, 7.5, steps)?)?["image"].to_vec_f32();
    assert_eq!(first, again, "the same seed must reproduce the same image");

    let other = engine.run(request(&prompt, &negative, 12, 7.5, steps)?)?["image"].to_vec_f32();
    assert!(
        first
            .iter()
            .zip(&other)
            .any(|(left, right)| (left - right).abs() > 1e-4),
        "a different seed must draw a different latent"
    );
    Ok(())
}

/// Step count is a run parameter of the emitted workflow, not a baked constant.
#[test]
fn the_converted_loop_honours_the_requested_step_count() -> anyhow::Result<()> {
    let reference = reference();
    let prompt = tokens(&reference, "prompt_tokens");
    let negative = tokens(&reference, "negative_tokens");
    let mut engine = model()?;

    let full = engine.run(request(&prompt, &negative, 5, 7.5, 4)?)?["latent"].to_vec_f32();
    let partial = engine.run(request(&prompt, &negative, 5, 7.5, 2)?)?["latent"].to_vec_f32();
    assert!(
        full.iter()
            .zip(&partial)
            .any(|(left, right)| (left - right).abs() > 1e-4),
        "stopping the loop early must leave the latent at a different point"
    );
    Ok(())
}

#[test]
fn declared_defaults_match_explicit_controls() -> anyhow::Result<()> {
    let r = reference();
    let prompt = tokens(&r, "prompt_tokens");
    let negative = tokens(&r, "negative_tokens");
    let mut model = model()?;
    let mut args = request(&prompt, &negative, 20260821, 7.5, 4)?;
    args.retain(|name, _| name.ends_with("input_ids"));
    let outputs = model.run(args)?;
    let explicit = model.run(request(&prompt, &negative, 20260821, 7.5, 4)?)?;
    let doc = nxrt_metadata::program::parse(
        &std::fs::read_to_string(package().join("inference_metadata.yaml"))?,
        Default::default(),
    )?;
    let display = &doc.document().interfaces["display"];
    assert_eq!(display.contract.as_deref(), Some("pkg.nxrt.visual@1"));
    let image = display.parameters.as_ref().unwrap()["image"]["output"]
        .as_str()
        .unwrap();
    for name in [image, "latent"] {
        assert_eq!(outputs[name].to_vec_f32(), explicit[name].to_vec_f32());
    }
    Ok(())
}
