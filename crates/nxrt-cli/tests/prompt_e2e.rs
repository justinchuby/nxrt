//! End-to-end coverage for `generate` prompt spelling.
//!
//! Parser tests cover exact argv edge cases. These tests drive the real binary
//! to prove that the long spelling reaches generation against a tiny model, and
//! that the prompt-selection errors remain actionable at the user boundary.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tiny_model() -> PathBuf {
    repository_root()
        .join("tests/fixtures/tiny-llm")
        .canonicalize()
        .expect("the tiny text model fixture must exist")
}

fn run_cli(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_nxrt"))
        .args(arguments)
        .env("NXRT_EP", "cpu")
        .output()
        .expect("the nxrt binary must start")
}

fn combined_output(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn long_prompt_flag_loads_the_tiny_model_and_generates() {
    let model = tiny_model();
    let output = run_cli(&[
        "generate",
        &model.display().to_string(),
        "--prompt",
        "hello world",
        "--max-new-tokens",
        "1",
        "--no-stats",
        "--cpu-cores",
        "1",
    ]);
    let text = combined_output(&output);

    assert!(
        output.status.success(),
        "`--prompt` must get beyond clap, load the tiny fixture, and generate: {text}"
    );
}

#[test]
fn generate_prompt_selection_errors_name_both_spellings() {
    let model = tiny_model();
    let model = model.display().to_string();

    let absent = run_cli(&["generate", &model]);
    let both = run_cli(&["generate", &model, "positional", "--prompt", "flag"]);

    for (output, expected) in [
        (
            absent,
            "How: use either `generate MODEL \"your prompt\"` or `generate MODEL --prompt \"your prompt\"`.",
        ),
        (
            both,
            "How: use either `generate MODEL \"your prompt\"` or `generate MODEL --prompt \"your prompt\"`, but not both.",
        ),
    ] {
        let text = combined_output(&output);
        assert!(
            !output.status.success(),
            "the command must reject it: {text}"
        );
        assert!(
            text.contains(expected),
            "the error must name both prompt spellings: {text}"
        );
    }
}

#[test]
fn media_output_uses_declared_role_and_range() -> anyhow::Result<()> {
    use nxrt_metadata::WorkflowOutputRole::*;
    exercise_media(Image, &[1, 3, 1, 2])?;
    exercise_media(Video, &[2, 3, 1, 1])?;
    exercise_media(Audio, &[1, 2, 3])
}

fn exercise_media(role: nxrt_metadata::WorkflowOutputRole, dims: &[i64]) -> anyhow::Result<()> {
    use nxrt_metadata::{
        LiteralValue, MetadataBuilder, PixelValueRange, ScalarValue, TensorContract,
        TensorDimension, WorkflowBuilder, WorkflowOutputRole,
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let graph = "rgb.onnx.textproto";
    let dimensions = dims
        .iter()
        .map(|n| format!("dim {{ dim_value: {n} }}"))
        .collect::<String>();
    let tensor = format!("type {{ tensor_type {{ elem_type: 1 shape {{ {dimensions} }} }} }}");
    std::fs::write(
        root.join(graph),
        format!(
            r#"
        ir_version: 11
        opset_import {{ version: 29 }}
        graph {{
            name: "rgb"
            node {{ input: "x" output: "pixels" op_type: "Identity" }}
            input {{ name: "x" {tensor} }}
            output {{ name: "pixels" {tensor} }}
        }}"#
        ),
    )?;
    let shape = TensorContract::new("float32", dims.iter().copied().map(TensorDimension::Fixed));
    let values = if role == WorkflowOutputRole::Video {
        [1., -1., -1., -1., 1., -1.]
    } else {
        [1., -1., -1., 1., -1., -1.]
    };
    let mut ports = WorkflowBuilder::new()
        .literal_input(
            "x",
            shape.clone(),
            LiteralValue::Elements(values.map(ScalarValue::Float).to_vec()),
        )
        .output("pixels", role.clone(), shape)
        .build_unexpanded();
    let port = ports.outputs.get_mut("pixels").unwrap();
    if role == WorkflowOutputRole::Audio {
        port.media = Some(nxrt_metadata::schema::MediaOutputContract {
            container: nxrt_metadata::MediaContainer::Wav,
            encoding: nxrt_metadata::MediaEncoding::PcmS16Le,
            sample_rate_hz: Some(16000),
            source_sample_rate_hz: None,
            channels: Some(2),
            delivery: Default::default(),
            prevent_clipping: false,
        });
    } else {
        port.value_range = Some(PixelValueRange::NegativeOneToOne);
    }
    let workflow =
        WorkflowBuilder::single_onnx_component("paint", graph, ports.inputs, ports.outputs)
            .build()?;
    let metadata = MetadataBuilder::new()
        .workflow(workflow)
        .build_and_validate()?;
    std::fs::write(
        root.join("inference_metadata.json"),
        serde_json::to_vec(&metadata)?,
    )?;
    let path = root.join("render");
    let mut args = vec![
        "generate",
        root.to_str().unwrap(),
        "--device",
        "cpu",
        "--output",
        path.to_str().unwrap(),
    ];
    if role == WorkflowOutputRole::Image {
        args.extend(["--width", "2", "--height", "1"]);
    }
    let mut invalid = args.clone();
    invalid.push("ignored text");
    assert!(!run_cli(&invalid).status.success());
    assert!(!path.exists());
    let output = run_cli(&args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    match role {
        WorkflowOutputRole::Image => {
            let rgb = image::load_from_memory(&std::fs::read(&path)?)?.into_rgb8();
            assert_eq!(rgb.dimensions(), (2, 1));
            assert_eq!(rgb.into_raw(), [255, 0, 0, 0, 255, 0]);
        }
        WorkflowOutputRole::Video => {
            assert_eq!(
                image::open(path.join("0000.png"))?.into_rgb8().into_raw(),
                [255, 0, 0]
            );
            assert_eq!(
                image::open(path.join("0001.png"))?.into_rgb8().into_raw(),
                [0, 255, 0]
            );
        }
        WorkflowOutputRole::Audio => {
            let wav = std::fs::read(&path)?;
            assert_eq!(&wav[..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            assert_eq!(&wav[22..24], &2u16.to_le_bytes());
            assert_eq!(&wav[24..28], &16000u32.to_le_bytes());
            assert_eq!(wav.len(), 44 + 6 * 2);
        }
        _ => unreachable!(),
    }
    assert!(!run_cli(&args).status.success());
    Ok(())
}
