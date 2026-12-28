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
fn image_workflow_uses_declared_output_and_pixel_range() -> anyhow::Result<()> {
    use nxrt_metadata::{
        LiteralValue, MetadataBuilder, PixelValueRange, ScalarValue, TensorContract,
        TensorDimension, WorkflowBuilder, WorkflowOutputRole,
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let graph = "rgb.onnx.textproto";
    let tensor = "type { tensor_type { elem_type: 1 shape {
        dim { dim_value: 1 } dim { dim_value: 3 } dim { dim_value: 1 } dim { dim_value: 2 }
    } } }";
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
    let shape = TensorContract::new("float32", [1, 3, 1, 2].map(TensorDimension::Fixed));
    let mut ports = WorkflowBuilder::new()
        .literal_input(
            "x",
            shape.clone(),
            LiteralValue::Elements(
                [1., -1., -1., 1., -1., -1.]
                    .map(ScalarValue::Float)
                    .to_vec(),
            ),
        )
        .output("pixels", WorkflowOutputRole::Image, shape)
        .build_unexpanded();
    ports.outputs.get_mut("pixels").unwrap().value_range = Some(PixelValueRange::NegativeOneToOne);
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
    let path = root.join("render.png");
    let args = [
        "generate",
        root.to_str().unwrap(),
        "test",
        "--device",
        "cpu",
        "--width",
        "2",
        "--height",
        "1",
        "--output",
        path.to_str().unwrap(),
    ];
    let output = run_cli(&args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rgb = image::open(&path)?.into_rgb8();
    assert_eq!(rgb.dimensions(), (2, 1));
    assert_eq!(rgb.into_raw(), [255, 0, 0, 0, 255, 0]);
    assert!(!run_cli(&args).status.success());
    Ok(())
}
