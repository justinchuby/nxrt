//! Smoke: does the native backend run checked workflow packages end-to-end
//! through the one universal interpreter? Full parity/routing assertions live
//! in `native_workflow_parity.rs`.

use std::path::PathBuf;

use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateOptions, GeneratePrompt, GenerateRequest,
    NativeDecodeDevice, PipelineGenerateRequest,
};
use nxrt_model_io::DataType;
use nxrt_model_io::Value;

fn root(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(name)
}

fn native() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        // Pin CPU so the smoke run is deterministic regardless of build features
        // or a GPU being present; device-residency is covered in the parity file.
        native_device: Some(NativeDecodeDevice::Cpu),
        ..EngineConfig::default()
    }
}

fn options(max_new_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_new_tokens,
        seed: Some(7),
        ..Default::default()
    }
}

#[test]
fn native_runs_diffusion_loop_package() -> anyhow::Result<()> {
    let mut engine: Engine = Engine::from_dir(&root("diffusion"), native())?;
    let noise: Vec<f32> = (0..4 * 4 * 4)
        .map(|index| (index as f32 - 32.0) / 16.0)
        .collect();
    let request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![1, 2]),
        options: options(2),
    })
    .with_input(
        "request.noise",
        Value::from_slice_f32(&noise, &[1, 4, 4, 4])?,
    );
    let output = engine.run_pipeline_outputs(request)?;
    assert_eq!(output["image"].shape(), [1, 3, 4, 4]);
    assert!(engine.native_component_run_count().unwrap_or(0) > 0);
    Ok(())
}

#[test]
fn native_runs_static_cache_ar_package() -> anyhow::Result<()> {
    let mut engine: Engine = Engine::from_dir(&root("static_cache"), native())?;
    let request = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: options(2),
    })
    .with_input(
        "request.input_ids",
        Value::from_slice_i64(&[1, 2, 3, 4, 5, 6], &[2, 3])?,
    )
    .with_input(
        "request.write_indices",
        Value::from_slice_i64(&[0, 3], &[2])?,
    )
    .with_input(
        "request.active",
        Value::from_raw_bytes(vec![1, 1], &[2], DataType::Bool)?,
    )
    .with_input("request.max_iterations", Value::from_slice_i64(&[2], &[1])?);
    let output = engine.run_pipeline_outputs(request)?;
    assert_eq!(output["cache_lengths"].to_vec_i64()?, vec![3, 6]);
    assert!(engine.native_component_run_count().unwrap_or(0) > 0);
    Ok(())
}

#[test]
fn simultaneous_loop_carries_swap_independently_of_declaration_order() -> anyhow::Result<()> {
    let metadata = r#"
schema_version: v2
pipeline:
  workflow:
    manifest: { adapter_abis: {} }
    inputs:
      left: { contract: { dtype: int64, shape: [1] }, role: { kind: opaque }, source: { kind: application, name: left }, required: true }
      right: { contract: { dtype: int64, shape: [1] }, role: { kind: opaque }, source: { kind: application, name: right }, required: true }
      count: { contract: { dtype: int64, shape: [] }, role: { kind: opaque }, source: { kind: application, name: count }, required: true }
      again: { contract: { dtype: bool, shape: [] }, role: { kind: opaque }, source: { kind: application, name: again }, required: true }
    outputs:
      x: { contract: { dtype: int64, shape: [1] }, role: tensor, stage: pre_adapter }
      y: { contract: { dtype: int64, shape: [1] }, role: tensor, stage: pre_adapter }
      trace: { contract: { dtype: int64, shape: [generated] }, role: event, stage: pre_adapter }
    components: {}
    state:
      a: {contract: {dtype: int64, shape: [1]}, scope: invocation, initializer: left, recurrence: {kind: invariant}}
      b: {contract: {dtype: int64, shape: [1]}, scope: invocation, initializer: right, recurrence: {kind: invariant}}
    steps:
      - kind: loop
        steps:
          - {kind: emit, value: a, output: trace, mode: append}
        continue_when: again
        max_iterations: count
        carried: [CARRIES]
      - {kind: emit, value: a, output: x, mode: replace}
      - {kind: emit, value: b, output: y, mode: replace}
"#;
    let a = "{cell: a, initial: left, next: b}";
    let b = "{cell: b, initial: right, next: a}";
    for order in [format!("{a}, {b}"), format!("{b}, {a}")] {
        let dir = tempfile::tempdir()?;
        std::fs::write(
            dir.path().join("inference_metadata.yaml"),
            metadata.replace("CARRIES", &order),
        )?;
        let mut engine = Engine::from_dir(dir.path(), native())?;
        let request =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input("left", Value::from_slice_i64(&[3], &[1])?)
                .with_input("right", Value::from_slice_i64(&[8], &[1])?)
                .with_input("count", Value::from_slice_i64(&[3], &[])?)
                .with_input(
                    "again",
                    Value::from_raw_bytes(vec![1], &[], DataType::Bool)?,
                );
        let outputs = engine.run_pipeline(request)?;
        assert_eq!(outputs["trace"].to_vec_i64()?, [3, 8, 3]);
        assert_eq!(outputs["x"].to_vec_i64()?, [8]);
        assert_eq!(outputs["y"].to_vec_i64()?, [3]);
    }
    Ok(())
}
