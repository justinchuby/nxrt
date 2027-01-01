use super::*;

#[test]
fn candidate_tree_contract_is_refused_before_model_or_session_loading() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/unsupported-candidate-tree");

    let Err(error) = Engine::from_dir(&fixture, EngineConfig::default()) else {
        panic!("a declared candidate tree must never fall through to plain generation");
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("candidate-tree") && message.contains("onnx-genai.speculative@1"),
        "the refusal must identify the exact canonical declaration: {message}"
    );
    assert!(
        message.contains("cannot execute the declared candidate-tree variant")
            && message.contains("silently running plain, MTP, or DFlash generation"),
        "the refusal must explain why no model/session was loaded: {message}"
    );
    assert!(
        !message.contains("model.onnx"),
        "the candidate-tree admission guard must run before this fixture's intentionally \
             absent model artifact is inspected: {message}"
    );
}

#[test]
fn structural_defect_still_fails_closed() {
    let metadata: InferenceMetadata = serde_yaml::from_str(
        r#"
schema_version: v2
pipeline:
  workflow:
    manifest: {}
    components:
      decoder:
        implementation: { kind: binding }
        ports: {}
    steps:
      - kind: invoke
        component: absent_component
"#,
    )
    .expect("metadata parses");

    let error = admit_inference_metadata(&metadata)
        .expect_err("a document that does not describe a runnable model must fail closed")
        .to_string();
    assert!(error.contains("Invalid inference metadata"), "{error}");
    assert!(
        error.contains("absent_component"),
        "the specific unknown-component defect must be named: {error}"
    );
}

#[test]
fn declared_adapters_fail_closed_because_this_path_cannot_apply_them() {
    // The adapter service is a required semantic extension. This path
    // cannot execute it, so decoding as the base model is forbidden.
    let metadata: InferenceMetadata = serde_yaml::from_str(
        r#"
schema_version: v2
adapters:
  targets:
    kind: explicit
    manifest:
      targets:
        - id: projection
          component: model
          initializer: projection.weight
          layer_index: 0
          node_name: projection
          output_name: projection.output
          activation_dtype: float32
          input_features: 2
          output_features: 2
          rank: 2
          alpha: 4.0
  selection:
    kind: workflow_ports
    segments: request.lora_segments
    adapter_counts: request.lora_counts
    scales: request.lora_scales
    max_adapters: 2
  application_capability: onnx-genai.adapters@1
  artifacts:
    demo:
      index: 0
      identity: demo.peft
      version: "1"
      rank: 2
      alpha: 4.0
      dtype: float32
      weights:
        - location: adapters/demo/adapter_model.safetensors
          loader_capability: onnx-genai.adapters.hf-peft@1
          config_location: adapters/demo/adapter_config.json
          scale_encoding: alpha_over_rank
          format: hf_peft
      bindings: [{ target: projection, weight_key: projection }]
"#,
    )
    .expect("metadata parses");

    assert!(
        metadata.adapters.is_some(),
        "fixture must actually declare an adapter service"
    );

    let error = admit_inference_metadata(&metadata)
        .expect_err("an adapter package must not silently decode as the base model")
        .to_string();
    assert!(
        !error.contains("Invalid inference metadata"),
        "the fixture must be structurally valid so the adapter guard is what rejects it: \
             {error}"
    );
    assert!(
        error.contains("required semantic extension onnx-genai.adapters@1")
            && error.contains("base-model output"),
        "{error}"
    );
}

#[test]
fn workflow_declared_parameter_overlay_also_fails_closed_without_an_adapter_service() {
    // A component adapter carries its own exact ABI/version. It remains a
    // required semantic extension even when no top-level adapter service is
    // present, so this bare path cannot pass it through as base-model work.
    let metadata: InferenceMetadata = serde_yaml::from_str(
        r#"
schema_version: v2
pipeline:
  workflow:
    manifest:
      adapter_abis:
        onnx-genai.parameter-overlay: "1"
    components:
      overlay:
        implementation:
          kind: adapter
          abi: onnx-genai.parameter-overlay
          version: "1"
        ports: {}
    steps:
      - kind: invoke
        component: overlay
"#,
    )
    .expect("metadata parses");

    assert!(
        metadata.adapters.is_none(),
        "this fixture must exercise the workflow-derived path, not the adapter service"
    );

    let error = admit_inference_metadata(&metadata)
        .expect_err("a workflow-declared parameter overlay must not decode as the base model")
        .to_string();
    assert!(
        !error.contains("Invalid inference metadata"),
        "the fixture must be structurally valid so the overlay guard is what rejects it: \
             {error}"
    );
    assert!(
        error.contains("required semantic extension onnx-genai.parameter-overlay@1")
            && error.contains("base-model output"),
        "{error}"
    );
}
