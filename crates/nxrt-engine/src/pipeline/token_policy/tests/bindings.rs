use super::*;

#[test]
fn explicit_global_context_ceiling_stops_real_interpreted_native_generation_and_retries() {
    let root = copied_fixture();
    let path = root.path().join("inference_metadata.yaml");
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    document["model"] = serde_json::json!({"max_sequence_length":32});
    std::fs::write(&path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    let mut engine = capped_native(root.path());
    assert!(!engine.holds_decode_core());
    for maximum in [None, Some(64)] {
        let mut req = request(GenerateOptions {
            max_new_tokens: 64,
            max_context: maximum,
            stop_on_eos: false,
            ..Default::default()
        });
        req.request.prompt = GeneratePrompt::TokenIds(vec![4; 15]);
        let before = engine.native_component_run_count().unwrap();
        let result = engine.generate_with_pipeline_request(req).unwrap();
        assert_eq!(result.token_ids.len(), 1);
        assert_eq!(result.finish_reason, FinishReason::Length);
        assert!(engine.native_component_run_count().unwrap() > before);
    }
    // The declared prompt_tokens operand is the actual history; an unused
    // GeneratePrompt fallback must not cause a second contradictory cap check.
    let mut overridden = request(GenerateOptions {
        max_new_tokens: 1,
        stop_on_eos: false,
        ..Default::default()
    })
    .with_input(
        "request.prompt",
        Value::from_slice_i64(&[4; 5], &[1, 5]).unwrap(),
    );
    overridden.request.prompt = GeneratePrompt::TokenIds(vec![4; 20]);
    let before = engine.native_component_run_count().unwrap();
    let result = engine.generate_with_pipeline_request(overridden).unwrap();
    assert_eq!(result.token_ids.len(), 1);
    assert!(engine.native_component_run_count().unwrap() > before);
    let mut full = request(GenerateOptions {
        max_new_tokens: 64,
        max_context: Some(64),
        ..Default::default()
    });
    full.request.prompt = GeneratePrompt::TokenIds(vec![4; 16]);
    let before = engine.native_component_run_count().unwrap();
    let error = engine.generate_with_pipeline_request(full).unwrap_err();
    assert!(format!("{error:#}").contains("context_limit"));
    assert_eq!(engine.native_component_run_count().unwrap(), before);
    let retry = engine
        .generate_with_pipeline_request(request(GenerateOptions {
            max_new_tokens: 1,
            stop_on_eos: false,
            ..Default::default()
        }))
        .unwrap();
    assert_eq!(retry.token_ids.len(), 1);
}

#[test]
fn interpreted_global_context_ceiling_counts_actual_carried_prompt_before_native_forward() {
    let root = copied_fixture();
    let path = root.path().join("inference_metadata.yaml");
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    document["model"] = serde_json::json!({"max_sequence_length":32});
    let workflow = &mut document["pipeline"]["workflow"];
    workflow["inputs"]["package.conversation_bound"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":64});
    let contract = workflow["inputs"]["request.prompt"]["contract"].clone();
    workflow["state"]["conversation"] = serde_json::json!({"contract":contract,"class":"semantic","scope":"session","initializer":"request.prompt","recurrence":{"kind":"bounded","axis":1,"max":"package.conversation_bound"},"management":"runtime","release_boundary":"session","session":{"policy":"exclusive","continuation":{"kind":"prompt_prefix","prompt_input":"request.prompt","tokens_output":"tokens"}}});
    std::fs::write(&path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    let mut engine = capped_native(root.path());
    let session = engine.create_session().unwrap();
    engine
        .workflow
        .seed_session_conversation(&session.to_string(), &[4; 15])
        .unwrap();
    let before = engine.native_component_run_count().unwrap();
    let req = request(GenerateOptions {
        max_new_tokens: 64,
        max_context: Some(64),
        stop_on_eos: false,
        ..Default::default()
    })
    .with_session_id(session.to_string());
    let error = engine.generate_with_pipeline_request(req).unwrap_err();
    assert!(format!("{error:#}").contains("carried"));
    assert_eq!(engine.native_component_run_count().unwrap(), before);
    engine
        .workflow
        .seed_session_conversation(&session.to_string(), &[4; 14])
        .unwrap();
    let ambiguous = request(GenerateOptions {
        max_new_tokens: 64,
        ..Default::default()
    })
    .with_session_id(session.to_string())
    .with_input(
        "request.prompt",
        Value::from_slice_i64(&[4], &[1, 1]).unwrap(),
    );
    let error = engine
        .generate_with_pipeline_request(ambiguous)
        .unwrap_err();
    assert!(format!("{error:#}").contains("ambiguous"));
    assert_eq!(engine.native_component_run_count().unwrap(), before);

    let req = request(GenerateOptions {
        max_new_tokens: 64,
        stop_on_eos: false,
        ..Default::default()
    })
    .with_session_id(session.to_string());
    let result = engine.generate_with_pipeline_request(req).unwrap();
    assert_eq!(result.token_ids.len(), 1);
    assert_eq!(result.finish_reason, FinishReason::Length);
    assert!(engine.native_component_run_count().unwrap() > before);
}

#[test]
fn configured_generation_ceiling_refuses_graph_owned_sampler_before_native_forward() {
    let root = copied_fixture();
    write_graph_sampler(root.path());
    let path = root.path().join("inference_metadata.yaml");
    let mut document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let select = &mut document["pipeline"]["workflow"]["components"]["select"];
    select.as_object_mut().unwrap().remove("contract");
    select["implementation"] =
        serde_json::json!({"kind":"onnx","artifact":"sampler.onnx.textproto"});
    std::fs::write(&path, serde_json::to_vec_pretty(&document).unwrap()).unwrap();
    let mut engine = capped_native(root.path());
    let before = engine.native_component_run_count().unwrap();
    let error = engine
        .generate_with_pipeline_request(request(GenerateOptions::default()))
        .unwrap_err();
    let error = format!("{error:#}");
    assert!(
        error.contains("context_limit") && error.contains("graph-owned"),
        "{error}"
    );
    assert_eq!(engine.native_component_run_count().unwrap(), before);
}

#[test]
fn interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax() {
    interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax() {
    interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax_for_backend(
        EngineDecodeBackend::Ort,
    );
}

#[test]
fn interpreted_policy_budget_zero_one_and_live_end_force_actual_selection() {
    interpreted_policy_budget_zero_one_and_live_end_force_actual_selection_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_interpreted_policy_budget_zero_one_and_live_end_force_actual_selection() {
    interpreted_policy_budget_zero_one_and_live_end_force_actual_selection_for_backend(
        EngineDecodeBackend::Ort,
    );
}

#[test]
fn invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries() {
    invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries()
{
    invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries_for_backend(
        EngineDecodeBackend::Ort,
    );
}

#[test]
fn live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation() {
    live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation_for_backend(EngineDecodeBackend::Native);
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation()
 {
    live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation_for_backend(EngineDecodeBackend::Ort);
}

#[test]
fn constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics() {
    constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics()
 {
    constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics_for_backend(
        EngineDecodeBackend::Ort,
    );
}
