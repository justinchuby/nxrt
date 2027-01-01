use super::*;
fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/speech_sampled")
}
fn engine(path: &std::path::Path) -> crate::Engine {
    crate::Engine::from_dir(
        path,
        crate::EngineConfig {
            decode_backend: crate::EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            limits: crate::ResourceLimits {
                host_ram_limit: crate::ResourceLimit::Bytes(16 * 1024 * 1024),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap()
}
fn request() -> PipelineGenerateRequest {
    PipelineGenerateRequest::new(crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(vec![0]),
        options: GenerateOptions {
            max_new_tokens: 1,
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        },
    })
}
#[test]
fn structured_policy_native_cancel_after_real_logits_then_retry_returns_actual_pcm() {
    let mut engine = engine(&fixture());
    let observed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fired = observed.clone();
    let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == super::super::GenerationBoundary::AfterDecoderForward {
            fired.store(true, std::sync::atomic::Ordering::SeqCst);
            anyhow::bail!("cancel after actual speech logits before selection");
        }
        Ok(())
    });
    let error = engine
        .run_generation_outputs(request().with_generation_control(control))
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("cancel after actual speech logits"));
    assert!(observed.load(std::sync::atomic::Ordering::SeqCst));
    assert!(engine.take_committed_workflow_publications().is_empty());
    let outputs = engine.run_generation_outputs(request()).unwrap();
    let audio = engine
        .structured_output_for_role(&outputs, nxrt_metadata::WorkflowOutputRole::Audio)
        .unwrap();
    assert_eq!(audio.to_vec_f32_lossy().unwrap(), [0.5]);
    let tokens = engine
        .structured_output_for_role(&outputs, nxrt_metadata::WorkflowOutputRole::Tokens)
        .unwrap();
    assert_eq!(tokens.to_vec_i64().unwrap(), [1]);
}
#[test]
fn structured_graph_owned_controls_report_actual_field_before_execution() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/speech_wav");
    for package in [path.as_path(), fixture().as_path()] {
        let mut invalid_engine = engine(package);
        for field in ["max_new_tokens", "top_n_sigma", "frequency_penalty"] {
            let mut req = request();
            req.request.options = GenerateOptions::default();
            match field {
                "max_new_tokens" => req.request.options.max_new_tokens = 0,
                "top_n_sigma" => req.request.options.top_n_sigma = f32::NAN,
                "frequency_penalty" => req.request.options.frequency_penalty = f32::INFINITY,
                _ => unreachable!(),
            }
            let error = invalid_engine.run_generation_outputs(req).err().unwrap();
            assert!(
                error
                    .chain()
                    .any(|cause| cause.is::<crate::ProcessorConfigurationError>()),
                "{error:#}"
            );
            assert!(format!("{error:#}").contains(field), "{error:#}");
            assert!(invalid_engine.component_invocations().is_empty());
            assert!(
                invalid_engine
                    .take_committed_workflow_publications()
                    .is_empty()
            );
        }
    }
    let mut engine = engine(&path);
    for field in [
        "frequency_penalty",
        "presence_penalty",
        "min_p",
        "max_prediction_time",
        "minimum_indent",
        "stop_sequences",
    ] {
        let mut req = request();
        req.request.options = GenerateOptions::default();
        match field {
            "frequency_penalty" => req.request.options.frequency_penalty = 1.0,
            "presence_penalty" => req.request.options.presence_penalty = 1.0,
            "min_p" => req.request.options.min_p = 0.5,
            "max_prediction_time" => {
                req.request.options.max_prediction_time = Some(std::time::Duration::from_secs(1))
            }
            "minimum_indent" => req.request.options.minimum_indent = 1,
            "stop_sequences" => {
                req.request.options.stop_sequences = vec![crate::StopSequence::Tokens(vec![1])]
            }
            _ => unreachable!(),
        }
        let error = engine.run_generation_outputs(req).err().unwrap();
        let capability = error
            .chain()
            .find_map(|cause| cause.downcast_ref::<crate::PackageExecutionError>())
            .unwrap();
        assert!(
            matches!(capability,crate::PackageExecutionError::RuntimeSamplingUnavailable{field:actual,..} if actual==field),
            "{error:#}"
        );
        assert!(engine.component_invocations().is_empty());
    }
}

#[test]
fn structured_policy_full_host_admission_refusal_preserves_ledger_and_retry() {
    use nxrt_memory_api::Tier;
    let mut engine = engine(&fixture());
    let scope = engine.processor_allocation_scope().unwrap();
    let memory = scope.memory_governor();
    let before = memory.used(Tier::Host);
    let pressure = scope
        .reserve_external(
            memory.available(Tier::Host),
            crate::ProcessorAllocationRole::Scratch,
        )
        .unwrap();
    let full = memory.used(Tier::Host);
    let error = engine.run_generation_outputs(request()).err().unwrap();
    assert_eq!(
        memory.used(Tier::Host),
        full,
        "failed preparation must refund all partial numeric owners while its error remains alive: {error:#}"
    );
    assert!(engine.take_committed_workflow_publications().is_empty());
    drop(pressure);
    assert_eq!(memory.used(Tier::Host), before);
    let outputs = engine.run_generation_outputs(request()).unwrap();
    assert_eq!(
        engine
            .structured_output_for_role(&outputs, nxrt_metadata::WorkflowOutputRole::Audio)
            .unwrap()
            .to_vec_f32_lossy()
            .unwrap(),
        [0.5]
    );
}

#[test]
fn structured_policy_rejects_independent_policies_and_disconnected_audio_before_publication() {
    for independent in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        for item in std::fs::read_dir(fixture()).unwrap() {
            let item = item.unwrap();
            std::fs::copy(item.path(), dir.path().join(item.file_name())).unwrap();
        }
        let p = dir.path().join("inference_metadata.yaml");
        let mut m: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        if independent {
            m["pipeline"]["workflow"]["components"]["select_aux"] =
                m["pipeline"]["workflow"]["components"]["select"].clone();
            m["pipeline"]["workflow"]["steps"].as_array_mut().unwrap().insert(1,serde_json::json!({"kind":"invoke","component":"select_aux","inputs":{"logits":"actual.logits"},"outputs":{"token":"aux.token"}}));
        } else {
            // Same valid dtype/rank as selected.token, but an unrelated
            // declared literal is now the codec's actual input edge.
            m["pipeline"]["workflow"]["inputs"]["unrelated"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1,1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":0});
            m["pipeline"]["workflow"]["steps"][2]["inputs"]["token"] =
                serde_json::json!("unrelated");
        }
        std::fs::write(&p, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        let mut engine = engine(dir.path());
        let error = engine.run_generation_outputs(request()).err().unwrap();
        assert!(
            error
                .chain()
                .any(|cause| cause.is::<crate::ProcessorConfigurationError>()),
            "{error:#}"
        );
        assert!(engine.take_committed_workflow_publications().is_empty());
        let message = format!("{error:#}");
        assert!(
            message.contains(if independent {
                "delegated token policies"
            } else {
                "MediaDependency"
            }),
            "{message}"
        );
    }
}
