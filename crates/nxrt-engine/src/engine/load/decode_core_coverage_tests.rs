use super::*;

#[test]
fn authored_amd_admission_refuses_interpreted_workflow_before_loading_plugin() -> anyhow::Result<()>
{
    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
    };
    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/static_cache");
    let cpu = hosted_pcm_config();
    assert!(!Engine::decode_core_covers_declared_workflow(
        &package,
        &onnx_model_package::SelectionRequest::default(),
        &cpu.onnx_load_limits,
    )?);
    let engine = Engine::from_dir(&package, cpu)?;
    assert!(engine.native_session.is_none());

    let library = package.join("inference_metadata.yaml");
    assert!(library.is_file());
    let config = |value: &str| {
        let options = PluginSessionOptions::new([(
            "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
            value.into(),
        )])?;
        // SAFETY: the checked-in YAML passes the path check but cannot load as code.
        let spec = unsafe {
            crate::StrictDevicePluginSpec::new(
                library.clone(),
                None,
                "amdgpu_ep",
                nxrt_ir::DeviceType::Rocm,
                options,
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                PluginDeviceGeometry::Static,
            )?
        };
        Ok::<_, anyhow::Error>(EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::TrustedDevicePlugin(spec)),
            ..hosted_pcm_config()
        })
    };
    let reason = "choose a different plugin profile for interpreted workflows";
    let aggregate = Engine::from_dir(&package, config("aggregate")?)
        .err()
        .context("interpreted AMD aggregate replay must fail before loading a plugin")?;
    assert!(format!("{aggregate:#}").contains(reason), "{aggregate:#}");
    let ordinary = Engine::from_dir(&package, config("1")?)
        .err()
        .context("the ordinary profile should still reach the interpreted state gate")?;
    assert!(
        format!("{ordinary:#}").contains("does not support trusted Device retained state"),
        "{ordinary:#}"
    );
    Ok(())
}

/// Every workflow this repository maintains, read from disk.
///
/// The same corpus `decoder_recognizer_agreement.rs` walks, including the
/// crate-local fixture directories, so the loader is checked against every
/// package the metadata layer classifies rather than a subset of them.
fn maintained_workflows() -> Vec<(String, nxrt_metadata::WorkflowSpec)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut workflows = Vec::new();
    collect(&root, &root, &mut workflows);
    assert!(
        workflows.len() > 50,
        "the corpus walk found only {} workflows, so it is not walking the fixtures",
        workflows.len()
    );
    workflows
}

fn collect(directory: &Path, root: &Path, out: &mut Vec<(String, nxrt_metadata::WorkflowSpec)>) {
    const SKIPPED: &[&str] = &["target", ".git", ".github", "node_modules", "wiki"];

    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            // Bazel output links lead back to the checkout and to
            // runfiles with copies of the same package fixtures.
            if !path.is_symlink() && !SKIPPED.contains(&name.as_str()) {
                collect(&path, root, out);
            }
            continue;
        }
        let recognized_extension = path.extension().is_some_and(|extension| {
            matches!(
                extension.to_string_lossy().as_ref(),
                "yaml" | "yml" | "json"
            )
        });
        let location = path.to_string_lossy().replace('\\', "/");
        let maintained_fixture = name.starts_with("inference_metadata")
            || location.contains("/tests/fixtures/")
            || location.contains("/examples/inference_metadata/");
        if !recognized_extension || !maintained_fixture {
            continue;
        }
        if let Some(pipeline) = nxrt_metadata::load_metadata(&path)
            .ok()
            .and_then(|metadata| metadata.pipeline)
        {
            let relative = path.strip_prefix(root).unwrap_or(&path);
            out.push((relative.display().to_string(), pipeline.workflow));
        }
    }
}

mod hosted_pcm_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_streaming_pcm.rs"
    ));
}
fn hosted_pcm_config() -> EngineConfig {
    EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cpu),
        ..Default::default()
    }
}
fn hosted_pcm_request() -> crate::GenerateRequest {
    let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 2;
    request.options.stop_on_eos = false;
    request.options.greedy = true;
    request.options.temperature = 0.;
    request
}
#[test]
fn original_hosted_decoder_keeps_composite_and_loaded_weights_for_structured_execution()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    hosted_pcm_source::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        hosted_pcm_source::Options::default(),
    );
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let components = metadata["pipeline"]["workflow"]["components"]
        .as_mapping_mut()
        .unwrap();
    let mut decoder = components
        .remove(serde_yaml::Value::String("decoder".into()))
        .unwrap();
    decoder["implementation"]["artifact"] =
        serde_yaml::Value::String("actual-target.onnx.textproto".into());
    components.insert(serde_yaml::Value::String("actual_target".into()), decoder);
    std::fs::rename(
        root.path().join("model.onnx.textproto"),
        root.path().join("actual-target.onnx.textproto"),
    )?;
    for node in metadata["pipeline"]["workflow"]["steps"][0]["steps"]
        .as_sequence_mut()
        .unwrap()
    {
        if node["component"].as_str() == Some("decoder") {
            node["component"] = serde_yaml::Value::String("actual_target".into());
        }
    }
    // State-service component aliases are original ABI facts too.
    if let Some(groups) =
        metadata["pipeline"]["workflow"]["serving"]["state_service"]["groups"].as_mapping_mut()
    {
        for (_, group) in groups {
            if let Some(ports) = group["binding"]["ports"].as_mapping_mut()
                && let Some(value) = ports.remove(serde_yaml::Value::String("decoder".into()))
            {
                ports.insert(serde_yaml::Value::String("actual_target".into()), value);
            }
        }
    }
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    let metadata = nxrt_metadata::load_metadata(&path)?;
    let workflow = &metadata.pipeline.as_ref().unwrap().workflow;
    assert!(!nxrt_metadata::is_single_decoder_workflow(workflow));
    assert!(!Engine::decode_core_covers(workflow, None));
    assert_eq!(
        nxrt_metadata::classify_workflow(workflow).decoder_component(),
        Some("actual_target")
    );
    let mut engine = Engine::from_dir(root.path(), hosted_pcm_config())?;
    let native = engine
        .native_session
        .as_ref()
        .context("actual original hosted Native decoder was not bound")?;
    assert!(
        engine
            .workflow
            .structured_decoder_shares_loaded_weights(native)?
    );
    assert!(
        engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .model_directory()
            .model_path
            .ends_with("actual-target.onnx.textproto")
    );
    assert!(!engine._prepared_model.as_ref().unwrap().is_imported());
    let before = engine
        .native_component_run_count()
        .context("actual hosted Native component counter is absent before structured execution")?;
    let output = engine.run_generation_outputs(crate::pipeline::PipelineGenerateRequest::new(
        hosted_pcm_request(),
    ))?;
    let audio = engine.encode_audio_output(
        &output,
        "audio",
        crate::pipeline::AudioOutputFormat::PcmF32Le,
    )?;
    let actual = audio
        .bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(actual, hosted_pcm_source::expected_f32(1, 2));
    assert_eq!(
        engine.native_component_run_count().context(
            "actual hosted Native component counter is absent after structured execution"
        )? - before,
        7,
        "one real empty-state initialization plus sequence inputs, structured decoder and waveform must execute in both iterations"
    );
    Ok(())
}
#[test]
fn original_hosted_source_preserves_interpreted_route_outside_serving_loop_coverage()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    hosted_pcm_source::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        hosted_pcm_source::Options::default(),
    );
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path)?)?;
    let body = metadata["pipeline"]["workflow"]["steps"][0]["steps"].clone();
    metadata["pipeline"]["workflow"]["steps"][0]["steps"] =
        serde_yaml::to_value(serde_json::json!([{"kind":"sequence","steps":body}]))?;
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    assert!(
        crate::pipeline::PreparedFileWorkflow::resolve(
            root.path(),
            &hosted_pcm_config(),
            &LoadOptions::default(),
            &onnx_model_package::SelectionRequest::default()
        )?
        .is_none()
    );
    Ok(())
}
#[test]
fn original_hosted_source_rejects_invalid_decoder_io_and_does_not_choose_two_decoders()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    hosted_pcm_source::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        hosted_pcm_source::Options::default(),
    );
    let path = root.path().join("inference_metadata.yaml");
    let original = std::fs::read_to_string(&path)?;
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&original)?;
    let decoder = metadata["pipeline"]["workflow"]["components"]["decoder"].clone();
    metadata["pipeline"]["workflow"]["components"]["other_target"] = decoder;
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    assert!(
        crate::pipeline::PreparedFileWorkflow::resolve(
            root.path(),
            &hosted_pcm_config(),
            &LoadOptions::default(),
            &onnx_model_package::SelectionRequest::default()
        )?
        .is_none()
    );
    let mut metadata: serde_yaml::Value = serde_yaml::from_str(&original)?;
    metadata["pipeline"]["workflow"]["components"]["decoder"]["ports"]["roles"]["nonexistent_logits"] =
        serde_yaml::Value::String("logits".into());
    std::fs::write(&path, serde_yaml::to_string(&metadata)?)?;
    let error = match crate::pipeline::PreparedFileWorkflow::resolve(
        root.path(),
        &hosted_pcm_config(),
        &LoadOptions::default(),
        &onnx_model_package::SelectionRequest::default(),
    ) {
        Err(error) => error,
        Ok(_) => anyhow::bail!("invalid original decoder roles were admitted"),
    };
    assert!(
        format!("{error:#}").contains("nonexistent_logits"),
        "{error:#}"
    );
    std::fs::write(&path, original)?;
    assert!(
        crate::pipeline::PreparedFileWorkflow::resolve(
            root.path(),
            &hosted_pcm_config(),
            &LoadOptions::default(),
            &onnx_model_package::SelectionRequest::default()
        )?
        .is_some()
    );
    Ok(())
}

/// The smallest complete single decoder: one ONNX graph, one runtime policy.
fn single_decoder_workflow() -> nxrt_metadata::WorkflowSpec {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/inference_metadata.yaml");
    nxrt_metadata::load_metadata(&path)
        .expect("the tiny-llm fixture must load")
        .pipeline
        .expect("the tiny-llm fixture declares a workflow")
        .workflow
}

/// The loader never routes a package the metadata layer calls composite.
///
/// The two adversarial shapes beneath it distinguish graph declarations
/// that superficially resemble a supported single-decoder workflow.
///
/// * *a decode contract with no roles* is the shape on which the loader's
///   own previous scan disagreed with the metadata layer, so restoring that
///   scan fails this assertion — verified by doing exactly that.
/// * *a binding wearing the decoder's roles* is the shape on which
///   `origin/main`'s **pair** disagreed: the contract-only cover check said
///   "the decode core has this" while role recognition, which counted
///   bindings as candidates, called the package composite. It is carried
///   here so the loader is exercised on it too;
///   `decoder_recognizer_agreement.rs` pins the recognition half.
#[test]
fn nothing_the_decode_core_covers_is_composite_elsewhere() {
    let mut corpus = maintained_workflows();

    // A `binding` wearing the decoder's roles. The old recognizer counted
    // every component as a decoder candidate, so two candidates made
    // `sole_decoder_component` yield `None` and `is_single_decoder_workflow`
    // therefore say "not a single decoder" — not because the graph count
    // rose, but because the decoder had become ambiguous. The contract-only
    // cover check meanwhile still said "the decode core has this".
    let mut binding_decoy = single_decoder_workflow();
    let decoder_roles = binding_decoy.components["decoder"].ports.roles.clone();
    binding_decoy
        .components
        .get_mut("token_policy")
        .expect("the fixture declares a token policy")
        .ports
        .roles = decoder_roles;
    corpus.push((
        "a token policy wearing the decoder's roles".into(),
        binding_decoy,
    ));

    // A decode contract with no roles to drive it. The old cover check read
    // only the contract id, so it handed this to an executor that resolves
    // its ABI from the roles and would have found none.
    let mut contract_without_roles = single_decoder_workflow();
    contract_without_roles
        .components
        .get_mut("decoder")
        .expect("the fixture declares a decoder")
        .ports
        .roles = std::collections::BTreeMap::new();
    corpus.push((
        "a decoder declaring the contract but no roles".into(),
        contract_without_roles,
    ));

    for (name, workflow) in corpus {
        if Engine::decode_core_covers(&workflow, None) {
            assert!(
                nxrt_metadata::is_single_decoder_workflow(&workflow),
                "{name}: the loader chose the fused executor for a package the metadata, CLI \
                     and server layers do not call a single decoder",
            );
        }
    }
}

/// The loader declines a decode contract that has no roles behind it.
///
/// Stated separately from the containment above because it is the stronger
/// claim: not merely that the two layers agree, but that this shape is
/// refused rather than routed to an executor with no ABI to drive it.
#[test]
fn the_loader_declines_a_decode_contract_with_no_roles() {
    let mut workflow = single_decoder_workflow();
    assert!(
        Engine::decode_core_covers(&workflow, None),
        "the unmodified fixture is exactly what the decode core covers",
    );
    workflow
        .components
        .get_mut("decoder")
        .expect("the fixture declares a decoder")
        .ports
        .roles = std::collections::BTreeMap::new();
    assert!(
        !Engine::decode_core_covers(&workflow, None),
        "a component naming the decode step without the roles that resolve its ABI must not \
             be handed to the fused executor",
    );
}
