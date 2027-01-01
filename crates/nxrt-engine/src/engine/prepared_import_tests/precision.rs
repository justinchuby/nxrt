use super::*;

#[test]
fn bare_gguf_explicit_cuda_fp16_contract_checks_real_lowered_roles() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("typed-ports.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )?;
    let source = GgufSourceSelection::exact(vec![path])?;
    // Exercise the same explicit validity port without requiring a GPU.
    // An unpadded Host import intentionally omits it.
    let mut device = host_plugin(directory.path());
    let crate::NativeDecodeDevice::Plugin {
        dimension_overrides,
        ..
    } = &mut device
    else {
        unreachable!();
    };
    dimension_overrides.push(("attention_mask".into(), 0, 1));
    let config = EngineConfig {
        native_device: Some(device),
        context_limit: std::num::NonZeroUsize::new(12),
        ..Default::default()
    };
    let prepared =
        Engine::prepare_gguf_source(&source, &config, None, ModelLoadControl::uncancelled())?
            .for_execution(&config.gguf_import)?;
    let imported = prepared
        .import()
        .context("expected original admitted graph")?;
    let abi = prepared
        .inference_metadata()
        .and_then(InferenceMetadata::decoder_io)
        .context("expected typed decoder ABI")?;
    let graph = prepared.execution_graph(imported);
    validate_configured_cuda_gguf_graph(graph, abi, 12)?;

    let mut bad_logits = graph.clone();
    let logits = *bad_logits
        .outputs()
        .iter()
        .find(|&&id| bad_logits.value(id).name.as_deref() == abi.logits_output.as_deref())
        .context("expected logits output")?;
    bad_logits.value_mut(logits).set_dtype(DataType::Float16);
    assert!(
        validate_configured_cuda_gguf_graph(&bad_logits, abi, 12)
            .unwrap_err()
            .to_string()
            .contains("selected logits must be FP32")
    );

    let mut malformed = abi.clone();
    malformed.state_groups[0].update = None;
    assert!(
        validate_configured_cuda_gguf_graph(graph, &malformed, 12)
            .unwrap_err()
            .to_string()
            .contains("bounded, separate-owner")
    );
    let mut malformed = abi.clone();
    malformed.state_groups[0].ports[0].maximum_extent = Some(10);
    assert!(
        validate_configured_cuda_gguf_graph(graph, &malformed, 12)
            .unwrap_err()
            .to_string()
            .contains("declared context bound 12")
    );
    let mut malformed = abi.clone();
    malformed.attention_mask_input = malformed.position_ids_input.clone();
    assert!(
        validate_configured_cuda_gguf_graph(graph, &malformed, 12)
            .unwrap_err()
            .to_string()
            .contains("mask [batch, past+query]")
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
fn bare_gguf_explicit_cuda_missing_plugin_never_admits_weights() -> anyhow::Result<()> {
    const CHILD: &str = "NXRT_TEST_EXPLICIT_GGUF_CUDA_MISSING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let directory = tempfile::tempdir()?;
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "bare_gguf_explicit_cuda_missing_plugin_never_admits_weights",
                "--nocapture",
            ])
            .env(CHILD, directory.path())
            .env(
                nxrt_session::plugin_interop::cuda::CUDA_EP_LIB_ENV,
                directory.path().join("missing.so"),
            )
            .output()?;
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }
    let missing_source =
        std::path::PathBuf::from(std::env::var_os(CHILD).context("expected child fixture root")?)
            .join("must-not-open.gguf");
    let source = GgufSourceSelection::exact(vec![missing_source])?;
    let config = EngineConfig {
        native_device: Some(crate::NativeDecodeDevice::Cuda { index: None }),
        ..Default::default()
    };
    let Err(error) =
        Engine::prepare_gguf_source(&source, &config, None, ModelLoadControl::uncancelled())
    else {
        anyhow::bail!("missing plugin cannot admit weights or fall back to CPU");
    };
    let reason = format!("{error:#}");
    assert!(
        reason.contains("before admitting the bare GGUF source")
            && reason.contains("no fallback was performed"),
        "{reason}"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(not(feature = "gpu-tests"), ignore)]
#[test]
fn bare_gguf_loads_and_generates_repeatedly_on_automatic_native_cuda() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("cuda-bare.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();

    let cpu_policy = config();
    let mut cpu_engine = Engine::from_dir(&path, cpu_policy).unwrap();
    let mut cuda_policy = config();
    cuda_policy.native_device = None;
    let mut cuda_engine = Engine::from_dir_with_session_options(
        &path,
        cuda_policy.clone(),
        LoadOptions::with_execution_provider(nxrt_runtime_config::EpSelection::new("cuda")),
    )
    .unwrap();
    let prepared = Arc::clone(cuda_engine._prepared_model.as_ref().unwrap());
    assert_eq!(
        prepared.import().unwrap().device,
        crate::NativeDecodeDevice::Cuda { index: Some(0) }
    );
    cuda_policy.native_device = Some(crate::NativeDecodeDevice::Cuda { index: Some(0) });
    let Err(error) = Engine::from_prepared(prepared, cuda_policy) else {
        panic!("an explicit selector must not reopen an automatically prepared built-in decoder");
    };
    assert!(format!("{error:#}").contains("was not admitted for the explicit Native CUDA plugin"));

    let make_req = || crate::GenerateRequest {
        prompt: crate::GeneratePrompt::TokenIds(vec![0, 1, 3]),
        options: GenerateOptions {
            max_new_tokens: 4,
            ..Default::default()
        },
    };
    let cpu_tokens = cpu_engine.generate(make_req()).unwrap().token_ids;
    assert!(!cpu_tokens.is_empty());

    // Two consecutive callback-driven generations exercise maskless CUDA decode
    // and `generate_bound_with_callback_and_staged_observer` preserving the
    // bound logical owner across requests without losing the device binding.
    for run in 0..2 {
        let mut streamed = Vec::new();
        let mut callback = |tok: crate::GenerateToken| {
            streamed.push(tok.token_id);
            Ok(())
        };
        let res = cuda_engine
            .generate_with_callback(make_req(), Some(&mut callback))
            .unwrap();
        assert_eq!(
            res.token_ids, cpu_tokens,
            "run {run}: CUDA bare-GGUF tokens diverged from CPU reference"
        );
        assert_eq!(streamed, cpu_tokens);
    }
}

#[test]
fn bare_gguf_primary_and_factory_worker_share_original_mapping_until_last_backing_drops() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let provider: Arc<crate::ResourceManager> = shared_import_authority();
    let policy = config();
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    // This clone owns the actual admitted map, not an invented identity witness.
    let last_backing = prepared.import().unwrap().sources[0].mapping().clone();
    let original_id = last_backing.identity();
    let original_ptr = last_backing.bytes().as_ptr();
    let original_len = last_backing.bytes().len();
    let admission = Arc::downgrade(last_backing.admission().unwrap());
    let mut primary =
        Engine::from_prepared_with_resources(prepared.clone(), policy.clone(), provider.clone())
            .unwrap();
    let factory = primary
        .native_cpu_worker_factory(path, policy, provider.clone())
        .unwrap();
    let mut worker = factory.build_worker().unwrap();
    for engine in [&mut primary, &mut worker] {
        let session = engine
            .native_decode_session_mut()
            .unwrap()
            .inference_session();
        let store = session.initializer_store();
        let mappings: Vec<_> = store.retained_external_mappings().collect();
        assert_eq!(mappings.len(), 1, "no independently mapped worker source");
        assert_eq!(mappings[0].identity(), original_id);
        assert_eq!(mappings[0].bytes().as_ptr(), original_ptr);
        assert_eq!(mappings[0].bytes().len(), original_len);
        let mut external_weights = 0;
        for weight in store.weights.values() {
            if let Some((mapping_id, offset, len)) = store.external_mmap_provenance(weight) {
                external_weights += 1;
                assert_eq!(mapping_id, original_id);
                assert!(offset.checked_add(len).unwrap() <= original_len);
            }
        }
        assert!(
            external_weights > 0,
            "actual initializers must bind the admitted map"
        );
    }
    // The actual worker must remain executable after all front-door/factory and
    // primary owners are gone; its own graph/store keep the original map alive.
    drop(prepared);
    drop(factory);
    drop(primary);
    let logits = worker
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
        "real factory worker after primary/prepared drop",
    );
    drop(logits);
    drop(worker);
    drop(provider);
    assert!(
        admission.upgrade().is_some(),
        "last actual mapping retains its original admission owner"
    );
    assert_eq!(last_backing.bytes().as_ptr(), original_ptr);
    drop(last_backing);
    assert!(
        admission.upgrade().is_none(),
        "last backing drop releases its actual admission owner without a cycle"
    );
}

#[test]
fn bare_gguf_identity_binds_graph_and_tokenizer_without_source_paths() -> anyhow::Result<()> {
    use sha2::{Digest, Sha256};
    let root = tempfile::tempdir()?;
    let bytes = oracle::Fixture::new(4, vec![4, 4]).bare_container();
    let prepare = |name: &str| {
        let path = root.path().join(name);
        std::fs::write(&path, &bytes)?;
        Engine::prepare_model_source(&path, &config(), None, ModelLoadControl::uncancelled())
    };
    let first = prepare("first")?;
    let second = prepare("second")?;
    let imported = first.import().unwrap();
    assert_eq!(imported.identity, second.import().unwrap().identity);

    let digest = |graph: &nxrt_ir::Graph, tokenizer: &Tokenizer| -> anyhow::Result<[u8; 32]> {
        let mut hash = Sha256::new();
        super::super::hash_gguf_program(&mut hash, graph, tokenizer)?;
        Ok(hash.finalize().into())
    };
    let original = digest(&imported.graph, &imported.tokenizer)?;
    let mut changed = imported.graph.clone();
    let node = changed.topological_order()?[0];
    changed
        .node_mut(node)
        .attributes_mut()
        .insert("axis".into(), nxrt_ir::Attribute::Int(123));
    assert_ne!(original, digest(&changed, &imported.tokenizer)?);
    let other = Tokenizer::from_json_bytes(
        br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"?":0},"unk_token":"?"}}"#,
        "alternate vocabulary",
    )?;
    assert_ne!(original, digest(&imported.graph, &other)?);
    Ok(())
}

#[test]
fn bare_gguf_portable_state_survives_relocation_and_rejects_changed_kv() -> anyhow::Result<()> {
    use crate::{GeneratePrompt, GenerateRequest, NativeStateFileLimits, NativeStateFilePolicy};
    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder.gguf");
    let moved = root.path().join("moved.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, fixture.bare_container())?;
    let mut policy = config();
    policy.native_state_files = NativeStateFilePolicy::Required;
    policy.gguf_import.kv_storage = ImportedKvStorage::Float32;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 3]));
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.max_new_tokens = 1;
    let mut saved = Vec::new();
    let expected = {
        let mut source = Engine::from_dir(&path, policy.clone())?;
        let session = source.create_session()?;
        source.generate_in_session(session, request.clone())?;
        source.write_native_session_state(session, &mut saved, NativeStateFileLimits::default())?;
        source
            .generate_in_session(session, request.clone())?
            .token_ids
    };
    std::fs::rename(path, &moved)?;
    let restore = |source: &std::path::Path, policy| -> anyhow::Result<_> {
        let mut engine = Engine::from_dir(source, policy)?;
        let session = engine.create_session()?;
        let result = engine.restore_native_session_state(
            session,
            &mut std::io::Cursor::new(&saved),
            NativeStateFileLimits::default(),
        );
        Ok((engine, session, result))
    };
    let (mut engine, session, result) = restore(&moved, policy.clone())?;
    result?;
    assert_eq!(
        engine.generate_in_session(session, request)?.token_ids,
        expected
    );
    // Keep weights, graph, model geometry and token IDs unchanged. Only
    // the spelling of a vocabulary entry differs from the saved session.
    let key = "tokenizer.huggingface.json";
    let (_, _, encoded) = fixture
        .bare_facts(128)
        .into_iter()
        .find(|row| row.0 == key)
        .unwrap();
    let mut doc: Value = serde_json::from_slice(&encoded[8..])?;
    let vocab = doc["model"]["vocab"].as_object_mut().unwrap();
    let id = vocab.remove("a").unwrap();
    vocab.insert("A".into(), id);
    let changed = serde_json::to_vec(&doc)?;
    let mut encoded = (changed.len() as u64).to_le_bytes().to_vec();
    encoded.extend(changed);
    let alternate = root.path().join("alternate.gguf");
    std::fs::write(
        &alternate,
        fixture.bare_container_overriding_fact(key, 8, encoded),
    )?;
    let (_, _, result) = restore(&alternate, policy.clone())?;
    let reason = format!(
        "{:#}",
        result.expect_err("changed tokenizer must reject saved state")
    );
    assert!(reason.contains("model identity differs"), "{reason}");
    policy.gguf_import.kv_storage = ImportedKvStorage::Float16;
    let (_, _, result) = restore(&moved, policy)?;
    assert!(
        result.is_err(),
        "changed KV storage must refuse the saved state"
    );
    Ok(())
}

#[test]
fn paired_gguf_identity_binds_each_components_admitted_weights() -> anyhow::Result<()> {
    use crate::pipeline::NativeComponentGraph;
    use sha2::{Digest, Sha256};

    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(&path, oracle::Fixture::new(4, vec![4, 4]).bare_container())?;
    std::fs::write(
        &clip,
        include_bytes!("../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )?;
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(clip));
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
    let graphs = &prepared
        .import()
        .unwrap()
        .paired_workflow
        .as_ref()
        .unwrap()
        .graphs;
    let digest = |weights| -> anyhow::Result<[u8; 32]> {
        let component = NativeComponentGraph {
            graph: graphs["vision"].graph.clone(),
            weights,
        };
        let mut hash = Sha256::new();
        super::super::hash_gguf_components(
            &mut hash,
            &std::collections::BTreeMap::from([("vision".into(), component)]),
        )?;
        Ok(hash.finalize().into())
    };
    assert_ne!(
        digest(graphs["vision"].weights.clone())?,
        digest(graphs["decoder"].weights.clone())?
    );
    let error = digest(vec![nxrt_session::KeyedWeightFile::gguf(path)]).unwrap_err();
    assert!(error.to_string().contains("path-only weight binding"));
    Ok(())
}

#[test]
fn paired_gguf_interpreted_worker_admits_without_portable_files() -> anyhow::Result<()> {
    use nxrt_metadata::{OutputStage, WorkflowOutput, WorkflowOutputFamily, WorkflowOutputRole};
    use sha2::Digest;
    use std::collections::BTreeMap;

    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(&path, oracle::Fixture::new(4, vec![4, 4]).bare_container())?;
    std::fs::write(
        &clip,
        include_bytes!("../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )?;
    let provider: Arc<crate::ResourceManager> = shared_import_authority();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(clip));
    policy.native_state_files = crate::NativeStateFilePolicy::Disabled;
    let mut prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )?;
    let metadata_path = root.path().join("inference_metadata.json");
    {
        let imported = Arc::get_mut(
            Arc::get_mut(&mut prepared)
                .unwrap()
                .imported
                .as_mut()
                .unwrap(),
        )
        .unwrap();
        let product = Arc::get_mut(imported.paired_workflow.as_mut().unwrap()).unwrap();
        let graph = product.graphs.remove("decoder").unwrap();
        let component =
            super::super::super::prepared_image::graph_component(&graph.graph, None, &[])?;
        let mut workflow = product.directory.spec.workflow.clone();
        workflow.manifest = serde_json::from_value(serde_json::json!({}))?;
        workflow.inputs = component
            .ports
            .inputs
            .iter()
            .map(|(name, contract)| {
                (
                    name.clone(),
                    super::super::super::prepared_image::application(name, contract.clone(), false),
                )
            })
            .collect();
        workflow.outputs = component
            .ports
            .outputs
            .iter()
            .map(|(name, contract)| {
                (
                    name.clone(),
                    WorkflowOutput {
                        contract: contract.clone(),
                        role: WorkflowOutputRole::Tensor,
                        family: WorkflowOutputFamily::Materialized,
                        value_range: None,
                        stage: OutputStage::PreAdapter,
                        media: None,
                    },
                )
            })
            .collect();
        workflow.steps = vec![nxrt_metadata::WorkflowStep::Invoke {
            component: "decoder".into(),
            inputs: workflow
                .inputs
                .keys()
                .map(|name| (name.clone(), name.clone()))
                .collect(),
            outputs: workflow
                .outputs
                .keys()
                .map(|name| (name.clone(), name.clone()))
                .collect(),
            state_groups: Default::default(),
        }];
        workflow.components = BTreeMap::from([("decoder".into(), component)]).into();
        workflow.state.clear();
        workflow.effects.clear();
        workflow.serving = None;
        product.directory.spec.workflow = workflow;
        product.directory.spec.additional_workflows.clear();
        product.directory.preprocessing = None;
        let document = serde_json::json!({
            "schema_version": imported.metadata.schema_version,
            "pipeline": {
                "workflow": &product.directory.spec.workflow,
            },
        });
        std::fs::write(&metadata_path, serde_json::to_vec(&document)?)?;
        let metadata = nxrt_metadata::load_metadata(&metadata_path)?;
        product.directory.metadata = Some(metadata.clone());
        product.directory.metadata_path = Some(metadata_path.clone());
        imported.metadata = metadata;
        product.graphs = BTreeMap::from([("decoder".into(), graph)]);
        assert!(!product.uses_hosted_decoder());
        let mut identity = sha2::Sha256::new();
        crate::state_identity::part(&mut identity, &imported.identity);
        crate::state_identity::canonical(&mut identity, &document)?;
        imported.identity = identity.finalize().into();
    }
    let directory = nxrt_model_io::ModelDirectory {
        metadata_path: Some(metadata_path),
        ..prepared.directory.clone()
    };
    Arc::get_mut(&mut prepared).unwrap().directory = directory;
    let primary =
        Engine::from_prepared_with_resources(prepared.clone(), policy.clone(), provider.clone())?;
    assert!(!primary.holds_decode_core());
    assert!(primary.workflow.portable_identity().is_err());
    assert!(primary.workflow.native_component_run_count().is_some());
    let factory =
        primary.native_cpu_worker_factory(path.clone(), policy.clone(), provider.clone())?;
    let mut worker = factory.build_worker()?;
    assert!(!worker.holds_decode_core());
    assert!(Arc::ptr_eq(
        worker._prepared_model.as_ref().unwrap(),
        &prepared
    ));
    assert!(worker.workflow.portable_identity().is_err());
    worker._prepared_model = None;
    let error = match worker.native_cpu_worker_factory(path, policy, provider) {
        Ok(_) => panic!("a live component alone cannot replace its original paired-source proof"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("portable Native CPU workflow"),
        "{error:#}"
    );
    Ok(())
}

#[test]
fn ordinary_native_workflow_worker_still_requires_portable_identity() -> anyhow::Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/decoder");
    let provider: Arc<crate::ResourceManager> = shared_import_authority();
    let mut policy = config();
    policy.native_state_files = crate::NativeStateFilePolicy::Disabled;
    let engine = Engine::from_dir_with_resources(&path, policy.clone(), provider.clone())?;
    assert!(!engine.holds_decode_core());
    assert!(
        engine
            .native_cpu_worker_factory(path.clone(), policy.clone(), provider.clone())
            .is_err()
    );
    policy.native_state_files = crate::NativeStateFilePolicy::Required;
    let engine = Engine::from_dir_with_resources(&path, policy.clone(), provider.clone())?;
    let identity = engine.workflow.portable_identity()?;
    let worker = engine
        .native_cpu_worker_factory(path, policy, provider)?
        .build_worker()?;
    assert_eq!(worker.workflow.portable_identity()?, identity);
    Ok(())
}
