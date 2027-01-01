use super::*;

#[test]
fn bare_gguf_geometry_rejects_boolean_and_floating_wire_facts_with_actual_field_context() {
    for (key, kind, value) in [
        ("llama.block_count", 7, vec![1]),
        ("llama.embedding_length", 7, vec![1]),
        ("llama.attention.head_count", 7, vec![1]),
        (
            "llama.attention.head_count",
            6,
            3.5f32.to_le_bytes().to_vec(),
        ),
        ("llama.attention.head_count_kv", 7, vec![1]),
        ("llama.rope.dimension_count", 7, vec![1]),
        ("llama.attention.layer_norm_rms_epsilon", 7, vec![1]),
    ] {
        let source = tempfile::tempdir().unwrap();

        let path = source.path().join("wrong-wire-type.gguf");
        let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
        std::fs::write(
            &path,
            fixture.bare_container_overriding_fact(key, kind, value),
        )
        .unwrap();
        let error = Engine::from_dir(&path, config()).err().unwrap();
        assert!(format!("{error:#}").contains(key), "{key}: {error:#}");
    }
}

#[test]
fn bare_gguf_sparse_input_only_id_is_valid_even_above_tokenizer_entry_count() {
    let mut fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 13);
    fixture
        .weights
        .get_mut("output.weight")
        .unwrap()
        .truncate(7 * fixture.hidden);
    let values = &fixture.weights["output.weight"];
    let output = fixture
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap();
    output.2[0] = 7;
    output.3 = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tokenizer=serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":6,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5,"[EOS]":6,"only":12},"unk_token":"[UNK]"}}).to_string();
    let mut encoded = (tokenizer.len() as u64).to_le_bytes().to_vec();
    encoded.extend(tokenizer.as_bytes());
    let source = tempfile::tempdir().unwrap();

    let invalid = source.path().join("out-of-range.gguf");
    std::fs::write(
        &invalid,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container_overriding_fact(
            "tokenizer.huggingface.json",
            8,
            encoded.clone(),
        ),
    )
    .unwrap();
    let path = source.path().join("sparse.gguf");
    std::fs::write(
        &path,
        fixture.bare_container_overriding_fact("tokenizer.huggingface.json", 8, encoded),
    )
    .unwrap();
    let mut engine = Engine::from_dir(&path, config()).unwrap();
    assert_prepared_tokenizer_is_owned_not_a_fake_artifact(
        &engine,
        &path,
        nxrt_metadata::TokenizerArtifactFormat::GgufHuggingFaceJson,
    );
    let tokenizer = engine
        ._prepared_model
        .as_ref()
        .unwrap()
        .tokenizer()
        .unwrap();
    assert_eq!(tokenizer.inner().get_vocab_size(true), 8);
    assert_eq!(tokenizer.contiguous_token_id_prefix_len(), 7);
    assert_eq!(tokenizer.maximum_token_id(), Some(12));
    assert_eq!(tokenizer.encode("only").unwrap(), [12]);
    assert_eq!(tokenizer.decode(&[12]).unwrap(), "only");
    let prepared = engine._prepared_model.as_ref().unwrap();
    let portable = package_token(prepared, &path, &[12, 1, 3]);
    let mapping = prepared.import().unwrap().mapping.clone();
    for error in [
        Engine::from_dir(&invalid, config()).err().unwrap(),
        crate::engine::import_gguf(
            &invalid,
            mapping,
            crate::engine::GgufTarget::Package("decoder.onnx"),
        )
        .err()
        .unwrap(),
    ] {
        assert!(
            format!("{error:#}").contains("maximum input ID Some(12)"),
            "{error:#}"
        );
    }
    let expected = fixture.reference(&[12, 1, 3], 1.0, 1);
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[12, 1, 3], 0)
        .unwrap();
    assert_eq!(logits.get(0).unwrap().len(), 7);
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "sparse input-only row logits",
    );
    assert_eq!(
        portable,
        crate::sampling::sample_greedy(logits.get(2).unwrap())
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

// APFS enforces UTF-8 filenames at the filesystem boundary (Darwin R2
// actually returned EILSEQ before entering the production API). Keep this
// physical-name test on Unix filesystems that expose arbitrary byte names.
#[cfg(all(unix, not(target_os = "macos")))]
#[test]
fn bare_gguf_non_utf8_physical_filename_does_not_become_logical_state_identity() {
    use std::os::unix::ffi::OsStringExt;
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join(std::ffi::OsString::from_vec(
        b"physical-\xff-container".to_vec(),
    ));
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let policy = config();
    let first = Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
        .unwrap();
    let renamed = source.path().join("renamed-container");
    std::fs::rename(&path, &renamed).unwrap();
    let second =
        Engine::prepare_model_source(&renamed, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(
        first.import().unwrap().identity,
        second.import().unwrap().identity
    );
    assert_eq!(
        first.import().unwrap().sources[0].source().logical_label(),
        "source.gguf"
    );
}

#[cfg(not(feature = "native-cuda"))]
#[test]
fn bare_gguf_default_native_device_resolves_cpu_and_preserves_logits() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let root = tempfile::tempdir().unwrap();

    let path = root.path().join("auto-placement.gguf");
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let mut policy = config();
    policy.gguf_import = Default::default();
    policy.decode_backend = EngineConfig::default().decode_backend;
    policy.native_device = None;
    assert_eq!(policy.decode_backend, EngineDecodeBackend::Native);
    let mut engine = Engine::from_dir_with_session_options(
        &path,
        policy,
        LoadOptions::with_execution_provider(nxrt_runtime_config::EpSelection::new("cpu")),
    )
    .unwrap();
    assert_eq!(engine.decode_backend(), EngineDecodeBackend::Native);
    assert_eq!(
        engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .import()
            .unwrap()
            .device,
        crate::NativeDecodeDevice::Cpu
    );
    let expected = fixture.reference(&[1, 3, 2], 1.0, DataType::Float16.to_onnx());
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "automatically resolved Native CPU logits",
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

#[cfg(not(feature = "native-cuda"))]
#[test]
fn bare_gguf_prepared_auto_placement_is_frozen_and_rejects_explicit_device_change() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let root = tempfile::tempdir().unwrap();

    let path = root.path().join("frozen-placement.gguf");
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let mut policy = config();
    policy.gguf_import = Default::default();
    policy.native_device = None;
    let session_options =
        LoadOptions::with_execution_provider(nxrt_runtime_config::EpSelection::new("cpu"));
    let selection = onnx_model_package::SelectionRequest {
        execution_provider: Some("CPUExecutionProvider".to_owned()),
        ..Default::default()
    };
    let prepared = PreparedModel::resolve(
        &path,
        &policy,
        &session_options,
        &selection,
        None,
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let mut changed = policy.clone();
    changed.native_device = Some(crate::NativeDecodeDevice::Cuda { index: Some(0) });
    let error = match Engine::from_prepared(Arc::clone(&prepared), changed) {
        Ok(_) => panic!("a prepared source must reject an explicit placement change"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}")
            .contains("prepared GGUF was not admitted for the explicit Native CUDA plugin"),
        "{error:#}"
    );
    let mut engine = Engine::from_prepared(prepared, policy).unwrap();
    assert_eq!(
        engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .import()
            .unwrap()
            .device,
        crate::NativeDecodeDevice::Cpu
    );
    let expected = fixture.reference(&[1, 3, 2], 1.0, DataType::Float16.to_onnx());
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "frozen Native CPU placement retry logits",
    );
}

#[test]
fn bare_gguf_plugin_preparation_preserves_exact_placement_authority() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("plugin.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let mut policy = config();
    policy.native_device = Some(host_plugin(source.path()));
    let options =
        LoadOptions::with_execution_provider(nxrt_runtime_config::EpSelection::new("cpu"));
    let selection = onnx_model_package::SelectionRequest {
        execution_provider: Some("CPUExecutionProvider".into()),
        ..Default::default()
    };
    let prepared = PreparedModel::resolve(
        &path,
        &policy,
        &options,
        &selection,
        None,
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    assert_eq!(
        Some(prepared.import().unwrap().device.clone()),
        policy.native_device
    );
    assert_no_generated_key_mask(&prepared);
    prepared.validate_authority(&policy, None).unwrap();
    for change in 0..3 {
        let mut changed = policy.clone();
        let Some(crate::NativeDecodeDevice::Plugin {
            plugin_host_resources,
            dimension_overrides,
            require_full_graph,
            ..
        }) = &mut changed.native_device
        else {
            unreachable!()
        };
        match change {
            0 => *plugin_host_resources = None,
            1 => dimension_overrides.push(("input_ids".into(), 0, 1)),
            _ => *require_full_graph = true,
        }
        let error = prepared.validate_authority(&changed, None).unwrap_err();
        assert!(
            format!("{error:#}").contains("admitted Native placement"),
            "{error:#}"
        );
    }
    let mut unscoped = policy;
    let Some(crate::NativeDecodeDevice::Plugin {
        plugin_host_resources,
        ..
    }) = &mut unscoped.native_device
    else {
        unreachable!()
    };
    *plugin_host_resources = None;
    let prepared_unscoped = PreparedModel::resolve(
        &path,
        &unscoped,
        &options,
        &selection,
        None,
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    assert_eq!(
        Some(prepared_unscoped.import().unwrap().device.clone()),
        unscoped.native_device,
    );
    assert!(
        prepared_unscoped.import().unwrap().sources[0]
            .mapping()
            .admission()
            .is_some()
    );
    prepared_unscoped
        .validate_authority(&unscoped, None)
        .unwrap();
}

#[test]
fn bare_gguf_explicit_cuda_rejects_unverified_storage_before_source_admission() {
    let root = tempfile::tempdir().unwrap();

    let path = root.path().join("explicit-device.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let mut policy = config();
    policy.native_device = Some(crate::NativeDecodeDevice::Cuda { index: Some(0) });
    let error = match Engine::from_dir_with_session_options(
        &path,
        policy,
        LoadOptions::with_execution_provider(nxrt_runtime_config::EpSelection::new("cpu")),
    ) {
        Ok(_) => panic!("an unavailable accelerator must not fall back to CPU"),
        Err(error) => error,
    };
    let message = format!("{error:#}");
    assert!(
        message.contains("explicit Native CUDA bare GGUF requires indexed text with FP16 K/V"),
        "{message}"
    );
    assert_eq!(
        std::fs::read_dir(root.path()).unwrap().count(),
        1,
        "unsupported placement leaves only the immutable original source"
    );
}

#[test]
fn bare_gguf_explicit_cuda_prepared_authority_requires_the_pinned_route() -> anyhow::Result<()> {
    use crate::NativeDecodeDevice::{Cpu, Cuda};
    let pinned = Cuda { index: Some(0) };
    let mut config = EngineConfig::default();
    validate_prepared_gguf_cuda_request(&pinned, Some(0), &config)?;
    config.native_device = Some(Cuda { index: None });
    validate_prepared_gguf_cuda_request(&pinned, Some(0), &config)?;
    assert!(
        validate_prepared_gguf_cuda_request(&pinned, None, &config)
            .unwrap_err()
            .to_string()
            .contains("was not admitted")
    );
    for device in [Cpu, Cuda { index: Some(1) }] {
        config.native_device = Some(device);
        assert!(
            validate_prepared_gguf_cuda_request(&pinned, Some(0), &config)
                .unwrap_err()
                .to_string()
                .contains("pins the configured Native CUDA:0")
        );
    }
    config.native_device = None;
    config.gguf_import.fixed_attention = true;
    assert!(
        validate_prepared_gguf_cuda_request(&pinned, Some(0), &config)
            .unwrap_err()
            .to_string()
            .contains("no fixed-attention")
    );
    Ok(())
}

#[test]
fn bare_gguf_retained_amd_preparation_pins_roles_factory_and_budget() -> anyhow::Result<()> {
    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
    };
    let root = tempfile::tempdir()?;
    let path = root.path().join("retained.gguf");
    let library = root.path().join("inert-amd-image.txt");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )?;
    std::fs::write(&library, "not a loadable image")?;
    let library = library.canonicalize()?;
    let source = GgufSourceSelection::exact(vec![path.clone()])?;
    let device = |library: &std::path::Path, ordinal: &str, geometry| -> anyhow::Result<_> {
        let options = PluginSessionOptions::new([
            (
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            ),
            (
                "nxrt.pre_factory.amdgpu.device_ordinal".into(),
                ordinal.into(),
            ),
        ])?;
        // SAFETY: preparation validates the spec without opening the test image.
        let spec = unsafe {
            crate::StrictDevicePluginSpec::new(
                library.to_path_buf(),
                None,
                "amdgpu_ep",
                nxrt_ir::DeviceType::Rocm,
                options,
                PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
                geometry,
            )?
        };
        Ok(crate::NativeDecodeDevice::TrustedDevicePlugin(spec))
    };
    let mut config = EngineConfig {
        native_device: Some(device(&library, "0", PluginDeviceGeometry::Symbolic)?),
        context_limit: std::num::NonZeroUsize::new(12),
        ..Default::default()
    };
    config.limits.vram_limit = ResourceLimit::Bytes(1 << 20);
    let prepared =
        Engine::prepare_gguf_source(&source, &config, None, ModelLoadControl::uncancelled())?;
    assert_eq!(prepared.retained_amd_gguf_budget(), Some(1 << 20));
    let original = prepared.import().context("missing admitted GGUF source")?;
    assert_eq!(original.sources[0].source().path(), path.canonicalize()?);
    assert!(original.sources[0].mapping().admission().is_some());
    let abi = prepared
        .inference_metadata()
        .and_then(InferenceMetadata::decoder_io)
        .context("missing specialized decoder roles")?;
    assert!(
        abi.state_groups
            .iter()
            .flat_map(|group| &group.ports)
            .all(|port| port.contract.dtype == "float16"
                && port
                    .initializer
                    .as_ref()
                    .is_some_and(|seed| seed.contract.dtype == "float16"))
    );
    prepared.validate_authority(&config, None)?;
    let mut changed = config.clone();
    changed.native_device = None;
    prepared.validate_authority(&changed, None)?;
    changed.limits.vram_limit = ResourceLimit::Bytes(2 << 20);
    assert!(
        prepared
            .validate_authority(&changed, None)
            .unwrap_err()
            .to_string()
            .contains("pins a")
    );
    changed = config.clone();
    changed.native_device = Some(device(&library, "1", PluginDeviceGeometry::Symbolic)?);
    assert!(
        prepared
            .validate_authority(&changed, None)
            .unwrap_err()
            .to_string()
            .contains("admitted Native placement")
    );

    let absent = GgufSourceSelection::exact(vec![root.path().join("never-open.gguf")])?;
    changed.native_device = Some(device(&library, "0", PluginDeviceGeometry::Static)?);
    let refuse = |config: &EngineConfig| {
        Engine::prepare_gguf_source(&absent, config, None, ModelLoadControl::uncancelled())
            .err()
            .context("unsupported retained AMD config must be rejected")
    };
    assert!(
        refuse(&changed)?
            .to_string()
            .contains("symbolic Device profile")
    );
    #[cfg(unix)]
    {
        let alias = root.path().join("untrusted-alias.so");
        std::os::unix::fs::symlink(&library, &alias)?;
        changed.native_device = Some(device(&alias, "0", PluginDeviceGeometry::Symbolic)?);
        assert!(
            refuse(&changed)?
                .to_string()
                .contains("canonical plugin path")
        );
    }
    changed = config.clone();
    changed.gguf_import.cache_type_k = Some(ImportedKvStorage::Float32);
    assert!(refuse(&changed)?.to_string().contains("FP16 K/V"));
    changed = config.clone();
    changed.native_decode_batch = Some(2);
    assert!(
        refuse(&changed)?
            .to_string()
            .contains("one indexed token sequence")
    );
    changed = config.clone();
    changed.speculative_mode = crate::SpeculativeMode::PromptLookup {
        ngram: 2,
        max_tokens: 2,
    };
    assert!(refuse(&changed)?.to_string().contains("speculation"));
    changed = config.clone();
    changed.mmproj = Some(absent.clone());
    assert!(refuse(&changed)?.to_string().contains("companion"));
    changed.native_device = Some(crate::NativeDecodeDevice::Cpu);
    let cpu = Engine::prepare_gguf_source(
        &source,
        &EngineConfig {
            native_device: changed.native_device,
            ..Default::default()
        },
        None,
        ModelLoadControl::uncancelled(),
    )?;
    assert_eq!(cpu.retained_amd_gguf_budget(), None);
    assert!(cpu.validate_authority(&config, None).is_err());
    Ok(())
}
