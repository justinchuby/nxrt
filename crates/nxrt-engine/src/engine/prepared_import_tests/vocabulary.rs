use super::*;

#[test]
fn bare_gguf_engine_frontdoor_matches_scalar_logits_full_and_incremental_kv() {
    for (storage, dtype) in [
        (ImportedKvStorage::Float32, DataType::Float32),
        (ImportedKvStorage::Float16, DataType::Float16),
        (ImportedKvStorage::Bfloat16, DataType::BFloat16),
    ] {
        let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
        let root = tempfile::tempdir().unwrap();

        let path = root.path().join("no-extension-model");
        let original = fixture.bare_container();
        std::fs::write(&path, &original).unwrap();
        let mut policy = config();
        if storage == ImportedKvStorage::Float16 {
            policy.gguf_import = Default::default();
            assert_eq!(policy.gguf_import.kv_storage, storage);
        } else {
            policy.gguf_import.kv_storage = storage;
        }
        let mut engine = Engine::from_dir(&path, policy).unwrap();
        assert_no_generated_key_mask(engine._prepared_model.as_ref().unwrap());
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
        assert_eq!(tokenizer.encode("a c b").unwrap(), [1, 3, 2]);
        assert_eq!(tokenizer.decode(&[1, 3, 2]).unwrap(), "a c b");
        let expected = fixture.reference(&[1, 3, 2], 1.0, dtype.to_onnx());
        let logits = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &logits.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "full logits",
        );
        drop(logits);
        cache_oracle(&mut engine, &expected);
        engine.native_decode_session_mut().unwrap().reset().unwrap();
        let prefix = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3], 0)
            .unwrap();
        drop(prefix);
        let next = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[2], 2)
            .unwrap();
        let width = fixture.vocab;
        near(
            next.get(0).unwrap(),
            &expected["logits"][2 * width..],
            "incremental logits",
        );
        drop(next);
        cache_oracle(&mut engine, &expected);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            original,
            "source bytes are never copied over, rewritten or installed into cache"
        );
        drop(engine);
    }
}

#[test]
fn bare_gguf_without_disk_supports_real_loading_and_resource_refusals_allow_corrected_retry() {
    let root = tempfile::tempdir().unwrap();

    let path = root.path().join("model.gguf");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let good = config();
    assert!(good.limits.disk_spill_limit.is_none());
    Engine::from_dir(&path, good.clone()).unwrap();
    let mut bad = good.clone();
    bad.decode_backend = EngineDecodeBackend::Ort;
    let error = Engine::from_dir(&path, bad).err().unwrap();
    assert!(format!("{error:#}").contains("ORT"), "{error:#}");
    let mut bad = good.clone();
    bad.gguf_import.header_bytes = std::num::NonZeroUsize::new(16).unwrap();
    assert!(Engine::from_dir(&path, bad).is_err());
    let mut bad = good.clone();
    bad.limits.host_ram_limit = ResourceLimit::Bytes(1);
    assert!(Engine::from_dir(&path, bad).is_err());
    Engine::from_dir(&path, good).unwrap();
}

#[test]
fn bare_gguf_cancelled_hash_build_metadata_and_session_never_publish_and_retry() {
    for phase in [
        ModelLoadPhase::HashSource,
        ModelLoadPhase::BuildGraph,
        ModelLoadPhase::ParseMetadata,
        ModelLoadPhase::LoadSession,
        ModelLoadPhase::PublishModel,
    ] {
        let root = tempfile::tempdir().unwrap();

        let path = root.path().join("model.gguf");
        std::fs::write(
            &path,
            oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
        )
        .unwrap();
        let config = config();
        let control = ModelLoadControl::uncancelled();
        let cancel = control.clone();
        let control = control.with_phase_observer(Arc::new(move |current| {
            if current == phase {
                cancel.cancel()
            }
        }));
        let attempted = Engine::prepare_model_source(&path, &config, None, control)
            .and_then(|prepared| Engine::from_prepared(prepared, config.clone()));
        let error = attempted.err().unwrap();
        assert!(
            error
                .chain()
                .any(|e| e.downcast_ref::<crate::ModelLoadCancelled>().is_some()),
            "{phase:?}: {error:#}"
        );
        Engine::from_dir(&path, config).unwrap();
    }
}

#[test]
fn bare_gguf_pinned_original_source_survives_path_replacement_and_changed_payload_has_new_identity()
{
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("source.gguf");
    let original = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, original.bare_container()).unwrap();
    let policy = config();
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    let old_digest = prepared.import().unwrap().sources[0].digest();
    let mut changed = oracle::Fixture::new(12, vec![2, 4, 6]);
    let values = changed.weights.get_mut("output.weight").unwrap();
    for value in &mut *values {
        *value += 0.125;
    }
    let payload = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    changed
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap()
        .3 = payload;
    let replacement = source.path().join("replacement");
    std::fs::write(&replacement, changed.bare_container()).unwrap();
    std::fs::rename(&replacement, &path).unwrap();
    let mut old = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
    assert_prepared_tokenizer_is_owned_not_a_fake_artifact(
        &old,
        &path,
        nxrt_metadata::TokenizerArtifactFormat::GgufHuggingFaceJson,
    );
    let expected = original.reference(&[1, 3, 2], 1.0, 1);
    let rows = old
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &rows.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "pinned original source after replacement",
    );
    drop(rows);
    let fresh = Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
        .unwrap();
    assert_ne!(old_digest, fresh.import().unwrap().sources[0].digest());
    assert_ne!(
        prepared.import().unwrap().identity,
        fresh.import().unwrap().identity
    );
    let mut fresh_engine = Engine::from_prepared(fresh, policy).unwrap();
    let expected = changed.reference(&[1, 3, 2], 1.0, 1);
    let logits = fresh_engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "fresh changed source executes its actual new payload",
    );
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
}

#[cfg(unix)]
#[test]
fn bare_gguf_readonly_source_needs_no_source_directory_writes() {
    use std::os::unix::fs::PermissionsExt;
    struct Restore(std::path::PathBuf);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("physical-模型-container");
    let bytes = oracle::Fixture::new(12, vec![2, 4, 6]).bare_container();
    std::fs::write(&path, &bytes).unwrap();
    std::fs::set_permissions(source.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
    let _restore = Restore(source.path().to_path_buf());
    let engine = Engine::from_dir(&path, config()).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
    drop(engine);
}

#[test]
fn bare_gguf_concurrent_in_memory_preparation_uses_no_disk_and_keeps_real_sources() {
    use nxrt_memory_api::Tier;
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_container();
    std::fs::write(&path, &bytes).unwrap();
    let authority = shared_import_authority();
    let provider: Arc<crate::ResourceManager> = authority.clone();
    let policy = config();
    let mut threads = Vec::new();
    for _ in 0..2 {
        let path = path.clone();
        let policy = policy.clone();
        let provider = provider.clone();
        threads.push(std::thread::spawn(move || {
            Engine::prepare_model_source(
                &path,
                &policy,
                Some(provider),
                ModelLoadControl::uncancelled(),
            )
            .unwrap()
        }));
    }
    let models = threads
        .into_iter()
        .map(|thread| thread.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        models[0].import().unwrap().identity,
        models[1].import().unwrap().identity
    );
    assert_eq!(
        models[0].import().unwrap().sources[0].digest(),
        models[1].import().unwrap().sources[0].digest()
    );
    assert_eq!(authority.host_ledger().unwrap().used(Tier::Disk), 0);
    for prepared in models {
        let mut engine =
            Engine::from_prepared_with_resources(prepared, policy.clone(), provider.clone())
                .unwrap();
        let logits = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &logits.iter().flatten().copied().collect::<Vec<_>>(),
            &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
            "independent prepared source executes its real mapping",
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
    assert_eq!(authority.host_ledger().unwrap().used(Tier::Disk), 0);
}

#[test]
fn bare_gguf_prepared_foreign_authority_refuses_then_original_authority_retries() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    std::fs::write(&path, fixture.bare_container()).unwrap();
    let authority = shared_import_authority();
    let provider: Arc<crate::ResourceManager> = authority;
    let foreign: Arc<crate::ResourceManager> = shared_import_authority();
    let policy = config();
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let error = Engine::from_prepared_with_resources(prepared.clone(), policy.clone(), foreign)
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("different Host/process authority"),
        "{error:#}"
    );
    let mut engine = Engine::from_prepared_with_resources(prepared, policy, provider).unwrap();
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
        "same real authority healthy retry",
    );
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
}

#[test]
fn bare_gguf_packed_q4_engine_frontdoor_matches_authored_scalar_levels_and_kv() {
    for (storage, dtype) in [
        (ImportedKvStorage::Float32, DataType::Float32),
        (ImportedKvStorage::Float16, DataType::Float16),
    ] {
        let mut fixture = oracle::Fixture::new(32, vec![2, 4, 8]);
        fixture.pack_q4_0_weights();
        let source = tempfile::tempdir().unwrap();

        let path = source.path().join("packed.gguf");
        std::fs::write(&path, fixture.bare_container()).unwrap();
        let mut policy = config();
        if storage == ImportedKvStorage::Float16 {
            policy.gguf_import = crate::GgufImportPolicy {
                packed_activation_arithmetic: crate::ArithmeticPreference::FLOAT32,
                ..Default::default()
            };
            assert_eq!(policy.gguf_import.kv_storage, storage);
        } else {
            policy.gguf_import.kv_storage = storage;
        }
        let mut engine = Engine::from_dir(&path, policy).unwrap();
        let expected = fixture.reference(&[1, 3, 2], 1.0, dtype.to_onnx());
        let logits = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &logits.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "packed Q4 logits",
        );
        drop(logits);
        cache_oracle(&mut engine, &expected);
        engine.native_decode_session_mut().unwrap().reset().unwrap();
        let prefix = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3], 0)
            .unwrap();
        drop(prefix);
        let next = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[2], 2)
            .unwrap();
        near(
            next.get(0).unwrap(),
            &expected["logits"][2 * fixture.vocab..],
            "packed Q4 incremental logits",
        );
        drop(next);
        cache_oracle(&mut engine, &expected);
    }
}

#[test]
fn bare_gguf_raw_scored_vocabulary_runs_same_source_native_decoder_and_token_events() {
    let fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 259);
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("raw-vocabulary-container");
    std::fs::write(&path, fixture.bare_raw_vocabulary_container()).unwrap();
    let mut engine = Engine::from_dir(&path, config()).unwrap();
    let tokenizer = engine
        ._prepared_model
        .as_ref()
        .unwrap()
        .tokenizer()
        .unwrap();
    assert_eq!(tokenizer.encode("abc").unwrap(), [100, 101, 102]);
    assert_eq!(tokenizer.decode(&[100, 101, 102]).unwrap(), "abc");
    let expected = fixture.reference(&[100, 101, 102], 1.0, 1);
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[100, 101, 102], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "raw GGUF vocabulary logits",
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

#[test]
fn bare_gguf_input_only_token_id_uses_embedding_capacity_not_output_width() {
    let mut fixture = oracle::Fixture::with_vocab(12, vec![2, 4, 6], 259);
    fixture
        .weights
        .get_mut("output.weight")
        .unwrap()
        .truncate(258 * fixture.hidden);
    let values = &fixture.weights["output.weight"];
    let output = fixture
        .wire
        .iter_mut()
        .find(|row| row.0 == "output.weight")
        .unwrap();
    output.2[0] = 258;
    output.3 = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let source = tempfile::tempdir().unwrap();

    let path = source.path().join("input-only.gguf");
    std::fs::write(&path, fixture.bare_raw_vocabulary_container()).unwrap();
    let mut engine = Engine::from_dir(&path, config()).unwrap();
    let tokenizer = engine
        ._prepared_model
        .as_ref()
        .unwrap()
        .tokenizer()
        .unwrap();
    assert_eq!(tokenizer.inner().get_vocab_size(true), 259);
    assert_eq!(tokenizer.decode(&[258]).unwrap(), "�");
    assert_eq!(
        engine.metadata.model.as_ref().unwrap().vocab_size,
        Some(258)
    );
    let portable = package_token(
        engine._prepared_model.as_ref().unwrap(),
        &path,
        &[258, 100, 101],
    );
    let expected = fixture.reference(&[258, 100, 101], 1.0, 1);
    let logits = engine
        .native_decode_session_mut()
        .unwrap()
        .decode(&[258, 100, 101], 0)
        .unwrap();
    assert_eq!(logits.get(0).unwrap().len(), 258);
    assert_eq!(
        portable,
        crate::sampling::sample_greedy(logits.get(2).unwrap())
    );
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &expected["logits"],
        "input-only embedding row logits",
    );
    drop(logits);
    cache_oracle(&mut engine, &expected);
}

#[cfg(unix)]
#[test]
fn bare_gguf_changed_source_is_refused_before_execution_and_fresh_retry_is_healthy() {
    use std::io::Write;
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("model.gguf");
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_container();
    std::fs::write(&path, &bytes).unwrap();
    let policy = config();
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    // Appending keeps every original mapped byte readable while making the
    // actual opened-source extent witness invalid; no generated file is involved.
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(&[0])
        .unwrap();
    let error = Engine::from_prepared(prepared, policy.clone())
        .err()
        .unwrap();
    let message = format!("{error:#}");
    assert!(
        message.contains("source") && (message.contains("changed") || message.contains("length")),
        "{message}"
    );
    std::fs::write(&path, &bytes).unwrap();
    let mut retry = Engine::from_dir(&path, policy).unwrap();
    let logits = retry
        .native_decode_session_mut()
        .unwrap()
        .decode(&[1, 3, 2], 0)
        .unwrap();
    near(
        &logits.iter().flatten().copied().collect::<Vec<_>>(),
        &fixture.reference(&[1, 3, 2], 1.0, 1)["logits"],
        "fresh source retry",
    );
    assert_eq!(std::fs::read_dir(source.path()).unwrap().count(), 1);
}
