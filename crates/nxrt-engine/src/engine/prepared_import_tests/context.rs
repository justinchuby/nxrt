use super::*;

#[test]
fn paired_split_decoder_and_companion_are_separate_original_groups_and_image_path_matches_unsplit()
{
    let root = tempfile::tempdir().unwrap();
    let decoder = oracle::Fixture::new(4, vec![4, 4]).bare_container();
    let vision =
        include_bytes!("../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf");
    let decoder_file = root.path().join("decoder");
    let vision_file = root.path().join("vision");
    std::fs::write(&decoder_file, &decoder).unwrap();
    std::fs::write(&vision_file, vision).unwrap();
    let mut plain_config = config();
    plain_config.mmproj = Some(GgufSourceSelection::Discover(vision_file));
    let mut plain = Engine::from_dir(&decoder_file, plain_config).unwrap();
    let mut roles = Vec::new();
    for (label, original) in [
        ("decoder", decoder.as_slice()),
        ("vision", vision.as_slice()),
    ] {
        let bytes = split_existing_fixture(original);
        let paths = (0..3)
            .map(|i| {
                root.path()
                    .join(format!("{label}-{:05}-of-00003.gguf", i + 1))
            })
            .collect::<Vec<_>>();
        for (path, bytes) in paths.iter().zip(bytes) {
            std::fs::write(path, bytes).unwrap()
        }
        roles.push(paths)
    }
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::exact(roles[1].clone()).unwrap());
    let selected = GgufSourceSelection::exact(roles[0].clone()).unwrap();
    let prepared =
        Engine::prepare_gguf_source(&selected, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(prepared.import().unwrap().sources.len(), 3);
    assert_eq!(prepared.import().unwrap().companion_sources.len(), 3);
    let ids = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .chain(prepared.import().unwrap().companion_sources.iter())
        .map(|s| s.mapping().identity())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ids.len(), 6);
    for path in roles.iter().flatten() {
        std::fs::remove_file(path).unwrap()
    }
    let decoder_ids = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .map(|source| source.mapping().identity())
        .collect::<std::collections::BTreeSet<_>>();
    let companion_ids = prepared
        .import()
        .unwrap()
        .companion_sources
        .iter()
        .map(|source| source.mapping().identity())
        .collect::<std::collections::BTreeSet<_>>();
    let mut split = Engine::from_prepared(prepared, policy).unwrap();
    let core_ids = split
        .native_session
        .as_ref()
        .unwrap()
        .inference_session()
        .initializer_store()
        .retained_external_mappings()
        .map(|mapping| mapping.identity())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(core_ids, decoder_ids);
    split
        .workflow
        .inspect_native_component_sessions(&mut |name, session| {
            let actual = session
                .initializer_store()
                .retained_external_mappings()
                .map(|mapping| mapping.identity())
                .collect::<std::collections::BTreeSet<_>>();
            match name {
                "vision" => assert_eq!(actual, companion_ids),
                "embedding" => assert_eq!(actual, decoder_ids),
                "empty_features" => assert!(actual.is_empty()),
                _ => panic!("unexpected component {name}"),
            }
        });
    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let options = crate::GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let plain_request = plain
        .image_request("a ", " b", image, options.clone())
        .unwrap();
    let expected = plain.generate_with_pipeline_request(plain_request).unwrap();
    let split_request = split.image_request("a ", " b", image, options).unwrap();
    let actual = split.generate_with_pipeline_request(split_request).unwrap();
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.finish_reason, expected.finish_reason);
    assert_eq!(
        split.native_session.as_ref().unwrap().current_len(),
        plain.native_session.as_ref().unwrap().current_len()
    );
}

#[test]
fn gguf_load_context_cap_changes_identity_and_real_bounds_with_small_host_retry() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("large-context-original.gguf");
    let original = context_mixed_fixture::MixedQwen4Fixture::with_context(1_048_576).single_file();
    std::fs::write(&path, &original).unwrap();
    let mut policy = config();
    use onnx_gguf_importer::qwen4exp_facts::{FactLimits, MixerRoles, Qwen4ExpDefinition};
    let index = nxrt_loader::gguf_index(&original, original.len() as u64).unwrap();
    let facts = Qwen4ExpDefinition::from_index(
        &index,
        FactLimits {
            max_layers: policy.onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.gguf_import.max_fact_values.get(),
            max_array_values: policy.gguf_import.max_fact_values.get(),
        },
    )
    .unwrap();
    let geometry = facts.geometry();
    let qsa_layers = facts
        .layers()
        .iter()
        .filter(|layer| !layer.mtp && matches!(&layer.mixer, MixerRoles::Qsa { .. }))
        .count();
    assert!(
        qsa_layers > 0,
        "reservation assertions require actual QSA state"
    );

    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&path, policy, None, ModelLoadControl::uncancelled()).unwrap()
    };
    let uncapped = prepare(&policy);
    let uncapped_id = uncapped.import().unwrap().identity;
    let error = match Engine::from_prepared(uncapped, policy.clone()) {
        Ok(_) => panic!("full source context must exceed explicit Host allowance"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("KV"), "{error:#}");
    policy.context_limit = std::num::NonZeroUsize::new(16);
    let capped = prepare(&policy);
    let imported = capped.import().unwrap();
    assert_eq!(imported.sources[0].mapping().bytes(), original.as_slice());
    assert_eq!(imported.effective_context, 16);
    assert_eq!(imported.source_context, 1_048_576);
    assert_ne!(imported.identity, uncapped_id);
    let capped_id = imported.identity;
    let mut incompatible = policy.clone();
    incompatible.context_limit = std::num::NonZeroUsize::new(17);
    let error = match Engine::from_prepared(capped.clone(), incompatible.clone()) {
        Ok(_) => panic!("changed effective context must require re-preparation"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("effective context"));
    assert_ne!(prepare(&incompatible).import().unwrap().identity, capped_id);
    let mut engine = Engine::from_prepared(capped, policy).unwrap();
    assert_eq!(
        engine.effective_max_context(&GenerateOptions::default()),
        Some(16)
    );
    let native = engine.native_decode_session_mut().unwrap();
    let (kv, _) = native.kv_reservation(16).unwrap();
    assert_eq!(
        kv,
        u64::try_from(
            qsa_layers
                * geometry.kv_heads
                * (geometry.key_width + geometry.value_width)
                * 16
                * std::mem::size_of::<f32>()
        )
        .unwrap(),
        "actual QSA layers/heads/KV widths determine the F32 reservation at context16"
    );
    let logits = native.decode(&[0, 1, 3], 0).unwrap();
    assert!(!logits.is_empty() && logits.iter().flatten().all(|v| v.is_finite()));
    let capped_logits = logits.iter().flatten().copied().collect::<Vec<_>>();
    let state16 = native.recurrent_state_reservation().unwrap().0;
    let prepared17 = prepare(&incompatible);
    let mut other = Engine::from_prepared(prepared17, incompatible).unwrap();
    let native17 = other.native_decode_session_mut().unwrap();
    assert_eq!(
        native17.recurrent_state_reservation().unwrap().0,
        state16
            + u64::try_from(
                qsa_layers
                    * (17_usize.div_ceil(geometry.compression)
                        - 16_usize.div_ceil(geometry.compression))
                    * geometry.index_width
                    * std::mem::size_of::<f32>()
            )
            .unwrap(),
        "pooled ceil(context/declared compression) grows by actual F32 index rows; fixed GDN/tail state stays identical"
    );
    let reference = native17.decode(&[0, 1, 3], 0).unwrap();
    near(
        &capped_logits,
        &reference.iter().flatten().copied().collect::<Vec<_>>(),
        "context cap changes capacity, not effective original coefficients",
    );
    let result = engine
        .generate(crate::GenerateRequest {
            prompt: crate::GeneratePrompt::TokenIds(vec![0, 1, 3]),
            options: GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            },
        })
        .unwrap();
    assert!(result.token_ids.len() <= 1);
    let mut above = config();
    above.context_limit = std::num::NonZeroUsize::new(2_097_152);
    let clamped = prepare(&above);
    assert_eq!(clamped.import().unwrap().effective_context, 1_048_576);
    assert_eq!(clamped.import().unwrap().identity, uncapped_id);
}

#[test]
fn explicit_context_ceiling_counts_actual_image_features_before_native_forward_and_retries()
-> anyhow::Result<()> {
    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let root = tempfile::tempdir()?;
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(
        &path,
        oracle::Fixture::new(4, vec![4, 4]).bare_container_with_context(32),
    )?;
    std::fs::write(
        &clip,
        include_bytes!("../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )?;
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(7);
    policy.mmproj = Some(GgufSourceSelection::Discover(clip));
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())?;
    assert_eq!(
        prepared
            .image_input_contract()
            .unwrap()
            .fixed_feature_positions()
            .unwrap(),
        4
    );
    let mut engine = Engine::from_prepared(prepared, policy)?;
    let options = crate::GenerateOptions {
        max_context: Some(64),
        max_new_tokens: 1,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };
    let before = engine.workflow.native_component_run_count();
    let error = match engine.image_request("a c ", " b", image, options.clone()) {
        Ok(_) => anyhow::bail!(
            "3 actual text +4 actual image positions fill cap7; generation must refuse"
        ),
        Err(error) => error,
    };
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<crate::ContextLimitError>()),
        "{error:#}"
    );
    assert_eq!(engine.workflow.native_component_run_count(), before);
    let retry = engine.image_request("a ", " b", image, options)?;
    engine.generate_with_pipeline_request(retry)?;
    assert!(engine.workflow.native_component_run_count().unwrap() > before.unwrap());
    Ok(())
}

#[test]
fn gguf_companion_config_binds_raw_identity_cold_selection_original_context_and_healthy_native_retry()
 {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    let config_path = root.path().join("config.json");
    let fixture = oracle::Fixture::gemma2(64);
    let config_value = fixture.gemma2_derived_config();
    let raw = serde_json::to_vec(&config_value).unwrap();
    std::fs::write(&path, fixture.bare_gemma2(false)).unwrap();
    std::fs::write(&config_path, &raw).unwrap();
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(4);
    let prepare = |policy: &EngineConfig| {
        Engine::prepare_model_source(&path, policy, None, ModelLoadControl::uncancelled())
    };
    let error = prepare(&policy)
        .err()
        .expect("missing original scalar must not be guessed from geometry");
    assert!(format!("{error:#}").contains("missing authoritative attention scale"));
    policy.gguf_import.hf_config = Some(config_path.clone());
    let original = prepare(&policy).unwrap();
    let imported = original.import().unwrap();
    assert_eq!(imported.source_context, 64);
    assert_eq!(imported.effective_context, 4);
    assert_eq!(imported.sources.len(), 1);
    assert!(imported.companion_sources.is_empty());
    assert_eq!(
        imported.config_sources[HF_CONFIG].source.bytes(),
        raw.as_slice()
    );
    let error = original
        .open_fixed_capacity_host_decoder(std::num::NonZeroUsize::new(1).unwrap())
        .err()
        .expect("fixed-capacity Host growth must reject admitted custom configuration");
    assert!(error.to_string().contains("custom model configuration"));
    let original_identity = imported.identity;
    let original_cache_key = crate::keyed_weights::GraphWeightFiles::from_prepared(imported)
        .unwrap()
        .prepared_identity()
        .unwrap();
    assert_eq!(
        original_cache_key.0, original_identity,
        "existing prepared graph/state cache consumes this product identity"
    );
    let assert_native = |prepared, policy: EngineConfig| {
        let mut engine = Engine::from_prepared(prepared, policy).unwrap();
        let actual = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &fixture.reference(&[1, 3, 2], 1., 1)["logits"],
            "original GGUF with explicitly selected companion",
        );
    };
    assert_native(original.clone(), policy.clone());
    let mut absent = policy.clone();
    absent.gguf_import.hf_config = None;
    assert!(
        Engine::from_prepared(original.clone(), absent.clone())
            .err()
            .unwrap()
            .to_string()
            .contains("configuration role set changed")
    );
    let other_path = root.path().join("other.json");
    std::fs::write(&other_path, &raw).unwrap();
    let mut other = policy.clone();
    other.gguf_import.hf_config = Some(other_path);
    assert!(
        Engine::from_prepared(original.clone(), other)
            .err()
            .unwrap()
            .to_string()
            .contains("configuration selection for role \"hf_config\" changed")
    );
    let replacement = root.path().join("replacement.json");
    let mut spaced = raw.clone();
    spaced.extend_from_slice(b"\n ");
    std::fs::write(&replacement, &spaced).unwrap();
    std::fs::rename(&replacement, &config_path).unwrap();
    original.checkpoint(ModelLoadPhase::ResolveModel).unwrap();
    let reformatted = prepare(&policy).unwrap();
    let changed_cache_key =
        crate::keyed_weights::GraphWeightFiles::from_prepared(reformatted.import().unwrap())
            .unwrap()
            .prepared_identity()
            .unwrap();
    assert_ne!(changed_cache_key.0, original_cache_key.0);
    assert_eq!(
        (changed_cache_key.1, changed_cache_key.2),
        (original_cache_key.1, original_cache_key.2),
        "original weight bytes/length stay the same; only config product identity changes"
    );
    assert_ne!(
        reformatted.import().unwrap().identity,
        original_identity,
        "exact raw config bytes, not only parsed semantic fields, bind prepared/cache identity"
    );
    assert_native(original, policy.clone());
    assert_native(reformatted.clone(), policy.clone());
    let malformed = vec![b' '; spaced.len()];
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .open(&config_path)
        .unwrap();
    std::io::Write::write_all(&mut file, &malformed).unwrap();
    drop(file);
    assert!(
        reformatted
            .checkpoint(ModelLoadPhase::ResolveModel)
            .is_err(),
        "in-place original config mutation must invalidate the pinned source"
    );
    assert!(
        prepare(&policy).is_err(),
        "malformed JSON cannot publish a prepared capability"
    );
    std::fs::write(&replacement, &raw).unwrap();
    std::fs::rename(&replacement, &config_path).unwrap();
    let healthy = prepare(&policy).unwrap();
    assert_eq!(healthy.import().unwrap().identity, original_identity);
    assert_native(healthy, policy.clone());
    // Release the last prepared mapping before truncating its original file.
    // Windows rejects truncation while a user-mapped section remains open.
    drop(reformatted);
    // Same original explicit-scale GGUF, same graph semantics: presence still
    // binds the supplied original config as a distinct semantic source role.
    std::fs::write(&path, fixture.bare_gemma2(true)).unwrap();
    let without = prepare(&absent).unwrap();
    let with = prepare(&policy).unwrap();
    assert_ne!(
        without.import().unwrap().identity,
        with.import().unwrap().identity
    );
    assert_native(without, absent);
    assert_native(with, policy);
}
