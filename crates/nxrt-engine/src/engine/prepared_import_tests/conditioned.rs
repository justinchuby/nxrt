use super::*;

#[test]
#[cfg(feature = "native-cuda")]
#[ignore = "requires pinned Omni originals, an isolated Native CUDA device, and NXRT_CUDA_KV_MAX_LEN=50"]
fn original_windowed_cuda_loaded_limit_caps_generation() -> anyhow::Result<()> {
    let (policy, decoder, _) = original_windowed_cuda_fixture()?;
    assert!(policy.context_limit.is_some_and(|limit| limit.get() > 51));
    let prepared =
        Engine::prepare_model_source(&decoder, &policy, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(Arc::clone(&prepared), policy)?;
    let native = engine
        .native_session
        .as_ref()
        .context("missing governed CUDA decoder")?;
    assert!(native.commits_on_demand());
    assert!(!native.supports_past_snapshots());
    assert_eq!(
        native.inference_session().device_id(),
        nxrt_ir::DeviceId::cuda(0)
    );
    assert!(
        native
            .inference_session()
            .heterogeneous_placement_report()
            .is_none()
    );
    let before = engine
        .native_cuda_debug_stats()
        .context("missing loaded CUDA capacity")?;
    assert_eq!(before.hard_max_len, 50, "run with NXRT_CUDA_KV_MAX_LEN=50");
    assert!(!before.graph.enabled);

    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let frame = original_windowed_image_frame(&prepared, image)?;
    assert_eq!(frame.prompt_rows(), 49);
    let result = engine.generate_prepared_windowed_cuda(
        frame,
        GenerateOptions {
            max_context: None,
            max_new_tokens: 2,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        },
        None,
    )?;
    let prompt_rows = result
        .timings
        .as_ref()
        .context("missing native generation timings")?
        .prompt_tokens;
    let after = engine
        .native_cuda_debug_stats()
        .context("missing final CUDA state")?;
    eprintln!(
        "Omni loaded generation limit: hard_rows={} prompt_rows={prompt_rows} requested_new=2 tokens={:?} finish={:?} scheduler_cap={:?} prefix_hit={} retained={} logical_rows={} owners={}",
        before.hard_max_len,
        result.token_ids,
        result.finish_reason,
        result.budget_cap,
        result.prefix_cache_hit_len,
        result.retained_cache_tokens,
        after.logical_len,
        engine.native_sessions.len(),
    );
    assert_eq!(prompt_rows, 49);
    assert_eq!(result.token_ids.len(), 1);
    assert!(
        result.budget_cap.is_none(),
        "scheduler byte pressure must not cap the request"
    );
    assert_eq!(result.prefix_cache_hit_len, 0);
    assert_eq!(result.retained_cache_tokens, 0);
    assert!(engine.native_sessions.is_empty());
    assert!(engine.native_active_session.is_none());
    assert!(engine.native_default_session.is_none());
    assert_eq!(after.logical_len, 0);
    assert_eq!(after.graph.captures, 0);
    assert_eq!(after.graph.replays, 0);
    assert_eq!(after.graph.fallbacks, 0);
    assert_eq!(after.kv_transfers.host_download_bytes, 0);
    assert_eq!(result.finish_reason, crate::FinishReason::Length);
    Ok(())
}

#[test]
fn paired_native_context_uses_model_authority_and_real_media_positions_at_length_boundary()
-> anyhow::Result<()> {
    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let other_image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
    for model_max in [7_u32, 32] {
        let root = tempfile::tempdir()?;
        let path = root.path().join("decoder");
        let clip = root.path().join("vision");
        std::fs::write(
            &path,
            oracle::Fixture::new(4, vec![4, 4]).bare_container_with_context(model_max),
        )?;
        std::fs::write(
            &clip,
            include_bytes!(
                "../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf"
            ),
        )?;
        let mut policy = config();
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
            max_context: Some(8),
            max_new_tokens: 3,
            greedy: true,
            stop_on_eos: false,
            ..Default::default()
        };
        assert_eq!(
            engine.effective_max_context(&options),
            Some(usize::try_from(model_max)?)
        );
        if model_max == 7 {
            let before = engine.workflow.native_component_run_count();
            let error = match engine.image_request("a c ", " b", image, options.clone()) {
                Ok(_) => anyhow::bail!(
                    "physical prompt filling model context must reject before execution"
                ),
                Err(error) => error,
            };
            assert!(format!("{error:#}").contains("leaving no generation room"));
            assert_eq!(engine.workflow.native_component_run_count(), before);
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
            let first = engine.image_request("a ", " b", image, options.clone())?;
            let first = engine.generate_with_pipeline_request(first)?;
            assert_eq!(first.token_ids.len(), 1);
            assert_eq!(first.finish_reason, crate::FinishReason::Length);
            assert_eq!(first.timings.as_ref().unwrap().prompt_tokens, 6);
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 6);
            let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
            let control = crate::pipeline::GenerationControl::new().with_checkpoint(|boundary| {
                if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                    anyhow::bail!("cancel bounded replacement image after real forward");
                }
                Ok(())
            });
            let request = engine
                .image_request("a ", " b", other_image, options.clone())?
                .with_generation_control(control);
            let error = engine
                .generate_with_pipeline_request(request)
                .expect_err("cancel must abort the new image turn");
            assert!(format!("{error:#}").contains("cancel bounded replacement image"));
            let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(actual.len(), baseline.len());
            assert_eq!(actual.host_contents(), baseline.host_contents());
            assert_eq!(actual.cpu_kv_snapshot(), baseline.cpu_kv_snapshot());
            assert_eq!(actual.semantic_contents(), baseline.semantic_contents());
            let retry = engine.image_request("a ", " b", image, options.clone())?;
            let retry = engine.generate_with_pipeline_request(retry)?;
            assert_eq!(retry.token_ids, first.token_ids);
            assert_eq!(retry.finish_reason, crate::FinishReason::Length);
            assert_eq!(retry.prefix_cache_hit_len, 0);
        } else {
            // Ten physical positions exceed fallback8, but metadata32 is the
            // authoritative context exactly as it is for ordinary text requests.
            let request = engine.image_request("a a a a a ", " b", image, options)?;
            let result = engine.generate_with_pipeline_request(request)?;
            assert_eq!(result.token_ids.len(), 3);
            assert_eq!(result.timings.as_ref().unwrap().prompt_tokens, 10);
            assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 12);
            assert_eq!(result.prefix_cache_hit_len, 0);
        }
        assert_eq!(
            std::fs::read_dir(root.path())?.count(),
            2,
            "direct graph load must not materialize ONNX/cache artifacts"
        );
    }
    Ok(())
}

#[test]
fn paired_host_admits_full_preprocessing_but_bare_core_still_refuses_its_extension() {
    let root = tempfile::tempdir().unwrap();
    let decoder = root.path().join("decoder");
    let vision = root.path().join("vision");
    std::fs::write(
        &decoder,
        oracle::Fixture::new(4, vec![4, 4]).bare_container(),
    )
    .unwrap();
    std::fs::write(
        &vision,
        include_bytes!("../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(vision));
    let prepared =
        Engine::prepare_model_source(&decoder, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    let imported = prepared.import().unwrap();
    let product = imported.paired_workflow.as_ref().unwrap();
    let public_facts = || {
        let pipeline = imported.metadata.pipeline.as_ref().unwrap();
        (
            pipeline.workflow.clone(),
            pipeline.additional_workflows.clone(),
            imported.metadata.preprocessing.clone(),
            imported.metadata.schema_version,
        )
    };
    let before = public_facts();
    let bare = super::super::super::load::admit_inference_metadata(&imported.metadata).unwrap_err();
    assert!(format!("{bare:#}").contains("onnx-genai.image-preprocess@2"));
    let projected = product.admit_hosted_decoder_io().unwrap();
    assert_eq!(&projected, imported.metadata.decoder_io().unwrap());
    assert_eq!(
        public_facts(),
        before,
        "projection must not erase declared workflow, named programs, preprocessing or schema facts"
    );
    fn candidate(
        original: &crate::pipeline::PreparedWorkflow,
        directory: nxrt_model_io::PipelineModelDirectory,
    ) -> crate::pipeline::PreparedWorkflow {
        crate::pipeline::PreparedWorkflow {
            directory,
            graphs: original
                .graphs
                .iter()
                .map(|(key, model)| {
                    (
                        key.clone(),
                        crate::pipeline::NativeComponentGraph {
                            graph: model.graph.clone(),
                            weights: model.weights.clone(),
                        },
                    )
                })
                .collect(),
            tokenizer: original.tokenizer.clone(),
            mapping: original.mapping.clone(),
            source_bytes: original.source_bytes,
        }
    }
    let mut unsupported = product.directory.clone();
    let declaration = unsupported
        .spec
        .workflow
        .components
        .get_mut("image_preprocess")
        .unwrap();
    let nxrt_metadata::ComponentImplementation::Adapter { version, .. } =
        &mut declaration.implementation
    else {
        panic!("actual preprocessing adapter")
    };
    *version = "999".into();
    assert!(
        declaration.contract.is_none(),
        "image adapter ABI/version is declared by its implementation"
    );
    unsupported.metadata.as_mut().unwrap().pipeline = Some(unsupported.spec.clone());
    let Err(error) = candidate(product, unsupported).admit_hosted_decoder_io() else {
        panic!("unregistered auxiliary semantic extension cannot be skipped by core projection");
    };
    assert!(format!("{error:#}").contains("999"), "{error:#}");
    let mut missing = product.directory.clone();
    missing.preprocessing = None;
    missing.metadata.as_mut().unwrap().preprocessing = None;
    assert!(
        candidate(product, missing)
            .admit_hosted_decoder_io()
            .is_err(),
        "required image program must be really admitted"
    );
    assert!(
        product.admit_hosted_decoder_io().is_ok(),
        "bad candidate must not poison original prepared source"
    );
}

#[test]
fn paired_native_auxiliary_graphs_execute_generically_without_extra_logical_decoder_steps() {
    let root = tempfile::tempdir().unwrap();
    let decoder = root.path().join("decoder");
    let vision = root.path().join("vision");
    std::fs::write(
        &decoder,
        oracle::Fixture::new(4, vec![4, 4]).bare_container(),
    )
    .unwrap();
    std::fs::write(
        &vision,
        include_bytes!("../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(vision));
    let mut engine = Engine::from_dir(&decoder, policy).unwrap();
    let before = engine.workflow.native_component_run_count().unwrap();
    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let request = engine
        .image_request(
            "a ",
            " b",
            image,
            crate::GenerateOptions {
                max_new_tokens: 2,
                greedy: true,
                stop_on_eos: false,
                ..Default::default()
            },
        )
        .unwrap();
    let result = engine.generate_with_pipeline_request(request).unwrap();
    assert_eq!(result.token_ids.len(), 2);
    let contracts = engine.workflow.contract_executions();
    assert_eq!(
        contracts[nxrt_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT],
        2
    );
    assert_eq!(
        contracts[nxrt_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT],
        2
    );
    assert!(
        engine.workflow.native_component_run_count().unwrap() > before + 2,
        "vision/embedding are real Native component forwards in addition to the core"
    );
}

#[test]
fn qwen4_prepared_native_original_mapping_survives_front_doors_until_last_backing_drop() {
    let source = tempfile::tempdir().unwrap();
    let path = source.path().join("synthetic-qwen4-original.gguf");
    std::fs::write(
        &path,
        qwen4_fixture::SyntheticQwen4Fixture::new().single_file(),
    )
    .unwrap();
    let provider: Arc<crate::ResourceManager> = shared_import_authority();
    let mut policy = config();
    policy.gguf_import = Default::default();
    policy.limits.disk_spill_limit = Some(ResourceLimit::Bytes(0));
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let backing = prepared.import().unwrap().sources[0].mapping().clone();
    let id = backing.identity();
    let pointer = backing.bytes().as_ptr();
    let length = backing.bytes().len();
    let admission = Arc::downgrade(backing.admission().unwrap());
    let mut first =
        Engine::from_prepared_with_resources(prepared.clone(), policy.clone(), provider.clone())
            .unwrap();
    let mut second =
        Engine::from_prepared_with_resources(prepared.clone(), policy, provider.clone()).unwrap();
    for engine in [&mut first, &mut second] {
        let store = engine
            .native_decode_session_mut()
            .unwrap()
            .inference_session()
            .initializer_store();
        let mappings = store.retained_external_mappings().collect::<Vec<_>>();
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings[0].identity(), id);
        assert_eq!(mappings[0].bytes().as_ptr(), pointer);
        assert_eq!(mappings[0].bytes().len(), length);
        let mut original_weights = 0;
        for weight in store.weights.values() {
            if let Some((origin, offset, len)) = store.external_mmap_provenance(weight) {
                original_weights += 1;
                assert_eq!(origin, id);
                assert!(offset.checked_add(len).unwrap() <= length);
            }
        }
        assert!(original_weights > 0);
    }
    let expected = {
        let rows = first
            .native_decode_session_mut()
            .unwrap()
            .decode(&[0, 1, 3], 0)
            .unwrap();
        rows.iter().flatten().copied().collect::<Vec<_>>()
    };
    drop(prepared);
    drop(first);
    // No front-door source capability remains; actual bound initializers keep
    // the original admitted map alive, including after the file is unlinked.
    std::fs::remove_file(&path).unwrap();
    let actual = {
        let rows = second
            .native_decode_session_mut()
            .unwrap()
            .decode(&[0, 1, 3], 0)
            .unwrap();
        rows.iter().flatten().copied().collect::<Vec<_>>()
    };
    near(
        &actual,
        &expected,
        "remaining original-source owner executes hybrid decoder",
    );
    drop(second);
    drop(provider);
    assert!(admission.upgrade().is_some());
    assert_eq!(backing.bytes().as_ptr(), pointer);
    drop(backing);
    assert!(
        admission.upgrade().is_none(),
        "actual last backing releases its admission owner"
    );
}

#[test]
fn split_gguf_metadata_only_zero_exact_and_discovered_engine_worker_use_original_maps() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_split_containers();
    let root = tempfile::tempdir().unwrap();
    let paths = (0..3)
        .map(|i| {
            root.path()
                .join(format!("decoder-{:05}-of-00003.gguf", i + 1))
        })
        .collect::<Vec<_>>();
    for (path, bytes) in paths.iter().zip(&bytes) {
        std::fs::write(path, bytes).unwrap()
    }
    let expected = fixture.reference(&[1, 3, 2], 1., 1);
    let policy = config();
    let exact =
        GgufSourceSelection::exact(vec![paths[2].clone(), paths[0].clone(), paths[1].clone()])
            .unwrap();
    let prepared =
        Engine::prepare_gguf_source(&exact, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(prepared.import().unwrap().sources.len(), 3);
    assert!(
        prepared.import().unwrap().sources[0]
            .gguf_index()
            .unwrap()
            .tensors
            .is_empty()
    );
    assert_eq!(
        prepared.tokenizer().unwrap().encode("a c b").unwrap(),
        [1, 3, 2]
    );
    let identities = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .map(|s| s.mapping().identity())
        .collect::<Vec<_>>();
    // Canonical entry discovery can start at a weight shard; metadata remains no0.
    let discovered =
        Engine::prepare_model_source(&paths[1], &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(
        prepared.import().unwrap().identity,
        discovered.import().unwrap().identity
    );
    let portable = package_token(&discovered, &paths[1], &[1, 3, 2]);
    drop(discovered);
    for path in &paths {
        std::fs::remove_file(path).unwrap()
    }
    let mut primary = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
    let mut worker = Engine::from_prepared(prepared.clone(), policy).unwrap();
    drop(prepared);
    for engine in [&mut primary, &mut worker] {
        let actual = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "split original logits",
        );
        assert_eq!(
            portable,
            crate::sampling::sample_greedy(actual.get(2).unwrap())
        );
        drop(actual);
        cache_oracle(engine, &expected);
        let mapped = engine
            .native_session
            .as_ref()
            .unwrap()
            .inference_session()
            .initializer_store()
            .retained_external_mappings()
            .map(|m| m.identity())
            .collect::<Vec<_>>();
        assert_eq!(mapped.len(), 3);
        for identity in &identities {
            assert!(mapped.contains(identity))
        }
    }
}

#[test]
fn quantized_split_nonzero_discovery_native_workers_bind_original_64byte_payloads_and_retry() {
    let mut fixture = oracle::Fixture::new(32, vec![8, 8]);
    fixture.pack_q4_0_weights();
    let bytes = fixture.bare_quantized_split_with_alignment(64);
    for member in &bytes[1..] {
        assert!(nxrt_loader::gguf_index(member, member.len() as u64).is_err());
        assert!(nxrt_loader::gguf_views(member).is_err());
    }
    let root = tempfile::tempdir().unwrap();
    let paths = (0..3)
        .map(|i| {
            root.path()
                .join(format!("decoder-{:05}-of-00003.gguf", i + 1))
        })
        .collect::<Vec<_>>();
    for (path, bytes) in paths.iter().zip(&bytes) {
        std::fs::write(path, bytes).unwrap()
    }
    let expected = fixture.reference(&[1, 3, 2], 1., 1);
    let mut policy = config();
    policy.limits.disk_spill_limit = Some(ResourceLimit::Bytes(0));
    let exact =
        GgufSourceSelection::exact(vec![paths[2].clone(), paths[0].clone(), paths[1].clone()])
            .unwrap();
    let prepared =
        Engine::prepare_gguf_source(&exact, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(prepared.import().unwrap().sources.len(), 3);
    assert!(
        prepared.import().unwrap().sources[0]
            .gguf_index()
            .unwrap()
            .tensors
            .is_empty()
    );
    assert_eq!(
        prepared.tokenizer().unwrap().encode("a c b").unwrap(),
        [1, 3, 2]
    );
    let identities = prepared
        .import()
        .unwrap()
        .sources
        .iter()
        .map(|s| s.mapping().identity())
        .collect::<Vec<_>>();
    // Canonical entry discovery can start at a weight shard; metadata remains no0.
    let discovered =
        Engine::prepare_model_source(&paths[1], &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    assert_eq!(
        prepared.import().unwrap().identity,
        discovered.import().unwrap().identity
    );
    let portable = package_token(&discovered, &paths[1], &[1, 3, 2]);
    drop(discovered);
    for path in &paths {
        std::fs::remove_file(path).unwrap()
    }
    let mut primary = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
    let mut worker = Engine::from_prepared(prepared.clone(), policy).unwrap();
    drop(prepared);
    for engine in [&mut primary, &mut worker] {
        let actual = engine
            .native_decode_session_mut()
            .unwrap()
            .decode(&[1, 3, 2], 0)
            .unwrap();
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &expected["logits"],
            "split original logits",
        );
        assert_eq!(
            portable,
            crate::sampling::sample_greedy(actual.get(2).unwrap())
        );
        drop(actual);
        cache_oracle(engine, &expected);
        let mapped = engine
            .native_session
            .as_ref()
            .unwrap()
            .inference_session()
            .initializer_store()
            .retained_external_mappings()
            .map(|m| m.identity())
            .collect::<Vec<_>>();
        assert_eq!(mapped.len(), 3);
        for identity in &identities {
            assert!(mapped.contains(identity))
        }
    }
}

#[test]
fn split_gguf_discovery_missing_mismatch_cancel_and_exact_renamed_healthy_retry() {
    let fixture = oracle::Fixture::new(12, vec![2, 4, 6]);
    let bytes = fixture.bare_split_containers();
    let root = tempfile::tempdir().unwrap();
    let paths = (0..3)
        .map(|i| {
            root.path()
                .join(format!("model-{:05}-of-00003.gguf", i + 1))
        })
        .collect::<Vec<_>>();
    std::fs::write(&paths[0], &bytes[0]).unwrap();
    assert!(
        Engine::prepare_model_source(&paths[0], &config(), None, ModelLoadControl::uncancelled())
            .is_err()
    );
    for i in 1..3 {
        std::fs::write(&paths[i], &bytes[i]).unwrap()
    }
    std::fs::write(&paths[1], &bytes[2]).unwrap();
    std::fs::write(&paths[2], &bytes[1]).unwrap();
    let error =
        Engine::prepare_model_source(&paths[0], &config(), None, ModelLoadControl::uncancelled())
            .err()
            .unwrap();
    assert!(format!("{error:#}").contains("canonical filename"));
    std::fs::write(&paths[1], &bytes[1]).unwrap();
    std::fs::write(&paths[2], &bytes[2]).unwrap();
    let control = ModelLoadControl::uncancelled();
    control.cancel();
    assert!(Engine::prepare_model_source(&paths[0], &config(), None, control).is_err());
    let mut renamed = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let next = root.path().join(format!("member{i}"));
        std::fs::rename(path, &next).unwrap();
        renamed.push(next)
    }
    assert!(
        Engine::prepare_model_source(
            &renamed[0],
            &config(),
            None,
            ModelLoadControl::uncancelled()
        )
        .is_err()
    );
    let selection = GgufSourceSelection::exact(renamed).unwrap();
    let prepared =
        Engine::prepare_gguf_source(&selection, &config(), None, ModelLoadControl::uncancelled())
            .unwrap();
    Engine::from_prepared(prepared, config()).unwrap();
}
