use super::*;

#[test]
fn paired_gguf_factory_components_retain_both_original_mappings_until_last_backing_drop() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("decoder");
    let clip = root.path().join("vision");
    std::fs::write(&path, oracle::Fixture::new(4, vec![4, 4]).bare_container()).unwrap();
    std::fs::write(
        &clip,
        include_bytes!("../../../../onnx-gguf-importer/tests/fixtures/clip_mlp_legacy_f32.gguf"),
    )
    .unwrap();
    let provider: Arc<crate::ResourceManager> = shared_import_authority();
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(clip.clone()));
    let prepared = Engine::prepare_model_source(
        &path,
        &policy,
        Some(provider.clone()),
        ModelLoadControl::uncancelled(),
    )
    .unwrap();
    let original = prepared.import().unwrap();
    let workflow = original
        .paired_workflow
        .as_ref()
        .expect("paired workflow must be sealed at prepare completion");
    assert_eq!(workflow.hosted_decoder().unwrap(), "decoder");
    assert!(
        nxrt_metadata::classify_workflow(&workflow.directory.spec.workflow)
            .contracted_single_decoder()
            .is_none(),
        "a real auxiliary graph does not become a single-decoder shortcut"
    );
    assert!(
        workflow.directory.model_paths.is_empty(),
        "actual Graph declarations must not invent ONNX paths"
    );
    assert!(matches!(
        workflow.directory.spec.workflow.components["decoder"].implementation,
        nxrt_metadata::ComponentImplementation::Graph
    ));
    let decoder_inputs = original
        .graph
        .inputs()
        .iter()
        .map(|&id| original.graph.value(id).name.as_deref().unwrap())
        .collect::<Vec<_>>();
    assert!(decoder_inputs.contains(&"inputs_embeds"));
    assert!(!decoder_inputs.contains(&"input_ids"));
    let embedding = &workflow.graphs["embedding"].graph;
    assert!(
        embedding
            .inputs()
            .iter()
            .any(|&id| embedding.value(id).name.as_deref() == Some("token_ids"))
    );
    let decoder = original.sources[0].mapping().clone();
    let vision = original
        .companion_sources
        .first()
        .unwrap()
        .mapping()
        .clone();
    assert_ne!(decoder.identity(), vision.identity());
    assert!(Arc::ptr_eq(
        decoder.admission().unwrap(),
        vision.admission().unwrap()
    ));
    let admission = Arc::downgrade(decoder.admission().unwrap());
    std::fs::remove_file(&clip).unwrap();
    assert!(
        !clip.exists(),
        "workers must use the already admitted vision mapping"
    );
    let mut primary =
        Engine::from_prepared_with_resources(prepared.clone(), policy.clone(), provider.clone())
            .unwrap();
    let factory = primary
        .native_cpu_worker_factory(path, policy, provider.clone())
        .unwrap();
    let mut worker = factory.build_worker().unwrap();
    for engine in [&mut primary, &mut worker] {
        let core = engine
            .native_session
            .as_ref()
            .expect("prepared composite owns its actual Native decoder core");
        let mappings = core
            .inference_session()
            .initializer_store()
            .retained_external_mappings()
            .collect::<Vec<_>>();
        assert_eq!(mappings.len(), 1);
        assert_eq!(mappings[0].identity(), decoder.identity());
        assert_eq!(mappings[0].bytes().as_ptr(), decoder.bytes().as_ptr());
        let mut seen = std::collections::BTreeSet::new();
        engine
            .workflow
            .inspect_native_component_sessions(&mut |name, session| {
                seen.insert(name.to_owned());
                let mappings = session
                    .initializer_store()
                    .retained_external_mappings()
                    .collect::<Vec<_>>();
                if name == "empty_features" {
                    assert!(mappings.is_empty());
                    return;
                }
                let expected = if name == "vision" {
                    &vision
                } else {
                    assert_eq!(name, "embedding");
                    &decoder
                };
                assert_eq!(
                    mappings.len(),
                    1,
                    "no source was independently mapped for component {name}"
                );
                assert_eq!(mappings[0].identity(), expected.identity());
                assert_eq!(mappings[0].bytes().as_ptr(), expected.bytes().as_ptr());
                let mut actual_external = 0;
                for value in session.initializer_store().weights.values() {
                    if let Some((identity, offset, len)) =
                        session.initializer_store().external_mmap_provenance(value)
                    {
                        actual_external += 1;
                        assert_eq!(identity, expected.identity());
                        assert!(offset.checked_add(len).unwrap() <= expected.bytes().len());
                    }
                }
                assert!(
                    actual_external > 0,
                    "actual original initializers must bind the component's admitted backing"
                );
            });
        assert_eq!(
            seen,
            std::collections::BTreeSet::from([
                "embedding".into(),
                "vision".into(),
                "empty_features".into()
            ])
        );
    }
    drop(prepared);
    drop(factory);
    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let options = crate::GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        top_logprobs: Some(7),
        ..Default::default()
    };
    let other_image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
    let mut expected = None;
    for engine in [&mut primary, &mut worker] {
        let before = engine.native_session.as_ref().unwrap().current_len();
        let forwards = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = Arc::clone(&forwards);
        let control = crate::pipeline::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                anyhow::bail!("injected paired failure after actual Native forward");
            }
            Ok(())
        });
        let request = engine
            .image_request("a ", " b", image, options.clone())
            .unwrap()
            .with_generation_control(control);
        let error = engine
            .generate_with_pipeline_request(request)
            .expect_err("real decoder failure must abort the paired request");
        assert!(
            format!("{error:#}").contains("injected paired failure after actual Native forward")
        );
        assert_eq!(forwards.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            before,
            "failed paired generation must restore original decoder cursor"
        );
        let request = engine
            .image_request("a ", " b", image, options.clone())
            .unwrap();
        let text_positions = match &request.request.prompt {
            crate::GeneratePrompt::TokenIds(ids) => ids.len(),
            _ => panic!("image_request retains actual text token IDs"),
        };
        let feature_positions = engine
            ._prepared_model
            .as_ref()
            .unwrap()
            .image_input_contract()
            .unwrap()
            .fixed_feature_positions()
            .unwrap();
        let result = engine.generate_with_pipeline_request(request).unwrap();
        assert_eq!(result.token_ids.len(), 2);
        let physical = engine.native_session.as_ref().unwrap().current_len();
        assert_eq!(
            physical,
            text_positions + feature_positions + 1,
            "prefill includes real media positions and cached decode advances once; the final selected token is not evaluated yet"
        );
        assert!(physical > text_positions + 1);
        let control = crate::pipeline::GenerationControl::new().with_checkpoint(|boundary| {
            if boundary == crate::pipeline::GenerationBoundary::AfterDecoderForward {
                anyhow::bail!("injected replacement-image forward failure");
            }
            Ok(())
        });
        let request = engine
            .image_request("a ", " b", other_image, options.clone())
            .unwrap()
            .with_generation_control(control);
        let error = engine
            .generate_with_pipeline_request(request)
            .expect_err("replacement image must roll back its actual expanded baseline");
        assert!(format!("{error:#}").contains("injected replacement-image forward failure"));
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            physical,
            "cold replacement restores actual expanded cursor without pretending media are token IDs"
        );
        let retry = engine
            .image_request("a ", " b", image, options.clone())
            .unwrap();
        assert_eq!(
            engine
                .generate_with_pipeline_request(retry)
                .unwrap()
                .token_ids,
            result.token_ids
        );
        let first_probabilities = result
            .logprobs
            .as_ref()
            .unwrap()
            .first()
            .unwrap()
            .top()
            .iter()
            .collect::<Vec<_>>();
        assert!(
            first_probabilities
                .iter()
                .all(|(_, probability)| probability.is_finite())
        );
        let second = engine
            .image_request("a ", " b", other_image, options.clone())
            .unwrap();
        let second = engine.generate_with_pipeline_request(second).unwrap();
        let second_probabilities = second
            .logprobs
            .as_ref()
            .unwrap()
            .first()
            .unwrap()
            .top()
            .iter()
            .collect::<Vec<_>>();
        assert!(
            second_probabilities
                .iter()
                .all(|(_, probability)| probability.is_finite())
        );
        assert_ne!(
            first_probabilities, second_probabilities,
            "same text with different actual images must evaluate fresh producer inputs, never reuse a text-ID KV prefix"
        );
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            physical
        );
        assert_eq!(
            second.timings.as_ref().unwrap().prompt_tokens,
            text_positions + feature_positions,
            "execution prompt usage counts real physical positions without fabricating text IDs"
        );
        if let Some(tokens) = &expected {
            assert_eq!(&result.token_ids, tokens);
        } else {
            expected = Some(result.token_ids);
        }
        assert!(
            engine.workflow.native_component_run_count().unwrap() > 0,
            "the image request must run real auxiliary graphs beside its decoder core"
        );
    }
    drop(primary);
    drop(worker);
    drop(provider);
    assert!(admission.upgrade().is_some());
    drop(decoder);
    assert!(
        admission.upgrade().is_some(),
        "vision's actual backing still owns the common admission domain"
    );
    drop(vision);
    assert!(
        admission.upgrade().is_none(),
        "final original mapping releases the admission owner, without a source/store cycle"
    );
}

#[test]
fn bare_gguf_prepared_metadata_declares_real_graph_without_fake_file_weights() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original-no-extension");
    std::fs::write(
        &path,
        oracle::Fixture::new(12, vec![2, 4, 6]).bare_container(),
    )
    .unwrap();
    let prepared =
        Engine::prepare_model_source(&path, &config(), None, ModelLoadControl::uncancelled())
            .unwrap();
    let metadata = prepared.inference_metadata().unwrap();
    assert_eq!(
        metadata.schema_version,
        nxrt_metadata::schema::MetadataRevision::V2
    );
    let workflow = &metadata.pipeline.as_ref().unwrap().workflow;
    assert_eq!(
        workflow.components[nxrt_metadata::decoder_workflow::DECODER_COMPONENT].implementation,
        nxrt_metadata::ComponentImplementation::Graph
    );
    assert!(workflow.components.values().all(|component| !matches!(
        component.implementation,
        nxrt_metadata::ComponentImplementation::Onnx { .. }
    )));
    assert!(
        metadata.graph_weights.is_empty(),
        "actual admitted source is not a relative graph_weights artifact"
    );
    let engine = Engine::from_prepared(prepared, config()).unwrap();
    assert!(engine.metadata().graph_weights.is_empty());
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "metadata construction must not materialize the fake artifact"
    );
}

#[test]
fn unpadded_image_admission_counts_only_real_features_and_row_separators() {
    let contract = super::super::prepared_import::ImageInputContract::paired(
        19,
        64,
        Some(onnx_gguf_importer::clip::UnpaddedImageContract {
            max_edge: 8,
            patch_size: 2,
            merge_size: 1,
            row_break: true,
            end_marker: Some("[IMG_END]"),
        }),
    );
    let wide =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let tall =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/tall_odd.png");
    assert_eq!(contract.fixed_feature_positions(), None);
    assert_eq!(contract.feature_positions_for(wide).unwrap(), 9);
    assert_eq!(contract.feature_positions_for(tall).unwrap(), 11);
    assert!(contract.feature_positions_for(b"not an image").is_err());
    assert_eq!(
        contract.suffix_with_end_marker("caption"),
        "[IMG_END]caption"
    );
    assert_eq!(
        contract.suffix_with_end_marker("[IMG_END]caption"),
        "[IMG_END]caption"
    );
}
