use super::*;

#[test]
fn graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission() {
    graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission()
 {
    graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission_for_backend(
        EngineDecodeBackend::Ort,
    );
}

#[test]
fn declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls() {
    declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls()
{
    declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls_for_backend(
        EngineDecodeBackend::Ort,
    );
}

#[test]
fn explicit_padded_output_extent_runs_authored_native_policy_without_prefix_or_max_input_inference()
-> anyhow::Result<()> {
    use serde_json::json;
    for lacks_zero in [false, true] {
        let root = copied_fixture();
        let vocab = if lacks_zero {
            json!({"[UNK]":2,"forty":40,"input":200})
        } else {
            json!({"[UNK]":0,"one":1,"two":2,"":4,"input":12,"forty":40})
        };
        let input_id = if lacks_zero { 200 } else { 12 };
        let document = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
        std::fs::write(
            root.path().join("tokenizer.json"),
            serde_json::to_vec(&document)?,
        )?;
        let metadata_path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&metadata_path)?)?;
        fn widen(value: &mut serde_json::Value) {
            match value {
                serde_json::Value::Array(values) => {
                    for v in values {
                        widen(v);
                    }
                }
                serde_json::Value::Object(map) => {
                    for v in map.values_mut() {
                        widen(v);
                    }
                }
                v if *v == serde_json::json!(32) => *v = serde_json::json!(64),
                _ => {}
            }
        }
        widen(&mut metadata);
        metadata["package"]["tokenizer"]["vocab_size"] = json!(if lacks_zero { 201 } else { 41 });
        metadata["package"]["tokenizer"]["special_tokens"] =
            json!({"bos_token_id":2,"eos_token_id":[2]});
        std::fs::write(&metadata_path, serde_json::to_vec(&metadata)?)?;
        let graph_path = root.path().join("negate.onnx.textproto");
        let graph = std::fs::read_to_string(&graph_path)?;
        assert!(graph.contains("dim_value: 32"));
        std::fs::write(graph_path, graph.replace("dim_value: 32", "dim_value: 64"))?;
        let tokenizer = Tokenizer::from_file(root.path().join("tokenizer.json"))?;
        assert_eq!(tokenizer.encode("input")?, [input_id]);
        assert_eq!(tokenizer.decode(&[input_id])?, "input");
        assert_eq!(tokenizer.decode(&[40])?, "forty");
        assert!(tokenizer.inner().id_to_token(63).is_none());
        let workflow: WorkflowSpec =
            serde_json::from_value(metadata["pipeline"]["workflow"].clone())?;
        let authority = SelectionVocabulary::for_decoder_workflow(&workflow, &tokenizer, None)?;
        assert_eq!(authority, SelectionVocabulary::fixed(64)?);
        assert!(authority.validate_row(63).is_err());
        assert!(SelectionVocabulary::fixed(7)?.validate_row(8).is_err());
        let dynamic = SelectionVocabulary::dynamic(64)?;
        dynamic.validate_tokenizer(&tokenizer)?;
        dynamic.validate_row(41)?;
        dynamic.validate_row(64)?;
        assert!(dynamic.validate_row(65).is_err());
        if lacks_zero {
            assert!(
                SelectionVocabulary::for_tokenizer(&tokenizer).is_err(),
                "without an explicit extent do not infer a dynamic cap from input200"
            );
        }
        let contract = crate::byte_stream::ByteStreamContract::resolve_output(
            &tokenizer,
            &Default::default(),
        )?
        .context("explicit Fuse contract")?
        .restrict_output_vocabulary(authority)?;
        assert_eq!(contract.pieces.len(), 64);
        assert_eq!(
            contract.pieces.occupied_len(),
            if lacks_zero { 2 } else { 6 }
        );
        assert_eq!(
            contract.pieces.get(40).map(Vec::as_slice),
            Some(b"forty".as_slice())
        );
        assert!(contract.pieces.get(63).is_none());
        let mut raw = vec![f32::NEG_INFINITY; 64];
        raw[if lacks_zero { 2 } else { 0 }] = 1.;
        raw[40] = 2.;
        raw[63] = 9.;
        let mut engine = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for source in [crate::LogprobSource::Model, crate::LogprobSource::Processed] {
            let result = engine.generate_with_pipeline_request(
                PipelineGenerateRequest::new(GenerateRequest {
                    prompt: GeneratePrompt::TokenIds(vec![input_id]),
                    options: GenerateOptions {
                        greedy: true,
                        max_new_tokens: 1,
                        top_logprobs: Some(64),
                        logprob_source: source,
                        ..Default::default()
                    },
                })
                .with_input("request.media", Value::from_slice_f32(&raw, &[1, 64])?),
            )?;
            assert_eq!(result.token_ids.as_slice(), [40]);
            assert_eq!(result.text.trim(), "forty");
            assert!(
                engine
                    .component_invocations()
                    .get("target")
                    .is_some_and(|count| *count > 0)
            );
            assert!(engine.workflow.native_component_run_count().unwrap() > 0);
            let report = result
                .logprobs
                .as_ref()
                .context("actual model/processed report")?
                .first()
                .context("actual selected token probability")?;
            let expected = if source == crate::LogprobSource::Model {
                2. - (9. + (1. + (-7.0_f32).exp() + (-8.0_f32).exp()).ln())
            } else {
                -(1. + (-1.0_f32).exp()).ln()
            };
            assert!(
                (report.logprob() - expected).abs() < 1e-5,
                "source={source:?}: actual={} expected={expected}",
                report.logprob()
            );
            assert!(report.top().iter().all(|(id, _)| {
                tokenizer.token_id_inventory().contains(id) && (id as usize) < 64
            }));
            assert_eq!(report.top().len(), if lacks_zero { 2 } else { 6 });
            assert_eq!(report.top().iter().filter(|(id, _)| *id == 40).count(), 1);
        }
        let options = GenerateOptions {
            greedy: true,
            max_new_tokens: 1,
            max_constraint_bytes: 4096,
            constraint: Some(GenerateConstraint::RawLark {
                grammar: "start: <[40]>".into(),
            }),
            ..Default::default()
        };
        let mut policy = PreparedTokenPolicy::prepare_selection(
            &options,
            &[input_id],
            &tokenizer,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
            None,
            authority,
        )?;
        let selected = policy.process_target(&raw)?;
        assert!(selected.logits[40].is_finite());
        assert!(!selected.logits[63].is_finite());
        let invalid = GenerateOptions {
            constraint: Some(GenerateConstraint::RawLark {
                grammar: "start: <[63]>".into(),
            }),
            ..options
        };
        let error = PreparedTokenPolicy::prepare_selection(
            &invalid,
            &[input_id],
            &tokenizer,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
            None,
            authority,
        )
        .err()
        .expect("padding row63 is not a model token despite the admitted64 extent");
        assert!(format!("{error:#}").contains("63"));
        let dynamic_options = GenerateOptions {
            greedy: true,
            ..Default::default()
        };
        let chain = crate::processors::build_processor_chain(
            &dynamic_options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
            Some(dynamic),
            None,
        )?;
        for width in [41, 64] {
            let mut row = raw[..width].to_vec();
            assert_eq!(
                crate::processors::select_next_token(
                    &mut row,
                    &crate::ProcessorContext::default(),
                    &dynamic_options,
                    &chain,
                    0.5
                )?,
                40
            );
        }
        assert_eq!(tokenizer.decode(&[input_id])?, "input");
    }
    Ok(())
}
