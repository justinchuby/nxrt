use super::*;

#[cfg(not(feature = "native-cuda"))]
#[test]
fn authored_hidden_embeddings_keep_the_default_host_path() -> anyhow::Result<()> {
    let package = authored_symbolic_resident_package(true, true, false)?;
    let mut engine = Engine::from_dir(package.path(), EngineConfig::default())?;
    let decoder = engine
        .native_session
        .as_ref()
        .context("expected Native decoder")?;
    assert!(!decoder.has_resident_plan());
    assert_eq!(engine.embed(&[2, 1, 3])?, [3.]);
    Ok(())
}

#[cfg(any(not(feature = "native-cuda"), target_os = "linux"))]
#[test]
fn authored_mask_changes_hidden_rows_without_removing_positions() -> anyhow::Result<()> {
    use nxrt_session::{DevicePreference, InferenceSession, Tensor};
    let package = authored_symbolic_resident_package(true, true, true)?;
    let mut session = InferenceSession::builder()
        .model(package.path().join("model.onnx.textproto"))
        .dimension_override("ids", 0, 1)
        .dimension_override("logits_indices", 0, 1)
        .device(DevicePreference::Cpu)
        .build()?;
    let hidden = session
        .outputs()
        .iter()
        .position(|port| port.name == "hidden")
        .context("the authored mask fixture must retain its hidden output")?;
    let ids = Tensor::from_i64(&[1, 2], &[2, 1])?;
    let positions = Tensor::from_i64(&[1, 2], &[1, 2])?;
    let index = Tensor::from_i64(&[1], &[-1])?;
    let past = Tensor::from_f32(&[1, 1, 1, 1], &[4.])?;
    for (mask, expected) in [([1, 1, 1], [10., 10.]), ([0, 1, 1], [9., 9.])] {
        let mask = Tensor::from_i64(&[1, 3], &mask)?;
        let outputs = session.run(&[
            ("ids", &ids),
            ("position_ids", &positions),
            ("logits_indices", &index),
            ("visible", &mask),
            ("past_key", &past),
            ("past_value", &past),
        ])?;
        assert_eq!(outputs[hidden].shape, [1, 2, 1]);
        assert_eq!(outputs[hidden].to_vec_f32(), expected);
    }
    Ok(())
}

#[cfg(any(not(feature = "native-cuda"), target_os = "linux"))]
#[test]
fn symbolic_cuda_requires_an_authored_total_mask_symbol() -> anyhow::Result<()> {
    use crate::engine::load::declared_symbolic_cuda_outputs;
    let package = authored_symbolic_resident_package(true, true, true)?;
    let metadata = nxrt_metadata::load_metadata(&package.path().join("inference_metadata.yaml"))?;
    let io = metadata
        .decoder_io()
        .context("expected authored mask role")?;
    let path = package.path().join("model.onnx.textproto");
    declared_symbolic_cuda_outputs(&path, &Default::default(), io)?;
    let source = std::fs::read_to_string(&path)?;
    assert!(source.contains(r#"dim { dim_param: "total" }"#));
    std::fs::write(
        &path,
        source.replace(r#"dim { dim_param: "total" }"#, "dim {}"),
    )?;
    let error = declared_symbolic_cuda_outputs(&path, &Default::default(), io).unwrap_err();
    assert!(
        error.to_string().contains("explicit symbolic total axis"),
        "{error:#}"
    );
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
fn symbolic_cuda_prefill_authored_package_metadata() -> anyhow::Result<()> {
    let package = authored_symbolic_resident_package(true, false, false)?;
    let metadata = nxrt_metadata::load_metadata(&package.path().join("inference_metadata.yaml"))?;
    let io = metadata
        .decoder_io()
        .context("authored symbolic package must resolve a decoder ABI")?;
    assert_eq!(io.state_groups.len(), 1);
    assert_eq!(io.position_ids_input.as_deref(), Some("position_ids"));
    assert_eq!(io.logits_indices_input.as_deref(), Some("logits_indices"));
    assert_eq!(
        io.state_groups[0].update,
        Some(nxrt_metadata::StateUpdate::Append)
    );
    assert!(
        io.state_groups[0]
            .ports
            .iter()
            .all(|port| port.maximum_extent == Some(16))
    );
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
fn indexed_cuda_prefill_rejects_conflicting_declared_logits_axis() -> anyhow::Result<()> {
    use crate::engine::load::declared_symbolic_cuda_outputs;

    let package = authored_symbolic_resident_package(true, false, false)?;
    let metadata = nxrt_metadata::load_metadata(&package.path().join("inference_metadata.yaml"))?;
    let io = metadata
        .decoder_io()
        .context("expected indexed decoder ABI")?;
    let model = package.path().join("model.onnx.textproto");
    let source = std::fs::read_to_string(&model)?;
    assert_eq!(
        declared_symbolic_cuda_outputs(&model, &Default::default(), io)?.indexed_logits,
        Some(vec![
            nxrt_ir::Dim::Static(1),
            nxrt_ir::Dim::Static(1),
            nxrt_ir::Dim::Static(2)
        ])
    );
    let output_dims = r#"dim { dim_param: "logit_rows" } dim { dim_value: 2 }"#;
    assert!(source.contains(output_dims));
    for incompatible in [r#"dim_param: "query""#, "dim_value: 2"] {
        std::fs::write(
            &model,
            source.replace(
                output_dims,
                &format!("dim {{ {incompatible} }} dim {{ dim_value: 2 }}"),
            ),
        )?;
        let error = declared_symbolic_cuda_outputs(&model, &Default::default(), io)
            .unwrap_err()
            .to_string();
        assert!(error.contains("logits 'logits' axis 1"), "{error}");
    }
    std::fs::write(
        &model,
        source.replace(r#"dim_param: "present""#, r#"dim_param: "logit_rows""#),
    )?;
    let error = declared_symbolic_cuda_outputs(&model, &Default::default(), io)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("varying axis 2 of 'next_key'")
            && error.contains("unit axis 0 of 'logits_indices'"),
        "{error}"
    );
    std::fs::write(
        &model,
        source.replace(
            output_dims,
            r#"dim { dim_param: "logit_rows" } dim { dim_param: "logit_rows" }"#,
        ),
    )?;
    let error = declared_symbolic_cuda_outputs(&model, &Default::default(), io)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("fixed positive vocabulary extent"),
        "{error}"
    );
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
fn symbolic_cuda_declared_hidden_requires_query_aligned_fp32() -> anyhow::Result<()> {
    use crate::engine::load::{
        declared_symbolic_cuda_outputs, require_authored_symbolic_cuda_hidden_role,
    };
    let package = authored_symbolic_resident_package(true, true, false)?;
    let metadata = nxrt_metadata::load_metadata(&package.path().join("inference_metadata.yaml"))?;
    let io = metadata
        .decoder_io()
        .context("expected hidden decoder ABI")?;
    let model = package.path().join("model.onnx.textproto");
    let source = std::fs::read_to_string(&model)?;
    declared_symbolic_cuda_outputs(&model, &Default::default(), io)?;
    require_authored_symbolic_cuda_hidden_role(&metadata, "hidden")?;
    let unmarked = authored_symbolic_resident_package(true, false, false)?;
    let mut unmarked =
        nxrt_metadata::load_metadata(&unmarked.path().join("inference_metadata.yaml"))?;
    unmarked.set_derived_decoder_io(io.clone());
    let error = require_authored_symbolic_cuda_hidden_role(&unmarked, "hidden").unwrap_err();
    assert!(
        error.to_string().contains("requires a HiddenStates role"),
        "{error:#}"
    );
    let hidden = r#"output { name: "hidden" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_param: "query" } dim { dim_value: 1 } } } } }"#;
    assert!(source.contains(hidden));
    for invalid in [
        hidden.replace("elem_type: 1", "elem_type: 10"),
        hidden.replace(r#"dim_param: "query""#, r#"dim_param: "present""#),
    ] {
        std::fs::write(&model, source.replace(hidden, &invalid))?;
        let error = declared_symbolic_cuda_outputs(&model, &Default::default(), io).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("declare FP32 [1, query, features]"),
            "{error:#}"
        );
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
#[ignore = "requires the original Qwen Q4_K_M GGUF and the configured CUDA cdylib on an NVIDIA GPU"]
fn explicit_cuda_bare_gguf_runs_original_indexed_decoder() -> anyhow::Result<()> {
    use crate::NativeDecodeDevice::{Cpu, Cuda};
    use crate::native_decode::resident::take_prefill_rows;

    let path = PathBuf::from(
        std::env::var_os("QWEN25_CUDA_GGUF_TEST_FILE")
            .context("set the pinned original GGUF path")?,
    );
    let source = nxrt_model_io::gguf_source::GgufSourceSelection::exact(vec![path])?;
    let config = |device| {
        let mut config = EngineConfig {
            native_device: device,
            context_limit: std::num::NonZeroUsize::new(128),
            ..Default::default()
        };
        config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(2 << 30);
        config
    };
    let prepare = |config: &EngineConfig| {
        Engine::prepare_gguf_source(
            &source,
            config,
            None,
            crate::ModelLoadControl::uncancelled(),
        )
    };
    let selected = config(Some(Cuda { index: None }));
    let prepared = prepare(&selected)?;
    let imported = prepared
        .import()
        .context("expected original admitted GGUF weights")?;
    assert_eq!(imported.device, Cuda { index: Some(0) });
    assert_eq!(imported.keyed_files.len(), 1);
    let digest = |bytes: [u8; 32]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(
        digest(imported.sources[0].digest()),
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
    );
    assert_eq!(
        imported.explicit_cuda.as_ref().map(|route| route.ordinal()),
        Some(0)
    );
    let Err(conflict) =
        Engine::from_prepared(prepared.clone(), config(Some(Cuda { index: Some(1) })))
    else {
        anyhow::bail!("prepared CUDA capability was reinterpreted as another ordinal");
    };
    assert!(
        format!("{conflict:#}").contains("pins the configured Native CUDA:0"),
        "{conflict:#}"
    );
    let prepared_abi = prepared
        .inference_metadata()
        .and_then(nxrt_metadata::InferenceMetadata::decoder_io)
        .context("the prepared source must already carry the FP16 execution contract")?;
    let [group] = prepared_abi.state_groups.as_slice() else {
        anyhow::bail!("missing complete append group");
    };
    assert_eq!(group.ports.len(), 48);
    assert!(
        group
            .ports
            .iter()
            .all(|port| port.contract.dtype == "float16" && port.maximum_extent == Some(128))
    );
    assert_eq!(
        prepared_abi.hidden_output.as_deref(),
        Some("last_hidden_state")
    );

    let mut cuda = Engine::from_prepared(prepared, config(None))?;
    let decoder = cuda
        .native_session
        .as_mut()
        .context("the public CUDA Engine omitted its decoder")?;
    let session = decoder.inference_session();
    assert!(session.execution_provider_fallback_report().is_none());
    let plan = session
        .heterogeneous_plan()
        .context("the public bare-GGUF Engine omitted its CUDA region plan")?;
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(
        plan.partitions[0].device,
        nxrt_ir::DeviceId::new(nxrt_ir::DeviceType::Cuda, 0)
    );
    assert_eq!(plan.partitions[0].nodes.len(), 635);
    assert!(plan.transfers.is_empty());
    assert_eq!(session.graph().num_nodes(), 635);
    assert_eq!(session.graph().inputs().len(), 52);
    assert_eq!(session.graph().outputs().len(), 50);
    let mut structural = session.graph().clone();
    let external = structural
        .initializers()
        .iter()
        .filter_map(|(&id, weight)| {
            if let nxrt_ir::WeightRef::External { dtype, dims, .. } = weight {
                Some((
                    id,
                    nxrt_ir::WeightRef::Unresolved {
                        dtype: *dtype,
                        dims: dims.clone(),
                    },
                ))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    for (id, reference) in external {
        structural.set_initializer(id, reference);
    }
    let fingerprint = nxrt_loader::encoder::keyed_graph_digest(&structural)?;
    eprintln!(
        "original explicit GGUF compiled graph={}",
        digest(fingerprint)
    );
    decoder.set_prefill_chunk_size(Some(2));

    let cpu_config = config(Some(Cpu));
    let mut cpu = Engine::from_prepared(prepare(&cpu_config)?, cpu_config)?;
    let request = |tokens: Vec<crate::TokenId>| {
        let mut request = disposable_request(tokens, false);
        request.options.session_prompt_mode = crate::SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.top_logprobs = Some(1);
        request
    };
    let compare =
        |actual: &crate::GenerateResult, expected: &crate::GenerateResult| -> anyhow::Result<()> {
            assert_eq!(actual.token_ids, expected.token_ids);
            let (actual, expected) = (
                actual
                    .logprobs
                    .as_ref()
                    .and_then(|scores| scores.first())
                    .context("CUDA omitted logprobs")?,
                expected
                    .logprobs
                    .as_ref()
                    .and_then(|scores| scores.first())
                    .context("CPU omitted logprobs")?,
            );
            let delta = (actual.logprob() - expected.logprob()).abs();
            eprintln!(
                "original explicit GGUF token={} CUDA={} CPU={} abs_logprob_delta={delta}",
                actual.token_id(),
                actual.logprob(),
                expected.logprob()
            );
            assert!(delta <= 0.15, "selected logprob delta {delta} exceeds 0.15");
            Ok(())
        };
    let prompt = cpu.tokenize("The capital city of France is")?;
    assert!(prompt.len() > 2);
    let cuda_id = cuda.create_session()?;
    let cpu_id = cpu.create_session()?;
    let mut speculative = request(prompt.clone());
    speculative.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
        ngram: 1,
        max_tokens: 2,
    });
    let error = cuda.generate_in_session(cuda_id, speculative).unwrap_err();
    assert!(
        format!("{error:#}").contains("does not support speculative request modes"),
        "{error:#}"
    );
    assert_eq!(cuda.session_token_count(cuda_id)?, 0);
    let initial = request(prompt.clone());
    let expected = cpu.generate_in_session(cpu_id, initial.clone())?;
    let actual = cuda.generate_in_session(cuda_id, initial)?;
    compare(&actual, &expected)?;
    let widths = take_prefill_rows();
    assert!(widths.len() > 1 && widths.iter().all(|&n| (1..=2).contains(&n)));
    assert_eq!(widths.iter().sum::<usize>(), prompt.len());
    assert_eq!(actual.retained_cache_tokens, prompt.len());
    eprintln!(
        "original explicit GGUF prefill widths={widths:?} cache={}",
        actual.retained_cache_tokens
    );
    let continuation = request(Vec::new());
    let expected = cpu.generate_in_session(cpu_id, continuation.clone())?;
    let actual = cuda.generate_in_session(cuda_id, continuation)?;
    compare(&actual, &expected)?;
    assert_eq!(take_prefill_rows(), [1]);
    assert_eq!(actual.retained_cache_tokens, prompt.len() + 1);
    eprintln!(
        "original explicit GGUF continuation cache={}",
        actual.retained_cache_tokens
    );
    let error = cuda.embed(&prompt).unwrap_err();
    assert!(format!("{error:#}").contains("not embeddings"), "{error:#}");
    let error = cuda
        .generate_with_sampler(request(prompt), Box::new(crate::sampling::GreedySampler))
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("requires a named buffered session"),
        "{error:#}"
    );
    let error = cuda
        .set_active_speculative_mode(crate::SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 2,
        })
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("does not support speculative modes"),
        "{error:#}"
    );
    cuda.close_session(cuda_id)?;
    Ok(())
}

#[test]
fn cpu_hybrid_exact_checkpoint_restores_aborted_admitted_turn() -> anyhow::Result<()> {
    use crate::native_decode::{NativeDecodeSession, state_coupled_hybrid_decoder};

    let mut engine = tiny_native_cold_engine()?;
    let id = engine.create_session()?;
    let mut decoder = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    decoder.decode(&[1, 2], 0)?;
    engine.native_session = Some(decoder);
    engine.native_active_session = Some(id);
    engine
        .native_sessions
        .get_mut(&id)
        .context("new session missing")?
        .tokens = crate::TokenIds::copy_from(
        crate::ProcessorAllocationScope::standalone(64),
        &[1, 2, 4],
        crate::ProcessorAllocationRole::History,
    )?;
    let baseline = engine
        .native_session
        .as_ref()
        .unwrap()
        .host_present_kv("past_key_values.1.key")
        .context("initial append state missing")?;

    let prompt = [1, 2, 4, 5];
    let mut turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(id),
        &prompt,
    )?;
    let mut prepared = crate::decode_loop::PreparedPrompt::Reused { tokens: 2 };
    turn.retain_exact_cpu_baseline(&mut engine, &prompt, &mut prepared)?;
    assert!(matches!(
        prepared,
        crate::decode_loop::PreparedPrompt::Exact { tokens: 2 }
    ));
    assert!(matches!(turn.baseline, NativeTurnBaseline::ExactCpu(_)));
    engine.native_session.as_mut().unwrap().decode(&[9], 2)?;
    turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    let decoder = engine.native_session.as_mut().unwrap();
    assert_eq!(decoder.current_len(), 2);
    assert_eq!(
        decoder.host_present_kv("past_key_values.1.key"),
        Some(baseline)
    );
    assert_eq!(engine.native_sessions[&id].tokens.as_slice(), &[1, 2, 4]);
    let mut serial = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    serial.decode(&[1, 2], 0)?;
    assert_eq!(decoder.decode(&[4], 2)?[0], serial.decode(&[4], 2)?[0]);
    Ok(())
}

#[test]
fn indentation_stops_commit_real_native_and_reference_decoder_prefixes() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    drop(native_speculative_per_position_fixture(directory.path())?);
    let path = directory.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let vocabulary = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("fixture vocabulary")?;
    let original = vocabulary
        .iter()
        .find(|(_, id)| **id == serde_json::json!(1))
        .map(|(word, _)| word.clone())
        .context("fixture token 1")?;
    vocabulary.remove(&original);
    vocabulary.insert("head\n bad".into(), serde_json::json!(1));
    if tokenizer["model"]["unk_token"] == original {
        tokenizer["model"]["unk_token"] = serde_json::json!("head\n bad");
    }
    if let Some(tokens) = tokenizer["added_tokens"].as_array_mut() {
        tokens.retain(|token| token["id"] != 1);
    }
    std::fs::write(path, serde_json::to_vec(&tokenizer)?)?;
    for (backend, speculative) in [
        (EngineDecodeBackend::Native, false),
        (EngineDecodeBackend::Native, true),
    ] {
        for streaming in [false, true] {
            let mut engine = Engine::from_dir(
                directory.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let mut request = tiny_native_cold_request(speculative);
            request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
            request.options.max_new_tokens = 8;
            request.options.minimum_indent = 2;
            request.options.cold_start = true;
            request.options.num_speculative_tokens = speculative.then_some(4);
            let mut reference = Engine::from_dir(
                directory.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let mut reference_request = request.clone();
            reference_request.options.minimum_indent = 0;
            reference_request.options.max_new_tokens = 3;
            let reference_result = reference.generate(reference_request)?;
            assert_eq!(reference_result.token_ids, [1, 1, 1]);
            let mut delivered = Vec::new();
            let mut callback = |token| {
                delivered.push(token);
                Ok(())
            };
            let result = engine.generate_with_callbacks(
                request.clone(),
                None,
                if streaming { Some(&mut callback) } else { None },
            )?;
            assert_eq!(
                result.token_ids,
                [1, 1, 1],
                "{backend:?} speculative={speculative}"
            );
            assert_eq!(result.text, "head\n ");
            assert_eq!(result.finish_reason, FinishReason::IndentationLimit);
            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    result.retained_cache_tokens,
                    reference_result.retained_cache_tokens
                );
                assert_eq!(
                    engine
                        .native_slot_state()
                        .context("Native indentation prefix")?
                        .materialized_tokens,
                    reference_result.retained_cache_tokens
                );
            }
            if streaming {
                assert_eq!(delivered.len(), 3);
                assert_eq!(
                    delivered.last().unwrap().finish_reason,
                    Some(FinishReason::IndentationLimit)
                );
            }
            request.options.minimum_indent = 0;
            request.options.max_new_tokens = 2;
            request.options.speculative_mode = None;
            request.options.num_speculative_tokens = None;
            assert_eq!(engine.generate(request)?.token_ids, [1, 1]);
        }
    }
    Ok(())
}
