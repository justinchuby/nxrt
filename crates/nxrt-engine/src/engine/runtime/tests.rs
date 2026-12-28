use super::*;

#[path = "tests/amd_dense_coverage.rs"]
mod amd_dense_coverage;

#[path = "tests/native_delta.rs"]
mod native_delta;

#[test]
fn native_zero_count_rewind_does_not_touch_materialized_state() {
    let mut tokens = (0..10).collect::<Vec<_>>();
    let mut physical_called = false;
    apply_native_rewind(
        |target| tokens.truncate(target),
        10,
        Some(8),
        |_| {
            physical_called = true;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(tokens.len(), 10);
    assert!(!physical_called);
}

#[test]
fn native_logical_tail_can_shrink_without_rewinding_materialized_state() {
    let mut tokens = (0..10).collect::<Vec<_>>();
    let mut physical_called = false;
    apply_native_rewind(
        |target| tokens.truncate(target),
        9,
        Some(8),
        |_| {
            physical_called = true;
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(tokens.len(), 9);
    assert!(!physical_called);
}

#[test]
fn native_failed_physical_rewind_is_retryable_without_logical_drift() {
    let mut tokens = (0..10).collect::<Vec<_>>();
    let before = tokens.clone();
    let mut attempts = Vec::new();
    let error = apply_native_rewind(
        |target| tokens.truncate(target),
        7,
        Some(8),
        |target| {
            attempts.push(target);
            anyhow::bail!("synthetic physical refusal")
        },
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "synthetic physical refusal");
    assert_eq!(tokens, before);

    apply_native_rewind(
        |target| tokens.truncate(target),
        7,
        Some(8),
        |target| {
            attempts.push(target);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(attempts, [7, 7]);
    assert_eq!(tokens, (0..7).collect::<Vec<_>>());
}

use crate::ProcessorChain;
use std::path::Path;
use std::path::PathBuf;

fn assert_decoder_cancellation_preserves_session(
    make_engine: impl Fn() -> anyhow::Result<Engine>,
    cancel_before_commit: bool,
) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut engine = make_engine()?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    engine.generate_in_session(session, request.clone())?;
    let baseline = engine.session_token_count(session)?;
    let native_baseline = engine.native_sessions.get(&session).map(|state| {
        (
            state.tokens.clone(),
            state.last_access,
            engine.native_access_counter,
        )
    });
    request.options.max_new_tokens = 4;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = forwards.clone();
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            let count = observed.fetch_add(1, Ordering::SeqCst) + 1;
            if !cancel_before_commit && count == 2 {
                assert!(cancellation.cancel());
            }
        }
        if cancel_before_commit && boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    let mut published = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                published.push(token.token_id);
                Ok(())
            }),
        )
        .expect_err("request cancellation must abort before semantic commit");
    let expected_boundary = if cancel_before_commit {
        GenerationBoundary::BeforeSemanticCommit
    } else {
        GenerationBoundary::AfterDecoderForward
    };
    assert_eq!(
        error
            .downcast_ref::<GenerationCancelled>()
            .map(|error| error.boundary),
        Some(expected_boundary),
        "{error:#}"
    );
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        if cancel_before_commit { 4 } else { 2 }
    );
    assert!(
        published.is_empty(),
        "aborted tokens must never reach the transport"
    );
    assert_eq!(engine.session_token_count(session)?, baseline);
    assert_eq!(
        engine.native_sessions.get(&session).map(|state| (
            state.tokens.clone(),
            state.last_access,
            engine.native_access_counter
        )),
        native_baseline,
        "cancelled native turns must preserve both token history and LRU stamps"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    let actual = engine.generate_in_session(session, request.clone())?;
    let mut independent = make_engine()?;
    let expected_session = independent.create_session()?;
    let mut warm = request.clone();
    warm.options.max_new_tokens = 1;
    independent.generate_in_session(expected_session, warm)?;
    let expected = independent.generate_in_session(expected_session, request)?;
    assert_eq!(
        actual.token_ids, expected.token_ids,
        "retry must start from the committed baseline"
    );
    Ok(())
}

#[test]
fn request_cancellation_stops_decoder_and_restores_session() -> anyhow::Result<()> {
    for cancel_before_commit in [false, true] {
        assert_decoder_cancellation_preserves_session(
            || {
                Engine::from_dir(
                    &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
                    crate::fixture_engine_config(),
                )
            },
            cancel_before_commit,
        )?;
    }
    Ok(())
}

#[test]
fn request_cancellation_stops_native_decoder_and_restores_session() -> anyhow::Result<()> {
    for cancel_before_commit in [false, true] {
        assert_decoder_cancellation_preserves_session(
            tiny_native_cold_engine,
            cancel_before_commit,
        )?;
    }
    Ok(())
}

#[test]
fn native_fim_rejects_unknown_public_additional_stop_tokens() -> anyhow::Result<()> {
    let engine = tiny_native_cold_engine()?;
    let config = FimConfig {
        prefix_token: "hello".into(),
        middle_token: "world".into(),
        suffix_token: "the".into(),
        format: crate::InfillOrder::Psm,
        extra_context_template: None,
        additional_stop_tokens: vec!["missing-explicit-fim-terminator".into()],
    };
    let error = engine
        .fim_options(&config, GenerateOptions::default())
        .unwrap_err();
    let error = error.to_string();
    assert!(
        error.contains("FimConfig.additional_stop_tokens"),
        "{error}"
    );
    assert!(error.contains("missing-explicit-fim-terminator"), "{error}");
    let mut invalid_role = config;
    invalid_role.additional_stop_tokens.clear();
    invalid_role.prefix_token = "missing-explicit-fim-prefix".into();
    let error = engine
        .fim_options(&invalid_role, GenerateOptions::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("FimConfig.prefix_token"), "{error}");
    assert!(error.contains("missing-explicit-fim-prefix"), "{error}");
    Ok(())
}

fn tiny_native_cold_engine() -> anyhow::Result<Engine> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

#[cfg(feature = "native-cuda")]
#[test]
fn explicit_native_cuda_engine_rejects_missing_plugin() -> anyhow::Result<()> {
    const CHILD: &str = "NXRT_TEST_EXPLICIT_NATIVE_CUDA_MISSING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let directory = tempfile::tempdir()?;
        let result = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                concat!(
                    module_path!(),
                    "::explicit_native_cuda_engine_rejects_missing_plugin"
                )
                .strip_prefix("nxrt_engine::")
                .expect("Engine libtest path"),
            ])
            .env(CHILD, "1")
            .env(
                nxrt_session::plugin_interop::cuda::CUDA_EP_LIB_ENV,
                directory.path().join("missing-native-cuda-plugin"),
            )
            .output()?;
        assert!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return Ok(());
    }
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let Err(error) = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
            ..Default::default()
        },
    ) else {
        anyhow::bail!("explicit Native CUDA loaded with a missing plugin");
    };
    let message = format!("{error:#}");
    assert!(message.contains("missing-native-cuda-plugin"), "{message}");
    assert!(message.contains("no fallback was performed"), "{message}");
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn resident_named_turn_uses_commit_and_abort_boundary() -> anyhow::Result<()> {
    for growing in [false, true] {
        check_resident_named_turn(growing)
            .with_context(|| format!("resident named turn, growing={growing}"))?;
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn check_resident_named_turn(growing: bool) -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, decoder) =
        crate::native_decode::resident::fixture_decoder(engine.governor(), growing)?;
    {
        let session = decoder.inference_session();
        let plan = session.heterogeneous_plan().expect("one decoder region");
        assert_eq!(plan.partitions.len(), 1);
        assert_eq!(
            plan.partitions[0].device,
            nxrt_ir::DeviceId::new(nxrt_ir::DeviceType::Custom(42), 7)
        );
        assert_eq!(plan.partitions[0].nodes.len(), session.graph().num_nodes());
        assert!(plan.transfers.is_empty());
    }
    engine.native_session = Some(decoder);
    exercise_resident_named_turn(&mut engine, growing)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "requires NVIDIA CUDA device 0 and a trusted CUDA cdylib; set NXRT_CUDA_PLUGIN_PATH"]
fn resident_named_growing_governed_cuda_shared_image() -> anyhow::Result<()> {
    use nxrt_session::plugin_interop::PluginDeviceGeometry;
    let path = std::env::var_os("NXRT_CUDA_PLUGIN_PATH")
        .context("set NXRT_CUDA_PLUGIN_PATH to the separately built CUDA-enabled plugin cdylib")?;
    let library = std::path::PathBuf::from(path)
        .canonicalize()
        .context("resolve NXRT_CUDA_PLUGIN_PATH to an existing trusted CUDA plugin image")?;
    let authority =
        crate::DeviceMemoryAuthority::new(crate::DeviceCompatibilityDomain::Cuda(0), 64 << 20);
    let memory = nxrt_ep_api::abi::GovernedDeviceMemory::new(0, Arc::new(authority.clone()))?;
    // SAFETY: the runner supplies the trusted CUDA plugin. Its Cast/Concat
    // path checks concrete output geometry and fences work before readback.
    let trusted = unsafe {
        nxrt_session::plugin_interop::cuda::configured_device_spec(
            library,
            memory,
            PluginDeviceGeometry::Symbolic,
        )?
    };
    let directory = tempfile::tempdir()?;
    let mut engine = tiny_native_cold_engine()?;
    engine.native_session = Some(crate::native_decode::resident::load_resident_fixture(
        engine.governor(),
        directory.path(),
        true,
        trusted,
    )?);
    let session = engine.native_session.as_ref().unwrap().inference_session();
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    exercise_resident_named_turn(&mut engine, true)?;
    assert!(
        authority.used_bytes() >= 5 * size_of::<f32>() as u64,
        "the five-element committed CUDA owner must remain charged to the supplied Device authority"
    );
    drop(engine);
    // The CUDA release worker may retire allocations after the Engine drops.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let remaining = authority.used_bytes();
        if remaining == 0 {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{remaining} Device bytes remain funded after waiting for CUDA retirement"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
#[ignore = "requires device 0 and the CUDA cdylib discoverable by ordinary Engine selection"]
fn explicit_native_cuda_resolves_and_runs_a_named_decoder() -> anyhow::Result<()> {
    let config = EngineConfig {
        native_device: Some(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
        ..Default::default()
    };
    let authority =
        crate::DeviceMemoryAuthority::new(crate::DeviceCompatibilityDomain::Cuda(0), 64 << 20);
    let spec = crate::engine::governor::explicit_cuda_selection(&config)?
        .context("explicit Native CUDA did not resolve to a strict Device plugin")?
        .spec(
            authority.clone(),
            nxrt_ep_api::abi::PluginDeviceGeometry::Static,
        )?;
    let directory = tempfile::tempdir()?;
    let mut engine = tiny_native_cold_engine()?;
    engine.native_session = Some(crate::native_decode::resident::load_resident_fixture(
        engine.governor(),
        directory.path(),
        false,
        spec,
    )?);
    let session = engine.native_session.as_ref().unwrap().inference_session();
    assert!(session.execution_provider_fallback_report().is_none());
    let plan = session
        .heterogeneous_plan()
        .expect("one static CUDA decoder region");
    assert_eq!(plan.partitions.len(), 1);
    assert_eq!(
        plan.partitions[0].device,
        nxrt_ir::DeviceId::new(nxrt_ir::DeviceType::Cuda, 0)
    );
    assert_eq!(plan.partitions[0].nodes.len(), session.graph().num_nodes());
    assert!(plan.transfers.is_empty());
    exercise_resident_named_turn(&mut engine, false)?;
    assert!(authority.used_bytes() > 0);
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn exercise_resident_named_turn(engine: &mut Engine, growing: bool) -> anyhow::Result<()> {
    let owner = engine.create_session()?;
    let other = engine.create_session()?;
    let request = |token| {
        let mut request = GenerateRequest::new(vec![token]);
        request.options.max_new_tokens = 1;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request
    };
    let first = engine.generate_in_session(owner, request(7))?;
    assert_eq!(first.token_ids, [0]);
    assert_eq!(first.retained_cache_tokens, 1);
    for cold_start in [false, true] {
        let mut stateless = request(1);
        stateless.options.cold_start = cold_start;
        let error = engine.generate(stateless).unwrap_err();
        assert!(format!("{error:#}").contains("does not support stateless generation"));
        let error = engine
            .prefill(PrefillRequest {
                prompt: vec![1].into(),
                max_context: None,
                cold_start,
            })
            .unwrap_err();
        assert!(format!("{error:#}").contains("does not support standalone prefill"));
    }
    finish_resident_named_turn(engine, growing, owner, other, request)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn disposable_request(tokens: Vec<u32>, cold_start: bool) -> GenerateRequest {
    let mut request = GenerateRequest::new(tokens);
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.cold_start = cold_start;
    request
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn disposable_resident_turn_keeps_named_state_after_fenced_failure_and_retry() -> anyhow::Result<()>
{
    use crate::native_decode::resident::disposable_successor_retired;
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, mut decoder) =
        crate::native_decode::resident::fixture_decoder_with_registration(
            engine.governor(),
            false,
            "decoder-disposable",
        )?;
    decoder.admit_explicit_fixed_cuda_turns()?;
    engine.native_session = Some(decoder);
    let mut named = disposable_request(vec![7], false);
    named.options.max_new_tokens = 1;
    let owner = engine.create_session()?;
    engine.generate_in_session(owner, named)?;
    let named_cursor = engine.native_session.as_ref().unwrap().current_len();
    let sessions = engine.native_sessions.len();
    for cold_start in [false, true] {
        let result = engine.generate(disposable_request(vec![7, 8], cold_start))?;
        assert_eq!(result.token_ids, [0, 0]);
        assert_eq!(result.retained_cache_tokens, 0);
        assert!(disposable_successor_retired());
    }
    let error = engine
        .generate(disposable_request(vec![7, 13], false))
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("fixture failed after writing disposable state"),
        "{error:#}"
    );
    assert!(disposable_successor_retired());
    assert_eq!(
        engine
            .generate(disposable_request(vec![7, 8], false))?
            .token_ids,
        [0, 0]
    );
    assert_eq!(engine.native_sessions.len(), sessions);
    assert_eq!(engine.native_default_session, None);
    assert_eq!(engine.native_active_session, Some(owner));
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        named_cursor
    );
    assert_eq!(engine.session_token_count(owner)?, 2);
    let mut resumed = disposable_request(vec![9], false);
    resumed.options.max_new_tokens = 1;
    assert_eq!(
        engine
            .generate_in_session(owner, resumed)?
            .retained_cache_tokens,
        3
    );
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn disposable_resident_turn_quarantines_an_unknown_fence() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, mut decoder) =
        crate::native_decode::resident::fixture_decoder_with_registration(
            engine.governor(),
            false,
            "decoder-disposable",
        )?;
    decoder.admit_explicit_fixed_cuda_turns()?;
    engine.native_session = Some(decoder);
    let error = engine
        .generate(disposable_request(vec![7, 14], false))
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("quarantined the submission"),
        "{error:#}"
    );
    let error = engine
        .generate(disposable_request(vec![7], false))
        .unwrap_err();
    let retry = format!("{error:#}");
    assert!(
        retry.contains("previous submission has no completion receipt")
            && retry.contains("Restart the process before retrying"),
        "{retry}"
    );
    assert!(engine.native_sessions.is_empty());
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn retained_amd_close_retires_only_the_settled_active_owner() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, decoder) =
        crate::native_decode::resident::retained_close_fixture_decoder(engine.governor())?;
    let origin = decoder.physical_output_origin().clone();
    engine.native_session = Some(decoder);
    let mut request = disposable_request(vec![7], false);
    request.options.max_new_tokens = 1;
    let owner = engine.create_session()?;
    let inactive = engine.create_session()?;
    assert_eq!(
        engine
            .generate_in_session(owner, request.clone())?
            .retained_cache_tokens,
        1
    );
    engine.close_session(inactive)?;
    assert_eq!(engine.native_active_session, Some(owner));
    assert_eq!(engine.session_token_count(owner)?, 2);

    let checkout = engine
        .native_session
        .as_ref()
        .unwrap()
        .begin_retained_amd_candidate(&engine.resident_decoder_state, 1)?;
    let error = engine.close_session(owner).unwrap_err();
    assert!(
        format!("{error:#}").contains("already owns this plan"),
        "{error:#}"
    );
    assert_eq!(engine.native_active_session, Some(owner));
    checkout.rollback()?;

    engine.close_session(owner)?;
    assert!(engine.session_token_count(owner).is_err());
    assert_eq!(engine.native_active_session, None);
    let native = engine.native_session.as_ref().unwrap();
    assert!(std::sync::Arc::ptr_eq(
        native.physical_output_origin(),
        &origin
    ));
    assert_eq!(native.current_len(), 0);

    let fresh = engine.create_session()?;
    assert_eq!(engine.session_token_count(fresh)?, 0);
    // The fixture's next stream rejects any surviving Device allocation, and
    // token 7 requires an empty prefix on both requests.
    let result = engine.generate_in_session(fresh, request)?;
    assert_eq!(result.retained_cache_tokens, 1);
    assert_eq!(result.prefix_cache_hit_len, 0);
    engine.close_session(fresh)?;
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn retained_amd_close_preserves_unknown_completion_quarantine() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, decoder) =
        crate::native_decode::resident::retained_close_fixture_decoder(engine.governor())?;
    engine.native_session = Some(decoder);
    let owner = engine.create_session()?;
    let mut request = disposable_request(vec![7], false);
    request.options.max_new_tokens = 1;
    engine.generate_in_session(owner, request.clone())?;
    request.prompt = GeneratePrompt::TokenIds(vec![14]);
    let error = engine.generate_in_session(owner, request).unwrap_err();
    assert!(format!("{error:#}").contains("quarantined"), "{error:#}");

    let close = engine.close_session(owner).unwrap_err();
    assert!(
        format!("{close:#}").contains("completion is unproven"),
        "{close:#}"
    );
    assert_eq!(engine.native_active_session, Some(owner));
    assert_eq!(engine.session_token_count(owner)?, 2);
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
pub(super) fn authored_fixed_resident_engines()
-> anyhow::Result<(tempfile::TempDir, Engine, Engine)> {
    use nxrt_metadata::decoder_workflow::{DecoderFacts, decoder_workflow};
    use nxrt_metadata::{
        BatchLayout, ComponentImplementation, InferenceMetadata, PipelineSpec, TensorContract,
        TensorDimension,
    };
    let directory = tempfile::tempdir()?;
    let path = directory.path();
    let (model, io) = crate::native_decode::resident::write_resident_fixture(path, false, true)?;
    let artifact = "model.onnx.textproto";
    std::fs::rename(model, path.join(artifact))?;
    let stock =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    std::fs::copy(stock.join("tokenizer.json"), path.join("tokenizer.json"))?;
    let mut metadata: InferenceMetadata =
        serde_yaml::from_reader(std::fs::File::open(stock.join("inference_metadata.yaml"))?)?;
    let workflow = decoder_workflow(
        &io,
        ComponentImplementation::Onnx {
            artifact: artifact.into(),
        },
        &DecoderFacts {
            max_sequence_length: Some(16),
            port_contracts: [(
                "logits".into(),
                TensorContract {
                    dtype: "float32".into(),
                    shape: vec![TensorDimension::Fixed(1), TensorDimension::Fixed(2)],
                    optional: false,
                    batch_layout: BatchLayout::RequestAligned { axis: 0 },
                    padding: vec![],
                },
            )]
            .into(),
        },
    )?;
    metadata.pipeline = Some(PipelineSpec {
        workflow,
        additional_workflows: Default::default(),
    });
    std::fs::write(
        path.join("inference_metadata.yaml"),
        serde_yaml::to_string(&metadata)?,
    )?;
    let config = |device| {
        let mut config = EngineConfig {
            native_device: Some(device),
            ..Default::default()
        };
        config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(64 << 20);
        config
    };
    let engine = Engine::from_dir(
        path,
        config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
    )?;
    let host = Engine::from_dir(path, config(crate::NativeDecodeDevice::Cpu))?;
    let session = engine.native_session.as_ref().unwrap().inference_session();
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    Ok((directory, engine, host))
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires the pinned package built by authored_amd_qwen_package and the stage-matched AMD plugin"]
fn authored_amd_buffered_turn_chunks_continues_and_rolls_back() -> anyhow::Result<()> {
    let package = std::path::PathBuf::from(
        std::env::var_os("QWEN_AMD_AUTHORED_PACKAGE")
            .context("set QWEN_AMD_AUTHORED_PACKAGE to the authored FP16-KV Qwen package")?,
    );
    let amd = Engine::from_dir(
        &package,
        retained_amd_test_config(retained_amd_test_device()?),
    )?;
    let cpu = Engine::from_dir(
        &package,
        retained_amd_test_config(crate::NativeDecodeDevice::Cpu),
    )?;
    assert_retained_amd_named_turns(amd, cpu)
}

#[cfg(target_os = "linux")]
fn retained_amd_test_device() -> anyhow::Result<crate::NativeDecodeDevice> {
    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
    };
    // SAFETY: manually enabled test uses a matching, trusted first-party image.
    let plugin = unsafe {
        crate::StrictDevicePluginSpec::new(
            nxrt_session::plugin_interop::amdgpu::discover_amdgpu_plugin_library()?
                .canonicalize()?,
            None,
            "amdgpu_ep",
            nxrt_ir::DeviceType::Rocm,
            PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            )])?,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    Ok(crate::NativeDecodeDevice::TrustedDevicePlugin(plugin))
}

#[cfg(target_os = "linux")]
fn retained_amd_test_config(device: crate::NativeDecodeDevice) -> EngineConfig {
    let mut config = EngineConfig {
        native_device: Some(device),
        context_limit: std::num::NonZeroUsize::new(128),
        auto_enable_mtp: false,
        ..Default::default()
    };
    config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(1024 << 20);
    config
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires pinned QWEN_AMD_GGUF and the matching strict AMD plugin on gfx942"]
fn bare_gguf_retained_amd_named_turn_chunks_continues_and_rolls_back() -> anyhow::Result<()> {
    let model = std::path::PathBuf::from(
        std::env::var_os("QWEN_AMD_GGUF")
            .context("set QWEN_AMD_GGUF to the pinned original Qwen2.5-0.5B Q4_K_M checkpoint")?,
    );
    let source = nxrt_model_io::gguf_source::GgufSourceSelection::exact(vec![model])?;
    let mut amd_config = retained_amd_test_config(retained_amd_test_device()?);
    let prepared = Engine::prepare_gguf_source(
        &source,
        &amd_config,
        None,
        crate::ModelLoadControl::uncancelled(),
    )?;
    let imported = prepared
        .import()
        .context("missing original AMD GGUF source")?;
    let [mapped] = imported.sources.as_slice() else {
        anyhow::bail!("the pinned original Qwen checkpoint must be a single mapped GGUF");
    };
    let expected = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
    let digest: [u8; 32] =
        std::array::from_fn(|i| u8::from_str_radix(&expected[2 * i..2 * i + 2], 16).unwrap());
    assert_eq!(mapped.digest(), digest);
    assert_eq!(prepared.retained_amd_gguf_budget(), Some(1024 << 20));
    let graph = prepared.execution_graph(imported);
    assert_eq!(
        (
            graph.num_nodes(),
            graph.inputs().len(),
            graph.outputs().len()
        ),
        (635, 52, 50)
    );
    amd_config.native_device = None;
    let amd = Engine::from_prepared(prepared, amd_config)?;
    let cpu_config = retained_amd_test_config(crate::NativeDecodeDevice::Cpu);
    let cpu = Engine::from_prepared(
        Engine::prepare_gguf_source(
            &source,
            &cpu_config,
            None,
            crate::ModelLoadControl::uncancelled(),
        )?,
        cpu_config,
    )?;
    assert_retained_amd_named_turns(amd, cpu)
}

#[cfg(target_os = "linux")]
fn assert_retained_amd_named_turns(mut amd: Engine, mut cpu: Engine) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    let native = amd.native_session.as_ref().unwrap();
    assert!(native.has_retained_amd_plan());
    assert!(
        native
            .inference_session()
            .execution_provider_fallback_report()
            .is_none()
    );
    assert_eq!(native.inference_session().graph().num_nodes(), 1);
    let retained_limit = native.retained_amd_context_limit().unwrap();
    assert_eq!(retained_limit, 128);
    let configured_limit = amd.context_limit;
    for engine_limit in [None, std::num::NonZeroUsize::new(retained_limit * 2)] {
        amd.context_limit = engine_limit;
        let mut options = GenerateOptions {
            max_new_tokens: 8,
            ..Default::default()
        };
        assert_eq!(amd.effective_max_context(&options), Some(retained_limit));
        amd.apply_generation_context_limit(retained_limit - 1, &mut options)?;
        assert_eq!(options.max_new_tokens, 1);
        assert_eq!(options.max_context, Some(retained_limit));
        assert!(
            amd.apply_generation_context_limit(retained_limit, &mut options)
                .unwrap_err()
                .is::<crate::ContextLimitError>()
        );
    }
    amd.context_limit = configured_limit;
    let error = amd
        .set_active_speculative_mode(SpeculativeMode::PromptLookup {
            ngram: 4,
            max_tokens: 2,
        })
        .unwrap_err();
    assert!(error.to_string().contains("does not support speculation"));
    assert!(matches!(
        amd.resolved_speculative_mode(),
        SpeculativeMode::None
    ));
    let request = |tokens| {
        let mut request = disposable_request(tokens, false);
        request.options.session_prompt_mode = crate::SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.top_logprobs = Some(3);
        request
    };
    let before = amd.native_sessions.len();
    let error = amd
        .generate_with_sampler(request(vec![198]), Box::new(crate::GreedySampler))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires a named buffered session"),
        "{error:#}"
    );
    assert_eq!(
        amd.native_sessions.len(),
        before,
        "stateless sampler must not create even a temporary session"
    );
    let native = amd.native_session.as_mut().unwrap();
    let error = native.embedding_hidden_sequence(&[198], None).unwrap_err();
    assert!(
        error.to_string().contains("named buffered text only"),
        "{error:#}"
    );
    assert_eq!(native.current_len(), 0);
    let (session, reference) = (amd.create_session()?, cpu.create_session()?);
    let mut speculative = request(vec![198]);
    speculative.options.num_speculative_tokens = Some(2);
    let error = amd.generate_in_session(session, speculative).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not admit speculative requests"),
        "{error:#}"
    );
    assert_eq!(amd.session_token_count(session)?, 0);
    let compare = |actual: &GenerateResult, expected: &GenerateResult| {
        assert_eq!(actual.token_ids, expected.token_ids);
        let score =
            |result: &GenerateResult| result.logprobs.as_ref().unwrap().get(0).unwrap().logprob();
        let (a, b) = (score(actual), score(expected));
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 0.08,
            "AMD selected logprob {a} differs from Native CPU {b}"
        );
    };
    let prompt = [
        151644, 8948, 198, 9707, 11, 1268, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 77091,
        198,
    ];
    let initial: Vec<_> = prompt.into_iter().cycle().take(40).collect();
    let first = amd.generate_in_session(session, request(initial.clone()))?;
    let expected = cpu.generate_in_session(reference, request(initial.clone()))?;
    compare(&first, &expected);
    assert_eq!(first.retained_cache_tokens, 40);
    assert_eq!(amd.session_token_count(session)?, 41);
    let mut replace_pending = initial;
    replace_pending.push(if first.token_ids[0] == 198 { 13 } else { 198 });
    let mut replacement = request(replace_pending);
    replacement.options.session_prompt_mode = crate::SessionPromptMode::Full;
    let error = amd.generate_in_session(session, replacement).unwrap_err();
    assert!(
        error.to_string().contains("complete named history"),
        "{error:#}"
    );
    println!("AMD named prefill committed P=40");
    let discarded: Vec<_> = prompt.into_iter().cycle().skip(3).take(36).collect();
    let control = GenerationControl::new();
    let cancel = control.clone();
    let cancelled = amd
        .generate_in_session_with_control_callbacks(
            session,
            request(discarded),
            control.with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancel.cancel());
                }
                Ok(())
            }),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        cancelled.is::<crate::pipeline::GenerationCancelled>(),
        "{cancelled:#}"
    );
    assert_eq!(amd.native_session.as_ref().unwrap().current_len(), 40);
    assert_eq!(amd.session_token_count(session)?, 41);
    println!("AMD named attempt cancelled after chunked forwards, P=40 remains committed");
    let suffix: Vec<_> = prompt.into_iter().cycle().skip(6).take(36).collect();
    let continued = amd.generate_in_session(session, request(suffix.clone()))?;
    let expected = cpu.generate_in_session(reference, request(suffix))?;
    compare(&continued, &expected);
    assert_eq!(continued.retained_cache_tokens, 77);
    assert_eq!(amd.session_token_count(session)?, 78);
    let next = amd.generate_in_session(session, request(vec![]))?;
    let expected = cpu.generate_in_session(reference, request(vec![]))?;
    compare(&next, &expected);
    assert_eq!(next.retained_cache_tokens, 78);
    println!("AMD named continuation committed P=77 then P=78");

    amd.close_session(session)?;
    cpu.close_session(reference)?;
    let session = amd.create_session()?;
    let reference = cpu.create_session()?;
    let fresh = request(prompt.into_iter().cycle().take(40).collect());
    let actual = amd.generate_in_session(session, fresh.clone())?;
    let expected = cpu.generate_in_session(reference, fresh)?;
    compare(&actual, &expected);
    assert_eq!(actual.prefix_cache_hit_len, 0);
    assert_eq!(actual.retained_cache_tokens, 40);
    amd.close_session(session)?;
    cpu.close_session(reference)?;
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Engine selection"]
fn explicit_cuda_disposable_resident_turns_match_host_control() -> anyhow::Result<()> {
    use crate::native_decode::resident::disposable_successor_retired;
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    let (_directory, mut engine, mut host) = authored_fixed_resident_engines()?;
    let authority = engine.governor().device_authority();
    let wait_for_bytes = |expected| -> anyhow::Result<()> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while authority.used_bytes() != expected {
            anyhow::ensure!(
                std::time::Instant::now() < deadline,
                "resident retirement expected {expected} Device bytes, retained {}",
                authority.used_bytes(),
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Ok(())
    };
    let request = |token, cold| disposable_request(vec![token], cold);
    let compare = |engine: &mut Engine, host: &mut Engine, token, cold| -> anyhow::Result<()> {
        let expected = host.generate(request(token, true))?;
        let actual = engine.generate(request(token, cold))?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.token_ids, if token > 7 { [0, 1] } else { [1, 1] });
        assert_eq!(actual.retained_cache_tokens, 0);
        assert!(disposable_successor_retired());
        Ok(())
    };
    compare(&mut engine, &mut host, 6, false)?;
    compare(&mut engine, &mut host, 8, true)?;
    assert!(engine.native_sessions.is_empty());
    let named = engine.create_session()?;
    engine.generate_in_session(named, request(7, false))?;
    let cursor = engine.native_session.as_ref().unwrap().current_len();
    let history = engine.session_token_count(named)?;
    assert!(authority.used_bytes() > 0);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let error = engine
        .generate_with_control_callbacks(
            request(8, false),
            control.with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancel.cancel());
                }
                Ok(())
            }),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert!(disposable_successor_retired());
    compare(&mut engine, &mut host, 8, false)?;
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        cursor
    );
    assert_eq!(engine.session_token_count(named)?, history);
    assert_eq!(engine.native_active_session, Some(named));
    assert_eq!(engine.native_sessions.len(), 1);
    drop(engine);
    wait_for_bytes(0)
}
#[cfg(any(not(feature = "native-cuda"), target_os = "linux"))]
fn authored_symbolic_resident_package(
    indexed: bool,
    hidden: bool,
    masked: bool,
) -> anyhow::Result<tempfile::TempDir> {
    use nxrt_metadata::decoder_workflow::{DecoderFacts, decoder_workflow};
    use nxrt_metadata::*;
    let directory = tempfile::tempdir()?;
    let path = directory.path();
    let artifact = "model.onnx.textproto";
    let graph = r#"
        ir_version: 10
        opset_import { domain: "" version: 11 }
        graph {
          name: "resident-query-prefill"
          initializer { name: "threshold" data_type: 1 dims: 1 dims: 1 float_data: 10 }
          TOKEN_NODES
          node { input: "q" output: "rows" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 1 ints: 3 } }
          node { input: "past_key" input: "rows" output: "next_key" op_type: "Concat" attribute { name: "axis" type: INT i: 2 } }
          node { input: "past_value" input: "rows" output: "next_value" op_type: "Concat" attribute { name: "axis" type: INT i: 2 } }
          node { input: "next_key" output: "total" op_type: "ReduceSum" attribute { name: "axes" type: INTS ints: 1 ints: 2 ints: 3 } attribute { name: "keepdims" type: INT i: 0 } }
          node { input: "total" output: "total_column" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 1 } }
          HIDDEN_NODES
          MASK_NODES
          LOGITS_NODES
          input { name: "ids" type { tensor_type { elem_type: 7 shape { dim { dim_param: "batch" } dim { dim_param: "query" } } } } }
          INDEXED_INPUTS
          MASK_INPUT
          input { name: "past_key" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "past" } dim { dim_value: 1 } } } } }
          input { name: "past_value" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "past" } dim { dim_value: 1 } } } } }
          output { name: "logits" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } LOGIT_ROWS dim { dim_value: 2 } } } } }
          output { name: "next_key" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "present" } dim { dim_value: 1 } } } } }
          HIDDEN_OUTPUT
          output { name: "next_value" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "present" } dim { dim_value: 1 } } } } }
        }
    "#;
    let graph = if hidden {
        graph.replace("HIDDEN_NODES", r#"
          node { input: "q" output: "q_sum" op_type: "ReduceSum" attribute { name: "axes" type: INTS ints: 1 } attribute { name: "keepdims" type: INT i: 1 } }
          node { input: "total_column" input: "q_sum" output: "prior_sum" op_type: "Sub" }
          node { input: "q" input: "prior_sum" output: "hidden_rows" op_type: "Add" }
          node { input: "hidden_rows" output: "hidden" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 2 } }
        "#)
            .replace("HIDDEN_OUTPUT", r#"output { name: "hidden" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_param: "query" } dim { dim_value: 1 } } } } }"#)
    } else {
        graph
            .replace("HIDDEN_NODES", "")
            .replace("HIDDEN_OUTPUT", "")
    };
    let graph = if masked {
        graph
            .replace("MASK_INPUT", r#"input { name: "visible" type { tensor_type { elem_type: 7 shape { dim { dim_param: "batch" } dim { dim_param: "total" } } } } }"#)
            .replace("MASK_NODES", r#"
          node { input: "visible" output: "visible_f32" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
          node { input: "visible_f32" output: "visible_count" op_type: "ReduceSum" attribute { name: "axes" type: INTS ints: 1 } attribute { name: "keepdims" type: INT i: 1 } }
          node { input: "hidden_rows" input: "visible_count" output: "visible_hidden" op_type: "Add" }
          node { input: "q" input: "visible_count" output: "visible_scores" op_type: "Add" }
        "#)
            .replace(r#"input: "hidden_rows" output: "hidden""#, r#"input: "visible_hidden" output: "hidden""#)
    } else {
        graph.replace("MASK_INPUT", "").replace("MASK_NODES", "")
    };
    let graph = if indexed {
        graph
            .replace("TOKEN_NODES", r#"
          node { input: "ids" output: "token_float" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
          node { input: "position_ids" output: "position_float" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
          node { input: "token_float" input: "position_float" output: "q" op_type: "Add" }
        "#)
            .replace("INDEXED_INPUTS", r#"
          input { name: "position_ids" type { tensor_type { elem_type: 7 shape { dim { dim_param: "batch" } dim { dim_param: "query" } } } } }
          input { name: "logits_indices" type { tensor_type { elem_type: 7 shape { dim { dim_param: "logit_rows" } } } } }
        "#)
            .replace("LOGITS_NODES", r#"
          node { input: "total_column" input: "q" output: "per_query" op_type: "Add" }
          node { input: "per_query" input: "threshold" output: "yes" op_type: "Sub" }
          node { input: "yes" output: "no" op_type: "Neg" }
          node { input: "yes" output: "yes_rows" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 2 } }
          node { input: "no" output: "no_rows" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 2 } }
          node { input: "yes_rows" input: "no_rows" output: "all_scores" op_type: "Concat" attribute { name: "axis" type: INT i: 2 } }
          node { input: "all_scores" input: "logits_indices" output: "logits" op_type: "Gather" attribute { name: "axis" type: INT i: 1 } }
        "#)
            .replace("float_data: 10", "float_data: 23")
            .replace("LOGIT_ROWS", r#"dim { dim_param: "logit_rows" }"#)
    } else {
        graph
            .replace("TOKEN_NODES", r#"node { input: "ids" output: "q" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }"#)
            .replace("LOGITS_NODES", r#"
          node { input: "total_column" input: "threshold" output: "yes" op_type: "Sub" }
          node { input: "yes" output: "no" op_type: "Neg" }
          node { input: "yes" input: "no" output: "logits" op_type: "Concat" attribute { name: "axis" type: INT i: 1 } }
        "#)
            .replace("INDEXED_INPUTS", "")
            .replace("LOGIT_ROWS", "")
            .replace(r#"dim_param: "batch""#, "dim_value: 1")
    };
    let graph = if masked {
        graph.replace(
            r#"input: "total_column" input: "q" output: "per_query""#,
            r#"input: "total_column" input: "visible_scores" output: "per_query""#,
        )
    } else {
        graph
    };
    std::fs::write(path.join(artifact), graph)?;
    let contract = |shape| TensorContract {
        dtype: "float32".into(),
        shape,
        optional: false,
        batch_layout: BatchLayout::RequestAligned { axis: 0 },
        padding: vec![],
    };
    let fixed = TensorDimension::Fixed;
    let state_contract = contract(vec![fixed(1), fixed(1), TensorDimension::Any, fixed(1)]);
    let seed = contract(vec![fixed(1), fixed(1), fixed(0), fixed(1)]);
    let io = DecoderAbi {
        token_input: Some("ids".into()),
        position_ids_input: indexed.then(|| "position_ids".into()),
        logits_indices_input: indexed.then(|| "logits_indices".into()),
        attention_mask_input: masked.then(|| "visible".into()),
        logits_output: Some("logits".into()),
        hidden_output: hidden.then(|| "hidden".into()),
        state_groups: vec![DecoderStateGroup {
            name: "kv".into(),
            kind: StateKind::FullAttention,
            retention: None,
            compression: None,
            extension: None,
            sequence_axis: Some(2),
            layout: "head_major_bnsh".into(),
            aliasing: StateAliasing::Forbidden,
            update: Some(StateUpdate::Append),
            reuse: Default::default(),
            recovery: Default::default(),
            quantization: None,
            ports: [
                (StatePortRole::Key, "past_key", "next_key"),
                (StatePortRole::Value, "past_value", "next_value"),
            ]
            .into_iter()
            .map(|(role, input, output)| DecoderStatePort {
                input: input.into(),
                output: output.into(),
                contract: state_contract.clone(),
                recurrence: ShapeRecurrence::Bounded {
                    axis: 2,
                    max: "package.sequence_capacity".into(),
                },
                maximum_extent: Some(16),
                role: Some(role),
                layer: Some(0),
                batch_axis: Some(0),
                initializer: Some(DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract: seed.clone(),
                    value: LiteralValue::Scalar(ScalarValue::Float(0.)),
                }),
            })
            .collect(),
        }],
        ..Default::default()
    };
    let template =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    std::fs::copy(template.join("tokenizer.json"), path.join("tokenizer.json"))?;
    let mut metadata: InferenceMetadata = serde_yaml::from_reader(std::fs::File::open(
        template.join("inference_metadata.yaml"),
    )?)?;
    let mut port_contracts = [(
        "logits".into(),
        contract(if indexed {
            vec![fixed(1), TensorDimension::Any, fixed(2)]
        } else {
            vec![fixed(1), fixed(2)]
        }),
    )]
    .into_iter()
    .collect::<std::collections::BTreeMap<_, _>>();
    if hidden {
        port_contracts.insert(
            "hidden".into(),
            contract(vec![fixed(1), TensorDimension::Any, fixed(1)]),
        );
    }
    metadata.pipeline = Some(PipelineSpec {
        workflow: decoder_workflow(
            &io,
            ComponentImplementation::Onnx {
                artifact: artifact.into(),
            },
            &DecoderFacts {
                max_sequence_length: Some(16),
                port_contracts,
            },
        )?,
        additional_workflows: Default::default(),
    });
    std::fs::write(
        path.join("inference_metadata.yaml"),
        serde_yaml::to_string(&metadata)?,
    )?;
    Ok(directory)
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
#[test]
#[ignore = "requires device 0 and the configured CUDA cdylib discoverable by ordinary Engine selection"]
fn explicit_cuda_symbolic_prefill_commits_chunks_and_restores_prior_owner() -> anyhow::Result<()> {
    for (indexed, hidden, masked) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        check_cuda_symbolic_prefill(indexed, hidden, masked).with_context(|| {
            format!(
                "symbolic prefill with indexed roles={indexed}, hidden={hidden}, masked={masked}"
            )
        })?;
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
fn check_cuda_symbolic_prefill(indexed: bool, hidden: bool, masked: bool) -> anyhow::Result<()> {
    use crate::native_decode::resident::take_prefill_rows;
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    let package = authored_symbolic_resident_package(indexed, hidden, masked)?;
    let config = |device| {
        let mut config = EngineConfig {
            native_device: Some(device),
            ..Default::default()
        };
        config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(64 << 20);
        config
    };
    let mut cuda = Engine::from_dir(
        package.path(),
        config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
    )?;
    let mut host = Engine::from_dir(package.path(), config(crate::NativeDecodeDevice::Cpu))?;
    let compiled = cuda.native_session.as_ref().unwrap().inference_session();
    assert!(compiled.execution_provider_fallback_report().is_none());
    assert_eq!(compiled.heterogeneous_plan().unwrap().partitions.len(), 1);
    if hidden {
        let expected = host.embed(&[2, 1, 3])?;
        assert_eq!(expected, [if masked { 6. } else { 3. }]);
        assert_eq!(cuda.embed(&[2, 1, 3])?, expected);
    }
    let id = cuda.create_session()?;
    let host_id = host.create_session()?;
    cuda.native_session
        .as_mut()
        .unwrap()
        .set_prefill_chunk_size(Some(5));
    let request = |tokens: Vec<TokenId>| {
        let mut request = disposable_request(tokens, false);
        request.options.session_prompt_mode = crate::SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.top_logprobs = Some(2);
        request
    };
    let first = request(vec![2, 1, 3, 1, 2]);
    let expected = host.generate_in_session(host_id, first.clone())?;
    let actual = cuda.generate_in_session(id, first)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    if indexed {
        // Position IDs bring the cache sum to 19. The first row scores
        // 19+2-23<0 and the last scores 19+6-23>0.
        assert_eq!(actual.token_ids, [0]);
    }
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.retained_cache_tokens, 5);
    assert_eq!(take_prefill_rows(), [5]);
    let prior = cuda
        .resident_decoder_state
        .retirement_probe()
        .context("expected committed append state")?;
    if hidden {
        assert_eq!(cuda.embed(&[2])?, [if masked { 3. } else { 2. }]);
        assert_eq!(cuda.native_session.as_ref().unwrap().current_len(), 5);
        assert_eq!(cuda.session_token_count(id)?, 6);
        assert!(!prior());
        if masked {
            let mask = nxrt_session::Tensor::from_i64(&[1, 5], &[1, 0, 1, 0, 1])?;
            let values =
                crate::native_decode::NativeRequestInputValues::new(vec![("visible".into(), mask)]);
            let control = cuda.with_native_request_inputs(&values, |_| {
                anyhow::bail!("the generated mask was unexpectedly overridden")
            });
            assert!(
                matches!(control, Err::<(), _>(error) if error.to_string().contains("generated token/position/mask"))
            );
        }
        let error = cuda
            .embed_with_options(
                &[2],
                crate::EmbeddingOptions {
                    hidden_state_output: Some("logits".into()),
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("must request the declared hidden output"),
            "{error:#}"
        );
    }
    cuda.native_session
        .as_mut()
        .unwrap()
        .set_prefill_chunk_size(Some(2));
    let append = request(vec![1, 2, 3, 1]);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let error = cuda
        .generate_in_session_with_control_callbacks(
            id,
            append.clone(),
            control.with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancel.cancel());
                }
                Ok(())
            }),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        error.is::<crate::pipeline::GenerationCancelled>(),
        "{error:#}"
    );
    assert_eq!(take_prefill_rows(), [2, 2, 1]);
    assert_eq!(cuda.session_token_count(id)?, 6);
    assert_eq!(cuda.native_session.as_ref().unwrap().current_len(), 5);
    assert!(!prior());
    let expected = host.generate_in_session(host_id, append.clone())?;
    let actual = cuda.generate_in_session(id, append)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.retained_cache_tokens, 10);
    assert_eq!(take_prefill_rows(), [2, 2, 1]);
    assert!(prior());
    if indexed {
        assert_eq!(actual.token_ids, [0]);
    }
    let continuation = request(vec![]);
    let expected = host.generate_in_session(host_id, continuation.clone())?;
    let actual = cuda.generate_in_session(id, continuation)?;
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.retained_cache_tokens, 11);
    assert_eq!(take_prefill_rows(), [1]);
    let last = cuda
        .resident_decoder_state
        .retirement_probe()
        .context("expected committed continuation state")?;
    cuda.close_session(id)?;
    assert!(last());
    if hidden && !masked {
        drop(cuda);
        drop(host);
        let path = package.path().join("model.onnx.textproto");
        let source = std::fs::read_to_string(&path)?;
        let declared = r#"output { name: "hidden" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_param: "query" } dim { dim_value: 1 } } } } }"#;
        assert!(source.contains(declared));
        std::fs::write(
            &path,
            source.replace(declared, &declared.replace("dim_value: 1", "dim_value: 2")),
        )?;
        let result = Engine::from_dir(
            package.path(),
            config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
        );
        let Err(error) = result else {
            anyhow::bail!("symbolic CUDA admitted hidden width 2 for a width-1 computation");
        };
        assert!(
            format!("{error:#}").contains("declared feature width 2"),
            "{error:#}"
        );
    } else if indexed {
        drop(cuda);
        drop(host);
        let model = package.path().join("model.onnx.textproto");
        let graph = std::fs::read_to_string(&model)?;
        std::fs::write(
            &model,
            graph
                .replace(r#"dim_param: "logit_rows" } } }"#, "dim_value: 1 } } }")
                .replace(
                    r#"dim_param: "logit_rows" } dim { dim_value: 2"#,
                    "dim_value: 2 } dim { dim_value: 2",
                ),
        )?;
        let result = Engine::from_dir(
            package.path(),
            config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
        );
        let Err(error) = result else {
            anyhow::bail!("indexed CUDA prefill admitted a two-row declared logits output");
        };
        assert!(
            format!("{error:#}").contains("logits 'logits' axis 1"),
            "{error:#}"
        );
    }
    Ok(())
}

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

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn finish_resident_named_turn(
    engine: &mut Engine,
    growing: bool,
    owner: SessionId,
    other: SessionId,
    request: impl Fn(u32) -> GenerateRequest,
) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl, StreamingGenerationControl};
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            Some(owner),
            request(1),
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            None,
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support resumable streaming"));
    let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
    let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(64));
    let error = engine
        .generate_native_from_token_ids(&[1], &request(1).options, &chain, &tokenizer)
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support teacher-forced generation"));
    let error = engine.external_kv_model_path().unwrap_err();
    assert!(format!("{error:#}").contains("does not support external KV"));
    let error = engine
        .generate_with_pipeline_request(crate::pipeline::PipelineGenerateRequest::new(request(1)))
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support pipeline generation"));
    assert!(engine.native_decode_session_mut().is_none());
    assert!(engine.reset_session(owner).is_err());
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    assert_eq!(engine.session_token_count(owner)?, 2);
    let error = engine.generate_in_session(other, request(1)).unwrap_err();
    assert!(format!("{error:#}").contains("one named, append-only conversation"));
    let error = engine
        .rewind_session_to(owner, SessionPosition::new(0))
        .unwrap_err();
    assert!(format!("{error:#}").contains("cannot rewind resident state"));
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    let error = engine
        .generate_in_session_with_control_callbacks(owner, request(9), control, None, None)
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    assert_eq!(engine.session_token_count(owner)?, 2);
    let retry = engine.generate_in_session(owner, request(9))?;
    assert_eq!(retry.token_ids, [0]);
    assert_eq!(retry.retained_cache_tokens, 3);
    if growing {
        let mut over_limit = request(12);
        over_limit.prompt = vec![12, 13].into();
        let error = engine.generate_in_session(owner, over_limit).unwrap_err();
        assert!(
            format!("{error:#}").contains("above its authored maximum"),
            "{error:#}"
        );
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 3);
        assert_eq!(engine.session_token_count(owner)?, 4);
        let continued = engine.generate_in_session(owner, request(12))?;
        assert_eq!(continued.retained_cache_tokens, 5);
    }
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

#[test]
fn prediction_time_limit_commits_real_decoder_output_and_preserves_retry_state()
-> anyhow::Result<()> {
    use std::time::Duration;
    let directory = tempfile::tempdir()?;
    drop(native_speculative_per_position_fixture(directory.path())?);
    let tokenizer_path = directory.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
    let vocabulary = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("test WordLevel vocabulary")?;
    let original = vocabulary
        .iter()
        .find(|(_, id)| **id == serde_json::json!(1))
        .map(|(token, _)| token.clone())
        .context("fixture target token 1")?;
    vocabulary.remove(&original);
    vocabulary.insert("\n".into(), serde_json::json!(1));
    if tokenizer["model"]["unk_token"] == original {
        tokenizer["model"]["unk_token"] = serde_json::json!("\n");
    }
    if let Some(tokens) = tokenizer["added_tokens"].as_array_mut() {
        tokens.retain(|token| token["id"] != 1);
    }
    std::fs::write(&tokenizer_path, serde_json::to_vec(&tokenizer)?)?;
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
            request.options.cold_start = true;
            request.options.num_speculative_tokens = speculative.then_some(2);
            request.options.max_prediction_time =
                Some(Duration::from_millis(if speculative { 50 } else { 1 }));
            let delay = Duration::from_millis(if speculative { 60 } else { 10 });
            let control = crate::GenerationControl::new().with_checkpoint(move |boundary| {
                if matches!(
                    boundary,
                    crate::GenerationBoundary::AfterDecoderForward
                        | crate::GenerationBoundary::BeforeProposer
                ) {
                    std::thread::sleep(delay);
                }
                Ok(())
            });
            let mut events = Vec::new();
            let mut callback = |token| {
                events.push(token);
                Ok(())
            };
            let result = engine.generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                if streaming { Some(&mut callback) } else { None },
            )?;
            assert_eq!(
                result.finish_reason,
                FinishReason::PredictionTimeLimit,
                "{backend:?}, speculative={speculative}"
            );
            assert!(
                result.token_ids.len() >= 2 && result.token_ids.len() < 8,
                "{result:?}"
            );
            assert!(result.text.contains('\n'));
            assert!(result.token_ids.iter().all(|id| *id == 1));
            assert_eq!(engine.scheduler.running_count(), 0);
            if speculative {
                assert!(
                    engine.last_speculative_stats().multi_token_accepts > 0,
                    "{:?}",
                    engine.last_speculative_stats()
                );
            }

            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    result.retained_cache_tokens,
                    engine
                        .native_slot_state()
                        .context("Native slot after timed commit")?
                        .materialized_tokens
                );
            }
            if streaming {
                assert_eq!(
                    events
                        .iter()
                        .map(|token: &crate::GenerateToken| token.token_id)
                        .collect::<Vec<_>>(),
                    result.token_ids
                );
                assert_eq!(
                    events.last().unwrap().finish_reason,
                    Some(FinishReason::PredictionTimeLimit)
                );
            }
            request.options.max_prediction_time = None;
            request.options.max_new_tokens = 2;
            request.options.speculative_mode = None;
            request.options.num_speculative_tokens = None;
            assert_eq!(engine.generate(request)?.token_ids, vec![1, 1]);
        }
    }
    Ok(())
}

#[test]
fn prediction_time_limit_stop_observers_trim_unpublished_speculative_kv_before_commit()
-> anyhow::Result<()> {
    use crate::logits::StopSequence;
    for (stop, fail_repair) in [
        (StopSequence::Tokens(vec![1]), false),
        (StopSequence::Tokens(vec![1]), true),
        (StopSequence::Text("unk".into()), false),
        (StopSequence::Text("unk".into()), true),
    ] {
        let directory = tempfile::tempdir()?;
        let mut engine = native_speculative_per_position_fixture(directory.path())?;
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
        request.options.max_new_tokens = 8;
        request.options.num_speculative_tokens = Some(2);
        request.options.stop_sequences = vec![stop];
        if fail_repair {
            engine
                .native_session
                .as_mut()
                .context("Native decoder")?
                .fail_rewind_after_for_test(2);
        }
        let mut events = Vec::new();
        let result = engine.generate_with_callbacks(
            request.clone(),
            None,
            Some(&mut |token| {
                events.push(token);
                Ok(())
            }),
        );
        if fail_repair {
            let error =
                result.expect_err("the stop-prefix rewind must encounter the injected failure");
            assert!(
                format!("{error:#}").contains("injected native decoder rewind failure"),
                "{error:#}"
            );
            assert!(events.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            let retry = engine.generate(request)?;
            assert_eq!(retry.token_ids, vec![1]);
            assert_eq!(retry.retained_cache_tokens, 5);
        } else {
            let result = result?;
            assert_eq!(result.token_ids, vec![1]);
            assert_eq!(
                result.finish_reason,
                FinishReason::StopSequence { index: 0 }
            );
            assert!(engine.last_speculative_stats().multi_token_accepts > 0);
            assert_eq!(
                result.retained_cache_tokens, 5,
                "five prompt tokens remain materialized while the selected stop token stays pending"
            );
            assert_eq!(engine.native_slot_state().unwrap().materialized_tokens, 5);
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].timings, result.timings);
        }
    }
    Ok(())
}

fn content_dependent_kv_fixture(source: &str) -> anyhow::Result<String> {
    use nxrt_loader::proto::onnx::{AttributeProto, attribute_proto::AttributeType};
    let mut model = onnx_std::textproto::from_textproto(source)?.to_proto()?;
    let graph = model
        .graph
        .as_mut()
        .context("native cancellation fixture needs a graph")?;
    let cast = graph
        .node
        .iter_mut()
        .find(|node| node.output == ["cast_input_ids"])
        .context("native cancellation fixture needs the input Cast")?;
    anyhow::ensure!(
        cast.op_type == "Cast" && cast.input == ["attention_mask"],
        "native cancellation fixture's Cast no longer consumes attention_mask"
    );
    cast.input = vec!["input_ids".into()];
    for kind in ["key", "value"] {
        let output = format!("present.0.{kind}");
        let node = graph
            .node
            .iter_mut()
            .find(|node| node.output == [output.as_str()])
            .with_context(|| format!("native cancellation fixture needs {output}"))?;
        anyhow::ensure!(
            node.op_type == "Identity" && node.input == ["current_kv"],
            "native cancellation fixture's {output} is no longer the current_kv identity"
        );
        node.op_type = "Concat".into();
        node.input = vec![format!("past_key_values.0.{kind}"), "current_kv".into()];
        node.attribute = vec![AttributeProto {
            name: "axis".into(),
            i: Some(2),
            r#type: AttributeType::Int as i32,
            ..AttributeProto::default()
        }];
    }
    Ok(onnx_std::textproto::to_textproto(
        &onnx_std::Model::from_proto(model)?,
    )?)
}

#[test]
fn native_content_dependent_kv_fixture_ignores_text_format_whitespace() -> anyhow::Result<()> {
    let source =
        include_str!("../../../../../tests/fixtures/tiny-native-engine/model.onnx.textproto");
    let expected = content_dependent_kv_fixture(source)?;
    let lf = source.lines().collect::<Vec<_>>().join("\n");
    for spelling in [
        lf.replace('\n', "\r\n"),
        lf.lines().map(str::trim).collect::<Vec<_>>().join(" "),
    ] {
        assert_eq!(content_dependent_kv_fixture(&spelling)?, expected);
    }
    Ok(())
}

#[test]
fn native_cancelled_prompt_replacement_restores_exact_kv_contents() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let directory = tempfile::tempdir()?;
    for name in ["inference_metadata.yaml", "tokenizer.json"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    // This fixture's KV must depend on token content; its constant logits
    // alone cannot distinguish an overwritten prefix from the old state.
    let graph = content_dependent_kv_fixture(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?;
    std::fs::write(directory.path().join("model.onnx.textproto"), graph)?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let session = engine.create_session()?;
    let mut request = tiny_native_cold_request(false);
    request.options.max_new_tokens = 1;
    engine.generate_in_session(session, request.clone())?;
    let cache = || "past_key_values.0.key";
    let baseline = engine
        .native_session
        .as_ref()
        .unwrap()
        .host_present_kv(cache())
        .context("warm KV")?;
    assert_eq!(baseline.0, [0.0]);
    let memory = engine.governor.memory().clone();
    let used = || nxrt_memory_governor::MemoryGovernor::used(&memory, nxrt_memory_api::Tier::Host);
    let before = used();
    let mut append = engine.native_sessions[&session].tokens.to_vec();
    append.push(0);
    let append_turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(session),
        &append,
    )?;
    assert!(matches!(
        &append_turn.baseline,
        NativeTurnBaseline::PreservedPrefix { .. }
    ));
    assert_eq!(used(), before, "an append must not copy the full KV cache");
    append_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    let snapshot_bytes = engine
        .native_session
        .as_mut()
        .unwrap()
        .past_snapshot_bytes()?;
    let replacement_turn = NativeDecoderTurnParticipant::admit(
        &mut engine,
        NativeSessionTarget::Conversation(session),
        &[1],
    )?;
    assert!(matches!(
        &replacement_turn.baseline,
        NativeTurnBaseline::Complete { .. }
    ));
    anyhow::ensure!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .inference_session()
            .host_tensor_allocator()?
            .host_payload_funding()
            .is_none(),
        "this legacy snapshot-quota fixture requires the ordinary Native target payload profile; add managed-payload charges explicitly when changing its resource profile"
    );
    let complete_charge = match &replacement_turn.baseline {
        NativeTurnBaseline::Complete { snapshot, _lease } => {
            assert_eq!(
                snapshot.bytes(),
                snapshot_bytes,
                "payload inventory semantics remain unchanged"
            );
            assert!(snapshot.shares_past_with(engine.native_session.as_ref().unwrap()));
            assert_eq!(_lease.bytes(), snapshot_bytes);
            snapshot.snapshot_header_bytes() + _lease.bytes()
        }
        _ => anyhow::bail!("replacement fixture requires a complete rollback boundary"),
    };
    assert_eq!(
        used(),
        before + complete_charge,
        "the undo header and ungoverned payload quota must be the only new charges"
    );

    replacement_turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    assert_eq!(
        used(),
        before,
        "resolved turn must release its snapshot reservation"
    );
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    request.prompt = GeneratePrompt::TokenIds(vec![1]);
    request.options.max_new_tokens = 4;
    let error = engine
        .generate_in_session_with_control_callbacks(session, request, control, None, None)
        .expect_err("replacement must cancel before commit");
    assert!(
        error.downcast_ref::<GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert_eq!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .host_present_kv(cache())
            .context("restored KV")?,
        baseline,
        "rewinding length alone cannot restore bytes overwritten by prompt replacement"
    );
    Ok(())
}

pub(super) fn compressed_native_engine(
    directory: &Path,
    prefix_reusable: bool,
) -> anyhow::Result<Engine> {
    compressed_native_engine_with_batch(directory, prefix_reusable, None)
}

fn compressed_native_engine_with_batch(
    directory: &Path,
    prefix_reusable: bool,
    batch: Option<usize>,
) -> anyhow::Result<Engine> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-deepseek-v4-csa");
    for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
        std::fs::copy(source.join(name), directory.join(name))?;
    }
    let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
        source.join("inference_metadata.yaml"),
    )?)?;
    let vocab_size = metadata["package"]["tokenizer"]["vocab_size"]
        .as_u64()
        .context("fixture vocabulary size")?;
    let vocab: serde_json::Map<String, serde_json::Value> = (0..vocab_size)
        .map(|token| (format!("t{token}"), serde_json::json!(token)))
        .collect();
    std::fs::write(
        directory.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[], "normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"t0"}
        }))?,
    )?;
    if prefix_reusable {
        let path = directory.join("inference_metadata.yaml");
        let metadata = std::fs::read_to_string(&path)?;
        anyhow::ensure!(
            metadata.contains("prefix_reusable: false"),
            "compressed fixture must declare prefix-reuse authority"
        );
        std::fs::write(
            path,
            metadata.replace("prefix_reusable: false", "prefix_reusable: true"),
        )?;
    }
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: batch,
            ..EngineConfig::default()
        },
    )
}

#[test]
fn tiered_batch_compressed_state_respects_group_reuse_authority() -> anyhow::Result<()> {
    for reusable in [false, true] {
        let directory = tempfile::tempdir()?;
        let mut engine = compressed_native_engine_with_batch(directory.path(), reusable, Some(2))?;
        let store = std::sync::Arc::new(engine.governor.open_tiered_prefix_store(
            nxrt_kv::TieredPrefixConfig {
                block_tokens: 3,
                cache_dir: Some(directory.path().join("cache")),
                ..Default::default()
            },
        )?);
        engine.tiered_prefix_store = Some(store.clone());
        let mut req = GenerateRequest::new(GeneratePrompt::TokenIds((1..=7).collect()));
        req.options.max_new_tokens = 2;
        req.options.greedy = true;
        req.options.stop_on_eos = false;
        let mut manager = engine.continuous_batch_manager(2)?;
        let first = crate::batched::finish_tiered_row(&mut manager, req.clone())?;
        let retry = crate::batched::finish_tiered_row(&mut manager, req)?;
        assert_eq!(first.prefix_cache_hit_len, 0);
        assert_eq!(retry.prefix_cache_hit_len, if reusable { 6 } else { 0 });
        assert_eq!(first.token_ids, retry.token_ids);
        assert_eq!(store.stats().puts, u64::from(reusable));
        if !reusable {
            assert_eq!(store.stats().lookups, 0);
        }
    }
    Ok(())
}

#[test]
fn native_compressed_prompt_replacement_cancellation_restores_complete_state() -> anyhow::Result<()>
{
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), false)?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(4);
    engine.generate_in_session(session, request.clone())?;
    assert_eq!(
        engine.native_recurrent_prefix_stats.stores, 0,
        "complete rollback checkpoints must not override a package's prefix_reusable=false contract"
    );
    let baseline = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let tokens = engine.native_sessions[&session].tokens.clone();
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 21, 22]);
    request.options.max_new_tokens = 2;
    let mut published = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                published.push(token.token_id);
                Ok(())
            }),
        )
        .expect_err("compressed replacement must cancel at the semantic commit boundary");
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert!(published.is_empty());
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(tokens)[..]
    );
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(restored.len(), baseline.len());
    assert_eq!(
        restored.host_contents(),
        baseline.host_contents(),
        "all compressed records, cursors and partial carries must survive cancellation"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(
        engine
            .generate_in_session(session, request.clone())?
            .token_ids
            .len(),
        2
    );
    assert_eq!(engine.generate(request.clone())?.token_ids.len(), 2);
    request.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 31, 32]);
    assert_eq!(
        engine.generate(request)?.token_ids.len(),
        2,
        "stateless replacement must reset a non-reusable partial prefix, not attempt an invalid record rewind"
    );
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
    Ok(())
}

#[test]
fn native_inplace_prompt_replacement_restores_complete_snapshot() -> anyhow::Result<()> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-scalar-gqa");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    engine.generate_in_session(session, request.clone())?;
    let native = engine.native_session.as_mut().unwrap();
    let baseline = native.snapshot_past()?;
    assert!(
        baseline.cpu_kv_snapshot().is_some(),
        "fixture must exercise an in-place backend"
    );
    let materialized = native.current_len();
    assert!(materialized > 0);
    let tokens = engine.native_sessions[&session].tokens.clone();
    let stamp = engine.native_sessions[&session].last_access;
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let mut replacement = request.clone();
    replacement.prompt = GeneratePrompt::TokenIds(vec![1]);
    replacement.options.max_new_tokens = 4;
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            replacement.clone(),
            control,
            None,
            None,
        )
        .expect_err("cancelled replacement must abort");
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(
        restored.cpu_kv_snapshot(),
        baseline.cpu_kv_snapshot(),
        "cancelled replacement must restore every live in-place KV row"
    );
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        materialized
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(tokens)[..]
    );
    assert_eq!(engine.native_sessions[&session].last_access, stamp);
    assert_eq!(engine.scheduler.running_count(), 0);
    replacement.options.max_new_tokens = 1;
    assert_eq!(
        engine
            .generate_in_session(session, replacement)?
            .token_ids
            .len(),
        1
    );
    // Stateless requests own only a discardable implementation cache, so
    // replacing it must keep working even without conversation snapshots.
    assert_eq!(engine.generate(request.clone())?.token_ids.len(), 1);
    request.prompt = GeneratePrompt::TokenIds(vec![1]);
    assert_eq!(engine.generate(request)?.token_ids.len(), 1);
    Ok(())
}

fn tiny_native_cold_request(speculative: bool) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 3;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    if speculative {
        request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 2,
        });
    }
    request
}

#[test]
fn prompt_progress_failure_does_not_publish_a_provisional_semantic_snapshot() -> anyhow::Result<()>
{
    use crate::pipeline::GenerationControl;
    let prompt = vec![1, 2, 3, 4, 5, 6, 7];
    for failure_at in [0, 3, prompt.len()] {
        let directory = tempfile::tempdir()?;
        let mut engine = compressed_native_engine(directory.path(), true)?;
        let session = engine.create_session()?;
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
        request.options.max_new_tokens = 1;
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request.options.semantic_prefix_len = Some(3);
        let control = GenerationControl::new().with_prompt_progress(move |progress| {
            if progress.processed == failure_at {
                anyhow::bail!("injected semantic-prefix progress failure");
            }
            Ok(())
        });
        let error = engine
            .generate_in_session_with_tool_policy_callbacks(
                session,
                request.clone(),
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                None,
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("injected semantic-prefix progress failure"),
            "{error:#}"
        );
        assert_eq!(engine.session_token_count(session)?, 0);
        assert_eq!(engine.scheduler.running_count(), 0);
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
        let key =
            native_semantic_prefix_key(engine.native_session.as_ref().unwrap(), None, &prompt[..3]);
        assert!(
            engine.prefix_cache.lookup(&key).is_none(),
            "an aborted turn must not publish its provisional semantic prefix"
        );
        let retry = engine.generate_in_session(session, request)?;
        assert_eq!(retry.token_ids.len(), 1);
        assert_eq!(retry.prefix_cache_hit_len, 0);
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
        assert!(engine.prefix_cache.lookup(&key).is_some());
        engine.close_session(session)?;
    }
    Ok(())
}

#[test]
fn prompt_progress_distinguishes_new_semantic_prefill_from_reused_snapshot() -> anyhow::Result<()> {
    use crate::pipeline::GenerationControl;
    use std::sync::{Arc, Mutex};
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), true)?;
    assert!(engine.prefix_reuse_permitted());
    assert!(
        engine
            .native_session
            .as_ref()
            .unwrap()
            .has_recurrent_state()
    );
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, 7]));
    request.options.max_new_tokens = 1;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(3);
    let mut results = Vec::new();
    for reused in [false, true] {
        let session = engine.create_session()?;
        let updates = Arc::new(Mutex::new(Vec::new()));
        let sink = updates.clone();
        let control = GenerationControl::new().with_prompt_progress(move |progress| {
            sink.lock().unwrap().push(progress);
            Ok(())
        });
        let result = engine.generate_in_session_with_tool_policy_callbacks(
            session,
            request.clone(),
            ToolCallPolicy::Disabled,
            Some(control),
            None,
            None,
        )?;
        let updates = updates.lock().unwrap();
        assert_eq!(updates.len(), if reused { 2 } else { 3 });
        assert_eq!(updates[0].processed, if reused { 3 } else { 0 });
        for update in updates.iter() {
            assert_eq!(update.total, 7);
            assert_eq!(update.cache, if reused { 3 } else { 0 });
        }
        assert_eq!(updates.last().unwrap().processed, 7);
        if !reused {
            assert_eq!(updates[1].processed, 3);
            assert!(updates[1].elapsed > std::time::Duration::ZERO);
        }
        assert_eq!(result.prefix_cache_hit_len, if reused { 3 } else { 0 });
        let timing = result.timings.unwrap();
        assert_eq!(timing.cached_prompt_tokens, result.prefix_cache_hit_len);
        assert_eq!(timing.prompt_tokens, if reused { 4 } else { 7 });
        assert_eq!(timing.prompt_elapsed, updates.last().unwrap().elapsed);
        results.push(result.token_ids);
    }
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    assert_eq!(engine.native_recurrent_prefix_stats.hits, 1);
    assert_eq!(
        results[0], results[1],
        "restored record partial-carry state must match its freshly evaluated prefix"
    );
    let mut oracle = compressed_native_engine(directory.path(), true)?;
    request.options.semantic_prefix_len = None;
    assert_eq!(oracle.generate(request)?.token_ids, results[0]);
    Ok(())
}

#[test]
fn native_semantic_prefix_rejects_foreign_state_at_exact_and_shorter_cuts() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let mut source = compressed_native_engine(directory.path(), true)?;
    let mut destination = compressed_native_engine(directory.path(), true)?;
    let prompt = vec![1, 2, 3, 4, 5, 6, 7];
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.clone()));
    request.options.max_new_tokens = 1;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.semantic_prefix_len = Some(3);
    let source_owner = source.create_session()?;
    let expected = source
        .generate_in_session(source_owner, request.clone())?
        .token_ids;
    let key =
        native_semantic_prefix_key(source.native_session.as_ref().unwrap(), None, &prompt[..3]);
    let (_, foreign) = source.prefix_cache.lookup(&key).unwrap();
    destination
        .prefix_cache
        .insert(destination.governor.memory(), &key, foreign)?;
    let target = destination.create_session()?;
    let error = destination
        .generate_in_session(target, request.clone())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("original physical owner"),
        "{error:#}"
    );
    assert_eq!(destination.session_token_count(target)?, 0);
    assert_eq!(destination.native_recurrent_prefix_stats.hits, 0);

    request.options.semantic_prefix_len = Some(4);
    let error = destination
        .generate_in_session(target, request.clone())
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("original physical owner"),
        "{error:#}"
    );
    assert_eq!(destination.session_token_count(target)?, 0);
    assert_eq!(destination.native_recurrent_prefix_stats.hits, 0);
    destination.prefix_cache = RecurrentPrefixes::default();
    let result = destination.generate_in_session(target, request.clone())?;
    assert_eq!(result.prefix_cache_hit_len, 0);
    assert_eq!(result.token_ids, expected);
    let peer = destination.create_session()?;
    let result = destination.generate_in_session(peer, request)?;
    assert_eq!(result.prefix_cache_hit_len, 4);
    assert_eq!(result.token_ids, expected);
    let mut different = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1, 2, 0, 4, 5, 6, 7]));
    different.options.max_new_tokens = 1;
    different.options.greedy = true;
    different.options.stop_on_eos = false;
    different.options.semantic_prefix_len = Some(4);
    let peer = destination.create_session()?;
    assert_eq!(
        destination
            .generate_in_session(peer, different)?
            .prefix_cache_hit_len,
        0
    );
    assert_eq!(source.session_token_count(source_owner)?, prompt.len() + 1);
    Ok(())
}

#[test]
fn prompt_progress_observes_real_forwards_and_precedes_committed_output() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let backend = EngineDecodeBackend::Native;
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let updates = Arc::new(Mutex::new(Vec::new()));
            let forward_seen = Arc::new(AtomicBool::new(false));
            let output_seen = Arc::new(AtomicBool::new(false));
            let seen = forward_seen.clone();
            let observed = updates.clone();
            let forwarded = forward_seen.clone();
            let published = output_seen.clone();
            let control = GenerationControl::new()
                .with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::AfterDecoderForward {
                        seen.store(true, Ordering::SeqCst);
                    }
                    Ok(())
                })
                .with_prompt_progress(move |progress| {
                    assert!(!published.load(Ordering::SeqCst));
                    assert_eq!(
                        forwarded.load(Ordering::SeqCst),
                        progress.processed == progress.total
                    );
                    observed.lock().unwrap().push(progress);
                    Ok(())
                });
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 2;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.cold_start = cold;
            let mut callback = |_: crate::config::GenerateToken| {
                output_seen.store(true, Ordering::SeqCst);
                Ok(())
            };
            let result = engine.generate_with_tool_policy_callbacks(
                request,
                ToolCallPolicy::Disabled,
                Some(control),
                None,
                Some(&mut callback),
            )?;
            let updates = updates.lock().unwrap();
            assert_eq!(updates.len(), 2);
            assert_eq!(updates[0].total, 3);
            assert_eq!(updates[0].cache, result.prefix_cache_hit_len);
            assert_eq!(updates[0].processed, updates[0].cache);
            assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[1].total, 3);
            assert_eq!(updates[1].cache, updates[0].cache);
            assert_eq!(updates[1].processed, 3);
            assert_eq!(updates[1].elapsed, result.timings.unwrap().prompt_elapsed);
            assert!(output_seen.load(Ordering::SeqCst));
        }
    }
    Ok(())
}

#[test]
fn prompt_progress_observer_failures_abort_without_publishing_tokens_or_history()
-> anyhow::Result<()> {
    use crate::pipeline::GenerationControl;
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let backend = EngineDecodeBackend::Native;
        for fail_after_forward in [false, true] {
            let mut engine = Engine::from_dir(
                &fixture,
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )?;
            let session = engine.create_session()?;
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 2;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            let control = GenerationControl::new().with_prompt_progress(move |progress| {
                if (progress.processed == progress.total) == fail_after_forward {
                    anyhow::bail!("injected prompt progress receiver failure");
                }
                Ok(())
            });
            let mut published = Vec::new();
            let mut callback = |token: crate::config::GenerateToken| {
                published.push(token.token_id);
                Ok(())
            };
            let error = engine
                .generate_in_session_with_tool_policy_callbacks(
                    session,
                    request.clone(),
                    ToolCallPolicy::Disabled,
                    Some(control),
                    None,
                    Some(&mut callback),
                )
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("injected prompt progress receiver failure"),
                "{error:#}"
            );
            assert!(published.is_empty());
            assert_eq!(engine.session_token_count(session)?, 0);
            assert_eq!(engine.scheduler.running_count(), 0);
            assert_eq!(
                engine
                    .generate_in_session(session, request)?
                    .token_ids
                    .len(),
                2
            );
            engine.close_session(session)?;
        }
    }
    Ok(())
}

#[test]
fn generation_timings_survive_commit_only_native_publication() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let backend = EngineDecodeBackend::Native;
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
            request.options.max_new_tokens = 3;
            request.options.greedy = true;
            request.options.stop_on_eos = false;
            request.options.cold_start = cold;
            let mut snapshots = Vec::new();
            let mut callback = |token: crate::config::GenerateToken| {
                snapshots.push(token.timings);
                Ok(())
            };
            let result = engine.generate_with_callback(request, Some(&mut callback))?;
            assert_eq!(snapshots.len(), 3);
            assert_eq!(snapshots.last().copied().flatten(), result.timings);
            for (index, sample) in snapshots.into_iter().enumerate() {
                let sample =
                    sample.context("ordinary decoder must preserve measured token timing")?;
                assert_eq!(sample.generated_tokens, index + 1);
                assert_eq!(sample.prompt_tokens + sample.cached_prompt_tokens, 3);
                assert!(!sample.prompt_elapsed.is_zero());
                assert!(!sample.generation_elapsed.is_zero());
                if cold {
                    assert_eq!(sample.cached_prompt_tokens, 0);
                }
            }
            let last = result.timings.unwrap();
            assert_eq!(last.cached_prompt_tokens, result.prefix_cache_hit_len);
        }
    }
    Ok(())
}

#[test]
fn generation_cache_reports_materialized_retention_after_cold_and_warm_turns() -> anyhow::Result<()>
{
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), true)?;
    let mut request = tiny_native_cold_request(false);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 2]);
    request.options.cold_start = true;
    let first = engine.generate(request.clone())?;
    assert_eq!(first.prefix_cache_hit_len, 0);
    assert_eq!(
        first.retained_cache_tokens,
        engine.native_session.as_ref().unwrap().current_len()
    );
    assert!(first.retained_cache_tokens > 0);
    let second = engine.generate(request.clone())?;
    assert_eq!(second.prefix_cache_hit_len, 0);
    assert_eq!(second.token_ids, first.token_ids);
    assert_eq!(second.retained_cache_tokens, first.retained_cache_tokens);
    assert!(engine.native_active_session.is_some());
    request.options.cold_start = false;
    let warm = engine.generate(request)?;
    assert!(warm.prefix_cache_hit_len > 0);
    assert_eq!(warm.token_ids, first.token_ids);
    assert_eq!(
        warm.retained_cache_tokens,
        engine.native_session.as_ref().unwrap().current_len()
    );
    Ok(())
}

#[test]
fn request_cancellation_stops_cold_native_and_prompt_lookup_without_publication()
-> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    for speculative in [false, true] {
        let mut engine = tiny_native_cold_engine()?;
        let mut request = tiny_native_cold_request(speculative);
        request.options.cold_start = true;
        let authority = GenerationControl::new();
        let cancellation = authority.clone();
        let boundary = if speculative {
            GenerationBoundary::BeforeWorkflowNode
        } else {
            GenerationBoundary::AfterDecoderForward
        };
        let control = authority.with_checkpoint(move |observed| {
            if observed == boundary {
                assert!(cancellation.cancel());
            }
            Ok(())
        });
        let mut published = Vec::new();
        let error = engine
            .generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    published.push(token.token_id);
                    Ok(())
                }),
            )
            .expect_err("cancelled cold generation must abort");
        assert!(
            error.downcast_ref::<GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(published.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        let actual = engine.generate(request.clone())?;
        let expected = tiny_native_cold_engine()?.generate(request)?;
        assert_eq!(
            actual.token_ids, expected.token_ids,
            "cancelled cold state leaked into retry"
        );
    }
    Ok(())
}

fn native_speculative_per_position_fixture(directory: &Path) -> anyhow::Result<Engine> {
    use nxrt_loader::proto::onnx::{self, AttributeProto, NodeProto, TensorProto};
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    for file in ["inference_metadata.yaml", "tokenizer.json"] {
        std::fs::copy(source.join(file), directory.join(file))?;
    }
    let mut model = onnx_std::textproto::from_textproto(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?
    .to_proto()?;
    let graph = model.graph.as_mut().context("speculative fixture graph")?;
    let constant = graph
        .node
        .iter_mut()
        .find(|node| node.output == ["logits"])
        .context("fixture logits constant")?;
    constant.output = vec!["base_logits".into()];
    graph.initializer.push(TensorProto {
        name: "vocab_width".into(),
        dims: vec![1],
        data_type: onnx::tensor_proto::DataType::Int64 as i32,
        int64_data: vec![2],
        ..Default::default()
    });
    graph.node.extend([
        NodeProto {
            op_type: "Shape".into(),
            input: vec!["input_ids".into()],
            output: vec!["token_shape".into()],
            ..Default::default()
        },
        NodeProto {
            op_type: "Concat".into(),
            input: vec!["token_shape".into(), "vocab_width".into()],
            output: vec!["logits_shape".into()],
            attribute: vec![AttributeProto {
                name: "axis".into(),
                i: Some(0),
                r#type: onnx::attribute_proto::AttributeType::Int as i32,
                ..Default::default()
            }],
            ..Default::default()
        },
        NodeProto {
            op_type: "Expand".into(),
            input: vec!["base_logits".into(), "logits_shape".into()],
            output: vec!["logits".into()],
            ..Default::default()
        },
    ]);
    let output = graph
        .output
        .iter_mut()
        .find(|port| port.name == "logits")
        .context("fixture logits output")?;
    let Some(onnx::type_proto::Value::TensorType(tensor)) =
        output.r#type.as_mut().and_then(|kind| kind.value.as_mut())
    else {
        anyhow::bail!("fixture logits tensor type");
    };
    tensor.shape.as_mut().context("fixture logits shape")?.dim[1].value = Some(
        onnx::tensor_shape_proto::dimension::Value::DimParam("sequence".into()),
    );
    std::fs::write(
        directory.join("model.onnx.textproto"),
        onnx_std::textproto::to_textproto(&onnx_std::Model::from_proto(model)?)?,
    )?;
    // This authored graph emits per-row constants and appends exact cast
    // mask values to KV. It has no sequence reduction or mutable kernel;
    // every retained row is exactly the same under successive one-row calls.
    let metadata_path = directory.join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
    metadata["model"]["target_verification"] =
        serde_yaml::Value::String("prefix_equivalent".into());
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}

#[test]
fn native_speculative_reporting_supports_sequential_last_only_rows_and_rejects_false_batch_proof()
-> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let mut request = tiny_native_cold_request(true);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
    request.options.max_new_tokens = 8;
    let mut output = Vec::new();
    let actual = engine.generate_with_callback(
        request.clone(),
        Some(&mut |token| {
            output.push(token.token_id);
            Ok(())
        }),
    )?;
    let mut reference_request = request.clone();
    reference_request.options.speculative_mode = None;
    let expected = tiny_native_cold_engine()?.generate(reference_request)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(output.as_slice(), actual.token_ids.as_ref());
    assert_eq!(actual.retained_cache_tokens, actual.token_ids.len() + 5 - 1);
    assert_eq!(engine.scheduler.running_count(), 0);

    // A deliberately false batched-row declaration must still reject the
    // real one-row graph before publishing any selected token.
    let mut engine = tiny_native_cold_engine()?;
    engine
        .native_session
        .as_mut()
        .context("Native target")?
        .declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
    output.clear();
    let error = engine
        .generate_with_callback(
            request.clone(),
            Some(&mut |token| {
                output.push(token.token_id);
                Ok(())
            }),
        )
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("1 logits row(s) for 2 draft tokens"),
        "{message}"
    );
    assert!(message.contains("num_speculative_tokens=1"), "{message}");
    assert!(output.is_empty());
    assert_eq!(engine.scheduler.running_count(), 0);
    request.options.speculative_mode = None;
    assert_eq!(
        engine.generate(request.clone())?.token_ids,
        tiny_native_cold_engine()?.generate(request)?.token_ids
    );
    Ok(())
}

#[test]
fn native_speculative_reporting_preserves_multi_token_counts_and_commit_only_delivery()
-> anyhow::Result<()> {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    let directory = tempfile::tempdir()?;
    let mut engine = native_speculative_per_position_fixture(directory.path())?;
    let mut request = tiny_native_cold_request(true);
    request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 1, 1, 0]);
    request.options.max_new_tokens = 8;
    let updates = Arc::new(Mutex::new(Vec::new()));
    let published = Arc::new(AtomicBool::new(false));
    let progress = updates.clone();
    let publication = published.clone();
    let control = crate::GenerationControl::new().with_prompt_progress(move |update| {
        assert!(
            !publication.load(Ordering::SeqCst),
            "progress must precede committed output"
        );
        progress.lock().unwrap().push(update);
        Ok(())
    });
    let mut tokens = Vec::new();
    let result = engine.generate_with_control_callbacks(
        request.clone(),
        control,
        None,
        Some(&mut |token| {
            published.store(true, Ordering::SeqCst);
            tokens.push(token);
            Ok(())
        }),
    )?;
    assert!(engine.last_speculative_stats().multi_token_accepts > 0);
    assert_eq!(
        result.token_ids,
        native_speculative_per_position_fixture(directory.path())?
            .generate({
                request.options.speculative_mode = None;
                request
            })?
            .token_ids
    );
    assert_eq!(tokens.len(), 8);
    let updates = updates.lock().unwrap();
    assert_eq!(updates.len(), 2);
    assert_eq!(updates[0].processed, 0);
    assert_eq!(updates[1].processed, 5);
    for update in updates.iter() {
        assert_eq!(update.total, 5);
        assert_eq!(update.cache, 0);
    }
    let timing = result.timings.context("native speculative final timing")?;
    assert_eq!(timing.prompt_tokens, 5);
    assert_eq!(timing.cached_prompt_tokens, 0);
    assert_eq!(timing.generated_tokens, 8);
    assert_eq!(timing.speculative, Some(engine.last_speculative_stats()));
    assert!(timing.speculative.unwrap().proposed_tokens > 0);
    assert_eq!(timing.prompt_elapsed, updates[1].elapsed);
    assert!(!timing.prompt_elapsed.is_zero());
    assert!(!timing.generation_elapsed.is_zero());
    for (index, token) in tokens.iter().enumerate() {
        let sample = token.timings.context("native speculative token timing")?;
        assert_eq!(sample.generated_tokens, index + 1);
        let stats = sample
            .speculative
            .context("committed speculative counters")?;
        assert!(stats.proposed_tokens >= stats.accepted_tokens);
        assert!(stats.proposed_tokens <= timing.speculative.unwrap().proposed_tokens);
        if index > 0 {
            let previous = tokens[index - 1].timings.unwrap().speculative.unwrap();
            assert!(stats.proposed_tokens >= previous.proposed_tokens);
            assert!(stats.accepted_tokens >= previous.accepted_tokens);
        }
        assert_eq!(sample.prompt_elapsed, timing.prompt_elapsed);
        if index > 0 {
            assert!(
                sample.generation_elapsed >= tokens[index - 1].timings.unwrap().generation_elapsed
            );
        }
    }
    assert_eq!(tokens.last().unwrap().timings, result.timings);
    Ok(())
}

#[test]
fn native_speculative_reporting_failures_and_phase_cancellation_abort_without_output()
-> anyhow::Result<()> {
    for at in [0, 3] {
        for cancel in [false, true] {
            let mut engine = tiny_native_cold_engine()?;
            let mut request = tiny_native_cold_request(true);
            request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
            let authority = crate::GenerationControl::new();
            let cancellation = authority.clone();
            let control = authority.with_prompt_progress(move |update| {
                if update.processed == at {
                    if cancel {
                        cancellation.cancel();
                    } else {
                        anyhow::bail!("injected speculative progress failure");
                    }
                }
                Ok(())
            });
            let mut output = Vec::new();
            let error = engine
                .generate_with_control_callbacks(
                    request.clone(),
                    control,
                    None,
                    Some(&mut |token| {
                        output.push(token);
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(output.is_empty());
            assert_eq!(engine.scheduler.running_count(), 0);
            if cancel {
                assert!(
                    error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                    "{error:#}"
                );
            } else {
                assert!(format!("{error:#}").contains("injected speculative progress failure"));
            }
            let retry = engine.generate(request.clone())?;
            let clean = tiny_native_cold_engine()?.generate(request)?;
            assert_eq!(retry.token_ids, clean.token_ids);
            assert_eq!(
                retry.timings.unwrap().speculative,
                clean.timings.unwrap().speculative
            );
        }
    }
    for boundary in [
        crate::GenerationBoundary::AfterProposer,
        crate::GenerationBoundary::AfterVerifier,
    ] {
        let mut engine = tiny_native_cold_engine()?;
        let authority = crate::GenerationControl::new();
        let cancellation = authority.clone();
        let control = authority.with_checkpoint(move |at| {
            if at == boundary {
                cancellation.cancel();
            }
            Ok(())
        });
        let mut output = Vec::new();
        let mut request = tiny_native_cold_request(true);
        request.prompt = GeneratePrompt::TokenIds(vec![1, 1, 1]);
        let error = engine
            .generate_with_control_callbacks(
                request.clone(),
                control,
                None,
                Some(&mut |token| {
                    output.push(token);
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            error.downcast_ref::<crate::GenerationCancelled>().is_some(),
            "{error:#}"
        );
        assert!(output.is_empty());
        assert_eq!(engine.scheduler.running_count(), 0);
        let retry = engine.generate(request.clone())?;
        let clean = tiny_native_cold_engine()?.generate(request)?;
        assert_eq!(retry.token_ids, clean.token_ids);
        assert_eq!(
            retry.timings.unwrap().speculative,
            clean.timings.unwrap().speculative
        );
    }
    Ok(())
}

/// The callback the server passes here emits `DriverEvent::Token`
/// immediately. Both routes must therefore retain all callback payloads
/// until their native turn has committed.
#[test]
fn cold_native_and_prompt_lookup_flush_staged_tokens_once_in_order() -> anyhow::Result<()> {
    for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
        let mut engine = tiny_native_cold_engine()?;
        let request = tiny_native_cold_request(speculative);
        let mut observed = Vec::new();
        let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            observed.push(token.token_id);
            Ok(())
        };

        let result = engine.generate_with_callback(request, Some(&mut callback))?;
        assert_eq!(
            observed, result.token_ids,
            "{route} must flush each committed staged token once and in order"
        );
        assert_eq!(
            observed.len(),
            result.token_ids.len(),
            "{route} must neither omit nor duplicate a staged token"
        );
    }
    Ok(())
}

/// A one-token staging limit injects an error only after the first native
/// token has been selected and buffered. It exercises the same public cold
/// route the server calls, whose callback directly publishes token events.
#[test]
fn cold_native_and_prompt_lookup_abort_after_staging_without_publishing_tokens()
-> anyhow::Result<()> {
    for (route, speculative) in [("cold native", false), ("native prompt lookup", true)] {
        let mut engine = tiny_native_cold_engine()?;
        let request = tiny_native_cold_request(speculative);
        let mut externally_published = Vec::new();
        let mut callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            externally_published.push(token.token_id);
            Ok(())
        };

        let error = with_native_output_stage_limit_for_test(1, || {
            engine.generate_with_callback(request.clone(), Some(&mut callback))
        })
        .expect_err("{route} must fail when its second staged token exceeds the test limit");
        let message = format!("{error:#}");
        assert!(
            message.contains("output staging exhausted its 1-token admission after buffering 1"),
            "{route} must fail after staging token one, got: {message}"
        );
        assert!(
            externally_published.is_empty(),
            "{route} must not publish a DriverEvent::Token-shaped callback from an aborted turn"
        );
        assert_eq!(
            engine.native_active_session, None,
            "{route} must restore the cold native-session baseline"
        );
        assert_eq!(
            engine
                .native_session
                .as_ref()
                .expect("native engine owns its decode session")
                .current_len(),
            0,
            "{route} must restore the cold native decoder baseline"
        );

        let mut retry_events = Vec::new();
        let mut retry_callback = |token: crate::GenerateToken| -> anyhow::Result<()> {
            retry_events.push(token.token_id);
            Ok(())
        };
        let retry = engine.generate_with_callback(request.clone(), Some(&mut retry_callback))?;
        let mut control = tiny_native_cold_engine()?;
        let expected = control.generate(request)?;
        assert_eq!(
            retry.token_ids, expected.token_ids,
            "{route} retry after an aborted staged turn must be deterministic"
        );
        assert_eq!(
            retry_events, retry.token_ids,
            "{route} retry must publish only its committed stream"
        );
    }
    Ok(())
}

#[test]
fn native_poison_is_generation_scoped_and_siblings_keep_dispatching() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let poisoned = engine.create_session()?;
    let sibling = engine.create_session()?;
    let poisoned_identity = engine.ensure_native_session_dispatchable(poisoned)?;
    assert!(poison_native_generation(
        &mut engine.native_sessions,
        poisoned_identity,
        "synthetic rollback failure".to_string(),
    ));

    let request = tiny_native_cold_request(false);
    let sibling_result = engine.generate_in_session(sibling, request.clone())?;
    assert!(!sibling_result.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(sibling));
    let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
    let sibling_access = engine.native_sessions[&sibling].last_access;
    let access_counter = engine.native_access_counter;
    let speculative_stats = engine.last_speculative_stats;
    let connector_stats = engine.connector.stats().clone();

    let refusal = engine
        .generate_in_session(poisoned, request.clone())
        .expect_err("the poisoned logical generation must fail closed");
    let refusal = format!("{refusal:#}");
    assert!(
        refusal.contains(&format!(
            "native logical session {poisoned} generation 1 is poisoned"
        )) && refusal.contains("reset the session"),
        "poison refusal must name the exact repair: {refusal}"
    );
    assert_eq!(engine.native_active_session, Some(sibling));
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
    assert_eq!(engine.native_access_counter, access_counter);
    assert_eq!(engine.last_speculative_stats, speculative_stats);
    assert_eq!(engine.connector.stats(), &connector_stats);

    engine.reset_session(poisoned)?;
    let reset = &engine.native_sessions[&poisoned];
    assert_eq!(reset.generation, 2);
    assert!(reset.poison.is_none());
    assert!(reset.tokens.is_empty());
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    let recovered = engine.generate_in_session(poisoned, request)?;
    assert!(!recovered.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(poisoned));

    assert!(
        !poison_native_generation(
            &mut engine.native_sessions,
            poisoned_identity,
            "stale generation".to_string(),
        ),
        "a stale generation must not poison the reset session"
    );
    assert!(engine.native_sessions[&poisoned].poison.is_none());

    engine.close_session(poisoned)?;
    assert!(!engine.native_sessions.contains_key(&poisoned));
    assert!(engine.native_sessions.contains_key(&sibling));
    assert!(engine.close_session(poisoned).is_err());

    for cycle in 0..64 {
        let id = engine.create_session()?;
        let identity = engine.ensure_native_session_dispatchable(id)?;
        assert!(poison_native_generation(
            &mut engine.native_sessions,
            identity,
            format!("cycle {cycle}"),
        ));
        engine.close_session(id)?;
        assert_eq!(
            engine.native_sessions.len(),
            1,
            "poison tombstones must leave with their logical session"
        );
    }
    Ok(())
}

#[test]
fn failed_active_turn_poisons_only_its_logical_generation() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let failed = engine.create_session()?;
    let sibling = engine.create_session()?;
    engine.generate_in_session(failed, tiny_native_cold_request(false))?;
    assert_eq!(engine.native_active_session, Some(failed));

    let mut append = tiny_native_cold_request(false);
    let mut prompt = engine.native_sessions[&failed].tokens.as_slice().to_vec();
    prompt.push(0);
    append.prompt = GeneratePrompt::TokenIds(prompt);
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_rewind_after_for_test(0);
    let failure =
        with_native_output_stage_limit_for_test(1, || engine.generate_in_session(failed, append))
            .expect_err("the active turn's rollback must hit the injected rewind failure");
    let failure = format!("{failure:#}");
    assert!(
        failure.contains("injected native decoder rewind failure")
            && failure.contains(&format!(
                "logical session {failed} generation 1 was poisoned and detached"
            )),
        "failed rollback must identify the exact logical generation: {failure}"
    );
    assert_eq!(engine.native_active_session, None);
    assert!(
        engine.native_sessions[&failed]
            .poison
            .as_deref()
            .is_some_and(|reason| reason.contains("injected native decoder rewind failure"))
    );

    let sibling_result = engine.generate_in_session(sibling, tiny_native_cold_request(false))?;
    assert!(!sibling_result.token_ids.is_empty());
    assert_eq!(engine.native_active_session, Some(sibling));
    let sibling_tokens = engine.native_sessions[&sibling].tokens.clone();
    let sibling_access = engine.native_sessions[&sibling].last_access;
    let access_counter = engine.native_access_counter;
    let refusal = engine
        .generate_in_session(failed, tiny_native_cold_request(false))
        .expect_err("the poisoned generation must refuse a retry before mutation");
    assert!(format!("{refusal:#}").contains(&format!(
        "native logical session {failed} generation 1 is poisoned"
    )));
    assert_eq!(engine.native_active_session, Some(sibling));
    assert_eq!(
        &(engine.native_sessions[&sibling].tokens)[..],
        &(sibling_tokens)[..]
    );
    assert_eq!(engine.native_sessions[&sibling].last_access, sibling_access);
    assert_eq!(engine.native_access_counter, access_counter);

    engine.reset_session(failed)?;
    assert_eq!(engine.native_sessions[&failed].generation, 2);
    assert!(engine.native_sessions[&failed].poison.is_none());
    let retry = engine.generate_in_session(failed, tiny_native_cold_request(false))?;
    assert!(!retry.token_ids.is_empty());
    Ok(())
}

#[test]
fn native_reset_and_close_publish_only_after_physical_retirement() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let session = engine.create_session()?;
    engine.native_default_session = Some(session);
    engine.generate_in_session(session, tiny_native_cold_request(false))?;
    assert_eq!(engine.native_active_session, Some(session));

    let before_tokens = engine.native_sessions[&session].tokens.clone();
    let before_generation = engine.native_sessions[&session].generation;
    let before_access = engine.native_sessions[&session].last_access;
    let before_counter = engine.native_access_counter;
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_next_reset_for_test();
    let reset = engine
        .reset_session(session)
        .expect_err("injected physical reset must abort logical reset");
    assert!(
        format!("{reset:#}").contains("injected native decoder reset failure"),
        "reset error must retain its physical cause: {reset:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(before_tokens)[..]
    );
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation
    );
    assert_eq!(engine.native_sessions[&session].last_access, before_access);
    assert_eq!(engine.native_access_counter, before_counter);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(engine.native_default_session, Some(session));

    engine.reset_session(session)?;
    assert!(engine.native_sessions[&session].tokens.is_empty());
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation + 1
    );
    assert_eq!(engine.native_active_session, None);
    assert_eq!(engine.native_default_session, Some(session));
    engine.reset_session(session)?;
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_generation + 2,
        "repeated reset starts another clean, defined generation"
    );

    engine.generate_in_session(session, tiny_native_cold_request(false))?;
    let before_close_tokens = engine.native_sessions[&session].tokens.clone();
    let before_close_generation = engine.native_sessions[&session].generation;
    let before_close_access = engine.native_sessions[&session].last_access;
    let before_close_counter = engine.native_access_counter;
    engine
        .native_session
        .as_mut()
        .context("native decoder")?
        .fail_next_reset_for_test();
    let close = engine
        .close_session(session)
        .expect_err("injected physical retirement must abort logical close");
    assert!(
        format!("{close:#}").contains("injected native decoder reset failure"),
        "close error must retain its physical cause: {close:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(before_close_tokens)[..]
    );
    assert_eq!(
        engine.native_sessions[&session].generation,
        before_close_generation
    );
    assert_eq!(
        engine.native_sessions[&session].last_access,
        before_close_access
    );
    assert_eq!(engine.native_access_counter, before_close_counter);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(engine.native_default_session, Some(session));

    engine.close_session(session)?;
    assert!(!engine.native_sessions.contains_key(&session));
    assert_eq!(engine.native_active_session, None);
    assert_eq!(engine.native_default_session, None);
    assert!(engine.close_session(session).is_err());
    Ok(())
}

fn prefill_request(tokens: &[TokenId]) -> PrefillRequest {
    PrefillRequest {
        prompt: GeneratePrompt::TokenIds(tokens.to_vec()),
        max_context: None,
        cold_start: false,
    }
}

#[test]
fn generation_cache_prioritized_result_captures_committed_session_state() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            ..Default::default()
        },
    )?;
    let session_id = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![2, 4, 3]));
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    let results = engine.drive_prioritized_requests(vec![PrioritizedGenerateRequest {
        session_id,
        request,
        priority: Priority::Normal,
    }])?;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].result.prefix_cache_hit_len, 0);
    let timing = results[0]
        .result
        .timings
        .context("prioritized decoder timing")?;
    assert_eq!(timing.prompt_tokens, 3);
    assert_eq!(timing.generated_tokens, 2);
    assert!(!timing.prompt_elapsed.is_zero());
    let retained = engine.native_session.as_ref().unwrap().current_len();
    assert!(retained >= 3);
    assert_eq!(results[0].result.retained_cache_tokens, retained);
    engine.close_session(session_id)?;
    Ok(())
}

#[test]
fn prompt_only_progress_reports_actual_work_without_observer_time_or_generated_tokens()
-> anyhow::Result<()> {
    use std::sync::{Arc, Mutex};
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        let mut engine = Engine::from_dir(
            &fixture,
            EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        for cold in [true, false] {
            let updates = Arc::new(Mutex::new(Vec::new()));
            let sink = updates.clone();
            let control = crate::GenerationControl::new().with_prompt_progress(move |progress| {
                sink.lock().unwrap().push(progress);
                // Observer work is not model work and must not enter the
                // accumulated execution time reported by later updates.
                std::thread::sleep(std::time::Duration::from_millis(20));
                Ok(())
            });
            let mut request = prefill_request(&[2, 4, 3]);
            request.cold_start = cold;
            let result = engine.prefill_with_callbacks(request, Some(control), None)?;
            let updates = updates.lock().unwrap();
            assert_eq!(updates.len(), 2);
            let cache = if cold { 0 } else { 3 };
            assert_eq!(result.prefix_cache_hit_len, cache);
            assert_eq!(result.timings.cached_prompt_tokens, cache);
            assert_eq!(result.timings.prompt_tokens, 3 - cache);
            assert_eq!(result.timings.generated_tokens, 0);
            assert_eq!(result.timings.generation_elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[0].processed, cache);
            assert_eq!(updates[0].elapsed, std::time::Duration::ZERO);
            assert_eq!(updates[1].processed, 3);
            assert_eq!(updates[1].elapsed, result.timings.prompt_elapsed);
            for progress in updates.iter() {
                assert_eq!(progress.total, 3);
                assert_eq!(progress.cache, cache);
            }
            if cache == 3 {
                assert_eq!(result.timings.prompt_elapsed, std::time::Duration::ZERO);
            } else {
                assert!(!result.timings.prompt_elapsed.is_zero());
            }
        }
    }
    Ok(())
}

#[test]
fn prompt_only_progress_observer_error_or_cancel_never_publishes_provisional_cache()
-> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    {
        for at in [0, 3] {
            for cancel in [false, true] {
                let mut engine = Engine::from_dir(
                    &fixture,
                    EngineConfig {
                        native_device: Some(crate::NativeDecodeDevice::Cpu),
                        ..Default::default()
                    },
                )?;
                let authority = crate::GenerationControl::new();
                let cancellation = authority.clone();
                let control = authority.with_prompt_progress(move |progress| {
                    if progress.processed == at {
                        if cancel {
                            cancellation.cancel();
                        } else {
                            anyhow::bail!("injected prompt-only progress failure");
                        }
                    }
                    Ok(())
                });
                let error = engine
                    .prefill_with_callbacks(prefill_request(&[2, 4, 3]), Some(control), None)
                    .unwrap_err();
                if cancel {
                    assert!(
                        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
                        "{error:#}"
                    );
                } else {
                    assert!(format!("{error:#}").contains("injected prompt-only progress failure"));
                }
                assert_eq!(engine.scheduler.running_count(), 0);
                let result = engine.prefill(prefill_request(&[2, 4, 3]))?;
                assert_eq!(
                    result.prefix_cache_hit_len, 0,
                    "failed work must be recomputed at {at}, {cancel}"
                );
                assert_eq!(result.retained_cache_tokens, 3);
            }
        }
    }
    Ok(())
}

#[test]
fn prompt_only_prefill_continuation_matches_fresh_generation() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(
        result,
        PrefillResult {
            timings: result.timings,
            prompt_tokens: 3,
            prefix_cache_hit_len: 0,
            retained_cache_tokens: 3,
        }
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.to_vec()));
    request.options.max_new_tokens = 2;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    let generated = engine.generate(request.clone())?;
    assert!(generated.prefix_cache_hit_len > 0);
    assert!(generated.retained_cache_tokens >= prompt.len());
    let mut cold = request.clone();
    cold.options.cold_start = true;
    let cold_result = engine.generate(cold)?;
    assert_eq!(cold_result.prefix_cache_hit_len, 0);
    assert!(cold_result.retained_cache_tokens >= prompt.len());
    assert_eq!(cold_result.token_ids, generated.token_ids);
    assert!(engine.generate(request.clone())?.prefix_cache_hit_len > 0);
    let oracle = Engine::from_dir(
        &fixture,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?
    .generate(request)?;
    assert_eq!(generated.token_ids, oracle.token_ids);
    assert_eq!(generated.text, oracle.text);
    Ok(())
}

#[test]
fn prompt_only_prefill_honors_declared_no_prefix_reuse() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let directory = tempfile::tempdir()?;
    for name in ["model.onnx.textproto", "tokenizer.json"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?
        .replace("prefix_reusable: true", "prefix_reusable: false");
    std::fs::write(directory.path().join("inference_metadata.yaml"), metadata)?;
    let mut engine = Engine::from_dir(
        directory.path(),
        super::super::tests::local_tiered_engine_config(2),
    )?;
    let prompt = [2, 4, 3];
    engine.prefill(prefill_request(&prompt))?;
    assert_eq!(engine.last_connector_stats().stores, 0);
    assert_eq!(
        engine
            .prefill(prefill_request(&prompt))?
            .prefix_cache_hit_len,
        0
    );
    Ok(())
}

#[test]
fn prompt_only_prefill_resident_hit_requires_no_snapshot_budget() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &source,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let prompt = [2, 4, 3];
    engine.prefill(prefill_request(&prompt))?;
    let memory = engine.governor.memory();
    let available =
        nxrt_memory_governor::MemoryGovernor::available(memory, nxrt_memory_api::Tier::Host);
    let _pressure = nxrt_memory_governor::MemoryGovernor::reserve(
        memory,
        nxrt_memory_api::Tier::Host,
        available,
        Holder::DecoderTurnSnapshot.role(),
        Holder::DecoderTurnSnapshot.id(),
    )?;
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(result.prefix_cache_hit_len, prompt.len());
    assert_eq!(result.timings.prompt_tokens, 0);
    assert_eq!(engine.scheduler.running_count(), 0);
    Ok(())
}

#[test]
fn prompt_only_prefill_cold_start_resets_connector_request_counters() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(
        &fixture,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            kv_connector: KvConnectorConfig {
                backend: KvConnectorBackend::LocalTiered(nxrt_kv::LocalTieredConfig {
                    chunk_size: 2,
                    page_size: 2,
                    ..Default::default()
                }),
                chunk_size: 2,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let mut request = prefill_request(&[2, 4, 3, 5]);
    engine.prefill(request.clone())?;
    assert!(engine.last_connector_stats().stores > 0);
    request.cold_start = true;
    engine.prefill(request.clone())?;
    let first_cold = engine.last_connector_stats();
    assert_eq!(first_cold.lookups, 0);
    engine.prefill(request)?;
    assert_eq!(engine.last_connector_stats(), first_cold);
    Ok(())
}

#[test]
fn cancelled_prompt_only_prefill_does_not_publish_connector_prefix() -> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine =
        Engine::from_dir(&fixture, super::super::tests::local_tiered_engine_config(2))?;
    let prompt = [2, 4, 3];
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let error = engine
        .prefill_with_callbacks(prefill_request(&prompt), Some(control), None)
        .unwrap_err();
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert_eq!(engine.last_connector_stats().stores, 0);

    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(
        engine
            .prefill(prefill_request(&prompt))?
            .prefix_cache_hit_len,
        0
    );
    Ok(())
}

fn native_prefill_content_engine(directory: &Path, reusable: bool) -> anyhow::Result<Engine> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?;
    let metadata = if reusable {
        metadata
    } else {
        anyhow::ensure!(
            metadata.contains("prefix_reusable: true"),
            "fixture must declare its reuse policy"
        );
        metadata.replace("prefix_reusable: true", "prefix_reusable: false")
    };
    std::fs::write(directory.join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(
        source.join("tokenizer.json"),
        directory.join("tokenizer.json"),
    )?;
    std::fs::write(
        directory.join("model.onnx.textproto"),
        content_dependent_kv_fixture(&std::fs::read_to_string(
            source.join("model.onnx.textproto"),
        )?)?,
    )?;
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}
#[test]
fn prompt_only_prefill_native_cache_reuses_real_kv_and_recomputes_changed_suffixes()
-> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), true)?;
    for (tokens, expected, cold) in [
        (vec![4, 5, 6], 0, false),
        (vec![4, 5, 6], 3, false),
        (vec![4, 5, 6, 7, 8], 3, false),
        (vec![4, 5, 9, 10], 2, false),
        (vec![4, 5], 2, false),
        (vec![11, 12, 13], 0, false),
        (vec![11, 12, 13], 0, true),
        (vec![14; 16], 0, false),
        (vec![14; 16], 16, false),
    ] {
        let mut request = prefill_request(&tokens);
        request.cold_start = cold;
        let result = engine.prefill(request.clone())?;
        assert_eq!(result.prompt_tokens, tokens.len());
        assert_eq!(result.retained_cache_tokens, tokens.len());
        assert_eq!(
            result.prefix_cache_hit_len, expected,
            "{tokens:?}, cold={cold}"
        );
        let mut oracle = Engine::from_dir(
            directory.path(),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        request.cold_start = true;
        oracle.prefill(request)?;
        for port in ["past_key_values.0.key", "past_key_values.0.value"] {
            let actual = engine
                .native_session
                .as_ref()
                .unwrap()
                .host_present_kv(port)
                .context("materialized native prefill KV")?;
            let expected = oracle
                .native_session
                .as_ref()
                .unwrap()
                .host_present_kv(port)
                .context("cold prefill oracle KV")?;
            assert_eq!(actual, expected, "physical KV {port} for {tokens:?}");
        }
        assert_eq!(
            engine.native_session.as_ref().unwrap().current_len(),
            tokens.len()
        );
        assert_eq!(engine.scheduler.running_count(), 0);
    }
    Ok(())
}
#[test]
fn prompt_only_prefill_native_cache_honors_policy_and_does_not_reset_a_full_hit()
-> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), false)?;
    for _ in 0..2 {
        assert_eq!(
            engine
                .prefill(prefill_request(&[4, 5, 6]))?
                .prefix_cache_hit_len,
            0
        );
    }
    let directory = tempfile::tempdir()?;
    let mut engine = native_prefill_content_engine(directory.path(), true)?;
    let request = prefill_request(&[4, 5, 6]);
    engine.prefill(request.clone())?;
    engine
        .native_session
        .as_mut()
        .unwrap()
        .fail_next_reset_for_test();
    assert_eq!(engine.prefill(request.clone())?.prefix_cache_hit_len, 3);
    let mut cold = request.clone();
    cold.cold_start = true;
    let error = engine.prefill(cold).unwrap_err();
    assert!(
        format!("{error:#}").contains("injected native decoder reset failure"),
        "{error:#}"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    assert_eq!(engine.prefill(request)?.prefix_cache_hit_len, 3);
    let other = engine.create_session()?;
    let mut generation = GenerateRequest::new(GeneratePrompt::TokenIds(vec![4, 5, 6]));
    generation.options.max_new_tokens = 1;
    generation.options.temperature = 0.0;
    generation.options.stop_on_eos = false;
    engine.generate_in_session(other, generation)?;
    let other_history = engine.native_sessions[&other].tokens.clone();
    assert_eq!(engine.native_active_session, Some(other));
    assert_eq!(
        engine
            .prefill(prefill_request(&[4, 5, 6]))?
            .prefix_cache_hit_len,
        0,
        "matching logical tokens owned by another physical session cannot count as reuse"
    );
    assert_eq!(
        &(engine.native_sessions[&other].tokens)[..],
        &(other_history)[..]
    );
    assert_eq!(
        engine
            .prefill(prefill_request(&[4, 5, 6]))?
            .prefix_cache_hit_len,
        3
    );
    Ok(())
}
#[test]
fn prompt_only_prefill_retains_exact_native_prompt_and_cancellation_is_atomic() -> anyhow::Result<()>
{
    let mut engine = tiny_native_cold_engine()?;
    let prompt = [0, 0, 0];
    let result = engine.prefill(prefill_request(&prompt))?;
    assert_eq!(result.prompt_tokens, prompt.len());
    let session = engine.native_default_session.unwrap();
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(prompt)[..]
    );
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        prompt.len()
    );
    let access = engine.native_sessions[&session].last_access;
    let authority = crate::GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            cancel.cancel();
        }
        Ok(())
    });
    let error = engine
        .prefill_with_callbacks(prefill_request(&[0, 0]), Some(control), None)
        .unwrap_err();
    assert!(
        error.downcast_ref::<crate::GenerationCancelled>().is_some(),
        "{error:#}"
    );
    assert_eq!(
        &(engine.native_sessions[&session].tokens)[..],
        &(prompt)[..]
    );
    assert_eq!(engine.native_sessions[&session].last_access, access);
    assert_eq!(engine.native_active_session, Some(session));
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        prompt.len()
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    engine.prefill(prefill_request(&prompt))?;
    assert_eq!(
        engine.native_session.as_ref().unwrap().current_len(),
        prompt.len()
    );
    let mut request = tiny_native_cold_request(false);
    request.prompt = GeneratePrompt::TokenIds(prompt.to_vec());
    let actual = engine.generate(request.clone())?;
    assert_eq!(
        actual.token_ids,
        tiny_native_cold_engine()?.generate(request)?.token_ids
    );
    Ok(())
}

#[test]
fn prompt_only_prefill_refuses_empty_invalid_and_over_context_before_admission()
-> anyhow::Result<()> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut engine = Engine::from_dir(&fixture, crate::fixture_engine_config())?;
    for (tokens, limit, field) in [
        (vec![], None, "at least one"),
        (vec![999999], None, "token id"),
        (vec![2, 4, 3], Some(2), "max_context"),
        (vec![2], Some(0), "max_context"),
    ] {
        let mut request = prefill_request(&tokens);
        request.max_context = limit;
        let mut admitted = false;
        let error = engine
            .prefill_with_callbacks(request, None, Some(&mut || admitted = true))
            .unwrap_err();
        assert!(format!("{error:#}").contains(field), "{error:#}");
        assert!(!admitted);
        assert_eq!(engine.scheduler.running_count(), 0);
    }
    Ok(())
}

#[test]
fn speculative_workspace_rows_follow_the_exact_runtime_plan() {
    let chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
        1024 * 1024 * 1024,
    ));
    let mut options = GenerateOptions {
        greedy: true,
        temperature: 0.0,
        speculative_mode: Some(SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 4,
        }),
        ..GenerateOptions::default()
    };
    let plan = native_speculation_plan(&options, &chain).unwrap();
    assert_eq!(native_workspace_query_rows(1, Some(&plan), 8, None), 4);
    assert_eq!(native_workspace_query_rows(8, Some(&plan), 8, None), 8);

    options.num_speculative_tokens = Some(1024);
    let widened = native_speculation_plan(&options, &chain).unwrap();
    assert_eq!(widened.width, 1024);
    assert_eq!(native_workspace_query_rows(1, Some(&widened), 1, None), 1);
    assert_eq!(
        native_workspace_query_rows(1, Some(&widened), 8, Some(3)),
        2
    );
    let runtime_width = crate::native_speculative::verification_width(widened.width, 5, 3);
    assert_eq!(
        native_workspace_query_rows(1, Some(&widened), 5, Some(4)),
        1usize.max(runtime_width)
    );

    options.num_speculative_tokens = None;
    options.speculative_mode = Some(SpeculativeMode::Mtp(crate::config::MtpConfig {
        head_model: PathBuf::from("mtp.onnx"),
        target_hidden_output: "hidden".to_string(),
        embedding_weights: PathBuf::from("embedding.bin"),
        lm_head_weights: PathBuf::from("lm_head.bin"),
        vocab_size: 1,
        hidden_size: 1,
        kv_mode: nxrt_metadata::ProposalCacheMode::GrowCache,
        num_speculative_tokens: 3,
    }));
    let mtp = native_speculation_plan(&options, &chain).unwrap();
    assert_eq!(mtp.width, 4);
    assert_eq!(native_workspace_query_rows(1, Some(&mtp), 8, None), 4);

    assert_eq!(native_workspace_query_rows(3, None, 8, None), 3);
}

/// An engine whose package the interpreter drives, sharing one scheduler.
///
/// `holds_decode_core()` is false here (no `session`, no `native_session`),
/// so generation takes the no-decode-core branch #1723 introduced and #1900
/// wired admission into. `budget_bytes` is the whole KV byte budget, which
/// is what decides whether a request is admitted at all.
///
/// This literal was written out three times across these tests before it
/// was a helper; every field but the budget was identical in all three, and
/// a fixture that is copied is a fixture that drifts.
fn interpreted_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::Stateless,
    )
}

/// The same fixture over a package that declares session-scoped state.
///
/// `create_session` refuses a package that publishes tokens and declares no
/// conversation, so a test that opens a session needs one that does. Kept
/// as a separate constructor rather than a flag on every call site: the
/// stateless fixture is the right one everywhere a session is not opened,
/// and the two differ in exactly one declared property.
fn interpreted_session_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::LoopCarriedSession,
    )
}

/// An engine whose package carries its conversation as a prompt prefix,
/// which is the only shape whose turns cost more than the request states.
fn interpreted_conversation_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::PromptPrefixConversation,
    )
}

fn interpreted_engine_inner(
    budget_bytes: u64,
    shape: crate::pipeline::generation::TestSessionShape,
) -> anyhow::Result<Engine> {
    let tokenizer_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/tokenizer.json")
        .canonicalize()?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;
    let scheduler_config = nxrt_scheduler::SchedulerConfig {
        bytes_per_token: Some(10),
        ..nxrt_scheduler::SchedulerConfig::default()
    };
    let governor = EngineResourceGovernor::new(
        ResourceLimits::default(),
        false,
        ModelKvConfig::known(10, 1),
        0,
    )?;
    let mut engine = Engine {
        context_limit: None,
        #[cfg(any(test, feature = "test-output-staging"))]
        native_stream_test_gate: None,
        #[cfg(feature = "workflow-test-support")]
        workflow_selection_test_gate: None,
        session_fork_origin: SessionForkOrigin::new(),
        workflow: Box::new(match shape {
            crate::pipeline::generation::TestSessionShape::Stateless => {
                crate::pipeline::generation::test_decoder_runtime()?
            }
            crate::pipeline::generation::TestSessionShape::LoopCarriedSession => {
                crate::pipeline::generation::test_session_decoder_runtime()?
            }
            crate::pipeline::generation::TestSessionShape::PromptPrefixConversation => {
                crate::pipeline::generation::test_conversation_decoder_runtime()?
            }
        }),
        workflow_sessions: HashMap::new(),
        workflow_session_ids: SharedSessionIds::new(),
        decode_backend: EngineDecodeBackend::Native,
        metadata: InferenceMetadata::default(),
        metadata_hints: MetadataHints::default(),
        kv_cache: PagedKvCache::new(1, 1),
        prefix_cache: RecurrentPrefixes::default(),
        kv_model: None,
        scheduler: Scheduler::with_byte_budget(
            scheduler_config,
            nxrt_scheduler::ByteBudget::new(budget_bytes),
        ),
        governor: Arc::new(governor),
        native_session: None,
        resident_decoder_state: Default::default(),
        native_adapters: None,
        weight_placement: None,
        memory_strategy_plan: MemoryStrategyPlan::unknown(0, None, "test engine fixture"),
        native_sessions: HashMap::new(),
        native_active_session: None,
        native_active_cut: Default::default(),
        native_session_ids: SharedSessionIds::new(),
        native_access_counter: 0,
        native_default_session: None,
        native_retention: crate::engine::NativeSessionRetention::Lru(8),
        native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
        tiered_prefix_store: None,
        tiered_prefix_model_hint: Vec::new(),
        native_proposer: None,
        proposer_pool: Arc::new(std::sync::Mutex::new(
            crate::speculative::pool::ProposerPool::new(),
        )),
        sidecar_load_context: None,
        tokenizer: Some(Arc::new(tokenizer)),
        fim_config: None,
        num_speculative_tokens: 1,
        speculative_mode: SpeculativeMode::None,
        last_speculative_stats: SpeculativeStats::default(),
        connector: ConnectorBridge::null(),
        external_kv_request: None,
        _prepared_model: None,
    };
    // This fixture's actual hosted workflow is ORT reference and owns no
    // Native components. Prove the mismatched Native claim is rejected,
    // then use its declared backend for scheduler acceptance/error tests.
    let error = engine.processor_allocation_scope().err().context(
        "a Native claim without loaded Native components must refuse processor allocation",
    )?;
    anyhow::ensure!(
        format!("{error:#}").contains("require loaded Native components"),
        "{error:#}"
    );
    engine.decode_backend = EngineDecodeBackend::Ort;
    Ok(engine)
}

#[test]
fn native_generate_rejects_over_kv_byte_budget_before_backend_run() -> anyhow::Result<()> {
    let mut engine = interpreted_engine_with_byte_budget(10)?;
    // This refusal deliberately requests Native without loading a decoder:
    // the scheduler must reject before touching that unavailable provider.
    engine.decode_backend = EngineDecodeBackend::Native;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
    request.options.max_new_tokens = 1;
    request.options.stop_on_eos = false;

    let mut admitted = false;
    let mut on_admitted = || admitted = true;
    let error = engine
        .generate_with_callbacks(request, Some(&mut on_admitted), None)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("scheduler admission failed: KV byte budget"),
        "{error}"
    );
    assert!(
        !error.contains("native decoder session is unavailable"),
        "native backend was touched before scheduler admission rejected: {error}"
    );
    assert!(!admitted, "refused requests must not signal admission");
    Ok(())
}

/// The reject direction for the fixture the test below accepts.
///
/// That test needs a package declaring `scope: session` state, so it uses a
/// fixture built to have some. A fixture that grants what it is meant to
/// test is worth exactly nothing unless the ungranted case is shown to be
/// refused, and both fixtures come from one builder differing in one flag —
/// so this pins that the flag is what the refusal turns on.
///
/// It is also the only unit test of the refusal itself. #1892 added the
/// gate; how it was discovered to be load-bearing is that it silently broke
/// a test written for something else, which is a slower way to find out.
#[test]
fn create_session_refuses_a_package_that_declares_no_conversation() -> anyhow::Result<()> {
    let mut engine = interpreted_engine_with_byte_budget(10)?;
    assert!(!engine.holds_decode_core());

    let error = engine
        .create_session()
        .expect_err("a package publishing tokens with no session state cannot hold a session");

    assert_eq!(
        crate::engine::package_execution_error(&error),
        Some(PackageExecutionError::NoSessionState),
        "the refusal must be the typed one a front end reads for its status code, \
         not prose that happens to say something similar: {error}"
    );
    Ok(())
}

/// The cold-call test above exercises `generate_interpreted`; a
/// continuing workflow session reaches the exact same no-decode-core
/// branch through [`Engine::generate_in_workflow_session`] instead (the
/// path a server session-continuation route uses), and must be admitted
/// through the identical scheduler mechanism rather than skip it because
/// the request already names a session.
#[test]
fn native_generate_in_workflow_session_rejects_over_kv_byte_budget() -> anyhow::Result<()> {
    let mut engine = interpreted_session_engine_with_byte_budget(10)?;

    // No decode core: this engine's sessions are workflow sessions,
    // opened through the same public `create_session` a real caller
    // (e.g. a server session-continuation route) would use.
    assert!(!engine.holds_decode_core());
    let session_id = engine.create_session()?;

    let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
        GeneratePrompt::TokenIds(vec![1]),
    ));
    request.request.options.max_new_tokens = 1;
    request.request.options.stop_on_eos = false;

    let mut admitted = false;
    let mut on_admitted = || admitted = true;
    let error = engine
        .generate_in_workflow_session(session_id, request, Some(&mut on_admitted), None)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("scheduler admission failed: KV byte budget"),
        "{error}"
    );
    assert!(
        !error.contains("references unavailable value"),
        "a continuing session must be rejected at admission, not deep inside node \
         execution once an unbound loop value goes missing: {error}"
    );
    assert!(!admitted, "refused requests must not signal admission");
    Ok(())
}

/// A continuing turn is admitted for the conversation it carries, not just
/// for the tokens the request states.
///
/// `generate_with_pipeline_callbacks` reuses the session's own scheduler id
/// when the request names a live workflow session, and mints a fresh one
/// otherwise. That choice is not bookkeeping: it is the whole input to the
/// carry lookup in `admit_interpreted_generate_request`, which adds
/// `session_prepended_prompt_len` only when the id it was handed is a
/// session it knows. Under a fresh id the carry silently reads 0 and turn N
/// of a conversation is admitted as though it were turn 1 -- verbatim the
/// under-reservation that function's own comment warns about, on exactly
/// the turns that need the most.
///
/// Nothing caught that. Making the reuse arm unreachable
/// (`Some(id) if false && ...`) left the whole lib suite green, because the
/// only other test reaching this branch asserts a *refusal* -- and a
/// refusal arrives identically under a reused id and a fresh one.
///
/// Both arms open a real session on one engine and differ **only** by
/// whether that session has heard anything. Not "session vs no session":
/// that would also change which branch runs, and a refusal could then be
/// blamed on the path rather than on the prefix. Holding the path fixed is
/// what makes the carried conversation the sole explanation for the
/// difference between them.
#[test]
fn a_continuing_turn_is_admitted_for_the_conversation_it_carries() -> anyhow::Result<()> {
    // 10 B/token, so this budget holds 3 tokens. A turn stating 1 prompt
    // token and 1 new token needs 2 of them and fits. The same turn on a
    // session already holding 3 tokens needs 5 and cannot.
    let mut engine = interpreted_conversation_engine_with_byte_budget(30)?;
    assert!(!engine.holds_decode_core());

    let fresh = engine.create_session()?;
    let continuing = engine.create_session()?;
    engine
        .workflow
        .seed_session_conversation(&continuing.to_string(), &[7, 8, 9])?;

    // The seed has to be readable through the declaration the scheduler
    // reads, or both arms would cost the same and this test would be
    // pinning the budget rather than the carry.
    assert_eq!(
        engine
            .workflow
            .session_prepended_prompt_len(&continuing.to_string()),
        3,
        "the seeded conversation must be visible to the accounting under test"
    );
    assert_eq!(
        engine
            .workflow
            .session_prepended_prompt_len(&fresh.to_string()),
        0,
        "a session that has heard nothing carries nothing"
    );

    let mut wrong = Vec::new();
    for (label, session_id, refuse) in [
        ("a session that has heard nothing", fresh, false),
        ("a session holding 3 tokens", continuing, true),
    ] {
        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
            GeneratePrompt::TokenIds(vec![1]),
        ));
        request.request.options.max_new_tokens = 1;
        request.request.options.stop_on_eos = false;

        let mut admitted = false;
        let mut on_admitted = || admitted = true;
        let error = engine
            .generate_in_workflow_session(session_id, request, Some(&mut on_admitted), None)
            .map(|_| String::from("<generation succeeded>"))
            .unwrap_or_else(|error| error.to_string());
        // The fixture's interpreted decoder cannot finish a generation, so
        // the admitted arm still returns `Err`. Matching the admission
        // refusal specifically is what keeps "was not refused" from being
        // satisfied by any other failure.
        let refused = error.contains("scheduler admission failed: KV byte budget");
        match (refuse, refused) {
            (true, false) => wrong.push(format!(
                "{label}: a turn whose carried conversation exceeds the budget was \
                 admitted; got: {error}"
            )),
            (false, true) => wrong.push(format!(
                "{label}: a turn the budget has room for was refused: {error}"
            )),
            _ => {}
        }
        if admitted == refuse {
            wrong.push(format!(
                "{label}: on_admitted() {} the scheduler {} this turn; generation result: {error}",
                if admitted {
                    "fired although"
                } else {
                    "stayed silent although"
                },
                if refuse { "refused" } else { "admitted" }
            ));
        }
    }

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

/// #2251: the carried prefix is charged from the map that holds it, not
/// gated on a second map that merely agrees today.
///
/// `admit_interpreted_generate_request` used to gate the carry on
/// `workflow_sessions` (engine-side, keyed by `SessionId`) while reading
/// its value from `workflow.worker.session_state` (pipeline-side, keyed by
/// `(String, cell)`). `session_prepended_prompt_len` is already total --
/// it returns 0 for a session it does not know -- so when the two maps
/// agree the gate is redundant, and when they diverge it can only discard
/// a real prefix and under-reserve. No input exists for which it helps.
///
/// A redundant gate cannot be tested through the agreeing case, which is
/// why deleting it left the rest of the suite green. This builds the
/// divergence the gate purported to handle: a conversation still live in
/// the pipeline while the engine map has forgotten it, which is what any
/// future close/reset/eviction path that skips `forget_session` leaves
/// behind. The failure mode is silent -- an admission that should have
/// been a refusal -- so no existing assertion reaches it.
///
/// Each arm gets its own engine. Sharing one would let the admitted arm's
/// reservation, which `admit_*` takes and only `complete()` returns, pay
/// for the other arm's refusal and let this pass with the carry ignored.
#[test]
fn a_carried_conversation_is_charged_even_when_the_engine_map_forgot_the_session()
-> anyhow::Result<()> {
    let mut wrong = Vec::new();
    for (label, seed, refuse) in [
        ("a forgotten session that has heard nothing", &[][..], false),
        ("a forgotten session holding 3 tokens", &[7, 8, 9][..], true),
    ] {
        // 10 B/token, so this budget holds 3 tokens. A turn stating 1
        // prompt token and 1 new token needs 2 and fits; the same turn
        // carrying 3 earlier tokens needs 5 and cannot.
        let mut engine = interpreted_conversation_engine_with_byte_budget(30)?;
        let session_id = engine.create_session()?;
        if !seed.is_empty() {
            engine
                .workflow
                .seed_session_conversation(&session_id.to_string(), seed)?;
        }

        // The divergence itself. `create_session` is what put the id in the
        // engine-side map, so this genuinely removes it rather than being a
        // no-op -- asserted below, because a silently-failed removal would
        // send both arms down the agreeing path and pass while proving
        // nothing.
        assert!(
            engine.workflow_sessions.remove(&session_id).is_some(),
            "{label}: the engine-side map must have held the session for removing it to mean \
             anything"
        );
        assert_eq!(
            engine
                .workflow
                .session_prepended_prompt_len(&session_id.to_string()),
            seed.len(),
            "{label}: the conversation must still be readable from the map the carry is read \
             from, or this arm is not testing the carry"
        );

        let prompt = GeneratePrompt::TokenIds(vec![1]);
        let error = engine
            .admit_interpreted_generate_request(session_id, &prompt, 1)
            .map(|_| String::from("<admitted>"))
            .unwrap_or_else(|error| error.to_string());
        // Matching the budget refusal specifically keeps "was refused"
        // from being satisfied by an unrelated failure.
        let refused = error.contains("scheduler admission failed: KV byte budget");
        match (refuse, refused) {
            (true, false) => wrong.push(format!(
                "{label}: the carried conversation was not charged, so a turn over budget was \
                 admitted; got: {error}"
            )),
            (false, true) => wrong.push(format!(
                "{label}: a turn the budget has room for was refused: {error}"
            )),
            _ => {}
        }
    }

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

/// The half of #1900 that a rejection test cannot reach: the reservation an
/// admitted request takes is handed back when it finishes.
///
/// Both tests above assert a *refusal*, and a refusal is equally consistent
/// with an engine that admits nothing and with one that admits correctly
/// but never releases. So `scheduler.complete()` on this path was not under
/// test: deleting that one line left the whole 618-test lib suite green.
///
/// The observable chosen here is the user-visible consequence rather than
/// the internal counter. On a budget sized for exactly one request, a leak
/// makes the *second* request fail admission -- the first never let go.
/// A test that asserts "refused because over budget" and a test that
/// asserts "not refused, because the previous request released" are
/// falsified by opposite mutations, which is the point of having both.
///
/// The fixture cannot complete a generation -- its interpreted decoder
/// wants a KV value no component produces -- so neither call returns `Ok`.
/// That is exactly the case the release has to survive: `complete()` runs
/// on the error path too, and a request that admits and then fails must not
/// strand its bytes.
#[test]
fn an_admitted_interpreted_request_releases_its_reservation_for_the_next_one() -> anyhow::Result<()>
{
    // One prompt token plus one new token at 10 bytes each, and nothing to
    // spare: enough for a single request at a time, never for two at once.
    let mut engine = interpreted_engine_with_byte_budget(20)?;
    assert!(!engine.holds_decode_core());

    let mut refusals = Vec::new();
    let mut admissions = 0usize;
    for _ in 0..2 {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 1;
        request.options.stop_on_eos = false;
        let mut on_admitted = || admissions += 1;
        if let Err(error) = engine.generate_with_callbacks(request, Some(&mut on_admitted), None) {
            let error = error.to_string();
            if error.contains("scheduler admission failed") {
                refusals.push(error);
            }
        }
    }

    assert!(
        refusals.is_empty(),
        "a request must not be refused for bytes an earlier finished request still holds: {}",
        refusals.join(" | ")
    );
    assert_eq!(
        admissions, 2,
        "the admission callback fires once per request the scheduler accepted"
    );
    assert_eq!(
        engine.scheduler.running_count(),
        0,
        "no sequence may still be running once every request has finished"
    );
    Ok(())
}

/// The accept direction for a tensor-bound request: it is admitted, and it
/// signals admission exactly once.
///
/// `on_admitted` carries two contracts at that call site. To the server it
/// means "you may begin streaming": `run_generation`'s success arm never
/// touches the admission sender (only its error arm does), so this callback
/// is the *only* thing that ever resolves that oneshot with `Ok` on a
/// request that succeeds. Drop the call and every successful tensor-bound
/// request becomes a 500 at the awaiting end while the generation itself
/// completes perfectly. To the engine it means "the scheduler admitted
/// this".
///
/// #1964 added this test when those two had come apart: the branch fired
/// the callback without taking a reservation, so the engine contract was
/// false and only the server one held. #1891 closed that, and the test is
/// kept because it now pins *both* -- which is strictly more than it could
/// pin before, and it is the only guard on the server-facing half.
///
/// The asymmetry #1964 identified is why the obvious falsifier is still the
/// wrong one. Asserting `!admitted` passes under the change that deletes
/// the call, and therefore goes green exactly when serving breaks. This
/// asserts the contract a mutation can actually violate.
///
/// The budget is the load-bearing number: it must leave room, or the
/// request is now refused and never reaches the callback at all. That is
/// itself the discriminator between the two behaviours -- shrink it to `1`
/// and this test passes on the pre-#1891 branch and fails after it, which
/// is how the fix was verified rather than assumed. Its sibling
/// [`a_bound_tensor_does_not_exempt_a_request_from_scheduler_admission`]
/// owns the refuse direction.
///
/// Limitation, stated rather than implied: this fixture's interpreted
/// decoder cannot complete a generation, so what is pinned is that the
/// branch signals admission, not that it does so on a run returning `Ok`.
/// The signal is unconditional and precedes the work, so it is the same
/// line either way -- but an end-to-end version needs a package the
/// interpreter can finish, and that fixture does not exist yet.
#[test]
fn a_tensor_bound_request_signals_admission_exactly_once() -> anyhow::Result<()> {
    // Room for the request: after #1891 a tensor-bound request takes a real
    // reservation, so a budget that refuses it would never reach the
    // callback this test exists to pin.
    let mut engine = interpreted_engine_with_byte_budget(20)?;
    assert!(!engine.holds_decode_core());

    let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
        GeneratePrompt::TokenIds(vec![1]),
    ));
    request.request.options.max_new_tokens = 1;
    request.request.options.stop_on_eos = false;
    let request = request.with_input(
        "pixel_values",
        nxrt_model_io::Value::from_slice_i64(&[0], &[1])?,
    );

    // Assert the precondition rather than trusting the test's name: a
    // request that lost its inputs takes the prompt path instead, where a
    // different call site signals admission, and this test would then pass
    // for a reason that has nothing to do with binding tensors.
    assert!(
        !request.inputs.is_empty(),
        "this test is only about the branch a tensor-carrying request takes"
    );

    let mut admissions = 0usize;
    {
        let mut on_admitted = || admissions += 1;
        let _ = engine.generate_with_pipeline_callbacks(request, Some(&mut on_admitted), None);
    }

    assert_eq!(
        admissions, 1,
        "a tensor-bound request must signal admission exactly once: the server's \
         admission oneshot has no other resolver on a successful generation"
    );
    Ok(())
}

/// #1891's residual, and the one case none of the three tests above can
/// reach: a request that binds a tensor.
///
/// Every admission test written for #1900/#1904 sends a *prompt*, and
/// `generate_with_pipeline_callbacks` splits on exactly that -- a request
/// carrying inputs or component overrides is not prompt-only, takes the
/// `!prompt_only` branch, and that branch fires `on_admitted()` and runs
/// the workflow without ever consulting the scheduler. So the byte budget
/// #1900 wired in is enforced for `generate("hello")` and not for the same
/// engine, same budget, same prompt plus one bound tensor.
///
/// The control is the point: both arms use one engine constructor and one
/// budget, and differ only by the tensor. If the fixture simply failed for
/// its own reasons, or the budget refused everything, both arms would read
/// the same. They do not, and the arm that differs is the one that skipped
/// admission.
///
/// The second assertion is the one that cannot be satisfied by a symptom
/// fix: `on_admitted()` firing when nothing admitted is a lie to whatever
/// is on the other end of it -- for the server driver that callback is a
/// oneshot that tells a waiting client "you are in", so it must not be sent
/// by a path that made no such decision.
#[test]
fn a_bound_tensor_does_not_exempt_a_request_from_scheduler_admission() -> anyhow::Result<()> {
    // Same shape as `native_generate_rejects_over_kv_byte_budget_before_backend_run`:
    // one prompt token plus one new token at 10 bytes each needs 20, and
    // this engine has 10. Every arm below is over budget by construction.
    fn over_budget_request() -> crate::pipeline::PipelineGenerateRequest {
        let mut request = crate::pipeline::PipelineGenerateRequest::new(GenerateRequest::new(
            GeneratePrompt::TokenIds(vec![1]),
        ));
        request.request.options.max_new_tokens = 1;
        request.request.options.stop_on_eos = false;
        request
    }

    // Both ways a request stops being prompt-only, because a fix that
    // admits bound tensors and forgets overrides leaves the same hole open
    // through the other door. The last arm is the other polarity: three
    // refusals are equally consistent with a path that admits correctly and
    // with one that refuses everything it cannot recognise, and only an arm
    // that must be *accepted* tells those apart.
    fn bound_tensor() -> anyhow::Result<nxrt_model_io::Value> {
        Ok(nxrt_model_io::Value::from_slice_i64(&[0], &[1])?)
    }
    let arms = vec![
        ("prompt-only (control)", 10u64, true, over_budget_request()),
        (
            "one bound tensor",
            10,
            true,
            over_budget_request().with_input("pixel_values", bound_tensor()?),
        ),
        (
            "one component override",
            10,
            true,
            over_budget_request().with_component_override("decoder", "decoder"),
        ),
        (
            "one bound tensor, inside budget",
            10_000,
            false,
            over_budget_request().with_input("pixel_values", bound_tensor()?),
        ),
    ];

    let mut wrong = Vec::new();
    for (label, budget, refuse, request) in arms {
        let mut engine = interpreted_engine_with_byte_budget(budget)?;
        assert!(!engine.holds_decode_core());
        let mut admitted = false;
        let mut on_admitted = || admitted = true;
        let error = engine
            .generate_with_pipeline_callbacks(request, Some(&mut on_admitted), None)
            .map(|_| String::from("<generation succeeded>"))
            .unwrap_or_else(|error| error.to_string());
        let refused = error.contains("scheduler admission failed: KV byte budget");
        match (refuse, refused) {
            (true, false) => wrong.push(format!(
                "{label}: over-budget request was not refused at the door; got: {error}"
            )),
            (false, true) => wrong.push(format!(
                "{label}: a request the budget has room for was refused: {error}"
            )),
            _ => {}
        }
        // The callback reports the decision the scheduler made, so it fires
        // exactly when the request was admitted -- never on a refusal, and
        // never on a path that reached the workflow without asking.
        if admitted == refuse {
            wrong.push(format!(
                "{label}: on_admitted() {} the scheduler {} this request",
                if admitted {
                    "fired although"
                } else {
                    "stayed silent although"
                },
                if refuse { "refused" } else { "admitted" }
            ));
        }
    }

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[test]
fn native_backend_batching_capability_reports_single_sequence() -> anyhow::Result<()> {
    let tokenizer_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/tokenizer.json")
        .canonicalize()?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;
    let governor = EngineResourceGovernor::new(
        ResourceLimits::default(),
        false,
        ModelKvConfig::known(10, 1),
        0,
    )?;
    // A native engine reports batch=1 even when the model's KV I/O shape
    // (here StaticCache, which batches under ORT) would otherwise support
    // batching: the cap is a property of the native decode path, not the
    // model. This is the honesty guarantee -- capability is not read off the
    // decode_path alone.
    let mut engine = Engine {
        context_limit: None,
        #[cfg(any(test, feature = "test-output-staging"))]
        native_stream_test_gate: None,
        #[cfg(feature = "workflow-test-support")]
        workflow_selection_test_gate: None,
        session_fork_origin: SessionForkOrigin::new(),
        workflow: Box::new(crate::pipeline::generation::test_decoder_runtime()?),
        workflow_sessions: HashMap::new(),
        workflow_session_ids: SharedSessionIds::new(),
        decode_backend: EngineDecodeBackend::Native,
        metadata: InferenceMetadata::default(),
        metadata_hints: MetadataHints::default(),
        kv_cache: PagedKvCache::new(1, 1),
        prefix_cache: RecurrentPrefixes::default(),
        kv_model: None,
        scheduler: Scheduler::with_byte_budget(
            nxrt_scheduler::SchedulerConfig::default(),
            nxrt_scheduler::ByteBudget::new(10),
        ),
        governor: Arc::new(governor),
        native_session: None,
        resident_decoder_state: Default::default(),
        native_adapters: None,
        weight_placement: None,
        memory_strategy_plan: MemoryStrategyPlan::unknown(0, None, "test engine fixture"),
        native_sessions: HashMap::new(),
        native_active_session: None,
        native_active_cut: Default::default(),
        native_session_ids: SharedSessionIds::new(),
        native_access_counter: 0,
        native_default_session: None,
        native_retention: crate::engine::NativeSessionRetention::Lru(8),
        native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
        tiered_prefix_store: None,
        tiered_prefix_model_hint: Vec::new(),
        native_proposer: None,
        proposer_pool: Arc::new(std::sync::Mutex::new(
            crate::speculative::pool::ProposerPool::new(),
        )),
        sidecar_load_context: None,
        tokenizer: Some(Arc::new(tokenizer)),
        fim_config: None,
        num_speculative_tokens: 1,
        speculative_mode: SpeculativeMode::None,
        last_speculative_stats: SpeculativeStats::default(),
        connector: ConnectorBridge::null(),
        external_kv_request: None,
        _prepared_model: None,
    };

    let capability = engine.batching_capability();
    assert_eq!(
        capability.max_concurrent_sequences(),
        Some(1),
        "native decode path pins batch to 1"
    );
    assert!(!capability.supports_batching());
    assert!(!capability.allows(2));
    assert_eq!(capability.effective_max_batch(4), 1);
    assert!(
        capability.reason().contains("native"),
        "reason must name the backend: {}",
        capability.reason()
    );
    // Tie the reported capability to reality: the native engine cannot
    // actually build a batched manager for more than one sequence.
    assert!(
        engine.continuous_batch_manager(2).is_err(),
        "native backend must not build a >1 continuous batch manager"
    );
    Ok(())
}
