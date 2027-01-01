use super::*;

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
        engine.resources(),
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
        engine.resources(),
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
#[test]
fn disposable_resident_turn_keeps_named_state_after_fenced_failure_and_retry() -> anyhow::Result<()>
{
    use crate::native_decode::resident::disposable_successor_retired;
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, mut decoder) =
        crate::native_decode::resident::fixture_decoder_with_registration(
            engine.resources(),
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
            engine.resources(),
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
        crate::native_decode::resident::retained_close_fixture_decoder(engine.resources())?;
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
        crate::native_decode::resident::retained_close_fixture_decoder(engine.resources())?;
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
