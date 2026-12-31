use super::*;

fn engine(fixture: &str) -> anyhow::Result<Engine> {
    Engine::from_dir(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(fixture),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

fn request(tokens: impl AsRef<[TokenId]>, count: usize) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.as_ref().to_vec()));
    request.options.session_prompt_mode = crate::SessionPromptMode::Full;
    request.options.max_new_tokens = count;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    request
}

#[test]
fn native_fork_requires_permission_and_complete_dependency_coverage() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-engine")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let pin = engine.checkpoint_native_session(source)?;
    let mut io = engine.metadata.decoder_io().unwrap().clone();
    let original = io.clone();
    let position = pin.position();
    io.state_groups[0].recovery.branch_access = nxrt_metadata::BranchAccess::Denied;
    engine.metadata.set_derived_decoder_io(io);
    let error = engine.prepare_session_fork(source, position).unwrap_err();
    assert!(error.to_string().contains("branch_access"), "{error}");
    let base = engine.session_version(source)?;
    let rollback = engine.checkpoint_session_at_version(&base)?;
    assert!(
        rollback
            .fork(&mut engine)
            .unwrap_err()
            .to_string()
            .contains("branch_access")
    );
    let mut io = original.clone();
    io.state_groups[0]
        .recovery
        .coordinate_with
        .insert("other".into());
    engine.metadata.set_derived_decoder_io(io);
    let error = engine.prepare_session_fork(source, position).unwrap_err();
    assert!(error.to_string().contains("other"), "{error}");
    engine.metadata.set_derived_decoder_io(original);
    engine.prepare_session_fork(source, position)?;
    Ok(())
}

#[test]
fn native_core_fork_copies_actual_rng_kv_and_pending_cursor() -> anyhow::Result<()> {
    let mut hidden_verified = false;
    for fixture in [
        "tiny-native-random-state",
        "tiny-native-scalar-gqa",
        "tiny-native-engine",
        "tiny-mtp-full",
    ] {
        let mut engine = engine(fixture)?;
        let source = engine.create_session()?;
        engine.generate_in_session(source, request([0], 2))?;
        let tokens = engine.native_sessions[&source].tokens.clone();
        let physical = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert!(physical.len() < tokens.len());
        let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
        let active = engine.native_active_session;
        let child = engine.fork_session(plan)?;
        assert_eq!(
            engine.native_active_session, active,
            "publishing does not switch physical owners"
        );
        assert_eq!(
            engine.native_sessions[&child].tokens.as_slice(),
            tokens.as_slice()
        );
        let expected = engine.generate_in_session(source, request(&tokens, 4))?;
        let expected_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let expected_hidden = engine
            .native_session
            .as_ref()
            .unwrap()
            .primary_conditioning()
            .map(<[f32]>::to_vec);
        hidden_verified |= expected_hidden.is_some();
        let actual = engine.generate_in_session(child, request(&tokens, 4))?;
        let actual_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .primary_conditioning(),
            expected_hidden.as_deref()
        );
        assert_eq!(
            actual_state.semantic_contents(),
            expected_state.semantic_contents()
        );
        assert_eq!(actual_state.host_contents(), expected_state.host_contents());
        assert_eq!(
            actual_state.cpu_kv_snapshot(),
            expected_state.cpu_kv_snapshot()
        );
        assert_eq!(
            actual.token_ids, expected.token_ids,
            "actual capsule continuation: {fixture}"
        );
        let source_history = engine.native_sessions[&source].tokens.clone();
        let child_history = engine.native_sessions[&child].tokens.clone();
        let a = engine.generate_in_session(source, request(&source_history, 2))?;
        let b = engine.generate_in_session(child, request(&child_history, 2))?;
        assert_eq!(
            a.token_ids, b.token_ids,
            "independent later continuation: {fixture}"
        );
    }
    assert!(
        hidden_verified,
        "the fixture set must exercise actual hidden state ownership"
    );
    Ok(())
}

#[test]
fn native_core_fork_dormant_capsule_and_empty_boundary() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.create_session()?;
    let empty = engine.prepare_session_fork(source, SessionPosition::new(0))?;
    let initial_child = engine.fork_session(empty)?;
    let a = engine.generate_in_session(source, request([0], 2))?;
    let b = engine.generate_in_session(initial_child, request([0], 2))?;
    assert_eq!(a.token_ids, b.token_ids);
    let tokens = engine.native_sessions[&source].tokens.clone();
    assert_ne!(engine.native_active_session, Some(source));
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    let child = engine.fork_session(plan)?;
    let a = engine.generate_in_session(source, request(&tokens, 3))?;
    let b = engine.generate_in_session(child, request(&tokens, 3))?;
    assert_eq!(a.token_ids, b.token_ids);
    Ok(())
}

#[test]
fn native_core_fork_stale_reset_close_and_semantic_version() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let position = SessionPosition::new(tokens.len());
    let plan = engine.prepare_session_fork(source, position)?;
    // A distinct committed executable boundary may have exactly equal history.
    // The independent semantic authority, never token equality, invalidates it.
    let next = engine.native_sessions[&source].commit_version.next()?;
    engine
        .native_sessions
        .get_mut(&source)
        .unwrap()
        .commit_version = next;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    let plan = engine.prepare_session_fork(source, position)?;
    engine.reset_session(source)?;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    let plan = engine.prepare_session_fork(source, SessionPosition::new(0))?;
    engine.close_session(source)?;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::SessionNotFound { .. })
    ));
    Ok(())
}

#[test]
fn native_core_fork_funding_denial_and_shared_owner_lifetime() -> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let mut engine = engine("tiny-native-scalar-gqa")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let position = SessionPosition::new(engine.native_sessions[&source].tokens.len());
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let count = engine.native_sessions.len();
    let memory = engine.governor.memory().clone();
    let pressure = super::super::super::native_session_snapshot::reserve(
        &memory,
        engine.governor.snapshot().host_ram.headroom,
    )?;
    let error = engine.prepare_session_fork(source, position).unwrap_err();
    assert!(error.to_string().contains("admit complete source capsule"));
    assert_eq!(engine.native_sessions.len(), count);
    drop(pressure);
    assert_eq!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents(),
        before.host_contents()
    );
    let used_before = MemoryAuthority::used(&memory, Tier::Host);
    let plan = engine.prepare_session_fork(source, position)?;
    let used_captured = MemoryAuthority::used(&memory, Tier::Host);
    assert!(used_captured > used_before);
    let child = engine.fork_session(plan)?;
    let child_plan = engine.prepare_session_fork(child, position)?;
    assert_eq!(
        MemoryAuthority::used(&memory, Tier::Host),
        used_captured,
        "dormant immutable boundary sharing keeps its original lease, without a duplicate charge"
    );
    let second_child = engine.fork_session(child_plan)?;
    engine.close_session(child)?;
    assert_eq!(
        MemoryAuthority::used(&memory, Tier::Host),
        used_captured,
        "the last capsule owner still funds the physical backing"
    );
    engine.close_session(second_child)?;
    assert_eq!(MemoryAuthority::used(&memory, Tier::Host), used_before);
    Ok(())
}

#[test]
fn native_core_fork_capacity_and_position_are_nonmutating() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-engine")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let len = engine.native_sessions[&source].tokens.len();
    assert!(matches!(
        engine.prepare_session_fork(source, SessionPosition::new(len + 1)),
        Err(SessionForkError::PositionOutOfBounds { .. })
    ));
    assert!(matches!(
        engine.prepare_session_fork(source, SessionPosition::new(len - 1)),
        Err(SessionForkError::PositionNotCommitted { .. })
    ));
    let plan = engine.prepare_session_fork(source, SessionPosition::new(len))?;
    engine.native_retention =
        crate::engine::NativeSessionRetention::Lru(engine.native_sessions.len());
    let count = engine.native_sessions.len();
    let active = engine.native_active_session;
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::SessionLimit { .. })
    ));
    assert_eq!(engine.native_sessions.len(), count);
    assert_eq!(engine.native_active_session, active);
    assert_eq!(engine.native_sessions[&source].tokens.len(), len);
    engine.native_retention = crate::engine::NativeSessionRetention::Lru(0);
    let plan = engine.prepare_session_fork(source, SessionPosition::new(len))?;
    engine.fork_session(plan)?;
    Ok(())
}

#[test]
fn native_core_fork_foreign_engine_and_provider_reject_before_publication() -> anyhow::Result<()> {
    let mut a = engine("tiny-native-engine")?;
    let mut b = engine("tiny-native-engine")?;
    let source = a.create_session()?;
    a.generate_in_session(source, request([0], 2))?;
    let position = SessionPosition::new(a.native_sessions[&source].tokens.len());
    let plan = a.prepare_session_fork(source, position)?;
    let before = b.native_sessions.len();
    assert!(b.fork_session(plan).is_err());
    assert_eq!(b.native_sessions.len(), before);
    let plan = a.prepare_session_fork(source, position)?;
    let count = a.native_sessions.len();
    std::mem::swap(&mut a.native_session, &mut b.native_session);
    let refused = a.prepare_session_fork(source, position).unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("different decoder/provider instance")
    );
    let error = a.fork_session(plan).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("different decoder/provider instance")
    );
    assert_eq!(a.native_sessions.len(), count);
    Ok(())
}

#[test]
fn native_core_fork_actual_no_emission_commit_invalidates_plan() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.default_native_session()?;
    let prefill = PrefillRequest {
        prompt: GeneratePrompt::TokenIds(vec![0]),
        max_context: None,
        cold_start: false,
    };
    engine.prefill(prefill.clone())?;
    let plan = engine.prepare_session_fork(source, SessionPosition::new(1))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let version = engine.native_sessions[&source].commit_version;
    engine.prefill(prefill)?;
    assert_eq!(
        engine.native_sessions[&source].tokens.as_slice(),
        tokens.as_slice()
    );
    assert_ne!(engine.native_sessions[&source].commit_version, version);
    // The same active owner and identical token history can still have
    // different semantic state. Do not reuse the earlier funded snapshot.
    let fresh = engine.prepare_session_fork(source, SessionPosition::new(1))?;
    let (PreparedSessionFork::Native(old), PreparedSessionFork::Native(new)) =
        (&plan.prepared, &fresh.prepared)
    else {
        panic!("expected two Native plans")
    };
    assert!(!std::ptr::eq(
        old.boundary.snapshot(),
        new.boundary.snapshot()
    ));
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    Ok(())
}

#[test]
fn native_core_fork_postcommit_delivery_failure_invalidates_plan() -> anyhow::Result<()> {
    let mut engine = engine("tiny-native-random-state")?;
    let source = engine.create_session()?;
    engine.generate_in_session(source, request([0], 2))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    let version = engine.native_sessions[&source].commit_version;
    let authority = crate::GenerationControl::new().into_streaming()?;
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            Some(source),
            request(&tokens, 2),
            crate::ToolCallPolicy::Disabled,
            authority,
            None,
            Some(&mut |_| anyhow::bail!("injected postcommit delivery failure")),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("injected postcommit delivery failure"));
    assert_ne!(engine.native_sessions[&source].commit_version, version);
    assert!(matches!(
        engine.fork_session(plan),
        Err(SessionForkError::StalePlan { .. })
    ));
    Ok(())
}

fn assert_actual_fork_continuation(engine: &mut Engine, prompt: &[TokenId]) -> anyhow::Result<()> {
    let source = engine.create_session()?;
    engine.generate_in_session(source, request(prompt, 2))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    assert!(
        plan.participants()
            .iter()
            .any(|p| p.kind == SessionForkParticipantKind::RecurrentOrConvolution)
    );
    let child = engine.fork_session(plan)?;
    let expected = engine.generate_in_session(source, request(&tokens, 3))?;
    let expected_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let actual = engine.generate_in_session(child, request(&tokens, 3))?;
    let actual_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual_state.host_contents(), expected_state.host_contents());
    assert_eq!(
        actual_state.cpu_kv_snapshot(),
        expected_state.cpu_kv_snapshot()
    );
    assert_eq!(
        actual_state.semantic_contents(),
        expected_state.semantic_contents()
    );
    Ok(())
}

#[test]
fn native_core_fork_recurrent_carries_are_independent() -> anyhow::Result<()> {
    let mut engine = crate::engine::tests::native_prefix_snapshot_test_engine()?;
    assert_actual_fork_continuation(&mut engine, &[1, 2, 3])
}

#[test]
fn native_core_fork_compressed_records_and_partial_carries_are_independent() -> anyhow::Result<()> {
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny-deepseek-v4-csa");
    let directory = tempfile::tempdir()?;
    for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
        std::fs::copy(source.join(name), directory.path().join(name))?;
    }
    let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
        source.join("inference_metadata.yaml"),
    )?)?;
    let count = metadata["package"]["tokenizer"]["vocab_size"]
        .as_u64()
        .context("compressed fixture vocabulary size")?;
    let vocabulary: serde_json::Map<String, serde_json::Value> = (0..count)
        .map(|id| (format!("t{id}"), serde_json::json!(id)))
        .collect();
    std::fs::write(
        directory.path().join("tokenizer.json"),
        serde_json::to_vec(
            &serde_json::json!({"version":"1.0", "truncation":null, "padding":null,
        "added_tokens":[], "normalizer":null, "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
        "model":{"type":"WordLevel", "vocab":vocabulary, "unk_token":"t0"}}),
        )?,
    )?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    assert_actual_fork_continuation(&mut engine, &[1, 2, 3, 4, 5, 6, 7])
}

mod ngram_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
}

#[test]
fn native_core_fork_starts_derived_ngram_cache_cold_without_changing_continuation()
-> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let cycle = ngram_fixture::build_cycle(
        directory.path(),
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )?;
    let mut engine = Engine::from_dir(
        directory.path(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            speculative_mode: SpeculativeMode::NgramMap(crate::NgramMapConfig::new(
                crate::NgramMapKind::Key,
                crate::NgramKeyWidth::new(1)?,
                crate::NgramDraftWidth::new(2)?,
                crate::NgramMapMinHits::new(1)?,
            )),
            ..EngineConfig::default()
        },
    )?;
    let source = engine.create_session()?;
    let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
    engine.generate_in_session(source, request(&prompt, 5))?;
    assert!(engine.native_sessions[&source].ngram_checkpoint.is_some());
    let tokens = engine.native_sessions[&source].tokens.clone();
    let plan = engine.prepare_session_fork(source, SessionPosition::new(tokens.len()))?;
    let child = engine.fork_session(plan)?;
    assert!(engine.native_sessions[&child].ngram_checkpoint.is_none());
    let expected = engine.generate_in_session(source, request(&tokens, 5))?;
    let actual = engine.generate_in_session(child, request(&tokens, 5))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    let expected_state = engine.native_sessions[&source]
        .retained_execution
        .as_ref()
        .unwrap()
        .snapshot();
    let actual_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(actual_state.host_contents(), expected_state.host_contents());
    assert_eq!(
        actual_state.cpu_kv_snapshot(),
        expected_state.cpu_kv_snapshot()
    );
    Ok(())
}

fn fork(engine: &mut Engine, source: SessionId) -> anyhow::Result<SessionId> {
    let plan = engine.prepare_session_fork(source, engine.session_position(source)?)?;
    Ok(engine.fork_session(plan)?)
}

fn extend(engine: &mut Engine, id: SessionId, count: usize) -> anyhow::Result<GenerateResult> {
    let history = engine.native_sessions[&id].tokens.clone();
    engine.generate_in_session(id, request(history, count))
}

#[test]
fn pinned_fork_native_shares_funding_scope_and_only_the_original_parent() -> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    for fixture in [
        "tiny-native-random-state",
        "tiny-native-scalar-gqa",
        "tiny-mtp-full",
    ] {
        let mut host = engine(fixture)?;
        let mut foreign = engine(fixture)?;
        let scope = crate::PrefixCacheScope::new([37; 32]);
        let parent = host.create_native_session_in_scope(scope)?;
        host.generate_in_session(parent, request([0], 2))?;
        let base = host.session_version(parent)?;
        let pin = host.checkpoint_session_at_version(&base)?;
        assert!(pin.fork(&mut foreign).is_err());
        let count = host.native_sessions.len();
        host.native_retention = crate::engine::NativeSessionRetention::Lru(count);
        assert!(matches!(
            pin.fork(&mut host)
                .unwrap_err()
                .downcast_ref::<SessionForkError>(),
            Some(SessionForkError::SessionLimit { .. })
        ));
        host.native_retention = crate::engine::NativeSessionRetention::Lru(0);
        assert_eq!(host.session_version(parent)?, base);
        let memory = host.governor.memory().clone();
        let charged = MemoryAuthority::used(&memory, Tier::Host);
        let child = pin.fork(&mut host)?;
        assert_eq!(MemoryAuthority::used(&memory, Tier::Host), charged);
        assert_eq!(host.native_active_session, Some(parent));
        assert_eq!(host.native_sessions[&child].prefix_scope, Some(scope));
        let oracle = extend(&mut host, child, 3)?.token_ids;
        let selected = host.session_version(child)?;
        let now = host.promote_session_at_version(&base, &selected)?;
        let historical = pin.fork(&mut host)?;
        let old_tip = host.session_version(historical)?;
        assert!(host.promote_session_at_version(&now, &old_tip).is_err());
        assert_eq!(host.session_version(parent)?, now);
        host.close_session(parent)?;
        host.close_session(child)?;
        let late = pin.fork(&mut host)?;
        assert_eq!(host.native_sessions[&late].prefix_scope, Some(scope));
        drop(pin);
        assert_eq!(extend(&mut host, late, 3)?.token_ids, oracle);
        assert_eq!(extend(&mut host, historical, 3)?.token_ids, oracle);
    }
    Ok(())
}

#[test]
fn versioned_pin_native_selects_a_closed_child_and_guards_rollback() -> anyhow::Result<()> {
    let mut host = engine("tiny-native-random-state")?;
    let root = host.create_session()?;
    host.generate_in_session(root, request([0], 2))?;
    let base = host.session_version(root)?;
    let original = host.checkpoint_session_at_version(&base)?;
    let child = fork(&mut host, root)?;
    let old = host.session_version(child)?;
    extend(&mut host, child, 2)?;
    assert!(
        host.checkpoint_session_at_version(&old)
            .unwrap_err()
            .is::<crate::SessionVersionConflict>()
    );
    let tip = host.session_version(child)?;
    let pin = host.checkpoint_session_at_version(&tip)?;
    assert_eq!(pin.version(), tip);
    assert!(original.restore_at_version(&mut host, &tip).is_err());
    let accepted = host.native_sessions[&child].tokens.clone();
    let next = extend(&mut host, child, 1)?.token_ids;
    host.close_session(child)?;
    let promoted = pin.promote_at_version(&mut host, &base)?;
    assert_eq!(host.session_version(root)?, promoted);
    assert_eq!(
        host.native_sessions[&root].tokens.as_slice(),
        accepted.as_slice()
    );
    assert_eq!(extend(&mut host, root, 1)?.token_ids, next);
    let now = host.session_version(root)?;
    assert!(
        original
            .restore_at_version(&mut host, &promoted)
            .unwrap_err()
            .is::<crate::SessionVersionConflict>()
    );
    let rolled = original.restore_at_version(&mut host, &now)?;
    assert_eq!(host.session_version(root)?, rolled);
    assert_ne!(rolled, base);
    assert!(pin.promote_at_version(&mut host, &rolled).is_err());
    host.reset_session(root)?;
    let reset = host.session_version(root)?;
    assert!(original.restore_at_version(&mut host, &reset).is_err());
    Ok(())
}

#[test]
fn session_path_native_selects_only_the_root_and_matches_fresh_execution() -> anyhow::Result<()> {
    for fixture in [
        "tiny-native-random-state",
        "tiny-native-scalar-gqa",
        "tiny-mtp-full",
    ] {
        for pinned in [false, true] {
            let mut host = engine(fixture)?;
            let mut reference = engine(fixture)?;
            let root = host.create_session()?;
            let oracle = reference.create_session()?;
            host.generate_in_session(root, request([0], 2))?;
            reference.generate_in_session(oracle, request([0], 2))?;
            let base = host.session_version(root)?;
            let first = fork(&mut host, root)?;
            extend(&mut host, first, 1)?;
            let second = fork(&mut host, first)?;
            extend(&mut host, second, 1)?;
            let via = [host.session_version(first)?, host.session_version(second)?];
            let leaf = fork(&mut host, second)?;
            extend(&mut host, leaf, 2)?;
            for count in [1, 1, 2] {
                extend(&mut reference, oracle, count)?;
            }
            let tip = host.session_version(leaf)?;
            assert!(host.promote_session_at_version(&base, &tip).is_err());
            assert!(
                host.promote_session_path_at_version(&base, &via[1..], &tip)
                    .is_err()
            );
            assert!(
                host.promote_session_path_at_version(
                    &base,
                    &[via[1].clone(), via[0].clone()],
                    &tip
                )
                .is_err()
            );
            assert_eq!(host.session_version(root)?, base);
            let next = if pinned {
                let pin = host.checkpoint_session_at_version(&tip)?;
                extend(&mut host, leaf, 1)?;
                host.close_session(leaf)?;
                pin.promote_path_at_version(&mut host, &base, &via)?
            } else {
                let result = host.promote_session_path_at_version(&base, &via, &tip)?;
                assert_eq!(host.native_active_session, Some(leaf));
                assert_eq!(host.session_version(leaf)?, tip);
                result
            };
            assert_ne!(base, next);
            assert_eq!(host.session_version(root)?, next);
            assert_eq!(host.session_version(first)?, via[0]);
            assert_eq!(host.session_version(second)?, via[1]);
            assert_eq!(
                host.native_sessions[&root].tokens.as_slice(),
                reference.native_sessions[&oracle].tokens.as_slice()
            );
            assert_eq!(
                extend(&mut host, root, 2)?.token_ids,
                extend(&mut reference, oracle, 2)?.token_ids
            );
            let actual = host.native_session.as_mut().unwrap().snapshot_past()?;
            let expected = reference.native_session.as_mut().unwrap().snapshot_past()?;
            assert_eq!(actual.semantic_contents(), expected.semantic_contents());
            assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
            assert_eq!(actual.host_contents(), expected.host_contents());
        }
    }
    Ok(())
}

#[test]
fn session_path_native_rolls_back_root_and_rejects_replaced_ancestors() -> anyhow::Result<()> {
    let mut host = engine("tiny-native-scalar-gqa")?;
    let root = host.create_session()?;
    host.generate_in_session(root, request([0], 2))?;
    let base = host.session_version(root)?;
    let child = fork(&mut host, root)?;
    let via = [host.session_version(child)?];
    let leaf = fork(&mut host, child)?;
    let tip = host.session_version(leaf)?;
    let pin = host.checkpoint_session_at_version(&tip)?;
    let before = host.native_session.as_mut().unwrap().snapshot_past()?;
    host.native_session
        .as_mut()
        .unwrap()
        .fail_past_restores_for_test(1);
    let err = pin
        .promote_path_at_version(&mut host, &base, &via)
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("after CPU KV writes"),
        "{err:#}"
    );
    assert_eq!(host.native_active_session, Some(root));
    assert_eq!(host.session_version(root)?, base);
    assert_eq!(host.session_version(child)?, via[0]);
    assert_eq!(host.session_version(leaf)?, tip);
    let after = host.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
    assert_eq!(before.host_contents(), after.host_contents());
    // Selecting the same history still advances the intermediate revision.
    let replaced = pin.promote_at_version(&mut host, &via[0])?;
    let stale = host
        .promote_session_path_at_version(&base, &via, &tip)
        .unwrap_err();
    assert_eq!(
        stale
            .downcast_ref::<SessionVersionConflict>()
            .unwrap()
            .session,
        child
    );
    assert!(
        pin.promote_path_at_version(&mut host, &base, &[replaced])
            .is_err()
    );
    assert_eq!(host.session_version(root)?, base);
    Ok(())
}

#[test]
fn native_promotion_selects_nested_pin_without_replaying_or_stealing_the_live_lane()
-> anyhow::Result<()> {
    for fixture in [
        "tiny-native-random-state",
        "tiny-native-scalar-gqa",
        "tiny-mtp-full",
    ] {
        let mut host = engine(fixture)?;
        let mut reference = engine(fixture)?;
        let root = host.create_native_session_in_scope(crate::PrefixCacheScope::new([7; 32]))?;
        let oracle = reference.create_session()?;
        host.generate_in_session(root, request([0], 2))?;
        reference.generate_in_session(oracle, request([0], 2))?;
        let base = host.native_session_version(root)?;
        let child = fork(&mut host, root)?;
        extend(&mut host, child, 2)?;
        extend(&mut reference, oracle, 2)?;
        let mid = host.native_session_version(child)?;
        let leaf = fork(&mut host, child)?;
        extend(&mut host, leaf, 2)?;
        extend(&mut reference, oracle, 2)?;
        let accepted = host.checkpoint_native_session(leaf)?;
        assert!(accepted.materialized_token_count() < accepted.position().get());
        extend(&mut host, leaf, 1)?;
        let rejected = host.native_session_version(leaf)?;
        let lane = host.native_session.as_mut().unwrap().snapshot_past()?;
        assert!(
            host.promote_native_session_checkpoint(base, &accepted)
                .is_err()
        );
        let promoted = host.promote_native_session_checkpoint(mid, &accepted)?;
        let selected = host.checkpoint_native_session(child)?;
        assert_eq!(selected.version(), promoted);
        assert_eq!(selected.position(), accepted.position());
        host.close_session(child)?;
        let new_base = host.promote_native_session_checkpoint(base, &selected)?;
        assert_ne!(base, new_base);
        assert_eq!(host.native_session_version(root)?, new_base);
        assert_eq!(host.native_active_session, Some(leaf));
        assert_eq!(host.native_session_version(leaf)?, rejected);
        let current = host.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(lane.semantic_contents(), current.semantic_contents());
        assert_eq!(lane.cpu_kv_snapshot(), current.cpu_kv_snapshot());
        assert_eq!(lane.host_contents(), current.host_contents());
        assert_eq!(
            host.native_sessions[&root].tokens.as_slice(),
            reference.native_sessions[&oracle].tokens.as_slice()
        );
        let actual = extend(&mut host, root, 2)?;
        let expected = extend(&mut reference, oracle, 2)?;
        assert_eq!(actual.token_ids, expected.token_ids, "{fixture}");
        let actual = host.native_session.as_mut().unwrap().snapshot_past()?;
        let expected = reference.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(actual.semantic_contents(), expected.semantic_contents());
        assert_eq!(actual.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
        assert_eq!(actual.host_contents(), expected.host_contents());
    }
    Ok(())
}

#[test]
fn native_promotion_rejects_stale_and_foreign_cuts_before_installing_the_winner()
-> anyhow::Result<()> {
    let mut host = engine("tiny-native-random-state")?;
    let parent = host.create_session()?;
    host.generate_in_session(parent, request([0], 2))?;
    let original = host.checkpoint_native_session(parent)?;
    let first = fork(&mut host, parent)?;
    extend(&mut host, first, 2)?;
    let stale = host.checkpoint_native_session(first)?;
    host.restore_native_session_checkpoint(&original)?;
    let current = host.native_session_version(parent)?;
    let sibling = fork(&mut host, parent)?;
    let losing = host.checkpoint_native_session(sibling)?;
    let mut foreign = engine("tiny-native-random-state")?;
    let foreign_parent = foreign.create_session()?;
    foreign.generate_in_session(foreign_parent, request([0], 2))?;
    let foreign_child = fork(&mut foreign, foreign_parent)?;
    let unrelated = foreign.checkpoint_native_session(foreign_child)?;
    let before = host.native_access_counter;
    let err = host
        .promote_native_session_checkpoint(original.version(), &stale)
        .unwrap_err();
    assert!(err.is::<SessionVersionConflict>());
    for bad in [&stale, &unrelated, &original] {
        assert!(
            host.promote_native_session_checkpoint(current, bad)
                .is_err()
        );
    }
    assert_eq!(host.native_access_counter, before);
    assert_eq!(host.native_session_version(first)?, stale.version());
    assert_eq!(host.native_session_version(parent)?, current);
    assert_eq!(host.native_active_session, Some(parent));
    // The live parent may select a preserved empty suffix. Even this
    // equal-history adoption invalidates the sibling's old parent stamp.
    let active = host.promote_native_session_checkpoint(current, &losing)?;
    assert_eq!(host.native_active_session, Some(parent));
    assert_ne!(active, current);
    assert!(
        host.promote_native_session_checkpoint(active, &losing)
            .is_err()
    );
    host.close_session(sibling)?;
    let other = fork(&mut host, parent)?;
    let sibling = fork(&mut host, parent)?;
    let losing = host.checkpoint_native_session(sibling)?;
    let current = active;
    extend(&mut host, other, 2)?;
    let selected = host.checkpoint_native_session(other)?;
    let winner = host.promote_native_session_checkpoint(current, &selected)?;
    assert!(
        host.promote_native_session_checkpoint(current, &losing)
            .is_err()
    );
    assert!(
        host.promote_native_session_checkpoint(winner, &losing)
            .is_err()
    );
    assert_eq!(host.native_session_version(parent)?, winner);
    assert_eq!(host.native_session_version(sibling)?, losing.version());
    Ok(())
}

#[test]
fn native_promotion_revokes_replaced_history_only_after_commit() -> anyhow::Result<()> {
    let mut host = engine("tiny-native-engine")?;
    let parent = host.create_session()?;
    host.generate_in_session(parent, request([0], 2))?;
    let base = host.native_session_version(parent)?;
    let child = fork(&mut host, parent)?;
    let pin = host.checkpoint_native_session(child)?;
    let mut replacement = pin.tokens.to_vec();
    *replacement.last_mut().unwrap() ^= 1;
    let control = crate::GenerationControl::new();
    let stop = control.clone();
    let control = control.with_checkpoint(move |point| {
        if point == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    assert!(
        host.generate_native_at_version(pin.version(), request(&replacement, 1), Some(control))
            .unwrap_err()
            .is::<crate::GenerationCancelled>()
    );
    assert!(host.checkpoint_native_session(child)?.fork_point.is_some());
    host.generate_committed_stream_with_tool_policy_callbacks(
        Some(child),
        request(replacement, 1),
        crate::ToolCallPolicy::Disabled,
        crate::GenerationControl::new().into_streaming()?,
        None,
        None,
    )?;
    let replaced = host.checkpoint_native_session(child)?;
    assert!(replaced.fork_point.is_none());
    assert!(
        host.promote_native_session_checkpoint(base, &replaced)
            .is_err()
    );
    host.restore_native_session_checkpoint(&pin)?;
    let copy = host.capture_native_session(child)?;
    host.restore_native_session(child, copy)?;
    let imported = host.checkpoint_native_session(child)?;
    assert!(imported.fork_point.is_none());
    assert!(
        host.promote_native_session_checkpoint(base, &imported)
            .is_err()
    );
    host.restore_native_session_checkpoint(&pin)?;
    host.rewind_session_by(child, crate::RewindTokenCount::new(1))?;
    assert!(host.checkpoint_native_session(child)?.fork_point.is_none());
    host.restore_native_session_checkpoint(&pin)?;
    let mut cold = request(&pin.tokens, 1);
    cold.options.cold_start = true;
    host.generate_in_session(child, cold)?;
    assert!(host.checkpoint_native_session(child)?.fork_point.is_none());
    host.restore_native_session_checkpoint(&pin)?;
    host.reset_session(child)?;
    assert!(host.checkpoint_native_session(child)?.fork_point.is_none());
    assert_eq!(host.native_session_version(parent)?, base);
    Ok(())
}

#[test]
fn native_promotion_checks_live_versions_before_capture_and_shares_a_dormant_cut()
-> anyhow::Result<()> {
    use super::super::super::native_session_snapshot::reserve;
    let mut host = engine("tiny-native-scalar-gqa")?;
    let parent = host.create_session()?;
    let peer = host.create_session()?;
    host.generate_in_session(parent, request([0], 2))?;
    let base = host.native_session_version(parent)?;
    let child = fork(&mut host, parent)?;
    let stale = host.native_session_version(child)?;
    extend(&mut host, child, 2)?;
    let winner = host.native_session_version(child)?;
    let before = host.native_access_counter;
    let pressure = reserve(
        host.governor.memory(),
        host.governor.snapshot().host_ram.headroom,
    )?;
    let error = host
        .promote_native_session_at_version(base, stale)
        .unwrap_err();
    assert_eq!(
        error
            .downcast_ref::<SessionVersionConflict>()
            .unwrap()
            .session,
        child
    );
    let denied = host
        .promote_native_session_at_version(base, winner)
        .unwrap_err();
    assert!(
        format!("{denied:#}").contains("admit complete source capsule"),
        "{denied:#}"
    );
    assert_eq!(host.native_session_version(parent)?, base);
    assert_eq!(host.native_session_version(child)?, winner);
    assert_eq!(host.native_access_counter, before);
    drop(pressure);

    // Move execution to a third session. The selected dormant cut is
    // already funded and its publication must leave the live peer alone.
    host.generate_in_session(peer, request([1], 1))?;
    let active = host.native_session_version(peer)?;
    let pressure = reserve(
        host.governor.memory(),
        host.governor.snapshot().host_ram.headroom,
    )?;
    let promoted = host.promote_native_session_at_version(base, winner)?;
    assert_eq!(host.native_active_session, Some(peer));
    assert_eq!(host.native_session_version(peer)?, active);
    assert_eq!(host.native_session_version(child)?, winner);
    assert_eq!(host.native_session_version(parent)?, promoted);
    assert_ne!(promoted, base);
    let stale_parent = host
        .promote_native_session_at_version(base, winner)
        .unwrap_err();
    assert_eq!(
        stale_parent
            .downcast_ref::<SessionVersionConflict>()
            .unwrap()
            .session,
        parent
    );
    assert!(
        host.promote_native_session_at_version(promoted, winner)
            .is_err()
    );
    drop(pressure);
    let expected = extend(&mut host, child, 2)?;
    let actual = extend(&mut host, parent, 2)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    Ok(())
}

#[test]
fn native_restore_reuses_both_pinned_owners_only_after_commit() -> anyhow::Result<()> {
    use super::super::super::native_session_snapshot::{NativeCheckpointBoundary, reserve};
    fn same_snapshot(
        a: &crate::NativeSessionCheckpoint,
        b: &crate::NativeSessionCheckpoint,
    ) -> bool {
        let (NativeCheckpointBoundary::Host(a), NativeCheckpointBoundary::Host(b)) =
            (&a.boundary, &b.boundary)
        else {
            panic!("expected Host checkpoints")
        };
        std::ptr::eq(a.snapshot(), b.snapshot())
    }
    for fixture in [
        "tiny-native-scalar-gqa",
        "tiny-native-random-state",
        "tiny-mtp-full",
    ] {
        let mut host = engine(fixture)?;
        let a = host.create_session()?;
        let b = host.create_session()?;
        host.generate_in_session(a, request([0], 2))?;
        let error = host
            .checkpoint_workflow_session(&a.to_string())
            .err()
            .context("workflow-only capture must refuse a Native core")?;
        assert!(
            error.to_string().contains("checkpoint_native_session"),
            "{error:#}"
        );
        let saved = host.checkpoint_native_session(a)?;
        extend(&mut host, a, 2)?;
        host.generate_in_session(b, request([1], 2))?;
        let live = host.checkpoint_native_session(b)?;
        host.restore_native_session_checkpoint(&saved)?;
        let pressure = reserve(
            host.governor.memory(),
            host.governor.snapshot().host_ram.headroom,
        )?;
        let parked = host.checkpoint_native_session(b)?;
        assert_eq!(parked.version(), live.version());
        assert!(
            same_snapshot(&parked, &live),
            "{fixture} duplicated the outgoing owner's pin"
        );
        let restored = host.checkpoint_native_session(a)?;
        assert_ne!(restored.version(), saved.version());
        assert!(
            same_snapshot(&restored, &saved),
            "{fixture} duplicated the installed pin"
        );
        drop(pressure);
        let mut reference = engine(fixture)?;
        let original = reference.create_session()?;
        reference.generate_in_session(original, request([0], 2))?;
        assert_eq!(
            extend(&mut host, a, 2)?.token_ids,
            extend(&mut reference, original, 2)?.token_ids,
            "{fixture}"
        );
        let second = reference.create_session()?;
        reference.generate_in_session(second, request([1], 2))?;
        assert_eq!(
            extend(&mut host, b, 2)?.token_ids,
            extend(&mut reference, second, 2)?.token_ids,
            "{fixture}"
        );
    }
    Ok(())
}

#[test]
fn native_promotion_rolls_back_live_install_and_can_retry() -> anyhow::Result<()> {
    let mut host = engine("tiny-native-scalar-gqa")?;
    let parent = host.create_session()?;
    host.generate_in_session(parent, request([0], 2))?;
    let base = host.native_session_version(parent)?;
    let child = fork(&mut host, parent)?;
    let selected = host.checkpoint_native_session(child)?;
    let before = host.native_session.as_mut().unwrap().snapshot_past()?;
    let access = host.native_access_counter;
    host.native_session
        .as_mut()
        .unwrap()
        .fail_past_restores_for_test(1);
    let err = host
        .promote_native_session_checkpoint(base, &selected)
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("after CPU KV writes"),
        "{err:#}"
    );
    assert_eq!(host.native_session_version(parent)?, base);
    assert_eq!(host.native_session_version(child)?, selected.version());
    assert_eq!(host.native_access_counter, access);
    assert_eq!(host.native_active_session, Some(parent));
    let restored = host.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(before.cpu_kv_snapshot(), restored.cpu_kv_snapshot());
    assert_eq!(before.host_contents(), restored.host_contents());
    let promoted = host.promote_native_session_checkpoint(base, &selected)?;
    assert_ne!(promoted, base);
    let _pressure = super::super::super::native_session_snapshot::reserve(
        host.governor.memory(),
        host.governor.snapshot().host_ram.headroom,
    )?;
    let published = host.checkpoint_native_session(parent)?;
    assert_eq!(published.version(), promoted);
    assert!(published.fork_point.is_none());
    assert!(selected.fork_point.is_some());
    Ok(())
}
