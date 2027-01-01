use super::*;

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

/// Two engine sessions differ only in whether they carry a declared prefix.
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

#[test]
fn raw_workflow_admission_uses_the_exact_session_name() -> anyhow::Result<()> {
    let mut engine = interpreted_conversation_engine_with_byte_budget(30)?;
    let owner = engine.create_session()?;
    engine
        .workflow
        .seed_session_conversation(&owner.to_string(), &[1, 2, 3])?;
    engine
        .workflow
        .seed_session_conversation("slides", &[4, 5, 6])?;
    for (key, over_budget) in [
        ("slides".to_string(), true),
        (format!("0{owner}"), false),
        (format!("+{owner}"), false),
        (owner.to_string(), true),
    ] {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 1;
        let result = engine.generate_with_pipeline_request(
            PipelineGenerateRequest::new(request).with_session_id(&key),
        );
        // The incomplete fixture can fail after scheduler admission.
        let reason = result.err().map(|err| err.to_string()).unwrap_or_default();
        assert_eq!(
            reason.contains("scheduler admission failed: KV byte budget"),
            over_budget,
            "session {key:?} got {reason}"
        );
    }
    Ok(())
}
