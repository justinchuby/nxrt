use super::*;

/// #2251. A pipeline name can have real state without a matching Engine
/// handle. Exercise the public route, including scheduler ID selection.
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

        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![1]));
        request.options.max_new_tokens = 1;
        let error = engine
            .generate_with_pipeline_request(
                PipelineGenerateRequest::new(request).with_session_id(session_id.to_string()),
            )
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
    let governor = EngineResources::new(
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
        tiered_prefix_identity: Default::default(),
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
