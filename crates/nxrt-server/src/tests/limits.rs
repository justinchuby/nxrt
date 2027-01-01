use super::*;

/// A prompt-continuation package *is* charged for the conversation, because it
/// really is prefilled again.
///
/// The same two-turn shape as the decode-core case, and the opposite answer:
/// here the second turn's prompt is its own request *plus* everything the first
/// turn left behind, because that is what the runtime puts in front of it.
#[tokio::test]
async fn a_prompt_continuation_turn_is_charged_for_what_is_prepended() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);
    let session = "sess-prepended";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let first_prompt = first["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");
    let conversation = session_tokens(&first);

    let (status, second) = chat_turn(router, Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{second}");
    let second_prompt = second["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt tokens");

    assert_eq!(
        second_prompt,
        first_prompt + conversation,
        "a prepended conversation is part of what the turn is prefilled with"
    );
    assert_eq!(
        session_tokens(&second),
        second_prompt
            + second["usage"]["completion_tokens"]
                .as_u64()
                .expect("generated"),
        "and the conversation it leaves is what it was prefilled with plus what it generated"
    );
}

/// A capability refusal is not a server error, and its body says so.
///
/// `error.type` is what a client branches on. Reporting a package that will
/// never serve a request under the same `server_error` as a crash told callers
/// to retry something that cannot succeed.
#[tokio::test]
async fn a_capability_refusal_body_names_the_disagreement_not_a_fault() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_package_without_conversation(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");

    let created = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::CONFLICT);
    let body: Value =
        serde_json::from_slice(&to_bytes(created.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(
        body["error"]["type"].as_str(),
        Some("conflict_error"),
        "a capability refusal is a conflict, not a server fault: {body}"
    );
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("scope: session"),
        "and it names what the package has to declare: {body}"
    );
}

/// A conversation past the bound its package declares is refused 4xx, typed.
///
/// The status is read off the engine's own error variant, so it cannot drift
/// with the wording of a message — which is how it used to be decided.
#[tokio::test]
async fn a_conversation_past_its_bound_is_a_typed_client_error() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    // Narrow only the conversation's own bound, so the caches keep theirs.
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["inputs"]["package.conversation_limit"] = json!({
        "contract": {"dtype": "int64", "shape": [1]},
        "role": {"kind": "opaque"},
        "source": {"kind": "literal"},
        "required": false,
        "default": 6
    });
    document["pipeline"]["workflow"]["state"]["conversation"]["recurrence"]["max"] =
        Value::String("package.conversation_limit".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");

    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);
    let session = "sess-over-bound";

    // The first turn fits; the second cannot.
    let (status, first) = chat_turn(router.clone(), Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, second) = chat_turn(router, Some(session), "hello").await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a conversation past its declared bound is the caller's to shorten: {second}"
    );
    assert_eq!(
        second["error"]["type"].as_str(),
        Some("invalid_request_error"),
        "{second}"
    );
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("declares a bound of 6"),
        "the refusal names the bound: {second}"
    );
}

/// A turn that fails gives the lease back.
///
/// The refusal a failed turn deserves is the one it failed for. If the guard
/// leaked on the error path, the *next* turn on that session would be answered
/// 409 forever, and the conversation would be unusable without a delete.
#[tokio::test]
async fn a_failed_turn_releases_its_lease() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    // Narrow the conversation's own bound so the second turn cannot fit.
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["inputs"]["package.conversation_limit"] = json!({
        "contract": {"dtype": "int64", "shape": [1]},
        "role": {"kind": "opaque"},
        "source": {"kind": "literal"},
        "required": false,
        "default": 6
    });
    document["pipeline"]["workflow"]["state"]["conversation"]["recurrence"]["max"] =
        Value::String("package.conversation_limit".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");

    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-failing";

    let (status, first) = chat_turn(router.clone(), Some(session), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(leases_held(&state), 0, "a finished turn holds nothing");

    for attempt in 0..3 {
        let (status, body) = chat_turn(router.clone(), Some(session), "hello").await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "attempt {attempt} must fail for the bound it broke, not for a leaked lease: {body}"
        );
        assert_eq!(
            body["error"]["type"].as_str(),
            Some("invalid_request_error"),
            "{body}"
        );
        assert_eq!(
            leases_held(&state),
            0,
            "attempt {attempt} left a lease behind"
        );
    }
}

/// A client that walks away does not lock its own conversation out.
///
/// Dropping the request future is the cancellation path: the guard is not held
/// by that future, it rides in the command, so the worker that is part-way
/// through the turn still releases it exactly once when the turn ends. A guard
/// held by the route future instead would either leak here or — worse — be
/// released while the engine was still writing the conversation.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancelled_client_does_not_leak_its_session_lease() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());
    let session = "sess-cancelled";

    // Establish the conversation so the abandoned turn is a continuation.
    let (status, first) = chat_turn(router.clone(), Some(session), "hello world").await;
    assert_eq!(status, StatusCode::OK, "{first}");

    // The abort has to land while the lease is held, which is the window the
    // guard exists to survive. Hitting that window from outside is racy — a turn
    // this small can finish before `abort` is delivered — so wait for the lease
    // to appear before aborting and retry when the turn wins anyway. Retrying is
    // what makes the test deterministic without making it a timing assertion:
    // the invariant below is checked on every attempt, and the loop only exists
    // to guarantee at least one attempt was a real mid-turn cancellation.
    let mut cancelled_mid_turn = false;
    let mut admitted = None;
    for attempt in 0..32 {
        let abandoned = tokio::spawn({
            let router = router.clone();
            async move { chat_turn(router, Some(session), "hello world").await }
        });

        for _ in 0..1_000 {
            if leases_held(&state) == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
        abandoned.abort();

        match abandoned.await {
            Err(joined) if joined.is_cancelled() => cancelled_mid_turn = true,
            Err(joined) => std::panic::resume_unwind(joined.into_panic()),
            // The turn beat the abort. Not the case under test, but the lease
            // still has to have come back, so fall through and check it.
            Ok((status, body)) => {
                assert_eq!(status, StatusCode::OK, "attempt {attempt}: {body}");
            }
        }

        // The turn that was abandoned may still be running on the worker. What
        // must be true is that it ends, and that ending gives the lease back —
        // so the next turn is admitted rather than refused forever.
        let mut next = None;
        for _ in 0..200 {
            let (status, body) = chat_turn(router.clone(), Some(session), "hello world").await;
            match status {
                StatusCode::OK => {
                    next = Some(body);
                    break;
                }
                StatusCode::CONFLICT => tokio::time::sleep(Duration::from_millis(25)).await,
                other => panic!("attempt {attempt}: unexpected {other}: {body}"),
            }
        }
        let next = next.unwrap_or_else(|| {
            panic!("attempt {attempt}: the abandoned turn never released its lease")
        });
        assert_eq!(
            leases_held(&state),
            0,
            "attempt {attempt} left a lease behind",
        );
        admitted = Some(next);

        if cancelled_mid_turn {
            break;
        }
    }

    assert!(
        cancelled_mid_turn,
        "no attempt managed to abort a turn while its lease was held",
    );
    let admitted = admitted.expect("at least one attempt ran");
    assert!(session_tokens(&admitted) > 0, "{admitted}");
    assert_eq!(leases_held(&state), 0, "nothing is left leased");
    assert!(
        state.sessions.get(session).expect("registry").is_some(),
        "and the conversation is still registered"
    );
}

/// A busy exclusive session is a 409 a client can retry; an over-bound
/// conversation is a 400 it cannot.
///
/// Both are the same engine type and the same driver failure kind, so the status
/// has to come from the variant. Pinning them together is what stops a later
/// edit collapsing them onto one code.
#[test]
fn capability_refusals_map_to_the_status_their_variant_means() {
    use nxrt_engine::PackageExecutionError;

    let dynamic = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::RuntimeSamplingUnavailable {
            field: "dynatemp_range".into(),
            reason: nxrt_engine::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
        },
    ));
    let response = crate::routes::generation_failure(dynamic);
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert!(response.message.contains("dynatemp_range"));

    let replacement = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::NativePromptReplacementUnavailable,
    ));
    let response = crate::routes::generation_failure(replacement);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert!(response.message.contains("refused before mutation"));

    let no_state = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::NoSessionState,
    ));
    let response = crate::routes::generation_failure(no_state);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");

    let dflash = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::DFlashExecutionUnavailable {
            version: "1".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(dflash);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");
    assert!(response.message.contains("onnx-genai.masked-block@1"));

    let candidate_tree = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::CandidateTreeExecutionUnavailable {
            version: "2".to_string(),
            reason: "unsupported verifier ABI".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(candidate_tree);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");
    assert!(response.message.contains("onnx-genai.speculative@2"));

    let dflash_raw = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::DFlashRawWorkflowApi {
            operation: "run_pipeline".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(dflash_raw);
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert_eq!(response.kind, "invalid_request_error");
    assert!(response.message.contains("run_pipeline"));

    let busy = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::ExclusiveLeaseConflict {
            session: "shared".to_string(),
        },
    ));
    let response = crate::routes::generation_failure(busy);
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(response.kind, "conflict_error");
    // The structured field, not the sentence: nothing may depend on wording.
    assert!(response.message.contains("shared"));

    let over_bound = crate::driver::DriverFailure::from_engine_error(&anyhow::Error::from(
        PackageExecutionError::ConversationOverBound {
            cell: "conversation".to_string(),
            requested: 12,
            bound: 6,
        },
    ));
    let response = crate::routes::generation_failure(over_bound);
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert_eq!(response.kind, "invalid_request_error");
    assert_eq!(
        response.message,
        PackageExecutionError::ConversationOverBound {
            cell: "conversation".to_string(),
            requested: 12,
            bound: 6,
        }
        .to_string()
    );

    // An ordinary failure is still a server error, so the new kind cannot
    // swallow a real fault.
    let internal =
        crate::driver::DriverFailure::from_engine_error(&anyhow::anyhow!("forward pass failed"));
    let response = crate::routes::generation_failure(internal);
    assert_eq!(response.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(response.kind, "server_error");
}

/// All three session refusals, on both paths that can raise them, asserted on
/// status *and* on the body a client branches on.
///
/// One test, because the three are only meaningful against each other: a client
/// has to tell "this package will never do that" (409, and it is `NoSessionState`
/// on `/v1/sessions` or on an `X-Session-Id` request) from "shorten this turn"
/// (400) from "try again in a moment" (409). Statuses come from the typed
/// variant, never from a message.
#[tokio::test]
async fn every_session_refusal_reports_a_status_and_a_type_a_client_can_branch_on() {
    // 1. NoSessionState — the package declares no conversation at all.
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_package_without_conversation(&scratch);
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state);

    for (path, response) in [
        (
            "/v1/sessions",
            router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/sessions")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        ),
        (
            "x-session-id chat",
            router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .header("x-session-id", "sess-no-state")
                        .body(Body::from(
                            json!({
                                "model": "workflow-multi-turn",
                                "messages": [{"role": "user", "content": "hello world"}],
                                "max_tokens": 2
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap(),
        ),
        (
            "x-session-id completions",
            router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .header("x-session-id", "sess-no-state")
                        .body(Body::from(
                            json!({
                                "model": "workflow-multi-turn",
                                "prompt": "hello world",
                                "max_tokens": 2
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap(),
        ),
    ] {
        assert_eq!(response.status(), StatusCode::CONFLICT, "{path}");
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(
            body["error"]["type"].as_str(),
            Some("conflict_error"),
            "{path}: {body}"
        );
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("scope: session"),
            "{path}: {body}"
        );
    }

    // 2. ConversationOverBound — a turn the package's own bound refuses.
    let scratch = tempfile::tempdir().expect("scratch directory");
    let package = workflow_session_package(&scratch);
    let metadata = package.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["inputs"]["package.conversation_limit"] = json!({
        "contract": {"dtype": "int64", "shape": [1]},
        "role": {"kind": "opaque"},
        "source": {"kind": "literal"},
        "required": false,
        "default": 6
    });
    document["pipeline"]["workflow"]["state"]["conversation"]["recurrence"]["max"] =
        Value::String("package.conversation_limit".into());
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");
    let state = AppState::load_with_config(
        &package,
        Some("workflow-multi-turn".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load interpreted package");
    let router = app(state.clone());

    let (status, first) = chat_turn(router.clone(), Some("sess-bound"), "hello").await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, second) = chat_turn(router.clone(), Some("sess-bound"), "hello").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{second}");
    assert_eq!(
        second["error"]["type"].as_str(),
        Some("invalid_request_error"),
        "{second}"
    );
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("declares a bound of 6"),
        "{second}"
    );

    // 3. ExclusiveLeaseConflict — a real turn on a session that already has
    //    one, answered over HTTP rather than constructed by hand. This is the
    //    variant that used to be unreachable, and the same session is used on
    //    purpose: an over-bound conversation answers 400 when it is idle and
    //    409 when it is busy, because the lease is decided in the routing layer
    //    before the turn is ever evaluated against the package.
    let busy = state
        .sessions
        .acquire(binding_of(&state, "sess-bound"), "sess-bound")
        .expect("an idle session is leasable");
    let (status, conflict) = chat_turn(router, Some("sess-bound"), "hello").await;
    assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
    assert_eq!(
        conflict["error"]["type"].as_str(),
        Some("conflict_error"),
        "{conflict}"
    );
    assert!(
        conflict["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("sess-bound"),
        "{conflict}"
    );
    drop(busy);
}
