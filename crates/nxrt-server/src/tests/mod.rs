mod managed_package;
mod context_limit_errors {
    include!("../tests_context_limit_errors.rs");
}

mod systemone_sets {
    include!("../tests_systemone_sets.rs");
}

mod speech_sampling {
    include!("../tests_speech_sampling.rs");
}

mod speech_multipart {
    include!("../tests_speech_multipart.rs");
}

use crate::{
    AppState, ParallelWorkerCount, ServerConfig,
    api::{
        ChatCompletionRequest, CompletionRequest, EmbeddingEncodingFormat, EmbeddingInput,
        EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, EmbeddingVector,
    },
    app,
    driver::{DriverCommand, EngineDriver},
    models_config::ModelSpec,
    request_builder::build_generate_request,
    routes::{CompletionGeneration, collect_generation_result, prepare_completion},
    sse::StopBoundaryBuffer,
    sse::{content_chunk, done_chunk, tool_call_delta_chunks},
    types::{ChatMessageToolCall, ChatMessageToolCallFunction},
};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use nxrt_engine::EngineDecodeBackend;
use nxrt_engine::{Engine, EngineConfig};
use serde_json::{Value, json};
use std::{collections::BTreeMap, io::Cursor, path::PathBuf, sync::Arc, time::Duration};
use tokio::time::timeout;
use tower::ServiceExt;

fn tiny_state() -> AppState {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load fixture")
}

/// A real tokenizer registration, rather than nonexistent FIM role spellings.
fn tiny_fim_state() -> (tempfile::TempDir, AppState) {
    let scratch = tempfile::tempdir().unwrap();
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    copy_tree(&source, scratch.path());
    let path = scratch.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (id, role) in [(29, "<PRE>"), (30, "<MID>"), (31, "<SUF>")] {
        tokenizer["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove(&format!("tok{id}"));
        tokenizer["model"]["vocab"][role] = json!(id);
        tokenizer["added_tokens"].as_array_mut().unwrap().push(json!({"id":id,"content":role,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}));
    }
    std::fs::write(path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let config = nxrt_engine::FimConfig {
        prefix_token: "<PRE>".into(),
        middle_token: "<MID>".into(),
        suffix_token: "<SUF>".into(),
        extra_context_template: None,
        additional_stop_tokens: Vec::new(),
        format: nxrt_engine::InfillOrder::Psm,
    };
    let tokenizer =
        nxrt_model_io::Tokenizer::from_file(scratch.path().join("tokenizer.json")).unwrap();
    assert_eq!(
        tokenizer
            .encode_with_options(
                &config.format_prompt("hello", "world"),
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true
                }
            )
            .unwrap(),
        vec![29, 4, 31, 5, 30]
    );
    let state = AppState::load_with_config(
        scratch.path(),
        Some("tiny-llm".into()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load registered FIM fixture")
    .with_default_fim_config(Some(config));
    (scratch, state)
}

async fn assert_fim_ok(response: axum::response::Response) -> axum::response::Response {
    if response.status() != StatusCode::OK {
        let status = response.status();
        let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        panic!(
            "FIM request returned {status}: {}",
            String::from_utf8_lossy(&body)
        );
    }
    response
}

mod gbnf_wire {
    use super::*;

    #[test]
    fn gbnf_public_request_builders_reject_conflicting_controls() {
        let tokenizer = nxrt_model_io::Tokenizer::from_file(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap();
        for fields in [
            json!({"tool_choice":"required"}),
            json!({"response_format":{"type":"json_object"}}),
            json!({"ignore_eos":true}),
        ] {
            let mut body = json!({"messages":[{"role":"user","content":"hello"}], "grammar":"root ::= \"hello\""});
            body.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let error = build_generate_request(&request, &tokenizer).unwrap_err();
            assert!(format!("{error:#}").contains("grammar"), "{error:#}");
        }
        let options = nxrt_engine::GenerateOptions {
            constraint: Some(nxrt_engine::GenerateConstraint::Gbnf {
                activation: None,
                grammar: "root ::= \"hello\"".into(),
            }),
            ..Default::default()
        };
        let error = options.validate_processors(&tokenizer).unwrap_err();
        assert!(format!("{error:#}").contains("decoder"), "{error:#}");
    }

    #[test]
    fn lazy_wire_trigger_tags_are_typed_and_require_valid_fields() {
        for (wire, expected) in [
            (
                json!({"type":0,"value":"hello","token":4}),
                nxrt_engine::GrammarTrigger::Token(4),
            ),
            (
                json!({"type":1,"value":"hello"}),
                nxrt_engine::GrammarTrigger::Word("hello".into()),
            ),
            (
                json!({"type":2,"value":"(hello)"}),
                nxrt_engine::GrammarTrigger::Pattern("(hello)".into()),
            ),
            (
                json!({"type":3,"value":"hello"}),
                nxrt_engine::GrammarTrigger::PatternFull("hello".into()),
            ),
        ] {
            let request: ChatCompletionRequest = serde_json::from_value(
                json!({"messages":[],"grammar_lazy":true,"grammar_triggers":[wire]}),
            )
            .unwrap();
            assert_eq!(
                request.grammar_activation().unwrap().unwrap().triggers(),
                &[expected]
            );
        }
        for wire in [
            json!({"type":0,"value":"hello"}),
            json!({"type":0,"value":"hello","token":-1}),
            json!({"type":4,"value":"hello"}),
            json!({"type":"0","value":"hello","token":4}),
            json!({"type":1}),
        ] {
            assert!(
                serde_json::from_value::<ChatCompletionRequest>(
                    json!({"messages":[],"grammar_triggers":[wire]})
                )
                .is_err()
            );
        }
    }

    #[test]
    fn grammar_collation_is_explicit_and_has_a_stable_default() {
        for (value, expected) in [
            (json!(null), nxrt_engine::GrammarCollation::Libcxx),
            (json!("libcxx"), nxrt_engine::GrammarCollation::Libcxx),
            (json!("libstdcxx"), nxrt_engine::GrammarCollation::Libstdcxx),
        ] {
            let request:ChatCompletionRequest=serde_json::from_value(json!({"messages":[],"grammar_lazy":true,
                "grammar_trigger_collation":value,"grammar_triggers":[{"type":2,"value":"[[=a=]]"}]})).unwrap();
            assert_eq!(
                request.grammar_activation().unwrap().unwrap().collation(),
                expected
            );
        }
        let request: ChatCompletionRequest =
            serde_json::from_value(json!({"messages":[],"grammar_lazy":true,
            "grammar_triggers":[{"type":2,"value":"[[=a=]]"}]}))
            .unwrap();
        assert_eq!(
            request.grammar_activation().unwrap().unwrap().collation(),
            nxrt_engine::GrammarCollation::Libcxx
        );
    }

    #[tokio::test]
    async fn gbnf_wire_native_preserves_raw_framing_and_validates_before_sse() {
        run().await;
    }

    async fn run() {
        let scratch = tempfile::tempdir().unwrap();
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
            }
        }
        let tokenizer_path = scratch.path().join("tokenizer.json");
        let mut tokenizer: Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
        tokenizer["decoder"] = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        tokenizer["added_tokens"] = json!([
            {"id":3,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":24,"content":"tok24","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":23,"content":"tok23","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        ]);
        std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
        // Assistant prefill is already inside reasoning. GBNF must begin with
        // the generated closer, rather than consume prefill or see content-only bytes.
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({
                "chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}anchor tok22",
                "response_template":{"start_anchor":"anchor","fields":{
                    "reasoning_content":{"open":"tok22","close":"tok23"},"content":{"close":"<eos>"}
                }}
            })
            .to_string(),
        )
        .unwrap();
        let state = AppState::load_with_config(
            scratch.path(),
            Some("gbnf-wire".into()),
            ServerConfig {
                parallel: ParallelWorkerCount::ONE,
                ..Default::default()
            },
        )
        .unwrap();
        let router = app(state);
        let properties = json_body(
            router
                .clone()
                .oneshot(Request::get("/props").body(Body::empty()).unwrap())
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(
            properties["default_generation_settings"]["params"]["grammar_trigger_collation"],
            "libcxx"
        );
        assert_eq!(
            properties["nxrt_capabilities"]["grammar_trigger_collations"],
            json!(["libcxx", "libstdcxx"])
        );

        for path in ["/v1/chat/completions", "/v1/completions", "/completion"] {
            for raw_lark in [false, true] {
                for stream in [false, true] {
                    let chat = path == "/v1/chat/completions";
                    let mut body = if chat {
                        json!({"messages":[{"role":"user","content":"hello"}], "grammar":"root ::= <[23]> <[4]>", "logprobs":true})
                    } else {
                        json!({"prompt":"hello", "grammar":"root ::= <[4]>", "logprobs":1})
                    };
                    if raw_lark {
                        body["grammar"] = if chat {
                            json!("%llguidance {\"no_forcing\":true}\nstart: <[23]> <[4]>")
                        } else {
                            json!("%llguidance {\"no_forcing\":true}\nstart: <[4]>")
                        };
                    }
                    if path == "/completion" {
                        body.as_object_mut().unwrap().remove("logprobs");
                    }
                    body["grammar_lazy"] = json!(false);
                    body["grammar_triggers"] = json!([]);
                    body["preserved_tokens"] = json!([]);
                    body["stream"] = json!(stream);
                    body["max_tokens"] = json!(4);
                    body["temperature"] = json!(0);
                    let response = router
                        .clone()
                        .oneshot(
                            Request::post(path)
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(body.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    let status = response.status();
                    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                    let text = std::str::from_utf8(&bytes).unwrap();
                    assert_eq!(
                        status,
                        StatusCode::OK,
                        "Native {path} stream={stream}: {text}"
                    );
                    if stream {
                        let events = sse_json_events(&bytes);
                        assert!(!events.is_empty(), "{text}");
                        assert!(
                            !events.iter().any(|event| event.get("error").is_some()),
                            "{text}"
                        );
                        let content = events
                            .iter()
                            .filter_map(|event| {
                                if path == "/completion" {
                                    event["content"].as_str()
                                } else if chat {
                                    event["choices"][0]["delta"]["content"].as_str()
                                } else {
                                    event["choices"][0]["text"].as_str()
                                }
                            })
                            .collect::<String>();
                        assert_eq!(content.trim(), "hello", "{path}: {text}");
                    } else {
                        let result: Value = serde_json::from_slice(&bytes).unwrap();
                        let content = if path == "/completion" {
                            &result["content"]
                        } else if chat {
                            &result["choices"][0]["message"]["content"]
                        } else {
                            &result["choices"][0]["text"]
                        };
                        assert_eq!(
                            content.as_str().unwrap().trim(),
                            "hello",
                            "{path}: {result}"
                        );
                    }
                }
            }
        }
        // Exercise all native trigger tags through real generation and SSE.
        // A large bias selects the unconstrained trigger; grammar alone then
        // selects the different successor and permits only a completed EOS.
        for collation in ["libcxx", "libstdcxx"] {
            for path in [
                "/completion",
                "/completions",
                "/v1/completions",
                "/v1/chat/completions",
                "/chat/completions",
            ] {
                let chat = path.ends_with("/chat/completions");
                let id = if chat { 23 } else { 4 };
                let word = if chat { "tok23" } else { "hello" };
                for kind in 0..=3 {
                    for stream in [false, true] {
                        let trigger = match kind {
                            0 => json!({"type":0,"value":word,"token":id}),
                            1 => json!({"type":1,"value":word}),
                            2 => {
                                json!({"type":2,"value":if chat { if collation=="libstdcxx" {"[[=T=]]ok([[.two.]][[=three=]])"} else {"tok([[.two.]][[=three=]])"} } else {if collation=="libstdcxx" {"[[.h.]]([[=E=]]llo)"} else {"[[.h.]]([[=e=]]llo)"}}})
                            }
                            _ => {
                                json!({"type":3,"value":if chat {if collation=="libstdcxx" {"[[=T=]]ok[[.two.]][[.three.]]"} else {"[[=t=]]ok[[.two.]][[.three.]]"}} else {if collation=="libstdcxx" {"[[=H=]]ello"} else {"[[.h.]]ello"}}})
                            }
                        };
                        let mut body = if chat {
                            json!({"messages":[{"role":"user","content":"hello"}],"grammar":"root ::= <[23]> <[4]> <[5]>","reasoning_budget_tokens":0})
                        } else {
                            json!({"prompt":"hello","grammar":"root ::= <[4]> <[5]>"})
                        };
                        body["grammar_lazy"] = json!(true);
                        body["grammar_trigger_collation"] = json!(collation);
                        body["grammar_triggers"] = json!([trigger]);
                        body["preserved_tokens"] = json!([word]);
                        body["logit_bias"] = json!({"4":100.0});
                        body["max_tokens"] = json!(4);
                        body["temperature"] = json!(0);
                        body["stream"] = json!(stream);
                        let response = router
                            .clone()
                            .oneshot(
                                Request::post(path)
                                    .header(header::CONTENT_TYPE, "application/json")
                                    .body(Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                        let text = String::from_utf8_lossy(&bytes);
                        assert_eq!(
                            status,
                            StatusCode::OK,
                            "Native {path} lazy kind={kind} stream={stream}: {text}"
                        );
                        let content = if stream {
                            let events = sse_json_events(&bytes);
                            assert!(
                                !events.iter().any(|event| event.get("error").is_some()),
                                "{text}"
                            );
                            events
                                .iter()
                                .filter_map(|event| {
                                    if matches!(path, "/completion" | "/completions") {
                                        event["content"].as_str()
                                    } else if chat {
                                        event["choices"][0]["delta"]["content"].as_str()
                                    } else {
                                        event["choices"][0]["text"].as_str()
                                    }
                                })
                                .collect::<String>()
                        } else {
                            let value: Value = serde_json::from_slice(&bytes).unwrap();
                            if matches!(path, "/completion" | "/completions") {
                                value["content"].as_str()
                            } else if chat {
                                value["choices"][0]["message"]["content"].as_str()
                            } else {
                                value["choices"][0]["text"].as_str()
                            }
                            .unwrap()
                            .to_owned()
                        };
                        assert_eq!(
                            content.trim(),
                            "helloworld",
                            "Native {path} lazy kind={kind} stream={stream}: {text}"
                        );
                    }
                }
            }
        }
        // The pinned %llguidance branch is eager even with lazy flags; token
        // and pattern effects are deliberately ignored there, not reinterpreted.
        let response = router.clone().oneshot(Request::post("/completion")
            .header(header::CONTENT_TYPE,"application/json")
            .body(Body::from(json!({"prompt":"hello", "grammar":"%llguidance {\"no_forcing\":true}\nstart: <[4]> <[5]>",
                "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"(?<=x)y"}],
                "max_tokens":4,"temperature":0,"logit_bias":{"4":100.0}}).to_string())).unwrap()).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["content"],
            "helloworld"
        );
        for stream in [false, true] {
            let body = json!({"messages":[{"role":"user","content":"hello"}],
                "grammar":"root ::= <[4]> <[23]> <[5]>", "reasoning_budget_tokens":1,
                "max_tokens":4,"stream":stream,"logprobs":true,"temperature":0});
            let response = router
                .clone()
                .oneshot(
                    Request::post("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(
                status,
                StatusCode::OK,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
            if stream {
                let events = sse_json_events(&bytes);
                assert!(
                    !events.iter().any(|event| event.get("error").is_some()),
                    "{events:?}"
                );
                let reasoning = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["reasoning_content"].as_str())
                    .collect::<String>();
                let content = events
                    .iter()
                    .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>();
                assert_eq!(reasoning, "hello");
                assert_eq!(content, "world");
            } else {
                let result: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(
                    result["choices"][0]["message"]["reasoning_content"], "hello",
                    "{result}"
                );
                assert_eq!(
                    result["choices"][0]["message"]["content"], "world",
                    "{result}"
                );
            }
        }
        for path in ["/v1/chat/completions", "/v1/completions", "/completion"] {
            for preserved in [false, true] {
                for stream in [false, true] {
                    for logprobs in [false, true] {
                        let chat = path == "/v1/chat/completions";
                        let mut body = if chat {
                            json!({"messages":[{"role":"user","content":"hello"}],"grammar":"root ::= <[23]> <[24]>"})
                        } else {
                            json!({"prompt":"hello","grammar":"root ::= <[24]>"})
                        };
                        body["preserved_tokens"] = if preserved {
                            json!(["tok24", "tok24"])
                        } else {
                            json!([])
                        };
                        body["stream"] = json!(stream);
                        body["max_tokens"] = json!(4);
                        body["temperature"] = json!(0);
                        if logprobs {
                            if chat {
                                body["logprobs"] = json!(true);
                            } else if path == "/completion" {
                                body["n_probs"] = json!(2);
                            } else {
                                body["logprobs"] = json!(1);
                            }
                        }
                        let response = router
                            .clone()
                            .oneshot(
                                Request::post(path)
                                    .header(header::CONTENT_TYPE, "application/json")
                                    .body(Body::from(body.to_string()))
                                    .unwrap(),
                            )
                            .await
                            .unwrap();
                        let status = response.status();
                        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                        assert_eq!(
                            status,
                            StatusCode::OK,
                            "Native {path}: {}",
                            String::from_utf8_lossy(&bytes)
                        );
                        let content = if stream {
                            let events = sse_json_events(&bytes);
                            assert!(
                                !events.iter().any(|event| event.get("error").is_some()),
                                "{events:?}"
                            );
                            events
                                .iter()
                                .filter_map(|event| {
                                    if path == "/completion" {
                                        event["content"].as_str()
                                    } else if chat {
                                        event["choices"][0]["delta"]["content"].as_str()
                                    } else {
                                        event["choices"][0]["text"].as_str()
                                    }
                                })
                                .collect::<String>()
                        } else {
                            let result: Value = serde_json::from_slice(&bytes).unwrap();
                            if path == "/completion" {
                                result["content"].as_str()
                            } else if chat {
                                result["choices"][0]["message"]["content"].as_str()
                            } else {
                                result["choices"][0]["text"].as_str()
                            }
                            .unwrap_or_default()
                            .to_owned()
                        };
                        assert_eq!(
                            content,
                            if preserved { "tok24" } else { "" },
                            "Native {path} stream={stream} logprobs={logprobs}"
                        );
                    }
                }
            }
        }
        for post in [false, true] {
            for stream in [false, true] {
                let body = json!({"prompt":"hello", "n_predict":1, "temperature":0,
                    "n_probs":2, "post_sampling_probs":post, "stream":stream,
                    "logit_bias":{"5":1000.0}});
                let response = router
                    .clone()
                    .oneshot(
                        Request::post("/completion")
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "{}",
                    String::from_utf8_lossy(&bytes)
                );
                let value: Value = if stream {
                    let events = sse_json_events(&bytes);
                    assert!(
                        !events.iter().any(|event| event.get("error").is_some()),
                        "{events:?}"
                    );
                    events
                        .into_iter()
                        .find(|event| event.get("completion_probabilities").is_some())
                        .expect("stream token has probabilities")
                } else {
                    serde_json::from_slice(&bytes).unwrap()
                };
                let selected = &value["completion_probabilities"][0];
                assert_eq!(selected["id"], 5, "{value}");
                assert_eq!(selected["bytes"], json!(b"world"), "{value}");
                let score_key = if post { "prob" } else { "logprob" };
                let top_key = if post { "top_probs" } else { "top_logprobs" };
                let score = selected[score_key]
                    .as_f64()
                    .expect("finite selected probability");
                assert!(if post { score > 0.99 } else { score < -0.1 }, "{value}");
                let top = selected[top_key]
                    .as_array()
                    .expect("native top probabilities");
                assert!(!top.is_empty() && top.len() <= 2, "{value}");
                assert!(
                    top.iter()
                        .all(|token| token[score_key].is_number() && token["bytes"].is_array()),
                    "{value}"
                );
            }
        }
        let response=router.clone().oneshot(Request::post("/completion").header(header::CONTENT_TYPE,"application/json")
            .body(Body::from(json!({"prompt":"hello","n_predict":1,"temperature":0,"n_probs":2,"post_sampling_probs":true}).to_string())).unwrap()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["completion_probabilities"][0]["prob"], 1.0, "{value}");
        let body = json!({"prompt":"hello","n_predict":1,"temperature":0,"n_probs":2,
            "stop":["world"],"logit_bias":{"5":1000.0}});
        let response = router
            .clone()
            .oneshot(
                Request::post("/completion")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["content"], "");
        assert_eq!(value["completion_probabilities"], json!([]));
        for fields in [
            json!({"n_probs":-1}),
            json!({"n_probs":"2"}),
            json!({"post_sampling_probs":1}),
        ] {
            let mut body = json!({"prompt":"hello","stream":true,"n_predict":1});
            body.as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let response = router
                .clone()
                .oneshot(
                    Request::post("/completion")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        for fields in [
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true}),
            json!({"grammar":"root ::= \"hello\"", "grammar_triggers":[{"type":0,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":0,"value":"absent","token":9999}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"(?<=x)y"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_triggers":[{"type":1,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_triggers":[{"type":4,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"[[.missing.]]"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"[[=missing=]]"}]}),
            json!({"grammar":"root ::= \"hello\"", "grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"[[.a]]"}]}),
            json!({"grammar_trigger_collation":"unknown"}),
            json!({"grammar_trigger_collation":true}),
            json!({"grammar_trigger_collation":{"libcxx":null}}),
            json!({"response_format":{"type":"json_object"},"grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"(?<=x)y"}]}),
            json!({"grammar":"%llguidance {}\nstart: <[4]>", "grammar_lazy":true,"grammar_triggers":[{"type":1,"value":"hello"}]}),
            json!({"grammar":"root ::= \"hello\"", "ignore_eos":true}),
            json!({"grammar":"%llguidance {}\nstart: missing"}),
            json!({"grammar":"%llguidance {}\nstart: <[9999]>"}),
            json!({"grammar":"%llguidance {broken}\nstart: \"hello\""}),
            json!({"grammar":"root ::= missing"}),
            json!({"grammar":"root ::= [z-a]"}),
            json!({"grammar":"root ::= <[9999]>"}),
            json!({"grammar":"root ::= <unknown tokens>"}),
            json!({"grammar":"root ::= \"hello\"", "response_format":{"type":"json_object"}}),
            json!({"grammar":"root ::= \"hello\"", "tool_choice":"required"}),
        ] {
            for path in ["/v1/chat/completions", "/v1/completions", "/completion"] {
                let mut body = json!({"messages":[{"role":"user","content":"hello"}],"prompt":"hello","stream":true,"max_tokens":1});
                body.as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
                if path == "/v1/chat/completions" {
                    body.as_object_mut().unwrap().remove("prompt");
                } else {
                    body.as_object_mut().unwrap().remove("messages");
                }
                let response = router
                    .clone()
                    .oneshot(
                        Request::post(path)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
                let result: Value = serde_json::from_slice(&bytes)
                    .expect("invalid grammar must fail before SSE headers");
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {result}");
                assert!(
                    result["error"]["message"].as_str().unwrap().contains(
                        if fields.get("tool_choice").is_some() {
                            "tool"
                        } else {
                            "grammar"
                        }
                    ),
                    "{path}: {result}"
                );
            }
        }
    }
}

fn tiny_state_with_debug() -> AppState {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    AppState::load_with_config(
        &model_dir,
        Some("tiny-llm".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            enable_debug_endpoints: true,
            ..ServerConfig::default()
        },
    )
    .expect("load fixture with debug")
}

fn resource_state(allow_runtime_override: bool) -> AppState {
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-mtp-full");
    let engine_config = EngineConfig {
        allow_runtime_override,
        ..EngineConfig::default()
    };
    AppState::load_with_config(
        &model_dir,
        Some("tiny-mtp-full".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            enable_admin_endpoints: true,
            engine_config,
            ..ServerConfig::default()
        },
    )
    .expect("load resource API fixture")
}

fn sse_json_events(body: &[u8]) -> Vec<Value> {
    std::str::from_utf8(body)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

fn sse_events_from_chunks(
    chunks: impl IntoIterator<Item = crate::sse::ChatCompletionChunk>,
) -> Vec<Value> {
    let body = chunks
        .into_iter()
        .map(|chunk| format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap()))
        .collect::<String>();
    sse_json_events(body.as_bytes())
}

fn test_tool_call(id: &str, name: &str, arguments: &str) -> ChatMessageToolCall {
    ChatMessageToolCall {
        id: id.to_string(),
        kind: "function".to_string(),
        function: ChatMessageToolCallFunction {
            name: name.to_string(),
            arguments: arguments.to_string(),
        },
    }
}

fn tiny_png_data_uri() -> String {
    png_data_uri(3, 4)
}

fn png_data_uri(width: u32, height: u32) -> String {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};

    let image = RgbImage::from_pixel(width, height, Rgb([64, 128, 255]));
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(image)
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
    format!(
        "data:image/png;base64,{}",
        STANDARD.encode(png.into_inner())
    )
}

fn tiny_wav_bytes() -> Vec<u8> {
    let samples = [0_i16; 1_280];
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&32_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

fn tiny_wav_base64() -> String {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    STANDARD.encode(tiny_wav_bytes())
}

fn multipart_audio_body(response_format: &str) -> (String, Vec<u8>) {
    multipart_audio_body_for_model("tiny-asr", response_format)
}

fn multipart_audio_body_for_model(model: &str, response_format: &str) -> (String, Vec<u8>) {
    let boundary = "onnx-genai-audio-boundary";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{response_format}\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"tiny.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&tiny_wav_bytes());
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (boundary.to_string(), body)
}

fn speech_state() -> AppState {
    let model_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/programs/speech_wav");
    AppState::load_with_config(
        &model_dir,
        Some("speech-wav".to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load speech fixture")
}

fn speech_state_from(fixture: &str, id: &str) -> AppState {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows")
        .join(fixture);
    AppState::load_with_config(
        &model_dir,
        Some(id.to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
    .expect("load speech fixture")
}

fn try_load_speech_fixture(fixture: &str, id: &str) -> anyhow::Result<AppState> {
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/programs")
        .join(fixture);
    AppState::load_with_config(
        &model_dir,
        Some(id.to_string()),
        ServerConfig {
            parallel: ParallelWorkerCount::ONE,
            ..Default::default()
        },
    )
}

#[path = "../../../../tests/fixtures/serving_mtp.rs"]
mod serving_mtp;
pub(crate) use serving_mtp::*;

#[cfg(feature = "metrics")]
fn prometheus_sample(body: &str, metric: &str) -> u64 {
    body.lines()
        .find_map(|line| {
            line.strip_prefix(metric)
                .and_then(|value| value.trim().parse().ok())
        })
        .unwrap_or(0)
}

fn image_chat_package() -> tempfile::TempDir {
    let scratch = tempfile::tempdir().unwrap();
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let package = scratch.path();
    copy_tree(&fixtures.join("onnx_genai_workflows/vlm"), package);
    install_workflow_text_tokenizer(&fixtures, package);
    let tokenizer_path = package.join("tokenizer.json");
    let mut tokenizer: Value =
        serde_json::from_str(&std::fs::read_to_string(&tokenizer_path).unwrap()).unwrap();
    tokenizer["added_tokens"] = json!([{"id":31,"content":"tok31","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]);
    std::fs::write(&tokenizer_path, serde_json::to_string(&tokenizer).unwrap()).unwrap();
    let metadata_path = package.join("inference_metadata.yaml");
    let mut metadata: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path).unwrap()).unwrap();
    metadata["package"]["tokenizer"]["special_tokens"]["image_token_id"] = json!(31);
    std::fs::write(&metadata_path, serde_yaml::to_string(&metadata).unwrap()).unwrap();
    scratch
}

// ── M2: multi-model routing tests ────────────────────────────────────────────

/// Load the tiny-llm fixture twice under two different ids to exercise
/// multi-model routing without requiring a second distinct fixture.
fn two_model_state() -> AppState {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-b".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
    ];
    AppState::load_from_specs(specs, ServerConfig::default()).expect("load two tiny-llm fixtures")
}

// ── M3: runtime load/unload + LRU eviction + lazy load tests ─────────────────

/// Build a two-model state where `model-a` is eager and `model-b` is lazy.
/// Both are backed by the tiny-llm fixture. `config` lets callers toggle admin
/// endpoints and the loaded-model cap.
fn lazy_state(config: ServerConfig) -> AppState {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-b".to_string(),
            path: path.clone().into(),
            eager: false,
            warmup: false,
            pinned: false,
        },
    ];
    AppState::load_from_specs(specs, config).expect("load lazy two-model state")
}

fn chat_request(model: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
                "temperature": 0.0
            })
            .to_string(),
        ))
        .unwrap()
}

async fn json_body(resp: axum::response::Response) -> Value {
    serde_json::from_slice(&to_bytes(resp.into_body(), usize::MAX).await.unwrap()).unwrap()
}

async fn post_json(state: AppState, uri: &str, body: Value) -> (StatusCode, Value) {
    let response = app(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

fn error_message(body: &Value) -> String {
    body["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

fn assert_well_formed_error_without_internal_path(body: &Value, expected_kind: &str) {
    let message = body["error"]["message"]
        .as_str()
        .expect("error response must contain a message");
    assert!(!message.is_empty());
    assert_eq!(body["error"]["type"], expected_kind);
    assert!(
        !message.contains(env!("CARGO_MANIFEST_DIR")),
        "error must not expose the crate path: {body}"
    );
    assert!(
        !message.contains("tests/fixtures"),
        "error must not expose an internal fixture path: {body}"
    );
}

fn assert_actionable(message: &str) {
    assert!(message.contains("What:"), "message: {message}");
    assert!(message.contains("Why:"), "message: {message}");
    assert!(message.contains("How:"), "message: {message}");
}

async fn get_body(uri: &str) -> Value {
    let response = app(tiny_state_with_debug())
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "GET {uri}");
    serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap()
}

fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).expect("create package directory");
    for entry in std::fs::read_dir(from).expect("read fixture") {
        let entry = entry.expect("fixture entry");
        let target = to.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy fixture file");
        }
    }
}

mod workflow_tokenizer_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_workflow_tokenizer.rs"
    ));
}

fn install_workflow_text_tokenizer(fixtures: &std::path::Path, package: &std::path::Path) {
    let metadata: Value = serde_yaml::from_str(
        &std::fs::read_to_string(package.join("inference_metadata.yaml")).unwrap(),
    )
    .unwrap();
    let mut widths = std::collections::BTreeSet::new();
    for component in metadata["pipeline"]["workflow"]["components"]
        .as_object()
        .unwrap()
        .values()
    {
        let Some(outputs) = component["ports"]["outputs"].as_object() else {
            continue;
        };
        for (port, contract) in outputs {
            if component["ports"]["roles"][port].as_str() == Some("logits") {
                let width = contract["shape"]
                    .as_array()
                    .and_then(|shape| shape.last())
                    .and_then(Value::as_u64)
                    .expect("fixture semantic logits output declares its actual vocabulary");
                widths.insert(usize::try_from(width).unwrap());
            }
        }
    }
    assert_eq!(
        widths.len(),
        1,
        "fixture text outputs must declare one unambiguous vocabulary"
    );
    let width = *widths.first().unwrap();
    workflow_tokenizer_fixture::install(fixtures, package, width).unwrap();
    let tokenizer = nxrt_model_io::Tokenizer::from_file(package.join("tokenizer.json")).unwrap();
    assert!(
        tokenizer.contiguous_token_id_prefix_len() >= width,
        "all real graph output IDs must have tokenizer spellings"
    );
}

/// An interpreted package's conversation survives the HTTP boundary.
///
/// A session is what a client holds across requests, so the property has to be
/// checked where a client actually is: three `POST /v1/completions` carrying the
/// same `X-Session-Id`, compared against one request carrying the whole
/// conversation. The engine-level test pins the same property; this one pins
/// that nothing between the socket and the interpreter drops the session.
fn workflow_session_package(scratch: &tempfile::TempDir) -> PathBuf {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
    let source = fixtures.join("onnx_genai_workflows/decoder");
    let destination = scratch.path().join("package");
    copy_tree(&source, &destination);
    // HTTP output must be decodable too, not only its prompt. Retain the tiny
    // prompt IDs while covering the actual graph's complete output head.
    install_workflow_text_tokenizer(&fixtures, &destination);
    destination
}

/// The same package with its declared conversation removed — what every
/// migrated interpreted decoder package looked like before this.
fn workflow_package_without_conversation(scratch: &tempfile::TempDir) -> PathBuf {
    let destination = workflow_session_package(scratch);
    let metadata = destination.join("inference_metadata.yaml");
    let mut document: Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata).expect("read metadata"))
            .expect("parse metadata");
    document["pipeline"]["workflow"]["state"]
        .as_object_mut()
        .expect("workflow declares state")
        .remove("conversation")
        .expect("the fixture declares a conversation");
    std::fs::write(
        &metadata,
        serde_yaml::to_string(&document).expect("serialize metadata"),
    )
    .expect("write metadata");
    destination
}

async fn chat_turn(
    router: axum::Router,
    session: Option<&str>,
    prompt: &str,
) -> (StatusCode, Value) {
    chat_turn_for(router, "workflow-multi-turn", session, prompt).await
}

async fn chat_turn_for(
    router: axum::Router,
    model: &str,
    session: Option<&str>,
    prompt: &str,
) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(session) = session {
        builder = builder.header("x-session-id", session);
    }
    let response = router
        .oneshot(
            builder
                .body(Body::from(
                    json!({
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 3,
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    (status, body)
}

fn session_tokens(body: &Value) -> u64 {
    body["session_token_count"]
        .as_u64()
        .unwrap_or_else(|| panic!("a session response reports its token count: {body}"))
}

/// How many sessions currently hold a turn lease, across every loaded model.
///
/// One map for the whole server, so this is the honest total rather than one
/// engine's view of it.
fn leases_held(state: &AppState) -> usize {
    state.sessions.leases().held()
}

/// The model-qualified binding a client id currently resolves to.
fn binding_of(state: &AppState, client_id: &str) -> crate::lease::ModelSessionPlacement {
    state
        .sessions
        .get(client_id)
        .expect("registry")
        .unwrap_or_else(|| panic!("{client_id} is registered"))
}

// ── Phase 2: one lease map, across every loaded model ───────────────────────

fn handle_for(state: &AppState, model: &str) -> Arc<crate::registry::ModelHandle> {
    state
        .registry
        .resolve(model)
        .expect("registry")
        .unwrap_or_else(|| panic!("{model} is loaded"))
}

/// Two loaded models, one real engine session opened and bound in each.
///
/// The fixture exists to reproduce the collision that makes a model-blind lease
/// key wrong. Every engine numbers its sessions from its own counter and every
/// worker pool starts at worker 0. The first sessions therefore have identical
/// worker/local numbers, but distinct model-instance authorities. Return both
/// actual placements so every operation uses its owner's provenance while
/// still reproducing the collision a model-blind key would get wrong.
async fn colliding_two_model_sessions(
    config: ServerConfig,
) -> (
    AppState,
    (
        crate::worker::SessionPlacement,
        crate::worker::SessionPlacement,
    ),
) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let specs = vec![
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-a".to_string(),
            path: path.clone().into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
        ModelSpec {
            preset: None,
            package_variant: None,
            id: "model-b".to_string(),
            path: path.into(),
            eager: true,
            warmup: false,
            pinned: false,
        },
    ];
    let state = AppState::load_from_specs(specs, config).expect("load two tiny-llm fixtures");
    let a = handle_for(&state, "model-a");
    let b = handle_for(&state, "model-b");
    let register = async |handle: &nxrt_serving::registry::ModelHandle, id: &str| {
        let registered = handle
            .engine
            .register_session(&state.sessions, id.into(), None, None)
            .await
            .unwrap();
        assert!(registered.evicted.is_none());
        registered.binding.placement()
    };
    let placement_a = register(&a, "sess-on-a").await;
    let placement_b = register(&b, "sess-on-b").await;
    assert_eq!(
        placement_a.worker, placement_b.worker,
        "both real pools start at worker zero"
    );
    assert_eq!(
        placement_a.engine_session_id, placement_b.engine_session_id,
        "the fixture must reproduce actual worker-local session ID collisions"
    );
    assert_ne!(
        placement_a.instance(),
        placement_b.instance(),
        "distinct model incarnations must remain separate authorities even when worker/local IDs collide"
    );
    (state, (placement_a, placement_b))
}

async fn create_http_session(router: &axum::Router) -> String {
    let response = router
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/sessions")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    body["id"].as_str().expect("a session id").to_string()
}

fn fixture_tokenizer() -> nxrt_model_io::Tokenizer {
    nxrt_model_io::Tokenizer::from_file(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
    )
    .unwrap()
}

mod llama_compat;
mod native_compat;
mod slots_and_lora;
mod systemone;
mod transcription_and_metrics;

mod tokenizer_source;

pub(crate) mod prepared_gguf;

#[path = "../tests_bare_gguf_lora_http.rs"]
mod bare_gguf_lora_http;

mod conversations;
mod deletion;
mod embeddings;
mod grammar;
mod limits;
mod metrics;
mod models;
mod requests;
mod speech;
mod status;
mod streaming;
