use super::*;

#[test]
fn plain_json_schema_processor_accepts_split_escapes_and_checks_ordinary_eos_text() {
    let tokenizer = byte_tokenizer(
        true,
        &[
            (4, "\\"),
            (5, "u"),
            (6, "0"),
            (7, "4"),
            (8, "1"),
            (9, "2"),
            (16, "\""),
            (22, "\"A"),
        ],
    );
    let mut options = GenerateOptions {
        eos_token_id: Some(3),
        constraint: Some(GenerateConstraint::JsonSchema {
            schema: json!({"const":"A"}).to_string(),
            prefix: "\"".into(),
        }),
        ..Default::default()
    };
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    assert!(mask(&chain, &[])[4].is_finite());
    let pending = mask(&chain, &[4, 5, 6, 6, 7]);
    assert!(pending[8].is_finite() && !pending[9].is_finite() && !pending[3].is_finite());
    assert!(mask(&chain, &[4, 5, 6, 6, 7, 8])[16].is_finite());
    assert!(mask(&chain, &[4, 5, 6, 6, 7, 8, 16])[3].is_finite());
    assert_eq!(pending, mask(&chain, &[4, 5, 6, 6, 7]));

    options.eos_token_id = Some(16);
    if let Some(GenerateConstraint::JsonSchema { prefix, .. }) = &mut options.constraint {
        *prefix = "\"A".into();
    }
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    assert!(
        mask(&chain, &[])[16].is_finite(),
        "ordinary EOS quote finishes the actual JSON text"
    );
    if let Some(GenerateConstraint::JsonSchema { prefix, .. }) = &mut options.constraint {
        *prefix = "\"A\"".into();
    }
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    assert!(
        !mask(&chain, &[])[16].is_finite(),
        "EOS roles do not erase ordinary quote bytes"
    );
}

#[test]
fn response_json_processor_checks_split_escapes_in_generation_and_existing_prefill() {
    let tokenizer = byte_tokenizer(
        true,
        &[
            (4, "\\"),
            (5, "u"),
            (6, "0"),
            (7, "4"),
            (8, "1"),
            (9, "2"),
            (16, "\""),
            (22, "[/r]\""),
            (23, "\\ud800\\u0000"),
        ],
    );
    let mut options = options(&tokenizer);
    if let Some(GenerateConstraint::JsonSchema { schema, .. }) = &mut options.constraint {
        *schema = json!({"const":"A"}).to_string();
    }
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    for history in [
        vec![22],
        vec![22, 4],
        vec![22, 4, 5],
        vec![22, 4, 5, 6],
        vec![22, 4, 5, 6, 6],
        vec![22, 4, 5, 6, 6, 7],
    ] {
        let logits = mask(&chain, &history);
        assert!(
            !logits[3].is_finite() && !logits[16].is_finite() && !logits[23].is_finite(),
            "{history:?}"
        );
    }
    let pending = mask(&chain, &[22, 4, 5, 6, 6, 7]);
    assert!(pending[8].is_finite() && !pending[9].is_finite());
    assert!(mask(&chain, &[22, 4, 5, 6, 6, 7, 8])[16].is_finite());
    assert!(mask(&chain, &[22, 4, 5, 6, 6, 7, 8, 16])[3].is_finite());
    // Replacing the generated history must recover the pending scalar domain.
    assert_eq!(pending, mask(&chain, &[22, 4, 5, 6, 6, 7]));

    let spelling = r#""\u0041""#;
    let ids = [16, 4, 5, 6, 6, 7, 8, 16];
    for split in 0..=spelling.len() {
        let template = options
            .response_projection
            .as_ref()
            .unwrap()
            .template()
            .clone();
        project(
            &mut options,
            template,
            &format!("A[r]old[/r]{}", &spelling[..split]),
            &tokenizer,
        );
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        let mut history = Vec::new();
        for &id in &ids[split..] {
            assert!(
                mask(&chain, &history)[id as usize].is_finite(),
                "split {split}, history {history:?}, next {id}"
            );
            history.push(id);
        }
        assert!(mask(&chain, &history)[3].is_finite(), "split {split}");
    }
}

#[test]
fn response_json_processor_accepts_split_unicode_data_without_allowing_invalid_bytes() {
    let tokenizer = byte_tokenizer(
        false,
        &[(4, "Ã"), (5, "©"), (16, "ÿ"), (22, "[/r]\""), (23, "\"")],
    );
    let mut options = options(&tokenizer);
    if let Some(GenerateConstraint::JsonSchema { schema, .. }) = &mut options.constraint {
        *schema = json!({"const":"é"}).to_string();
    }
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    let first = mask(&chain, &[22]);
    assert!(first[4].is_finite());
    assert!(
        !first[5].is_finite()
            && !first[16].is_finite()
            && !first[3].is_finite()
            && !first[23].is_finite()
    );
    let pending = mask(&chain, &[22, 4]);
    assert!(pending[5].is_finite());
    assert!(!pending[3].is_finite() && !pending[23].is_finite());
    assert!(mask(&chain, &[22, 4, 5])[23].is_finite());
    assert!(mask(&chain, &[22, 4, 5, 23])[3].is_finite());
}

#[test]
fn response_json_processor_eos_can_finish_a_split_unicode_framing_boundary() {
    let tokenizer = byte_tokenizer(
        true,
        &[
            (4, "<0xE7>"),
            (5, "<0xB5>"),
            (16, "<0x82>"),
            (22, "{\"n\":1}"),
        ],
    );
    let mut options = options(&tokenizer);
    options.eos_token_id = Some(16);
    {
        let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
            "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{"close":"終"}
        }}))
        .unwrap();
        let prefix: String = "A[r]old[/r]".into();
        project(&mut options, template, &prefix, &tokenizer);
    }
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    assert!(mask(&chain, &[22])[4].is_finite());
    assert!(!mask(&chain, &[22])[16].is_finite());
    assert!(mask(&chain, &[22, 4])[5].is_finite());
    assert!(mask(&chain, &[22, 4, 5])[16].is_finite());
}

#[test]
fn response_json_processor_checks_provisional_whitespace_inside_string_constants() {
    let tokenizer = byte_tokenizer(true, &[(6, " "), (22, "[/r]\"a"), (23, "\"")]);
    for (value, space_allowed) in [("a", false), ("a ", true)] {
        let mut options = options(&tokenizer);
        if let Some(GenerateConstraint::JsonSchema { schema, .. }) = &mut options.constraint {
            *schema = json!({"const":value}).to_string();
        }
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        assert_eq!(mask(&chain, &[22])[6].is_finite(), space_allowed);
        if space_allowed {
            assert!(mask(&chain, &[22, 6])[23].is_finite());
            assert!(mask(&chain, &[22, 6, 23])[3].is_finite());
        }
    }
}

#[test]
fn response_json_processor_resolves_overlapping_closers_before_partial_unicode() {
    let tokenizer = byte_tokenizer(false, &[(4, "Ã"), (5, "©"), (22, "{\"n\":1}"), (23, "X")]);
    for regex in [false, true] {
        let mut options = options(&tokenizer);
        {
            let field = if regex {
                json!({"open_pattern":"<c>","close_pattern":"X終|X"})
            } else {
                json!({"open":"<c>","close":["X","X終"]})
            };
            let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                "content":field
            }}))
            .unwrap();
            let prefix: String = "A<c>".into();
            project(&mut options, template, &prefix, &tokenizer);
        }
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap();
        // C3 cannot extend X終, so the complete X closes content before it.
        assert!(mask(&chain, &[22, 23])[4].is_finite());
        assert!(mask(&chain, &[22, 23, 4])[5].is_finite());
        assert!(mask(&chain, &[22, 23, 4, 5])[3].is_finite());
    }
}

#[test]
fn response_json_processor_resource_refusal_keeps_same_chain_retryable() {
    let tokenizer = tokenizer(false);
    let mut options = options(&tokenizer);
    {
        let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{"close":"<eos>"}
            },"defaults":{"content":format!("{{\"extra\":\"{}\"}}","x".repeat(200))}}))
        .unwrap();
        let schema = json!({"type":"object"}).to_string();
        let prefix = options
            .response_projection
            .as_ref()
            .unwrap()
            .prefix()
            .to_owned();
        project(&mut options, template, &prefix, &tokenizer);
        options.constraint = Some(GenerateConstraint::JsonSchema {
            schema,
            prefix: String::new(),
        });
    }
    // With sufficient declared response storage, ordinary grammar
    // rejection remains a mask decision rather than a resource failure.
    let healthy_chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    let healthy = mask(&healthy_chain, &[]);
    assert!(healthy[3].is_finite());
    assert!(healthy[22].is_finite());
    assert!(!healthy[24].is_finite());
    options.max_constraint_bytes = 64;
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    let mut logits = vec![0.0; 32];
    let error = chain
        .process(&mut logits, &ProcessorContext::default())
        .expect_err("an oversized projected default refuses the whole mask, not a grammar branch");
    assert!(error.is::<GrammarByteBudgetExceeded>(), "{error:#}");
    assert!(crate::decoded_text_control::decoded_text_resource_limit(
        &error
    ));
    // Real content replaces the oversized default. The same processor must
    // recover and admit its healthy completion after the failed preview.
    assert!(mask(&chain, &[22])[3].is_finite());
    let again = chain
        .process(&mut logits, &ProcessorContext::default())
        .unwrap_err();
    assert!(again.is::<GrammarByteBudgetExceeded>(), "{again:#}");
    assert!(mask(&chain, &[22])[3].is_finite());
}

#[test]
fn response_json_processor_masks_projected_content_and_actual_eos() {
    for byte_level in [false, true] {
        let tokenizer = tokenizer(byte_level);
        for regex in [false, true] {
            let mut options = options(&tokenizer);
            if regex {
                let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                    "reasoning_content":{"open_pattern":r"\[r\]","close_pattern":r"\[/r\]\s*"},
                    "content":{"close_pattern":"<eos>"}
                }}))
                .unwrap();
                let prefix = options
                    .response_projection
                    .as_ref()
                    .unwrap()
                    .prefix()
                    .to_owned();
                project(&mut options, template, &prefix, &tokenizer);
            }
            let chain = build_processor_chain(
                &options,
                Some(&tokenizer),
                false,
                None,
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                None,
                None,
            )
            .unwrap();
            let mut outside_domain = vec![0.0; 34];
            let error = chain.process(&mut outside_domain, &ProcessorContext::default())
                    .expect_err("provider row wider than admitted output domain must reject before semantic masking");
            assert!(
                error
                    .to_string()
                    .contains("34 exceeds admitted dynamic output bound 32"),
                "{error:#}"
            );
            let mut logits = vec![0.0; 32];
            chain
                .process(&mut logits, &ProcessorContext::default())
                .unwrap();
            assert!(logits[22].is_finite() && logits[25].is_finite());
            assert!(!logits[23].is_finite() && !logits[24].is_finite() && !logits[3].is_finite());
            let context = ProcessorContext {
                generated_tokens: &[22],
                ..Default::default()
            };
            let mut logits = vec![0.0; 32];
            chain.process(&mut logits, &context).unwrap();
            assert!(
                logits[3].is_finite(),
                "EOS must project its declared closing marker"
            );
        }
    }
}

#[test]
fn response_json_processor_replays_history_replacements_and_recovers_rejections() {
    let tokenizer = tokenizer(false);
    let options = options(&tokenizer);
    let chain = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    for ids in [vec![], vec![25], vec![22], vec![25], vec![], vec![22]] {
        let context = ProcessorContext {
            generated_tokens: &ids,
            ..Default::default()
        };
        let mut actual = vec![0.0; 32];
        let mut expected = actual.clone();
        chain.process(&mut actual, &context).unwrap();
        build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )
        .unwrap()
        .process(&mut expected, &context)
        .unwrap();
        assert_eq!(actual, expected);
    }
    let error = chain
        .process(
            &mut [0.0; 32],
            &ProcessorContext {
                generated_tokens: &[23],
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("history token 23 at generated offset 0"),
        "{error:#}"
    );
    let mut logits = vec![0.0; 32];
    chain
        .process(
            &mut logits,
            &ProcessorContext {
                generated_tokens: &[22],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(logits[3].is_finite());
}

#[test]
fn literal_and_strip_frontier_workspace_refusal_is_resource_unknown_and_same_language_retries() {
    let base = byte_tokenizer(
        true,
        &[(4, "a"), (5, "b"), (8, "x"), (9, "\""), (10, "\"A")],
    );
    for strip in [false, true] {
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        let stage = if strip {
            json!({"type":"Strip","content":"\"","start":0,"stop":1000})
        } else {
            json!({"type":"Replace","pattern":{"String":"ab"},"content":"7"})
        };
        value["decoder"] =
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},stage]});
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(&path).unwrap();
        let independent = tokenizers::from_file(&path).unwrap();
        if strip {
            assert_eq!(
                independent
                    .decode(&[10, 9, 9], &tokenizers::DecodeOptions::default())
                    .unwrap(),
                "\"A"
            );
            let mut ending = vec![10];
            ending.extend(std::iter::repeat_n(9, 1001));
            assert_eq!(
                independent
                    .decode(&ending, &tokenizers::DecodeOptions::default())
                    .unwrap(),
                "\"A\""
            );
        } else {
            assert_eq!(
                independent
                    .decode(&[4, 5], &tokenizers::DecodeOptions::default())
                    .unwrap(),
                "7"
            );
        }
        let build = |workspace| {
            ContentConstraint::json_schema(
                &tokenizer,
                &if strip {
                    json!({"const":"A"})
                } else {
                    json!({"const":7})
                },
                ProjectionKind::Plain,
                "",
                4096,
                ConstraintTokens::decoded(vec![3], &Default::default(), None, 2048)
                    .with_search_workspace(Some(workspace))
                    .unwrap(),
            )
            .unwrap()
        };
        let limited = build(1);
        let history = if strip { vec![10, 9] } else { vec![] };
        let context = ProcessorContext {
            generated_tokens: &history,
            ..Default::default()
        };
        let candidates = [TokenCandidate {
            token_id: if strip { 9 } else { 4 },
            text: "",
            is_eos: false,
        }];
        for _ in 0..2 {
            let error = limited
                .mask_owned_for_test(&context, &candidates)
                .unwrap_err();
            let resource = error
                .downcast_ref::<FrontierResourceExceeded>()
                .unwrap_or_else(|| {
                    panic!(
                        "expected typed search allowance refusal, not grammar rejection: {error:#}"
                    )
                });
            assert!(matches!(resource.resource, FrontierResource::RetainedBytes));
            assert_eq!(resource.limit, 1);
            assert!(
                crate::decoded_text_resource_limit(&error),
                "serving must retain retryable resource classification: {error:#}"
            );
            assert!(error.to_string().contains("max_decoder_workspace_bytes"));
        }
        let retry = build(1024 * 1024);
        assert_eq!(
            retry
                .mask_owned_for_test(&context, &candidates)
                .unwrap()
                .as_slice(),
            [true],
            "only workspace allowance changed; tokenizer/grammar/output cap/history/candidate retain the same language"
        );
        if !strip {
            // Exercise the actual options->processor compiler seam too;
            // direct construction alone would not prove policy plumbing.
            let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
            for workspace in [1, 1024 * 1024] {
                let options = crate::GenerateOptions {
                    max_constraint_bytes: 4096,
                    max_new_tokens: 2048,
                    admission: crate::DecoderAdmissionPolicy {
                        max_decoder_workspace_bytes: Some(workspace),
                        ..Default::default()
                    },
                    eos_token_ids: vec![3],
                    constraint: Some(crate::GenerateConstraint::JsonSchema {
                        schema: json!({"const":7}).to_string(),
                        prefix: String::new(),
                    }),
                    ..Default::default()
                };
                let compiled = crate::processors::build_constraint(
                    &options, &tokenizer, None, &scope, None, None,
                )
                .unwrap();
                let mut prepared = compiled.constraint.prepare(&context, &scope).unwrap();
                let mut mask = [false];
                let result = compiled.constraint.allowed_next_tokens(
                    &context,
                    TokenCandidateSource::from_slice(&candidates),
                    &mut mask,
                    &mut prepared,
                );
                if workspace == 1 {
                    let error = result.unwrap_err();
                    assert!(
                        crate::decoded_text_resource_limit(&error),
                        "actual public workspace policy must reach continuation evaluation: {error:#}"
                    );
                } else {
                    result.unwrap();
                    assert_eq!(mask, [true]);
                }
            }
            let state = limited.state.lock().unwrap();
            assert!(state.history.is_empty() && state.raw.is_empty() && !state.ended);
            let DecoderState::Bytes(decoder) = &state.decoder else {
                panic!("literal fixture must use the byte codec")
            };
            assert_eq!(
                decoder.retained_bytes(),
                0,
                "failed candidate preview must not commit its held literal prefix"
            );
        }
    }
}
