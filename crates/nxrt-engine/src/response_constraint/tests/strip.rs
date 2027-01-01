use super::*;

#[test]
fn projected_text_grammars_allow_reasoning_then_constrain_literal_content_and_rewinds() {
    use crate::config::TextGrammar;
    for byte_level in [false, true] {
        let tokenizer = tokenizer(byte_level);
        for grammar in [
            TextGrammar::Regex(r#"\{"n":1\}"#.into()),
            TextGrammar::Lark(r#"start: "{\"n\":1}""#.into()),
        ] {
            let mut options = options(&tokenizer);
            options.constraint = Some(match grammar {
                TextGrammar::Regex(pattern) => GenerateConstraint::Regex {
                    pattern,
                    prefix: String::new(),
                },
                TextGrammar::Lark(grammar) => GenerateConstraint::Lark {
                    grammar,
                    prefix: String::new(),
                },
            });
            let mut ambiguous = options.clone();
            if let Some(
                GenerateConstraint::Regex { prefix, .. } | GenerateConstraint::Lark { prefix, .. },
            ) = &mut ambiguous.constraint
            {
                *prefix = "unowned prefix".to_owned();
            }
            assert!(
                build_processor_chain(
                    &ambiguous,
                    Some(&tokenizer),
                    false,
                    None,
                    crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                    None,
                    None,
                )
                .err()
                .unwrap()
                .to_string()
                .contains("response_projection")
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
            let initial = mask(&chain, &[]);
            assert!(initial[22].is_finite());
            assert!(!initial[23].is_finite());
            assert!(!initial[24].is_finite());
            assert!(initial[25].is_finite());
            assert!(!initial[3].is_finite());
            let after_thought = mask(&chain, &[25]);
            assert!(after_thought[22].is_finite());
            assert!(!after_thought[23].is_finite());
            assert!(mask(&chain, &[25, 22])[3].is_finite());
            assert_eq!(mask(&chain, &[]), initial);
        }
    }
}

#[test]
fn json_vocabulary_fast_path_preserves_raw_del_normalization_and_key_ownership() {
    let tokenizer = byte_tokenizer(
        true,
        &[
            (4, "<0x7F>"),
            (5, "\""),
            (6, "{"),
            (7, "}"),
            (8, ":"),
            (9, "1"),
            (10, "2"),
            (11, "\\u007f"),
            (12, "x"),
            (13, "{\"\u{7f}\":1}"),
            (14, "<0x1F>"),
            (15, "\"\u{7f}\""),
            (16, "{\"x\":\"\u{7f}\"}"),
        ],
    );
    let candidates = (0..32)
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    for (schema, sequences) in [
        (json!({"const":"\u{7f}"}), vec![vec![5, 4, 5], vec![15]]),
        (
            json!({"type":"object","properties":{"\u{7f}":{"const":1}},"additionalProperties":{"const":2}}),
            vec![vec![6, 5, 4, 5, 8, 9, 7], vec![13]],
        ),
        (
            json!({"type":"object","additionalProperties":{"const":"\u{7f}"}}),
            vec![vec![6, 5, 12, 5, 8, 5, 4, 5, 7], vec![16]],
        ),
    ] {
        for sequence in sequences {
            let fast = ContentConstraint::json_schema(
                &tokenizer,
                &schema,
                ProjectionKind::Plain,
                "",
                4096,
                crate::response_constraint::ConstraintTokens::decoded(
                    vec![3],
                    &Default::default(),
                    None,
                    16,
                ),
            )
            .unwrap();
            let mut reference = ContentConstraint::json_schema(
                &tokenizer,
                &schema,
                ProjectionKind::Plain,
                "",
                4096,
                crate::response_constraint::ConstraintTokens::decoded(
                    vec![3],
                    &Default::default(),
                    None,
                    16,
                ),
            )
            .unwrap();
            assert!(fast.plain_vocabulary.is_some());
            reference.plain_vocabulary = None;
            for end in 0..=sequence.len() {
                let context = ProcessorContext {
                    generated_tokens: &sequence[..end],
                    ..Default::default()
                };
                let actual = fast.mask_owned_for_test(&context, &candidates).unwrap();
                assert_mask_eq!(
                    actual,
                    reference
                        .mask_owned_for_test(&context, &candidates)
                        .unwrap(),
                    "history={:?}",
                    context.generated_tokens
                );
                assert!(
                    actual[*sequence.get(end).unwrap_or(&3) as usize],
                    "history={:?}",
                    context.generated_tokens
                );
                assert!(
                    !actual[14],
                    "raw RFC control bytes cannot enter a JSON string"
                );
            }
        }
    }
}

#[test]
fn json_trailing_strip_checks_unavoidable_tail_and_actual_terminal_decoding() {
    let base = byte_tokenizer(
        true,
        &[
            (4, "\"A\""),
            (5, "<0xC3>"),
            (6, "<0xA9>"),
            (7, "é"),
            (8, "x"),
            (9, "\""),
            (10, "\"A"),
        ],
    );
    for character in ["é", "x"] {
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},
                {"type":"Strip","content":character,"start":0,"stop":1}]});
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let constraint = ContentConstraint::json_schema(
            &tokenizer,
            &json!({"const":"A"}),
            ProjectionKind::Plain,
            "",
            1024,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
                16,
            ),
        )
        .unwrap();
        let candidates = (0..32)
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        let allowed = |history: Vec<u32>| {
            constraint
                .mask_owned_for_test(
                    &ProcessorContext {
                        generated_tokens: &history,
                        ..Default::default()
                    },
                    &candidates,
                )
                .unwrap()
        };
        if character == "é" {
            assert!(allowed(vec![4])[5]);
            let partial = allowed(vec![4, 5]);
            assert!(!partial[3]);
            assert!(partial[6]);
            let full = allowed(vec![4, 5, 6]);
            assert!(full[3]);
            assert!(!full[5]);
            assert!(!full[7]);
            assert!(!full[8]);
        } else {
            let unfinished = allowed(vec![10]);
            assert!(!unfinished[8]);
            assert!(unfinished[9]);
            let complete = allowed(vec![4]);
            assert!(complete[8]);
            assert!(allowed(vec![4, 8])[3]);
            assert!(!allowed(vec![4, 8])[8]);
            let bounded = ContentConstraint::json_schema(
                &tokenizer,
                &json!({"const":"A"}),
                ProjectionKind::Plain,
                "",
                3,
                crate::response_constraint::ConstraintTokens::decoded(
                    vec![3],
                    &Default::default(),
                    None,
                    16,
                ),
            )
            .unwrap();
            let context = ProcessorContext {
                generated_tokens: &[4],
                ..Default::default()
            };
            // A vocabulary preview may need more retained decoder storage
            // than the tiny response buffer; that is an unknown resource
            // refusal, never evidence that every other token is invalid.
            let error = bounded
                .mask_owned_for_test(&context, &candidates)
                .unwrap_err();
            assert!(error.is::<ByteStreamBufferExceeded>(), "{error:#}");
            assert!(crate::decoded_text_control::decoded_text_resource_limit(
                &error
            ));
            assert!(
                bounded
                    .mask_owned_for_test(&context, &candidates[3..4])
                    .unwrap()[0]
            );
            let error = bounded
                .mask_owned_for_test(&context, &candidates[8..9])
                .unwrap_err();
            assert!(error.is::<ResponseBufferExceeded>(), "{error:#}");
            assert!(crate::decoded_text_control::decoded_text_resource_limit(
                &error
            ));
            // Neither refused preview poisoned or consumed the same cursor.
            assert!(
                bounded
                    .mask_owned_for_test(&context, &candidates[3..4])
                    .unwrap()[0]
            );
        }
    }
}

#[test]
fn json_trailing_strip_can_release_a_partial_window_without_inventing_composed_endings() {
    let base = byte_tokenizer(true, &[(4, "0"), (8, "x"), (9, "\""), (10, "\"A")]);
    for (strips, history, allowed_id, expected) in [
        (
            json!([{ "type":"Strip","content":"x","start":0,"stop":1000}]),
            vec![10],
            8,
            false,
        ),
        (
            json!([{ "type":"Strip","content":"\"","start":0,"stop":1000}]),
            vec![10, 9],
            9,
            true,
        ),
        (
            json!([{ "type":"Strip","content":"\"","start":0,"stop":2}]),
            vec![10, 9],
            9,
            true,
        ),
        (
            json!([{ "type":"Strip","content":"x","start":0,"stop":1},{"type":"Strip","content":"\"","start":0,"stop":1}]),
            vec![10, 9],
            8,
            false,
        ),
        (
            json!([{ "type":"Strip","content":"\"","start":0,"stop":1},{"type":"Strip","content":"x","start":0,"stop":1}]),
            vec![10, 9],
            8,
            true,
        ),
    ] {
        let mut value: Value =
            serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
        let mut stages = vec![json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
        stages.extend(strips.as_array().unwrap().iter().cloned());
        value["decoder"] = json!({"type":"Sequence","decoders":stages});
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let constraint = ContentConstraint::json_schema(
            &tokenizer,
            &json!({"const":"A"}),
            ProjectionKind::Plain,
            "",
            4096,
            crate::response_constraint::ConstraintTokens::decoded(
                vec![3],
                &Default::default(),
                None,
                16,
            ),
        )
        .unwrap();
        let candidates = (0..32)
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 3,
            })
            .collect::<Vec<_>>();
        let actual = constraint
            .mask_owned_for_test(
                &ProcessorContext {
                    generated_tokens: &history,
                    ..Default::default()
                },
                &candidates,
            )
            .unwrap();
        assert_eq!(actual[allowed_id], expected, "{strips}");
        if strips.as_array().unwrap().len() == 1 && strips[0]["stop"] == 2 {
            let pending = constraint
                .mask_owned_for_test(
                    &ProcessorContext {
                        generated_tokens: &[10, 9, 9],
                        ..Default::default()
                    },
                    &candidates,
                )
                .unwrap();
            assert!(!pending[3]);
            assert!(pending[9]);
            let final_mask = constraint
                .mask_owned_for_test(
                    &ProcessorContext {
                        generated_tokens: &[10, 9, 9, 9],
                        ..Default::default()
                    },
                    &candidates,
                )
                .unwrap();
            assert!(final_mask[3]);
            let mut decoder = TokenTextDecoder::new(
                crate::tokenization::SpecialTokenHandling::Skip,
                &crate::ProcessorAllocationScope::standalone(
                    GenerateOptions::default().max_constraint_bytes as u64,
                ),
            );
            let mut text = String::new();
            for id in [10, 9, 9, 9] {
                text.push_str(&decoder.step(&tokenizer, id).unwrap());
            }
            text.push_str(&decoder.finish(&tokenizer).unwrap());
            assert_eq!(text, "\"A\"");
        }
    }
}

#[test]
fn json_decoder_panics_report_token_and_configuration_without_unwinding() {
    let base = byte_tokenizer(true, &[(4, " ")]);
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    value["decoder"] = json!({"type":"Sequence","decoders":[
        {"type":"Strip","content":" ","start":0,"stop":100},
        {"type":"ByteFallback"}
    ]});
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(path).unwrap();
    let options = GenerateOptions {
        constraint: Some(GenerateConstraint::Json {
            prefix: String::new(),
        }),
        ..Default::default()
    };
    let error = build_processor_chain(
        &options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .err()
    .unwrap();
    let message = format!("{error:#}");
    assert!(
        message.contains("vocabulary token") && message.contains("tokenizer.decoder"),
        "{message}"
    );
    let mut decoder = TokenTextDecoder::new(
        crate::tokenization::SpecialTokenHandling::Skip,
        &crate::ProcessorAllocationScope::standalone(
            GenerateOptions::default().max_constraint_bytes as u64,
        ),
    );
    let error = decoder.step(&tokenizer, 4).unwrap_err();
    assert!(format!("{error:#}").contains("token 4"));
    assert_eq!(
        decoder.finish(&tokenizer).unwrap(),
        "",
        "a failed token must not contaminate the live decoder's pending terminal state"
    );
}

#[test]
fn plain_json_schema_preserves_composed_byte_fallback_decoder_support() {
    let base = byte_tokenizer(
        true,
        &[(4, "<0xC3>"), (5, "<0xA9>"), (22, "▁\""), (23, "\"")],
    );
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    value["decoder"] = json!({"type":"Sequence","decoders":[
        {"type":"Replace","pattern":{"String":"▁"},"content":" "},
        {"type":"ByteFallback"},{"type":"Fuse"},
        {"type":"Strip","content":" ","start":1,"stop":0}
    ]});
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(path).unwrap();
    let schema = json!({"const":"é"});
    let legacy = crate::logits::LlguidanceConstraint::from_tokenizer(
        crate::logits::GrammarConstraintKind::JsonSchema,
        &schema.to_string(),
        &tokenizer,
        32,
        Some(3),
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    let candidates = (0..32)
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    assert!(
        legacy
            .mask_owned_for_test(
                &ProcessorContext {
                    generated_tokens: &[23],
                    ..Default::default()
                },
                &candidates
            )
            .unwrap()[4]
    );
    let options = GenerateOptions {
        eos_token_id: Some(3),
        constraint: Some(GenerateConstraint::JsonSchema {
            schema: schema.to_string(),
            prefix: String::new(),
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
    for opening in [22u32, 23] {
        assert!(mask(&chain, &[])[opening as usize].is_finite());
        assert!(mask(&chain, &[opening])[4].is_finite());
        assert!(mask(&chain, &[opening, 4])[5].is_finite());
        assert!(mask(&chain, &[opening, 4, 5])[23].is_finite());
        assert!(mask(&chain, &[opening, 4, 5, 23])[3].is_finite());
        assert_eq!(tokenizer.decode(&[opening, 4, 5, 23, 3]).unwrap(), "\"é\"");
    }
    let declared_options = GenerateOptions {
        eos_token_id: Some(3),
        response_projection: Some(
            crate::response_template::ResponseProjection::resolve(
                ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                    "content":{"open":"<c>","close":"<eos>"}
                }}))
                .unwrap(),
                "A<c>".into(),
                4096,
                Some(&tokenizer),
            )
            .unwrap(),
        ),
        constraint: Some(GenerateConstraint::JsonSchema {
            schema: (schema.clone()).to_string(),
            prefix: String::new(),
        }),
        ..Default::default()
    };
    let chain = build_processor_chain(
        &declared_options,
        Some(&tokenizer),
        false,
        None,
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
        None,
        None,
    )
    .unwrap();
    for opening in [22u32, 23] {
        assert!(mask(&chain, &[])[opening as usize].is_finite());
        assert!(mask(&chain, &[opening])[4].is_finite());
        assert!(mask(&chain, &[opening, 4])[5].is_finite());
        assert!(mask(&chain, &[opening, 4, 5])[23].is_finite());
        assert!(!mask(&chain, &[opening, 4, 5])[3].is_finite());
        assert!(mask(&chain, &[opening, 4, 5, 23])[3].is_finite());
    }
}

#[test]
fn plain_json_vocabulary_masks_match_semantic_projection_across_rewinds_and_escapes() {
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
            (17, "<0xFF>"),
            (18, "<0xC0>"),
            (19, "<0x80>"),
            (20, "<0xED>"),
            (21, "<0xA0>"),
            (22, "{"),
            (23, "}"),
            (24, "\"k\":"),
            (25, "123"),
            (26, " \n"),
            (27, "<0xC3>"),
            (28, "<0xA9>"),
            (29, "<0x31>"),
        ],
    );
    let fast = ContentConstraint::json_schema(
        &tokenizer,
        &json!(true),
        ProjectionKind::Plain,
        "",
        4096,
        crate::response_constraint::ConstraintTokens::decoded(
            vec![3],
            &Default::default(),
            None,
            16,
        ),
    )
    .unwrap();
    let mut reference = ContentConstraint::json_schema(
        &tokenizer,
        &json!(true),
        ProjectionKind::Plain,
        "",
        4096,
        crate::response_constraint::ConstraintTokens::decoded(
            vec![3],
            &Default::default(),
            None,
            16,
        ),
    )
    .unwrap();
    assert!(fast.plain_vocabulary.is_some());
    reference.plain_vocabulary = None;
    let candidates = (0..32)
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    for history in [
        vec![],
        vec![25],
        vec![25, 26],
        vec![25, 26, 26],
        vec![22],
        vec![22, 24],
        vec![22, 24, 25],
        vec![22, 24, 25, 23],
        vec![16],
        vec![16, 27],
        vec![16, 27, 28],
        vec![16, 20],
        vec![16, 4, 5, 6, 6, 7],
        vec![16, 4, 5, 6, 6, 7, 8, 16],
        vec![16],
        vec![],
    ] {
        let context = ProcessorContext {
            generated_tokens: &history,
            ..Default::default()
        };
        assert_mask_eq!(
            fast.mask_owned_for_test(&context, &candidates).unwrap(),
            reference
                .mask_owned_for_test(&context, &candidates)
                .unwrap(),
            "{history:?}"
        );
    }
}
