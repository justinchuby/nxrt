use super::*;

#[test]
fn prefilled_schema_rejects_unsupported_vocabulary_without_unwinding_the_worker() {
    let error = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::JsonSchema,
        r#"{"type":"object"}"#,
        vec![vec![b'a'; 2048], b"<eos>".to_vec()],
        &[1],
        "{",
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .err()
    .expect("oversized trie chain must be refused");
    assert!(
        error
            .to_string()
            .contains("repair oversized tokenizer pieces"),
        "{error:#}"
    );
}

#[test]
fn json_schema_prefill_accepts_completed_unicode_and_solidus_escapes() {
    let schema = serde_json::json!({"const":"[r]💡/"}).to_string();
    let pieces = vec![b"\"".to_vec(), b"x".to_vec(), b"<eos>".to_vec()];
    let candidates = (0..3)
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 2,
        })
        .collect::<Vec<_>>();
    for (prefix, next) in [
        (r#""\u005br]\ud83d\udca1\/"#, 0),
        (r#""\u005br]\ud83d\udca1\/""#, 2),
    ] {
        let constraint = LlguidanceConstraint::from_token_bytes(
            GrammarConstraintKind::JsonSchema,
            &schema,
            pieces.clone(),
            &[2],
            prefix,
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            4096,
        )
        .unwrap();
        let mask = constraint
            .mask_owned_for_test(&ProcessorContext::default(), &candidates)
            .unwrap();
        assert_eq!(
            mask.iter().position(|allowed| *allowed),
            Some(next),
            "{prefix:?}: {mask:?}"
        );
        assert_eq!(mask.iter().filter(|allowed| **allowed).count(), 1);
    }
    let literal = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::JsonSchema,
        &serde_json::json!({"const":r"\u005b"}).to_string(),
        pieces.clone(),
        &[2],
        r#""\\u005b"#,
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    assert_mask_eq!(
        literal
            .mask_owned_for_test(&ProcessorContext::default(), &candidates)
            .unwrap(),
        [true, false, false]
    );
    let error = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::JsonSchema,
        &schema,
        pieces,
        &[2],
        r#""\udca1"#,
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .err()
    .expect("unpaired low surrogate must be rejected");
    assert!(error.is::<ConstraintPrefixError>());
    assert!(
        format!("{error:#}").contains("invalid JSON string escape at byte 1"),
        "{error:#}"
    );
    assert!(error.chain().count() > 1);
    let whitespace_error = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::JsonSchema,
        &schema,
        vec![b"\"".to_vec(), b"<eos>".to_vec()],
        &[1],
        " \n\"\\udca1",
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .err()
    .expect("invalid Unicode prefix after whitespace must be rejected");
    assert!(
        format!("{whitespace_error:#}").contains("invalid JSON string escape at byte 3"),
        "{whitespace_error:#}"
    );
}

#[test]
fn json_schema_prefill_preserves_escaped_ascii_controls_including_del() {
    for (character, escape) in [
        ('\0', r"\u0000"),
        ('\n', r"\u000a"),
        ('\u{1f}', r"\u001f"),
        ('\u{7f}', r"\u007F"),
    ] {
        let schema = serde_json::json!({"const":character.to_string()}).to_string();
        let prefix = format!("\"{escape}");
        let constraint = LlguidanceConstraint::from_token_bytes(
            GrammarConstraintKind::JsonSchema,
            &schema,
            vec![b"\"".to_vec(), b"<eos>".to_vec()],
            &[1],
            &prefix,
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            4096,
        )
        .unwrap();
        let candidates = [
            TokenCandidate {
                token_id: 0,
                text: "\"",
                is_eos: false,
            },
            TokenCandidate {
                token_id: 1,
                text: "",
                is_eos: true,
            },
        ];
        assert_mask_eq!(
            constraint
                .mask_owned_for_test(&ProcessorContext::default(), &candidates)
                .unwrap(),
            [true, false],
            "{escape}"
        );
    }
}

#[test]
fn json_schema_prefill_accepts_escaped_keys_without_changing_other_grammars() {
    let schema = serde_json::json!({
        "type":"object", "properties":{"n":{"const":1}}, "required":["n"]
    })
    .to_string();
    let control_key_schema = serde_json::json!({
        "type":"object", "properties":{"\n":{"const":1}}, "required":["\n"]
    })
    .to_string();
    let del_key_schema = serde_json::json!({"type":"object","properties":{"\u{7f}":{"const":1}},"required":["\u{7f}"],"additionalProperties":false}).to_string();
    for (kind, grammar, prefix, suffix) in [
        (
            GrammarConstraintKind::JsonSchema,
            schema.as_str(),
            r#"{"\u006e":1"#,
            "}",
        ),
        (
            GrammarConstraintKind::JsonSchema,
            control_key_schema.as_str(),
            r#"{"\u000a":1"#,
            "}",
        ),
        (
            GrammarConstraintKind::JsonSchema,
            del_key_schema.as_str(),
            r#"{"\u007F":1"#,
            "}",
        ),
        (GrammarConstraintKind::Regex, r"\\u005bx", r"\u005b", "x"),
    ] {
        let constraint = LlguidanceConstraint::from_token_bytes(
            kind,
            grammar,
            vec![suffix.as_bytes().to_vec(), b"<eos>".to_vec()],
            &[1],
            prefix,
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            4096,
        )
        .unwrap();
        let candidates = [
            TokenCandidate {
                token_id: 0,
                text: suffix,
                is_eos: false,
            },
            TokenCandidate {
                token_id: 1,
                text: "",
                is_eos: true,
            },
        ];
        assert_mask_eq!(
            constraint
                .mask_owned_for_test(&ProcessorContext::default(), &candidates)
                .unwrap(),
            [true, false]
        );
    }
}

#[test]
fn llguidance_history_replay_matches_fresh_parsers_after_rewinds_and_replacements() {
    fn parser() -> LlguidanceConstraint {
        LlguidanceConstraint::from_token_texts(
            GrammarConstraintKind::Regex,
            "a(b|c)",
            &[
                Some("a".into()),
                Some("b".into()),
                Some("c".into()),
                Some("<eos>".into()),
            ],
            Some(3),
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            4096,
        )
        .unwrap()
    }
    let candidates = (0..4)
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    let shared = parser();
    for tokens in [
        vec![],
        vec![0],
        vec![0, 1],
        vec![0, 1],
        vec![0, 1, 3],
        vec![0, 1, 3],
        vec![0, 2],
        vec![0],
        vec![],
        vec![0, 1],
    ] {
        let context = ProcessorContext {
            generated_tokens: &tokens,
            ..Default::default()
        };
        let expected = parser().mask_owned_for_test(&context, &candidates).unwrap();
        assert_mask_eq!(
            shared.mask_owned_for_test(&context, &candidates).unwrap(),
            expected,
            "history={tokens:?}"
        );
    }
    let error = shared
        .mask_owned_for_test(
            &ProcessorContext {
                generated_tokens: &[0, 0],
                ..Default::default()
            },
            &candidates,
        )
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("commit history token 0 at offset 1"),
        "{error:#}"
    );
    assert!(error.chain().count() > 1);
    let error = shared
        .mask_owned_for_test(
            &ProcessorContext {
                generated_tokens: &[0, 1, 3, 0],
                ..Default::default()
            },
            &candidates,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("continues after the grammar completed"),
        "{error:#}"
    );
    let retry = ProcessorContext {
        generated_tokens: &[0, 2],
        ..Default::default()
    };
    assert_mask_eq!(
        shared.mask_owned_for_test(&retry, &candidates).unwrap(),
        parser().mask_owned_for_test(&retry, &candidates).unwrap()
    );
}

#[test]
fn prefilled_llguidance_replay_preserves_the_original_grammar_prefix() {
    let constraint = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::Regex,
        "a(b|c)",
        vec![
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"<eos>".to_vec(),
        ],
        &[3],
        "a",
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    let candidates = (0..4)
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    for tokens in [vec![], vec![1], vec![], vec![2]] {
        let mask = constraint
            .mask_owned_for_test(
                &ProcessorContext {
                    generated_tokens: &tokens,
                    ..Default::default()
                },
                &candidates,
            )
            .unwrap();
        assert!(!mask[0]);
        assert_eq!(mask[3], !tokens.is_empty());
        if tokens.is_empty() {
            assert!(mask[1] && mask[2]);
        }
    }
}

#[test]
fn llguidance_poisoned_state_reports_an_actionable_error() {
    let constraint = LlguidanceConstraint::from_token_texts(
        GrammarConstraintKind::Regex,
        "a",
        &[Some("a".into())],
        None,
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = constraint.inner.lock().unwrap();
        panic!("inject grammar state poisoning");
    }));
    assert!(panic.is_err());
    let error = constraint
        .mask_owned_for_test(&ProcessorContext::default(), &[])
        .unwrap_err();
    let diagnostic = format!("{error:#}");
    assert!(
        diagnostic.contains("parser lock is poisoned")
            && diagnostic.contains("restart this generation with a fresh grammar state"),
        "{diagnostic}"
    );
}

#[test]
fn lark_suffix_stops_at_first_boundary_even_inside_a_single_token() {
    let grammar = r#"start: reasoning payload
reasoning[suffix="[/r]"]: /(?s:.*)/
payload: %json {"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}
"#;
    let pieces = [
        "thought",
        "[/r]{\"n\":1}",
        "[/r]bad",
        "text[/r]{\"n\":1}",
        "text[/r]bad[/r]{\"n\":1}",
        "<eos>",
        "text[/",
        "r]{\"n\":1}",
        "r]bad[/r]{\"n\":1}",
    ];
    let constraint = LlguidanceConstraint::from_token_texts(
        GrammarConstraintKind::Lark,
        grammar,
        &pieces
            .iter()
            .map(|piece| Some((*piece).into()))
            .collect::<Vec<_>>(),
        Some(5),
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    let candidates = pieces
        .iter()
        .enumerate()
        .map(|(id, text)| TokenCandidate {
            token_id: id as u32,
            text,
            is_eos: id == 5,
        })
        .collect::<Vec<_>>();
    let mask = constraint
        .mask_owned_for_test(&ProcessorContext::default(), &candidates)
        .unwrap();
    assert!(mask[0] && mask[1] && mask[3], "{mask:?}");
    assert!(!mask[2] && !mask[4] && !mask[5], "{mask:?}");
    let mask = constraint
        .mask_owned_for_test(
            &ProcessorContext {
                generated_tokens: &[6],
                ..Default::default()
            },
            &candidates,
        )
        .unwrap();
    assert!(mask[7] && !mask[8], "{mask:?}");
    let mask = constraint
        .mask_owned_for_test(
            &ProcessorContext {
                generated_tokens: &[6, 7],
                ..Default::default()
            },
            &candidates,
        )
        .unwrap();
    assert!(mask[5], "{mask:?}");
}

#[test]
fn lark_suffix_accepts_split_utf8_boundary_bytes_after_reasoning_prefill() {
    let grammar = r#"start: reasoning payload
reasoning[suffix="終"]: /(?s:.*)/
payload: %json {"type":"object","properties":{"n":{"const":1}},"required":["n"],"additionalProperties":false}
"#;
    let constraint = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::Lark,
        grammar,
        vec![
            vec![0xe7, 0xb5],
            b"\x82{\"n\":1}".to_vec(),
            b"\x82bad".to_vec(),
            b"thought".to_vec(),
            b"<eos>".to_vec(),
        ],
        &[4],
        "思考",
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    let candidates = (0..5)
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 4,
        })
        .collect::<Vec<_>>();
    let mask = constraint
        .mask_owned_for_test(&ProcessorContext::default(), &candidates)
        .unwrap();
    assert!(mask[0] && !mask[4], "{mask:?}");
    let mask = constraint
        .mask_owned_for_test(
            &ProcessorContext {
                generated_tokens: &[0],
                ..Default::default()
            },
            &candidates,
        )
        .unwrap();
    assert!(mask[1] && !mask[2], "{mask:?}");
    let context = ProcessorContext {
        generated_tokens: &[0, 1],
        ..Default::default()
    };
    let mask = constraint
        .mask_owned_for_test(&context, &candidates)
        .unwrap();
    assert!(mask[4], "{mask:?}");
    assert_mask_eq!(
        constraint
            .mask_owned_for_test(&context, &candidates)
            .unwrap(),
        mask
    );
    let rewind = constraint
        .mask_owned_for_test(&ProcessorContext::default(), &candidates)
        .unwrap();
    assert!(rewind[0] && !rewind[4], "{rewind:?}");
}

#[test]
fn llguidance_direct_logit_mask_matches_allowed_next_tokens_across_words_stops_and_tail() {
    // 75-token vocabulary spanning 2 full 32-bit words + 11-bit partial
    // word, plus 7 extra trailing logit slots beyond `sampled_vocab_size`.
    let mut token_bytes: Vec<Vec<u8>> = (0..74)
        .map(|i| match i {
            0 => b"{".to_vec(),
            35 => b"\"ok\":1}".to_vec(),
            70 => b"\"ok\":2}".to_vec(),
            _ => format!("bad_{i}").into_bytes(),
        })
        .collect();
    let eos_id = 74u32;
    token_bytes.push(b"<eos>".to_vec());
    let vocab_len = token_bytes.len();
    let logits_len = vocab_len + 7;

    let schema = r#"{"type":"object","properties":{"ok":{"type":"integer"}},"required":["ok"],"additionalProperties":false}"#;
    let scope = crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024);

    let build_pair = || {
        let direct = LlguidanceConstraint::from_token_bytes(
            GrammarConstraintKind::JsonSchema,
            schema,
            token_bytes.clone(),
            &[eos_id],
            "",
            &scope,
            64,
        )
        .unwrap();
        let reference = LlguidanceConstraint::from_token_bytes(
            GrammarConstraintKind::JsonSchema,
            schema,
            token_bytes.clone(),
            &[eos_id],
            "",
            &scope,
            64,
        )
        .unwrap();
        (direct, reference)
    };

    let (mut direct, mut reference) = build_pair();
    // Exercise both standard mode and completion_only_eos mode across
    // initial, mid-parse, and stop/accepting states.
    for completion_only in [false, true] {
        if completion_only {
            direct.completion_only_eos = Some(vec![eos_id]);
            reference.completion_only_eos = Some(vec![eos_id]);
        }
        for history in [&[][..], &[0][..], &[0, 35][..]] {
            let context = ProcessorContext {
                generated_tokens: history,
                ..Default::default()
            };
            let base_logits: Vec<f32> = (0..logits_len).map(|i| (i as f32) * 0.25 - 5.0).collect();

            let mut direct_logits = base_logits.clone();
            let mut prep_direct = direct.prepare(&context, &scope).unwrap();
            assert!(direct.supports_direct_logit_mask());
            direct
                .apply_to_logits(&mut direct_logits, &context, &[eos_id], &mut prep_direct)
                .unwrap();

            let texts: Vec<Option<String>> = vec![None; logits_len];
            let eos_ids = [eos_id];
            let candidates =
                TokenCandidateSource::vocabulary(&texts, &eos_ids, logits_len).unwrap();
            let mut allowed = vec![false; logits_len];
            let mut prep_ref = reference.prepare(&context, &scope).unwrap();
            reference
                .allowed_next_tokens(&context, candidates, &mut allowed, &mut prep_ref)
                .unwrap();
            let mut ref_logits = base_logits;
            for (logit, &ok) in ref_logits.iter_mut().zip(&allowed) {
                if !ok {
                    *logit = f32::NEG_INFINITY;
                }
            }
            assert_eq!(
                direct_logits
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                ref_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "direct bitmask diverged for completion_only={completion_only} history={history:?}"
            );
        }
    }

    // Standalone ConstraintProcessor must reject mismatched prepared width
    // on the direct-mask path before mutating logits.
    let (standalone, _) = build_pair();
    let processor =
        ConstraintProcessor::new(Box::new(standalone), vec![None; logits_len], vec![eos_id]);
    let ctx = ProcessorContext::default();
    let mut ws = processor.prepare(logits_len, &ctx, &scope).unwrap();
    let mut wrong_width = vec![1.5f32; logits_len - 1];
    let err = processor
        .process(&mut wrong_width, &ctx, &mut ws)
        .expect_err("mismatched prepared logits width must fail");
    assert!(err.to_string().contains("prepared for"), "{err:#}");
    assert_eq!(wrong_width, vec![1.5f32; logits_len - 1]);
}
