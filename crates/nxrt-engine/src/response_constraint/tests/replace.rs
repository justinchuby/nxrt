use super::*;

#[test]
fn literal_frontier_deduplicates_large_equivalent_vocab_without_losing_distinct_tokens() {
    let base = byte_tokenizer(true, &[(4, "a"), (5, "b"), (6, "z")]);
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    let start = vocab.len();
    for id in start..start + 50000 {
        assert!(vocab.insert(format!("noise_{id}"), json!(id)).is_none());
    }
    value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"Regex":"noise_[0-9]+"},"content":"!"},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"7"}]});
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(path).unwrap();
    let constraint = ContentConstraint::json_schema(
        &tokenizer,
        &json!({"const":7}),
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
    let candidates = [3u32, 4, 5, 6]
        .into_iter()
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    let allows = |mask: &[bool], token_id| {
        mask[candidates
            .iter()
            .position(|candidate| candidate.token_id == token_id)
            .unwrap()]
    };
    let mask = constraint
        .mask_owned_for_test(&ProcessorContext::default(), &candidates)
        .unwrap();
    assert!(allows(&mask, 4));
    assert!(!allows(&mask, 3));
    assert!(!allows(&mask, 6));
    let context = ProcessorContext {
        generated_tokens: &[4],
        ..Default::default()
    };
    let mask = constraint
        .mask_owned_for_test(&context, &candidates)
        .unwrap();
    assert!(allows(&mask, 5));
    assert!(!allows(&mask, 3));
    assert!(!allows(&mask, 4));
    assert!(!allows(&mask, 6));
    let context = ProcessorContext {
        generated_tokens: &[4, 5],
        ..Default::default()
    };
    assert!(
        constraint
            .can_finish(
                &context,
                &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
            )
            .unwrap()
    );
}

#[test]
fn empty_replace_candidate_masks_match_exhaustive_canonical_completion_language() {
    let base = byte_tokenizer(
        true,
        &[(4, "a"), (5, "b"), (6, "c"), (7, "ab"), (8, "a_alt")],
    );
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    // Two different model IDs must remain distinct despite equal decoded
    // continuations: a token-local pre-transform maps a_alt to a.
    value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"a_alt"},"content":"a"},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":"|"}]});
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(path).unwrap();
    let constraint = ContentConstraint::text(
        &tokenizer,
        &crate::config::TextGrammar::Regex(r"\|a\|b\|".into()),
        ProjectionKind::Plain,
        "",
        4096,
        ConstraintTokens::decoded(vec![3], &Default::default(), None, 16),
    )
    .unwrap();
    let ordinary = [4, 5, 6, 7, 8];
    let candidates = [3, 4, 5, 6, 7, 8].map(|token_id| TokenCandidate {
        token_id,
        text: "",
        is_eos: token_id == 3,
    });
    let mut suffixes = vec![vec![]];
    for a in ordinary {
        suffixes.push(vec![a]);
        for b in ordinary {
            suffixes.push(vec![a, b]);
        }
    }
    for history in [vec![], vec![4], vec![8], vec![7], vec![4, 5], vec![8, 5]] {
        let context = ProcessorContext {
            generated_tokens: &history,
            ..Default::default()
        };
        let mask = constraint
            .mask_owned_for_test(&context, &candidates)
            .unwrap();
        for (index, candidate) in candidates.iter().enumerate() {
            let expected = if candidate.is_eos {
                tokenizer.decode(&history).unwrap() == "|a|b|"
            } else {
                suffixes.iter().any(|suffix| {
                    let ids = history
                        .iter()
                        .copied()
                        .chain([candidate.token_id])
                        .chain(suffix.iter().copied())
                        .collect::<Vec<_>>();
                    tokenizer.decode(&ids).unwrap() == "|a|b|"
                })
            };
            assert_eq!(
                mask[index], expected,
                "history={history:?} candidate={}",
                candidate.token_id
            );
        }
        assert_eq!(
            constraint
                .can_finish(
                    &context,
                    &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024)
                )
                .unwrap(),
            tokenizer.decode(&history).unwrap() == "|a|b|"
        );
    }
}

#[test]
fn empty_replace_projected_json_checks_published_content_after_reasoning() {
    let base = byte_tokenizer(true, &[(22, "[/r]7"), (23, "[/r]8")]);
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    value["decoder"] = json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"String":""},"content":" "}]});
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(path).unwrap();
    let mut options = GenerateOptions {
        max_new_tokens: 2,
        max_constraint_bytes: 4096,
        eos_token_id: Some(3),
        constraint: Some(GenerateConstraint::JsonSchema {
            schema: json!({"const":7}).to_string(),
            prefix: String::new(),
        }),
        ..Default::default()
    };
    let template = ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{"reasoning_content":{"open":"[r]","close":" [ / r ] "},"content":{"content_args":{"strip":false}}}})).unwrap();
    project(&mut options, template, "A[r]old", &tokenizer);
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
    assert!(
        initial[22].is_finite(),
        "the published zero-width spaces must still permit JSON 7"
    );
    assert!(
        !initial[23].is_finite(),
        "reasoning projection must not hide invalid JSON 8"
    );
    assert!(mask(&chain, &[22])[3].is_finite());
    assert_eq!(
        mask(&chain, &[]),
        initial,
        "history rewind restores the initial insertion boundary"
    );
}

#[test]
fn retained_contextual_witness_uses_new_caller_authority_and_keeps_previous_hint_on_refusal() {
    use nxrt_memory_api::Tier;
    let first = crate::ProcessorAllocationScope::standalone(64);
    let second = crate::ProcessorAllocationScope::standalone(64);
    let mut witness = ContextualWitness::default();
    witness.set(&[4; 16], &first).unwrap();
    assert_eq!(first.memory_governor().used(Tier::Host), 64);
    assert_eq!(second.memory_governor().used(Tier::Host), 0);
    assert!(witness.set(&[5; 17], &second).is_err());
    assert_eq!(&*witness, &[4; 16]);
    assert_eq!(first.memory_governor().used(Tier::Host), 64);
    assert_eq!(second.memory_governor().used(Tier::Host), 0);
    witness.set(&[5; 8], &second).unwrap();
    assert_eq!(&*witness, &[5; 8]);
    assert_eq!(first.memory_governor().used(Tier::Host), 0);
    assert_eq!(second.memory_governor().used(Tier::Host), 32);
    drop(witness);
    assert_eq!(second.memory_governor().used(Tier::Host), 0);
}

#[test]
fn nonregular_backreference_fifty_thousand_distinct_vocab_uses_default_clock_and_response_budget() {
    let options = GenerateOptions::default();
    assert_eq!(options.max_new_tokens, 128);
    assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
    let base = byte_tokenizer(true, &[(4, "aa"), (5, "b"), (6, "z")]);
    let mut value: Value = serde_json::from_str(&base.inner().to_string(false).unwrap()).unwrap();
    let vocab = value["model"]["vocab"].as_object_mut().unwrap();
    let start = vocab.len();
    for id in start..start + 50000 {
        assert!(vocab.insert(format!("noise_{id}"), json!(id)).is_none());
    }
    value["decoder"] = json!({"type":"Sequence","decoders":[
        {"type":"ByteFallback"},{"type":"Fuse"},
        {"type":"Replace","pattern":{"Regex":r"(a+)\1"},"content":"7"}
    ]});
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(&path).unwrap();
    let original = tokenizers::from_file(&path).unwrap();
    let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
    let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
        &tokenizer, &options, &scope, None,
    )
    .unwrap()
    .unwrap();
    assert!(publication.contract().is_some());
    let constraint = ContentConstraint::json_schema(
        &tokenizer,
        &json!({"const":7}),
        ProjectionKind::Plain,
        "",
        options.max_constraint_bytes,
        ConstraintTokens::decoded(
            vec![3],
            &Default::default(),
            Some(publication),
            options.max_new_tokens,
        ),
    )
    .unwrap();
    let candidates = [3, 4, 5, 6]
        .into_iter()
        .chain((start..start + 50000).map(|id| u32::try_from(id).unwrap()))
        .map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: token_id == 3,
        })
        .collect::<Vec<_>>();
    let context = ProcessorContext::default();
    let mut mask = scope
        .allocate(candidates.len(), crate::ProcessorAllocationRole::Scratch)
        .unwrap();
    let mut prepared = constraint.prepare(&context, &scope).unwrap();
    constraint
        .allowed_next_tokens(
            &context,
            TokenCandidateSource::from_slice(&candidates),
            mask.as_mut_slice(),
            &mut prepared,
        )
        .unwrap();
    for (candidate, allowed) in candidates.iter().zip(mask.iter()) {
        let expected = candidate.token_id == 4;
        // Real EOS is a concrete canonical witness for the accepted token.
        // Every rejected non-EOS candidate has an immutable non-a prefix,
        // which the independent complete decoder keeps before the match.
        assert_eq!(
            original
                .decode(
                    &[candidate.token_id, 3],
                    &tokenizers::DecodeOptions::default()
                )
                .unwrap()
                == "7",
            expected
        );
        assert_eq!(
            *allowed, expected,
            "actual candidate {}",
            candidate.token_id
        );
    }
    assert!(!constraint.can_finish(&context, &scope).unwrap());
    assert!(
        constraint
            .can_finish(
                &ProcessorContext {
                    generated_tokens: &[4],
                    ..Default::default()
                },
                &scope
            )
            .unwrap()
    );
}

#[test]
fn contextual_regular_grammar_masks_fifty_thousand_real_vocab_ids_at_default_token_budget() {
    contextual_fifty_thousand_mask_case(
        crate::GenerateOptions {
            max_constraint_bytes: 4096,
            ..Default::default()
        },
        r"(?:a|b)+",
        8 * 1024 * 1024,
        false,
        0,
        VocabDistribution::DistinctWords,
    );
}

#[test]
fn contextual_regular_grammar_fifty_thousand_vocab_uses_actual_default_response_and_token_budgets()
{
    let options = crate::GenerateOptions::default();
    assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
    assert_eq!(options.max_new_tokens, 128);
    contextual_fifty_thousand_mask_case(
        options,
        r"(?:a|b)+",
        256 * 1024 * 1024,
        false,
        0,
        VocabDistribution::DistinctWords,
    );
}
