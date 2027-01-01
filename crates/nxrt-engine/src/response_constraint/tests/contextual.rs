use super::*;

#[test]
fn contextual_word_boundary_grammar_fifty_thousand_vocab_has_positive_negative_and_eos_controls_at_defaults()
 {
    let options = crate::GenerateOptions::default();
    assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
    assert_eq!(options.max_new_tokens, 128);
    contextual_fifty_thousand_mask_case(
        options,
        r"\b(?:a|b)+\b",
        256 * 1024 * 1024,
        false,
        0,
        VocabDistribution::DistinctWords,
    );
}

#[test]
fn contextual_plain_fuse_grammar_fifty_thousand_vocab_uses_defaults_and_keeps_hex_as_text() {
    let options = crate::GenerateOptions::default();
    assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
    assert_eq!(options.max_new_tokens, 128);
    contextual_fifty_thousand_mask_case(
        options,
        r"(?:a|b)+",
        256 * 1024 * 1024,
        true,
        0,
        VocabDistribution::DistinctWords,
    );
}

#[test]
fn contextual_plain_fuse_strip_fifty_thousand_vocab_rejects_only_undefined_eos_at_defaults() {
    let options = crate::GenerateOptions::default();
    assert_eq!(options.max_new_tokens, 128);
    assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
    contextual_fifty_thousand_mask_case(
        options,
        r"(?:a|b)+",
        256 * 1024 * 1024,
        true,
        1,
        VocabDistribution::DistinctWords,
    );
}

#[test]
fn contextual_word_boundary_fifty_thousand_single_scalar_vocab_uses_default_budgets() {
    let options = crate::GenerateOptions::default();
    assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
    assert_eq!(options.max_new_tokens, 128);
    contextual_fifty_thousand_mask_case(
        options,
        r"\b(?:a|b)+\b",
        256 * 1024 * 1024,
        false,
        0,
        VocabDistribution::SingleScalar,
    );
}

#[test]
fn contextual_word_boundary_fifty_thousand_shared_prefix_vocab_uses_default_budgets() {
    let options = crate::GenerateOptions::default();
    assert_eq!(options.max_constraint_bytes, 4 * 1024 * 1024);
    assert_eq!(options.max_new_tokens, 128);
    contextual_fifty_thousand_mask_case(
        options,
        r"\b(?:a|b)+\b",
        256 * 1024 * 1024,
        false,
        0,
        VocabDistribution::SharedWordPrefix,
    );
}

#[test]
fn contextual_masks_match_canonical_terminal_exhaustive_actual_vocab_and_clock() {
    fn sequences(
        alphabet: &[u32],
        remaining: usize,
        output: &mut Vec<Vec<u32>>,
        current: &mut Vec<u32>,
    ) {
        output.push(current.clone());
        if remaining == 0 {
            return;
        }
        for &id in alphabet {
            current.push(id);
            sequences(alphabet, remaining - 1, output, current);
            current.pop();
        }
    }
    let ordinary = [1, 2, 3, 4, 5, 6];
    let mut histories = Vec::new();
    sequences(&ordinary, 2, &mut histories, &mut Vec::new());
    for (pattern, replacement, target, strip) in [
        ("^a+", "X", "X", false),
        ("a$", "X", "X", false),
        ("(?=a)a", "X", "X", false),
        (r"(a)\1", "X", "X", false),
        ("(?<=a)b", "X", "aX", false),
        ("(?:a|b)+", "X", "X", false),
        (r"\b(?:a|é)+\b", "X", "X", false),
        (r"a\Z", "X", "X", false),
        ("(?:)", "X", "XaX", false),
        ("(?<=a+)b", "X", "aX", false),
        ("a++a", "X", "a", false),
        ("a+", "$1é", "$1é", false),
        ("a$", "X", "X", true),
    ] {
        let mut decoders = vec![
            json!({"type":"ByteFallback"}),
            json!({"type":"Fuse"}),
            json!({"type":"Replace","pattern":{"Regex":pattern},"content":replacement}),
        ];
        if strip {
            decoders.push(json!({"type":"Strip","content":"\n","start":1,"stop":0}));
        }
        let value = json!({
            "version":"1.0","truncation":null,"padding":null,
            "added_tokens":[{"id":0,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
            "normalizer":null,"pre_tokenizer":null,"post_processor":null,
            "decoder":{"type":"Sequence","decoders":decoders},
            "model":{"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":true,"ignore_merges":false,"vocab":{"<eos>":0,"<unk>":1,"a":2,"b":3,"<0xC3>":4,"<0xA9>":5,"\n":6},"merges":[]}
        });
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let tokenizer = Tokenizer::from_file(&path).unwrap();
        let original =
            crate::tokenization::sparse_inventory_tests::sparse_decoder_reference(&path).unwrap();
        assert_eq!(
            tokenizer.inner().get_vocab_size(true),
            7,
            "all real vocabulary ids must participate in continuation witnesses"
        );
        let options = GenerateOptions {
            max_new_tokens: 3,
            max_constraint_bytes: 256,
            // Output-language size and native regex workspace are separate
            // limits. This exhaustive semantic fixture needs room for the
            // simultaneous decoder/matcher backing on every platform.
            admission: crate::DecoderAdmissionPolicy {
                max_decoder_workspace_bytes: Some(64 * 1024),
                ..Default::default()
            },
            eos_token_id: Some(0),
            ..Default::default()
        };
        let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
        let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer, &options, &scope, None,
        )
        .unwrap()
        .unwrap();
        let constraint = ContentConstraint::text(
            &tokenizer,
            &crate::config::TextGrammar::Regex(regex_syntax::escape(target)),
            ProjectionKind::Plain,
            "",
            options.max_constraint_bytes,
            ConstraintTokens::decoded(
                vec![0],
                &Default::default(),
                Some(publication),
                options.max_new_tokens,
            ),
        )
        .unwrap();
        let candidates = (0..7)
            .map(|token_id| TokenCandidate {
                token_id,
                text: "",
                is_eos: token_id == 0,
            })
            .collect::<Vec<_>>();
        let oracle_can_finish = |prefix: &[u32]| {
            let mut suffixes = Vec::new();
            sequences(
                &ordinary,
                options.max_new_tokens - prefix.len(),
                &mut suffixes,
                &mut Vec::new(),
            );
            suffixes.into_iter().any(|suffix| {
                let ids = prefix.iter().copied().chain(suffix).collect::<Vec<_>>();
                original
                    .decode(&ids, &tokenizers::DecodeOptions::default())
                    .unwrap()
                    == target
            })
        };
        let mut positive = 0;
        let mut negative = 0;
        let mut rejected_histories = 0;
        let mut initial_mask: Option<Vec<bool>> = None;
        for history in &histories {
            let context = ProcessorContext {
                generated_tokens: history,
                ..Default::default()
            };
            let mut mask = scope
                .allocate(candidates.len(), crate::ProcessorAllocationRole::Scratch)
                .unwrap();
            let mut prepared = constraint.prepare(&context, &scope).unwrap();
            let result = constraint.allowed_next_tokens(
                &context,
                TokenCandidateSource::from_slice(&candidates),
                mask.as_mut_slice(),
                &mut prepared,
            );
            if !oracle_can_finish(history) {
                let error=result.expect_err("an independently impossible history must be explicitly rejected, never treated as an admitted prefix");
                assert!(
                    format!("{error:#}").contains("response content history token"),
                    "wrong refusal for {history:?}: {error:#}"
                );
                rejected_histories += 1;
                // The same constraint must recover to the independently
                // checked initial mask after an invalid external history.
                drop(prepared); // The rejected operation no longer owns retry scratch.
                let empty = ProcessorContext::default();
                let mut recovered = constraint.prepare(&empty, &scope).unwrap();
                constraint
                    .allowed_next_tokens(
                        &empty,
                        TokenCandidateSource::from_slice(&candidates),
                        mask.as_mut_slice(),
                        &mut recovered,
                    )
                    .unwrap();
                assert_eq!(
                    mask.as_slice(),
                    initial_mask.as_ref().unwrap().as_slice(),
                    "invalid history must not poison the next valid operation"
                );
                continue;
            }
            result.unwrap();
            if history.is_empty() {
                initial_mask = Some(mask.as_slice().to_vec());
            }
            for (candidate, &actual) in candidates.iter().zip(mask.as_slice()) {
                let expected = if candidate.is_eos {
                    original
                        .decode(history, &tokenizers::DecodeOptions::default())
                        .unwrap()
                        == target
                } else {
                    let prefix = history
                        .iter()
                        .copied()
                        .chain([candidate.token_id])
                        .collect::<Vec<_>>();
                    oracle_can_finish(&prefix)
                };
                if expected {
                    positive += 1;
                } else {
                    negative += 1;
                }
                assert_eq!(
                    actual, expected,
                    "pattern={pattern:?} replacement={replacement:?} strip={strip} history={history:?} candidate={}",
                    candidate.token_id
                );
            }
            assert_eq!(
                constraint.can_finish(&context, &scope).unwrap(),
                original
                    .decode(history, &tokenizers::DecodeOptions::default())
                    .unwrap()
                    == target,
                "real EOF, pattern={pattern:?} history={history:?}"
            );
        }
        assert!(
            rejected_histories > 0,
            "exercise independently impossible history refusal and recovery"
        );
        assert!(
            positive > 0 && negative > 0,
            "both independent positive and negative masks must be exercised for {pattern:?}"
        );
    }
}

#[test]
fn streaming_terminal_authority_preserves_long_piece_language_and_candidate_order() {
    let long = "a".repeat(256);
    let (_directory, tokenizer, original) = contextual_test_tokenizer(
        json!([{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"^a+"},"content":"7"}]),
        &long,
    );
    let options = GenerateOptions {
        max_new_tokens: 8,
        max_constraint_bytes: 128,
        eos_token_id: Some(3),
        ..Default::default()
    };
    let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
    let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
        &tokenizer, &options, &scope, None,
    )
    .unwrap()
    .unwrap();
    let plan = publication.contextual().unwrap();
    assert_eq!(
        plan.limits().stage_bytes,
        1024,
        "pin the old false materialization boundary rather than enlarging it to pass"
    );
    assert!(publication.contract().is_some());
    let history = [6, 6, 6];
    for next in [4, 6] {
        let complete = history.into_iter().chain([next, 5]).collect::<Vec<_>>();
        let expected = original
            .decode(&complete, &tokenizers::DecodeOptions::default())
            .unwrap();
        assert_eq!(expected, "7X");
        assert_eq!(
            plan.decode(
                &complete,
                &plan.operation_budget(crate::decoded_text_control::probe())
            )
            .unwrap(),
            expected
        );
        let mut publisher =
            crate::tokenization::TokenTextDecoder::prepared(&tokenizer, &options, &scope).unwrap();
        let mut text = String::new();
        for id in complete {
            text.push_str(&publisher.step(&tokenizer, id).unwrap());
        }
        text.push_str(&publisher.finish(&tokenizer).unwrap());
        assert_eq!(text, expected);
    }
    let constraint = ContentConstraint::text(
        &tokenizer,
        &crate::config::TextGrammar::Regex("7X".into()),
        ProjectionKind::Plain,
        "",
        options.max_constraint_bytes,
        ConstraintTokens::decoded(
            vec![3],
            &Default::default(),
            Some(publication.clone()),
            options.max_new_tokens,
        ),
    )
    .unwrap();
    let context = ProcessorContext {
        generated_tokens: &history,
        ..Default::default()
    };
    for ids in [[4, 6], [6, 4]] {
        let candidates = ids.map(|token_id| TokenCandidate {
            token_id,
            text: "",
            is_eos: false,
        });
        let mut prepared = constraint.prepare(&context, &scope).unwrap();
        let mut mask = [false; 2];
        constraint
            .allowed_next_tokens(
                &context,
                TokenCandidateSource::from_slice(&candidates),
                &mut mask,
                &mut prepared,
            )
            .unwrap();
        assert_eq!(
            mask,
            [true, true],
            "both original-canonical completions remain legal regardless of cache insertion order"
        );
    }
    let finished = [6, 6, 6, 6, 5];
    assert_eq!(
        original
            .decode(&finished, &tokenizers::DecodeOptions::default())
            .unwrap(),
        "7X"
    );
    assert!(
        constraint
            .can_finish(
                &ProcessorContext {
                    generated_tokens: &finished,
                    ..Default::default()
                },
                &scope
            )
            .unwrap()
    );
}

#[test]
fn fallback_workspace_refusal_is_typed_unknown_and_larger_workspace_retries_same_language() {
    let long = "a".repeat(256);
    let (_directory, tokenizer, original) = contextual_test_tokenizer(
        json!([{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"a+"},"content":"7"},{"type":"WordPiece","prefix":"##","cleanup":false}]),
        &long,
    );
    assert_eq!(
        original
            .decode(&[6, 3], &tokenizers::DecodeOptions::default())
            .unwrap(),
        "7"
    );
    let scope = crate::ProcessorAllocationScope::standalone(256 * 1024 * 1024);
    let options = GenerateOptions {
        max_new_tokens: 2,
        max_constraint_bytes: 128,
        admission: crate::DecoderAdmissionPolicy {
            max_decoder_workspace_bytes: Some(64),
            ..Default::default()
        },
        eos_token_id: Some(3),
        ..Default::default()
    };
    let source = [TokenCandidate {
        token_id: 6,
        text: "",
        is_eos: false,
    }];
    for capacity in [64, 512] {
        let mut options = options.clone();
        options.admission.max_decoder_workspace_bytes = Some(capacity);
        assert_eq!(
            options.max_constraint_bytes, 128,
            "workspace retry must not change final output or grammar contract"
        );
        let publication = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer, &options, &scope, None,
        )
        .unwrap()
        .unwrap();
        assert!(
            publication.contract().is_none(),
            "exercise the real non-streaming canonical chain, never substitute a stream proof"
        );
        let constraint = ContentConstraint::text(
            &tokenizer,
            &crate::config::TextGrammar::Regex("7".into()),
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
        let context = ProcessorContext::default();
        let mut prepared = constraint.prepare(&context, &scope).unwrap();
        let mut mask = [false];
        let result = constraint.allowed_next_tokens(
            &context,
            TokenCandidateSource::from_slice(&source),
            &mut mask,
            &mut prepared,
        );
        if capacity == 64 {
            let error=result.expect_err("insufficient materialization capacity must not become Ok(false) language rejection");
            assert!(
                error.is::<crate::contextual_decoder::DecoderResourceExceeded>(),
                "{error:#}"
            );
            assert!(format!("{error:#}").contains("max_decoder_workspace_bytes"));
            assert!(crate::decoded_text_resource_limit(&error));
            let error = crate::ProcessorConfigurationError::classify(error);
            assert!(
                !error.is::<crate::ProcessorConfigurationError>(),
                "valid decoder syntax does not become invalid configuration when workspace is scarce"
            );
            let mut retry = constraint.prepare(&context, &scope).unwrap();
            let error = constraint
                .allowed_next_tokens(
                    &context,
                    TokenCandidateSource::from_slice(&source),
                    &mut mask,
                    &mut retry,
                )
                .expect_err(
                    "failed preview must remain retryable with the same explicit resource refusal",
                );
            assert!(error.is::<crate::contextual_decoder::DecoderResourceExceeded>());
        } else {
            result.unwrap();
            assert_eq!(mask, [true]);
            assert!(
                constraint
                    .can_finish(
                        &ProcessorContext {
                            generated_tokens: &[6],
                            ..Default::default()
                        },
                        &scope
                    )
                    .unwrap()
            );
        }
    }
}
