use super::*;

#[test]
fn grammar_backend_extent_refuses_huge_compact_domains_before_dense_expansion() -> anyhow::Result<()>
{
    use nxrt_memory_api::Tier;
    let ids = nxrt_model_io::TokenIdInventory::from_ids([2, 40, 200]);
    let mut rows = crate::tokenization::TokenRows::new(
        ids,
        vec![b"unknown".to_vec(), b"forty".to_vec(), b"input".to_vec()],
    )?;
    rows.truncate(u32::MAX as usize);
    let scope = ProcessorAllocationScope::standalone(1);
    let before = crate::tokenization::token_rows_dense_expansions();
    let error = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::Lark,
        "start: <[40]>",
        rows,
        &[],
        "",
        &scope,
        1,
    )
    .err()
    .expect("24-bit backend refusal precedes any huge dense header table");
    assert!(format!("{error:#}").contains("24-bit"));
    assert_eq!(crate::tokenization::token_rows_dense_expansions(), before);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    let tokenizer = nxrt_model_io::Tokenizer::from_json_bytes(
        &serde_json::to_vec(
            &serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"WordLevel","vocab":{"unknown":2,"forty":40,"input":200},"unk_token":"unknown"}}),
        )?,
        "huge explicit grammar domain with compact3IDs",
    )?;
    let error = LlguidanceConstraint::from_tokenizer(
        GrammarConstraintKind::Lark,
        "start: <[40]>",
        &tokenizer,
        u32::MAX as usize,
        None,
        &scope,
        1,
    )
    .err()
    .expect("public tokenizer constructor rejects capacity before projection");
    assert!(format!("{error:#}").contains("24-bit"));
    assert_eq!(crate::tokenization::token_rows_dense_expansions(), before);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    assert!(
        toktrie_hf_tokenizers::validate_toktrie_extent(
            toktrie_hf_tokenizers::TOKTRIE_TOKEN_CAPACITY,
            1
        )
        .is_err()
    );
    let width = toktrie_hf_tokenizers::TOKTRIE_TOKEN_CAPACITY;
    let mut rows = crate::tokenization::TokenRows::new(
        nxrt_model_io::TokenIdInventory::from_ids([2]),
        vec![b"unknown".to_vec()],
    )?;
    rows.truncate(width);
    let error = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::Lark,
        "start: <[2]>",
        rows,
        &[],
        "prefix",
        &scope,
        1,
    )
    .err()
    .expect("actual prefix and synthetic EOF must be counted before expansion");
    assert!(format!("{error:#}").contains("recognizer"));
    assert_eq!(crate::tokenization::token_rows_dense_expansions(), before);
    assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    Ok(())
}

#[test]
fn infill_end_role_does_not_guess_a_special_token_type() {
    let tokenizer = nxrt_model_io::Tokenizer::from_file(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
    )
    .unwrap();
    let contract = InfillContract::new(&tokenizer, vec![5], 5).unwrap();
    assert_eq!(contract.pieces[contract.positions[&5]], b"world");
}

#[test]
fn infill_ordinary_ending_bytes_participate_in_prefix_merging() {
    let contract = infill_fixture(&[b"ab", b"a"], vec![1], 1);
    let mut logits = vec![0.99_f32.ln(), 0.01_f32.ln()];
    let mut set = SamplingCandidates::new(&logits, &test_scope()).unwrap();
    InfillProcessor { contract }
        .process_with_candidates_for_test(&mut logits, &ProcessorContext::default(), &mut set)
        .unwrap();
    assert_eq!(set.indices(), [0, 1]);
    assert_eq!(
        logits[1],
        f32::NEG_INFINITY,
        "ordinary EOS prefix merges into the higher-probability continuation"
    );
    assert_eq!(logits[0], 0.99_f32.ln());
}

#[test]
fn infill_identity_contracts_match_compacting_and_mask_only_counts() {
    fn filters() -> Vec<Box<dyn LogitProcessor>> {
        vec![
            Box::new(TopKProcessor { top_k: 2 }),
            Box::new(TopKProcessor { top_k: 0 }),
            Box::new(TopKTopPProcessor {
                top_k: 2,
                top_p: 0.7,
            }),
            Box::new(TopKTopPProcessor {
                top_k: 0,
                top_p: 0.7,
            }),
            Box::new(TopPProcessor { top_p: 0.8 }),
            Box::new(TopPProcessor { top_p: 1.0 }),
            Box::new(MinPProcessor { min_p: 0.2 }),
            Box::new(TopAProcessor { top_a: 0.7 }),
            Box::new(TypicalPProcessor { typical_p: 0.7 }),
            Box::new(XtcProcessor::new(1.0, 0.2, Some(11))),
        ]
    }
    for (counted, identified) in filters().into_iter().zip(filters()) {
        let original = vec![0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), f32::NEG_INFINITY];
        let mut old = original.clone();
        let mut new = original.clone();
        let expected = counted
            .process_with_candidate_count_for_test(&mut old, &ProcessorContext::default(), 4)
            .unwrap();
        let mut set = SamplingCandidates::new(&original, &test_scope()).unwrap();
        identified
            .process_with_candidates_for_test(&mut new, &ProcessorContext::default(), &mut set)
            .unwrap();
        assert_eq!(set.len(), expected, "{}", identified.name());
        assert_eq!(new, old, "{}", identified.name());
    }
    struct MissingIdentity;
    impl LogitProcessor for MissingIdentity {
        fn process(
            &self,
            _: &mut [f32],
            _: &ProcessorContext,
            _workspace: &mut ProcessorWorkspace,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        fn name(&self) -> &str {
            "missing_identity"
        }
        fn needs_candidate_identity(&self) -> bool {
            true
        }
        fn process_with_candidate_count(
            &self,
            _: &mut [f32],
            _: &ProcessorContext,
            count: usize,
            _workspace: &mut ProcessorWorkspace,
        ) -> anyhow::Result<usize> {
            Ok(count - 1)
        }
    }
    let mut chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
        1024 * 1024 * 1024,
    ));
    chain.add(Box::new(MissingIdentity));
    let error = format!(
        "{:#}",
        chain
            .process(&mut [0.0, 1.0], &ProcessorContext::default())
            .unwrap_err()
    );
    assert!(
        error.contains("missing_identity") && error.contains("identity contract"),
        "{error}"
    );
}

#[test]
fn infill_prefix_index_matches_rank_ordered_reference_with_byte_fragments() {
    let contract = infill_fixture(
        &[
            b"a",
            b"ab",
            b"abc",
            b"abd",
            b"b",
            b"a",
            &[0xc3],
            &[0xc3, 0xa9],
            &[0xff],
            &[0xff, b'x'],
            b"",
            b"",
        ],
        vec![10, 11],
        10,
    );
    let mut rng = ChaCha12Rng::seed_from_u64(191);
    for case in 0..160 {
        let mut original: Vec<f32> = (0..12).map(|_| rng.random_range(-4..=4) as f32).collect();
        original[10] = if case % 4 == 0 { 1.0 } else { -20.0 };
        original[11] = -25.0;
        if case % 3 == 0 {
            original[3] = f32::NEG_INFINITY;
            original[8] = f32::NEG_INFINITY;
        }
        let mut expected = original.clone();
        let mut actual = original.clone();
        let mut expected_set = SamplingCandidates::new(&original, &test_scope()).unwrap();
        let mut actual_set = SamplingCandidates::new(&original, &test_scope()).unwrap();
        reference_infill(&contract, &mut expected, &mut expected_set).unwrap();
        InfillProcessor {
            contract: contract.clone(),
        }
        .process_with_candidates_for_test(
            &mut actual,
            &ProcessorContext::default(),
            &mut actual_set,
        )
        .unwrap();
        expected_set.indices.as_mut_slice()[..expected_set.length].sort_unstable();
        actual_set.indices.as_mut_slice()[..actual_set.length].sort_unstable();
        assert_eq!(actual_set.indices(), expected_set.indices(), "case {case}");
        assert_eq!(actual, expected, "case {case}");
    }
}

#[test]
fn infill_fallback_prefers_declared_eot_and_preserves_mandatory_masks() {
    let contract = infill_fixture(
        &[b"a", b"b", b"c", b"d", b"e", b"f", b"", b""],
        vec![6, 7],
        7,
    );
    let original = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -20.0, -20.0];
    let mut candidates = SamplingCandidates::new(&original, &test_scope()).unwrap();
    let mut logits = original.clone();
    TopKProcessor { top_k: 6 }
        .process_with_candidates_for_test(
            &mut logits,
            &ProcessorContext::default(),
            &mut candidates,
        )
        .unwrap();
    assert!(!candidates.indices().contains(&7));
    InfillProcessor {
        contract: contract.clone(),
    }
    .process_with_candidates_for_test(&mut logits, &ProcessorContext::default(), &mut candidates)
    .unwrap();
    assert_eq!(candidates.indices(), [7]);
    assert_eq!(logits[7], 1.0);
    assert!(logits[..7].iter().all(|v| *v == f32::NEG_INFINITY));
    let mut logits = original;
    logits[7] = f32::NEG_INFINITY;
    let mut candidates = SamplingCandidates::new(&logits, &test_scope()).unwrap();
    TopKProcessor { top_k: 6 }
        .process_with_candidates_for_test(
            &mut logits,
            &ProcessorContext::default(),
            &mut candidates,
        )
        .unwrap();
    let error = InfillProcessor { contract }
        .process_with_candidates_for_test(
            &mut logits,
            &ProcessorContext::default(),
            &mut candidates,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("mandatory") && error.contains("7"),
        "{error}"
    );
}
