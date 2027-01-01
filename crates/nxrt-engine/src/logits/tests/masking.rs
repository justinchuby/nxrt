use super::*;

#[test]
fn constraint_processor_preserves_parser_failures_before_touching_logits() {
    let processor = ConstraintProcessor::new(Box::new(FailingMask), vec![Some("a".into())], vec![]);
    let mut logits = vec![2.0];
    let error = processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap_err();
    assert!(error.is::<MaskFailure>());
    assert!(
        error.to_string().contains("failing_boundary") && error.to_string().contains("offset 0")
    );
    assert_eq!(logits, vec![2.0]);
}

#[test]
fn constraint_processor_rejects_malformed_mask_dimensions() {
    let processor =
        ConstraintProcessor::new(Box::new(MalformedMask), vec![Some("a".into())], vec![]);
    let mut logits = vec![2.0];
    let scope = test_scope();
    let mut workspace = ProcessorWorkspace::allocate(&scope, &[], &[], &[0], &[]).unwrap();
    let error = processor
        .process(&mut logits, &ProcessorContext::default(), &mut workspace)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("mask has 0 entries for 1 candidate logits"),
        "{error:#}"
    );
    assert_eq!(logits, vec![2.0]);
}

#[test]
fn json_continuation_prefix_controls_initial_and_complete_masks() {
    assert!(
        validate_json_prefix("not JSON")
            .unwrap_err()
            .to_string()
            .contains("valid partial JSON")
    );
    let processor = json_processor(json_token_texts(), 14, "{\"a\":");
    let mut logits = vec![0.0; json_token_texts().len()];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert!(logits[5].is_finite()); // 1 may complete the pending value.
    assert_eq!(logits[6], f32::NEG_INFINITY); // } cannot omit that value.
    assert_eq!(logits[14], f32::NEG_INFINITY);
    let mut logits = vec![0.0; json_token_texts().len()];
    processor
        .process_for_test(
            &mut logits,
            &ProcessorContext {
                generated_text: "1}",
                generated_tokens: &[5, 6],
                ..Default::default()
            },
        )
        .unwrap();
    assert!(logits[14].is_finite());
    assert_eq!(logits[1], f32::NEG_INFINITY);
}

#[test]
fn grammar_has_no_finite_candidate_returns_an_actionable_error_before_selection() {
    let processor = json_processor(vec![Some("word".into()), Some("<eos>".into())], 1, "");
    let error = processor
        .process_for_test(&mut [1.0, 2.0], &ProcessorContext::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("json_constraint")
            && error.contains("no finite selectable token")
            && error.contains("offset 0")
            && error.contains("tokenizer vocabulary"),
        "{error}"
    );
}

#[test]
fn json_constraint_masks_invalid_tokens_and_allows_eos_only_when_complete() {
    let processor = json_processor(json_token_texts(), 14, "");

    let mut logits = vec![0.0; json_token_texts().len()];
    logits[6] = 10.0;
    logits[1] = 1.0;
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert_eq!(logits[6], f32::NEG_INFINITY);
    assert!(logits[1].is_finite());
    assert_eq!(logits[14], f32::NEG_INFINITY);

    let complete_context = ProcessorContext {
        generated_text: "{\"a\":1}",
        generated_tokens: &[1, 2, 3, 4, 5, 6],
        ..Default::default()
    };
    let mut complete_logits = vec![0.0; json_token_texts().len()];
    processor
        .process_for_test(&mut complete_logits, &complete_context)
        .unwrap();
    assert!(complete_logits[14].is_finite());
    assert_eq!(complete_logits[1], f32::NEG_INFINITY);
}

#[test]
fn json_constraint_generates_parseable_balanced_json_values() {
    for script in [
        vec![1, 2, 3, 4, 5, 6, 14],
        vec![7, 8, 9, 10, 11, 14],
        vec![12, 14],
        vec![13, 14],
    ] {
        let text = generate_scripted_json(&script, 14);
        assert!(
            serde_json::from_str::<serde_json::Value>(&text).is_ok(),
            "{text}"
        );
    }
}

#[test]
fn json_schema_constraint_generates_schema_valid_objects() -> anyhow::Result<()> {
    let schema = r#"{
            "type": "object",
            "properties": {
                "name": { "type": "string" },
                "age": { "type": "integer" }
            },
            "required": ["name", "age"],
            "additionalProperties": false
        }"#;

    for _ in 0..4 {
        let text = generate_scripted_grammar(
            GrammarConstraintKind::JsonSchema,
            schema,
            &[1, 2, 3, 4, 5, 6, 3, 7, 8, 9],
            9,
        )?;
        let value: serde_json::Value = serde_json::from_str(&text)?;
        assert_eq!(value["name"].as_str(), Some("bob"));
        assert_eq!(value["age"].as_i64(), Some(42));
        assert_eq!(value.as_object().map(|object| object.len()), Some(2));
    }

    Ok(())
}

#[test]
fn regex_constraint_forces_matching_output() -> anyhow::Result<()> {
    let text = generate_scripted_grammar(
        GrammarConstraintKind::Regex,
        "[A-Z]{2}[0-9]{2}",
        &[12, 13, 15, 16, 9],
        9,
    )?;
    assert_eq!(text, "AB12");
    Ok(())
}

#[test]
fn unconstrained_logits_are_unaffected() {
    let context = ProcessorContext::default();
    let mut logits = vec![10.0, 1.0];
    assert_eq!(sample_greedy(&logits), 0);

    let chain = ProcessorChain::new(crate::ProcessorAllocationScope::standalone(
        1024 * 1024 * 1024,
    ));
    chain.process(&mut logits, &context).unwrap();

    assert_eq!(sample_greedy(&logits), 0);
    assert_eq!(logits, vec![10.0, 1.0]);
}

#[test]
fn processor_chain_builder_registers_custom_processors_and_constraints() {
    let context = ProcessorContext::default();
    let chain = ProcessorChain::builder(crate::ProcessorAllocationScope::standalone(
        1024 * 1024 * 1024,
    ))
    .register_processor(Box::new(ForceTokenProcessor { token_id: 2 }))
    .register_constraint(
        Box::new(EvenTokenConstraint),
        vec![
            Some("0".into()),
            Some("1".into()),
            Some("2".into()),
            Some("3".into()),
        ],
        Vec::new(),
    )
    .build();
    let mut logits = vec![1.0, 1.0, 1.0, 1.0];

    chain.process(&mut logits, &context).unwrap();

    assert_eq!(
        logits,
        vec![f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, f32::NEG_INFINITY]
    );
    assert_eq!(chain.names(), vec!["force_token", "even_token_constraint"]);
}
