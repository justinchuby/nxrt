use super::*;

#[test]
fn dry_penalty_grows_for_longer_repeated_suffix() {
    let mut logits = vec![0.0; 10];
    DryProcessor {
        multiplier: 2.0,
        base: 1.5,
        allowed_length: 2,
        sequence_breakers: vec![],
        window: None,
    }
    .process_for_test(&mut logits, &context(&[1, 2, 3, 4], &[1, 2, 3]))
    .unwrap();
    assert_eq!(logits[4], -3.0);
}

#[test]
fn dry_sequence_breaker_resets_suffix_matching() {
    let prompt_tokens = vec![1, 9, 2, 3];
    let generated_tokens = vec![1, 9, 2];
    let mut unbroken = vec![0.0; 10];
    DryProcessor {
        multiplier: 2.0,
        base: 1.5,
        allowed_length: 2,
        sequence_breakers: vec![],
        window: None,
    }
    .process_for_test(&mut unbroken, &context(&prompt_tokens, &generated_tokens))
    .unwrap();
    assert_eq!(unbroken[3], -3.0);

    let mut broken = vec![0.0; 10];
    DryProcessor {
        multiplier: 2.0,
        base: 1.5,
        allowed_length: 2,
        sequence_breakers: vec![vec![9]],
        window: None,
    }
    .process_for_test(&mut broken, &context(&prompt_tokens, &generated_tokens))
    .unwrap();
    assert!(broken.iter().all(|logit| *logit == 0.0));
}

#[test]
fn dry_multi_token_breakers_preserve_partial_matches_and_honor_history_window() {
    let mut processor = DryProcessor {
        multiplier: 2.0,
        base: 1.5,
        allowed_length: 2,
        sequence_breakers: vec![vec![9, 8]],
        window: None,
    };
    let history = vec![1, 9, 2, 3, 1, 9, 2];
    let mut logits = vec![0.0; 10];
    processor
        .process_for_test(&mut logits, &context(&history, &[]))
        .unwrap();
    assert_eq!(logits[3], -3.0);
    processor.window = Some(4);
    let mut logits = vec![0.0; 10];
    processor
        .process_for_test(&mut logits, &context(&history, &[]))
        .unwrap();
    assert!(logits.iter().all(|value| *value == 0.0));
    processor.window = None;
    processor
        .process_for_test(&mut logits, &context(&[1, 9, 8, 2, 3, 1, 9, 8, 2], &[]))
        .unwrap();
    assert!(logits.iter().all(|value| *value == 0.0));
}

#[test]
fn dry_zero_multiplier_is_noop() {
    let mut logits = vec![1.0; 4];
    let original = logits.clone();
    DryProcessor {
        multiplier: 0.0,
        base: 1.75,
        allowed_length: 2,
        sequence_breakers: vec![],
        window: None,
    }
    .process_for_test(&mut logits, &context(&[1, 2, 3], &[1, 2]))
    .unwrap();
    assert_eq!(logits, original);
}

#[test]
fn xtc_probability_one_keeps_exact_expected_set() {
    let processor = XtcProcessor::new(1.0, 0.25, Some(7));
    let mut logits = vec![0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert_eq!(logits[0], f32::NEG_INFINITY);
    assert!(logits[1].is_finite());
    assert!(logits[2].is_finite());
    assert_eq!(
        logits
            .iter()
            .enumerate()
            .filter_map(|(index, logit)| logit.is_finite().then_some(index))
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn xtc_threshold_zero_never_admits_masked_tokens_or_masks_every_valid_token() {
    let processor = XtcProcessor::new(1.0, 0.0, Some(7));
    let mut logits = vec![0.7_f32.ln(), 0.3_f32.ln(), f32::NEG_INFINITY];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();

    assert_eq!(logits[0], f32::NEG_INFINITY);
    assert!(logits[1].is_finite());
    assert_eq!(logits[2], f32::NEG_INFINITY);
    assert_eq!(logits.iter().filter(|logit| logit.is_finite()).count(), 1);
}

#[test]
fn xtc_excludes_probability_exactly_at_threshold() {
    let processor_logits = vec![0.4_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), 0.1_f32.ln()];
    let threshold = reference_probabilities(&processor_logits).expect("valid distribution")[2];
    let processor = XtcProcessor::new(1.0, threshold, Some(7));
    let mut logits = processor_logits;
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();

    assert_eq!(logits[0], f32::NEG_INFINITY);
    assert!(logits[1].is_finite());
    assert!(logits[2].is_finite(), "the boundary token is excluded");
    assert!(logits[3].is_finite());
}

#[test]
fn xtc_probability_zero_is_noop() {
    let original = vec![2.0, 1.0];
    let mut disabled = original.clone();
    XtcProcessor::new(0.0, 0.1, Some(7))
        .process_for_test(&mut disabled, &ProcessorContext::default())
        .unwrap();
    assert_eq!(disabled, original);
}

#[test]
fn xtc_one_token_above_threshold_is_noop() {
    let original = vec![0.8_f32.ln(), 0.15_f32.ln(), 0.05_f32.ln()];
    let mut logits = original.clone();
    XtcProcessor::new(1.0, 0.5, Some(7))
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert_eq!(logits, original);
}

#[test]
fn xtc_uses_seeded_reproducible_probability_draws() {
    let left = XtcProcessor::new(0.5, 0.2, Some(99));
    let right = XtcProcessor::new(0.5, 0.2, Some(99));
    let run = |processor: &XtcProcessor| {
        (0..32)
            .map(|_| {
                let mut logits = vec![0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
                processor
                    .process_for_test(&mut logits, &ProcessorContext::default())
                    .unwrap();
                logits
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(run(&left), run(&right));
}

#[test]
fn dynamic_temperature_resolves_entropy_interval_and_exponent() {
    let processor = TemperatureProcessor {
        temperature: 1.0,
        dynamic: Some(crate::config::DynamicTemperatureConfig {
            range: 0.5,
            exponent: 2.0,
        }),
    };
    let logits = [0.75_f32.ln(), 0.25_f32.ln()];
    let entropy = -0.75_f32 * 0.75_f32.ln() - 0.25_f32 * 0.25_f32.ln();
    let expected = 0.5 + (entropy / 2_f32.ln()).powi(2);
    let scope = test_scope();
    let context = ProcessorContext::default();
    let mut workspace = processor.prepare(logits.len(), &context, &scope).unwrap();
    assert!(
        (processor
            .resolved_temperature(&logits, logits.len(), &mut workspace)
            .unwrap()
            - expected)
            .abs()
            < 1e-6
    );
    let mut scaled = logits;
    processor
        .process_for_test(&mut scaled, &ProcessorContext::default())
        .unwrap();
    for (actual, original) in scaled.into_iter().zip(logits) {
        assert!((actual - original / expected).abs() < 1e-6);
    }
    let mut workspace = processor.prepare(2, &context, &scope).unwrap();
    assert!(
        (processor
            .resolved_temperature(&[3.0, 3.0], 2, &mut workspace)
            .unwrap()
            - 1.5)
            .abs()
            < 1e-6
    );
    let mut workspace = processor.prepare(2, &context, &scope).unwrap();
    assert_eq!(
        processor
            .resolved_temperature(&[0.0, -1000.0], 2, &mut workspace)
            .unwrap(),
        0.5
    );
}

#[test]
fn dynamic_temperature_handles_zero_entropy_exclusions_and_single_candidate() {
    let mut processor = TemperatureProcessor {
        temperature: 0.5,
        dynamic: Some(crate::config::DynamicTemperatureConfig {
            range: 1.0,
            exponent: 1.0,
        }),
    };
    let mut logits = [0.0, -1000.0, f32::NEG_INFINITY];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert_eq!(logits, [0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
    let mut single = [7.0];
    processor
        .process_for_test(&mut single, &ProcessorContext::default())
        .unwrap();
    assert_eq!(single, [7.0]);
    let scope = test_scope();
    let context = ProcessorContext::default();
    processor.dynamic.as_mut().unwrap().exponent = 0.0;
    let mut workspace = processor.prepare(2, &context, &scope).unwrap();
    assert_eq!(
        processor
            .resolved_temperature(&[0.0, -1000.0], 2, &mut workspace)
            .unwrap(),
        1.5
    );
    processor.dynamic.as_mut().unwrap().range = 0.0;
    let mut workspace = processor.prepare(2, &context, &scope).unwrap();
    assert_eq!(
        processor
            .resolved_temperature(&[0.0, -1000.0], 2, &mut workspace)
            .unwrap(),
        0.5
    );
}

#[test]
fn temperature_zero_keeps_lowest_id_for_signed_zero_and_infinite_ties() {
    let processor = TemperatureProcessor {
        temperature: 0.0,
        dynamic: None,
    };
    for mut logits in [
        vec![-0.0, 0.0],
        vec![f32::INFINITY, 1.0],
        vec![f32::INFINITY, f32::INFINITY],
    ] {
        let expected = crate::sampling::sample_greedy(&logits);
        processor
            .process_for_test(&mut logits, &ProcessorContext::default())
            .unwrap();
        assert_eq!(crate::sampling::sample_greedy(&logits), expected);
    }
}

#[test]
fn temperature_scales_logits() {
    let processor = TemperatureProcessor {
        temperature: 2.0,
        dynamic: None,
    };
    let mut logits = vec![2.0, -4.0];
    processor
        .process_for_test(&mut logits, &ProcessorContext::default())
        .unwrap();
    assert_eq!(logits, vec![1.0, -2.0]);
}

#[test]
fn stop_sequence_signals_token_suffix_and_text_suffix() {
    let processor = StopSequenceProcessor::new(vec![
        StopSequence::Tokens(vec![2, 3]),
        StopSequence::Text("END".to_string()),
    ]);
    let token_context = ProcessorContext {
        generated_tokens: &[1, 2, 3],
        ..Default::default()
    };
    assert_eq!(
        processor.signal(&token_context),
        Some(ProcessorSignal::StopSequence { index: 0 })
    );

    let text_context = ProcessorContext {
        generated_text: "hello END",
        ..Default::default()
    };
    assert_eq!(
        processor.signal(&text_context),
        Some(ProcessorSignal::StopSequence { index: 1 })
    );
}

#[test]
fn stop_sequence_selects_the_earliest_occurrence_inside_a_fragment() {
    let processor = StopSequenceProcessor::new(vec![
        StopSequence::Text("LATE".into()),
        StopSequence::Text("END".into()),
        StopSequence::Text("END".into()),
        StopSequence::Text(String::new()),
        StopSequence::Tokens(vec![]),
    ]);
    let context = ProcessorContext {
        generated_text: "🙂 ENDtail LATE",
        step: 1,
        ..Default::default()
    };
    for _ in 0..2 {
        assert_eq!(
            processor.signal(&context),
            Some(ProcessorSignal::StopSequence { index: 1 })
        );
    }
    let boundary = text_stop_boundary(
        context.generated_text,
        ["LATE", "END"].into_iter().enumerate(),
    );
    assert_eq!(boundary.matched_sequence, Some(1));
    assert_eq!(&context.generated_text[..boundary.visible_bytes], "🙂 ");
}

#[test]
fn stop_sequence_scans_utf8_overlap_and_resets_with_a_new_context() {
    let processor = StopSequenceProcessor::new(vec![StopSequence::Text("Xé".into())]);
    let mut context = ProcessorContext {
        generated_text: "🙂X",
        ..Default::default()
    };
    assert_eq!(processor.signal(&context), None);
    context.generated_text = "🙂Xétail";
    context.step = 1;
    assert_eq!(
        processor.signal(&context),
        Some(ProcessorSignal::StopSequence { index: 0 })
    );
    context.generated_text = "Xétail";
    context.step = 0;
    assert_eq!(
        processor.signal(&context),
        Some(ProcessorSignal::StopSequence { index: 0 })
    );
    assert_eq!(
        first_text_stop("Xétail", ["Xé"].into_iter().enumerate(), 0),
        Some((0, 0))
    );
}

#[test]
fn prefilled_schema_consumes_exact_bytes_and_keeps_virtual_token_out_of_model_candidates() {
    let bytes = vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"\"a\":".to_vec(),
        b"1".to_vec(),
        b"true".to_vec(),
        b"<eos>".to_vec(),
    ];
    let schema = r#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#;
    for prefix in ["{", " {\"a\":"] {
        let constraint = LlguidanceConstraint::from_token_bytes(
            GrammarConstraintKind::JsonSchema,
            schema,
            bytes.clone(),
            &[5],
            prefix,
            &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
            4096,
        )
        .unwrap();
        let candidates = bytes
            .iter()
            .enumerate()
            .map(|(id, bytes)| TokenCandidate {
                token_id: id as u32,
                text: std::str::from_utf8(bytes).unwrap(),
                is_eos: id == 5,
            })
            .collect::<Vec<_>>();
        let mask = constraint
            .mask_owned_for_test(&ProcessorContext::default(), &candidates)
            .unwrap();
        assert_eq!(mask.len(), bytes.len());
        assert!(
            !mask[1],
            "cannot close an incomplete required property: {mask:?}"
        );
        assert!(!mask[4], "integer schema cannot accept true: {mask:?}");
        assert!(!mask[5]);
        if prefix == "{" {
            assert!(mask[2], "{mask:?}");
        } else {
            assert!(mask[3], "{mask:?}");
        }
    }
    let error = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::JsonSchema,
        schema,
        bytes,
        &[5],
        "{\"b\":",
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .err()
    .expect("undeclared property prefix must fail");
    assert!(error.downcast_ref::<ConstraintPrefixError>().is_some());
    assert!(
        error.chain().count() > 1,
        "preserve the underlying parser cause"
    );
}

#[test]
fn prefilled_schema_chunks_long_utf8_and_does_not_reserve_ordinary_zero_without_eos() {
    let prefix = format!("\"{}", "é".repeat(1024));
    let constraint = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::JsonSchema,
        r#"{"type":"string"}"#,
        vec![b"\"".to_vec(), b"x".to_vec()],
        &[],
        &prefix,
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    let candidates = vec![
        TokenCandidate {
            token_id: 0,
            text: "\"",
            is_eos: false,
        },
        TokenCandidate {
            token_id: 1,
            text: "x",
            is_eos: false,
        },
    ];
    let mask = constraint
        .mask_owned_for_test(&ProcessorContext::default(), &candidates)
        .unwrap();
    assert_eq!(mask.len(), 2);
    assert!(
        mask[0],
        "ordinary token 0 must be allowed to close the string: {mask:?}"
    );
    assert!(mask[1], "{mask:?}");
}

#[test]
fn prefilled_schema_recognizes_every_declared_ending() {
    let constraint = LlguidanceConstraint::from_token_bytes(
        GrammarConstraintKind::JsonSchema,
        r#"{"type":"integer"}"#,
        vec![b"1".to_vec(), b"<eos>".to_vec(), b"<eot>".to_vec()],
        &[1, 2],
        "1",
        &crate::ProcessorAllocationScope::standalone(8 * 1024 * 1024),
        4096,
    )
    .unwrap();
    let candidates = (0..4)
        .map(|id| TokenCandidate {
            token_id: id,
            text: "",
            is_eos: id == 1 || id == 2,
        })
        .collect::<Vec<_>>();
    let mask = constraint
        .mask_owned_for_test(&ProcessorContext::default(), &candidates)
        .unwrap();
    assert!(
        !mask[3],
        "grammar-only prefix must stay masked even with a padded model-logit candidate: {mask:?}"
    );
    assert!(
        mask[1] && mask[2],
        "all declared endings must be available after a complete value: {mask:?}"
    );
}
