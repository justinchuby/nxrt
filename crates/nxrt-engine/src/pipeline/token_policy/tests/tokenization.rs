use super::*;

#[test]
fn fixed_output_domain_excludes_dense_and_sparse_input_only_literal_witnesses_but_dynamic_keeps_admitted_future_width()
-> anyhow::Result<()> {
    use serde_json::json;
    for input_only_id in [7, 12] {
        let (_root, tokenizer) = output_domain_tokenizer(input_only_id);
        assert_eq!(tokenizer.encode("b")?, [input_only_id]);
        assert_eq!(tokenizer.decode(&[input_only_id])?, "b");
        assert_eq!(
            crate::tokenization::token_pieces(&tokenizer, &[input_only_id])?,
            [b"b".to_vec()],
            "ordinary WordLevel/Fuse token piece queries keep real input-only IDs"
        );
        let options = GenerateOptions {
            greedy: true,
            max_new_tokens: 2,
            max_constraint_bytes: 4096,
            eos_token_ids: vec![3],
            constraint: Some(GenerateConstraint::JsonSchema {
                schema: json!({"const":7}).to_string(),
                prefix: String::new(),
            }),
            ..Default::default()
        };
        let mut fixed = PreparedTokenPolicy::prepare_selection(
            &options,
            &[input_only_id],
            &tokenizer,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
            None,
            SelectionVocabulary::fixed(7)?,
        )?;
        assert_eq!(fixed.prompt.as_slice(), [input_only_id]);
        let mut actual_row = vec![-20.; 7];
        actual_row[4] = 20.;
        let error=fixed.process_target(&actual_row).err().expect("a cannot become7 without a model-generatable b; input-only IDs are not future witnesses");
        assert!(
            fixed.state.generated_tokens.is_empty(),
            "rejected target row must not enter accepted history: {error:#}"
        );
        assert_eq!(
            tokenizer.encode("b")?,
            [input_only_id],
            "rejecting an output must not crop the input tokenizer"
        );
        if input_only_id == 7 {
            let mut dynamic = PreparedTokenPolicy::prepare_selection(
                &options,
                &[7],
                &tokenizer,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                None,
                SelectionVocabulary::dynamic(8)?,
            )?;
            assert_eq!(
                tokenizer.decode(&[4, 7])?,
                "7",
                "independent tokenizer language witness a→b"
            );
            let contract = crate::byte_stream::ByteStreamContract::resolve_output(
                &tokenizer,
                &Default::default(),
            )?
            .context("actual literal decoder contract")?;
            let mut stream = contract.new_state();
            let mut emitted = Vec::new();
            for id in [4usize, 7] {
                emitted.extend_from_slice(
                    stream
                        .step(&contract.pieces[id], contract.kinds[id], 4096)?
                        .as_ref(),
                );
            }
            emitted.extend(stream.finish(4096)?);
            assert_eq!(
                emitted, b"7",
                "actual streaming contract must match the independent tokenizer witness"
            );
            let first = dynamic
                .process_target(&actual_row)
                .context("dynamic initial row7 with admitted future8 and witness4→7")?;
            assert_eq!(
                first.greedy_token(),
                4,
                "current seven-entry row does not narrow the admitted dynamic future maximum8"
            );
            dynamic.commit_accepted(first, 4, &tokenizer)?;
            let mut later_row = vec![-20.; 8];
            later_row[7] = 20.;
            let second = dynamic
                .process_target(&later_row)
                .context("dynamic successor row8 after accepted a4")?;
            assert_eq!(second.greedy_token(), 7);
            dynamic.commit_accepted(second, 7, &tokenizer)?;
            assert_eq!(dynamic.state.generated_tokens.as_slice(), [4, 7]);
            assert_eq!(dynamic.state.generated_text.as_str(), "7");
        }
    }
    Ok(())
}

#[test]
fn raw_model_token_grammar_cannot_name_input_only_ids_outside_admitted_output_domain()
-> anyhow::Result<()> {
    for input_only_id in [7, 12] {
        let (_root, tokenizer) = output_domain_tokenizer(input_only_id);
        assert_eq!(tokenizer.encode("b")?, [input_only_id]);
        for constraint in [
            GenerateConstraint::RawLark {
                grammar: format!("start: <[{input_only_id}]>"),
            },
            GenerateConstraint::Gbnf {
                grammar: format!("root ::= <[{input_only_id}]>"),
                activation: None,
            },
        ] {
            let result = PreparedTokenPolicy::prepare_selection(
                &GenerateOptions {
                    constraint: Some(constraint),
                    max_new_tokens: 2,
                    max_constraint_bytes: 4096,
                    eos_token_ids: vec![3],
                    ..Default::default()
                },
                &[input_only_id],
                &tokenizer,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                None,
                SelectionVocabulary::fixed(7)?,
            );
            let error = result.err().expect(
                "model-token references bind sampled output IDs, not input-only tokenizer IDs",
            );
            let message = format!("{error:#}");
            assert!(
                message.contains(&input_only_id.to_string()),
                "name the rejected model token: {message}"
            );
        }
    }
    Ok(())
}

#[test]
fn multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority() {
    multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority() {
    multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority_for_backend(
        EngineDecodeBackend::Ort,
    );
}
