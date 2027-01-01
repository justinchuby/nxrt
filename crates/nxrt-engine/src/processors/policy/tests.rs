use super::*;
use serde_json::json;

fn bind(sampling: Value, request: SelectionRequest) -> Result<TokenSelector> {
    bind_vocab(sampling, request, json!({"a":0,"b":1,"end":3}))
}
fn bind_vocab(sampling: Value, request: SelectionRequest, vocab: Value) -> Result<TokenSelector> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tokenizer.json");
    std::fs::write(
        &path,
        json!({"version":"1.0","model":{"type":"WordLevel","vocab":vocab,"unk_token":"a"}})
            .to_string(),
    )?;
    let tokenizer = Tokenizer::from_file(path)?;
    let view = serde_json::from_value(
        json!({"program":"logits","contract":"pkg.nxrt.text.generate@1","parameters":{"vocab_size":4,"stop_ids":[3],"sampling":sampling}}),
    )?;
    TokenSelector::bind(
        "reply",
        &view,
        &tokenizer,
        request,
        crate::ProcessorAllocationScope::standalone(1 << 24),
    )
}
fn selector(policy: Value) -> Result<TokenSelector> {
    bind(policy, SelectionRequest::default())
}

#[test]
fn sparse_ties_stops_and_mandatory_bans() -> Result<()> {
    let mut greedy = selector(json!({"select":"greedy"}))?;
    assert!(!greedy.borrows_scores());
    let context = ProcessorContext::default();
    assert_eq!(greedy.select(&mut [1., 1., 99., 1.], &context)?, (0, false));
    assert_eq!(
        greedy.select(&mut [1., 1., f32::NAN, 2.], &context)?,
        (3, true)
    );
    assert!(
        greedy
            .select(&mut [1., f32::NAN, 1., 1.], &context)
            .is_err()
    );
    assert!(greedy.select(&mut [1.; 3], &context).is_err());
    let mut banned = bind(
        json!({"select":"greedy"}),
        SelectionRequest {
            logit_bias: [(0, crate::logits::LogitBias::Ban)].into(),
            sampling: Some(json!({"select":"categorical","stages":[{"top_k":1}]})),
            ..Default::default()
        },
    )?;
    assert_eq!(
        banned.select(&mut [99., 1., 99., 0.], &context)?,
        (1, false)
    );
    Ok(())
}

#[test]
fn order_repetition_and_disabled_transforms_change_the_actual_row() -> Result<()> {
    let process = |stages: Value| -> Result<[f32; 4]> {
        let mut sampler = selector(json!({"select":"categorical","stages":stages,"seed":42}))?;
        let mut row = [2., 1., 100., 0.];
        sampler.select(&mut row, &ProcessorContext::default())?;
        Ok(row)
    };
    assert!(process(json!([{"temperature":2},{"top_p":0.6}]))?[1].is_finite());
    assert!(process(json!([{"top_p":0.6},{"temperature":2}]))?[1].is_infinite());
    assert_eq!(
        process(json!([{"temperature":2},{"temperature":0.5}]))?,
        process(json!([]))?
    );
    assert_eq!(
        process(json!([{"top_k":0},{"top_p":1},{"infill":false}]))?,
        process(json!([]))?
    );
    Ok(())
}

#[test]
fn requests_replace_defaults_and_replay_independently() -> Result<()> {
    let mut first = bind(
        json!({"select":"greedy"}),
        SelectionRequest {
            sampling: Some(json!({"select":"categorical","seed":5})),
            seed: Some(32),
            ..Default::default()
        },
    )?;
    let mut second = selector(json!({"select":"categorical","seed":32}))?;
    let mut ids = std::collections::BTreeSet::new();
    for _ in 0..32 {
        let draw = |s: &mut TokenSelector| s.select(&mut [1.; 4], &ProcessorContext::default());
        let selected = draw(&mut first)?;
        assert_eq!(selected, draw(&mut second)?);
        ids.insert(selected.0);
    }
    assert_eq!(ids, [0, 1, 3].into());
    Ok(())
}

#[test]
fn rejects_incompatible_and_unknown_controls_before_sampling() {
    for policy in [
        json!({"select":"greedy","stages":[{"top_k":1}]}),
        json!({"select":"categorical","stages":[{"top_k":1,"min_p":0.1}]}),
        json!({"select":"categorical","stages":[{"temperature":-1}]}),
        json!({"select":"categorical","stages":[{"unsupported":true}]}),
        json!({"select":"categorical","stages":vec![json!({"top_k":0});65]}),
        json!({"select":"greedy","adaptive_p":{"target":0.2,"decay":0.9}}),
        json!({"select":"mirostat","mirostat":{"version":1,"tau":5,"eta":0.1},"stages":[{"top_p":0.8}]}),
        json!({"select":"mirostat"}),
        json!({"select":"greedy","extra":1}),
    ] {
        let error = selector(policy.clone())
            .err()
            .unwrap_or_else(|| panic!("accepted {policy}"));
        let message = format!("{error:#}");
        assert!(
            message.contains("reply") && message.contains("sampling"),
            "{message}"
        );
    }
}

#[test]
fn history_and_adaptive_policies_execute_on_real_rows() -> Result<()> {
    let mut history = selector(
        json!({"select":"greedy","stages":[{"penalties":{"repetition":2,"presence":0,"frequency":0}}]}),
    )?;
    let context = ProcessorContext {
        prompt_tokens: &[0],
        ..Default::default()
    };
    assert_eq!(
        history.select(&mut [3., 2., 99., 1.], &context)?,
        (1, false)
    );
    for policy in [
        json!({"select":"categorical","seed":4,"stages":[{"temperature":{"value":1,"range":0.1,"exponent":1}},{"top_n_sigma":2},{"typ_p":0.95}],"adaptive_p":{"target":0.5,"decay":0.9}}),
        json!({"select":"mirostat","seed":4,"mirostat":{"version":1,"tau":4,"eta":0.1}}),
        json!({"select":"mirostat","seed":4,"mirostat":{"version":2,"tau":4,"eta":0.1},"stages":[{"temperature":0.8}]}),
    ] {
        let mut sampler = selector(policy)?;
        let mut generated = vec![];
        for step in 0..4 {
            let context = ProcessorContext {
                step,
                generated_tokens: &generated,
                ..Default::default()
            };
            let (id, _) = sampler.select(&mut [2., 1., 99., 0.], &context)?;
            assert_ne!(id, 2);
            generated.push(id);
        }
    }
    Ok(())
}

#[test]
fn grammar_precedes_optional_filters() -> Result<()> {
    let mut selector = bind(
        json!({"select":"categorical","stages":[{"top_k":1}]}),
        SelectionRequest {
            constraint: Some(GenerateConstraint::Regex {
                pattern: "b".into(),
                prefix: String::new(),
            }),
            ..Default::default()
        },
    )?;
    assert_eq!(
        selector.select(&mut [9., 1., 99., 8.], &ProcessorContext::default())?,
        (1, false)
    );
    Ok(())
}

#[test]
fn workflow_sampling_json_replays_the_three_token_mobile_fixture() -> Result<()> {
    for bad in [b"null".as_slice(), b"[]", b"{", b"\xff"] {
        assert!(SelectionRequest::from_sampling_json(bad).is_err());
    }
    let tokenizer=Tokenizer::from_json_bytes(br#"{"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"a":0,"k":1,"?":2},"unk_token":"?"}}"#,"text.json")?;
    let view = serde_json::from_value(
        json!({"program":"step","contract":"pkg.nxrt.text.generate@1","parameters":{"vocab_size":3,"stop_ids":[],"sampling":{"select":"greedy"}}}),
    )?;
    let run = |request| -> Result<Vec<u32>> {
        let mut selector = TokenSelector::bind(
            "generate",
            &view,
            &tokenizer,
            request,
            crate::ProcessorAllocationScope::standalone(1 << 22),
        )?;
        let mut ids = Vec::new();
        for step in 0..4 {
            let (token, stop) = selector.select(
                &mut [0., 1., 0.],
                &ProcessorContext {
                    prompt_tokens: &[0],
                    generated_tokens: &ids,
                    generated_text: "",
                    step,
                },
            )?;
            assert!(!stop);
            ids.push(token);
        }
        Ok(ids)
    };
    let sample = SelectionRequest::from_sampling_json(
        br#"{"select":"categorical","seed":42,"stages":[{"top_k":3},{"temperature":4.0}]}"#,
    )?;
    assert_eq!(run(sample.clone())?, [0, 1, 0, 1]);
    assert_eq!(run(sample)?, [0, 1, 0, 1]);
    assert!(
        run(SelectionRequest::from_sampling_json(
            br#"{"select":"greedy","stages":[{"top_k":2}]}"#
        )?)
        .is_err()
    );
    assert_eq!(run(Default::default())?, [1, 1, 1, 1]);
    Ok(())
}

#[test]
fn program_stop_is_a_boundary_even_when_its_spelling_is_visible() -> Result<()> {
    for pattern in ["b", "bend"] {
        let mut selector = bind(
            json!({"select":"greedy"}),
            SelectionRequest {
                constraint: Some(GenerateConstraint::Regex {
                    pattern: pattern.into(),
                    prefix: String::new(),
                }),
                ..Default::default()
            },
        )?;
        let mut scores = [1., 2., 0., 10.];
        assert_eq!(
            selector.select(&mut scores, &ProcessorContext::default())?,
            (1, false)
        );
        let result = selector.select(
            &mut [1., 2., 0., 10.],
            &ProcessorContext {
                step: 1,
                generated_tokens: &[1],
                generated_text: "b",
                ..Default::default()
            },
        );
        if pattern == "b" {
            assert_eq!(result?, (3, true));
        } else {
            assert!(result.is_err());
        }
    }
    Ok(())
}

#[test]
fn borrowed_greedy_matches_processed_dense_rows() -> Result<()> {
    let dense = |policy, request| bind_vocab(policy, request, json!({"a":0,"b":1,"c":2,"end":3}));
    let mut greedy = dense(json!({"select":"greedy"}), SelectionRequest::default())?;
    assert!(greedy.borrows_scores());
    for mut row in [[0., 1., 1., 0.], [-2., -3., -1., 0.], [-0., 0., 0., 0.]] {
        assert_eq!(
            greedy.select_borrowed(&row)?,
            greedy.select(&mut row, &ProcessorContext::default())?
        );
    }
    assert!(greedy.select_borrowed(&[0., 1., 2., f32::NAN]).is_err());
    assert!(greedy.select_borrowed(&[0.; 3]).is_err());
    assert!(!dense(json!({"select":"categorical"}), SelectionRequest::default())?.borrows_scores());
    assert!(
        !dense(
            json!({"select":"greedy"}),
            SelectionRequest {
                logit_bias: [(0, crate::logits::LogitBias::Ban)].into(),
                ..Default::default()
            }
        )?
        .borrows_scores()
    );
    Ok(())
}
