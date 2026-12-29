//! Use only public application and Engine APIs. No access to KV internals.
use nxrt_context_compaction::{
    Budget, CallbackError, Piece, Retention, Segment, Source, UnchangedSpan, compact,
};
use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, GenerateResult,
    LogprobSource, NativeDecodeDevice, SessionPromptMode, SessionVersionConflict,
};

fn engine() -> Result<Engine, CallbackError> {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    Ok(Engine::from_dir(
        &root,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )?)
}

// Checked-in tiny decoder vocabulary. Compare distributions even when
// different histories happen to produce the same greedy token.
const VOCAB: usize = 32;

fn assert_matches_fresh(actual: &GenerateResult, fresh: &GenerateResult) {
    assert_eq!(actual.token_ids, fresh.token_ids);
    let scores = |result: &GenerateResult| {
        let row = result.logprobs.as_ref().unwrap().first().unwrap().top();
        assert_eq!(row.len(), VOCAB);
        let mut values = [f32::NAN; VOCAB];
        for (id, score) in row.iter() {
            values[id as usize] = score;
        }
        values
    };
    for (id, (a, b)) in scores(actual).into_iter().zip(scores(fresh)).enumerate() {
        assert!((a - b).abs() < 1e-5, "token {id}: replay {a}, fresh {b}");
    }
}

fn request(ids: &[u32]) -> GenerateRequest {
    let mut req = GenerateRequest::new(GeneratePrompt::TokenIds(ids.to_vec()));
    req.options.session_prompt_mode = SessionPromptMode::Full;
    req.options.max_new_tokens = 1;
    req.options.stop_on_eos = false;
    req.options.greedy = true;
    req.options.temperature = 0.;
    req.options.top_logprobs = Some(VOCAB);
    req.options.logprob_source = LogprobSource::Model;
    req
}

fn render(parts: &[Piece<'_>]) -> String {
    parts.iter().map(Piece::text).collect::<Vec<_>>().join(" ")
}

#[test]
fn compacted_middle_replays_the_suffix_and_matches_fresh_execution() -> Result<(), CallbackError> {
    use Retention::*;
    let mut warm = engine()?;
    let source = Source {
        name: "task",
        revision: "1",
    };
    let segment = |id, text, retention| Segment {
        id,
        source,
        text,
        retention,
    };
    let input = [
        segment("instruction", "hello world", Pinned),
        segment("trace", "the quick brown fox jumps over", Summarizable(1)),
        segment("noise", "the lazy", Prunable(0)),
        segment("target", "dog .", Pinned),
    ];
    let revisions = [("task", "1")].into();
    let limit = warm.tokenize("hello world fox dog .")?.len();
    let plan = |max_tokens| {
        compact(
            &input,
            &revisions,
            Budget {
                max_tokens,
                max_evaluations: 3,
            },
            |parts| Ok(warm.tokenize(&render(parts))?.len()),
            |s| {
                assert_eq!(s.id, "trace");
                Ok(Some("fox".into()))
            },
        )
    };
    let original = plan(15)?;
    let compacted = plan(limit)?;
    assert_eq!(original.evaluations(), 1);
    assert_eq!(compacted.evaluations(), 3);
    assert_eq!(
        compacted.unchanged_spans(&original),
        [
            UnchangedSpan {
                previous: 0..1,
                current: 0..1
            },
            UnchangedSpan {
                previous: 3..4,
                current: 2..3
            }
        ]
    );
    let before = render(original.pieces());
    let after = render(compacted.pieces());
    // Evaluate retained task facts independently of generated token equality.
    for text in [&before, &after] {
        assert!(text.starts_with("hello world "));
        assert!(text.split_whitespace().any(|word| word == "fox"));
        assert!(text.ends_with("dog ."));
    }
    let full = warm.tokenize(&before)?;
    let short = warm.tokenize(&after)?;
    assert_eq!(short.len(), limit);
    assert_eq!(short.len(), compacted.tokens());
    assert_eq!(full.len(), original.tokens());
    assert!(compacted.first_stale(&revisions).is_none());
    let prefix = full.iter().zip(&short).take_while(|(a, b)| a == b).count();
    assert_eq!((full.len(), short.len(), prefix), (14, 7, 3));
    let id = warm.create_session()?;
    let baseline = warm.generate_in_session(id, request(&full))?;
    let base = warm.native_session_version(id)?;
    let mut fresh = engine()?;
    let other = fresh.create_session()?;
    let reference = fresh.generate_in_session(other, request(&short))?;
    let rebuilt = warm.generate_native_at_version(base, request(&short), None)?;
    assert_matches_fresh(&rebuilt, &reference);
    assert_eq!(
        warm.session_token_count(id)?,
        fresh.session_token_count(other)?
    );
    let cost = rebuilt.timings.unwrap();
    assert_eq!(baseline.timings.unwrap().prompt_tokens, full.len());
    assert_eq!(reference.timings.unwrap().prompt_tokens, short.len());
    assert_eq!(cost.cached_prompt_tokens, prefix);
    assert_eq!(cost.prompt_tokens, short.len() - prefix);
    eprintln!(
        "full={} compact={} reused={} rebuilt={} task facts=3/3",
        full.len(),
        short.len(),
        prefix,
        cost.prompt_tokens
    );
    let rejected = warm
        .generate_native_at_version(base, request(&full), None)
        .unwrap_err();
    assert!(rejected.is::<SessionVersionConflict>());
    let mut follow = short;
    follow.extend_from_slice(&rebuilt.token_ids);
    follow.push(4);
    let next = warm.generate_in_session(id, request(&follow))?;
    let reference = fresh.generate_in_session(other, request(&follow))?;
    assert_matches_fresh(&next, &reference);
    Ok(())
}
