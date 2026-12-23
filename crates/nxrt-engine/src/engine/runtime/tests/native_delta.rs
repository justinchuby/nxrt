use super::*;

fn request(tokens: Vec<TokenId>, mode: SessionPromptMode) -> GenerateRequest {
    let mut r = tiny_native_cold_request(false);
    r.prompt = GeneratePrompt::TokenIds(tokens);
    r.options.session_prompt_mode = mode;
    r.options.max_new_tokens = 1;
    r
}

fn stale(engine: &mut Engine, version: NativeSessionVersion) {
    let before = engine.native_access_counter;
    let err = engine
        .generate_native_delta(version, request(vec![0], SessionPromptMode::Append))
        .unwrap_err();
    assert_eq!(
        err.downcast_ref::<NativeDeltaConflict>().unwrap().session,
        version.session_id()
    );
    assert_eq!(engine.native_access_counter, before);
}

#[test]
fn stamp_rejects_foreign_reset_rewind_restore_replacement_and_close() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let id = engine.create_session()?;
    let empty = engine.native_session_version(id)?;
    let mut other = tiny_native_cold_engine()?;
    assert_eq!(other.create_session()?, id);
    stale(&mut other, empty);

    engine.reset_session(id)?;
    stale(&mut engine, empty);
    let after_reset = engine.native_session_version(id)?;
    let append = || request(vec![0], SessionPromptMode::Append);
    engine.generate_native_delta(after_reset, append())?;
    stale(&mut engine, after_reset);
    let saved = engine.checkpoint_native_session(id)?;
    assert_eq!(engine.native_session_version(id)?, saved.version());
    engine.generate_in_session(id, request(vec![1], SessionPromptMode::Full))?;
    assert_eq!(engine.session_position(id)?, saved.position());
    stale(&mut engine, saved.version());

    let replaced = engine.native_session_version(id)?;
    engine.restore_native_session_checkpoint(&saved)?;
    stale(&mut engine, replaced);
    // Even identical tokens at the same cursor cannot resurrect the old stamp.
    stale(&mut engine, saved.version());
    let restored = engine.native_session_version(id)?;
    engine.rewind_session_to(id, SessionPosition::new(1))?;
    stale(&mut engine, restored);
    let current = engine.native_session_version(id)?;
    engine.generate_native_delta(current, append())?;
    let closed = engine.native_session_version(id)?;
    engine.close_session(id)?;
    stale(&mut engine, closed);
    assert!(engine.native_session_version(id).is_err());
    Ok(())
}

#[test]
fn ambiguity_requires_full_reconciliation_without_consuming_the_base() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let id = engine.create_session()?;
    let base = engine.native_session_version(id)?;
    for invalid in [
        GenerateRequest::new("possibly merged at the boundary"),
        request(vec![0], SessionPromptMode::Full),
        GenerateRequest::new(GeneratePrompt::TokenRows(vec![vec![0]])),
    ] {
        let err = engine.generate_native_delta(base, invalid).unwrap_err();
        assert!(err.to_string().contains("Full mode"), "{err:#}");
        assert_eq!(engine.native_session_version(id)?, base);
    }
    engine.generate_native_delta(base, request(vec![0], SessionPromptMode::Append))?;
    assert_eq!(engine.session_token_count(id)?, 2);
    Ok(())
}

#[test]
fn an_aborted_turn_and_a_peer_commit_leave_the_original_stamp_current() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    let mut engine = tiny_native_cold_engine()?;
    let owner = engine.create_session()?;
    let peer = engine.create_session()?;
    let append = || request(vec![0], SessionPromptMode::Append);
    engine.generate_in_session(owner, append())?;
    let base = engine.native_session_version(owner)?;
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    let aborted = engine
        .generate_in_session_with_control_callbacks(owner, append(), control, None, None)
        .unwrap_err();
    assert!(aborted.is::<GenerationCancelled>(), "{aborted:#}");
    assert_eq!(engine.native_session_version(owner)?, base);
    engine.generate_in_session(peer, append())?;
    assert_eq!(engine.native_session_version(owner)?, base);
    engine.generate_native_delta(base, append())?;
    assert_eq!(engine.session_token_count(owner)?, 4);
    assert_eq!(engine.session_token_count(peer)?, 2);
    Ok(())
}

#[test]
fn scheduler_checks_append_overflow_without_allocating_a_prompt() -> anyhow::Result<()> {
    assert!(sessions::session_prompt_len(usize::MAX, 1, SessionPromptMode::Append).is_err());
    assert_eq!(
        sessions::session_prompt_len(usize::MAX, 1, SessionPromptMode::Full)?,
        1
    );
    Ok(())
}

// The mock tool emits an eight-bit result. Every call also has to materialize
// the last sampled token before it can process the new input.
const INITIAL: usize = 32 * 1024;
const TURNS: usize = 100;
const WIDTH: usize = 8;

#[derive(Clone, Copy, Debug)]
enum Route {
    Fresh,
    Full,
    Delta,
}

fn trace(dir: &Path, route: Route) -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(
        dir,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )?;
    let id = engine.create_session()?;
    let mut history: Vec<TokenId> = (0..INITIAL).map(|i| (i % 2) as TokenId).collect();
    let initial =
        engine.generate_in_session(id, request(history.clone(), SessionPromptMode::Full))?;
    assert_eq!(initial.token_ids.as_slice(), [1]);
    assert_eq!(initial.retained_cache_tokens, INITIAL);
    history.push(1);
    let mut base = engine.native_session_version(id)?;
    let mut input_bytes = 0;
    let mut evaluated = 0;
    let mut reused = 0;
    crate::generation_payload::history::HISTORY_WRITES.set(0);
    for turn in 0..TURNS {
        let delta: Vec<TokenId> = (0..WIDTH).map(|i| ((turn >> i) & 1) as TokenId).collect();
        let prior = history.len() - 1;
        history.extend_from_slice(&delta);
        let result = match route {
            Route::Fresh | Route::Full => {
                if matches!(route, Route::Fresh) {
                    engine.reset_session(id)?;
                }
                input_bytes += std::mem::size_of_val(history.as_slice());
                engine.generate_in_session(id, request(history.clone(), SessionPromptMode::Full))?
            }
            Route::Delta => {
                input_bytes += std::mem::size_of_val(delta.as_slice());
                engine.generate_native_delta(base, request(delta, SessionPromptMode::Append))?
            }
        };
        let hit = if matches!(route, Route::Fresh) {
            0
        } else {
            prior
        };
        let timing = result
            .timings
            .context("Native generation must report evaluated prompt rows")?;
        assert_eq!(result.prefix_cache_hit_len, hit, "{route:?} turn {turn}");
        assert_eq!(timing.cached_prompt_tokens, hit);
        assert_eq!(timing.prompt_tokens, history.len() - hit);
        assert_eq!(result.retained_cache_tokens, history.len());
        evaluated += timing.prompt_tokens;
        reused += timing.cached_prompt_tokens;
        // Logits are constant. Check both real Concat outputs, including every
        // pending sample and every distinct tool input, before advancing.
        let native = engine.native_session.as_ref().unwrap();
        for port in ["past_key_values.0.key", "past_key_values.0.value"] {
            let (actual, shape) = native.host_present_kv(port).unwrap();
            assert_eq!(shape, [1, 1, history.len(), 1]);
            assert!(
                actual.iter().copied().eq(history.iter().map(|&t| t as f32)),
                "{route:?} turn {turn} {port}"
            );
        }
        assert_eq!(result.token_ids.as_slice(), [1]);
        history.push(1);
        assert_eq!(engine.native_sessions[&id].tokens.as_slice(), history);
        assert_eq!(engine.session_token_count(id)?, history.len());
        let next = engine.native_session_version(id)?;
        assert_ne!(base, next);
        base = next;
    }
    let all = TURNS * INITIAL + (WIDTH + 1) * TURNS * (TURNS + 1) / 2;
    let input = if matches!(route, Route::Delta) {
        TURNS * WIDTH
    } else {
        all
    };
    assert_eq!(input_bytes, input * size_of::<TokenId>());
    assert_eq!(evaluated + reused, all);
    assert_eq!(
        evaluated,
        if matches!(route, Route::Fresh) {
            all
        } else {
            TURNS * (WIDTH + 1)
        }
    );
    let writes = crate::generation_payload::history::HISTORY_WRITES.get();
    eprintln!(
        "{route:?}: input={input_bytes} B, evaluated={evaluated}, reused={reused}, history writes={} B",
        writes * size_of::<TokenId>()
    );
    match route {
        Route::Delta => assert_eq!(writes, INITIAL + 1 + TURNS * (WIDTH + 1)),
        Route::Fresh | Route::Full => assert_eq!(writes, all + TURNS),
    }
    Ok(())
}

#[test]
fn a_hundred_tool_results_match_fresh_kv_after_a_32k_prompt() -> anyhow::Result<()> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?
        .replace("max_sequence_length: 16", "max_sequence_length: 33792")
        .replace("default: 16", "default: 33792");
    std::fs::write(path.join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(source.join("tokenizer.json"), path.join("tokenizer.json"))?;
    let graph = content_dependent_kv_fixture(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?;
    std::fs::write(path.join("model.onnx.textproto"), graph)?;
    for route in [Route::Fresh, Route::Full, Route::Delta] {
        trace(path, route)?;
    }
    Ok(())
}

#[test]
fn cancelled_tail_retries_in_place_and_a_pinned_fork_splits() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    let mut engine = tiny_native_cold_engine()?;
    let id = engine.create_session()?;
    let append = |x| request(vec![x], SessionPromptMode::Append);
    engine.generate_in_session(id, request(vec![0, 1, 0], SessionPromptMode::Full))?;
    engine.generate_in_session(id, append(0))?;
    let base = engine.native_session_version(id)?;
    let address = engine.native_sessions[&id].tokens.as_ptr();
    let control = GenerationControl::new();
    let stop = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    let err = engine
        .generate_in_session_with_control_callbacks(id, append(1), control, None, None)
        .unwrap_err();
    assert!(err.is::<GenerationCancelled>(), "{err:#}");
    assert_eq!(engine.native_session_version(id)?, base);
    assert_eq!(&*engine.native_sessions[&id].tokens, [0, 1, 0, 1, 0, 1]);
    engine.generate_native_delta(base, append(0))?;
    assert_eq!(engine.native_sessions[&id].tokens.as_ptr(), address);
    assert_eq!(
        &*engine.native_sessions[&id].tokens,
        [0, 1, 0, 1, 0, 1, 0, 1]
    );
    engine.generate_in_session(id, append(1))?;
    let saved = engine.checkpoint_native_session(id)?;
    let plan = engine.prepare_session_fork(id, saved.position())?;
    let sibling = engine.fork_session(plan)?;
    engine.generate_native_delta(saved.version(), append(0))?;
    assert!(
        !engine.native_sessions[&id]
            .tokens
            .shares_backing(&saved.tokens)
    );
    assert!(
        engine.native_sessions[&sibling]
            .tokens
            .shares_backing(&saved.tokens)
    );
    assert_eq!(&*saved.tokens, [0, 1, 0, 1, 0, 1, 0, 1, 1, 1]);
    engine.restore_native_session_checkpoint(&saved)?;
    assert_eq!(engine.native_sessions[&id].tokens, saved.tokens);
    Ok(())
}
