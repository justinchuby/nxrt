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
        .generate_native_at_version(version, request(vec![0], SessionPromptMode::Append), None)
        .unwrap_err();
    assert_eq!(
        err.downcast_ref::<SessionVersionConflict>()
            .unwrap()
            .session,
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

    let reset = engine.observe_native_session_revision(id)?;
    engine.reset_session(id)?;
    assert!(!reset.is_current());
    stale(&mut engine, empty);
    let after_reset = engine.native_session_version(id)?;
    let append = || request(vec![0], SessionPromptMode::Append);
    engine.generate_native_at_version(after_reset, append(), None)?;
    stale(&mut engine, after_reset);
    let saved = engine.checkpoint_native_session(id)?;
    assert_eq!(engine.native_session_version(id)?, saved.version());
    let replace = engine.observe_native_session_revision(id)?;
    engine.generate_in_session(id, request(vec![1], SessionPromptMode::Full))?;
    assert!(!replace.is_current());
    assert_eq!(engine.session_position(id)?, saved.position());
    stale(&mut engine, saved.version());

    let replaced = engine.native_session_version(id)?;
    let observed = engine.observe_native_session_revision(id)?;
    engine.restore_native_session_checkpoint(&saved)?;
    assert!(!observed.is_current());
    stale(&mut engine, replaced);
    // Even identical tokens at the same cursor cannot resurrect the old stamp.
    stale(&mut engine, saved.version());
    let restored = engine.native_session_version(id)?;
    let observed = engine.observe_native_session_revision(id)?;
    engine.rewind_session_to(id, SessionPosition::new(1))?;
    assert!(!observed.is_current());
    stale(&mut engine, restored);
    let current = engine.native_session_version(id)?;
    engine.generate_native_at_version(current, append(), None)?;
    let closed = engine.native_session_version(id)?;
    let observed = engine.observe_native_session_revision(id)?;
    engine.close_session(id)?;
    assert!(!observed.is_current());
    stale(&mut engine, closed);
    assert!(engine.native_session_version(id).is_err());
    Ok(())
}

#[test]
fn ambiguity_requires_full_reconciliation_without_consuming_the_base() -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let id = engine.create_session()?;
    let base = engine.native_session_version(id)?;
    let rows = GenerateRequest::new(GeneratePrompt::TokenRows(vec![vec![0]]));
    let mut full_rows = rows.clone();
    full_rows.options.session_prompt_mode = SessionPromptMode::Full;
    for invalid in [
        GenerateRequest::new("possibly merged at the boundary"),
        rows,
        full_rows,
    ] {
        let err = engine
            .generate_native_at_version(base, invalid, None)
            .unwrap_err();
        assert!(err.to_string().contains("Full mode"), "{err:#}");
        assert_eq!(engine.native_session_version(id)?, base);
    }
    engine.generate_native_at_version(base, request(vec![0], SessionPromptMode::Append), None)?;
    assert_eq!(engine.session_token_count(id)?, 2);
    let current = engine.native_session_version(id)?;
    let mut text = request(vec![], SessionPromptMode::Full);
    text.prompt = GeneratePrompt::Text("tok16 tok17".into());
    let mut expected = engine.tokenize_prompt(&text.prompt)?;
    let sent = engine.generate_native_at_version(current, text, None)?;
    expected.extend_from_slice(&sent.token_ids);
    assert_eq!(engine.native_sessions[&id].tokens.as_slice(), expected);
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
    let observed = engine.observe_native_session_revision(owner)?;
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
    assert!(observed.is_current());
    engine.generate_native_at_version(base, append(), None)?;
    assert!(!observed.is_current());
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

#[derive(Clone, Copy, Debug, serde::Serialize)]
enum Route {
    Fresh,
    Full,
    Delta,
    Stream,
}

fn cpu_engine(dir: &Path) -> anyhow::Result<Engine> {
    cpu_engine_with_files(dir, crate::NativeStateFilePolicy::Disabled)
}

fn cpu_engine_with_files(
    dir: &Path,
    files: crate::NativeStateFilePolicy,
) -> anyhow::Result<Engine> {
    Engine::from_dir(
        dir,
        EngineConfig {
            native_state_files: files,
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

// Caller-side measurements stay in the test. In particular, the engine
// cannot know when a tool finished or when the application saw its output.
#[derive(serde::Serialize)]
struct ToolTurn {
    turn: usize,
    tool_ns: u128,
    journal_ns: u128,
    prepare_ns: u128,
    ttft_ns: u128,
    after_tool_ns: u128,
    completed_ns: u128,
    prompt_ns: u128,
    generation_ns: u128,
    evaluated: usize,
    reused: usize,
    host_bytes: u64,
}

#[derive(serde::Serialize)]
struct ToolTrace {
    route: Route,
    load_ns: u128,
    initial_ns: u128,
    input_bytes: usize,
    history_bytes: usize,
    turns: Vec<ToolTurn>,
}

fn trace(dir: &Path, route: Route) -> anyhow::Result<ToolTrace> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    use std::time::Instant;

    let mut history: Vec<TokenId> = (0..INITIAL).map(|i| (i % 2) as TokenId).collect();
    let mut config = EngineConfig {
        native_state_files: crate::NativeStateFilePolicy::Disabled,
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    config.limits.host_ram_limit = crate::ResourceLimit::Bytes(256 << 20);
    let mut journal = Vec::with_capacity(TURNS);
    let mut turns = Vec::with_capacity(TURNS);
    let start = Instant::now();
    let mut engine = Engine::from_dir(dir, config)?;
    let id = engine.create_session()?;
    let load_ns = start.elapsed().as_nanos();
    let mut first = request(history.clone(), SessionPromptMode::Full);
    first.options.seed = Some(0);
    let start = Instant::now();
    let initial = engine.generate_in_session(id, first)?;
    let initial_ns = start.elapsed().as_nanos();
    assert_eq!(initial.token_ids.as_slice(), [1]);
    assert_eq!(initial.retained_cache_tokens, INITIAL);
    drop(initial);
    history.push(1);
    let mut base = engine.native_session_version(id)?;
    let mut input_bytes = 0;
    let mut evaluated = 0;
    let mut reused = 0;
    use crate::pipeline::{WORKFLOW_BORROWED_IDS, WORKFLOW_PROMPT_COPIES, WORKFLOW_PROMPT_IDS};
    WORKFLOW_BORROWED_IDS.set(0);
    WORKFLOW_PROMPT_IDS.set(0);
    WORKFLOW_PROMPT_COPIES.set(0);
    crate::generation_payload::history::HISTORY_WRITES.set(0);
    crate::generation_payload::history::STREAM_HISTORY_CHECKS.set(0);
    for turn in 0..TURNS {
        let started = Instant::now();
        let raw = u8::try_from(turn)?;
        let ready = Instant::now();
        journal.push(raw);
        let recorded = Instant::now();
        let delta: Vec<TokenId> = (0..WIDTH)
            .map(|i| TokenId::from((journal[turn] >> i) & 1))
            .collect();
        let prior = history.len() - 1;
        history.extend_from_slice(&delta);
        if matches!(route, Route::Fresh) {
            engine.reset_session(id)?;
        }
        let (ids, mode) = match route {
            Route::Fresh | Route::Full => (history.clone(), SessionPromptMode::Full),
            Route::Delta | Route::Stream => (delta, SessionPromptMode::Append),
        };
        input_bytes += std::mem::size_of_val(ids.as_slice());
        let mut req = request(ids, mode);
        req.options.seed = Some(0);
        let mut delivery = None;
        let submitted = Instant::now();
        let result = match route {
            Route::Fresh | Route::Full => engine.generate_in_session(id, req)?,
            Route::Stream => {
                engine.require_session_version(id, &crate::SessionVersion::Native(base))?;
                engine.generate_committed_stream_with_tool_policy_callbacks(
                    Some(id),
                    req,
                    ToolCallPolicy::Disabled,
                    crate::pipeline::StreamingGenerationControl::new(),
                    None,
                    Some(&mut |event| {
                        let first = Instant::now();
                        assert!(delivery.replace((first, event.token_id)).is_none());
                        Ok(())
                    }),
                )?
            }
            Route::Delta => engine.generate_native_at_version(base, req, None)?,
        };
        let returned = Instant::now();
        let next = engine.native_session_version(id)?;
        let completed = Instant::now();
        let visible = if matches!(route, Route::Stream) {
            let (first, token) = delivery.context("expected a committed token callback")?;
            assert_eq!(result.token_ids.as_slice(), [token]);
            assert!(first <= returned);
            first
        } else {
            returned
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
        assert_eq!(result.token_ids.as_slice(), [1]);
        drop(result);
        turns.push(ToolTurn {
            turn,
            tool_ns: (ready - started).as_nanos(),
            journal_ns: (recorded - ready).as_nanos(),
            prepare_ns: (submitted - recorded).as_nanos(),
            ttft_ns: (visible - submitted).as_nanos(),
            after_tool_ns: (visible - ready).as_nanos(),
            completed_ns: (completed - ready).as_nanos(),
            prompt_ns: timing.prompt_elapsed.as_nanos(),
            generation_ns: timing.generation_elapsed.as_nanos(),
            evaluated: timing.prompt_tokens,
            reused: timing.cached_prompt_tokens,
            host_bytes: engine.governor.memory().used(Tier::Host),
        });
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
        history.push(1);
        assert_eq!(engine.native_sessions[&id].tokens.as_slice(), history);
        assert_eq!(engine.session_token_count(id)?, history.len());
        assert_ne!(base, next);
        base = next;
    }
    let all = TURNS * INITIAL + (WIDTH + 1) * TURNS * (TURNS + 1) / 2;
    let input = if matches!(route, Route::Delta | Route::Stream) {
        TURNS * WIDTH
    } else {
        all
    };
    assert_eq!(input_bytes, input * size_of::<TokenId>());
    eprintln!(
        "{route:?} converted {} workflow IDs, recopied {}",
        WORKFLOW_PROMPT_IDS.get(),
        WORKFLOW_PROMPT_COPIES.get()
    );
    assert_eq!(WORKFLOW_BORROWED_IDS.get(), all);
    assert_eq!(
        WORKFLOW_PROMPT_IDS.get(),
        if matches!(route, Route::Delta | Route::Stream) {
            0
        } else {
            all
        }
    );
    assert_eq!(WORKFLOW_PROMPT_COPIES.get(), 0);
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
    if matches!(route, Route::Stream) {
        let checks = crate::generation_payload::history::STREAM_HISTORY_CHECKS.get();
        eprintln!("Streaming history checks: {checks} IDs");
        assert_eq!(checks, INITIAL + 1 + TURNS * (WIDTH + 1));
    }
    match route {
        Route::Delta | Route::Stream => assert_eq!(writes, INITIAL + 1 + TURNS * (WIDTH + 1)),
        Route::Fresh | Route::Full => assert_eq!(writes, all + TURNS),
    }
    Ok(ToolTrace {
        route,
        load_ns,
        initial_ns,
        input_bytes,
        history_bytes: writes * size_of::<TokenId>(),
        turns,
    })
}

fn long_fixture(
    transform: fn(&str) -> anyhow::Result<String>,
) -> anyhow::Result<tempfile::TempDir> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let dir = tempfile::tempdir()?;
    let path = dir.path();
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?
        .replace("max_sequence_length: 16", "max_sequence_length: 33792")
        .replace("default: 16", "default: 33792");
    std::fs::write(path.join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(source.join("tokenizer.json"), path.join("tokenizer.json"))?;
    let graph = transform(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?;
    std::fs::write(path.join("model.onnx.textproto"), graph)?;
    Ok(dir)
}

#[test]
fn explicit_close_keeps_named_cuts_across_anonymous_work_and_fork() -> anyhow::Result<()> {
    let dir = long_fixture(causal_graph)?;
    let mut engine = cpu_engine(dir.path())?;
    engine.native_retention = crate::engine::NativeSessionRetention::Lru(2);
    engine.require_explicit_session_close();
    let parent = engine.create_session()?;
    let prompt = vec![1, 0, 0];
    engine.generate_in_session(parent, request(prompt.clone(), SessionPromptMode::Full))?;
    let version = engine.native_session_version(parent)?;
    let revision = engine.observe_native_session_revision(parent)?;
    let anonymous = || request(vec![0, 0], SessionPromptMode::Full);
    engine.generate(anonymous())?;
    let position = engine.session_position(parent)?;
    let plan = engine.prepare_session_fork(parent, position)?;
    let child = engine.fork_session(plan)?;
    engine.generate(anonymous())?;
    let plan = engine.prepare_session_fork(parent, position)?;
    assert!(matches!(
        engine.fork_session(plan),
        Err(crate::SessionForkError::SessionLimit { maximum: 2, .. })
    ));
    assert!(
        engine
            .create_session()
            .unwrap_err()
            .is::<crate::NativeSessionLimit>()
    );
    assert!(
        engine
            .create_native_session_for_restore(None)
            .unwrap_err()
            .is::<crate::NativeSessionLimit>()
    );
    assert_eq!(engine.session_position(child)?, position);
    assert!(revision.is_current());
    engine.close_session(child)?;
    let replacement = engine.create_native_session_for_restore(None)?;
    engine.close_session(replacement)?;
    let result = engine.generate_native_at_version(
        version,
        request(vec![1], SessionPromptMode::Append),
        None,
    )?;
    assert_eq!(result.prefix_cache_hit_len, prompt.len());
    assert_causal_state(&engine, parent, &[1, 0, 0, 0, 1], 1);
    Ok(())
}

#[test]
fn portable_decoder_cut_preserves_scope_and_refuses_destination_eviction() -> anyhow::Result<()> {
    let dir = long_fixture(causal_graph)?;
    let new = || cpu_engine_with_files(dir.path(), crate::NativeStateFilePolicy::Required);
    let mut source = new()?;
    let scope = crate::PrefixCacheScope::new([7; 32]);
    let id = source.create_native_session_in_scope(scope)?;
    let prompt = vec![1, 0, 0];
    source.generate_in_session(id, request(prompt.clone(), SessionPromptMode::Full))?;
    let mut admitted = 0;
    let version = source.session_version(id)?;
    let policy = Some(scope);
    let options = crate::SessionFileOptions {
        prefix_scope: policy,
        ..Default::default()
    };
    assert!(
        source
            .write_session_checkpoint_at_version(
                &version,
                |_| -> anyhow::Result<Vec<u8>> {
                    panic!("missing scope must fail before admission")
                },
                Default::default(),
            )
            .is_err()
    );
    let (file, revision) = source.write_session_checkpoint_at_version(
        &version,
        |bytes| {
            admitted = bytes;
            Ok(Vec::new())
        },
        options,
    )?;
    assert_eq!(admitted, file.len() as u64);
    drop(source);
    assert!(revision.is_current());

    let mut target = new()?;
    target.native_retention = crate::engine::NativeSessionRetention::Lru(1);
    let peer = target.create_session()?;
    let live = target.observe_native_session_revision(peer)?;
    let err = target
        .create_native_session_for_restore(policy)
        .unwrap_err();
    assert!(err.to_string().contains("would evict"), "{err:#}");
    assert!(live.is_current());
    target.close_session(peer)?;
    assert!(!live.is_current());

    let moved = target.create_native_session_for_restore(policy)?;
    let version = target.session_version(moved)?;
    let mut unread = file.as_slice();
    assert!(
        target
            .restore_session_checkpoint_at_version(&version, &mut unread, Default::default())
            .is_err()
    );
    assert_eq!(unread.len(), file.len());
    let summary = target.restore_session_checkpoint_at_version(&version, &mut unread, options)?;
    assert_eq!(summary.bytes, admitted);
    assert!(target.require_session_version(moved, &version).is_err());
    assert!(target.native_sessions[&moved].prefix_scope == Some(scope));
    assert_causal_state(&target, moved, &prompt, 0);
    let restored = target.observe_native_session_revision(moved)?;
    let next = target.create_session()?;
    assert!(!restored.is_current());
    assert!(target.native_session_version(moved).is_err());
    assert!(target.native_session_version(next).is_ok());
    Ok(())
}

#[test]
fn migration_checks_both_live_versions_and_scope_before_funding() -> anyhow::Result<()> {
    use crate::{SessionTransferLimits, SessionTransferStorage};
    let dir = long_fixture(causal_graph)?;
    let new = || cpu_engine_with_files(dir.path(), crate::NativeStateFilePolicy::Required);
    let (mut source, mut destination) = (new()?, new()?);
    let scope = crate::PrefixCacheScope::new([7; 32]);
    let from = source.create_native_session_in_scope(scope)?;
    let to = destination.create_native_session_in_scope(scope)?;
    assert_eq!(from, to);
    let prompt = vec![1, 0, 0];
    let rewrite = |engine: &mut Engine, id, tokens: Vec<TokenId>| -> anyhow::Result<_> {
        engine.generate_in_session(id, request(vec![0, 0, 1], SessionPromptMode::Full))?;
        let stale = engine.session_version(id)?;
        let position = engine.session_position(id)?;
        engine.generate_in_session(id, request(tokens, SessionPromptMode::Full))?;
        assert_eq!(engine.session_position(id)?, position);
        Ok((
            stale,
            engine.session_version(id)?,
            engine.observe_session_revision(id)?,
        ))
    };
    let (old, base, live) = rewrite(&mut source, from, prompt.clone())?;
    let (other, current, peer) = rewrite(&mut destination, to, vec![0, 1, 0])?;
    let disk = SessionTransferLimits {
        storage: SessionTransferStorage::Disk,
        ..Default::default()
    };
    for (a, b) in [
        (&old, &current),
        (&base, &other),
        (&base, &base),
        (&current, &current),
    ] {
        let err = source
            .migrate_session_at_version(a, &mut destination, b, disk)
            .unwrap_err();
        assert!(err.is::<SessionVersionConflict>(), "{err:#}");
    }
    let mut different = new()?;
    let foreign =
        different.create_native_session_in_scope(crate::PrefixCacheScope::new([9; 32]))?;
    let wrong = different.session_version(foreign)?;
    let error = source
        .migrate_session_at_version(&base, &mut different, &wrong, disk)
        .unwrap_err();
    assert!(format!("{error:#}").contains("prefix scope"), "{error:#}");
    different.require_session_version(foreign, &wrong)?;
    // Neither owner authorizes Disk, so a valid pair must refuse, never
    // retry silently on Host or bypass the budget with a temporary file.
    let error = source
        .migrate_session_at_version(&base, &mut destination, &current, disk)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("disk_spill_limit"),
        "{error:#}"
    );
    assert!(live.is_current() && peer.is_current());
    assert_causal_state(&source, from, &prompt, 0);
    assert_causal_state(&destination, to, &[0, 1, 0], 0);
    let report =
        source.migrate_session_at_version(&base, &mut destination, &current, Default::default())?;
    assert_eq!(
        (report.logical_tokens, report.materialized_tokens),
        (4, Some(3))
    );
    assert!(report.bytes > 0);
    assert!(!live.is_current() && !peer.is_current());
    assert!(source.session_version(from).is_err());
    assert_ne!(destination.session_version(to)?, current);
    assert_causal_state(&destination, to, &prompt, 0);
    Ok(())
}

#[test]
fn a_hundred_tool_results_match_fresh_kv_after_a_32k_prompt() -> anyhow::Result<()> {
    let dir = long_fixture(content_dependent_kv_fixture)?;
    let mut routes = [Route::Fresh, Route::Full, Route::Delta, Route::Stream];
    let order = std::env::var("NXRT_TEST_AGENT_TRACE").ok();
    match order.as_deref() {
        None | Some("forward") => {}
        Some("reverse") => routes.reverse(),
        Some(value) => {
            anyhow::bail!("unknown NXRT_TEST_AGENT_TRACE={value}, use forward or reverse")
        }
    }
    let mut traces = Vec::new();
    for route in routes {
        traces.push(trace(dir.path(), route)?);
    }
    // Do not interleave formatting or output with any measured turn.
    if order.is_some() {
        for record in traces {
            eprintln!("NXRT_AGENT_TRACE {}", serde_json::to_string(&record)?);
        }
    }
    Ok(())
}

#[test]
fn streaming_writes_the_32k_history_once_across_committed_tokens() -> anyhow::Result<()> {
    use crate::generation_payload::history::{HISTORY_WRITES, STREAM_HISTORY_CHECKS};
    const OUTPUT: usize = 32;
    let dir = long_fixture(causal_graph)?;
    let mut engine = cpu_engine(dir.path())?;
    let id = engine.create_session()?;
    let mut history: Vec<TokenId> = (0..INITIAL).map(|i| (i % 2) as TokenId).collect();
    let mut stream = request(history.clone(), SessionPromptMode::Full);
    stream.options.max_new_tokens = OUTPUT;
    HISTORY_WRITES.set(0);
    STREAM_HISTORY_CHECKS.set(0);
    let result = engine.generate_committed_stream_with_tool_policy_callbacks(
        Some(id),
        stream,
        ToolCallPolicy::Disabled,
        crate::pipeline::StreamingGenerationControl::new(),
        None,
        None,
    )?;
    let writes = HISTORY_WRITES.get();
    assert_eq!(result.token_ids.len(), OUTPUT);
    history.extend_from_slice(&result.token_ids);
    let pending = history.pop().unwrap();
    assert_causal_state(&engine, id, &history, pending);
    assert_eq!(writes, INITIAL + OUTPUT);
    assert_eq!(STREAM_HISTORY_CHECKS.get(), INITIAL + OUTPUT);

    // The first turn filled its allocation. Grow once, then reuse the slack.
    history.push(pending);
    let mut append = request(vec![1, 0], SessionPromptMode::Append);
    append.options.max_new_tokens = OUTPUT;
    HISTORY_WRITES.set(0);
    STREAM_HISTORY_CHECKS.set(0);
    crate::pipeline::WORKFLOW_PROMPT_IDS.set(0);
    let result = engine.generate_committed_stream_with_tool_policy_callbacks(
        Some(id),
        append,
        ToolCallPolicy::Disabled,
        crate::pipeline::StreamingGenerationControl::new(),
        None,
        None,
    )?;
    assert_eq!(result.token_ids.len(), OUTPUT);
    history.extend([1, 0]);
    history.extend_from_slice(&result.token_ids);
    let pending = history.pop().unwrap();
    assert_causal_state(&engine, id, &history, pending);
    assert_eq!(HISTORY_WRITES.get(), INITIAL + OUTPUT + 2 + OUTPUT);
    assert_eq!(STREAM_HISTORY_CHECKS.get(), INITIAL + OUTPUT + 2 + OUTPUT);
    assert_eq!(crate::pipeline::WORKFLOW_PROMPT_IDS.get(), 0);
    Ok(())
}

#[test]
fn eight_forks_share_one_32k_active_cut_until_the_last_owner_drops() -> anyhow::Result<()> {
    const BRANCHES: usize = 8;
    let dir = long_fixture(causal_graph)?;
    let mut engine = cpu_engine_with_files(dir.path(), crate::NativeStateFilePolicy::Required)?;
    engine.native_retention = crate::engine::NativeSessionRetention::Lru(BRANCHES + 1);
    let source = engine.create_session()?;
    let mut prompt = vec![0; INITIAL];
    prompt[0] = 1;
    engine.generate_in_session(source, request(prompt.clone(), SessionPromptMode::Full))?;
    let base = engine.native_session_version(source)?;
    let position = engine.session_position(source)?;
    let memory = engine.governor.memory().clone();
    let used = || nxrt_memory_governor::MemoryAuthority::used(&memory, nxrt_memory_api::Tier::Host);
    let baseline = used();
    let copies = (0..BRANCHES)
        .map(|_| engine.capture_native_session(source))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let independent = used() - baseline;
    drop(copies);
    assert_eq!(used(), baseline);

    // Account at the first write while both the snapshot and manifest are live.
    struct Export<'a> {
        used: &'a dyn Fn() -> u64,
        at_write: Option<u64>,
        bytes: Vec<u8>,
    }
    impl std::io::Write for Export<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.at_write.get_or_insert_with(self.used);
            self.bytes.write(bytes)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let export = |engine: &mut Engine| -> anyhow::Result<_> {
        let mut out = Export {
            used: &used,
            at_write: None,
            bytes: Vec::new(),
        };
        engine.write_native_session_state(source, &mut out, Default::default())?;
        Ok((out.at_write.unwrap(), out.bytes))
    };
    let standalone = export(&mut engine)?;
    assert_eq!(used(), baseline);
    let mut children = Vec::new();
    for _ in 0..BRANCHES {
        let plan = engine.prepare_session_fork(source, position)?;
        children.push(engine.fork_session(plan)?);
    }
    let shared = used() - baseline;
    eprintln!("32K x {BRANCHES} Host bytes: independent={independent}, forks={shared}");
    assert!(shared > 0);
    let payload = (INITIAL * 2 * std::mem::size_of::<f32>()) as u64;
    assert!(independent >= BRANCHES as u64 * payload);
    assert!(
        shared < independent / BRANCHES as u64,
        "an independent copy must fund extra map descriptors"
    );
    let cut = engine.native_sessions[&children[0]]
        .retained_execution
        .as_ref()
        .unwrap();
    assert!(
        cut.snapshot()
            .shares_past_with(engine.native_session.as_ref().unwrap())
    );
    // The pinned export keeps the long-lived quota. Both exports need
    // the same manifest and snapshot header, with no duplicate map.
    let native = engine.native_session.as_mut().unwrap();
    use crate::native_decode::NativeSnapshotPurpose::{Retained, Temporary};
    let quota =
        native.snapshot_reservation_for(Retained)? - native.snapshot_reservation_for(Temporary)?;
    let pinned = export(&mut engine)?;
    assert!(pinned.1 == standalone.1, "shared export bytes differ");
    assert_eq!(pinned.0, standalone.0 + quota);
    // A checkpoint needs no second grant even when an owned copy cannot fit.
    let pressure = crate::engine::native_session_snapshot::reserve(
        &memory,
        engine.governor.snapshot().host_ram.headroom - shared / 2,
    )?;
    assert!(engine.capture_native_session(source).is_err());
    let pin = engine.checkpoint_native_session(source)?;
    drop(pressure);
    assert_eq!(pin.version(), base);
    assert_eq!(used() - baseline, shared);
    for child in children.drain(..) {
        engine.close_session(child)?;
        assert_eq!(used() - baseline, shared);
    }
    drop(pin);
    assert_eq!(used(), baseline);
    for _ in 0..BRANCHES {
        let plan = engine.prepare_session_fork(source, position)?;
        children.push(engine.fork_session(plan)?);
    }
    assert_eq!(used() - baseline, shared);
    let original = engine.checkpoint_native_session(source)?;
    let crate::engine::native_session_snapshot::NativeCheckpointBoundary::Host(cut) =
        &original.boundary
    else {
        panic!("expected a Host checkpoint")
    };
    for (i, child) in children.into_iter().enumerate() {
        let suffix = (0..3)
            .map(|bit| ((i >> bit) & 1) as TokenId)
            .collect::<Vec<_>>();
        let result = engine
            .generate_in_session(child, request(suffix.clone(), SessionPromptMode::Append))?;
        let mut history = prompt.clone();
        history.push(0);
        history.extend_from_slice(&suffix);
        let expected = u32::from(i != 0);
        assert_eq!(result.token_ids.as_slice(), [expected]);
        assert_causal_state(&engine, child, &history, expected);
        assert!(
            !cut.snapshot()
                .shares_past_with(engine.native_session.as_ref().unwrap())
        );
        engine.close_session(child)?;
    }
    assert_eq!(engine.native_session_version(source)?, base);
    engine.generate_native_at_version(base, request(vec![0], SessionPromptMode::Append), None)?;
    prompt.extend([0, 0]);
    assert_causal_state(&engine, source, &prompt, 0);
    Ok(())
}

#[test]
fn streamed_delta_aborts_before_commit_and_detaches_from_pinned_history() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl, StreamingGenerationControl};
    let dir = long_fixture(causal_graph)?;
    let mut engine = cpu_engine(dir.path())?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(vec![0, 0, 0], SessionPromptMode::Full))?;
    let append = |engine: &mut Engine, ids: Vec<TokenId>, steps, control| {
        let mut turn = request(ids, SessionPromptMode::Append);
        turn.options.max_new_tokens = steps;
        engine.generate_committed_stream_with_tool_policy_callbacks(
            Some(id),
            turn,
            ToolCallPolicy::Disabled,
            control,
            None,
            None,
        )
    };
    append(&mut engine, vec![0], 1, StreamingGenerationControl::new())?;
    let address = engine.native_sessions[&id].tokens.as_ptr();
    let base = engine.native_session_version(id)?;
    let abort = GenerationControl::new()
        .with_checkpoint(|boundary| {
            if boundary == GenerationBoundary::BeforeSemanticCommit {
                anyhow::bail!("reject staged first batch");
            }
            Ok(())
        })
        .into_streaming()?;
    let error = append(&mut engine, vec![1], 1, abort).unwrap_err();
    assert!(
        format!("{error:#}").contains("reject staged first batch"),
        "{error:#}"
    );
    assert_eq!(engine.native_session_version(id)?, base);
    assert_causal_state(&engine, id, &[0; 5], 0);
    append(&mut engine, vec![0], 1, StreamingGenerationControl::new())?;
    assert_eq!(engine.native_sessions[&id].tokens.as_ptr(), address);
    assert_causal_state(&engine, id, &[0; 7], 0);

    let saved = engine.checkpoint_native_session(id)?;
    let plan = engine.prepare_session_fork(id, saved.position())?;
    let sibling = engine.fork_session(plan)?;
    let result = append(
        &mut engine,
        vec![1, 1],
        3,
        StreamingGenerationControl::new(),
    )?;
    assert_eq!(result.token_ids.as_slice(), [1; 3]);
    assert_causal_state(&engine, id, &[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], 1);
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
    assert_eq!(saved.tokens.as_slice(), [0; 8]);
    engine.restore_native_session_checkpoint(&saved)?;
    assert_causal_state(&engine, id, &[0; 7], 0);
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
    engine.generate_native_at_version(base, append(0), None)?;
    assert_eq!(engine.native_sessions[&id].tokens.as_ptr(), address);
    assert_eq!(
        &*engine.native_sessions[&id].tokens,
        [0, 1, 0, 1, 0, 1, 0, 1]
    );
    engine.generate_in_session(id, append(1))?;
    let saved = engine.checkpoint_native_session(id)?;
    let plan = engine.prepare_session_fork(id, saved.position())?;
    let sibling = engine.fork_session(plan)?;
    engine.generate_native_at_version(saved.version(), append(0), None)?;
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

// K holds token IDs. V at each position is the sum of all K up to that row.
// The final sum determines the greedy sample. Reusing even one old V row
// after a middle edit is observable, including on an unchanged suffix.
fn causal_graph(source: &str) -> anyhow::Result<String> {
    use nxrt_loader::proto::onnx::{
        AttributeProto, NodeProto, TensorProto, attribute_proto::AttributeType,
    };
    let mut model =
        onnx_std::textproto::from_textproto(&content_dependent_kv_fixture(source)?)?.to_proto()?;
    let graph = model.graph.as_mut().context("missing test graph")?;
    graph
        .node
        .retain(|node| node.output != ["logits"] && node.output != ["present.0.value"]);
    for (name, dims, value) in [
        ("time", vec![], 2_i64),
        ("axes", vec![1], 2),
        ("last", vec![], -1),
    ] {
        graph.initializer.push(TensorProto {
            name: name.into(),
            dims,
            data_type: 7,
            int64_data: vec![value],
            ..Default::default()
        });
    }
    graph.initializer.push(TensorProto {
        name: "threshold".into(),
        data_type: 1,
        float_data: vec![1.5],
        ..Default::default()
    });
    let mut emit = |op: &str, inputs: [&str; 2], output: &str, axis: Option<i64>| {
        graph.node.push(NodeProto {
            op_type: op.into(),
            input: inputs.map(str::to_owned).to_vec(),
            output: vec![output.into()],
            attribute: axis
                .map(|i| AttributeProto {
                    name: "axis".into(),
                    i: Some(i),
                    r#type: AttributeType::Int as i32,
                    ..Default::default()
                })
                .into_iter()
                .collect(),
            ..Default::default()
        });
    };
    emit("ReduceSum", ["past_key_values.0.key", "axes"], "base", None);
    emit("CumSum", ["current_kv", "time"], "partial", None);
    emit("Add", ["partial", "base"], "sums", None);
    emit(
        "Concat",
        ["past_key_values.0.value", "sums"],
        "present.0.value",
        Some(2),
    );
    emit("Gather", ["sums", "last"], "total", Some(2));
    emit("Sub", ["threshold", "total"], "below", None);
    emit("Sub", ["total", "threshold"], "above", None);
    emit("Concat", ["below", "above"], "logits", Some(2));
    Ok(onnx_std::textproto::to_textproto(
        &onnx_std::Model::from_proto(model)?,
    )?)
}

fn assert_causal_state(engine: &Engine, id: SessionId, prompt: &[TokenId], token: TokenId) {
    let native = engine.native_session.as_ref().unwrap();
    assert_eq!(native.current_len(), prompt.len());
    let history = &engine.native_sessions[&id].tokens;
    assert_eq!(history.len(), prompt.len() + 1);
    assert_eq!(&history[..prompt.len()], prompt);
    assert_eq!(history.last(), Some(&token));
    let (k, k_shape) = native.host_present_kv("past_key_values.0.key").unwrap();
    let (v, v_shape) = native.host_present_kv("past_key_values.0.value").unwrap();
    assert_eq!(k_shape, [1, 1, prompt.len(), 1]);
    assert_eq!(v_shape, k_shape);
    let mut sum = 0;
    for (i, &t) in prompt.iter().enumerate() {
        sum += t;
        assert_eq!(k[i], t as f32, "key row {i}");
        assert_eq!(v[i], sum as f32, "causal value row {i}");
    }
}

// The caller's clock advances once per completed peer request. The decoder
// has one lane. It knows nothing about the wait, the tool or file retention.
#[test]
fn dormant_export_preserves_the_live_peer_and_resumes_only_the_pending_delta() -> anyhow::Result<()>
{
    use std::io::Seek;
    let dir = long_fixture(causal_graph)?;
    let mut prompt = vec![0; INITIAL];
    prompt[0] = 1;
    for offload in [false, true] {
        let mut engine = cpu_engine_with_files(dir.path(), crate::NativeStateFilePolicy::Required)?;
        let waiting = engine.create_session()?;
        let peer = engine.create_session()?;
        engine.generate_in_session(waiting, request(prompt.clone(), SessionPromptMode::Full))?;
        let version = engine.native_session_version(waiting)?;
        assert_causal_state(&engine, waiting, &prompt, 0);

        let mut saved = None;
        let mut peer_history = Vec::new();
        for second in 0..60 {
            let delta = [1, second % 2];
            let result = engine
                .generate_in_session(peer, request(delta.to_vec(), SessionPromptMode::Append))?;
            peer_history.extend(delta);
            let sample = u32::from(second > 0);
            assert_eq!(result.token_ids.as_slice(), [sample]);
            assert_causal_state(&engine, peer, &peer_history, sample);
            peer_history.push(sample);
            if second == 0 && offload {
                let peer_version = engine.native_session_version(peer)?;
                let stamp = engine.native_access_counter;
                let mut file = tempfile::tempfile()?;
                let report =
                    engine.write_native_session_state(waiting, &mut file, Default::default())?;
                assert_eq!(report.bytes, file.stream_position()?);
                assert_eq!(report.logical_tokens, INITIAL + 1);
                assert_eq!(report.materialized_tokens, INITIAL);
                assert_eq!(engine.native_active_session, Some(peer));
                assert_eq!(engine.native_access_counter, stamp);
                assert_eq!(engine.native_session_version(peer)?, peer_version);
                assert_eq!(engine.native_session_version(waiting)?, version);
                assert_causal_state(&engine, peer, &delta, sample);
                let memory = engine.governor.memory().clone();
                let used = || {
                    nxrt_memory_governor::MemoryAuthority::used(
                        &memory,
                        nxrt_memory_api::Tier::Host,
                    )
                };
                let before = used();
                engine.close_session(waiting)?;
                let released = before - used();
                assert!(released >= (INITIAL * 2 * size_of::<f32>()) as u64);
                stale(&mut engine, version);
                eprintln!(
                    "idle file bytes={} released Host grant={released}",
                    report.bytes
                );
                saved = Some((file, report));
            }
        }

        let peer_stamp = engine.native_session_version(peer)?;
        let base = if let Some((mut file, report)) = saved {
            file.rewind()?;
            let restored = engine.create_session()?;
            assert_eq!(
                engine.restore_native_session_state(restored, &mut file, Default::default())?,
                report
            );
            assert_causal_state(&engine, restored, &prompt, 0);
            engine.native_session_version(restored)?
        } else {
            assert_eq!(engine.native_session_version(waiting)?, version);
            version
        };
        let result = engine.generate_native_at_version(
            base,
            request(vec![1], SessionPromptMode::Append),
            None,
        )?;
        let timing = result.timings.context("missing resume timings")?;
        assert_eq!(timing.cached_prompt_tokens, INITIAL);
        assert_eq!(timing.prompt_tokens, 2);
        assert_eq!(result.token_ids.as_slice(), [1]);
        let mut expected = prompt.clone();
        expected.extend([0, 1]);
        assert_causal_state(&engine, base.session_id(), &expected, 1);
        engine.generate_native_at_version(
            peer_stamp,
            request(vec![0], SessionPromptMode::Append),
            None,
        )?;
        peer_history.push(0);
        assert_causal_state(&engine, peer, &peer_history, 1);
    }
    Ok(())
}

#[test]
fn pinned_replacement_reuses_undo_under_pressure_and_refuses_a_stale_pin() -> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let dir = long_fixture(causal_graph)?;
    let mut engine = cpu_engine(dir.path())?;
    let id = engine.create_session()?;
    let mut prompt = vec![0; INITIAL];
    prompt[0] = 1;
    engine.generate_in_session(id, request(prompt.clone(), SessionPromptMode::Full))?;
    let memory = engine.governor.memory().clone();
    let before = memory.used(Tier::Host);
    let pin = engine.checkpoint_native_session(id)?;
    let base = pin.version();
    let held = memory.used(Tier::Host);
    let pressure = |engine: &Engine| {
        crate::engine::native_session_snapshot::reserve(
            &memory,
            engine.governor.snapshot().host_ram.headroom,
        )
    };
    let admit = |engine: &mut Engine| {
        NativeDecoderTurnParticipant::admit(engine, NativeSessionTarget::Conversation(id), &[0])
    };
    // Only the undo needs to fit. A real forward still needs working memory.
    let blocker = pressure(&engine)?;
    let turn = admit(&mut engine)?;
    assert!(matches!(turn.baseline, NativeTurnBaseline::Pinned { .. }));
    drop(blocker);
    turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    assert_eq!(memory.used(Tier::Host), held);
    drop(pin);
    assert_eq!(
        memory.used(Tier::Host),
        before,
        "abort retained the pin's lease"
    );
    let pin = engine.checkpoint_native_session(id)?;
    let mut edit = prompt.clone();
    edit[INITIAL / 2] = 1;
    let control = crate::GenerationControl::new();
    let stop = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    let cancelled = engine
        .generate_native_at_version(
            base,
            request(edit.clone(), SessionPromptMode::Full),
            Some(control),
        )
        .unwrap_err();
    assert!(
        cancelled.is::<crate::GenerationCancelled>(),
        "{cancelled:#}"
    );
    assert_eq!(engine.native_session_version(id)?, base);
    assert_causal_state(&engine, id, &prompt, 0);
    engine.generate_native_at_version(
        base,
        request(edit.clone(), SessionPromptMode::Full),
        None,
    )?;
    assert_causal_state(&engine, id, &edit, 1);
    let committed = engine.native_session_version(id)?;
    assert_ne!(committed, pin.version());
    let blocker = pressure(&engine)?;
    let Err(error) = admit(&mut engine) else {
        panic!("same-length stale pin authorized undo")
    };
    drop(blocker);
    assert!(
        format!("{error:#}").contains("atomic decoder prompt replacement"),
        "{error:#}"
    );
    assert_eq!(engine.native_session_version(id)?, committed);
    assert_causal_state(&engine, id, &edit, 1);
    engine.restore_native_session_checkpoint(&pin)?;
    assert_causal_state(&engine, id, &prompt, 0);
    Ok(())
}

#[test]
fn native_prefill_yields_to_short_rows_at_configured_boundaries() -> anyhow::Result<()> {
    use crate::ContinuousBatchEvent;
    use std::time::Instant;

    const LOG: usize = 512;
    const SHORT: usize = 64;
    const CHUNK: usize = 64;
    let fixture = long_fixture(causal_graph)?;
    let mut engine = Engine::from_dir(
        fixture.path(),
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: Some(3),
            ..EngineConfig::default()
        },
    )?;
    // The greedy result switches at a cumulative sum of two. Put one
    // contribution at each end to expose a lost or recycled chunk.
    let prompts = (0..=SHORT)
        .map(|index| {
            let len = if index == 0 { LOG } else { 16 };
            let mut ids = vec![0; len];
            ids[0] = 1;
            ids[len - 1] = (index % 2 == 0) as u32;
            request(ids, SessionPromptMode::Full)
        })
        .collect::<Vec<_>>();
    let mut reference = cpu_engine(fixture.path())?;
    let expected = prompts
        .iter()
        .cloned()
        .map(|r| reference.generate(r).map(|out| out.token_ids))
        .collect::<anyhow::Result<Vec<_>>>()?;
    assert_ne!(expected[0], expected[1]);

    // Warm both paths, then reverse the order for the second pair.
    for cap in [None, Some(CHUNK), None, Some(CHUNK), Some(CHUNK), None] {
        engine
            .native_session
            .as_mut()
            .unwrap()
            .set_prefill_chunk_size(cap);
        let mut batch = engine.continuous_batch_manager(3)?;
        let mut published = [None; SHORT + 1];
        let mut finished = [false; SHORT + 1];
        let start = Instant::now();
        let handles = prompts
            .iter()
            .cloned()
            .map(|r| batch.submit(r))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut turn = 0;
        while batch.has_pending_work() {
            turn += 1;
            assert!(turn <= SHORT + LOG / CHUNK + 1);
            batch.step()?;
            let elapsed = start.elapsed().as_micros();
            for event in batch.poll() {
                match event {
                    ContinuousBatchEvent::Token { handle, token } => {
                        let i = handles.iter().position(|h| *h == handle).unwrap();
                        assert_eq!(expected[i], [token.token_id]);
                        assert!(published[i].replace((turn, elapsed)).is_none());
                    }
                    ContinuousBatchEvent::Finished { handle, result } => {
                        let i = handles.iter().position(|h| *h == handle).unwrap();
                        assert_eq!(result.token_ids, expected[i]);
                        assert_eq!(result.prefix_cache_hit_len, 0);
                        assert!(published[i].is_some() && !finished[i]);
                        finished[i] = true;
                    }
                    ContinuousBatchEvent::Aborted { error, .. } => panic!("{error}"),
                }
            }
        }
        batch.drain()?;
        assert!(finished.into_iter().all(|done| done));
        let log = published[0].unwrap();
        let short = published[1..]
            .iter()
            .map(|v| v.unwrap().1)
            .collect::<Vec<_>>();
        eprintln!(
            "mixed_prefill cap={cap:?} log={log:?} turns={turn} total_us={} short_us={short:?}",
            start.elapsed().as_micros()
        );
        assert_eq!(
            batch.occupancy().steps as usize,
            SHORT + LOG.div_ceil(cap.unwrap_or(LOG))
        );
        if cap.is_some() {
            assert!(published[1].unwrap().0 < log.0);
            assert!(log.0 <= 1 + 2 * batch.max_batch() * (LOG / CHUNK));
        } else {
            assert_eq!(log.0, 2);
        }
    }
    Ok(())
}

#[test]
fn middle_edit_recomputes_the_entire_dependent_suffix_at_the_expected_version() -> anyhow::Result<()>
{
    let dir = long_fixture(causal_graph)?;
    let mut engine = cpu_engine(dir.path())?;
    let id = engine.create_session()?;
    let mut prompt = vec![0; INITIAL];
    prompt[0] = 1;
    let full = |ids: &[TokenId]| request(ids.to_vec(), SessionPromptMode::Full);
    let initial = engine.generate_in_session(id, full(&prompt))?;
    assert_eq!(initial.token_ids.as_slice(), [0]);
    assert_causal_state(&engine, id, &prompt, 0);
    let base = engine.native_session_version(id)?;
    let cut = INITIAL / 2;
    prompt[cut] = 1;
    // Inject cancellation after the old suffix was overwritten. Retrying the
    // same base must still be valid, with the original physical rows intact.
    let control = crate::GenerationControl::new();
    let stop = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    let err = engine
        .generate_native_at_version(base, full(&prompt), Some(control))
        .unwrap_err();
    assert!(err.is::<crate::GenerationCancelled>(), "{err:#}");
    assert_eq!(engine.native_session_version(id)?, base);
    prompt[cut] = 0;
    assert_causal_state(&engine, id, &prompt, 0);
    prompt[cut] = 1;
    let edited = engine.generate_native_at_version(base, full(&prompt), None)?;
    let timing = edited.timings.context("missing edit timings")?;
    assert_eq!(edited.prefix_cache_hit_len, cut);
    assert_eq!(timing.cached_prompt_tokens, cut);
    assert_eq!(timing.prompt_tokens, INITIAL - cut);
    assert_eq!(edited.token_ids.as_slice(), [1]);
    assert_causal_state(&engine, id, &prompt, 1);
    let mut fresh = cpu_engine(dir.path())?;
    let reference = fresh.create_session()?;
    let rebuilt = fresh.generate_in_session(reference, full(&prompt))?;
    assert_eq!(rebuilt.token_ids, edited.token_ids);
    assert_eq!(rebuilt.timings.unwrap().prompt_tokens, INITIAL);
    assert_causal_state(&fresh, reference, &prompt, 1);
    let version = engine.native_session_version(id)?;
    let before = engine.native_access_counter;
    let err = engine
        .generate_native_at_version(base, full(&prompt), None)
        .unwrap_err();
    assert!(err.is::<SessionVersionConflict>(), "{err:#}");
    assert_eq!(engine.native_access_counter, before);
    assert_eq!(engine.native_session_version(id)?, version);
    let response = engine.generate_native_at_version(
        version,
        request(vec![0], SessionPromptMode::Append),
        None,
    )?;
    prompt.extend([1, 0]);
    assert_eq!(response.prefix_cache_hit_len, INITIAL);
    assert_eq!(response.timings.unwrap().prompt_tokens, 2);
    fresh.reset_session(reference)?;
    let expected = fresh.generate_in_session(reference, full(&prompt))?;
    assert_eq!(expected.timings.unwrap().prompt_tokens, prompt.len());
    assert_causal_state(&fresh, reference, &prompt, 1);
    assert_eq!(response.token_ids, expected.token_ids);
    assert_causal_state(&engine, id, &prompt, 1);
    Ok(())
}

fn tiered_store(
    engine: &Engine,
    dir: &std::path::Path,
) -> anyhow::Result<std::sync::Arc<nxrt_kv::TieredPrefixStore>> {
    Ok(std::sync::Arc::new(
        engine
            .governor
            .open_tiered_prefix_store(nxrt_kv::TieredPrefixConfig {
                cache_dir: Some(dir.to_path_buf()),
                block_tokens: 3,
                // Keep three independent hybrid checkpoints (~642 KiB each).
                ram_max_bytes: 4 << 20,
                ssd_max_bytes: 4 << 20,
                ..Default::default()
            })?,
    ))
}

#[test]
fn persistent_prefix_tracks_external_weights_without_enabling_state_files() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let dir = tempfile::tempdir()?;
    for name in ["tokenizer.json", "inference_metadata.yaml"] {
        std::fs::copy(source.join(name), dir.path().join(name))?;
    }
    // Keep the model file and all port facts identical across loads. Only
    // change a token embedding inside the separately stored weight range.
    let mut graph = std::fs::read_to_string(source.join("model.onnx.textproto"))?;
    let start = graph.find("name: \"transformer.wte.weight\"").unwrap();
    let raw = start + graph[start..].find("raw_data:").unwrap();
    let end = raw + graph[raw..].find('\n').unwrap();
    graph.replace_range(
        raw..end,
        r#"external_data { key: "location" value: "embedding.bin" }
    external_data { key: "length" value: "2048" }
    data_location: EXTERNAL"#,
    );
    std::fs::write(dir.path().join("model.onnx.textproto"), graph)?;
    let load = |weight: f32| -> anyhow::Result<GenerateResult> {
        let mut data = vec![0u8; 2048];
        data[64..68].copy_from_slice(&weight.to_le_bytes());
        std::fs::write(dir.path().join("embedding.bin"), data)?;
        let mut engine = Engine::from_dir(
            dir.path(),
            EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                native_state_files: crate::NativeStateFilePolicy::Disabled,
                native_decode_batch: Some(2),
                kv_cache_dir: Some(dir.path().join("blocks")),
                kv_cache_block_tokens: Some(3),
                ..Default::default()
            },
        )?;
        assert!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .state_identity
                .is_none()
        );
        assert!(
            engine
                .native_session
                .as_mut()
                .unwrap()
                .supports_tiered_prefix_blocks(None)
        );
        let id = engine.create_session()?;
        let result =
            engine.generate_in_session(id, request((1..=7).collect(), SessionPromptMode::Full))?;
        let mut output = Vec::new();
        let error = engine
            .write_native_session_state(id, &mut output, Default::default())
            .unwrap_err();
        assert!(
            error.to_string().contains("state files are disabled"),
            "{error:#}"
        );
        assert!(output.is_empty());
        engine.flush_tiered_prefix_cache();
        let stats = engine.tiered_prefix_cache_stats().unwrap();
        assert!(stats.ssd_blocks > 0, "{stats:?}");
        Ok(result)
    };
    let a = load(1.)?;
    assert_eq!(a.prefix_cache_hit_len, 0);
    assert_eq!(load(1.)?.prefix_cache_hit_len, 6);
    let b = load(-1.)?;
    assert_eq!(
        b.prefix_cache_hit_len, 0,
        "the old weights cannot supply this prefix"
    );
    for (weight, expected) in [(1., a), (-1., b)] {
        let warm = load(weight)?;
        assert_eq!(warm.prefix_cache_hit_len, 6);
        assert_eq!(warm.token_ids, expected.token_ids);
    }
    Ok(())
}

#[test]
fn persistent_prefix_shares_content_proof_across_file_policies_and_batch_slots()
-> anyhow::Result<()> {
    use crate::NativeStateFilePolicy::{Disabled, Required};
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let dir = tempfile::tempdir()?;
    let open = |policy, bytes| {
        Engine::from_dir(
            &source,
            EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                native_decode_batch: Some(2),
                native_state_files: policy,
                kv_cache_dir: Some(dir.path().join("blocks")),
                kv_cache_disk_bytes: Some(bytes),
                kv_cache_block_tokens: Some(3),
                ..Default::default()
            },
        )
    };
    let req = || request((1..=7).collect(), SessionPromptMode::Full);
    let mut writer = open(Required, 4 << 20)?;
    let id = writer.create_session()?;
    let expected = writer.generate_in_session(id, req())?;
    let content = writer
        .native_session
        .as_ref()
        .unwrap()
        .state_identity
        .unwrap();
    assert_eq!(writer.tiered_prefix_identity.content, Some(content));
    writer.flush_tiered_prefix_cache();
    drop(writer);

    // With no disk tier, an engine-local RAM store needs no content scan.
    for (bytes, expected_hit) in [(0, 0), (4 << 20, 6)] {
        let mut reader = open(Disabled, bytes)?;
        assert_eq!(
            reader.tiered_prefix_identity.content,
            (bytes > 0).then_some(content)
        );
        let mut manager = reader.continuous_batch_manager(2)?;
        let actual = crate::batched::finish_batch_request(&mut manager, req())?;
        assert_eq!(actual.prefix_cache_hit_len, expected_hit);
        assert_eq!(actual.token_ids, expected.token_ids);
        let next = crate::batched::finish_batch_request(&mut manager, req())?;
        assert_eq!(next.prefix_cache_hit_len, 6);
    }
    Ok(())
}

#[test]
fn prefix_scope_partitions_recurrent_cuts_and_survives_fork_and_reset() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let a = crate::PrefixCacheScope::new([0; 32]);
    let b = crate::PrefixCacheScope::new([1; 32]);
    let prompt = || {
        let mut input = request(vec![1, 2, 3, 4, 5, 6, 7], SessionPromptMode::Full);
        input.options.semantic_prefix_len = Some(3);
        input
    };
    let parent = engine.create_native_session_in_scope(a)?;
    let cold = engine.generate_in_session(parent, prompt())?;
    assert_eq!(cold.prefix_cache_hit_len, 0);
    let plan = engine.prepare_session_fork(parent, engine.session_position(parent)?)?;
    let child = engine.fork_session(plan)?;
    engine.close_session(parent)?;
    engine.reset_session(child)?;
    // No other partition has an entry yet. A defaulted child would miss.
    let hit = engine.generate_in_session(child, prompt())?;
    assert_eq!(hit.prefix_cache_hit_len, 3);
    assert_eq!(hit.token_ids, cold.token_ids);
    for (scope, expected) in [
        (None, 0),
        (Some(b), 0),
        (Some(a), 3),
        (Some(b), 3),
        (None, 3),
    ] {
        let id = match scope {
            Some(scope) => engine.create_native_session_in_scope(scope)?,
            None => engine.create_session()?,
        };
        let result = engine.generate_in_session(id, prompt())?;
        assert_eq!(result.prefix_cache_hit_len, expected);
        assert_eq!(result.token_ids, cold.token_ids);
        engine.close_session(id)?;
    }
    Ok(())
}

#[test]
fn prefix_scope_partitions_ram_and_reopened_ssd_blocks() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let cache = dir.path().join("cache");
    engine.tiered_prefix_store = Some(tiered_store(&engine, &cache)?);
    let a = crate::PrefixCacheScope::new([0; 32]);
    let b = crate::PrefixCacheScope::new([1; 32]);
    let prompt = || request(vec![1, 2, 3, 4, 5, 6, 7], SessionPromptMode::Full);
    let parent = engine.create_native_session_in_scope(a)?;
    let cold = engine.generate_in_session(parent, prompt())?;
    assert_eq!(cold.prefix_cache_hit_len, 0);
    engine.close_session(parent)?;
    let ordinary = engine.create_session()?;
    assert_eq!(
        engine
            .generate_in_session(ordinary, prompt())?
            .prefix_cache_hit_len,
        0
    );
    engine.flush_tiered_prefix_cache();
    let reopened = tiered_store(&engine, &cache)?;
    engine.tiered_prefix_store = Some(reopened.clone());
    assert_eq!(reopened.stats().ssd_blocks, 2, "{:?}", reopened.stats());
    for (scope, expected) in [(b, 0), (a, 6), (b, 6)] {
        let id = engine.create_native_session_in_scope(scope)?;
        let result = engine.generate_in_session(id, prompt())?;
        assert_eq!(
            result.prefix_cache_hit_len,
            expected,
            "{:?}",
            reopened.stats()
        );
        assert_eq!(result.token_ids, cold.token_ids);
        engine.close_session(id)?;
    }
    assert_eq!(reopened.stats().ssd_hits, 1);
    assert_eq!(reopened.stats().ram_hits, 1);
    Ok(())
}

#[test]
fn fork_inherited_prefix_survives_a_longer_radix_hit() -> anyhow::Result<()> {
    verify_fork_prefix_origin(false)
}

#[test]
fn fork_inherited_prefix_survives_a_longer_ssd_hit() -> anyhow::Result<()> {
    verify_fork_prefix_origin(true)
}

fn verify_fork_prefix_origin(tiered: bool) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let parent = engine.create_session()?;
    let initial =
        engine.generate_in_session(parent, request(vec![1, 2, 3], SessionPromptMode::Full))?;
    let base = engine.native_session_version(parent)?;
    let position = engine.session_position(parent)?;
    assert_eq!(position.get(), 4);
    let plan = engine.prepare_session_fork(parent, position)?;
    let child = engine.fork_session(plan)?;
    let plan = engine.prepare_session_fork(parent, position)?;
    let sibling = engine.fork_session(plan)?;

    // Pre-populate equal and edited histories outside this fork family.
    let cache = dir.path().join("cache");
    if tiered {
        engine.tiered_prefix_store = Some(tiered_store(&engine, &cache)?);
    }
    let full = |pending| {
        let mut req = request(vec![1, 2, 3, pending, 5, 6, 7], SessionPromptMode::Full);
        req.options.semantic_prefix_len = (!tiered).then_some(6);
        req
    };
    let pending = initial.token_ids[0];
    for token in [pending, pending ^ 1] {
        let peer = engine.create_session()?;
        engine.generate_in_session(peer, full(token))?;
        engine.close_session(peer)?;
    }
    if tiered {
        engine.flush_tiered_prefix_cache();
        engine.tiered_prefix_store = Some(tiered_store(&engine, &cache)?);
    } else {
        // An unhinted request must also extend the inherited version even
        // when an unrelated session has published a longer complete cut.
        let plan = engine.prepare_session_fork(parent, position)?;
        let automatic = engine.fork_session(plan)?;
        let mut req = full(pending);
        req.options.semantic_prefix_len = None;
        let before = engine.native_recurrent_prefix_stats.lookups;
        let result = engine.generate_in_session(automatic, req)?;
        assert_eq!(result.prefix_cache_hit_len, 3);
        assert_eq!(engine.native_recurrent_prefix_stats.lookups, before);
        assert!(
            engine
                .checkpoint_native_session(automatic)?
                .fork_point
                .is_some()
        );
        engine.close_session(automatic)?;
    }
    // The fork can export its own longer boundary for unrelated readers.
    let extended = || {
        let mut req = request(
            vec![1, 2, 3, pending, 5, 6, 7, 8, 9, 10],
            SessionPromptMode::Full,
        );
        req.options.semantic_prefix_len = (!tiered).then_some(9);
        req
    };
    let result = engine.generate_committed_stream_with_tool_policy_callbacks(
        Some(child),
        extended(),
        ToolCallPolicy::Disabled,
        crate::pipeline::StreamingGenerationControl::new(),
        None,
        None,
    )?;
    let selected = engine.checkpoint_native_session(child)?;
    assert!(selected.fork_point.is_some());
    assert_eq!(
        result.prefix_cache_hit_len, 3,
        "must extend the inherited physical state"
    );
    assert_eq!(engine.native_recurrent_prefix_stats.restored_tokens, 0);
    if let Some(store) = &engine.tiered_prefix_store {
        assert_eq!(store.stats().restored_tokens, 0);
        assert_eq!(store.stats().ssd_hits, 0);
    }

    // Editing only the pending token breaks ancestry. The sibling can
    // still use the unrelated six-row cut, but it cannot be promoted.
    let replacement = engine.generate_in_session(sibling, full(pending ^ 1))?;
    assert_eq!(replacement.prefix_cache_hit_len, 6);
    let edited = engine.checkpoint_native_session(sibling)?;
    assert!(edited.fork_point.is_none());
    assert!(
        engine
            .promote_native_session_checkpoint(base, &edited)
            .is_err()
    );
    assert_eq!(engine.native_session_version(parent)?, base);
    let next = engine.promote_native_session_checkpoint(base, &selected)?;
    assert_ne!(next, base);
    let adopted = engine.checkpoint_native_session(parent)?;
    assert_eq!(adopted.tokens.as_slice(), selected.tokens.as_slice());
    assert_eq!(engine.native_session_version(sibling)?, edited.version());
    let reader = engine.create_session()?;
    let reuse = engine.generate_in_session(reader, extended())?;
    assert_eq!(reuse.prefix_cache_hit_len, 9);
    assert_eq!(reuse.token_ids, result.token_ids);
    Ok(())
}

#[test]
fn tiered_prefix_respects_group_denial_even_with_a_recurrent_sidecar() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), false)?;
    let store = tiered_store(&engine, &dir.path().join("cache"))?;
    engine.tiered_prefix_store = Some(store.clone());
    assert!(!engine.prefix_reuse_permitted());
    assert!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .supports_tiered_prefix_blocks(None)
    );
    for _ in 0..2 {
        let id = engine.create_session()?;
        let result = engine.generate_in_session(
            id,
            request(vec![1, 2, 3, 4, 5, 6, 7], SessionPromptMode::Full),
        )?;
        assert_eq!(result.prefix_cache_hit_len, 0);
        assert_eq!(store.stats(), nxrt_kv::TieredPrefixStats::default());
    }
    Ok(())
}

#[test]
fn tiered_export_admits_the_complete_hybrid_checkpoint_or_nothing() -> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{LeaseLedger, MemoryLedger};
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), true)?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(vec![1, 2, 3, 4], SessionPromptMode::Full))?;
    let native = engine.native_session.as_mut().unwrap();
    let before = native.snapshot_past()?.host_contents();
    let len = native.current_len();
    let export = |session: &mut crate::native_decode::NativeDecodeSession, bytes| {
        let ledger = LeaseLedger::new(0, bytes, 0);
        let memory = MemoryLedger::new(ledger.clone());
        let result = session.export_tiered_prefix_block(None, Some("hybrid"), &memory);
        (ledger, result)
    };
    let (_, baseline) = export(native, 4 << 20);
    let (expected, _lease) = baseline?;
    let size = expected.total_bytes();
    assert!(size > expected.kv_bytes.len() as u64);
    let encoded = crate::native_decode::NativeDecodeSession::tiered_frames_encoded_on_thread;
    let start = encoded();
    let (short, refused) = export(native, size - 1);
    let err = refused.expect_err("the combined frame grant must fit");
    assert_eq!(encoded(), start, "a refused export serialized state");
    assert!(err.is::<nxrt_memory_api::MemoryError>(), "{err:#}");
    assert_eq!(short.used(Tier::Host), 0);
    assert_eq!(native.current_len(), len);
    assert!(native.snapshot_past()?.host_contents() == before);
    let (exact, retried) = export(native, size);
    let (block, lease) = retried?;
    assert_eq!(encoded(), start + 2, "one primary and one recurrent frame");
    assert!(block == expected);
    assert_eq!(exact.used(Tier::Host), size);
    drop((block, lease));
    assert_eq!(exact.used(Tier::Host), 0);
    Ok(())
}

fn exchange_frame_contents(block: &mut nxrt_kv::TieredPrefixBlock) {
    let sidecar = block.recurrent_sidecar.as_mut().unwrap();
    assert!(sidecar.len() > 8);
    // Keep both frame headers valid and preserve the complete tensor inventory.
    std::mem::swap(&mut block.kv_bytes, sidecar);
    block.kv_bytes[..4].swap_with_slice(&mut sidecar[..4]);
}

#[test]
fn tiered_restore_rejects_misplaced_state_before_replacing_a_live_cut() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), true)?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(vec![1, 2, 3, 4, 5], SessionPromptMode::Full))?;
    let native = engine.native_session.as_mut().unwrap();
    let (mut block, _lease) =
        native.export_tiered_prefix_block(None, Some("hybrid"), engine.governor.memory())?;
    let expected = native.snapshot_past()?.host_contents();
    exchange_frame_contents(&mut block);
    engine.generate_in_session(id, request(vec![1, 2, 3], SessionPromptMode::Full))?;
    let native = engine.native_session.as_mut().unwrap();
    let before = native.snapshot_past()?.host_contents();
    let len = native.current_len();
    assert_ne!(len, block.token_len);
    let err = native
        .import_tiered_prefix_block(&block, None, None)
        .unwrap_err();
    assert!(err.to_string().contains("sidecar"), "{err}");
    assert_eq!(native.current_len(), len);
    assert!(native.snapshot_past()?.host_contents() == before);
    exchange_frame_contents(&mut block);
    let valid = std::mem::take(&mut block.token_len);
    assert!(
        native
            .import_tiered_prefix_block(&block, None, None)
            .is_err()
    );
    assert_eq!(native.current_len(), len);
    block.token_len = valid;
    native.import_tiered_prefix_block(&block, None, None)?;
    assert_eq!(native.current_len(), block.token_len);
    assert!(native.snapshot_past()?.host_contents() == expected);
    Ok(())
}

#[test]
fn tiered_recovery_skips_incompatible_blocks_in_a_named_turn() -> anyhow::Result<()> {
    verify_tiered_recovery(false)
}

#[test]
fn tiered_recovery_skips_incompatible_blocks_in_a_batch_slot() -> anyhow::Result<()> {
    verify_tiered_recovery(true)
}

fn verify_tiered_recovery(batched: bool) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let cache = dir.path().join("cache");
    let mut engine = compressed_native_engine_with_batch(dir.path(), true, batched.then_some(2))?;
    let prompt = (1..=13).collect::<Vec<TokenId>>();
    let req = || request(prompt.clone(), SessionPromptMode::Full);
    let store = tiered_store(&engine, &cache)?;
    let (chain, sig) = engine
        .native_session
        .as_mut()
        .unwrap()
        .tiered_prefix_block_chain(
            engine.tiered_prefix_identity,
            None,
            &prompt,
            store.block_tokens(),
        );
    assert!(sig.is_some());
    for (len, hash) in chain {
        let id = engine.create_session()?;
        engine.generate_in_session(id, request(prompt[..len].to_vec(), SessionPromptMode::Full))?;
        let (mut block, lease) = engine
            .native_session
            .as_mut()
            .unwrap()
            .export_tiered_prefix_block(None, sig.as_deref(), engine.governor.memory())?;
        assert_eq!(block.token_len, len);
        if len > 6 {
            exchange_frame_contents(&mut block);
        }
        store.put(hash, block, lease)?;
        engine.close_session(id)?;
    }
    store.flush();
    assert_eq!(store.stats().ssd_blocks, 4);
    drop(store);
    let reference = engine.create_session()?;
    let mut cold = req();
    cold.options.cold_start = true;
    let expected = engine.generate_in_session(reference, cold)?;
    engine.close_session(reference)?;
    let store = tiered_store(&engine, &cache)?;
    engine.tiered_prefix_store = Some(store.clone());
    let result = if batched {
        let mut manager = engine.continuous_batch_manager(2)?;
        crate::batched::finish_batch_request(&mut manager, req())?
    } else {
        let live = engine.create_session()?;
        engine.generate_in_session(live, request(prompt[..2].to_vec(), SessionPromptMode::Full))?;
        engine.generate_in_session(live, req())?
    };
    assert_eq!(result.token_ids, expected.token_ids);
    assert_eq!(result.prefix_cache_hit_len, 6);
    let stats = store.stats();
    assert_eq!(stats.restored_tokens, 6);
    assert_eq!(stats.ssd_hits, 3, "read 12, 9, 6 and stop before 3");
    assert_eq!(stats.corrupt_rejections, 0, "storage checks all passed");
    Ok(())
}

#[test]
fn scoped_serving_discards_temporary_owners_and_preserves_live_sessions() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    engine.native_retention = NativeSessionRetention::Lru(1);
    let scope = crate::PrefixCacheScope::new([9; 32]);
    let live = engine.create_native_session_in_scope(scope)?;
    let full = || request((1..=7).collect(), SessionPromptMode::Full);
    let original = engine.generate_in_session(live, full())?;
    let version = engine.native_session_version(live)?;
    let error = engine
        .serve_in_scope(scope, full().into(), Default::default())
        .unwrap_err();
    assert!(error.is::<crate::NativeSessionLimit>(), "{error:#}");
    assert_eq!(version, engine.native_session_version(live)?);

    engine.require_explicit_session_close();
    let mut wrong = crate::ServingRequest::from(full());
    wrong.session_id = Some(live);
    let error = engine
        .serve_in_scope(scope, wrong, Default::default())
        .unwrap_err();
    assert!(error.to_string().contains("standalone prompt"));
    let mut seed = full();
    seed.options.semantic_prefix_len = Some(5);
    let mut aborted = crate::ServingRequest::from(seed.clone());
    let stop = aborted.control.clone();
    aborted.control = aborted.control.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    let error = engine
        .serve_in_scope(scope, aborted, Default::default())
        .unwrap_err();
    assert!(error.is::<crate::GenerationCancelled>(), "{error:#}");
    assert_eq!(engine.native_sessions.len(), 1);
    assert_eq!(engine.recurrent_prefix_cache_stats().stores, 0);
    assert_eq!(version, engine.native_session_version(live)?);

    let committed = engine.serve_in_scope(scope, seed.into(), Default::default())?;
    assert_eq!(committed.token_ids, original.token_ids);
    assert_eq!(committed.prefix_cache_hit_len, 0);
    assert_eq!(committed.retained_cache_tokens, 0);
    assert_eq!(engine.native_sessions.len(), 1);
    assert!(engine.native_active_session.is_none());
    assert!(engine.native_default_session.is_none());
    assert_eq!(engine.native_slot_state().unwrap().materialized_tokens, 0);
    let peer = engine.serve_in_scope(scope, full().into(), Default::default())?;
    assert_eq!(peer.prefix_cache_hit_len, 5);
    assert_eq!(peer.token_ids, original.token_ids);
    assert_eq!(engine.native_sessions.len(), 1);
    assert_eq!(version, engine.native_session_version(live)?);
    let resumed = engine.generate_native_at_version(
        version,
        request(vec![8], SessionPromptMode::Append),
        None,
    )?;
    assert_eq!(resumed.prefix_cache_hit_len, 7);
    Ok(())
}

#[test]
fn recurrent_batch_shares_exact_cuts_in_both_directions() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine_with_batch(dir.path(), true, Some(2))?;
    let a = crate::PrefixCacheScope::new([7; 32]);
    let b = crate::PrefixCacheScope::new([8; 32]);
    let full = || request((1..=7).collect(), SessionPromptMode::Full);
    let source = engine.create_native_session_in_scope(a)?;
    let mut seed = full();
    seed.options.semantic_prefix_len = Some(3);
    let expected = engine.generate_in_session(source, seed)?;
    engine.close_session(source)?;

    let mut batch = engine.continuous_batch_manager(2)?;
    let mut extend = full();
    extend.options.semantic_prefix_len = Some(5);
    let first = batch.submit_in_scope(extend, a, Default::default())?;
    let other = batch.submit_in_scope(full(), b, Default::default())?;
    while batch.has_pending_work() {
        batch.step()?;
    }
    batch.drain()?;
    let mut results = std::collections::HashMap::new();
    for event in batch.poll() {
        match event {
            crate::ContinuousBatchEvent::Finished { handle, result } => {
                assert_eq!(result.token_ids, expected.token_ids);
                results.insert(handle, result.prefix_cache_hit_len);
            }
            crate::ContinuousBatchEvent::Aborted { error, .. } => anyhow::bail!("{error}"),
            _ => {}
        }
    }
    assert_eq!(results[&first], 3);
    assert_eq!(results[&other], 0);
    // A hit cannot supply the logits at its own last token.
    let short = request((1..=5).collect(), SessionPromptMode::Full);
    let handle = batch.submit_in_scope(short, a, Default::default())?;
    assert_eq!(
        crate::batched::finish_batch_handle(&mut batch, handle)?.prefix_cache_hit_len,
        3
    );
    drop(batch);
    let peer = engine.create_native_session_in_scope(a)?;
    let result = engine.generate_in_session(peer, full())?;
    assert_eq!(result.prefix_cache_hit_len, 5);
    assert_eq!(result.token_ids, expected.token_ids);
    assert_eq!(engine.recurrent_prefix_cache_stats().stores, 2);
    assert_eq!(engine.recurrent_prefix_cache_stats().restored_tokens, 11);
    Ok(())
}

#[test]
fn recurrent_batch_discards_provisional_cuts_and_respects_reuse_policy() -> anyhow::Result<()> {
    for reusable in [false, true] {
        let dir = tempfile::tempdir()?;
        let mut engine = compressed_native_engine_with_batch(dir.path(), reusable, Some(2))?;
        let mut req = request((1..=7).collect(), SessionPromptMode::Full);
        req.options.semantic_prefix_len = Some(4);
        let mut batch = engine.continuous_batch_manager(2)?;
        if reusable {
            let cancelled = batch.submit(req.clone())?;
            batch.step()?;
            assert_eq!(batch.diagnostic()?.rows[0].resident_tokens, 4);
            assert!(batch.cancel(cancelled)?);
            assert!(
                matches!(batch.poll().as_slice(), [crate::ContinuousBatchEvent::Aborted { handle, .. }] if *handle == cancelled)
            );
            let mut bad = req.clone();
            bad.prompt = GeneratePrompt::TokenIds(vec![1, 2, 3, 4, 5, 6, u32::MAX]);
            let failed = batch.submit(bad)?;
            while batch.has_pending_work() {
                batch.step()?;
            }
            batch.drain()?;
            assert!(
                matches!(batch.poll().as_slice(), [crate::ContinuousBatchEvent::Aborted { handle, .. }] if *handle == failed)
            );
        }
        let mut cold = req.clone();
        cold.options.cold_start = true;
        let oracle = crate::batched::finish_batch_request(&mut batch, cold.clone())?;
        let retry = crate::batched::finish_batch_request(&mut batch, req.clone())?;
        assert_eq!(retry.prefix_cache_hit_len, 0);
        assert_eq!(retry.token_ids, oracle.token_ids);
        assert_eq!(
            crate::batched::finish_batch_request(&mut batch, cold)?.prefix_cache_hit_len,
            0
        );
        req.options.semantic_prefix_len = None;
        let warm = crate::batched::finish_batch_request(&mut batch, req)?;
        assert_eq!(warm.prefix_cache_hit_len, if reusable { 4 } else { 0 });
        assert_eq!(warm.token_ids, oracle.token_ids);
        drop(batch);
        let stats = engine.recurrent_prefix_cache_stats();
        assert_eq!(stats.stores, u64::from(reusable));
        if !reusable {
            assert_eq!(stats.lookups, 0);
        }
    }
    Ok(())
}

#[test]
fn recurrent_batch_prefers_longer_blocks_and_caps_hinted_recovery() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine_with_batch(dir.path(), true, Some(2))?;
    let store = tiered_store(&engine, &dir.path().join("blocks"))?;
    engine.tiered_prefix_store = Some(store.clone());
    let full = || request((1..=7).collect(), SessionPromptMode::Full);
    let mut batch = engine.continuous_batch_manager(2)?;
    let oracle = crate::batched::finish_batch_request(&mut batch, full())?;
    assert_eq!(store.stats().puts, 1);
    // Ignore the six-token block to capture an earlier exact cut.
    for (hint, hit) in [(Some(5), 0), (None, 6), (Some(6), 6), (None, 6)] {
        let mut req = full();
        req.options.semantic_prefix_len = hint;
        let result = crate::batched::finish_batch_request(&mut batch, req)?;
        assert_eq!(result.prefix_cache_hit_len, hit);
        assert_eq!(result.token_ids, oracle.token_ids);
    }
    drop(batch);
    assert_eq!(store.stats().restored_tokens, 12);
    let stats = engine.recurrent_prefix_cache_stats();
    assert_eq!(stats.stores, 2);
    assert_eq!(stats.restored_tokens, 6);
    Ok(())
}

#[test]
fn recurrent_batch_slot_keeps_funding_through_eviction_and_rollback() -> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;

    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine_with_batch(dir.path(), true, Some(2))?;
    let mut seed = request((1..=7).collect(), SessionPromptMode::Full);
    seed.options.semantic_prefix_len = Some(4);
    let mut manager = engine.continuous_batch_manager(2)?;
    crate::batched::finish_batch_request(&mut manager, seed)?;
    drop(manager);

    let pressure = engine
        .governor
        .memory()
        .pressure_registry(Tier::Host)
        .unwrap();
    let native = engine.native_session.as_mut().unwrap();
    let key = native_semantic_prefix_key(native, None, &[1, 2, 3, 4]);
    let (_, entry) = engine.prefix_cache.lookup(&key).unwrap();
    let contents = entry.snapshot.host_contents();
    let mut slot = crate::native_decode::NativeSlotState::empty();
    slot.assign();
    native.with_slot_state(&mut slot, |s| {
        s.restore_affine_host_snapshot(&entry.snapshot, &entry.origin)
    })?;
    drop(entry);
    assert!(native.snapshot_funding().is_none());
    let mut rollback = native.clone_slot_state(&slot)?;
    slot.deactivate();
    pressure.reclaim(u64::MAX)?;
    assert!(
        engine.prefix_cache.lookup(&key).is_none(),
        "the index must be free to evict a restored cut"
    );
    native.with_slot_state(&mut rollback, |s| {
        assert!(s.snapshot_funding().is_some());
        assert_eq!(s.current_len(), 4);
        assert_eq!(s.snapshot_past()?.host_contents(), contents);
        Ok(())
    })?;
    assert!(native.snapshot_funding().is_none());
    rollback.deactivate();
    rollback.assign();
    native.with_slot_state(&mut rollback, |s| {
        assert!(s.snapshot_funding().is_none());
        assert_eq!(s.current_len(), 0);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn recurrent_auto_reuse_is_scoped_and_leaves_a_logits_row() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let scope = crate::PrefixCacheScope::new([7; 32]);
    let full = |ids: &[TokenId]| request(ids.to_vec(), SessionPromptMode::Full);
    let prompt = [1, 2, 3, 4, 5, 6, 7];
    // No checkpoint has ever been published. An ordinary request should
    // not touch the index or split prefill.
    let fresh = engine.create_native_session_in_scope(scope)?;
    let expected = engine.generate_in_session(fresh, full(&prompt))?;
    assert_eq!(engine.native_recurrent_prefix_stats.lookups, 0);
    engine.close_session(fresh)?;
    for cut in [3, 5] {
        let source = engine.create_native_session_in_scope(scope)?;
        let mut seed = full(&prompt);
        seed.options.semantic_prefix_len = Some(cut);
        engine.generate_in_session(source, seed)?;
        engine.close_session(source)?;
    }
    let peer = engine.create_native_session_in_scope(scope)?;
    let stream = engine.generate_committed_stream_with_tool_policy_callbacks(
        Some(peer),
        full(&prompt),
        ToolCallPolicy::Disabled,
        crate::pipeline::StreamingGenerationControl::new(),
        None,
        None,
    )?;
    assert_eq!(stream.prefix_cache_hit_len, 5);
    assert_eq!(stream.timings.unwrap().prompt_tokens, 2);
    assert_eq!(stream.token_ids, expected.token_ids);
    let before = engine.native_recurrent_prefix_stats.lookups;
    let appended = engine.generate_in_session(peer, request(vec![8], SessionPromptMode::Append))?;
    assert_eq!(appended.prefix_cache_hit_len, 7);
    assert_eq!(engine.native_recurrent_prefix_stats.lookups, before);

    // The five-token checkpoint lacks logits. A five-token prompt must
    // use the complete three-token cut and evaluate both remaining rows.
    let short = engine.generate_in_session(peer, full(&prompt[..5]))?;
    assert_eq!(short.prefix_cache_hit_len, 3);
    assert_eq!(short.timings.unwrap().prompt_tokens, 2);
    let mut cold = full(&prompt[..5]);
    cold.options.cold_start = true;
    let id = engine.create_native_session_in_scope(scope)?;
    let oracle = engine.generate_in_session(id, cold)?;
    assert_eq!(oracle.prefix_cache_hit_len, 0);
    assert_eq!(oracle.token_ids, short.token_ids);
    let other = engine.create_native_session_in_scope(crate::PrefixCacheScope::new([8; 32]))?;
    let default = engine.create_session()?;
    for id in [other, default] {
        let result = engine.generate_in_session(id, full(&prompt))?;
        assert_eq!(result.prefix_cache_hit_len, 0);
        assert_eq!(result.token_ids, expected.token_ids);
    }
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 2);
    Ok(())
}

#[test]
fn recurrent_auto_reuse_restores_the_original_turn_on_cancel() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let prompt = [1, 2, 3, 4, 5, 6, 7];
    let full = || request(prompt.to_vec(), SessionPromptMode::Full);
    let mut seed = full();
    seed.options.semantic_prefix_len = Some(5);
    let source = engine.create_session()?;
    let expected = engine.generate_in_session(source, seed)?;
    engine.close_session(source)?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(vec![1, 2, 8], SessionPromptMode::Full))?;
    let version = engine.native_session_version(id)?;
    let original = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_past()?
        .host_contents();
    let cancel = crate::GenerationControl::new();
    let stop = cancel.clone();
    let control = cancel.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    let error = engine
        .generate_native_at_version(version, full(), Some(control))
        .unwrap_err();
    assert!(error.is::<crate::GenerationCancelled>(), "{error:#}");
    assert_eq!(engine.native_recurrent_prefix_stats.restored_tokens, 5);
    assert_eq!(engine.native_session_version(id)?, version);
    assert!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents()
            == original
    );
    let retry = engine.generate_native_at_version(version, full(), None)?;
    assert_eq!(retry.prefix_cache_hit_len, 5);
    assert_eq!(retry.token_ids, expected.token_ids);
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    Ok(())
}

#[test]
fn recurrent_joint_prefix_retries_blocks_when_radix_undo_is_refused() -> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let dir = tempfile::tempdir()?;
    let mut engine = cpu_prefix_engine()?;
    let memory = engine.governor.memory().clone();
    let store = tiered_store(&engine, dir.path())?;
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(tokens[..3].to_vec(), SessionPromptMode::Full))?;
    let version = engine.native_session_version(id)?;
    let native = engine.native_session.as_mut().unwrap();
    let original = native.snapshot_past()?;
    assert!(original.cpu_kv_snapshot().is_some());
    // Seed both representations from the same forward history. A radix
    // restore overwrites the CPU bank. The block can append to its free tail.
    let (chain, sig) = native.tiered_prefix_block_chain(
        engine.tiered_prefix_identity,
        None,
        &tokens,
        store.block_tokens(),
    );
    native.prefill_prefix(&tokens[3..6])?;
    let expected = native.snapshot_past()?;
    let (block, lease) = native.export_tiered_prefix_block(None, sig.as_deref(), &memory)?;
    let hash = chain.iter().find(|(n, _)| *n == 6).unwrap().1;
    store.put(hash, block, lease)?;
    store.flush();
    // Another reader pins the block. Without it the governor can evict
    // these rows to fund a complete rollback snapshot for the radix hit.
    let _reader = store.get(hash, sig.as_deref()).unwrap();
    let key = native_semantic_prefix_key(native, None, &tokens[..6]);
    let six = Arc::new(NativePrefixSnapshot::capture(native, &memory, &key)?);
    native.prefill_prefix(&tokens[6..7])?;
    let key = native_semantic_prefix_key(native, None, &tokens[..7]);
    let seven = Arc::new(NativePrefixSnapshot::capture(native, &memory, &key)?);
    native.rewind(3)?;
    let payload =
        native.snapshot_reservation_for(crate::native_decode::NativeSnapshotPurpose::Retained)?;
    assert!(payload > 0);
    let target = NativeSessionTarget::Conversation(id);
    // First miss a longer block at nine. Then test an equal-length block
    // when the snapshot payload fits but its descriptors cannot be admitted.
    // Finally let the radix hit win the tie without looking at the store.
    for (peer, prompt, budget, reads) in [
        (&seven, &tokens[..], Some(0), 2),
        (&six, &tokens[..7], Some(payload), 1),
        (&six, &tokens[..7], None, 0),
    ] {
        let before = store.stats();
        let hits = engine.native_recurrent_prefix_stats.hits;
        let mut turn = NativeDecoderTurnParticipant::admit(&mut engine, target, prompt)?;
        let search = native_entry::PromptBlocks::new(store.clone(), None, prompt);
        let pressure = if let Some(free) = budget {
            memory
                .pressure_registry(Tier::Host)
                .unwrap()
                .reclaim(u64::MAX)?;
            Some(crate::engine::native_session_snapshot::reserve(
                &memory,
                memory.available(Tier::Host).checked_sub(free).unwrap(),
            )?)
        } else {
            None
        };
        let restored =
            engine.restore_prompt_prefix(&mut turn, 3, Some(peer.clone()), Some(&search))?;
        drop(pressure);
        assert_eq!(restored, 6);
        assert_eq!(store.stats().lookups - before.lookups, reads);
        assert_eq!(
            store.stats().restored_tokens - before.restored_tokens,
            if reads == 0 { 0 } else { 6 }
        );
        assert_eq!(
            engine.native_recurrent_prefix_stats.hits - hits,
            u64::from(reads == 0)
        );
        let restored = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(restored.cpu_kv_snapshot(), expected.cpu_kv_snapshot());
        turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
        assert_eq!(engine.native_session_version(id)?, version);
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(after.cpu_kv_snapshot(), original.cpu_kv_snapshot());
    }
    Ok(())
}

#[test]
fn recurrent_joint_prefix_chooses_one_cut_and_publishes_only_on_commit() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let cache = dir.path().join("cache");
    let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let full = |boundary| {
        let mut req = request(prompt.to_vec(), SessionPromptMode::Full);
        req.options.semantic_prefix_len = boundary;
        req
    };
    // Seed a four-row radix checkpoint, then two complete SSD blocks.
    let first = engine.create_session()?;
    let fresh = engine.generate_in_session(first, full(Some(4)))?;
    engine.close_session(first)?;
    engine.tiered_prefix_store = Some(tiered_store(&engine, &cache)?);
    for (len, hit) in [(7, 4), (10, 6)] {
        let peer = engine.create_session()?;
        let result = engine.generate_in_session(
            peer,
            request(prompt[..len].to_vec(), SessionPromptMode::Full),
        )?;
        assert_eq!(result.prefix_cache_hit_len, hit);
        engine.close_session(peer)?;
    }
    // The first block producer started at the existing four-row cut.
    assert_eq!(engine.native_recurrent_prefix_stats.hits, 1);
    let baseline = engine.native_recurrent_prefix_stats.restored_tokens;
    assert_eq!(baseline, 4);
    engine.flush_tiered_prefix_cache();
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(prompt[..3].to_vec(), SessionPromptMode::Full))?;
    let base = engine.native_session_version(id)?;
    let before = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_past()?
        .host_contents();
    let store = tiered_store(&engine, &cache)?;
    engine.tiered_prefix_store = Some(store.clone());
    let control = crate::GenerationControl::new();
    let stop = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    // The requested cut at seven excludes the nine-row block. Install six
    // directly, evaluate one more row, then abort before publishing seven.
    let err = engine
        .generate_native_at_version(base, full(Some(7)), Some(control))
        .unwrap_err();
    assert!(err.is::<crate::GenerationCancelled>(), "{err:#}");
    assert_eq!(store.stats().restored_tokens, 6);
    assert_eq!(store.stats().ssd_hits, 1);
    assert_eq!(
        engine.native_recurrent_prefix_stats.restored_tokens,
        baseline
    );
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    assert_eq!(engine.native_session_version(id)?, base);
    let native = engine.native_session.as_mut().unwrap();
    assert_eq!(native.current_len(), 3);
    assert!(native.snapshot_past()?.host_contents() == before);

    let retry = engine.generate_native_at_version(base, full(Some(7)), None)?;
    assert_eq!(retry.prefix_cache_hit_len, 6);
    assert_eq!(retry.token_ids, fresh.token_ids);
    assert_eq!(store.stats().ram_hits, 1);
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 2);

    // A new stream can now resume at seven. No block through eight can
    // improve on that choice, so even the six-row RAM entry stays untouched.
    let lookups = store.stats().lookups;
    let peer = engine.create_session()?;
    let result = engine.generate_committed_stream_with_tool_policy_callbacks(
        Some(peer),
        full(Some(8)),
        ToolCallPolicy::Disabled,
        crate::pipeline::StreamingGenerationControl::new(),
        None,
        None,
    )?;
    assert_eq!(result.prefix_cache_hit_len, 7);
    assert_eq!(result.token_ids, fresh.token_ids);
    assert_eq!(store.stats().lookups, lookups);
    assert_eq!(
        engine.native_recurrent_prefix_stats.restored_tokens - baseline,
        7
    );
    Ok(())
}

#[test]
fn recurrent_joint_prefix_caches_exact_blocks_and_rejects_an_edited_suffix() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let full = |fifth, boundary| {
        let mut req = request(vec![1, 2, 3, 4, fifth, 6, 7], SessionPromptMode::Full);
        req.options.semantic_prefix_len = boundary;
        req
    };
    let original = engine.create_session()?;
    let fresh = engine.generate_in_session(original, full(5, Some(4)))?;
    engine.close_session(original)?;
    let store = tiered_store(&engine, &dir.path().join("cache"))?;
    engine.tiered_prefix_store = Some(store.clone());
    let source = engine.create_session()?;
    let seeded = engine.generate_in_session(source, full(5, None))?;
    assert_eq!(seeded.prefix_cache_hit_len, 4);
    let baseline = engine.native_recurrent_prefix_stats.restored_tokens;
    assert_eq!(baseline, 4);
    engine.close_session(source)?;

    let stream = engine.create_session()?;
    let exact = engine.generate_committed_stream_with_tool_policy_callbacks(
        Some(stream),
        full(5, Some(6)),
        ToolCallPolicy::Disabled,
        crate::pipeline::StreamingGenerationControl::new(),
        None,
        None,
    )?;
    assert_eq!(exact.token_ids, fresh.token_ids);
    assert_eq!(exact.prefix_cache_hit_len, 6);
    let timings = exact.timings.unwrap();
    assert_eq!(
        (timings.cached_prompt_tokens, timings.prompt_tokens),
        (6, 1)
    );
    assert_eq!(store.stats().restored_tokens, 6);
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 2);

    // The committed six-row radix cut wins ties without a second tiered read.
    let lookups = store.stats().lookups;
    let peer = engine.create_session()?;
    let replay = engine.generate_in_session(peer, full(5, Some(6)))?;
    assert_eq!(replay.prefix_cache_hit_len, 6);
    assert_eq!(store.stats().lookups, lookups);
    assert_eq!(
        engine.native_recurrent_prefix_stats.restored_tokens - baseline,
        6
    );

    // The edit invalidates both copies of six. Restore the complete
    // four-row cut and recompute every dependent row, including 6 and 7.
    let edit = engine.generate_in_session(peer, full(8, Some(6)))?;
    assert_eq!(edit.prefix_cache_hit_len, 4);
    assert_eq!(store.stats().lookups, lookups + 1);
    assert_eq!(store.stats().restored_tokens, 6);
    assert_eq!(
        engine.native_recurrent_prefix_stats.restored_tokens - baseline,
        10
    );
    let mut cold = full(8, Some(6));
    cold.options.cold_start = true;
    let reference = engine.create_session()?;
    let expected = engine.generate_in_session(reference, cold)?;
    assert_eq!(expected.prefix_cache_hit_len, 0);
    assert_eq!(edit.token_ids, expected.token_ids);
    Ok(())
}

#[test]
fn tiered_import_cancel_restores_live_prefix_then_retries_from_ram() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    verify_cancelled_tiered_import(compressed_native_engine(dir.path(), true)?, false)
}

#[test]
fn tiered_prefix_round_trips_between_cpu_bindings_and_tensor_rows() -> anyhow::Result<()> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let dir = tempfile::tempdir()?;
    let open = |batch| {
        Engine::from_dir(
            &source,
            EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                native_decode_batch: Some(batch),
                kv_cache_dir: Some(dir.path().join("blocks")),
                kv_cache_block_tokens: Some(3),
                kv_cache_disk_bytes: Some(4 << 20),
                ..Default::default()
            },
        )
    };
    let run = |batch, len: u32, expected| -> anyhow::Result<_> {
        let mut engine = open(batch)?;
        let id = engine.create_session()?;
        let result = engine
            .generate_in_session(id, request((1..=len).collect(), SessionPromptMode::Full))?;
        assert_eq!(result.prefix_cache_hit_len, expected);
        let snapshot = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(snapshot.cpu_kv_snapshot().is_some(), batch == 1);
        engine.flush_tiered_prefix_cache();
        Ok((result.token_ids, snapshot))
    };
    // The first six rows come from CPU bindings. The next three complete a
    // longer cut in tensor storage. Return to a CPU bank with padded heads.
    run(1, 7, 0)?;
    let (ids, _) = run(2, 10, 6)?;
    let (restored, rows) = run(1, 10, 9)?;
    let mut reference = open(1)?;
    let id = reference.create_session()?;
    let mut cold = request((1..=10).collect(), SessionPromptMode::Full);
    cold.options.cold_start = true;
    let fresh = reference.generate_in_session(id, cold)?;
    assert_eq!(fresh.prefix_cache_hit_len, 0);
    assert_eq!(fresh.token_ids, ids);
    assert_eq!(restored, ids);
    // Compare all live bytes against a cache-free replay with identical
    // forward widths. One wide forward can round the final row differently.
    let native = reference.native_session.as_mut().unwrap();
    native.reset()?;
    native.prefill_prefix(&[1, 2, 3, 4, 5, 6])?;
    native.prefill_prefix(&[7, 8, 9])?;
    native.decode(&[10], 9)?;
    let baseline = native.snapshot_past()?;
    assert_eq!(rows.cpu_kv_snapshot(), baseline.cpu_kv_snapshot());
    Ok(())
}

#[test]
fn tiered_import_cancel_restores_original_cpu_bindings() -> anyhow::Result<()> {
    verify_cancelled_tiered_import(cpu_prefix_engine()?, true)
}

fn cpu_prefix_engine() -> anyhow::Result<Engine> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    Engine::from_dir(
        &source,
        EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: Some(1),
            ..Default::default()
        },
    )
}

fn verify_cancelled_tiered_import(mut engine: Engine, cpu: bool) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let cache = dir.path().join("cache");
    engine.tiered_prefix_store = Some(tiered_store(&engine, &cache)?);
    let full = || request(vec![1, 2, 3, 4, 5, 6, 7], SessionPromptMode::Full);
    let peer = engine.create_session()?;
    let expected = engine.generate_in_session(peer, full())?;
    engine.close_session(peer)?;
    engine.flush_tiered_prefix_cache();
    let store = tiered_store(&engine, &cache)?;
    engine.tiered_prefix_store = Some(store.clone());

    let live = engine.create_session()?;
    engine.generate_in_session(live, request(vec![1, 2, 3], SessionPromptMode::Full))?;
    let version = engine.native_session_version(live)?;
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(before.cpu_kv_snapshot().is_some(), cpu);
    let control = crate::GenerationControl::new();
    let stop = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    let error = engine
        .generate_native_at_version(version, full(), Some(control))
        .unwrap_err();
    assert!(error.is::<crate::GenerationCancelled>(), "{error:#}");
    assert_eq!(store.stats().ssd_hits, 1);
    assert_eq!(store.stats().restored_tokens, 6);
    assert_eq!(engine.native_session_version(live)?, version);
    let native = engine.native_session.as_mut().unwrap();
    assert_eq!(native.current_len(), 3);
    let after = native.snapshot_past()?;
    assert!(after.host_contents() == before.host_contents());
    assert_eq!(after.cpu_kv_snapshot(), before.cpu_kv_snapshot());
    let result = engine.generate_native_at_version(version, full(), None)?;
    assert_eq!(result.prefix_cache_hit_len, 6);
    assert_eq!(result.token_ids, expected.token_ids);
    assert_eq!(store.stats().ram_hits, 1);
    assert_eq!(store.stats().puts, 0);
    Ok(())
}

#[test]
fn tiered_prefix_waits_for_commit_before_ram_or_ssd_publication() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let cache = dir.path().join("cache");
    let store = tiered_store(&engine, &cache)?;
    engine.tiered_prefix_store = Some(store.clone());
    let id = engine.create_session()?;
    let cut = engine.native_session_version(id)?;
    let prompt = || request(vec![1, 2, 3, 4, 5, 6, 7], SessionPromptMode::Full);
    let control = crate::GenerationControl::new().with_prompt_progress(|progress| {
        if progress.processed == 7 {
            anyhow::bail!("abort after tiered capture");
        }
        Ok(())
    });
    let err = engine
        .generate_native_at_version(cut, prompt(), Some(control))
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("abort after tiered capture"),
        "{err:#}"
    );
    assert_eq!(engine.native_session_version(id)?, cut);
    engine.flush_tiered_prefix_cache();
    assert_eq!(store.stats().puts, 0);
    assert_eq!(store.stats().ssd_blocks, 0);
    let retry = engine.generate_native_at_version(cut, prompt(), None)?;
    assert_eq!(retry.prefix_cache_hit_len, 0);
    engine.flush_tiered_prefix_cache();
    assert_eq!(store.stats().puts, 1);
    assert_eq!(store.stats().ssd_blocks, 1);
    // Committing must carry the provisional Host grant into the store.
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let memory = engine.governor.memory();
    let held = store.stats().ram_bytes;
    assert!(held > 0);
    let before = memory.used(Tier::Host);
    let registry = memory.pressure_registry(Tier::Host).unwrap();
    registry.reclaim(u64::MAX)?;
    assert_eq!(store.stats().ram_bytes, 0);
    assert!(memory.used(Tier::Host) + held <= before);
    let reopened = tiered_store(&engine, &cache)?;
    engine.tiered_prefix_store = Some(reopened.clone());
    let peer = engine.create_session()?;
    let restored = engine.generate_in_session(peer, prompt())?;
    assert_eq!(restored.prefix_cache_hit_len, 6);
    assert_eq!(restored.token_ids, retry.token_ids);
    assert_eq!(reopened.stats().ssd_hits, 1);
    Ok(())
}

#[test]
fn recurrent_radix_eviction_leaves_live_host_tensors_funded() -> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), true)?;
    let memory = engine.governor.memory().clone();
    let id = engine.create_session()?;
    let tokens = [1, 2, 3, 4, 5, 6, 7];
    engine.generate_in_session(id, request(tokens.to_vec(), SessionPromptMode::Full))?;
    let version = engine.native_session_version(id)?;
    let native = engine.native_session.as_mut().unwrap();
    let key = native_semantic_prefix_key(native, None, &tokens);
    let independent = native.snapshot_reservation_bytes()?;
    // Drain other idle holders before measuring this index in isolation.
    let pressure = memory.pressure_registry(Tier::Host).unwrap();
    pressure.reclaim(u64::MAX)?;
    let before = memory.used(Tier::Host);
    let entry = NativePrefixSnapshot::capture(native, &memory, &key)?;
    assert!(entry.snapshot.shares_past_with(native));
    let key_bytes = std::mem::size_of_val(key.as_slice()) as u64;
    // This CPU fixture has no per-tensor grant. Sharing removes the copy,
    // but the cached payload still needs its full retention quota.
    assert!(independent > 0);
    assert_eq!(entry.reclaimable_bytes(), key_bytes + independent);
    let contents = entry.snapshot.host_contents();
    assert_eq!(
        memory.used(Tier::Host),
        before + key_bytes + independent + entry.snapshot.snapshot_header_bytes()
    );
    native.restore_affine_host_snapshot(&entry.snapshot, &entry.origin)?;
    assert_eq!(entry.reclaimable_bytes(), key_bytes);
    engine
        .prefix_cache
        .insert(&memory, &key, std::sync::Arc::new(entry))?;
    assert_eq!(pressure.reclaim(u64::MAX)?, key_bytes);
    assert!(engine.prefix_cache.lookup(&key).is_none());
    assert_eq!(memory.used(Tier::Host), before + independent);
    assert_eq!(native.snapshot_past()?.host_contents(), contents);
    let last = native.snapshot_funding().unwrap();
    engine.generate_native_at_version(
        version,
        request(vec![8], SessionPromptMode::Append),
        None,
    )?;
    drop(engine);
    let retained = memory.used(Tier::Host);
    drop(last);
    assert_eq!(memory.used(Tier::Host) + independent, retained);
    Ok(())
}

#[test]
fn recurrent_radix_releases_multiple_idle_cuts_for_a_host_claim_but_keeps_pins()
-> anyhow::Result<()> {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryAuthority;
    let directory = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(directory.path(), true)?;
    let memory = engine.governor.memory().clone();
    let id = engine.create_session()?;
    let prompt = |third| {
        let mut r = request(vec![1, 2, third, 4, 5, 6, 7], SessionPromptMode::Full);
        r.options.semantic_prefix_len = Some(3);
        r
    };
    let first = engine.generate_in_session(id, prompt(3))?;
    let key = |engine: &Engine, third| {
        native_semantic_prefix_key(
            engine.native_session.as_ref().unwrap(),
            None,
            &[1, 2, third],
        )
    };
    let pinned = key(&engine, 3);
    let (_, pin) = engine.prefix_cache.lookup(&pinned).unwrap();
    let bytes = pin.reclaimable_bytes();
    assert!(bytes > 0);
    for third in [8, 9] {
        assert_eq!(
            engine
                .generate_in_session(id, prompt(third))?
                .prefix_cache_hit_len,
            0
        );
    }
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 3);
    let version = engine.native_session_version(id)?;
    let before = memory.used(Tier::Host);
    // This is an ordinary owner reservation. The caller knows nothing
    // about cached snapshots. A single idle payload cannot cover it.
    let needed = memory.available(Tier::Host) + bytes + bytes / 2;
    let claimant = memory.clone();
    let claim = std::thread::spawn(move || {
        crate::engine::native_session_snapshot::reserve(&claimant, needed)
    })
    .join()
    .unwrap()?;
    drop(claim);
    assert!(memory.used(Tier::Host) <= before - 2 * bytes);
    assert_eq!(engine.native_session_version(id)?, version);
    for third in [8, 9] {
        let removed = key(&engine, third);
        assert!(engine.prefix_cache.lookup(&removed).is_none());
    }
    let (_, kept) = engine.prefix_cache.lookup(&pinned).unwrap();
    assert!(std::sync::Arc::ptr_eq(&pin, &kept));
    drop((pin, kept));
    let resumed = engine.generate_native_at_version(version, prompt(3), None)?;
    assert_eq!(resumed.prefix_cache_hit_len, 3);
    assert_eq!(resumed.token_ids, first.token_ids);
    memory
        .pressure_registry(Tier::Host)
        .unwrap()
        .reclaim(u64::MAX)?;
    assert!(engine.prefix_cache.lookup(&pinned).is_none());
    let fresh = engine.generate_in_session(id, prompt(3))?;
    assert_eq!(fresh.prefix_cache_hit_len, 0);
    assert_eq!(fresh.token_ids, first.token_ids);
    Ok(())
}

#[test]
fn recurrent_live_prefix_reuses_append_undo_under_pressure_with_or_without_a_pin()
-> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let original = [1, 2, 3, 4, 5, 6, 7];
    let mut full = request(original.to_vec(), SessionPromptMode::Full);
    full.options.semantic_prefix_len = Some(5);
    let source = engine.create_session()?;
    engine.generate_in_session(source, full.clone())?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(original[..3].to_vec(), SessionPromptMode::Full))?;
    let version = engine.native_session_version(id)?;
    let memory = engine.governor.memory().clone();
    let target = NativeSessionTarget::Conversation(id);
    let key = native_semantic_prefix_key(
        engine.native_session.as_ref().unwrap(),
        None,
        &original[..5],
    );
    let (_, peer) = engine.prefix_cache.lookup(&key).unwrap();
    let before = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_past()?
        .host_contents();
    for pinned in [false, true] {
        let pin = pinned
            .then(|| engine.checkpoint_native_session(id))
            .transpose()?;
        let mut turn = NativeDecoderTurnParticipant::admit(&mut engine, target, &original)?;
        let pressure = crate::engine::native_session_snapshot::reserve(
            &memory,
            engine.governor.snapshot().host_ram.headroom,
        )?;
        let prepared = engine.prepare_native_session_prompt(
            target,
            &mut turn,
            &original,
            &full.options,
            None,
        )?;
        assert_eq!(prepared.prefix.tokens(), 5);
        assert!(matches!(
            turn.baseline,
            NativeTurnBaseline::PreservedPrefix { .. }
        ));
        let native = engine.native_session.as_ref().unwrap();
        assert!(peer.snapshot.shares_past_with(native));
        assert!(native.snapshot_funding().is_some());
        assert!(prepared.pending_prefix.is_none());
        drop(pressure);
        turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
        drop(pin);
        assert_eq!(engine.native_session_version(id)?, version);
        assert!(
            engine
                .native_session
                .as_ref()
                .unwrap()
                .snapshot_funding()
                .is_none()
        );
        assert!(
            engine
                .native_session
                .as_mut()
                .unwrap()
                .snapshot_past()?
                .host_contents()
                == before
        );
        assert_eq!(peer.snapshot.len(), 5);
    }
    Ok(())
}

#[test]
fn recurrent_live_prefix_requires_the_exact_map_and_no_mutable_bank() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(vec![1, 2, 3], SessionPromptMode::Full))?;
    let native = engine.native_session.as_mut().unwrap();
    let undo = native.capture_host_past_checkpoint().unwrap();
    assert!(undo.covers_map_replacement(native));
    let saved = native.snapshot_past()?;
    native.restore_past_snapshot(&saved)?;
    assert_eq!(native.current_len(), saved.len());
    assert!(
        !undo.covers_map_replacement(native),
        "different map at the same length"
    );

    // A Host map alone cannot roll back an independent writable CPU bank.
    let mut engine = cpu_prefix_engine()?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(vec![1, 2, 3], SessionPromptMode::Full))?;
    let native = engine.native_session.as_mut().unwrap();
    assert!(native.snapshot_past()?.cpu_kv_snapshot().is_some());
    let undo = native.capture_host_past_checkpoint().unwrap();
    assert!(!undo.covers_map_replacement(native));
    Ok(())
}

#[test]
fn recurrent_live_prefix_keeps_both_grants_until_the_turn_decides() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let tokens = [1, 2, 3, 4, 5, 6, 7];
    let mut full = request(tokens.to_vec(), SessionPromptMode::Full);
    full.options.semantic_prefix_len = Some(5);
    let source = engine.create_session()?;
    let reference = engine.generate_in_session(source, full.clone())?;
    engine.close_session(source)?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(tokens[..3].to_vec(), SessionPromptMode::Full))?;
    let version = engine.native_session_version(id)?;
    let memory = engine.governor.memory().clone();
    let native = engine.native_session.as_mut().unwrap();
    let key = native_semantic_prefix_key(native, None, &tokens[..5]);
    let (_, peer) = engine.prefix_cache.lookup(&key).unwrap();
    // Start with an already funded live boundary. The fixture's Host
    // tensors have a retention quota independent of the radix key.
    let live_key = native_semantic_prefix_key(native, None, &tokens[..3]);
    let live = NativePrefixSnapshot::capture(native, &memory, &live_key)?;
    let live_bytes = live.snapshot.exclusive_snapshot_quota();
    let peer_bytes = peer.snapshot.exclusive_snapshot_quota();
    assert!(live_bytes > 0 && peer_bytes > 0);
    native.restore_affine_host_snapshot(&live.snapshot, &live.origin)?;
    let target = NativeSessionTarget::Conversation(id);
    let mut turn = NativeDecoderTurnParticipant::admit(&mut engine, target, &tokens)?;
    let prepared =
        engine.prepare_native_session_prompt(target, &mut turn, &tokens, &full.options, None)?;
    assert_eq!(prepared.prefix.tokens(), 5);
    assert_eq!(live.snapshot.exclusive_snapshot_quota(), 0);
    assert_eq!(peer.snapshot.exclusive_snapshot_quota(), 0);
    turn.abort(&mut engine, crate::pipeline::TurnAbortReason::Cancellation)?;
    assert_eq!(engine.native_session_version(id)?, version);
    assert!(
        live.snapshot
            .shares_past_with(engine.native_session.as_ref().unwrap())
    );
    assert_eq!(live.snapshot.exclusive_snapshot_quota(), 0);
    assert_eq!(peer.snapshot.exclusive_snapshot_quota(), peer_bytes);

    let result = engine.generate_native_at_version(version, full, None)?;
    assert_eq!(result.prefix_cache_hit_len, 5);
    assert_eq!(result.token_ids, reference.token_ids);
    assert_eq!(live.snapshot.exclusive_snapshot_quota(), live_bytes);
    Ok(())
}

#[test]
fn recurrent_live_prefix_stream_uses_the_longer_cut_in_both_directions() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let prompt = [1, 2, 3, 4, 5, 6, 7];
    let mut full = request(prompt.to_vec(), SessionPromptMode::Full);
    full.options.semantic_prefix_len = Some(3);
    let source = engine.create_session()?;
    let expected = engine.generate_in_session(source, full.clone())?;
    full.options.semantic_prefix_len = Some(6);

    // The first stream extends its live five rows past a shorter shared
    // checkpoint. Only after commit can the second stream reuse all six.
    for (live, initial, reused, hits) in [(5, 3, 5, 0), (3, 0, 6, 1)] {
        let id = engine.create_session()?;
        let seeded = engine.generate_in_session(
            id,
            request(prompt[..live].to_vec(), SessionPromptMode::Full),
        )?;
        assert_eq!(seeded.prefix_cache_hit_len, initial);
        let before = engine.native_recurrent_prefix_stats.hits;
        let result = engine.generate_committed_stream_with_tool_policy_callbacks(
            Some(id),
            full.clone(),
            ToolCallPolicy::Disabled,
            crate::pipeline::StreamingGenerationControl::new(),
            None,
            None,
        )?;
        assert_eq!(result.token_ids, expected.token_ids);
        assert_eq!(result.prefix_cache_hit_len, reused);
        let timings = result.timings.unwrap();
        assert_eq!(
            (timings.cached_prompt_tokens, timings.prompt_tokens),
            (reused, prompt.len() - reused)
        );
        assert_eq!(engine.native_recurrent_prefix_stats.hits - before, hits);
        assert_eq!(engine.native_recurrent_prefix_stats.stores, 2);
    }
    Ok(())
}

#[test]
fn recurrent_live_prefix_competes_with_longer_peer_checkpoints() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let original = [1, 2, 3, 4, 5, 6, 7];
    let full = |tokens: &[TokenId], boundary| {
        let mut r = request(tokens.to_vec(), SessionPromptMode::Full);
        r.options.semantic_prefix_len = Some(boundary);
        r
    };
    let source = engine.create_session()?;
    engine.generate_in_session(source, full(&original, 5))?;
    let source_version = engine.native_session_version(source)?;
    let id = engine.create_session()?;
    engine.generate_in_session(id, request(original[..3].to_vec(), SessionPromptMode::Full))?;
    let base = engine.native_session_version(id)?;
    let before = engine
        .native_session
        .as_mut()
        .unwrap()
        .snapshot_past()?
        .host_contents();
    let cancel = crate::GenerationControl::new();
    let stop = cancel.clone();
    let control = cancel.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(stop.cancel());
        }
        Ok(())
    });
    let error = engine
        .generate_native_at_version(base, full(&original, 6), Some(control))
        .unwrap_err();
    assert!(error.is::<crate::GenerationCancelled>(), "{error:#}");
    assert_eq!(engine.native_recurrent_prefix_stats.restored_tokens, 5);
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    assert_eq!(engine.native_session_version(id)?, base);
    let native = engine.native_session.as_mut().unwrap();
    assert_eq!(native.current_len(), 3);
    assert!(native.snapshot_past()?.host_contents() == before);
    assert!(native.snapshot_funding().is_none());

    // A failure after writing the target must still restore the live cut.
    native.fail_past_restores_for_test(1);
    let error = engine
        .generate_native_at_version(base, full(&original, 6), None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("injected native state restore failure"),
        "{error:#}"
    );
    assert_eq!(engine.native_session_version(id)?, base);
    assert!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents()
            == before
    );
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);

    let result = engine.generate_native_at_version(base, full(&original, 6), None)?;
    assert_eq!(result.prefix_cache_hit_len, 5);
    let timings = result.timings.unwrap();
    assert_eq!(
        (timings.cached_prompt_tokens, timings.prompt_tokens),
        (5, 2)
    );
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 2);
    assert_eq!(engine.native_session_version(source)?, source_version);

    let reference_dir = tempfile::tempdir()?;
    let mut oracle = compressed_native_engine(reference_dir.path(), true)?;
    let fresh = oracle.generate(request(original.to_vec(), SessionPromptMode::Full))?;
    assert_eq!(result.token_ids, fresh.token_ids);
    let native = oracle.native_session.as_mut().unwrap();
    native.reset()?;
    for chunk in [&original[..5], &original[5..6], &original[6..]] {
        native.prefill_prefix(chunk)?;
    }
    assert!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents()
            == native.snapshot_past()?.host_contents()
    );
    Ok(())
}

#[test]
fn recurrent_radix_replays_only_the_gap_after_the_longest_saved_cut() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let reference_dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let mut oracle = compressed_native_engine(reference_dir.path(), true)?;
    let id = engine.create_session()?;
    let full = |ids: &[TokenId], boundary| {
        let mut r = request(ids.to_vec(), SessionPromptMode::Full);
        r.options.semantic_prefix_len = Some(boundary);
        r
    };

    let original = [1, 2, 3, 4, 5, 6, 7];
    let edited = [1, 2, 3, 14, 5, 6, 7];
    engine.generate_in_session(id, full(&original, 3))?;
    let version = engine.native_session_version(id)?;
    let control = crate::GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |point| {
        if point == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let err = engine
        .generate_native_at_version(version, full(&edited, 5), Some(control))
        .unwrap_err();
    assert!(err.is::<crate::GenerationCancelled>(), "{err:#}");
    assert_eq!(engine.native_session_version(id)?, version);
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    // The cancelled capture must not leak a five-row checkpoint. A later
    // edit inside that checkpoint can still reuse the three-row ancestor.
    for (ids, boundary, hit) in [
        (edited, 5, 3),
        (original, 5, 3),
        ([1, 2, 3, 14, 5, 16, 7], 6, 5),
        ([1, 2, 3, 14, 5, 16, 8], 4, 3),
        ([1, 12, 3, 14, 5, 16, 8], 5, 0),
    ] {
        let base = engine.native_session_version(id)?;
        let updates = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = updates.clone();
        let control = crate::GenerationControl::new().with_prompt_progress(move |progress| {
            sink.lock()
                .unwrap()
                .push((progress.cache, progress.processed));
            Ok(())
        });
        let got = engine.generate_native_at_version(base, full(&ids, boundary), Some(control))?;
        assert_eq!(
            *updates.lock().unwrap(),
            [(hit, hit), (hit, boundary), (hit, ids.len())]
        );
        let timing = got.timings.unwrap();
        assert_eq!(got.prefix_cache_hit_len, hit);
        assert_eq!(timing.cached_prompt_tokens, hit);
        assert_eq!(timing.prompt_tokens, ids.len() - hit);
        let fresh_id = oracle.create_session()?;
        let fresh =
            oracle.generate_in_session(fresh_id, request(ids.to_vec(), SessionPromptMode::Full))?;
        assert_eq!(fresh.prefix_cache_hit_len, 0);
        assert_eq!(fresh.token_ids, got.token_ids);
        let actual = engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents();
        let reference = oracle.native_session.as_mut().unwrap();
        let whole = reference.snapshot_past()?.host_contents();
        assert_eq!(actual.len(), whole.len());
        for (name, (shape, dtype, bytes)) in &actual {
            let (dims, ty, expected) = &whole[name];
            assert_eq!(
                (shape, dtype, bytes.len()),
                (dims, ty, expected.len()),
                "{name}"
            );
            if *dtype == nxrt_ir::DataType::Float32 {
                // Single-row and batched projections can round differently.
                for (a, b) in bytes.chunks_exact(4).zip(expected.chunks_exact(4)) {
                    let a = f32::from_ne_bytes(a.try_into().unwrap());
                    let b = f32::from_ne_bytes(b.try_into().unwrap());
                    assert!(
                        a == b || (a - b).abs() <= f32::EPSILON,
                        "{name}: {a} vs {b}"
                    );
                }
            } else {
                assert!(bytes == expected, "{name} differs from full prefill");
            }
        }
        // Repeat the same forward shapes without any snapshot restore.
        reference.reset()?;
        for chunk in [&ids[..hit], &ids[hit..boundary], &ids[boundary..]] {
            reference.prefill_prefix(chunk)?;
        }
        let split = reference.snapshot_past()?.host_contents();
        assert!(
            actual == split,
            "state differs from fresh segmented execution at {hit}/{boundary}"
        );
    }
    Ok(())
}

#[test]
fn active_recurrent_edit_restores_only_an_exact_joint_boundary() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let id = engine.create_session()?;
    let full = |ids: &[TokenId]| {
        let mut r = request(ids.to_vec(), SessionPromptMode::Full);
        r.options.semantic_prefix_len = Some(3);
        r
    };
    let old = [1, 2, 3, 4, 5, 6, 7];
    let edited = [1, 2, 3, 21, 5, 6, 7];
    let changed = [1, 2, 22, 21, 5, 6, 7];
    let initial = engine.generate_in_session(id, full(&old))?;
    assert_eq!(initial.prefix_cache_hit_len, 0);
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 1);
    let original = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let version = engine.native_session_version(id)?;
    let control = crate::GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |point| {
        if point == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let err = engine
        .generate_native_at_version(version, full(&edited), Some(control))
        .unwrap_err();
    assert!(err.is::<crate::GenerationCancelled>(), "{err:#}");
    assert_eq!(engine.native_session_version(id)?, version);
    assert_eq!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents(),
        original.host_contents()
    );

    let reference_dir = tempfile::tempdir()?;
    let mut oracle = compressed_native_engine(reference_dir.path(), true)?;
    for (ids, hit) in [(edited, 3), (changed, 0), (old, 3)] {
        let base = engine.native_session_version(id)?;
        let got = engine.generate_native_at_version(base, full(&ids), None)?;
        assert_eq!(got.prefix_cache_hit_len, hit);
        let timing = got.timings.unwrap();
        assert_eq!(timing.cached_prompt_tokens, hit);
        assert_eq!(timing.prompt_tokens, ids.len() - hit);
        let session = oracle.create_session()?;
        let fresh =
            oracle.generate_in_session(session, request(ids.to_vec(), SessionPromptMode::Full))?;
        assert_eq!(fresh.prefix_cache_hit_len, 0);
        assert_eq!(fresh.token_ids, got.token_ids);
        assert_eq!(
            engine
                .native_session
                .as_mut()
                .unwrap()
                .snapshot_past()?
                .host_contents(),
            oracle
                .native_session
                .as_mut()
                .unwrap()
                .snapshot_past()?
                .host_contents()
        );
    }
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 2);
    // The current full cursor beats a requested earlier semantic boundary.
    let lookups = engine.native_recurrent_prefix_stats.lookups;
    let mut next = request(vec![8], SessionPromptMode::Append);
    next.options.semantic_prefix_len = Some(3);
    let append = engine.generate_in_session(id, next)?;
    assert_eq!(append.prefix_cache_hit_len, old.len());
    assert_eq!(engine.native_recurrent_prefix_stats.lookups, lookups);
    Ok(())
}

#[test]
fn named_cold_start_bypasses_both_live_and_saved_prefixes() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let id = engine.create_session()?;
    let mut warm = request(vec![1, 2, 3, 4, 5, 6, 7], SessionPromptMode::Full);
    warm.options.semantic_prefix_len = Some(3);
    engine.generate_in_session(id, warm.clone())?;
    let lookups = engine.native_recurrent_prefix_stats.lookups;
    let mut cold = request(vec![8], SessionPromptMode::Append);
    cold.options.cold_start = true;
    cold.options.semantic_prefix_len = Some(3);
    let first = engine.generate_in_session(id, cold)?;
    assert_eq!(first.prefix_cache_hit_len, 0);
    assert_eq!(first.timings.unwrap().prompt_tokens, 9);
    warm.options.cold_start = true;
    let other = engine.create_session()?;
    let second = engine.generate_in_session(other, warm)?;
    assert_eq!(second.prefix_cache_hit_len, 0);
    assert_eq!(second.timings.unwrap().prompt_tokens, 7);
    assert_eq!(engine.native_recurrent_prefix_stats.lookups, lookups);
    Ok(())
}

#[test]
fn recurrent_edit_rejects_a_short_snapshot_even_under_the_full_key() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), true)?;
    let id = engine.create_session()?;
    let original = [1, 2, 3, 4, 5, 6, 7];
    let mut r = request(original.to_vec(), SessionPromptMode::Full);
    r.options.semantic_prefix_len = Some(3);
    engine.generate_in_session(id, r)?;
    let version = engine.native_session_version(id)?;
    let native = engine.native_session.as_mut().unwrap();
    let saved = native.snapshot_past()?;
    let short = native_semantic_prefix_key(native, None, &original[..3]);
    let long = native_semantic_prefix_key(native, None, &original[..4]);
    let (_, snapshot) = engine.prefix_cache.lookup(&short).unwrap();
    engine
        .prefix_cache
        .insert(engine.governor.memory(), &long, snapshot)?;
    let mut revised = request(vec![1, 2, 3, 4, 20, 6, 7], SessionPromptMode::Full);
    revised.options.semantic_prefix_len = Some(4);
    let error = engine
        .generate_native_at_version(version, revised, None)
        .unwrap_err();
    assert!(
        format!("{error:#}").contains("differs in length"),
        "{error:#}"
    );
    assert_eq!(engine.native_session_version(id)?, version);
    assert_eq!(engine.native_recurrent_prefix_stats.hits, 0);
    assert_eq!(
        engine
            .native_session
            .as_mut()
            .unwrap()
            .snapshot_past()?
            .host_contents(),
        saved.host_contents()
    );
    Ok(())
}

#[test]
fn recurrent_edit_obeys_disabled_snapshot_reuse() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut engine = compressed_native_engine(dir.path(), false)?;
    let id = engine.create_session()?;
    for middle in [4, 20] {
        let mut r = request(vec![1, 2, 3, middle, 5, 6, 7], SessionPromptMode::Full);
        r.options.semantic_prefix_len = Some(3);
        let result = engine.generate_in_session(id, r)?;
        assert_eq!(result.prefix_cache_hit_len, 0);
        assert_eq!(result.timings.unwrap().prompt_tokens, 7);
    }
    assert_eq!(engine.native_recurrent_prefix_stats.lookups, 0);
    assert_eq!(engine.native_recurrent_prefix_stats.stores, 0);
    Ok(())
}
