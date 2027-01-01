use super::*;
use crate::{EngineConfig, GeneratePrompt, NativeDecodeDevice};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

fn engine() -> anyhow::Result<Engine> {
    Engine::from_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine"),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}
fn request(prompt: Vec<TokenId>, tokens: usize, cold: bool) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt));
    request.options.session_prompt_mode = crate::SessionPromptMode::Full;
    request.options.max_new_tokens = tokens;
    request.options.greedy = true;
    request.options.temperature = 0.;
    request.options.stop_on_eos = false;
    request.options.cold_start = cold;
    request
}

fn same_physical_state(left: &mut Engine, right: &mut Engine) -> anyhow::Result<()> {
    let left = left.native_session.as_mut().unwrap().snapshot_past()?;
    let right = right.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(left.len(), right.len());
    let actual = left.host_contents();
    let expected = right.host_contents();
    for (name, (shape, dtype, bytes)) in &actual {
        if let Some((_, _, expected_bytes)) = expected.get(name)
            && bytes != expected_bytes
            && *dtype == nxrt_ir::DataType::Float32
            && bytes.len() == expected_bytes.len()
        {
            let mut different = 0usize;
            let mut max_abs = 0f32;
            let mut max_ulp = 0u32;
            for (a, b) in bytes.chunks_exact(4).zip(expected_bytes.chunks_exact(4)) {
                let a = u32::from_le_bytes(a.try_into()?);
                let b = u32::from_le_bytes(b.try_into()?);
                different += usize::from(a != b);
                max_abs = max_abs.max((f32::from_bits(a) - f32::from_bits(b)).abs());
                let ordered = |x: u32| {
                    if x & (1 << 31) != 0 {
                        !x
                    } else {
                        x | (1 << 31)
                    }
                };
                max_ulp = max_ulp.max(ordered(a).abs_diff(ordered(b)));
            }
            eprintln!(
                "NGRAM_KV_DIAGNOSTIC port={name} shape={shape:?} different={different} max_abs={max_abs} max_ulp={max_ulp}"
            );
        }
    }
    assert_eq!(actual, expected);
    assert_eq!(left.cpu_kv_snapshot(), right.cpu_kv_snapshot());
    Ok(())
}

fn check_named_session_after_first_committed_callback(cancel: bool) -> anyhow::Result<()> {
    let mut engine = engine()?;
    let mut reference = self::engine()?;
    let session = engine.create_session()?;
    let reference_session = reference.create_session()?;
    // Start with an actual retained conversation, then ask both engines
    // to extend it. The control completes one ordinary atomic token turn.
    engine.generate_in_session(session, request(vec![4], 1, false))?;
    reference.generate_in_session(reference_session, request(vec![4], 1, false))?;
    let recovery = engine.observe_native_session_revision(session)?;
    let before = engine.native_sessions[&session].tokens.clone();
    let mut prompt = before.to_vec();
    prompt.push(5);
    let expected =
        reference.generate_in_session(reference_session, request(prompt.clone(), 1, false))?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = forwards.clone();
    let authority = crate::GenerationControl::new()
        .with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::AfterDecoderForward {
                observed.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        })
        .into_streaming()?;
    let cancellation = authority.clone();
    let mut events = Vec::new();
    let error = engine.generate_committed_stream_with_tool_policy_callbacks(
            Some(session), request(prompt, 3, false), ToolCallPolicy::Disabled,
            authority, None, Some(&mut |event| {
                assert!(!recovery.is_current(), "delivery must never precede checkpoint invalidation");
                events.push(event);
                if cancel {
                    anyhow::ensure!(cancellation.cancel(), "the first delivered callback must latch cancellation before response completion");
                    Ok(())
                } else {
                    anyhow::bail!("intentional first committed callback delivery failure")
                }
            }),
        ).expect_err("post-commit cancellation or delivery failure must stop this response");
    if cancel {
        assert!(
            error.downcast_ref::<GenerationCancelled>().is_some(),
            "{error:#}"
        );
    } else {
        assert!(
            format!("{error:#}").contains("intentional first committed callback delivery failure"),
            "{error:#}"
        );
    }
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        1,
        "delivery failure/cancellation must prevent another Native forward"
    );
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].token_id, expected.token_ids[0]);
    assert!(
        engine.native_sessions[&session].tokens.len() > before.len(),
        "the delivered token must remain committed instead of restoring the pre-request conversation"
    );
    assert_eq!(
        engine.native_sessions[&session].tokens,
        reference.native_sessions[&reference_session].tokens
    );
    assert!(engine.native_sessions[&session].poison.is_none());
    assert_eq!(engine.native_active_session, Some(session));
    same_physical_state(&mut engine, &mut reference)?;
    assert!(
        engine.take_committed_workflow_publications().is_empty(),
        "an interrupted response must not publish response-level final workflow output"
    );
    // Resume the same conversation, not merely another request on the
    // worker. Exact output and KV parity catch stale decoder state as well
    // as a logical-history-only restoration that superficially succeeds.
    let mut continuation = engine.native_sessions[&session].tokens.to_vec();
    continuation.push(5);
    let actual = engine.generate_in_session(session, request(continuation.clone(), 2, false))?;
    let expected =
        reference.generate_in_session(reference_session, request(continuation, 2, false))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.text, expected.text);
    assert_eq!(
        engine.native_sessions[&session].tokens,
        reference.native_sessions[&reference_session].tokens
    );
    same_physical_state(&mut engine, &mut reference)?;
    Ok(())
}

mod ngram_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_ngram_decoder.rs"
    ));
}
fn ngram_engine(root: &Path, enabled: bool) -> anyhow::Result<Engine> {
    Engine::from_dir(
        root,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            speculative_mode: if enabled {
                SpeculativeMode::NgramSimple(crate::NgramSimpleConfig::new(1, 2, 7)?)
            } else {
                SpeculativeMode::None
            },
            limits: crate::ResourceLimits {
                host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024),
                ..Default::default()
            },
            ..Default::default()
        },
    )
}
fn ngram_map_config(kind: crate::NgramMapKind) -> anyhow::Result<crate::NgramMapConfig> {
    Ok(crate::NgramMapConfig::new(
        kind,
        crate::NgramKeyWidth::new(1)?,
        crate::NgramDraftWidth::new(2)?,
        crate::NgramMapMinHits::new(1)?,
    ))
}
fn ngram_map_engine(root: &Path, mode: SpeculativeMode) -> anyhow::Result<Engine> {
    ngram_engine_with_proposer_budget(root, mode.clone(), &mode)
}
fn ngram_engine_with_proposer_budget(
    root: &Path,
    mode: SpeculativeMode,
    admitted: &SpeculativeMode,
) -> anyhow::Result<Engine> {
    let table_peak = if matches!(admitted, SpeculativeMode::NgramMod(_)) {
        2 * crate::NgramModConfig::TABLE_PAYLOAD_BYTES as u64
    } else {
        0
    };

    Engine::from_dir(
        root,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            speculative_mode: mode,
            limits: crate::ResourceLimits {
                host_ram_limit: crate::ResourceLimit::Bytes(32 * 1024 * 1024 + table_peak),
                ..Default::default()
            },
            ..Default::default()
        },
    )
}

struct RecordedBatchSink {
    batches: Arc<std::sync::Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel: Option<StreamingGenerationControl>,
    reserve_count: usize,
    fail_at: Option<usize>,
}
struct RecordedBatchPermit {
    batches: Arc<std::sync::Mutex<Vec<crate::CommittedTokenBatch>>>,
    cancel: Option<StreamingGenerationControl>,
}
impl crate::TokenBatchPermit for RecordedBatchPermit {
    fn publish(self: Box<Self>, batch: crate::CommittedTokenBatch) {
        self.batches.lock().unwrap().push(batch);
        if let Some(control) = self.cancel {
            control.cancel();
        }
    }
}
impl crate::TokenBatchSink for RecordedBatchSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn crate::TokenBatchPermit>> {
        self.reserve_count += 1;
        anyhow::ensure!(
            self.fail_at != Some(self.reserve_count),
            "intentional precommit batch queue refusal"
        );
        Ok(Box::new(RecordedBatchPermit {
            batches: self.batches.clone(),
            cancel: self.cancel.clone(),
        }))
    }
}

fn conditioned_decoder() -> anyhow::Result<Engine> {
    Engine::from_dir(
        &conditioned_fixture(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}

fn conditioned_fixture() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder")
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn resident_batch(
    engine: &mut Engine,
    id: SessionId,
    prompt: Vec<TokenId>,
    count: usize,
    authority: StreamingGenerationControl,
    cancel_after_first: bool,
    batches: &Arc<std::sync::Mutex<Vec<crate::CommittedTokenBatch>>>,
) -> anyhow::Result<GenerateResult> {
    let mut request = request(prompt, count, false);
    request.options.session_prompt_mode = crate::SessionPromptMode::Append;
    request.options.top_logprobs = Some(2);
    engine.generate_committed_batches_with_tool_policy_sink(
        Some(id),
        request,
        ToolCallPolicy::Disabled,
        authority.clone(),
        None,
        &mut RecordedBatchSink {
            batches: batches.clone(),
            cancel: cancel_after_first.then_some(authority),
            reserve_count: 0,
            fail_at: None,
        },
    )
}

fn assert_native_ngram_publication_pressure(mode: SpeculativeMode) -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let token = ngram_fixture::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
    )?;
    // Forward scratch can retire after pressure is installed. Give the
    // selected token a real, bounded publication payload larger than those
    // scratch credits; do not assume every already-funded batch must fail.
    let piece_bytes = 16 * 1024;
    let tokenizer_path = root.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&tokenizer_path)?)?;
    let vocab = tokenizer["model"]["vocab"]
        .as_object_mut()
        .context("publication pressure fixture requires its declared vocabulary")?;
    let spelling = vocab
        .iter()
        .find(|(_, id)| id.as_u64() == Some(u64::from(token)))
        .map(|(spelling, _)| spelling.clone())
        .context("publication pressure fixture's selected token is absent")?;
    vocab.remove(&spelling);
    vocab.insert("q".repeat(piece_bytes), serde_json::Value::from(token));
    std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer)?)?;
    for named in [false, true] {
        let mut engine = ngram_map_engine(root.path(), mode.clone())?;
        // Byte-exact physical comparison requires the same verification
        // partition. Ordinary M=1 is a separate logical/text oracle.
        let mut reference = ngram_map_engine(root.path(), mode.clone())?;
        let session = named.then(|| engine.create_session()).transpose()?;
        let reference_session = named.then(|| reference.create_session()).transpose()?;
        if let (Some(id), Some(reference_id)) = (session, reference_session) {
            let mut warm = request(vec![token], 1, false);
            warm.options.speculative_mode = Some(SpeculativeMode::None);
            engine.generate_in_session(id, warm.clone())?;
            reference.generate_in_session(reference_id, warm)?;
        }
        let baseline = session.map(|id| engine.native_sessions[&id].tokens.clone());
        let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
        let scope = engine.processor_allocation_scope()?;
        let pressure = Arc::new(std::sync::Mutex::new(None));
        let held = pressure.clone();
        let forwards = Arc::new(AtomicUsize::new(0));
        let observed = forwards.clone();
        let authority = crate::GenerationControl::new()
                .with_checkpoint(move |boundary| {
                    if boundary == GenerationBoundary::AfterDecoderForward {
                        observed.fetch_add(1, Ordering::SeqCst);
                    }
                    // After the first real verifier forward, a selected token still
                    // needs its admitted text payload. Refuse that work before
                    // any provisional event can reach the durable batch.
                    if boundary == GenerationBoundary::AfterDecoderForward
                        && observed.load(Ordering::SeqCst) == 2
                    {
                        let available = scope
                            .memory_governor()
                            .available(nxrt_memory_api::Tier::Host);
                        anyhow::ensure!(available > 0, "pressure fixture needs positive real canonical headroom before it can exhaust it");
                        *held.lock().unwrap() = Some(scope.reserve_external(
                            available,
                            crate::ProcessorAllocationRole::Scratch,
                        )?);
                        anyhow::ensure!(scope.memory_governor().available(nxrt_memory_api::Tier::Host) == 0, "real canonical Host headroom must be exhausted before publication admission");
                    }
                    Ok(())
                })
                .into_streaming()?;
        let batches = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut sink = RecordedBatchSink {
            batches: batches.clone(),
            cancel: None,
            reserve_count: 0,
            fail_at: None,
        };
        let mut generation = request(vec![token; 6], 6, false);
        generation.options.max_constraint_bytes = piece_bytes * 8;
        let error = engine
            .generate_committed_batches_with_tool_policy_sink(
                session,
                generation.clone(),
                ToolCallPolicy::Disabled,
                authority,
                None,
                &mut sink,
            )
            .expect_err("real governed pressure after forward must refuse unpublished work");
        assert_eq!(
            forwards.load(Ordering::SeqCst),
            2,
            "prefill plus one real one-token verifier forward must precede pressure: {error:#}"
        );
        let diagnostic = format!("{error:#}");
        assert!(
            diagnostic.contains("shared Host/process capacity before allocation")
                && diagnostic.contains("headroom"),
            "must refuse real governed capacity admission, not a synthetic checkpoint error: {diagnostic}"
        );
        let published = batches
            .lock()
            .unwrap()
            .iter()
            .map(|batch| {
                batch
                    .events()
                    .iter()
                    .map(|event| event.token_id)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert!(
            published.is_empty(),
            "named={named}: quota refusal must precede every batch; published={published:?}; stats={:?}; {diagnostic}",
            engine.last_speculative_stats()
        );
        assert!(
            pressure.lock().unwrap().is_some(),
            "the real pressure owner must be acquired before the subsequent publication refusal: {error:#}"
        );
        if let Some(id) = session {
            assert_eq!(engine.native_sessions[&id].tokens, baseline.unwrap());
            assert!(engine.native_sessions[&id].poison.is_none());
            assert!(engine.native_sessions[&id].ngram_checkpoint.is_none());
        } else {
            assert!(
                engine
                    .native_sessions
                    .values()
                    .all(|state| state.tokens.is_empty() && state.ngram_checkpoint.is_none())
            );
        }
        drop(pressure.lock().unwrap().take());
        let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
        assert_eq!(before.len(), after.len());
        assert_eq!(before.host_contents(), after.host_contents());
        assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
        let actual = match session {
            Some(id) => engine.generate_in_session(id, generation.clone())?,
            None => engine.generate(generation.clone())?,
        };
        let ordinary = ngram_engine(root.path(), false)?.generate(generation.clone())?;
        assert_eq!(actual.token_ids, ordinary.token_ids);
        assert_eq!(actual.text, ordinary.text);
        let expected = match reference_session {
            Some(id) => reference.generate_in_session(id, generation)?,
            None => reference.generate(generation)?,
        };
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.text, expected.text);
        let stats = engine.last_speculative_stats();
        assert!(
            stats.proposed_tokens > 0 && stats.accepted_tokens > 0,
            "healthy retry must execute the configured strategy {mode:?}: {stats:?}"
        );
        if matches!(
            mode,
            SpeculativeMode::NgramMap(_) | SpeculativeMode::NgramMod(_)
        ) {
            let id = session.unwrap_or_else(|| engine.native_default_session.unwrap());
            let identity = engine.ensure_native_session_dispatchable(id)?;
            let map = engine.native_sessions[&id]
                .ngram_checkpoint
                .as_ref()
                .expect("healthy map retry must install its real committed checkpoint");
            assert!(
                map.matching_checkpoint(identity, engine.native_session.as_ref().unwrap())
                    .is_some()
            );
        }
        same_physical_state(&mut engine, &mut reference)?;
    }
    Ok(())
}

fn ngram_cycle_fixture() -> anyhow::Result<(tempfile::TempDir, [TokenId; 3])> {
    let root = tempfile::tempdir()?;
    let ids = ngram_fixture::build_cycle(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        ["tok22", "tok23", "tok24"],
    )?;
    Ok((root, ids))
}

/// Independent physical oracle: explicit known token rows, no proposer,
/// cursor, acceptance, stop parser or production prefix-restoration helper.
fn cycle_physical_oracle(
    root: &Path,
    cycle: [TokenId; 3],
    named: bool,
    prompt: &[TokenId],
    materialized: usize,
) -> anyhow::Result<Engine> {
    let mut oracle = ngram_engine(root, false)?;
    if named {
        let id = oracle.create_session()?;
        let mut warm = request(vec![cycle[0]], 1, false);
        warm.options.speculative_mode = Some(SpeculativeMode::None);
        oracle.generate_in_session(id, warm)?;
    }
    let native = oracle.native_session.as_mut().unwrap();
    let past = native.current_len();
    native.decode(&prompt[past..], past)?;
    for index in 0..materialized {
        native.decode(&[cycle[index % cycle.len()]], prompt.len() + index)?;
    }
    Ok(oracle)
}

mod pcm_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/build_streaming_pcm.rs"
    ));
}

struct TestPcmSink(tokio::sync::mpsc::Sender<crate::pipeline::CommittedPcmBatch>);
struct TestPcmPermit(tokio::sync::mpsc::OwnedPermit<crate::pipeline::CommittedPcmBatch>);
impl crate::pipeline::PcmBatchSink for TestPcmSink {
    fn reserve(&mut self) -> anyhow::Result<Box<dyn crate::pipeline::PcmBatchPermit>> {
        Ok(Box::new(TestPcmPermit(
            self.0.clone().try_reserve_owned().map_err(|error| {
                anyhow::anyhow!("reserve actual PCM test channel before forward: {error}")
            })?,
        )))
    }
}
impl crate::pipeline::PcmBatchPermit for TestPcmPermit {
    fn publish(self: Box<Self>, batch: crate::pipeline::CommittedPcmBatch) {
        self.0.send(batch);
    }
}
fn pcm_request(steps: usize) -> GenerateRequest {
    GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![0]),
        options: GenerateOptions {
            max_new_tokens: steps,
            stop_on_eos: false,
            temperature: 0.0,
            ..Default::default()
        },
    }
}
fn pcm_engine(path: &std::path::Path) -> anyhow::Result<Engine> {
    Engine::from_dir(
        path,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}
fn pcm_expected_bytes(
    token: u32,
    steps: usize,
    format: crate::pipeline::AudioOutputFormat,
) -> Vec<u8> {
    pcm_fixture::expected_f32(token, steps)
        .into_iter()
        .flat_map(|sample| match format {
            crate::pipeline::AudioOutputFormat::PcmF32Le => sample.to_le_bytes().to_vec(),
            crate::pipeline::AudioOutputFormat::PcmS16Le => ((sample.clamp(-1.0, 1.0) * 32767.0)
                .round() as i16)
                .to_le_bytes()
                .to_vec(),
            crate::pipeline::AudioOutputFormat::Wav => {
                panic!("raw fixture oracle requires PCM")
            }
        })
        .collect()
}
fn pcm_bytes(batch: crate::pipeline::CommittedPcmBatch) -> Vec<u8> {
    batch
        .into_iter()
        .flat_map(|chunk| {
            assert_eq!(chunk.sample_rate_hz, 16000);
            assert_eq!(chunk.channels, 2);
            chunk.bytes
        })
        .collect()
}
struct ReleasePcmGate(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
impl ReleasePcmGate {
    fn release(&self) {
        let (lock, wake) = &*self.0;
        *lock.lock().unwrap() = true;
        wake.notify_all();
    }
}
impl Drop for ReleasePcmGate {
    fn drop(&mut self) {
        self.release();
    }
}

mod batch;
mod cancel;
mod commit;
mod mtp;
mod recompute;
mod stream;
