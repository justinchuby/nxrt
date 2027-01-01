use super::*;

#[test]
fn native_explicit_cold_recomputes_the_full_prompt_after_a_warm_none_continuation()
-> anyhow::Result<()> {
    let (root, cycle) = ngram_cycle_fixture()?;
    let mut engine = ngram_engine(root.path(), false)?;
    let prompt = cycle.iter().copied().cycle().take(6).collect::<Vec<_>>();
    let warm = engine.generate(request(prompt.clone(), 3, false))?;
    let mut continuation = prompt;
    continuation.extend_from_slice(&warm.token_ids);
    continuation.push(cycle[0]);
    let mut cold = request(continuation.clone(), 1, true);
    cold.options.speculative_mode = Some(SpeculativeMode::None);
    let result = engine.generate(cold)?;
    assert_eq!(
        result.prefix_cache_hit_len, 0,
        "explicit cold_start still discards target prefix reuse"
    );
    let mut oracle = ngram_engine(root.path(), false)?;
    oracle
        .native_session
        .as_mut()
        .unwrap()
        .decode(&continuation, 0)?;
    assert_eq!(result.retained_cache_tokens, continuation.len());
    same_physical_state(&mut engine, &mut oracle)?;
    Ok(())
}

#[test]
fn native_pcm_first_committed_waveform_precedes_second_real_iteration_and_matches_buffered_source()
-> anyhow::Result<()> {
    for format in [
        crate::pipeline::AudioOutputFormat::PcmF32Le,
        crate::pipeline::AudioOutputFormat::PcmS16Le,
    ] {
        let root = tempfile::tempdir()?;
        pcm_fixture::build(
            root.path(),
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            pcm_fixture::Options::default(),
        );
        let original = std::fs::read(root.path().join("pcm/model.onnx.textproto"))?;
        let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
        let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
        let gate = ReleasePcmGate(Arc::new((
            std::sync::Mutex::new(false),
            std::sync::Condvar::new(),
        )));
        let held = gate.0.clone();
        let once = std::sync::atomic::AtomicBool::new(false);
        let test_gate = crate::config::NativeStreamTestGate::new(move |accepted, _| {
            assert_eq!(
                accepted, 1,
                "fixture selects exactly one actual token per waveform quantum"
            );
            if once.swap(true, Ordering::SeqCst) {
                return;
            }
            entered.try_send(()).unwrap();
            let (lock, wake) = &*held;
            let (released, timeout) = wake
                .wait_timeout_while(
                    lock.lock().unwrap(),
                    std::time::Duration::from_secs(30),
                    |released| !*released,
                )
                .unwrap();
            assert!(
                *released && !timeout.timed_out(),
                "held second actual Native waveform iteration was not released"
            );
        });
        let path = root.path().to_path_buf();
        let worker = std::thread::spawn(move || -> anyhow::Result<(Vec<u32>, bool)> {
            let mut engine = Engine::from_dir(
                &path,
                EngineConfig {
                    decode_backend: EngineDecodeBackend::Native,
                    native_device: Some(NativeDecodeDevice::Cpu),
                    ..Default::default()
                }
                .with_native_stream_test_gate(Some(test_gate)),
            )?;
            let mut sink = TestPcmSink(sender);
            let mut info = None;
            let mut request = pcm_request(2);
            // A real multi-token prefill must become the one-token carried
            // sequence on the second physical decoder iteration.
            request.prompt = GeneratePrompt::TokenIds(vec![0, 1, 0]);
            let result = engine.generate_committed_pcm_stream(
                request,
                "audio",
                format,
                StreamingGenerationControl::new(),
                Some(&mut |actual| info = Some(actual.clone())),
                &mut sink,
            )?;
            let info = info.context("actual PCM admission metadata was not observed")?;
            assert_eq!(info.sample_rate_hz(), 16000);
            assert_eq!(info.channels(), 2);
            assert!(info.content_type().contains("rate=16000;channels=2"));
            let publications = engine.take_committed_workflow_publications();
            let mut summary = false;
            for publication in publications {
                match publication {
                    crate::pipeline::WorkflowOutputPublication::Materialized {
                        output,
                        finality,
                        ..
                    } => {
                        assert_ne!(
                            output, "audio",
                            "selected PCM must not be duplicated by response-final delivery"
                        );
                        if output == "summary" {
                            assert_eq!(finality, crate::pipeline::OutputFinality::Final);
                            summary = true;
                        }
                    }
                    other => anyhow::bail!("unexpected fixture output {other:?}"),
                }
            }
            Ok((result.token_ids.to_vec(), summary))
        });
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("first real Native PCM commit did not reach its gate")?;
        let first = pcm_bytes(
            receiver
                .blocking_recv()
                .context("first actual PCM batch absent")?,
        );
        assert_eq!(first, pcm_expected_bytes(1, 1, format));
        assert!(matches!(
            receiver.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
        assert!(
            !worker.is_finished(),
            "first waveform must be visible before the held second iteration completes"
        );
        gate.release();
        let second = pcm_bytes(
            receiver
                .blocking_recv()
                .context("second actual PCM batch absent")?,
        );
        let mut all = first;
        all.extend(second);
        let (tokens, summary) = worker
            .join()
            .map_err(|_| anyhow::anyhow!("actual PCM owner thread panicked"))??;
        assert_eq!(tokens, vec![1, 1]);
        assert!(summary);
        assert_eq!(all, pcm_expected_bytes(1, 2, format));
        assert!(receiver.blocking_recv().is_none());
        // A separate, real same-source buffered execution is the differential reference.
        let mut buffered = pcm_engine(root.path())?;
        let mut request = pcm_request(2);
        // Keep the buffered speech route's actual one-row TokenRows ABI.
        request.prompt = GeneratePrompt::TokenRows(vec![vec![0, 1, 0]]);
        let outputs = buffered
            .run_generation_outputs(crate::pipeline::PipelineGenerateRequest::new(request))?;
        let expected = buffered.encode_audio_output(&outputs, "audio", format)?;
        assert_eq!(all, expected.bytes);
        assert_eq!(
            std::fs::read(root.path().join("pcm/model.onnx.textproto"))?,
            original
        );
    }
    Ok(())
}

#[test]
fn native_pcm_late_nonfinite_preserves_committed_prefix_and_same_engine_retry() -> anyhow::Result<()>
{
    let root = tempfile::tempdir()?;
    pcm_fixture::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        pcm_fixture::Options {
            nonfinite_second: true,
            empty_first: false,
        },
    );
    let mut engine = pcm_engine(root.path())?;
    let before = engine
        .native_component_run_count()
        .context("authored waveform must use a real Native component")?;
    let (sender, mut receiver) = tokio::sync::mpsc::channel(4);
    let mut sink = TestPcmSink(sender);
    let error = engine
        .generate_committed_pcm_stream(
            pcm_request(2),
            "audio",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
            StreamingGenerationControl::new(),
            None,
            &mut sink,
        )
        .expect_err("second actual waveform quantum must contain NaN");
    assert!(format!("{error:#}").contains("not finite"), "{error:#}");
    assert_eq!(
        pcm_bytes(
            receiver
                .try_recv()
                .context("first committed PCM disappeared after later failure")?
        ),
        pcm_expected_bytes(1, 1, crate::pipeline::AudioOutputFormat::PcmF32Le)
    );
    assert!(matches!(
        receiver.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Empty)
    ));
    assert!(
        engine.take_committed_workflow_publications().is_empty(),
        "failed response cannot publish its complementary final output"
    );
    assert_eq!(engine.native_component_run_count(), Some(before + 5));
    let active = engine
        .native_active_session
        .context("first committed Native prefix disappeared")?;
    assert_eq!(
        &*engine.native_sessions.get(&active).unwrap().tokens,
        &[0, 1]
    );
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    let (sender, mut healthy) = tokio::sync::mpsc::channel(2);
    let mut retry = TestPcmSink(sender);
    let result = engine.generate_committed_pcm_stream(
        pcm_request(1),
        "audio",
        crate::pipeline::AudioOutputFormat::PcmF32Le,
        StreamingGenerationControl::new(),
        None,
        &mut retry,
    )?;
    assert_eq!(result.token_ids, vec![1]);
    assert_eq!(
        pcm_bytes(healthy.try_recv()?),
        pcm_expected_bytes(1, 1, crate::pipeline::AudioOutputFormat::PcmF32Le)
    );
    assert_eq!(engine.native_component_run_count(), Some(before + 8));
    Ok(())
}

#[test]
fn native_pcm_empty_append_is_not_eos_and_selected_token_changes_real_waveform()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    pcm_fixture::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        pcm_fixture::Options {
            empty_first: true,
            ..Default::default()
        },
    );
    let mut engine = pcm_engine(root.path())?;
    for token in [1, 0] {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(3);
        let mut sink = TestPcmSink(sender);
        let mut request = pcm_request(2);
        request
            .options
            .logit_bias
            .insert(token, crate::logits::LogitBias::Add(100.0));
        let result = engine.generate_committed_pcm_stream(
            request,
            "audio",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
            StreamingGenerationControl::new(),
            None,
            &mut sink,
        )?;
        assert_eq!(result.token_ids, vec![token, token]);
        let first = pcm_bytes(receiver.try_recv()?);
        assert!(
            first.is_empty(),
            "first actual Slice is empty, not a fabricated nonempty waveform"
        );
        let second = pcm_bytes(receiver.try_recv()?);
        let full = pcm_expected_bytes(token, 2, crate::pipeline::AudioOutputFormat::PcmF32Le);
        assert_eq!(second, full[6 * 4..]);
        assert!(matches!(
            receiver.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
    }
    Ok(())
}

#[test]
fn native_pcm_cold_admission_preserves_controls_and_rejects_nonappend_before_forward()
-> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    pcm_fixture::build(
        root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        pcm_fixture::Options::default(),
    );
    let mut engine = pcm_engine(root.path())?;
    let before = engine.native_component_run_count();
    for case in ["wav", "rows", "zero-width", "actual-speculation"] {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
        let mut sink = TestPcmSink(sender);
        let mut request = pcm_request(2);
        let format = if case == "wav" {
            crate::pipeline::AudioOutputFormat::Wav
        } else {
            crate::pipeline::AudioOutputFormat::PcmF32Le
        };
        match case {
            "rows" => request.prompt = GeneratePrompt::TokenRows(vec![vec![0], vec![1]]),
            "zero-width" => request.options.num_speculative_tokens = Some(0),
            "actual-speculation" => {
                request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
                    ngram: 1,
                    max_tokens: 2,
                })
            }
            _ => {}
        }
        let error = engine
            .generate_committed_pcm_stream(
                request,
                "audio",
                format,
                StreamingGenerationControl::new(),
                None,
                &mut sink,
            )
            .expect_err("unsupported raw PCM request must fail before execution");
        assert!(
            error
                .downcast_ref::<crate::ProcessorConfigurationError>()
                .is_some(),
            "{case}: {error:#}"
        );
        let text = format!("{error:#}");
        assert!(
            match case {
                "wav" => text.contains("raw pcm/pcm16"),
                "rows" => text.contains("one TokenIds/Text prompt row"),
                "zero-width" => text.contains("must be greater than zero"),
                "actual-speculation" => text.contains("resolved speculative executor"),
                _ => false,
            },
            "{case}: {text}"
        );
        assert_eq!(engine.native_component_run_count(), before);
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);
        assert!(matches!(
            receiver.try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ));
    }
    // Non-greedy prompt lookup resolves to the existing ordinary executor;
    // explicit controls are retained, not rejected by field presence.
    let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
    let mut sink = TestPcmSink(sender);
    let mut request = pcm_request(1);
    request.options.greedy = false;
    request.options.temperature = 1.0;
    request.options.top_k = 1;
    request.options.seed = Some(41);
    request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
        ngram: 1,
        max_tokens: 2,
    });
    let result = engine.generate_committed_pcm_stream(
        request,
        "audio",
        crate::pipeline::AudioOutputFormat::PcmF32Le,
        StreamingGenerationControl::new(),
        None,
        &mut sink,
    )?;
    assert_eq!(result.token_ids.as_slice(), &[1]);
    assert_eq!(
        pcm_bytes(receiver.try_recv()?),
        pcm_expected_bytes(1, 1, crate::pipeline::AudioOutputFormat::PcmF32Le)
    );

    // A declared output colliding with a real producer SSA slot is readable;
    // metadata admission permits it, so delivery-only admission must refuse it.
    let read_root = tempfile::tempdir()?;
    pcm_fixture::build(
        read_root.path(),
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
        pcm_fixture::Options::default(),
    );
    let read_path = read_root.path().join("inference_metadata.yaml");
    let mut read_metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&read_path)?)?;
    let outputs = read_metadata["pipeline"]["workflow"]["outputs"]
        .as_mapping_mut()
        .unwrap();
    let declaration = outputs
        .remove(serde_yaml::Value::String("audio".into()))
        .unwrap();
    outputs.insert(serde_yaml::Value::String("step.pcm".into()), declaration);
    for node in read_metadata["pipeline"]["workflow"]["steps"][0]["steps"]
        .as_sequence_mut()
        .unwrap()
    {
        if node["output"].as_str() == Some("audio") {
            node["output"] = serde_yaml::Value::String("step.pcm".into());
        }
    }
    std::fs::write(read_path, serde_yaml::to_string(&read_metadata)?)?;
    let mut reader = pcm_engine(read_root.path())?;
    let before = reader.native_component_run_count();
    let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
    let mut sink = TestPcmSink(sender);
    let error = reader
        .generate_committed_pcm_stream(
            pcm_request(2),
            "step.pcm",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
            StreamingGenerationControl::new(),
            None,
            &mut sink,
        )
        .expect_err("reading the output slot must refuse delivery-only streaming");
    assert!(
        format!("{error:#}").contains("is read by the workflow"),
        "{error:#}"
    );
    assert_eq!(reader.native_component_run_count(), before);
    assert_eq!(reader.native_session.as_ref().unwrap().current_len(), 0);
    assert!(receiver.try_recv().is_err());

    let metadata_path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&metadata_path)?)?;
    for node in metadata["pipeline"]["workflow"]["steps"][0]["steps"]
        .as_sequence_mut()
        .unwrap()
    {
        if node["output"].as_str() == Some("audio") {
            node["mode"] = serde_yaml::Value::String("replace".into());
            node["axis"] = serde_yaml::Value::Null;
        }
    }
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    let mut invalid = pcm_engine(root.path())?;
    let before = invalid.native_component_run_count();
    let (sender, _receiver) = tokio::sync::mpsc::channel(2);
    let mut sink = TestPcmSink(sender);
    let error = invalid
        .generate_committed_pcm_stream(
            pcm_request(1),
            "audio",
            crate::pipeline::AudioOutputFormat::PcmF32Le,
            StreamingGenerationControl::new(),
            None,
            &mut sink,
        )
        .expect_err("a replace emit is not an append-only raw stream");
    assert!(
        format!("{error:#}").contains("requires append"),
        "{error:#}"
    );
    assert_eq!(invalid.native_component_run_count(), before);
    assert_eq!(invalid.native_session.as_ref().unwrap().current_len(), 0);
    Ok(())
}
