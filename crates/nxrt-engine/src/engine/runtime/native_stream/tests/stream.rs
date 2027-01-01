use super::*;

#[test]
fn native_conditioning_changes_precede_workspace_on_all_engine_entry_paths() -> anyhow::Result<()> {
    use crate::native_decode::{NativeDecodeSession, NativeRequestInputValues};
    use nxrt_session::Tensor;
    let root = conditioned_fixture();
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("inference_metadata.yaml"))?)?;
    let shape =
        metadata["pipeline"]["workflow"]["inputs"]["request.audio_features"]["contract"]["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| usize::try_from(n.as_u64().unwrap()).unwrap())
            .collect::<Vec<_>>();
    let vocabulary: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("tokenizer.json"))?)?;
    let id =
        |word: &str| u32::try_from(vocabulary["model"]["vocab"][word].as_u64().unwrap()).unwrap();
    let prompt = vec![id("hello"), id("tok22")];
    for route in 0..9 {
        let mut engine = Engine::from_dir(
            &root,
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )?;
        let named = matches!(route, 2 | 5 | 8)
            .then(|| engine.create_session())
            .transpose()?;
        let mut observed = Vec::new();
        let mut outgoing = None;
        for level in [-20.0, 0.0, -20.0] {
            let inputs = || -> anyhow::Result<Vec<(String, Tensor)>> {
                Ok(vec![(
                    "audio_features".into(),
                    Tensor::from_f32(&shape, &vec![level; shape.iter().product()])?,
                )])
            };
            // Independent fresh physical decoder oracle: no Engine cache,
            // transaction, request-static scope or workspace helper.
            let mut oracle = NativeDecodeSession::load_with_resolved_io(
                root.join("model.onnx.textproto"),
                NativeDecodeDevice::Cpu,
            )?;
            let mut logits = oracle.decode_with_step_inputs(&prompt, 0, &inputs()?)?;
            let expected = u32::try_from(
                logits
                    .row_mut(0)?
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0,
            )?;
            let values = NativeRequestInputValues::new(inputs()?);
            let actual = engine.with_native_request_inputs(&values, |engine| {
                let mut request = request(prompt.clone(), 1, route == 0 || route == 3);
                match route {
                    0 | 1 => engine.generate(request),
                    2 => engine.generate_in_session(named.unwrap(), request),
                    3..=5 => {
                        let mut sink = RecordedBatchSink {
                            batches: Arc::new(std::sync::Mutex::new(Vec::new())),
                            cancel: None,
                            reserve_count: 0,
                            fail_at: None,
                        };
                        engine.generate_committed_batches_with_tool_policy_sink(
                            named,
                            request,
                            ToolCallPolicy::Disabled,
                            StreamingGenerationControl::new(),
                            None,
                            &mut sink,
                        )
                    }
                    6 => {
                        let chain = engine.build_governed_processor_chain(
                            &mut request.options,
                            false,
                            crate::text_execution::TextExecutionDemand::IfProjected,
                            &crate::ToolCallPolicy::Disabled,
                        )?;
                        let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
                        engine.generate_native_from_token_ids(
                            &prompt,
                            &request.options,
                            &chain,
                            &tokenizer,
                        )
                    }
                    7 => {
                        let result = engine.prefill(crate::PrefillRequest {
                            prompt: GeneratePrompt::TokenIds(prompt.clone()),
                            max_context: None,
                            cold_start: false,
                        })?;
                        assert_eq!(result.prompt_tokens, prompt.len());
                        engine.generate(request)
                    }
                    8 if level == 0.0 => engine.generate(request),
                    8 => engine.generate_in_session(named.unwrap(), request),
                    _ => unreachable!(),
                }
            })?;
            assert_eq!(actual.token_ids, [expected], "route={route} level={level}");
            if route == 8 {
                if observed.is_empty() {
                    outgoing = Some(engine.native_session.as_mut().unwrap().snapshot_past()?);
                } else if level == 0.0 {
                    let before = outgoing.as_ref().unwrap();
                    let retained = engine.native_sessions[&named.unwrap()]
                        .retained_execution
                        .as_ref()
                        .context("conditioned owner must be retained before workspace preparation")?
                        .snapshot();
                    assert_eq!(
                        retained.conditioning_identity(),
                        before.conditioning_identity()
                    );
                    assert_eq!(retained.len(), before.len());
                    assert_eq!(retained.host_contents(), before.host_contents());
                }
            }
            observed.push(expected);
        }
        assert_ne!(
            observed[0], observed[1],
            "fixture must detect stale conditioning"
        );
        assert_eq!(observed[0], observed[2]);
    }
    Ok(())
}

#[test]
fn anonymous_cold_stream_abort_discards_only_the_request_cache() -> anyhow::Result<()> {
    for preceding_stream in [false, true] {
        let mut engine = engine()?;
        let warm = request(vec![4], 1, true);
        if preceding_stream {
            engine.generate_committed_stream_with_tool_policy_callbacks(
                None,
                warm,
                ToolCallPolicy::Disabled,
                StreamingGenerationControl::new(),
                None,
                Some(&mut |_| Ok(())),
            )?;
        } else {
            engine.generate(warm)?;
        }
        assert!(engine.native_active_session.is_some());
        assert!(engine.native_session.as_ref().unwrap().current_len() > 0);

        let cold = request(vec![5, 4], 2, true);
        let control = crate::GenerationControl::new()
            .with_checkpoint(|boundary| {
                if boundary == GenerationBoundary::AfterLoopSetup {
                    anyhow::bail!("anonymous cold setup fault");
                }
                Ok(())
            })
            .into_streaming()?;
        let error = engine
            .generate_committed_stream_with_tool_policy_callbacks(
                None,
                cold.clone(),
                ToolCallPolicy::Disabled,
                control,
                None,
                Some(&mut |_| panic!("setup fault must precede token publication")),
            )
            .expect_err("the injected setup fault must abort the anonymous request");
        assert!(format!("{error:#}").contains("anonymous cold setup fault"));
        assert!(engine.native_active_session.is_none());
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 0);

        let expected = self::engine()?.generate(cold.clone())?;
        let actual = engine.generate_committed_stream_with_tool_policy_callbacks(
            None,
            cold,
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            Some(&mut |_| Ok(())),
        )?;
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.prefix_cache_hit_len, 0);
    }
    Ok(())
}

#[test]
fn cold_stream_setup_abort_restores_named_session_before_native_forward() -> anyhow::Result<()> {
    for cancellation in [false, true] {
        let mut engine = engine()?;
        let mut reference = self::engine()?;
        let session = engine.create_session()?;
        let control_session = reference.create_session()?;
        engine.generate_in_session(session, request(vec![4], 1, false))?;
        reference.generate_in_session(control_session, request(vec![4], 1, false))?;
        let before = engine.native_sessions[&session].tokens.clone();
        let mut prompt = before.to_vec();
        prompt.push(5);
        let flag = Arc::new(AtomicBool::new(false));
        let probe = flag.clone();
        let control = crate::GenerationControl::from_cancellation_probe(move || {
            probe.load(Ordering::Acquire)
        })
        .with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::AfterLoopSetup {
                if cancellation {
                    flag.store(true, Ordering::Release);
                } else {
                    anyhow::bail!("cold streaming setup checkpoint fault");
                }
            }
            Ok(())
        })
        .into_streaming()?;
        let mut events = Vec::new();
        let error = engine
            .generate_committed_stream_with_tool_policy_callbacks(
                Some(session),
                request(prompt.clone(), 2, true),
                ToolCallPolicy::Disabled,
                control,
                None,
                Some(&mut |event| {
                    events.push(event);
                    Ok(())
                }),
            )
            .expect_err("setup cancellation/fault must restore the existing named session");
        if cancellation {
            assert!(
                error.downcast_ref::<GenerationCancelled>().is_some(),
                "{error:#}"
            );
        } else {
            assert!(
                format!("{error:#}").contains("cold streaming setup checkpoint fault"),
                "{error:#}"
            );
        }
        assert!(events.is_empty());
        assert_eq!(engine.native_sessions[&session].tokens, before);
        assert!(engine.native_sessions[&session].poison.is_none());
        assert_eq!(engine.native_active_session, Some(session));
        same_physical_state(&mut engine, &mut reference)?;
        let resumed = engine.generate_in_session(session, request(prompt.clone(), 1, false))?;
        let expected = reference.generate_in_session(control_session, request(prompt, 1, false))?;
        assert_eq!(resumed.token_ids, expected.token_ids);
        same_physical_state(&mut engine, &mut reference)?;
    }
    Ok(())
}

#[test]
fn committed_stream_reuses_empty_publication_storage_after_encoding_error() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let generate = |engine: &mut Engine| {
        engine.generate_committed_stream_with_tool_policy_callbacks(
            None,
            request(vec![4], 3, true),
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            None,
        )
    };
    let first = generate(&mut engine)?;
    let storage = engine.consume_committed_workflow_publications(|batch| {
        assert_eq!(batch.len(), first.token_ids.len());
        batch.as_ptr()
    });
    assert!(engine.consume_committed_workflow_publications(<[_]>::is_empty));
    let second = generate(&mut engine)?;
    assert_eq!(first.token_ids, second.token_ids);
    let failed = engine.consume_committed_workflow_publications(|batch| {
        assert_eq!(batch.len(), second.token_ids.len());
        assert_eq!(storage, batch.as_ptr());
        Err::<(), _>("encoding failed")
    });
    assert_eq!(failed, Err("encoding failed"));
    assert!(engine.consume_committed_workflow_publications(<[_]>::is_empty));
    generate(&mut engine)?;
    let owned = engine.take_committed_workflow_publications();
    assert_eq!(storage, owned.as_ptr());
    assert_eq!(owned.len(), first.token_ids.len());
    assert!(engine.take_committed_workflow_publications().is_empty());
    Ok(())
}

#[test]
fn static_stream_rejection_cannot_return_previous_response_publications() -> anyhow::Result<()> {
    let mut engine = engine()?;
    engine.generate(request(vec![4], 1, false))?;
    assert!(
        !engine.take_committed_workflow_publications().is_empty(),
        "the control must actually create final workflow publications"
    );
    engine.generate(request(vec![4], 1, false))?;
    let before = engine.native_session.as_mut().unwrap().snapshot_past()?;
    let mut admissions = 0;
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            None,
            request(vec![4], 0, false),
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            Some(&mut || admissions += 1),
            None,
        )
        .expect_err("zero output budget must fail validation before admission");
    assert!(format!("{error:#}").contains("max_new_tokens"), "{error:#}");
    assert_eq!(admissions, 0);
    assert!(engine.take_committed_workflow_publications().is_empty());
    let after = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(before.len(), after.len());
    assert_eq!(before.host_contents(), after.host_contents());
    assert_eq!(before.cpu_kv_snapshot(), after.cpu_kv_snapshot());
    Ok(())
}

#[test]
fn streaming_second_forward_failure_preserves_published_named_prefix() -> anyhow::Result<()> {
    let mut engine = engine()?;
    let mut reference = self::engine()?;
    let session = engine.create_session()?;
    let reference_session = reference.create_session()?;
    let expected = reference.generate_in_session(reference_session, request(vec![4], 1, false))?;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = forwards.clone();
    let authority = crate::GenerationControl::new()
        .with_checkpoint(move |boundary| {
            if boundary == GenerationBoundary::AfterDecoderForward {
                let count = observed.fetch_add(1, Ordering::SeqCst) + 1;
                anyhow::ensure!(count != 2, "second Native streaming forward fault");
            }
            Ok(())
        })
        .into_streaming()?;
    let mut events = Vec::new();
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            Some(session),
            request(vec![4], 3, false),
            ToolCallPolicy::Disabled,
            authority,
            None,
            Some(&mut |event| {
                events.push(event);
                Ok(())
            }),
        )
        .expect_err("the second actual forward must fail after one committed event");
    assert!(
        format!("{error:#}").contains("second Native streaming forward fault"),
        "{error:#}"
    );
    assert_eq!(forwards.load(Ordering::SeqCst), 2);
    assert_eq!(
        events
            .iter()
            .map(|event| event.token_id)
            .collect::<Vec<_>>(),
        expected.token_ids.as_slice().to_vec()
    );
    assert_eq!(
        engine.native_sessions[&session].tokens,
        reference.native_sessions[&reference_session].tokens
    );
    assert!(engine.native_sessions[&session].poison.is_none());
    same_physical_state(&mut engine, &mut reference)?;
    let mut continuation = engine.native_sessions[&session].tokens.to_vec();
    continuation.push(5);
    let actual = engine.generate_in_session(session, request(continuation.clone(), 1, false))?;
    let expected =
        reference.generate_in_session(reference_session, request(continuation, 1, false))?;
    assert_eq!(actual.token_ids, expected.token_ids);
    same_physical_state(&mut engine, &mut reference)?;
    Ok(())
}
