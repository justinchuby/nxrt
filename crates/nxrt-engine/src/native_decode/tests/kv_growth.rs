use super::*;

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_logits_rows_aux_stays_persistently_bound() -> anyhow::Result<()> {
    // An auxiliary output shaped by the `logits_indices` rows (e.g. the hidden
    // state of each logits row) is a decode unit: captured decode binds
    // `logits_indices` to one row, so capture is not declined for it.
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }
    let decoder = build_cuda_decoder(true, 16, AuxOutput::SymbolicLogitsRows)?;
    assert!(
        decoder.cuda_auxiliary_bind_declines().is_empty(),
        "{:?}",
        decoder.cuda_auxiliary_bind_declines()
    );
    let state = decoder.cuda.as_ref().expect("CUDA state");
    assert_eq!(state.auxiliary_binding_range.len(), 1);
    assert_eq!(
        state.bindings[state.auxiliary_binding_range.start].output_name(),
        Some("auxiliary_state")
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_symbolic_total_seq_aux_declines_capture_but_decodes_eagerly() -> anyhow::Result<()> {
    // F2 negative case (the F1 path): an auxiliary output whose symbolic dim
    // is `total_seq` — NOT batch/query-seq — cannot be collapsed to a fixed
    // persistent binding without under-allocating. F1 must decline capture
    // at binding time (leaving the output unbound), yet decode MUST still
    // work via the eager device path, producing correct output.
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const MAX_LEN: usize = 16;
    const TOKENS: [TokenId; 8] = [3, 17, 5, 29, 11, 23, 7, 31];

    // Request graph capture; F1 must decline it structurally.
    let mut declined = build_cuda_decoder(true, MAX_LEN, AuxOutput::SymbolicTotalSeq)?;
    {
        let state = declined.cuda.as_ref().expect("CUDA state");
        assert!(
            !state.graph_enabled,
            "F1 must disable capture for an unresolved-symbolic aux output"
        );
        // The unbindable aux output is left out of the persistent bindings.
        assert_eq!(state.auxiliary_binding_range.len(), 0);
    }
    let declines = declined.cuda_auxiliary_bind_declines();
    assert_eq!(declines.len(), 1);
    assert!(declines[0].contains("auxiliary_state"));
    assert!(declines[0].contains("total"));
    assert!(declines[0].contains("not structurally batch or query-seq"));

    let addresses = binding_addresses(&declined);
    let declined_logits = run_capture_safe_decode(&mut declined, &TOKENS, &addresses, MAX_LEN)?;
    let stats = declined.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(!stats.graph.enabled);
    assert_eq!(stats.graph.captures, 0);
    assert_eq!(stats.graph.replays, 0);
    assert_eq!(stats.graph.fallbacks, 0);
    let reason = stats
        .graph
        .decline_reason
        .as_deref()
        .expect("a binding-time capture decline must be observable");
    assert!(
        reason.contains("predicate `auxiliary_outputs_have_fixed_persistent_shapes`"),
        "{reason}"
    );

    // Decode is bit-exact with a plain eager (graph_capture=false) run — the
    // unresolved aux output changes nothing about the decode result.
    let mut eager = build_cuda_decoder(false, MAX_LEN, AuxOutput::SymbolicTotalSeq)?;
    let eager_addresses = binding_addresses(&eager);
    let eager_logits = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;
    assert_eq!(declined_logits, eager_logits);
    assert_eq!(
        declined_logits,
        TOKENS
            .iter()
            .map(|&token| vec![(token as f32).to_bits()])
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn native_decode_accepts_last_token_only_logits_and_advances_kv() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(true),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");

    let logits = session.decode(&[1, 2, 3], 0).expect("prefill");
    assert_eq!(logits, LogitsBatch::from_host_rows(vec![vec![10.0, 20.0]]));
    assert_eq!(session.current_len(), 3);

    let logits = session.decode(&[4], 3).expect("decode");
    assert_eq!(logits, LogitsBatch::from_host_rows(vec![vec![10.0, 20.0]]));
    assert_eq!(session.current_len(), 4);
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_qwen_decode_matches_cpu_tokens() -> anyhow::Result<()> {
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let Some(model_dir) = qwen_cuda_smoke_model_dir() else {
        return Ok(());
    };
    let compressed_lookups = compressed_state_map_lookups();
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let prompt = tokenizer.encode("Hello")?;
    const HORIZON: usize = 64;
    let generate = |session: &mut NativeDecodeSession| -> anyhow::Result<(Vec<TokenId>, u128)> {
        let mut logits = session
            .decode(&prompt, 0)?
            .pop()
            .context("prefill must produce logits")?;
        let mut tokens = Vec::with_capacity(HORIZON);
        let mut decode_nanos = 0u128;
        for step in 0..HORIZON {
            let token = logits
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| index as TokenId)
                .context("logits must not be empty")?;
            tokens.push(token);
            if step + 1 == HORIZON {
                break;
            }
            let start = std::time::Instant::now();
            logits = session
                .decode(&[token], session.current_len())?
                .pop()
                .context("decode must produce logits")?;
            decode_nanos += start.elapsed().as_nanos();
        }
        Ok((tokens, decode_nanos))
    };

    let mut cpu = NativeDecodeSession::load(model_dir.join("model.onnx"), NativeDecodeDevice::Cpu)?;
    let (cpu_tokens, _) = generate(&mut cpu)?;
    assert_eq!(
        cpu.compressed_state_path_stats(),
        CompressedStatePathStats::default()
    );
    drop(cpu);
    assert_eq!(compressed_state_map_lookups(), compressed_lookups);

    let mut eager = NativeDecodeSession::load_cuda_kernel_fixture(
        create_cuda_kernel_fixture,
        model_dir.join("model.onnx"),
        NativeDecodeCudaOptions {
            decode_batch: None,
            kv_max_len: Some(128),
            metadata_max_len: None,
            graph_capture: Some(false),
            weight_offload_enabled: None,
            weight_offload_stable_va: None,
        },
    )?;
    let eager_before = eager
        .cuda_kv_debug_stats()
        .context("CUDA session must expose device KV stats")?;
    let (eager_tokens, eager_nanos) = generate(&mut eager)?;
    let eager_after = eager.cuda_kv_debug_stats().unwrap();
    assert!(!eager_after.graph.enabled);
    assert_eq!(eager_after.graph.captures, 0);
    assert_eq!(eager_after.graph.replays, 0);
    assert_eq!(
        eager.compressed_state_path_stats(),
        CompressedStatePathStats::default()
    );
    drop(eager);
    assert_eq!(compressed_state_map_lookups(), compressed_lookups);

    let mut captured = NativeDecodeSession::load_cuda_kernel_fixture(
        create_cuda_kernel_fixture,
        model_dir.join("model.onnx"),
        NativeDecodeCudaOptions {
            decode_batch: None,
            kv_max_len: Some(128),
            metadata_max_len: None,
            graph_capture: Some(true),
            weight_offload_enabled: None,
            weight_offload_stable_va: None,
        },
    )?;
    let captured_before = captured.cuda_kv_debug_stats().unwrap();
    let (captured_tokens, captured_nanos) = generate(&mut captured)?;
    let captured_after = captured.cuda_kv_debug_stats().unwrap();

    assert_eq!(cpu_tokens.len(), HORIZON);
    assert_eq!(eager_tokens, cpu_tokens);
    assert_eq!(captured_tokens, eager_tokens);
    assert_eq!(
        &cpu_tokens[..8],
        &[11576, 42740, 11, 358, 614, 264, 3405, 911]
    );
    assert_eq!(eager_before.device_ptrs, eager_after.device_ptrs);
    assert_eq!(captured_before.device_ptrs, captured_after.device_ptrs);
    assert_eq!(
        captured_after.kv_transfers,
        DeviceBindingTransferStats::default()
    );
    assert!(captured_after.graph.enabled);
    assert_eq!(captured_after.graph.captures, 1);
    assert_eq!(captured_after.graph.replays, HORIZON as u64 - 2);
    assert_eq!(captured_after.graph.fallbacks, 0);
    assert!(captured.cuda_graph_fallback_reason().is_none());
    assert_eq!(
        captured.compressed_state_path_stats(),
        CompressedStatePathStats::default(),
        "default-off first capture and warmed replay must perform zero compressed-state lookups \
         or telemetry updates"
    );

    let eager_us = eager_nanos as f64 / (HORIZON - 1) as f64 / 1000.0;
    let captured_us = captured_nanos as f64 / (HORIZON - 1) as f64 / 1000.0;
    eprintln!(
        "native CUDA decode wall-time: eager={eager_us:.1} us/token, graph-flag={captured_us:.1} us/token, delta={:.1}%",
        (captured_us / eager_us - 1.0) * 100.0
    );

    captured.rewind(captured_after.logical_len - 2)?;
    let rewound = captured.cuda_kv_debug_stats().unwrap();
    assert_eq!(rewound.logical_len, captured_after.logical_len - 2);
    assert_eq!(rewound.device_ptrs, captured_before.device_ptrs);
    assert_eq!(rewound.kv_transfers, DeviceBindingTransferStats::default());

    captured.reset()?;
    let (second_tokens, _) = generate(&mut captured)?;
    assert_eq!(second_tokens, captured_tokens);

    captured.reset()?;
    let error = captured
        .decode(&vec![0; 129], 0)
        .expect_err("decode beyond configured KV capacity must fail");
    assert!(error.to_string().contains("CUDA KV capacity exceeded"));
    drop(captured);
    assert_eq!(
        compressed_state_map_lookups(),
        compressed_lookups,
        "default-off capture/replay/rewind/teardown must perform zero compressed-state map lookups"
    );
    Ok(())
}

/// VMM-backed CUDA KV must reserve full context while committing only the
/// buckets the sequence can touch.
///
/// This is the wiring test the allocator-only committed-range test cannot be.
/// It reads committed bytes from the KV bindings themselves, not from global VMM
/// counters that unrelated workspaces can move. Sabotaging the initial committed
/// range or dropping `committed_ranges` in the plumbing makes the load-time KV
/// commitment equal the full-context reservation and this test fails; sabotaging
/// `commits_on_demand()` makes growth replace the bindings and this test fails.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_vmm_kv_grows_in_place_and_commits_more_granules() -> anyhow::Result<()> {
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }
    let _guard = env_lock()
        .lock()
        .expect("CUDA smoke env mutex should not be poisoned");

    let Some(model_dir) = qwen_cuda_smoke_model_dir() else {
        return Ok(());
    };
    let _graph = EnvVarGuard::set("NXRT_CUDA_GRAPH", "0");
    let _kv_max = EnvVarGuard::set("NXRT_CUDA_KV_MAX_LEN", "32768");
    nxrt_cuda_memory::vmm_allocator::reset_global_vmm_stats();

    let mut session = NativeDecodeSession::load_cuda_kernel_fixture(
        create_cuda_kernel_fixture,
        model_dir.join("model.onnx"),
        Default::default(),
    )?;
    let before = session
        .cuda_kv_debug_stats()
        .context("CUDA session must expose KV stats")?;
    let full_kv = usize::try_from(session.kv_reservation(before.hard_max_len)?.0)
        .context("full KV reservation fits in usize")?;
    let binding_count = before.device_ptrs.len();
    let granule = before
        .kv_committed_bytes
        .checked_div(binding_count)
        .context("CUDA KV stats must include at least one binding")?;
    let expected_committed = |stats: &CudaKvDebugStats| -> usize {
        stats
            .device_ptrs
            .iter()
            .zip(stats.kv_physical_bytes_by_binding.iter())
            .map(|(&ptr, &bytes)| {
                if bytes == 0 {
                    0
                } else {
                    ((ptr % granule) + bytes).div_ceil(granule) * granule
                }
            })
            .sum()
    };
    let expected_physical_bytes =
        |stats: &CudaKvDebugStats| -> usize { stats.kv_physical_bytes_by_binding.iter().sum() };
    assert_eq!(
        before.kv_committed_bytes,
        expected_committed(&before),
        "load must commit exactly the rounded physical KV bucket, not the full reserved context"
    );
    assert!(
        expected_physical_bytes(&before) < full_kv / 2,
        "VMM KV should expose only the initial physical bucket at load: physical={} full_context={full_kv}",
        expected_physical_bytes(&before)
    );
    assert!(
        before.kv_committed_bytes < full_kv,
        "VMM KV should commit far less than the full reserved context at load: committed={} full_context={full_kv}",
        before.kv_committed_bytes
    );

    let required = 8193;
    assert!(
        before.hard_max_len >= required,
        "CUDA smoke fixture must allow growth to {required} tokens; hard max is {}",
        before.hard_max_len
    );
    session
        .cuda
        .as_mut()
        .context("CUDA state must be present")?
        .ensure_capacity(&mut session.session, required)?;

    let after = session.cuda_kv_debug_stats().unwrap();
    let expected_delta = expected_committed(&after) - expected_committed(&before);
    assert_eq!(
        before.device_ptrs, after.device_ptrs,
        "VMM KV growth must commit the existing virtual range, not replace bindings"
    );
    assert_eq!(
        after.kv_committed_bytes - before.kv_committed_bytes,
        expected_delta,
        "growth must commit exactly the next KV bucket delta, not global workspace traffic"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_verify_rewind_no_kv_corruption() -> anyhow::Result<()> {
    // WP1 exit criterion on real device KV: decode K draft tokens through the
    // eager M=K verify primitive, rewind to the committed length (past+j), and
    // prove a subsequent M=1 decode is BIT-IDENTICAL to a fresh M=1 decode from
    // the same committed prefix. Bit-identity proves the rewind left no stale
    // KV columns attended. Both rewind regimes are exercised: option (b)
    // (invalidate-on-rewind, the default) and the dormant option (c) guard
    // (retain-graph-on-rewind), which must be equally KV-correct.
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let Some(model_dir) = qwen_cuda_smoke_model_dir() else {
        return Ok(());
    };
    let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
    let prompt = tokenizer.encode("The quick brown fox")?;

    let argmax = |row: &[f32]| -> TokenId {
        row.iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index as TokenId)
            .expect("logits row must not be empty")
    };
    let make = |graph: bool| -> anyhow::Result<NativeDecodeSession> {
        NativeDecodeSession::load_cuda_kernel_fixture(
            create_cuda_kernel_fixture,
            model_dir.join("model.onnx"),
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len: Some(128),
                metadata_max_len: None,
                graph_capture: Some(graph),
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
        )
    };

    // Oracle: greedy-continue the prompt to obtain a deterministic draft.
    let mut oracle = make(true)?;
    let mut logits = oracle.decode(&prompt, 0)?.pop().context("prefill logits")?;
    let mut cont = Vec::new();
    for _ in 0..6 {
        let token = argmax(&logits);
        cont.push(token);
        logits = oracle
            .decode(&[token], oracle.current_len())?
            .pop()
            .context("oracle decode logits")?;
    }
    drop(oracle);

    let past = prompt.len();
    let draft = &cont[..4];
    let j = 2usize; // pretend the driver accepted 2 of the 4 draft tokens
    let feed = cont[j]; // deterministic next token fed after the committed prefix

    for retain in [false, true] {
        let mut verify_sess = make(true)?;
        verify_sess.decode(&prompt, 0)?;
        if retain {
            verify_sess.set_retain_graph_on_rewind(true);
        }
        assert_eq!(verify_sess.current_len(), past);

        // Eager M=K verify pass returns one logits row per draft position.
        let rows = verify_sess.decode_verify(draft, past)?;
        assert_eq!(rows.len(), draft.len());
        assert_eq!(verify_sess.current_len(), past + draft.len());

        // Rewind to the committed length; mask/KV logical shapes must follow.
        verify_sess.rewind(past + j)?;
        assert_eq!(verify_sess.current_len(), past + j);
        let stats = verify_sess.cuda_kv_debug_stats().unwrap();
        assert_eq!(stats.logical_len, past + j);

        let after = verify_sess.decode(&[feed], past + j)?;

        // Fresh M=1 reference from the committed prefix prompt ++ draft[..j].
        let mut fresh = make(true)?;
        let mut committed = prompt.clone();
        committed.extend_from_slice(&draft[..j]);
        fresh.decode(&committed, 0)?;
        let fresh_after = fresh.decode(&[feed], committed.len())?;

        let after_bits = after
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let fresh_bits = fresh_after
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            after_bits, fresh_bits,
            "verify+rewind (retain_graph_on_rewind={retain}) corrupted device KV vs fresh M=1 decode"
        );
    }
    Ok(())
}

#[test]
fn native_logits_shapes_match_ort_semantics() {
    let cases = [
        (vec![3], 1),
        (vec![1, 3], 1),
        (vec![2, 3], 2),
        (vec![1, 1, 3], 1),
        (vec![1, 2, 3], 2),
        (vec![2, 2, 3], 2),
    ];
    for (shape, expected_rows) in cases {
        let values = (0..shape.iter().product::<usize>())
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let tensor = Tensor::from_f32(&shape, &values).expect("create logits");
        let logits = extract_logits(&tensor).expect("extract logits");
        assert_eq!(logits.len(), expected_rows, "shape {shape:?}");
        assert_eq!(logits[0].len(), 3, "shape {shape:?}");
    }

    let tensor = Tensor::from_f32(&[1, 1, 1, 3], &[0.0; 3]).expect("create logits");
    let error = extract_logits(&tensor).expect_err("rank-four logits must be rejected");
    assert!(
        error
            .to_string()
            .contains("unsupported logits tensor shape")
    );
}

#[test]
fn all_pasts_consumed_by_gqa_true_only_when_every_past_exclusively_feeds_gqa() {
    let past_k = "past_key_values.0.key".to_string();
    let present_k = "present.0.key".to_string();
    let past_v = "past_key_values.0.value".to_string();
    let present_v = "present.0.value".to_string();
    let gqa_graph = graph_with_gqa_consuming_past(&past_k, &present_k, &past_v, &present_v, false);
    let valid_pairs = HashMap::from([
        (present_k.clone(), past_k.clone()),
        (present_v.clone(), past_v.clone()),
    ]);
    assert!(all_pasts_consumed_by_gqa(&gqa_graph, &valid_pairs).is_ok());

    // Binding only one side (K without V) must be declined so GQA never sees
    // physical capacity on K and logical length on V.
    let key_only = HashMap::from([(present_k.clone(), past_k.clone())]);
    let one_sided_err = all_pasts_consumed_by_gqa(&gqa_graph, &key_only)
        .expect_err("one-sided K-only binding must decline in-place KV");
    assert!(one_sided_err.contains("only one side"), "{one_sided_err}");

    // A past that no GQA node consumes must not enable the in-place path.
    let missing_pairs = HashMap::from([(
        "present.1.value".to_string(),
        "past_key_values.1.value".to_string(),
    )]);
    assert!(all_pasts_consumed_by_gqa(&gqa_graph, &missing_pairs).is_err());

    // Empty pair sets are never eligible.
    assert!(all_pasts_consumed_by_gqa(&gqa_graph, &HashMap::new()).is_err());

    // An extra logical-shape consumer (e.g. `Shape` on `past_key`) must
    // decline in-place binding so K and V never disagree on logical vs
    // physical sequence extent.
    let extra_consumer_graph =
        graph_with_gqa_consuming_past(&past_k, &present_k, &past_v, &present_v, true);
    let err = all_pasts_consumed_by_gqa(&extra_consumer_graph, &valid_pairs)
        .expect_err("Shape consumer on past_key must decline in-place KV");
    assert!(err.contains("2 consumers"), "{err}");
}

#[test]
fn all_pasts_consumed_by_gqa_false_for_concat_producer() {
    // The `tiny_decoder` builds present KV with a plain `Concat`, which has
    // no append-aware in-place path, so the gate must decline it.
    let session = tiny_decoder(false);
    let pairs = HashMap::from([
        (
            "present.0.key".to_string(),
            "past_key_values.0.key".to_string(),
        ),
        (
            "present.0.value".to_string(),
            "past_key_values.0.value".to_string(),
        ),
    ]);
    assert!(all_pasts_consumed_by_gqa(session.graph(), &pairs).is_err());
}

#[test]
fn decode_cpu_kv_state_declines_non_gqa_model() {
    // End-to-end gate: on a Concat-based decoder the persistent CPU KV state
    // must refuse to bind (returns `Ok(None)`), keeping the safe copy path.
    let mut session = tiny_decoder(false);
    let mut present_to_past = HashMap::new();
    present_to_past.insert(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    );
    present_to_past.insert(
        "present.0.value".to_string(),
        "past_key_values.0.value".to_string(),
    );
    let scope = crate::ProcessorAllocationScope::standalone(0);
    let state = DecodeCpuKvState::new(&mut session, &present_to_past, 128, Some(&scope))
        .expect("an ineligible optional CPU profile must not consume descriptor quota");
    assert!(
        state.is_none(),
        "Concat producer must not take in-place path"
    );
}

#[test]
fn cpu_kv_binding_geometry_admits_half_precision_and_reports_decline_reasons() {
    use cpu::CpuKvBindingGeometry;
    use nxrt_session::IoMeta;

    let make_meta = |name: &str, dtype: DataType, shape: Vec<Dim>| IoMeta {
        name: name.to_string(),
        dtype,
        shape,
    };
    let rank4_static = vec![
        Dim::Static(1),
        Dim::Static(4),
        Dim::Symbolic(nxrt_ir::SymbolId(0)),
        Dim::Static(64),
    ];

    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        let past = make_meta("past.0.key", dtype, rank4_static.clone());
        let present = make_meta("present.0.key", dtype, rank4_static.clone());
        assert!(
            CpuKvBindingGeometry::resolve(&past, Some(&present), 128).is_ok(),
            "dtype {dtype:?} must be admitted for CPU in-place KV"
        );
    }

    // Mixed encodings must be declined with a clear reason.
    let f16_past = make_meta("past.0.key", DataType::Float16, rank4_static.clone());
    let bf16_present = make_meta("present.0.key", DataType::BFloat16, rank4_static.clone());
    let mixed_err = CpuKvBindingGeometry::resolve(&f16_past, Some(&bf16_present), 128)
        .err()
        .expect("mixed f16/bf16 must be declined");
    assert!(mixed_err.contains("does not match"), "{mixed_err}");

    // Unsupported dtype must explain why.
    let i8_past = make_meta("past.0.key", DataType::Int8, rank4_static.clone());
    let i8_present = make_meta("present.0.key", DataType::Int8, rank4_static.clone());
    let dtype_err = CpuKvBindingGeometry::resolve(&i8_past, Some(&i8_present), 128)
        .err()
        .expect("Int8 must be declined");
    assert!(dtype_err.contains("unsupported KV dtype"), "{dtype_err}");

    // Dynamic head dim must explain which axis failed.
    let dyn_head = make_meta(
        "past.0.key",
        DataType::Float16,
        vec![
            Dim::Static(1),
            Dim::Static(4),
            Dim::Symbolic(nxrt_ir::SymbolId(0)),
            Dim::Symbolic(nxrt_ir::SymbolId(1)),
        ],
    );
    let dyn_err = CpuKvBindingGeometry::resolve(&dyn_head, Some(&dyn_head), 128)
        .err()
        .expect("dynamic head_dim must be declined");
    assert!(dyn_err.contains("axis 3"), "{dyn_err}");
}

#[test]
fn cpu_step_input_cache_reuses_mask_and_single_step_buffers() -> anyhow::Result<()> {
    let mut decoder =
        NativeDecodeSession::from_session_with_io(tiny_decoder(false), &tiny_decoder_io())?;

    // First single-token step allocates [1, 1] token, [1, 1] mask.
    let step1 = decoder.prepare_cpu_step_inputs(&[7], 0, 1, &[], true)?;
    let tok_ptr_1 = step1
        .iter()
        .find(|(n, _)| n == "input_ids")
        .unwrap()
        .1
        .device_ptr();
    assert_eq!(
        step1
            .iter()
            .find(|(n, _)| n == "input_ids")
            .unwrap()
            .1
            .to_vec_i64(),
        vec![7]
    );
    decoder.reclaim_cpu_step_inputs(step1);

    // Grow mask to length 4 -> allocates capacity 4; length 3 and 4 share it.
    let step2 = decoder.prepare_cpu_step_inputs(&[11], 3, 4, &[], true)?;
    let tok_ptr_2 = step2
        .iter()
        .find(|(n, _)| n == "input_ids")
        .unwrap()
        .1
        .device_ptr();
    assert_eq!(
        tok_ptr_2, tok_ptr_1,
        "single-token input_ids buffer must be reused in place"
    );
    assert_eq!(
        step2
            .iter()
            .find(|(n, _)| n == "input_ids")
            .unwrap()
            .1
            .to_vec_i64(),
        vec![11]
    );
    let mask_ptr_cap4 = step2
        .iter()
        .find(|(n, _)| n == "attention_mask")
        .unwrap()
        .1
        .device_ptr();
    assert_eq!(
        step2
            .iter()
            .find(|(n, _)| n == "attention_mask")
            .unwrap()
            .1
            .to_vec_i64(),
        vec![1, 1, 1, 1]
    );
    decoder.reclaim_cpu_step_inputs(step2);

    // Length 3 <= capacity 4: reuses the exact same attention_mask backing pointer!
    let step3 = decoder.prepare_cpu_step_inputs(&[13], 2, 3, &[], true)?;
    let mask3 = &step3.iter().find(|(n, _)| n == "attention_mask").unwrap().1;
    assert_eq!(mask3.device_ptr(), mask_ptr_cap4);
    assert_eq!(mask3.shape, vec![1, 3]);
    assert_eq!(mask3.to_vec_i64(), vec![1, 1, 1]);
    decoder.reclaim_cpu_step_inputs(step3);

    // Length 5 > capacity 4: doubles capacity to 8, so lengths 5..=8 share one backing.
    let step4 = decoder.prepare_cpu_step_inputs(&[17], 4, 5, &[], true)?;
    let mask_ptr_cap8 = step4
        .iter()
        .find(|(n, _)| n == "attention_mask")
        .unwrap()
        .1
        .device_ptr();
    decoder.reclaim_cpu_step_inputs(step4);

    let step5 = decoder.prepare_cpu_step_inputs(&[19], 7, 8, &[], true)?;
    let mask5 = &step5.iter().find(|(n, _)| n == "attention_mask").unwrap().1;
    assert_eq!(mask5.device_ptr(), mask_ptr_cap8);
    assert_eq!(mask5.to_vec_i64(), vec![1; 8]);
    decoder.reclaim_cpu_step_inputs(step5);

    // Reset releases cached buffers cleanly.
    decoder.reset()?;
    Ok(())
}
