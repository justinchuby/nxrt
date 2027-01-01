use super::*;

#[test]
fn gguf_mtp_target_requires_prefix_equivalence_in_addition_to_hidden_rows() -> anyhow::Result<()> {
    let io = DecoderAbi {
        hidden_output: Some(super::super::verify_traces::MTP_HIDDEN_OUTPUT.into()),
        ..tiny_decoder_io()
    };
    let mut decoder =
        NativeDecodeSession::from_session_with_io(tiny_decoder_with_exports(false, true), &io)?;
    assert!(decoder.has_mtp_hidden_output());
    assert!(!decoder.gguf_mtp_target_is_admitted()?);
    decoder.declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
    assert!(!decoder.has_verify_trajectories());
    assert!(decoder.gguf_mtp_target_is_admitted()?);
    Ok(())
}

#[test]
fn dflash_accepted_prefix_rewind_keeps_packed_and_half_append_rows() -> anyhow::Result<()> {
    use nxrt_mobius::builder::{GraphBuilder, Input, Limits};

    let open = || -> anyhow::Result<NativeDecodeSession> {
        let mut graph = GraphBuilder::new(Limits {
            max_nodes: 128,
            max_inline_bytes: 4096,
        });
        let seq = graph.symbol("tokens")?;
        let past = graph.symbol("past_tokens")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), seq])?;
        let mut op = graph.ops();
        let x = op.cast(&ids, DataType::Float32)?;
        let logits = op.onnx("Unsqueeze", &[(&x).into(), Input::Ints(&[2])], &[])?;
        let row = op.onnx("Unsqueeze", &[(&x).into(), Input::Ints(&[1, 3])], &[])?;
        graph.output("logits", &logits)?;
        graph.output("hidden_tap_features", &logits)?;
        for (layer, dtype, width) in [(0, DataType::Uint8, 20), (1, DataType::Float16, 32)] {
            let mut op = graph.ops();
            let rows = op.onnx(
                "Tile",
                &[(&row).into(), Input::Ints(&[1, 2, 1, width])],
                &[],
            )?;
            let rows = op.cast(&rows, dtype)?;
            for role in ["key", "value"] {
                let old = graph.input(
                    &format!("past_key_values.{layer}.{role}"),
                    dtype,
                    vec![1.into(), 2.into(), past, (width as usize).into()],
                )?;
                let present = graph.ops().onnx(
                    "Concat",
                    &[(&old).into(), (&rows).into()],
                    &[("axis", Attribute::Int(2))],
                )?;
                graph.output(&format!("present.{layer}.{role}"), &present)?;
            }
        }
        let mut io = tiny_decoder_io();
        io.attention_mask_input = None;
        io.position_ids_input = None;
        io.kv_inputs.as_mut().unwrap().extend([
            "past_key_values.1.key".into(),
            "past_key_values.1.value".into(),
        ]);
        io.kv_outputs
            .as_mut()
            .unwrap()
            .extend(["present.1.key".into(), "present.1.value".into()]);
        let mut session = NativeDecodeSession::from_session_with_io(
            InferenceSession::from_graph(graph.finish()?)?,
            &io,
        )?;
        assert!(!session.supports_dflash2_target());
        session.declare_target_verification(nxrt_metadata::TargetVerification::PrefixEquivalent)?;
        assert!(session.supports_dflash2_target());
        let scope = session.fixture_state_scope(8)?;
        session.bind_semantic_payload_scope(scope)?;
        Ok(session)
    };

    let mut verified = open()?;
    let mut sequential = open()?;
    verified.decode(&[7], 0)?;
    verified.decode(&[8, 9, 201], 1)?;
    verified.rewind(3)?;
    for (past, token) in [7, 8, 9].into_iter().enumerate() {
        sequential.decode(&[token], past)?;
    }
    let expected = sequential.snapshot_past()?.host_contents();
    assert_eq!(expected.len(), 4);
    assert_eq!(verified.snapshot_past()?.host_contents(), expected);
    verified.decode(&[12], 3)?;
    sequential.decode(&[12], 3)?;
    assert_eq!(
        verified.snapshot_past()?.host_contents(),
        sequential.snapshot_past()?.host_contents()
    );
    Ok(())
}

#[test]
fn in_place_cpu_kv_publishes_committed_tap_rows() -> anyhow::Result<()> {
    use nxrt_mobius::builder::{GraphBuilder, Input, Limits, Operator};

    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 4096,
    });
    let seq = graph.symbol("tokens")?;
    let total = graph.symbol("total_tokens")?;
    let past = graph.symbol("past_tokens")?;
    let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), seq])?;
    let mask = graph.input("attention_mask", DataType::Int64, vec![1.into(), total])?;
    let mut op = graph.ops();
    let x = op.cast(&ids, DataType::Float32)?;
    let logits = op.onnx("Unsqueeze", &[(&x).into(), Input::Ints(&[2])], &[])?;
    let query = op.onnx("Tile", &[(&logits).into(), Input::Ints(&[1, 1, 4])], &[])?;
    let mask_sum = op.onnx(
        "ReduceSum",
        &[(&mask).into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(0))],
    )?;
    let last = op.onnx("Sub", &[(&mask_sum).into(), Input::I64(1)], &[])?;
    let seqlens_k = op.cast(&last, DataType::Int32)?;
    let total_len = op.cast(&mask_sum, DataType::Int32)?;
    let past_key = graph.input(
        "past_key_values.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past, 4usize.into()],
    )?;
    let past_value = graph.input(
        "past_key_values.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past, 4usize.into()],
    )?;
    let outputs = graph.ops().op_multi(
        Operator {
            domain: "com.microsoft",
            name: "GroupQueryAttention",
            version: 1,
            outputs: 3,
        },
        &[
            (&query).into(),
            (&query).into(),
            (&query).into(),
            (&past_key).into(),
            (&past_value).into(),
            (&seqlens_k).into(),
            (&total_len).into(),
        ],
        &[
            ("num_heads", Attribute::Int(1)),
            ("kv_num_heads", Attribute::Int(1)),
        ],
    )?;
    graph.output("logits", &logits)?;
    graph.output("hidden_tap_features", &logits)?;
    graph.output("present.0.key", &outputs[1])?;
    graph.output("present.0.value", &outputs[2])?;
    let mut io = tiny_decoder_io();
    io.position_ids_input = None;
    let mut session = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(graph.finish()?)?,
        &io,
    )?;
    let scope = session.fixture_state_scope(4)?;
    session.bind_semantic_payload_scope(scope)?;
    session.cpu_kv = super::super::cpu::DecodeCpuKvState::new(
        &mut session.session,
        &session.present_to_past,
        8,
        session.semantic_payload_scope.as_ref(),
    )?;
    assert!(
        session.cpu_kv.is_some(),
        "fixture must exercise in-place KV"
    );
    session.decode(&[7, 8, 9], 0)?;
    assert_eq!(
        session.last_tap_features(),
        Some((3, [7.0f32, 8.0, 9.0].as_slice()))
    );
    session.decode(&[10], 3)?;
    assert_eq!(session.last_tap_features(), Some((1, [10.0f32].as_slice())));
    Ok(())
}

#[test]
fn native_recurrent_commit_matches_accepted_prefix_replay() {
    // The correctness oracle for speculative recurrent-state commit (vLLM's
    // no-rollback rule): after snapshotting the pre-draft recurrent/conv state,
    // running k drafts, and committing to `j` accepted tokens, the recurrent
    // state must be byte-identical to feeding ONLY those j accepted tokens from
    // the snapshot. Attention KV keeps its ordinary prefix-slice rewind. No real
    // MTP artifact is needed — the synthetic decoder makes the recurrent update a
    // deterministic function of the tokens processed.
    let base_tokens = [5u32, 7, 9];
    let draft_tokens = [2u32, 4, 6]; // k = 3 speculative drafts
    let k = draft_tokens.len();

    for &j in &[0usize, 1, k] {
        // Oracle: from the same base, advance by exactly the j accepted tokens.
        let mut oracle = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("oracle hybrid decoder loads");
        oracle
            .decode_argmax(&base_tokens, 0)
            .expect("oracle prefill");
        let base_len = oracle.current_len();
        if j > 0 {
            oracle
                .decode_argmax(&draft_tokens[..j], base_len)
                .expect("oracle accepted-prefix advance");
        }
        let oracle_state = recurrent_state_bytes(&oracle);

        // Speculative path: snapshot, run all k drafts through verify, commit(j).
        let mut spec = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("spec hybrid decoder loads");
        spec.decode_argmax(&base_tokens, 0).expect("spec prefill");
        assert_eq!(spec.current_len(), base_len, "same base length");
        let snapshot = spec
            .snapshot_recurrent_state()
            .expect("snapshot pre-draft recurrent state");
        assert_eq!(snapshot.committed_len(), base_len);
        spec.decode_argmax(&draft_tokens, base_len)
            .expect("spec verify window advances all k drafts");
        // Sanity: after k drafts the state is NOT the accepted-prefix state for
        // j < k, so the commit has real work to do.
        if j < k {
            assert_ne!(
                recurrent_state_bytes(&spec),
                oracle_state,
                "verify window state must differ from the j-accepted state (j={j})"
            );
        }
        spec.commit_recurrent_state_to_accepted(&snapshot, base_len, &draft_tokens[..j])
            .expect("commit recurrent state to accepted prefix");

        assert_eq!(
            spec.current_len(),
            base_len + j,
            "committed logical length equals base + accepted (j={j})"
        );
        assert_eq!(
            recurrent_state_bytes(&spec),
            oracle_state,
            "committed recurrent state must be byte-identical to a j-token replay (j={j})"
        );
    }
}

#[test]
fn native_recurrent_snapshot_requires_recurrent_state() {
    // The primitive is inert on a pure-dense decoder: no recurrent state means
    // no snapshot, so greedy/dense speculative paths never engage it.
    let mut dense = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(true),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("dense decoder loads");
    assert!(!dense.has_recurrent_state());
    assert!(
        dense.snapshot_recurrent_state().is_err(),
        "a pure-dense decoder must refuse a recurrent-state snapshot"
    );
}

#[test]
fn native_verify_then_recurrent_commit_matches_accepted_prefix_replay() {
    // The exact sequence the native speculative driver now performs on a hybrid
    // recurrent target: snapshot the pre-draft recurrent/conv state, run the
    // K-token verify window through `decode_verify` (the driver's real call,
    // which destructively advances the rolling state by K), then commit to the
    // `j` accepted tokens. The committed recurrent state must be byte-identical
    // to a fresh session that decoded only base ++ draft[..j]. Crucially, the
    // pre-#1598 behaviour (a plain `rewind` to base+j after the verify window)
    // would leave recurrent state stranded at the K-token value. The current
    // guard rejects that unsafe request without changing live state; the exact
    // snapshot/accepted-prefix replay path must still match the oracle below.
    let base_tokens = [5u32, 7, 9];
    let draft_tokens = [2u32, 4, 6]; // k = 3 speculative drafts
    let k = draft_tokens.len();

    for &j in &[0usize, 1, k] {
        // Oracle: a fresh session advanced by exactly the j accepted tokens.
        let mut oracle = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("oracle hybrid decoder loads");
        oracle
            .decode_argmax(&base_tokens, 0)
            .expect("oracle prefill");
        let base_len = oracle.current_len();
        if j > 0 {
            oracle
                .decode_argmax(&draft_tokens[..j], base_len)
                .expect("oracle accepted-prefix advance");
        }
        let oracle_state = recurrent_state_bytes(&oracle);

        // Driver path: prefill base, snapshot, verify K via `decode_verify`,
        // then commit to the accepted prefix.
        let mut spec = NativeDecodeSession::from_session(mutating_hybrid_decoder())
            .expect("spec hybrid decoder loads");
        spec.decode_argmax(&base_tokens, 0).expect("spec prefill");
        assert_eq!(spec.current_len(), base_len, "same base length");
        let snapshot = spec
            .snapshot_recurrent_state()
            .expect("snapshot pre-draft recurrent state");
        spec.decode_verify(&draft_tokens, base_len)
            .expect("verify window advances all k drafts eagerly");
        assert_eq!(
            spec.current_len(),
            base_len + k,
            "verify advances current_len to base + k"
        );

        // Negative control: fixed-shape destructive state is still whole
        // replacement, not prefix-sliceable history. Bare partial rewind must
        // refuse rather than pretend its current K-token state is a j-token one.
        if j < k {
            let mut stale = NativeDecodeSession::from_session(mutating_hybrid_decoder())
                .expect("stale hybrid decoder loads");
            stale.decode_argmax(&base_tokens, 0).expect("stale prefill");
            stale
                .decode_verify(&draft_tokens, base_len)
                .expect("stale verify");
            let all_state_bytes = |decoder: &NativeDecodeSession| {
                let mut tensors = decoder
                    .past
                    .iter()
                    .map(|(name, tensor)| {
                        (
                            name.clone(),
                            tensor.dtype,
                            tensor.shape.clone(),
                            tensor.as_bytes().to_vec(),
                        )
                    })
                    .collect::<Vec<_>>();
                tensors.sort_by(|a, b| a.0.cmp(&b.0));
                tensors
            };
            let before = all_state_bytes(&stale);
            let before_len = stale.current_len();
            let error = stale
                .rewind(base_len + j)
                .expect_err("unsafe bare partial rewind must refuse");
            assert!(
                error.to_string().contains("exact state snapshot"),
                "{error:#}"
            );
            assert_eq!(
                stale.current_len(),
                before_len,
                "refusal preserves full verified logical length"
            );
            assert_eq!(
                all_state_bytes(&stale),
                before,
                "refusal preserves every live KV and replacement tensor byte/shape/dtype"
            );
            assert_ne!(
                recurrent_state_bytes(&stale),
                oracle_state,
                "post-verify state cannot be relabeled as accepted-prefix state (j={j}); exact commit remains load-bearing"
            );
        }

        spec.commit_recurrent_state_to_accepted(&snapshot, base_len, &draft_tokens[..j])
            .expect("commit recurrent state to accepted prefix");
        assert_eq!(
            spec.current_len(),
            base_len + j,
            "committed logical length equals base + accepted (j={j})"
        );
        assert_eq!(
            recurrent_state_bytes(&spec),
            oracle_state,
            "verify+commit recurrent state must byte-match a base++accepted replay (j={j})"
        );
    }
}
