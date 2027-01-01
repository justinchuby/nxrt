use super::*;

#[test]
fn cpu_hybrid_exact_checkpoint_resumes_pending_token_without_replay() -> anyhow::Result<()> {
    use super::super::sequence_state::{MaterializedPosition, SequenceState};
    use nxrt_memory_api::Tier;

    let mut decoder = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    let mut serial = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())?;
    let scope = decoder.fixture_state_scope(6)?;
    decoder.bind_semantic_payload_scope(scope.clone())?;
    let memory = scope.memory_governor();
    let base = [1, 2];
    decoder.decode_argmax(&base, 0)?;
    serial.decode_argmax(&base, 0)?;
    let tokens = crate::generation_payload::TokenIds::copy_from(
        crate::ProcessorAllocationScope::standalone(64),
        &[1, 2, 4],
        crate::ProcessorAllocationRole::History,
    )?;
    let available_before_capture = memory.available(Tier::Host);
    let checkpoint = SequenceState::capture(&mut decoder, tokens)?;
    assert_eq!(memory.available(Tier::Host), available_before_capture);
    let anchor = MaterializedPosition(2);
    assert!(
        checkpoint
            .restore_for_continuation(&mut serial, anchor, &[1, 2, 4])
            .unwrap_err()
            .to_string()
            .contains("different decoder")
    );
    let expected = serial.decode(&[4], 2)?;
    for divergent_token in [6, 8] {
        let len = decoder.current_len();
        decoder.decode(&[divergent_token], len)?;
        let before = decoder.current_len();
        let before_state = recurrent_state_bytes(&decoder);
        assert!(
            checkpoint
                .restore_for_continuation(&mut decoder, MaterializedPosition(1), &[1, 2, 4])
                .is_err()
        );
        assert!(
            checkpoint
                .restore_for_continuation(&mut decoder, anchor, &[1, 2, 5])
                .is_err()
        );
        assert_eq!(decoder.current_len(), before);
        {
            let _fault = fail_host_fixed_restore_at(1);
            assert!(
                checkpoint
                    .restore_for_continuation(&mut decoder, anchor, &[1, 2, 4])
                    .unwrap_err()
                    .to_string()
                    .contains("conditioning")
            );
            assert_eq!(decoder.current_len(), before);
            assert_eq!(recurrent_state_bytes(&decoder), before_state);
        }
        let suffix = checkpoint.restore_for_continuation(&mut decoder, anchor, &[1, 2, 4])?;
        assert_eq!(suffix, &[4]);
        assert_eq!(decoder.decode(suffix, anchor.0)?[0], expected[0]);
        assert_eq!(
            recurrent_state_bytes(&decoder),
            recurrent_state_bytes(&serial)
        );
        for (name, tensor) in &decoder.past {
            assert_eq!(tensor.as_bytes(), serial.past[name].as_bytes(), "{name}");
        }
    }
    let available_while_retained = memory.available(Tier::Host);
    drop(checkpoint);
    assert!(memory.available(Tier::Host) > available_while_retained);
    Ok(())
}

#[test]
fn native_verify_logits_require_restored_recurrent_state() {
    // Regression oracle for the speculative driver's snapshot→verify→restore
    // contract on a hybrid recurrent target, at the emitted-logits level.
    //
    // The driver snapshots the pre-draft recurrent/conv state, runs the eager
    // verify window from the CURRENT committed state, and — on the accept path —
    // restores that snapshot before re-advancing by the accepted tokens. This
    // test proves the restore is load-bearing for the verify *logits*: an eager
    // verify run from the correctly-committed state is bit-identical to an m=1
    // greedy step, while the SAME verify run from a stale (non-restored)
    // recurrent state diverges. (An earlier diagnosis mistook the stale-state
    // artifact of a verify probe that skipped this restore for a non-existent
    // "main-exec recurrent continuity" bug; this fixes the probe's oracle and
    // pins the true contract.)
    let base_tokens = [5u32, 7, 9];
    for k in [1usize, 3] {
        let drafts: Vec<u32> = (0..k).map(|i| 2 * (i as u32 + 1)).collect();

        // Reference: the m=1 greedy logit row at `base_len` from the committed
        // state S_base (the row a plain greedy step would emit).
        let mut reference = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())
            .expect("reference hybrid decoder loads");
        reference
            .decode_argmax(&base_tokens, 0)
            .expect("reference prefill");
        let base_len = reference.current_len();
        let m1 = reference
            .decode(&[drafts[0]], base_len)
            .expect("reference m=1 greedy step");
        let m1_row0 = m1[0][0];

        let mut spec = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())
            .expect("spec hybrid decoder loads");
        spec.decode_argmax(&base_tokens, 0).expect("spec prefill");
        assert_eq!(spec.current_len(), base_len);
        let snapshot = spec
            .snapshot_recurrent_state()
            .expect("snapshot pre-draft recurrent state");

        // (1) Verify from the CURRENT committed state (== S_base) matches greedy.
        let good = spec
            .decode_verify(&drafts, base_len)
            .expect("verify from committed state");
        assert_eq!(
            good[0][0].to_bits(),
            m1_row0.to_bits(),
            "verify row 0 from the committed recurrent state must bit-match the m=1 greedy \
             logit (k={k})"
        );

        // (2) A bare partial rewind must refuse without changing any live
        // state: replacement recurrent tensors cannot be prefix-sliced.
        let all_state = |decoder: &NativeDecodeSession| {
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
        let verified_len = spec.current_len();
        assert_eq!(verified_len, base_len + k);
        let verified_state = all_state(&spec);
        let error = spec
            .rewind(base_len)
            .expect_err("bare rewind cannot reconstruct recurrent replacement state");
        assert!(
            error.to_string().contains("exact state snapshot"),
            "{error:#}"
        );
        assert_eq!(spec.current_len(), verified_len);
        assert_eq!(all_state(&spec), verified_state);

        // (3) Deliberately construct a stale-state NEGATIVE FIXTURE in another
        // real decoder: retain base KV/length, but install the actual post-verify
        // recurrent snapshot. This does not bypass the public rewind guard or
        // claim that such a mixed state is a valid speculative commit.
        let post_verify = spec
            .snapshot_recurrent_state()
            .expect("snapshot actual post-verify recurrent state");
        let mut stale = NativeDecodeSession::from_session(state_coupled_hybrid_decoder())
            .expect("stale-control hybrid decoder loads");
        stale
            .decode_argmax(&base_tokens, 0)
            .expect("stale-control base prefill");
        stale
            .restore_recurrent_state(&post_verify)
            .expect("install post-verify recurrent state into negative fixture");
        assert_eq!(stale.current_len(), base_len);
        assert_eq!(recurrent_state_bytes(&stale), recurrent_state_bytes(&spec));
        let stale_logits = stale
            .decode_verify(&drafts, base_len)
            .expect("verify intentionally stale recurrent fixture");
        assert_ne!(
            stale_logits[0][0].to_bits(),
            m1_row0.to_bits(),
            "verify row 0 from a STALE recurrent state must diverge from greedy — the restore \
             is load-bearing (k={k})"
        );

        // (4) Restore through the real driver's exact snapshot/accepted-prefix
        // commit path. Accepting no drafts reinstates S_base and its KV cursor.
        spec.commit_recurrent_state_to_accepted(&snapshot, base_len, &[])
            .expect("restore exact committed boundary with zero accepted drafts");
        assert_eq!(spec.current_len(), base_len);
        let restored = spec
            .decode_verify(&drafts, base_len)
            .expect("verify from restored recurrent state");
        assert_eq!(
            restored[0][0].to_bits(),
            m1_row0.to_bits(),
            "verify row 0 after restoring the committed recurrent state must bit-match the m=1 \
             greedy logit (k={k})"
        );
    }
}

#[test]
fn native_decoder_auto_derives_hybrid_state_io() {
    // A hybrid decoder with NO declared `io:` must load via the graph-derived
    // fallback: token/mask/position/logits bound by conventional name, dense KV
    // for layer 1, and the layer-0 recurrent ports classified as loop-carried
    // state pairs. This is the exact gap that blocked qwen3.x hybrids (#384).
    NativeDecodeSession::from_session(tiny_hybrid_decoder())
        .expect("hybrid decoder auto-derives its decoder-state io from the graph");
}

#[test]
fn fixed_prefix_transfer_preserves_ownership_and_refuses_incompatible_state() -> anyhow::Result<()>
{
    let (mut source, mut target) = fixed_test_pair(4)?;
    source.fixed_prefix_identity = None;
    target.fixed_prefix_identity = None;
    source.decode(&[3, 5], 0)?;
    let original = source.past.version().unwrap();
    let seed = target.past.version().unwrap();
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    source.fixed_prefix_identity = Some([1; 32]);
    target.fixed_prefix_identity = Some([2; 32]);
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    target.fixed_prefix_identity = source.fixed_prefix_identity;
    let mut smaller = fixed_test_decoder(2)?;
    smaller.fixed_prefix_identity = source.fixed_prefix_identity;
    assert!(source.transfer_fixed_prefix_to(&mut smaller).is_err());
    let retained = source.past.clone();
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    drop(retained);
    assert!(original.matches(&source.past) && seed.matches(&target.past));
    drop((original, seed));
    let ptr = |session: &NativeDecodeSession| Arc::as_ptr(&session.past["history"]);
    let before = (ptr(&source), ptr(&target));
    source.transfer_fixed_prefix_to(&mut target)?;
    assert_eq!((source.current_len(), target.current_len()), (0, 2));
    assert_eq!((ptr(&target), ptr(&source)), before);
    assert_eq!(target.decode(&[7], 2)?[0][0], 15.);
    assert_eq!(source.decode(&[4], 0)?[0][0], 4.);
    assert!(source.transfer_fixed_prefix_to(&mut target).is_err());
    Ok(())
}

#[test]
fn fixed_attention_context_refusal_preserves_committed_history() -> anyhow::Result<()> {
    let mut small = fixed_test_decoder(2)?;
    let mut large = fixed_test_decoder(4)?;
    assert_eq!(
        small.decode(&[3], 0)?[0][0].to_bits(),
        large.decode(&[3], 0)?[0][0].to_bits()
    );
    let before = recurrent_state_bytes(&small);
    assert!(!before.is_empty());
    for error in [
        small
            .decode(&[5, 7], 1)
            .expect_err("logits must refuse before chunking"),
        small
            .decode_argmax(&[5, 7], 1)
            .expect_err("argmax must refuse before chunking"),
    ] {
        let message = error.to_string();
        assert!(
            message.contains("append 2 positions to 1 committed positions"),
            "{message}"
        );
        assert!(
            message.contains("prepared context limit is 2")
                && message.contains("replay the history"),
            "{message}"
        );
    }
    assert_eq!(small.current_len(), 1);
    assert_eq!(recurrent_state_bytes(&small), before);
    let last_small = small.decode(&[5], 1)?[0][0].to_bits();
    assert_eq!(last_small, large.decode(&[5], 1)?[0][0].to_bits());
    assert_eq!(last_small, 8.0_f32.to_bits());
    assert_eq!(large.decode(&[7], 2)?[0][0].to_bits(), 15.0_f32.to_bits());
    assert!(small.decode(&[7], 2).is_err());
    assert_eq!(small.current_len(), 2);

    let full = recurrent_state_bytes(&small);
    assert_eq!(
        small.embedding_hidden_sequence(&[3, 5], Some("scores"))?.1,
        [8.0]
    );
    let batch = small.run_fused_batch_forward(&[3, 5, 7], 1)?;
    assert_eq!(
        batch.iter().map(|row| row[0]).collect::<Vec<_>>(),
        [3.0, 5.0, 7.0]
    );
    for (error, range) in [
        (
            small
                .embedding_hidden_sequence(&[3, 5, 7], Some("scores"))
                .expect_err("embedding must refuse the first oversized sequence"),
            "append 3 positions to 0 committed positions",
        ),
        (
            small
                .run_fused_batch_forward(&[7], 2)
                .expect_err("fused batch must refuse a write past the last slot"),
            "append 1 positions to 2 committed positions",
        ),
    ] {
        let message = error.to_string();
        assert!(
            message.contains(range)
                && message.contains("prepared context limit is 2")
                && message.contains("replay the history"),
            "{error:#}"
        );
    }
    assert_eq!(small.current_len(), 2);
    assert_eq!(recurrent_state_bytes(&small), full);
    Ok(())
}
