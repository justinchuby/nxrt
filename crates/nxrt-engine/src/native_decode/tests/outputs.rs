use super::*;

#[test]
fn native_target_step_binds_declared_inputs_embeds_instead_of_tokens() {
    let io = target_io(SequenceInputKind::InputsEmbeds);
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_embedding_target(false),
        None,
        Some(&io),
    )
    .expect("load embedding target");
    assert!(session.step_inputs.iter().any(|binding| {
        binding.name == "embedded_sequence" && binding.source == NativeStepInputSource::InputsEmbeds
    }));
    assert!(
        !session
            .step_inputs
            .iter()
            .any(|binding| binding.source == NativeStepInputSource::TokenIds)
    );

    let embeddings = Tensor::from_f32(&[1, 2, 1], &[1.25, 2.5]).expect("embedding tensor");
    let logits = session
        .decode_with_step_inputs(&[101, 102], 0, &[("embedded_sequence".into(), embeddings)])
        .expect("embedding target step");
    assert_eq!(
        logits,
        LogitsBatch::from_host_rows(vec![vec![1.25], vec![2.5]])
    );
}

#[test]
fn native_target_step_resolves_routed_component_output_by_declared_port() {
    let mut producer = tiny_step_producer();
    let producer_input = Tensor::from_f32(&[1, 2, 1], &[10.0, 20.0]).expect("producer input");
    let mut producer_outputs = producer
        .run(&[("producer_input", &producer_input)])
        .expect("producer step");
    let routed = producer_outputs.remove(0);

    let io = target_io(SequenceInputKind::InputsEmbeds);
    let mut target = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_embedding_target(true),
        None,
        Some(&io),
    )
    .expect("load routed target");
    assert!(target.step_inputs.iter().any(|binding| {
        binding.name == "routed_features" && binding.source == NativeStepInputSource::Routed
    }));
    let embeddings = Tensor::from_f32(&[1, 2, 1], &[1.0, 2.0]).expect("embedding tensor");
    let logits = target
        .decode_with_step_inputs(
            &[7, 8],
            0,
            &[
                ("embedded_sequence".into(), embeddings),
                ("routed_features".into(), routed),
            ],
        )
        .expect("routed target step");
    assert_eq!(
        logits,
        LogitsBatch::from_host_rows(vec![vec![11.0], vec![22.0]])
    );
}

#[test]
fn native_decode_verify_then_rewind_matches_fresh_decode() {
    // WP1 exit criterion (CPU logic coverage): verify K tokens, rewind to the
    // committed length, and prove a subsequent decode is bit-identical to a
    // fresh decode from the same committed prefix (no KV corruption). The
    // device-KV bit-identity variant is `native_cuda_verify_rewind_no_kv_corruption`.
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    let prompt = [1, 2, 3];
    session.decode(&prompt, 0).expect("prefill");
    let past = session.current_len();
    assert_eq!(past, prompt.len());

    // Verify a K-token draft via the verify primitive: returns [K, vocab].
    let draft = [4, 5, 6];
    let rows = session.decode_verify(&draft, past).expect("verify");
    assert_eq!(rows.len(), draft.len());
    assert_eq!(rows[0].len(), 1);
    assert_eq!(session.current_len(), past + draft.len());

    // Accept j of the draft, rewind device/host KV to the committed length.
    let j = 1;
    session.rewind(past + j).expect("rewind");
    assert_eq!(session.current_len(), past + j);

    // Subsequent decode from the committed prefix.
    let feed = 9;
    let after = session
        .decode(&[feed], past + j)
        .expect("decode after rewind");

    // Fresh session decoded over the committed prefix prompt ++ draft[..j].
    let mut fresh = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("fresh decoder");
    let mut committed = prompt.to_vec();
    committed.extend_from_slice(&draft[..j]);
    fresh.decode(&committed, 0).expect("fresh prefill");
    let fresh_after = fresh
        .decode(&[feed], committed.len())
        .expect("fresh decode");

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
        "verify+rewind diverged from fresh decode"
    );
}

#[test]
fn native_decode_verify_chunked_preserves_all_draft_rows() {
    let prompt = [1, 2, 3];
    let draft = [4, 5, 6, 7, 8];

    let mut unchunked = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load unchunked decoder");
    unchunked.decode(&prompt, 0).expect("prefill");
    let expected = unchunked
        .decode_verify(&draft, prompt.len())
        .expect("unchunked verify");

    let mut chunked = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load chunked decoder");
    chunked.set_prefill_chunk_size(Some(2));
    chunked.decode(&prompt, 0).expect("chunked prefill");
    let actual = chunked
        .decode_verify(&draft, prompt.len())
        .expect("chunked verify");

    assert_eq!(actual.len(), draft.len());
    assert_eq!(chunked.current_len(), prompt.len() + draft.len());
    for (i, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want_bits, "chunked verify row {i} mismatch");
    }
}

#[test]
fn native_decode_verify_requires_matching_past_and_nonempty_draft() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    session.decode(&[1, 2], 0).expect("prefill");
    assert!(
        session
            .decode_verify(&[], 2)
            .expect_err("empty draft must fail")
            .to_string()
            .contains("at least one draft token")
    );
    assert!(
        session
            .decode_verify(&[3], 5)
            .expect_err("past mismatch must fail")
            .to_string()
            .contains("past length mismatch")
    );
}

#[test]
fn native_decode_option_c_scaffolding_is_dormant_by_default() {
    // The padded M=maxK capture + retain-graph-on-rewind switches (option (c))
    // must stay dormant. On a CPU session (no CUDA state) the controls are
    // inert no-ops and the capacity stays `None`.
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    assert_eq!(session.padded_query_capacity(), None);
    session.set_retain_graph_on_rewind(true);
    session.configure_padded_verify_capture(8);
    assert_eq!(session.padded_query_capacity(), None);
}

#[test]
fn persistent_auxiliary_output_shape_is_fixed_and_rejects_strings() {
    let shape = DecodeCudaState::persistent_output_shape(
        "auxiliary_state",
        DataType::Float16,
        &[Dim::Symbolic(SymbolId(0)), Dim::Static(1536)],
        1,
    )
    .expect("numeric auxiliary output must be bindable");
    assert_eq!(shape, [1, 1536]);

    let error = DecodeCudaState::persistent_output_shape(
        "auxiliary_text",
        DataType::String,
        &[Dim::Static(1)],
        1,
    )
    .expect_err("variable-width auxiliary output must fail explicitly");
    let message = error.to_string();
    assert!(message.contains("auxiliary_text"));
    assert!(message.contains("fixed-size device tensor storage"));
    assert!(message.contains("export this output as a numeric tensor"));
}

#[test]
fn cuda_persistent_state_shapes_preserve_growing_kv_and_fixed_recurrent_geometry() {
    let batch = SymbolId(0);
    let past = SymbolId(1);
    let (kv_physical, kv_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.key",
        DataType::Float16,
        &[
            Dim::Symbolic(batch),
            Dim::Static(4),
            Dim::Symbolic(past),
            Dim::Static(256),
        ],
        1,
        512,
        false,
    )
    .expect("rank-4 growing KV");
    assert_eq!(kv_physical, [1, 4, 512, 256]);
    assert_eq!(kv_logical, [1, 4, 0, 256]);

    let (conv_physical, conv_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.conv_state",
        DataType::Float16,
        &[Dim::Symbolic(batch), Dim::Static(10_240), Dim::Static(3)],
        1,
        512,
        true,
    )
    .expect("rank-3 fixed convolution state");
    assert_eq!(conv_physical, [1, 10_240, 3]);
    assert_eq!(conv_logical, conv_physical);

    let (recurrent_physical, recurrent_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.recurrent_state",
        DataType::Float16,
        &[
            Dim::Symbolic(batch),
            Dim::Static(48),
            Dim::Static(128),
            Dim::Static(128),
        ],
        1,
        512,
        true,
    )
    .expect("rank-4 fixed recurrent state");
    assert_eq!(recurrent_physical, [1, 48, 128, 128]);
    assert_eq!(recurrent_logical, recurrent_physical);
}

#[test]
fn cuda_persistent_state_shapes_thread_batch_axis_0() {
    // Stage 2b-impl-1 (#750): the batch extent is threaded to axis 0 rather than
    // hard-coded to 1. The BNSH axis order must not move: axis 0 is batch, axis
    // 2 is the grown seq capacity, regardless of `batch`.
    let batch_sym = SymbolId(0);
    let past = SymbolId(1);
    let (kv_physical, kv_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.key",
        DataType::Float16,
        &[
            Dim::Symbolic(batch_sym),
            Dim::Static(4),
            Dim::Symbolic(past),
            Dim::Static(256),
        ],
        3,
        512,
        false,
    )
    .expect("rank-4 growing KV threads batch");
    assert_eq!(kv_physical, [3, 4, 512, 256]);
    assert_eq!(kv_logical, [3, 4, 0, 256]);

    // Fixed recurrent state threads batch on axis 0 too.
    let (recurrent_physical, recurrent_logical) = DecodeCudaState::persistent_state_shapes(
        "past_key_values.0.recurrent_state",
        DataType::Float16,
        &[
            Dim::Symbolic(batch_sym),
            Dim::Static(48),
            Dim::Static(128),
            Dim::Static(128),
        ],
        3,
        512,
        true,
    )
    .expect("rank-4 fixed recurrent state threads batch");
    assert_eq!(recurrent_physical, [3, 48, 128, 128]);
    assert_eq!(recurrent_logical, recurrent_physical);
}

#[test]
fn persistent_output_shape_threads_batch_only_on_axis_0() {
    // The batch axis (0) takes the threaded extent; every other symbolic axis is
    // a query-seq unit collapsed to 1. Static axes (e.g. vocab) are preserved.
    let batch = SymbolId(0);
    let seq = SymbolId(1);
    let shape = DecodeCudaState::persistent_output_shape(
        "logits",
        DataType::Float32,
        &[
            Dim::Symbolic(batch),
            Dim::Symbolic(seq),
            Dim::Static(151_936),
        ],
        3,
    )
    .expect("logits shape threads batch");
    assert_eq!(shape, [3, 1, 151_936]);

    // At batch 1 (every current caller) it is byte-identical to the historical
    // collapse-every-symbolic-to-1 behavior.
    let shape_batch_1 = DecodeCudaState::persistent_output_shape(
        "logits",
        DataType::Float32,
        &[
            Dim::Symbolic(batch),
            Dim::Symbolic(seq),
            Dim::Static(151_936),
        ],
        1,
    )
    .expect("logits shape at batch 1");
    assert_eq!(shape_batch_1, [1, 1, 151_936]);
}

#[test]
fn kv_growth_byte_layout_keeps_head_major_bnsh_and_permutes_seq_major_to_bsnh() {
    // BNSH declared shape [batch, kv_heads, capacity, head_dim].
    let bnsh = [1usize, 8, 512, 128];

    // Head-major must be byte-identical to the historical behavior: the byte
    // layout equals the declared shape and the grow axis is 2.
    let (head_bytes, head_axis) =
        kv_growth_byte_layout(&bnsh, KvCommitLayout::HeadMajor).expect("head-major layout");
    assert_eq!(head_bytes, bnsh.to_vec());
    assert_eq!(head_axis, 2);

    // Seq-major stores bytes as BSNH [batch, capacity, kv_heads, head_dim] and
    // grows on axis 1.
    let (seq_bytes, seq_axis) =
        kv_growth_byte_layout(&bnsh, KvCommitLayout::SeqMajor).expect("seq-major layout");
    assert_eq!(seq_bytes, vec![1, 512, 8, 128]);
    assert_eq!(seq_axis, 1);

    // Rank must be four.
    assert!(kv_growth_byte_layout(&[1, 8, 512], KvCommitLayout::SeqMajor).is_err());
}

// The defining property of the seq-major buffer: the per-token stride is
// `kv_heads * head_dim` and is independent of the sequence capacity, so growing
// the capacity does not move any live byte. Head-major's per-head stripe stride
// scales with capacity, so growth re-strides every head but head 0.
#[test]
fn seq_major_growth_is_fixed_stride_and_moves_no_bytes() {
    // Mirror the block/stride arithmetic of `copy_kv_prefix_device_to_device*`:
    // for a byte-layout shape and grow axis, block `b` starts at
    // `b * capacity * inner` elements, where `inner` is the product of the axes
    // below the grow axis.
    fn block_bases(bnsh: &[usize], layout: KvCommitLayout) -> (Vec<usize>, usize) {
        let (bytes, axis) = kv_growth_byte_layout(bnsh, layout).expect("byte layout");
        let capacity = bytes[axis];
        let blocks: usize = bytes[..axis].iter().product();
        let inner: usize = bytes[axis + 1..].iter().product();
        let bases = (0..blocks).map(|b| b * capacity * inner).collect();
        (bases, inner)
    }

    let old = [1usize, 8, 256, 128];
    let new = [1usize, 8, 512, 128];

    // Seq-major: one block (batch), fixed inner stride kv_heads*head_dim, and the
    // single block base is 0 for both capacities, so the live prefix keeps its
    // byte offsets — the in-place copy is a no-op.
    let (seq_old_bases, seq_inner) = block_bases(&old, KvCommitLayout::SeqMajor);
    let (seq_new_bases, seq_inner_new) = block_bases(&new, KvCommitLayout::SeqMajor);
    assert_eq!(seq_inner, 8 * 128);
    assert_eq!(
        seq_inner_new,
        8 * 128,
        "per-token stride is capacity-independent"
    );
    assert_eq!(
        seq_old_bases, seq_new_bases,
        "no seq-major block base moves on growth"
    );
    assert_eq!(seq_old_bases, vec![0]);

    // Head-major: one block per head, and every head but head 0 moves to a wider
    // stride when the capacity grows.
    let (head_old_bases, head_inner) = block_bases(&old, KvCommitLayout::HeadMajor);
    let (head_new_bases, _) = block_bases(&new, KvCommitLayout::HeadMajor);
    assert_eq!(head_inner, 128);
    assert_ne!(
        head_old_bases, head_new_bases,
        "head-major re-strides on growth"
    );
    for head in 1..8 {
        assert!(head_new_bases[head] > head_old_bases[head]);
    }
}

// Batch-N control (stage 2b-impl-2, #750): head-major growing-bucket growth is
// batch-general, seq-major growing-bucket growth at batch>1 is an explicit named
// refusal (it would relocate every sequence b>0). This asserts the geometry math
// at batch>1 even though runtime batch stays fixed to 1 — a transposed axis or a
// silently wrong capacity-dependent stride could not surface at batch=1.
#[test]
fn kv_growth_byte_layout_refuses_seq_major_batch_n_and_allows_head_major_batch_n() {
    // Head-major: batch axis outermost, byte layout == declared shape, grow axis
    // 2, block count = batch * kv_heads — each (batch, head) stripe re-strides
    // independently and correctly, so batch-N growth is exact.
    let head_batch_n = [3usize, 8, 512, 128];
    let (bytes, axis) = kv_growth_byte_layout(&head_batch_n, KvCommitLayout::HeadMajor)
        .expect("head-major batch-N growing bucket is batch-general");
    assert_eq!(bytes, head_batch_n.to_vec());
    assert_eq!(axis, 2);
    let blocks: usize = bytes[..axis].iter().product();
    assert_eq!(blocks, 3 * 8, "head-major blocks = batch * kv_heads");

    // Seq-major growing bucket at batch>1 is refused with a named error rather
    // than a silently wrong capacity-dependent stride.
    let seq_batch_n = [3usize, 8, 512, 128];
    let error = kv_growth_byte_layout(&seq_batch_n, KvCommitLayout::SeqMajor)
        .expect_err("seq-major batch-N growing bucket must be refused");
    let message = error.to_string();
    assert!(message.contains("seq-major"), "names the layout: {message}");
    assert!(message.contains("batch 3"), "names the batch: {message}");
    assert!(
        message.contains("relocat"),
        "names the constraint: {message}"
    );

    // Batch-1 seq-major is unaffected: byte-identical BSNH permutation, grow
    // axis 1.
    let seq_batch_1 = [1usize, 8, 512, 128];
    let (seq_bytes, seq_axis) = kv_growth_byte_layout(&seq_batch_1, KvCommitLayout::SeqMajor)
        .expect("seq-major batch-1 unaffected");
    assert_eq!(seq_bytes, vec![1, 512, 8, 128]);
    assert_eq!(seq_axis, 1);
}

#[test]
fn cuda_fixed_state_shapes_reject_unbounded_non_batch_dimensions() {
    let error = DecodeCudaState::persistent_state_shapes(
        "state",
        DataType::Float16,
        &[Dim::Symbolic(SymbolId(0)), Dim::Symbolic(SymbolId(1))],
        1,
        128,
        true,
    )
    .expect_err("non-batch fixed-state dimensions require static bounds");
    assert!(error.to_string().contains(
        "dimension 1 in shape [Symbolic(SymbolId(0)), Symbolic(SymbolId(1))] is symbolic"
    ));
}

#[test]
fn unit_symbol_collection_is_structural_and_batch_aware() {
    // input_ids / position_ids are bound to `[1, 1]` at decode, so *every*
    // symbolic axis is a decode-unit (batch or query-seq). attention_mask
    // and past-KV grow along their sequence axis, so only axis 0 (batch) is
    // a unit; the total_seq / past symbols must NOT be collected.
    let batch = SymbolId(0);
    let query_seq = SymbolId(1);
    let total = SymbolId(2);
    let past = SymbolId(3);

    let mut unit = HashSet::new();
    // input_ids: [batch, query_seq]
    DecodeCudaState::collect_unit_symbols(
        &[Dim::Symbolic(batch), Dim::Symbolic(query_seq)],
        false,
        &mut unit,
    );
    // attention_mask: [batch, total] — batch only.
    DecodeCudaState::collect_unit_symbols(
        &[Dim::Symbolic(batch), Dim::Symbolic(total)],
        true,
        &mut unit,
    );
    // past-KV: [batch, heads, past, head_dim] — batch only.
    DecodeCudaState::collect_unit_symbols(
        &[
            Dim::Symbolic(batch),
            Dim::Static(4),
            Dim::Symbolic(past),
            Dim::Static(8),
        ],
        true,
        &mut unit,
    );

    assert!(unit.contains(&batch));
    assert!(unit.contains(&query_seq));
    assert!(
        !unit.contains(&total),
        "total_seq must not be a decode unit"
    );
    assert!(!unit.contains(&past), "past must not be a decode unit");
}

#[test]
fn unresolved_symbolic_axis_flags_only_non_unit_symbols() {
    let batch = SymbolId(0);
    let query_seq = SymbolId(1);
    let total = SymbolId(2);
    let unit = HashSet::from([batch, query_seq]);

    // Fully static aux output: always bindable.
    assert_eq!(
        DecodeCudaState::unresolved_symbolic_axis(&[Dim::Static(1), Dim::Static(1536)], &unit),
        None
    );
    // Symbolic dim that IS a decode unit (batch): safe to collapse to 1.
    assert_eq!(
        DecodeCudaState::unresolved_symbolic_axis(
            &[Dim::Symbolic(batch), Dim::Static(1536)],
            &unit
        ),
        None
    );
    // Symbolic dim that is NOT batch/query-seq (an accumulator indexed by
    // total_seq): flagged with its axis and symbol so decode declines to
    // persistently bind it.
    assert_eq!(
        DecodeCudaState::unresolved_symbolic_axis(
            &[Dim::Static(1), Dim::Symbolic(total), Dim::Static(64)],
            &unit
        ),
        Some((1, total))
    );
}

#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_binds_rank3_fixed_state_without_changing_growing_kv() -> anyhow::Result<()> {
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let mut session =
        build_cuda_decoder_with_fixed_state(false, Some(16), AuxOutput::StaticUnit, true)?;
    let state = session.cuda.as_mut().expect("CUDA state");
    assert_eq!(state.kv_binding_range.len(), 2);
    let fixed = state
        .bindings
        .iter_mut()
        .find(|binding| binding.input_name() == "past_key_values.0.conv_state")
        .expect("rank-3 fixed state binding");
    assert_eq!(fixed.physical_shape(), &[1, 4, 3]);
    assert_eq!(fixed.logical_shape(), &[1, 4, 3]);
    assert!(fixed.read_bytes()?.iter().all(|byte| *byte == 0));

    session.decode(&[7], 0)?;
    let state = session.cuda.as_mut().expect("CUDA state");
    for binding in &state.bindings[state.kv_binding_range.clone()] {
        assert_eq!(binding.logical_shape()[2], 1);
    }
    let fixed = state
        .bindings
        .iter_mut()
        .find(|binding| binding.input_name() == "past_key_values.0.conv_state")
        .expect("rank-3 fixed state binding");
    assert_eq!(fixed.logical_shape(), &[1, 4, 3]);
    assert!(fixed.read_bytes()?.iter().all(|byte| *byte == 0));
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "fixture defect, not a product bug (#1284): the synthetic decoder routes growable KV \
through Cast, not a capacity-form attention op, so `binding_consumers_use_physical_capacity` \
correctly sees a growing logical prefix (past_key_values.* physical [1,1,16,1] vs logical \
[1,1,0,1]) and declines CUDA-graph capture (`persistent_inputs_have_fixed_logical_shapes`). This \
asserts captures=1, which the fixture cannot deliver. Unskipping requires the fixture's KV to feed \
a real CUDA attention kernel (GroupQueryAttention / mask-driven Attention / IndexShare), which \
changes what the test verifies — a real fixture rewrite, not a five-minute fix. Do not weaken the \
captures=1 / bit-exact assertions to force green."]
fn native_cuda_capture_replay_is_bit_exact_and_refreshes_decode_inputs() -> anyhow::Result<()> {
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const MAX_LEN: usize = 16;
    const TOKENS: [TokenId; 10] = [3, 17, 5, 29, 11, 23, 7, 31, 13, 2];

    let mut eager = capture_safe_cuda_decoder(false, MAX_LEN)?;
    let eager_addresses = binding_addresses(&eager);
    let eager_first = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;
    let eager_stats = eager.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(!eager_stats.graph.enabled);
    assert_eq!(eager_stats.graph.captures, 0);
    assert_eq!(eager_stats.graph.replays, 0);
    assert_eq!(eager_stats.graph.fallbacks, 0);
    assert!(eager.cuda_graph_fallback_reason().is_none());

    let mut captured = capture_safe_cuda_decoder(true, MAX_LEN)?;
    {
        let state = captured.cuda.as_ref().expect("CUDA state");
        assert_eq!(state.auxiliary_binding_range.len(), 1);
        assert_eq!(
            state.bindings[state.auxiliary_binding_range.start].output_name(),
            Some("auxiliary_state")
        );
        assert!(state.auxiliary_binding_range.end <= state.base_binding_count);
    }
    let captured_addresses = binding_addresses(&captured);
    let captured_first =
        run_capture_safe_decode(&mut captured, &TOKENS, &captured_addresses, MAX_LEN)?;
    let first_stats = captured.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(first_stats.graph.enabled);
    assert_eq!(first_stats.graph.captures, 1);
    assert_eq!(first_stats.graph.replays, TOKENS.len() as u64 - 2);
    assert_eq!(first_stats.graph.fallbacks, 0);
    assert!(captured.cuda_graph_fallback_reason().is_none());
    assert_eq!(captured_first, eager_first);
    assert_eq!(
        captured_first,
        TOKENS
            .iter()
            .map(|&token| vec![(token as f32).to_bits()])
            .collect::<Vec<_>>()
    );
    assert_eq!(captured_addresses, binding_addresses(&captured));
    assert_eq!(
        first_stats.kv_transfers,
        DeviceBindingTransferStats::default()
    );

    eager.reset()?;
    captured.reset()?;
    let eager_second = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;
    let captured_second =
        run_capture_safe_decode(&mut captured, &TOKENS, &captured_addresses, MAX_LEN)?;
    let second_stats = captured.cuda_kv_debug_stats().expect("CUDA stats");
    assert_eq!(captured_second, eager_second);
    assert_eq!(captured_second, captured_first);
    assert_eq!(second_stats.graph.captures, 2);
    assert_eq!(second_stats.graph.replays, 2 * (TOKENS.len() as u64 - 2));
    assert_eq!(second_stats.graph.fallbacks, 0);
    assert_eq!(captured_addresses, binding_addresses(&captured));
    assert_eq!(
        second_stats.kv_transfers,
        DeviceBindingTransferStats::default()
    );

    eprintln!(
        "native CUDA capture-safe decode parity: captures={} replays={} fallbacks={} steps_per_generation={}",
        second_stats.graph.captures,
        second_stats.graph.replays,
        second_stats.graph.fallbacks,
        TOKENS.len()
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[test]
#[ignore = "fixture defect, not a product bug (#1284): the synthetic decoder routes growable KV \
through Cast, not a capacity-form attention op, so `binding_consumers_use_physical_capacity` \
correctly sees a growing logical prefix (past_key_values.* physical [1,1,16,1] vs logical \
[1,1,0,1]) and declines CUDA-graph capture (`persistent_inputs_have_fixed_logical_shapes`). This \
asserts graph_enabled / captures=1, which the fixture cannot deliver. Unskipping requires the \
fixture's KV to feed a real CUDA attention kernel (GroupQueryAttention / mask-driven Attention / \
IndexShare), which changes what the test verifies — a real fixture rewrite, not a five-minute fix. \
Do not weaken the graph_enabled / bit-exact assertions to force green."]
fn native_cuda_symbolic_batch_aux_captures_bit_exact() -> anyhow::Result<()> {
    // F2 positive case: an auxiliary output with a *genuinely symbolic* dim
    // (`batch`) that resolves to 1 at decode must remain persistently
    // bindable and fully capturable — capture succeeds, no fallback, and
    // replay is bit-exact with the eager device path.
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const MAX_LEN: usize = 16;
    const TOKENS: [TokenId; 8] = [3, 17, 5, 29, 11, 23, 7, 31];

    let mut eager = build_cuda_decoder(false, MAX_LEN, AuxOutput::SymbolicBatch)?;
    let eager_addresses = binding_addresses(&eager);
    let eager_logits = run_capture_safe_decode(&mut eager, &TOKENS, &eager_addresses, MAX_LEN)?;

    let mut captured = build_cuda_decoder(true, MAX_LEN, AuxOutput::SymbolicBatch)?;
    {
        let state = captured.cuda.as_ref().expect("CUDA state");
        // The symbolic-batch aux output is structurally a decode unit, so it
        // is persistently bound (collapsed to [1, 1]) — F1 does NOT decline.
        assert!(state.graph_enabled);
        assert!(captured.cuda_auxiliary_bind_declines().is_empty());
        let state = captured.cuda.as_ref().unwrap();
        assert_eq!(state.auxiliary_binding_range.len(), 1);
        assert_eq!(
            state.bindings[state.auxiliary_binding_range.start].output_name(),
            Some("auxiliary_state")
        );
    }
    let captured_addresses = binding_addresses(&captured);
    let captured_logits =
        run_capture_safe_decode(&mut captured, &TOKENS, &captured_addresses, MAX_LEN)?;
    let stats = captured.cuda_kv_debug_stats().expect("CUDA stats");
    assert!(stats.graph.enabled);
    assert_eq!(stats.graph.captures, 1);
    assert_eq!(stats.graph.replays, TOKENS.len() as u64 - 2);
    assert_eq!(stats.graph.fallbacks, 0);
    assert!(captured.cuda_graph_fallback_reason().is_none());
    assert_eq!(captured_logits, eager_logits);
    assert_eq!(
        captured_logits,
        TOKENS
            .iter()
            .map(|&token| vec![(token as f32).to_bits()])
            .collect::<Vec<_>>()
    );
    assert_eq!(captured_addresses, binding_addresses(&captured));
    Ok(())
}
