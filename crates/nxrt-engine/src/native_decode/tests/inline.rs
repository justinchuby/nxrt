use super::*;

#[test]
fn cpu_inplace_kv_max_len_env_parsing() {
    let _guard = env_lock()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    // SAFETY: serialized by `env_lock`; each case restores the environment.
    unsafe { std::env::remove_var("NXRT_CPU_KV_MAX_LEN") };
    assert_eq!(
        cpu_inplace_kv_max_len_from_env().expect("default"),
        DEFAULT_CPU_KV_MAX_LEN
    );

    unsafe { std::env::set_var("NXRT_CPU_KV_MAX_LEN", "2048") };
    assert_eq!(cpu_inplace_kv_max_len_from_env().expect("custom"), 2048);

    unsafe { std::env::set_var("NXRT_CPU_KV_MAX_LEN", "0") };
    assert!(cpu_inplace_kv_max_len_from_env().is_err(), "zero rejected");

    unsafe { std::env::set_var("NXRT_CPU_KV_MAX_LEN", "notanumber") };
    assert!(
        cpu_inplace_kv_max_len_from_env().is_err(),
        "garbage rejected"
    );

    unsafe { std::env::remove_var("NXRT_CPU_KV_MAX_LEN") };
}

/// The native position rank is derived from the graph's declared `position_ids`
/// shape: a conventional rank-2 `[batch, seq]` input maps to 1 coordinate axis,
/// while a rank-3 mrope `[N, batch, seq]` input maps to its static leading dim.
/// A non-static leading dim (or an absent input) is handled without inventing an
/// axis count.
#[test]
fn declared_position_rank_maps_graph_shape() {
    use nxrt_model_io::{DataType, TensorInfo};

    let inputs = vec![
        TensorInfo {
            name: "position_ids_2d".to_string(),
            dtype: DataType::Int64,
            shape: vec![1, -1],
        },
        TensorInfo {
            name: "position_ids_mrope".to_string(),
            dtype: DataType::Int64,
            shape: vec![3, -1, -1],
        },
        TensorInfo {
            name: "position_ids_dynamic_lead".to_string(),
            dtype: DataType::Int64,
            shape: vec![-1, -1, -1],
        },
    ];

    // Rank-2 conventional → 1 axis (the legacy `[1, S]` layout).
    assert_eq!(
        declared_position_rank(&inputs, Some("position_ids_2d")).unwrap(),
        1
    );
    // Rank-3 mrope with a static leading dim → that dim (3 coordinate streams).
    assert_eq!(
        declared_position_rank(&inputs, Some("position_ids_mrope")).unwrap(),
        3
    );
    // No declared position input → 1 (unused, harmless).
    assert_eq!(declared_position_rank(&inputs, None).unwrap(), 1);
    // A rank-3 input with a non-static leading dim cannot be resolved.
    assert!(declared_position_rank(&inputs, Some("position_ids_dynamic_lead")).is_err());
}

// ---------------------------------------------------------------------------
// Inc-1b PR-2: decode-inline routing decision (Harry guard #2 — runtime
// scan-axis extent==1 fallback). The plan is graph-property gated (an
// inlineable single-trip recurrent `Scan`), not a user flag; the with-Scan →
// sibling-built and dense → no-sibling gate is covered directly by the session
// crate's `decode_inline_sibling_folds_body_into_captured_graph_byte_exact` and
// `decode_inline_sibling_none_for_dense_graph` executor tests.
// ---------------------------------------------------------------------------

#[test]
fn decode_inline_routes_only_single_token_when_enabled() {
    // Enabled + sibling ready + single token + no eager step inputs → route to
    // the decode-inline exec.
    assert!(route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        1,
        false
    ));
    // Guard #2: a multi-token (extent≠1) step must fall back to the main Scan
    // executor even when the sibling is ready — never run a collapsed graph.
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        2,
        false
    ));
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        8,
        false
    ));
    // A zero-token step is not a decode step.
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        0,
        false
    ));
}

/// PR-3 scope-lock (Harry #588 rec #4): a decoder that declares
/// `inputs_embeds`/routed step-input ports is NEVER routed to the decode-inline
/// sibling, even when it is otherwise a perfect candidate (Enabled + ready +
/// single token). This locks the author's stated scope against future dispatch
/// drift on both `decode_cuda` and the `decode_cuda_greedy` fast path.
#[test]
fn decode_inline_never_routes_when_decoder_has_eager_step_inputs() {
    // The exact single-token candidate that WOULD route (mutation baseline)...
    assert!(route_decode_inline_decision(
        DecodeInlineState::Enabled,
        true,
        1,
        false
    ));
    // ...is refused the instant the decoder declares eager step inputs.
    assert!(
        !route_decode_inline_decision(DecodeInlineState::Enabled, true, 1, true),
        "inputs_embeds/routed decoders must never reach the decode-inline sibling"
    );
    // Belt-and-suspenders across token counts.
    for count in [1usize, 2, 8] {
        assert!(!route_decode_inline_decision(
            DecodeInlineState::Enabled,
            true,
            count,
            true
        ));
    }
}

#[test]
fn decode_inline_never_routes_when_disabled_or_unbuilt() {
    // Untried / Disabled never route, regardless of token count.
    for state in [DecodeInlineState::Untried, DecodeInlineState::Disabled] {
        assert!(!route_decode_inline_decision(state, true, 1, false));
        assert!(!route_decode_inline_decision(state, false, 1, false));
    }
    // Enabled but no sibling actually built (defensive): never route.
    assert!(!route_decode_inline_decision(
        DecodeInlineState::Enabled,
        false,
        1,
        false
    ));
}

/// The native CUDA KV-cache layout is resolved from the model's declared
/// `kv_layout` descriptor, with an environment override for residency
/// diagnostics. Absent metadata means head-major — exactly the historical
/// behavior — so no currently-loadable model changes its committed geometry.
#[cfg(feature = "native-cuda")]
#[test]
fn cuda_kv_layout_resolves_from_metadata_with_env_override() {
    use super::super::cuda::resolve_cuda_kv_layout;
    use super::super::kv_commit::KvCommitLayout;
    use nxrt_metadata::KvCacheLayout;

    let _guard = env_lock().lock().unwrap();

    // Absent metadata → head-major (the historical default, byte-identical).
    {
        let _env = EnvVarGuard::set("NXRT_CUDA_KV_LAYOUT", "");
        // A truly-empty value is not one of the recognized tokens, so it is
        // ignored and the metadata (here `None`) decides.
        unsafe {
            std::env::remove_var("NXRT_CUDA_KV_LAYOUT");
        }
        assert_eq!(resolve_cuda_kv_layout(None), KvCommitLayout::HeadMajor);
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::head_major_bnsh())),
            KvCommitLayout::HeadMajor
        );
        // A declared seq-major descriptor selects seq-major.
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::seq_major_bsnh())),
            KvCommitLayout::SeqMajor
        );
    }

    // The env override wins over the descriptor, in both directions, so a
    // residency measurement can pin the layout regardless of the model.
    {
        let _env = EnvVarGuard::set("NXRT_CUDA_KV_LAYOUT", "seq_major");
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::head_major_bnsh())),
            KvCommitLayout::SeqMajor
        );
    }
    {
        let _env = EnvVarGuard::set("NXRT_CUDA_KV_LAYOUT", "head_major");
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::seq_major_bsnh())),
            KvCommitLayout::HeadMajor
        );
    }
    // An unrecognized override token is ignored (falls back to the descriptor).
    {
        let _env = EnvVarGuard::set("NXRT_CUDA_KV_LAYOUT", "nonsense");
        assert_eq!(
            resolve_cuda_kv_layout(Some(&KvCacheLayout::seq_major_bsnh())),
            KvCommitLayout::SeqMajor
        );
    }
}

/// Fixed recurrent state is sized from the graph, per sequence.
///
/// It is a per-sequence cost that scales exactly the way KV does, and it was
/// invisible to the thing deciding how many sequences fit -- so the governor
/// could admit a batch that does not fit, and the failure landed as an
/// allocation error mid-generation rather than a refusal at admission.
///
/// The fixture's layer 0 carries `conv_state [batch, 4, 3]` and
/// `recurrent_state [batch, 2, 4, 4]`: 12 + 32 = 44 f32 elements, 176 bytes,
/// with the batch axis counted as one because the figure is per sequence and
/// the scheduler multiplies.
#[test]
fn recurrent_state_is_sized_per_sequence_from_the_graph() {
    let session = tiny_hybrid_decoder();
    // The decoder declares layer 0's state pair; layer 1 is dense KV.
    let declared = std::collections::HashMap::from([
        (
            "present.0.conv_state".to_string(),
            "past_key_values.0.conv_state".to_string(),
        ),
        (
            "present.0.recurrent_state".to_string(),
            "past_key_values.0.recurrent_state".to_string(),
        ),
    ]);
    let bytes =
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &declared)
            .expect("the fixture pins every non-batch axis");
    assert_eq!(bytes, 176, "12 + 32 f32 elements is 176 bytes");
}

/// A decoder with no recurrent layers asks for nothing.
///
/// Most decoders are this, and it must not read as a failure or as a
/// reservation of zero that implies something was measured.
#[test]
fn a_decoder_without_recurrent_layers_needs_no_recurrent_state() {
    let session = tiny_decoder(false);
    let declared = std::collections::HashMap::new();
    let bytes =
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &declared)
            .expect("a dense decoder is sizeable");
    assert_eq!(bytes, 0);
}

#[test]
fn a_decoder_without_compressed_state_records_zero_state_path_work() -> anyhow::Result<()> {
    let mut session =
        NativeDecodeSession::from_session_with_io(tiny_decoder(false), &tiny_decoder_io())?;
    session.decode(&[1, 2, 3], 0)?;
    for token in [4, 5, 6] {
        let past = session.current_len();
        session.decode(&[token], past)?;
    }
    session.rewind(4)?;
    session.reset()?;
    assert_eq!(
        session.compressed_state_path_stats(),
        CompressedStatePathStats::default(),
        "absent-state prefill, warmed decode, rewind, and reset must perform no state lookup, \
         validation, allocation, copy, synchronization, or telemetry update"
    );
    Ok(())
}

#[test]
fn low_rank_carries_never_enter_token_prefix_slicing() -> anyhow::Result<()> {
    for aliasing in [StateAliasing::Forbidden, StateAliasing::Permitted] {
        for carry_shape in [vec![1], vec![1, 0], vec![1, 4], vec![1, 2, 1, 2]] {
            let plan = low_rank_carry_plan(&carry_shape, aliasing);
            let skip_names = plan.state_past_names().cloned().collect::<HashSet<_>>();
            assert!(skip_names.contains("past_carry"));

            let carry_values = (0..carry_shape.iter().product::<usize>())
                .map(|index| 100.0 + index as f32)
                .collect::<Vec<_>>();
            let carry = Tensor::from_f32(&carry_shape, &carry_values)?;
            let carry_bytes = carry.as_bytes().to_vec();
            let carry_layout = carry.layout.clone();
            let mut past = HashMap::from([
                (
                    "dense_kv".to_string(),
                    Tensor::from_f32(&[1, 1, 4, 1], &[10.0, 20.0, 30.0, 40.0])?,
                ),
                ("past_carry".to_string(), carry),
            ]);

            for target in [1usize, 2, 3] {
                let staged = backend::stage_host_prefix_rewind(
                    &past,
                    &skip_names,
                    target,
                    &nxrt_session::HostTensorAllocator::standalone(),
                )?;
                assert_eq!(staged.len(), 1, "rank {carry_shape:?}, target {target}");
                assert_eq!(staged[0].0, "dense_kv");
                assert_eq!(staged[0].1.shape, vec![1, 1, target, 1]);
                assert_eq!(
                    staged[0].1.to_vec_f32(),
                    [10.0, 20.0, 30.0][..target],
                    "dense sequence prefix at target {target}"
                );
                let untouched = &past["past_carry"];
                assert_eq!(untouched.shape, carry_shape);
                assert_eq!(untouched.layout, carry_layout);
                assert_eq!(untouched.as_bytes(), carry_bytes);
            }

            let snapshot = past["past_carry"].try_clone()?;
            past.insert(
                "past_carry".to_string(),
                Tensor::from_f32(&carry_shape, &vec![999.0; carry_values.len()])?,
            );
            let staged = backend::stage_host_prefix_rewind(
                &past,
                &skip_names,
                2,
                &nxrt_session::HostTensorAllocator::standalone(),
            )?;
            for (name, tensor) in staged {
                past.insert(name, tensor);
            }
            past.insert("past_carry".to_string(), snapshot);
            assert_eq!(past["past_carry"].shape, carry_shape);
            assert_eq!(past["past_carry"].layout, carry_layout);
            assert_eq!(
                past["past_carry"].as_bytes(),
                carry_bytes,
                "rollback/retry must restore the complete carry, never a prefix"
            );
        }
    }
    Ok(())
}

/// KV is sized at full context, per sequence, from the declared pairs.
///
/// The native path's page table carries no storage, so nothing else leases
/// this: without it the ledger was missing the largest per-sequence cost the
/// decoder has, and every tier total read low by that amount.
///
/// The fixture's layer 1 carries `key` and `value`, each `[batch, 1, past, 1]`
/// f32. At 128 tokens that is 128 elements each, 512 bytes each, 1024 together,
/// with the batch axis counted as one because the figure is per sequence.
#[test]
fn kv_is_sized_at_full_context_per_sequence() {
    let session = tiny_hybrid_decoder();
    let declared = std::collections::HashMap::from([
        (
            "present.1.key".to_string(),
            "past_key_values.1.key".to_string(),
        ),
        (
            "present.1.value".to_string(),
            "past_key_values.1.value".to_string(),
        ),
    ]);
    let bytes = crate::native_decode::tensor::kv_cache_bytes_per_sequence(
        &session,
        &declared,
        &super::super::csa::CompressedStatePlan::default(),
        128,
    )
    .expect("the fixture pins every axis but the growable one");
    assert_eq!(bytes, 1024, "2 tensors x 128 f32 elements is 1024 bytes");
}

/// Recurrent state is not charged again as KV.
///
/// Both are loop-carried and both appear in `present_to_past`, so a helper that
/// merely walked the declared pairs would charge the recurrent tensors twice --
/// once at their real fixed size and once multiplied by the context length,
/// which for a long context is wrong by orders of magnitude and in the
/// direction that refuses models that fit.
#[test]
fn recurrent_state_is_not_charged_as_kv() {
    let session = tiny_hybrid_decoder();
    // Everything the hybrid decoder declares: layer 0's state pair *and*
    // layer 1's KV.
    let all = std::collections::HashMap::from([
        (
            "present.0.conv_state".to_string(),
            "past_key_values.0.conv_state".to_string(),
        ),
        (
            "present.0.recurrent_state".to_string(),
            "past_key_values.0.recurrent_state".to_string(),
        ),
        (
            "present.1.key".to_string(),
            "past_key_values.1.key".to_string(),
        ),
        (
            "present.1.value".to_string(),
            "past_key_values.1.value".to_string(),
        ),
    ]);
    let bytes = crate::native_decode::tensor::kv_cache_bytes_per_sequence(
        &session,
        &all,
        &super::super::csa::CompressedStatePlan::default(),
        128,
    )
    .expect("the fixture is sizeable");
    assert_eq!(
        bytes, 1024,
        "only layer 1's KV counts; layer 0's state is charged at its own fixed size"
    );
}

/// A decoder that declares no loop-carried tensors asks for no KV.
///
/// Zero here is a fact about the graph, not a failure and not an unmeasured
/// value standing in for one.
#[test]
fn a_decoder_declaring_no_pairs_needs_no_kv_reservation() {
    let session = tiny_hybrid_decoder();
    let none = std::collections::HashMap::new();
    let bytes = crate::native_decode::tensor::kv_cache_bytes_per_sequence(
        &session,
        &none,
        &super::super::csa::CompressedStatePlan::default(),
        4096,
    )
    .expect("an empty declaration is sizeable");
    assert_eq!(bytes, 0);
}

/// An input that merely looks like recurrent state is not charged as it.
///
/// `is_recurrent_state_shape` only asks whether the penultimate axis is static,
/// which is also true of a fixed-length KV input and of any unrelated
/// fixed-shape input. Discovering state by that test alone would charge memory
/// the decoder never keeps -- and this reservation refuses a load when it does
/// not fit, so an over-count rejects models that work.
///
/// The declared pairs are the authority; the shape test only classifies what
/// they name.
#[test]
fn an_undeclared_input_of_the_same_shape_is_not_charged() {
    let session = tiny_hybrid_decoder();
    let declared_none = std::collections::HashMap::new();
    assert_eq!(
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &declared_none)
            .expect("sizeable"),
        0,
        "nothing is declared, so nothing is state, whatever the shapes look like"
    );

    // Declaring only the conv pair charges only the conv pair: 4 * 3 f32 = 48.
    let conv_only = std::collections::HashMap::from([(
        "present.0.conv_state".to_string(),
        "past_key_values.0.conv_state".to_string(),
    )]);
    assert_eq!(
        crate::native_decode::tensor::recurrent_state_bytes_per_sequence(&session, &conv_only)
            .expect("sizeable"),
        48,
        "the recurrent_state input is present in the graph but was not declared"
    );
}

/// Growing the CPU KV cache must relocate every head, not just memcpy.
///
/// Capacity is axis 2 of `[B, H, capacity, Dh]`, so head `i` starts at
/// `i * capacity * Dh`. Enlarging the capacity moves every head but the first;
/// a flat copy would leave heads 1.. reading the previous head's tail. This
/// test writes a distinct value per (head, row, lane), grows, and checks every
/// live element lands at its new address.
#[test]
fn growing_the_cpu_kv_cache_relocates_every_head() {
    let session = tiny_decoder(false);
    let (heads, head_dim) = (3usize, 4usize);
    let (capacity, live) = (8usize, 5usize);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let mut binding = session
        .allocate_device_binding(
            pairs[0].1.clone(),
            Some(pairs[0].0.clone()),
            DataType::Float32,
            vec![1, heads, capacity, head_dim],
            vec![1, heads, live, head_dim],
        )
        .expect("allocate KV binding");

    let mut seeded = vec![0f32; heads * capacity * head_dim];
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                seeded[block * capacity * head_dim + row * head_dim + lane] =
                    kv_probe_value(block, row, lane);
            }
        }
    }
    let seeded_bytes: Vec<u8> = seeded.iter().flat_map(|v| v.to_le_bytes()).collect();
    binding.write_bytes(0, &seeded_bytes).expect("seed cache");

    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, capacity, live);
    state
        .grow_to(&session, capacity + 1, live)
        .expect("grow the cache");

    // Doubling, so one grow covers well past the requested length.
    assert_eq!(
        state.max_len,
        capacity * 2,
        "growth must amortise, not creep"
    );
    let grown_capacity = state.max_len;
    let grown = state.binding_for_test(0);
    assert_eq!(
        grown.physical_shape(),
        [1, heads, grown_capacity, head_dim],
        "physical shape must report the new capacity"
    );
    assert_eq!(
        grown.logical_shape(),
        [1, heads, live, head_dim],
        "the live prefix length must survive the grow"
    );

    let raw = grown.read_bytes().expect("read grown cache");
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(values.len(), heads * grown_capacity * head_dim);
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                let got = values[block * grown_capacity * head_dim + row * head_dim + lane];
                assert_eq!(
                    got,
                    kv_probe_value(block, row, lane),
                    "head {block} row {row} lane {lane} did not survive the grow"
                );
            }
        }
    }
}

/// A grow that is already covered must not reallocate or disturb the cache.
#[test]
fn growing_within_the_existing_capacity_is_a_no_op() {
    let session = tiny_decoder(false);
    let pairs = vec![(
        "present.0.key".to_string(),
        "past_key_values.0.key".to_string(),
    )];
    let binding = session
        .allocate_device_binding(
            pairs[0].1.clone(),
            Some(pairs[0].0.clone()),
            DataType::Float32,
            vec![1, 2, 16, 4],
            vec![1, 2, 3, 4],
        )
        .expect("allocate KV binding");
    let mut state = DecodeCpuKvState::from_parts_for_test(vec![binding], pairs, 16, 3);
    let before = state.binding_for_test(0).device_ptr();
    state.grow_to(&session, 16, 3).expect("no-op grow");
    assert_eq!(state.max_len, 16);
    assert_eq!(
        state.binding_for_test(0).device_ptr(),
        before,
        "a grow within capacity must not reallocate"
    );
}
