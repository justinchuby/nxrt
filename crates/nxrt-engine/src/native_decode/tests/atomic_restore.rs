use super::*;

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_fixed_state_restore_is_atomic_at_every_copy_stage() -> anyhow::Result<()> {
    #[derive(Debug, PartialEq, Eq)]
    struct DeviceIdentity {
        logical_len: usize,
        addresses: Vec<usize>,
        physical_shapes: Vec<Vec<usize>>,
        logical_shapes: Vec<Vec<usize>>,
        mask: Vec<u8>,
        fixed: Vec<Vec<u8>>,
    }

    fn identity(session: &mut NativeDecodeSession) -> anyhow::Result<DeviceIdentity> {
        let stats = session
            .cuda_kv_debug_stats()
            .context("CUDA decoder exposes debug stats")?;
        let state = session.cuda.as_mut().context("CUDA decoder state")?;
        let addresses = state
            .bindings
            .iter()
            .map(|binding| binding.device_ptr() as usize)
            .collect();
        let physical_shapes = state
            .bindings
            .iter()
            .map(|binding| binding.physical_shape().to_vec())
            .collect();
        let logical_shapes = state
            .bindings
            .iter()
            .map(|binding| binding.logical_shape().to_vec())
            .collect();
        let mask = state.bindings[0].read_bytes()?;
        let mut fixed = Vec::new();
        for index in state.fixed_state_binding_range.clone() {
            fixed.push(state.bindings[index].read_bytes()?);
        }
        Ok(DeviceIdentity {
            logical_len: stats.logical_len,
            addresses,
            physical_shapes,
            logical_shapes,
            mask,
            fixed,
        })
    }

    const PROMPT: [TokenId; 3] = [5, 7, 9];
    let advance =
        |session: &mut NativeDecodeSession, tokens: &[TokenId]| -> anyhow::Result<LogitsBatch> {
            let mut logits = LogitsBatch::empty();
            for &token in tokens {
                logits = session.decode(&[token], session.current_len())?;
            }
            Ok(logits)
        };

    let mut partial_snapshot = build_cuda_recurrent_logits_decoder(16)?;
    let partial_snapshot_probe = partial_snapshot
        .cuda
        .as_ref()
        .expect("CUDA state")
        .scratch_journal_probe();
    advance(&mut partial_snapshot, &PROMPT)?;
    let allocation_failure = cuda::fail_cuda_scratch_allocation_at(1);
    let failure = match partial_snapshot.snapshot_recurrent_state() {
        Ok(_) => panic!("partial snapshot allocation must fail"),
        Err(error) => error,
    };
    drop(allocation_failure);
    assert!(
        failure
            .to_string()
            .contains("injected CUDA scratch allocation failure at attempt 1")
    );
    let partial = partial_snapshot_probe.stats();
    assert_eq!(partial.snapshot_allocations, 1);
    assert_eq!(partial.live_allocations, 0);
    assert_eq!(partial.pending_allocations, 1);
    assert_eq!(partial.quarantined_allocations, 0);
    partial_snapshot_probe.settle()?;
    assert_eq!(partial_snapshot_probe.stats().pending_allocations, 0);

    for (failure_attempt, expected_undo) in [(1usize, 1u64), (3usize, 3u64)] {
        let mut partial_restore = build_cuda_recurrent_logits_decoder(16)?;
        let partial_restore_probe = partial_restore
            .cuda
            .as_ref()
            .expect("CUDA state")
            .scratch_journal_probe();
        advance(&mut partial_restore, &PROMPT)?;
        let snapshot = partial_restore.snapshot_recurrent_state()?;
        advance(&mut partial_restore, &[11])?;
        let allocation_failure = cuda::fail_cuda_scratch_allocation_at(failure_attempt);
        let failure = partial_restore
            .restore_state_snapshot_at(&snapshot, PROMPT.len())
            .expect_err("partial undo allocation must fail before mutation");
        drop(allocation_failure);
        assert!(
            failure.to_string().contains(&format!(
                "injected CUDA scratch allocation failure at attempt {failure_attempt}"
            )),
            "allocation refusal must name its exact attempt: {failure:#}"
        );
        let partial = partial_restore_probe.stats();
        assert_eq!(partial.snapshot_allocations, 3);
        assert_eq!(partial.restore_undo_allocations, expected_undo);
        assert_eq!(partial.mask_undo_allocations, 0);
        assert_eq!(partial.live_allocations, 3);
        assert_eq!(partial.pending_allocations, expected_undo);
        drop(snapshot);
        let retired = partial_restore_probe.stats();
        assert_eq!(retired.live_allocations, 0);
        assert_eq!(retired.pending_allocations, expected_undo + 3);
        partial_restore_probe.settle()?;
        let settled = partial_restore_probe.stats();
        assert_eq!(settled.pending_allocations, 0);
        assert_eq!(settled.quarantined_allocations, 0);
    }

    for failure in [Some(0usize), Some(1), Some(2), None] {
        let expected = {
            let mut oracle = build_cuda_recurrent_logits_decoder(16)?;
            advance(&mut oracle, &PROMPT)?;
            advance(&mut oracle, &[17])?
        };
        let mut session = build_cuda_recurrent_logits_decoder(16)?;
        let scratch = session
            .cuda
            .as_ref()
            .expect("CUDA state")
            .scratch_journal_probe();
        advance(&mut session, &PROMPT)?;
        let snapshot = session.snapshot_recurrent_state()?;
        assert_eq!(
            snapshot
                .device_scratch
                .as_ref()
                .expect("CUDA snapshot")
                .buffers
                .len(),
            3,
            "fixed-state fixture census drifted"
        );
        let after_snapshot = scratch.stats();
        assert_eq!(after_snapshot.snapshot_allocations, 3);
        assert_eq!(after_snapshot.restore_undo_allocations, 0);
        assert_eq!(after_snapshot.mask_undo_allocations, 0);
        assert_eq!(after_snapshot.live_allocations, 3);
        assert!(after_snapshot.live_bytes > 0);
        assert_eq!(after_snapshot.pending_allocations, 0);
        advance(&mut session, &[11, 13])?;
        let before_len = session.current_len();
        let before = identity(&mut session)?;

        let error = {
            let _failure = match failure {
                Some(slot) => cuda::fail_cuda_fixed_restore_at(slot),
                None => cuda::fail_cuda_fixed_completion(false),
            };
            session
                .restore_state_snapshot_at(&snapshot, PROMPT.len())
                .expect_err("injected CUDA restore copy must abort")
        };
        let expected_error = match failure {
            Some(slot) => format!("injected CUDA fixed-state restore failure at slot {slot}"),
            None => "commit CUDA state restore: injected CUDA completion failure".into(),
        };
        assert!(
            error.to_string().contains(&expected_error),
            "initiating CUDA copy error must stay primary: {error:#}"
        );
        assert_eq!(session.current_len(), before_len);
        assert_eq!(
            identity(&mut session)?,
            before,
            "CUDA restore failure {failure:?} published a partial dense/fixed rollback"
        );
        let after_undo = scratch.stats();
        assert_eq!(after_undo.snapshot_allocations, 3);
        assert_eq!(after_undo.restore_undo_allocations, 3);
        assert_eq!(after_undo.mask_undo_allocations, 1);
        assert_eq!(after_undo.live_allocations, 3);
        assert_eq!(after_undo.pending_allocations, 4);
        assert_eq!(after_undo.quarantined_allocations, 0);

        session.restore_state_snapshot_at(&snapshot, PROMPT.len())?;
        assert_eq!(
            identity(&mut session)?.addresses,
            before.addresses,
            "committing CUDA restore must preserve captured binding addresses"
        );
        let after_retry = scratch.stats();
        assert_eq!(after_retry.restore_undo_allocations, 6);
        assert_eq!(after_retry.mask_undo_allocations, 2);
        assert_eq!(after_retry.live_allocations, 3);
        assert_eq!(after_retry.pending_allocations, 8);
        assert_eq!(
            advance(&mut session, &[17])?,
            expected,
            "retry after CUDA restore failure {failure:?} must match a clean session"
        );
        drop(snapshot);
        let retired = scratch.stats();
        assert_eq!(retired.live_allocations, 0);
        assert_eq!(retired.retirement_submissions, 11);
        assert_eq!(retired.pending_allocations, 11);
        assert_eq!(retired.allocated_bytes, retired.retirement_bytes);
        assert_eq!(retired.pending_bytes, retired.retirement_bytes);
        scratch.settle()?;
        let settled = scratch.stats();
        assert_eq!(settled.pending_allocations, 0);
        assert_eq!(settled.pending_bytes, 0);
        assert_eq!(settled.settled_allocations, 11);
        assert_eq!(settled.settled_bytes, settled.retirement_bytes);
        assert_eq!(settled.quarantined_allocations, 0);
        assert_eq!(settled.quarantined_bytes, 0);
    }

    let mut poisoned = build_cuda_recurrent_logits_decoder(16)?;
    let poisoned_identity = NativeLogicalStateIdentity {
        session_id: SessionId::from(41_u64),
        generation: 7,
    };
    let sibling_identity = NativeLogicalStateIdentity {
        session_id: SessionId::from(42_u64),
        generation: 3,
    };
    poisoned.bind_logical_state(poisoned_identity)?;
    let poisoned_scratch = poisoned
        .cuda
        .as_ref()
        .expect("CUDA state")
        .scratch_journal_probe();
    advance(&mut poisoned, &PROMPT)?;
    let snapshot = poisoned.snapshot_recurrent_state()?;
    advance(&mut poisoned, &[11])?;
    let error = {
        let _failure = cuda::fail_cuda_fixed_restore_and_undo_at(1, 0);
        poisoned
            .restore_state_snapshot_at(&snapshot, PROMPT.len())
            .expect_err("undo failure must be surfaced")
    };
    let message = error.to_string();
    assert!(
        message.contains("injected CUDA fixed-state restore failure at slot 1")
            && message.contains("injected CUDA fixed-state undo failure at slot 0")
            && message.contains("session is poisoned"),
        "primary and undo failures must both remain actionable: {error:#}"
    );
    let retry = poisoned
        .decode(&[17], poisoned.current_len())
        .expect_err("a failed undo must block the poisoned physical generation");
    assert!(
        retry
            .to_string()
            .contains("state restore transaction is poisoned")
    );
    assert!(
        format!("{retry:#}").contains("logical session 41 generation 7"),
        "physical poison must retain its exact logical owner: {retry:#}"
    );
    let poisoned_census = poisoned_scratch.stats();
    assert_eq!(poisoned_census.snapshot_allocations, 3);
    assert_eq!(poisoned_census.restore_undo_allocations, 3);
    assert_eq!(poisoned_census.mask_undo_allocations, 1);
    assert_eq!(poisoned_census.live_allocations, 3);
    assert_eq!(poisoned_census.pending_allocations, 4);
    assert_eq!(poisoned_census.quarantined_allocations, 0);
    let mut foreign = build_cuda_recurrent_logits_decoder(16)?;
    foreign.bind_logical_state(poisoned_identity)?;
    let foreign_error = foreign
        .restore_state_snapshot_at(&snapshot, PROMPT.len())
        .expect_err("a foreign decoder instance must reject the snapshot");
    assert!(
        foreign_error
            .to_string()
            .contains("stale or foreign snapshot"),
        "foreign identity refusal must be actionable: {foreign_error:#}"
    );
    poisoned.reset()?;
    poisoned.bind_logical_state(sibling_identity)?;
    let stale = poisoned
        .restore_state_snapshot_at(&snapshot, PROMPT.len())
        .expect_err("a reset must reject the prior physical generation's snapshot");
    assert!(
        stale.to_string().contains("stale or foreign snapshot"),
        "stale generation refusal must be actionable: {stale:#}"
    );
    drop(snapshot);
    let retired = poisoned_scratch.stats();
    assert_eq!(retired.live_allocations, 0);
    assert_eq!(retired.retirement_submissions, 7);
    assert_eq!(retired.pending_allocations, 7);
    assert_eq!(retired.pending_bytes, retired.retirement_bytes);
    eprintln!(
        "CUDA_ROLLBACK_FAILED_SESSION_CENSUS allocations={} bytes={} pending={} \
         pending_bytes={} quarantined={}",
        retired.retirement_submissions,
        retired.retirement_bytes,
        retired.pending_allocations,
        retired.pending_bytes,
        retired.quarantined_allocations
    );
    poisoned_scratch.settle()?;
    let settled = poisoned_scratch.stats();
    assert_eq!(settled.pending_allocations, 0);
    assert_eq!(settled.pending_bytes, 0);
    assert_eq!(settled.settled_allocations, 7);
    assert_eq!(settled.quarantined_allocations, 0);
    let mut clean = build_cuda_recurrent_logits_decoder(16)?;
    assert_eq!(
        poisoned.decode(&[17], 0)?,
        clean.decode(&[17], 0)?,
        "physical recovery must start a byte-clean generation"
    );

    let mut incomplete = build_cuda_recurrent_logits_decoder(16)?;
    advance(&mut incomplete, &PROMPT)?;
    let snapshot = incomplete
        .capture_cuda_turn_checkpoint()?
        .context("CUDA fixture must produce an owner-local checkpoint")?;
    let conditioning = incomplete.capture_conditioning_checkpoint();
    advance(&mut incomplete, &[11])?;
    let before_len = incomplete.current_len();
    let error = {
        let _failure = cuda::fail_cuda_fixed_completion(true);
        incomplete
            .restore_cuda_turn_checkpoint(&snapshot, conditioning)
            .expect_err("unproven undo completion must poison the generation")
    };
    let message = error.to_string();
    assert!(message.contains("commit CUDA state restore: injected CUDA completion failure"));
    assert!(message.contains("undo CUDA state restore: injected CUDA completion failure"));
    assert_eq!(incomplete.current_len(), before_len);
    assert!(
        incomplete
            .decode(&[17], before_len)
            .expect_err("unfenced generation must not be reused")
            .to_string()
            .contains("state restore transaction is poisoned")
    );

    let mut repeated = build_cuda_recurrent_logits_decoder(16)?;
    let repeated_scratch = repeated
        .cuda
        .as_ref()
        .expect("CUDA state")
        .scratch_journal_probe();
    for iteration in 0..64usize {
        repeated.reset()?;
        advance(&mut repeated, &PROMPT)?;
        let snapshot = repeated.snapshot_recurrent_state()?;
        advance(&mut repeated, &[11])?;
        let _failure = cuda::fail_cuda_fixed_restore_at(iteration % 3);
        repeated
            .restore_state_snapshot_at(&snapshot, PROMPT.len())
            .expect_err("every injected restore must fail");
        drop(_failure);
        drop(snapshot);
        let census = repeated_scratch.stats();
        let transactions = u64::try_from(iteration + 1)?;
        assert_eq!(census.snapshot_allocations, transactions * 3);
        assert_eq!(census.restore_undo_allocations, transactions * 3);
        assert_eq!(census.mask_undo_allocations, transactions);
        assert_eq!(census.live_allocations, 0);
        assert_eq!(census.retirement_submissions, transactions * 7);
        assert_eq!(census.pending_allocations, transactions * 7);
        assert_eq!(census.quarantined_allocations, 0);
    }
    let repeated_pending = repeated_scratch.stats();
    assert_eq!(
        repeated_pending.pending_bytes,
        repeated_pending.retirement_bytes
    );
    repeated_scratch.settle()?;
    let repeated_settled = repeated_scratch.stats();
    assert_eq!(repeated_settled.pending_allocations, 0);
    assert_eq!(repeated_settled.pending_bytes, 0);
    assert_eq!(repeated_settled.settled_allocations, 64 * 7);
    assert_eq!(
        repeated_settled.settled_bytes,
        repeated_settled.retirement_bytes
    );
    assert_eq!(repeated_settled.quarantined_allocations, 0);
    eprintln!(
        "CUDA_ROLLBACK_SCRATCH_CENSUS iterations=64 allocations={} bytes={} \
         retirement_submissions={} settled={} pending={} pending_bytes={} quarantined={}",
        repeated_settled.snapshot_allocations
            + repeated_settled.restore_undo_allocations
            + repeated_settled.mask_undo_allocations,
        repeated_settled.allocated_bytes,
        repeated_settled.retirement_submissions,
        repeated_settled.settled_allocations,
        repeated_settled.pending_allocations,
        repeated_settled.pending_bytes,
        repeated_settled.quarantined_allocations
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_compressed_state_group_restore_is_atomic_first_middle_last() -> anyhow::Result<()> {
    #[derive(Debug, PartialEq, Eq)]
    struct StateIdentity {
        logical_len: usize,
        logical_shapes: Vec<Vec<usize>>,
        bytes: Vec<Vec<u8>>,
    }

    fn build() -> anyhow::Result<NativeDecodeSession> {
        let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tiny-deepseek-v4-csa/model.onnx.textproto");
        NativeDecodeSession::load_cuda_kernel_fixture(
            create_cuda_kernel_fixture,
            model,
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len: Some(32),
                metadata_max_len: None,
                graph_capture: Some(false),
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
        )
    }

    fn advance(
        session: &mut NativeDecodeSession,
        tokens: &[TokenId],
    ) -> anyhow::Result<LogitsBatch> {
        let mut logits = LogitsBatch::empty();
        for &token in tokens {
            logits = session.decode(&[token], session.current_len())?;
        }
        Ok(logits)
    }

    fn identity(session: &mut NativeDecodeSession) -> anyhow::Result<StateIdentity> {
        let logical_len = session
            .cuda_kv_debug_stats()
            .context("CUDA debug stats")?
            .logical_len;
        let state = session.cuda.as_mut().context("CUDA decoder state")?;
        let indices = state.snapshot_state_indices().collect::<Vec<_>>();
        let logical_shapes = indices
            .iter()
            .map(|&index| state.bindings[index].logical_shape().to_vec())
            .collect();
        let mut bytes = Vec::with_capacity(indices.len());
        for index in indices {
            bytes.push(state.bindings[index].read_bytes()?);
        }
        Ok(StateIdentity {
            logical_len,
            logical_shapes,
            bytes,
        })
    }

    const PROMPT: [TokenId; 4] = [5, 7, 9, 11];
    for failure_slot in [0usize, 3, 5] {
        let expected = {
            let mut oracle = build()?;
            advance(&mut oracle, &PROMPT)?;
            advance(&mut oracle, &[17])?
        };
        let mut session = build()?;
        advance(&mut session, &PROMPT)?;
        let scratch = session
            .cuda
            .as_ref()
            .context("CUDA state")?
            .scratch_journal_probe();
        let snapshot = session.snapshot_recurrent_state()?;
        assert_eq!(
            snapshot
                .device_scratch
                .as_ref()
                .context("CUDA snapshot")?
                .buffers
                .len(),
            6,
            "three records plus three carries must form one snapshot group"
        );
        advance(&mut session, &[13, 15])?;
        let before = identity(&mut session)?;

        let error = {
            let _failure = cuda::fail_cuda_fixed_restore_at(failure_slot);
            session
                .restore_state_snapshot_at(&snapshot, PROMPT.len())
                .expect_err("injected compressed-state member restore must abort")
        };
        assert!(
            error.to_string().contains(&format!(
                "injected CUDA fixed-state restore failure at slot {failure_slot}"
            )),
            "the exact failed group member must remain actionable: {error:#}"
        );
        assert_eq!(
            identity(&mut session)?,
            before,
            "failure at compressed-state slot {failure_slot} published a partial group"
        );
        let failed = scratch.stats();
        assert_eq!(failed.snapshot_allocations, 6);
        assert_eq!(failed.restore_undo_allocations, 6);
        assert_eq!(failed.mask_undo_allocations, 1);
        assert_eq!(failed.live_allocations, 6);
        assert_eq!(failed.pending_allocations, 7);
        assert_eq!(failed.quarantined_allocations, 0);

        session.restore_state_snapshot_at(&snapshot, PROMPT.len())?;
        assert_eq!(
            advance(&mut session, &[17])?,
            expected,
            "clean retry after compressed-state slot {failure_slot} must match a fresh generation"
        );
        drop(snapshot);
        let retired = scratch.stats();
        assert_eq!(retired.live_allocations, 0);
        assert_eq!(retired.pending_allocations, 20);
        scratch.settle()?;
        let settled = scratch.stats();
        assert_eq!(settled.pending_allocations, 0);
        assert_eq!(settled.pending_bytes, 0);
        assert_eq!(settled.settled_allocations, 20);
        assert_eq!(settled.quarantined_allocations, 0);
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_refuses_noncanonical_record_axes_before_vmm_allocation() -> anyhow::Result<()> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny-deepseek-v4-csa");
    let metadata = nxrt_metadata::load_metadata_from_dir(&dir)?
        .context("CSA fixture metadata must be present")?;
    let mut io = metadata
        .decoder_io()
        .context("canonical decoder ABI")?
        .clone();
    for group in &mut io.state_groups {
        if group.kind == StateKind::CompressedAttention
            && matches!(group.update, Some(StateUpdate::Append))
        {
            group.sequence_axis = Some(0);
            for port in &mut group.ports {
                port.batch_axis = Some(1);
            }
        }
    }

    nxrt_cuda_memory::vmm_allocator::reset_global_vmm_stats();
    let error = match NativeDecodeSession::load_with_cuda_options_and_io_spec(
        dir.join("model.onnx.textproto"),
        NativeDecodeDevice::Cuda { index: Some(0) },
        NativeDecodeCudaOptions {
            decode_batch: None,
            kv_max_len: Some(32),
            metadata_max_len: None,
            graph_capture: Some(false),
            weight_offload_enabled: None,
            weight_offload_stable_va: None,
        },
        Some(&io),
    ) {
        Ok(_) => panic!("the CUDA CSA operator ABI must not guess swapped state axes"),
        Err(error) => error,
    };
    assert!(
        error
            .downcast_ref::<CompressedStateLoadRefusal>()
            .is_some_and(|reason| matches!(
                reason,
                CompressedStateLoadRefusal::InvalidRecordLayout(message)
                    if message.contains("sequence_axis 1")
            )),
        "axis refusal must remain typed and actionable: {error:#}"
    );
    assert_eq!(
        nxrt_cuda_memory::vmm_allocator::global_vmm_stats(),
        Default::default(),
        "invalid record axes must fail before any VMM state allocation"
    );
    Ok(())
}

#[test]
fn native_decode_advances_kv_and_rewinds() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load decoder");
    let logits = session.decode(&[1, 2, 3], 0).expect("prefill");
    assert_eq!(logits.len(), 3);
    assert_eq!(logits[0].len(), 1);
    assert_eq!(session.current_len(), 3);

    let logits = session.decode(&[4], 3).expect("decode");
    assert_eq!(logits.len(), 1);
    assert_eq!(logits[0].len(), 1);
    assert_eq!(session.current_len(), 4);

    session.rewind(2).expect("rewind");
    assert_eq!(session.current_len(), 2);
    session.decode(&[5], 2).expect("decode after rewind");
    assert_eq!(session.current_len(), 3);
}

#[test]
fn native_target_step_preserves_token_driven_binding() {
    let mut session = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(false),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("load token target");
    assert!(session.step_inputs.iter().any(|binding| {
        binding.name == "input_ids" && binding.source == NativeStepInputSource::TokenIds
    }));
    assert!(
        !session
            .step_inputs
            .iter_mut()
            .any(|binding| binding.source == NativeStepInputSource::Routed)
    );

    let logits = session.decode(&[3, 5], 0).expect("token target step");
    assert_eq!(
        logits,
        LogitsBatch::from_host_rows(vec![vec![3.0], vec![5.0]])
    );
}
