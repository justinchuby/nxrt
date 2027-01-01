#[cfg(feature = "native-cuda")]
use super::*;

/// Regression for the first-bad-commit #682 (`9fd7ee56`): `DecodeCudaState::new`
/// computed `full_mask_bytes = batch × capacity.max_len × size_of::<i64>()`
/// unconditionally. For a model with no `max_sequence_length` metadata,
/// `capacity.max_len` is `usize::MAX` (the intended "unbounded until growth
/// fails" sentinel), so that product overflowed and aborted construction with
/// `full CUDA mask reservation size overflow` — even on the non-VMM path, whose
/// mask binding never uses the full-reservation extent at all. The fix computes
/// `full_mask_bytes` only inside the `kv_commits_on_demand` (VMM) branch that
/// consumes it. This test drives the real construction and goes RED (with that
/// exact overflow error) if the computation is hoisted back out of the branch.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_decoder_constructs_with_unbounded_metadata_less_capacity() -> anyhow::Result<()> {
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    let session = build_cuda_decoder_unbounded().context(
        "native CUDA decoder must construct on the non-VMM path when the KV capacity is \
         unbounded (a model with no max_sequence_length metadata)",
    )?;

    let state = session.cuda.as_ref().expect("CUDA decode state");
    // The unbounded sentinel must survive into the resolved capacity — this is
    // the value whose reservation multiply overflowed before the fix.
    assert_eq!(
        state.capacity.max_len,
        usize::MAX,
        "a metadata-less model must keep the unbounded-until-growth-fails sentinel"
    );
    // The mask binding still exists and is the non-VMM full `[1, max_len]`
    // allocation (bindings[0] is the attention mask island).
    assert!(
        !state.bindings.is_empty(),
        "the attention-mask binding must be constructed"
    );
    Ok(())
}

/// Regression for issue #1266: the **VMM** half of the metadata-less overflow
/// that #1264 deliberately left unfixed.
///
/// On the VMM path `DecodeCudaState::new` reserves the
/// full logical mask island (`batch × capacity.max_len × i64`) and the full KV
/// extent (`full_vmm_kv_allocation_bytes(..., capacity.max_len)`) up front. For
/// a model with no `max_sequence_length` metadata `capacity.max_len` is
/// `usize::MAX`, so — unlike the non-VMM path where the value is dead — these
/// reservation multiplies are *live* and overflow, aborting construction with
/// `full CUDA mask reservation size overflow` / `full VMM-backed CUDA KV
/// reservation size overflow`.
///
/// The fix resolves the `usize::MAX` sentinel to a concrete device-memory bound
/// (`device_free / bytes_per_token`) *only for the VMM reservation* — the
/// reservation is virtual-only, so an over-large-but-finite bound is nearly
/// free, and growth still fails at the same physical ceiling. The sentinel
/// itself is left intact (asserted below), so the non-VMM grow-until-OOM
/// contract is unchanged.
///
/// This test goes RED (with the overflow above) if the bound resolution is
/// removed and `capacity.max_len` is fed to the reservations again. The
/// `kv_commits_on_demand()` assertion guarantees the test really is on the VMM
/// path — without it a silent fall back to the eager path would make the test
/// prove nothing.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_vmm_decoder_constructs_with_unbounded_metadata_less_capacity() -> anyhow::Result<()>
{
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }
    let _guard = env_lock()
        .lock()
        .expect("CUDA smoke env mutex should not be poisoned");

    // VMM on (commit-on-demand path), and crucially NO NXRT_CUDA_KV_MAX_LEN
    // and no model metadata, so `resolve_cuda_kv_capacity` keeps the unbounded
    // `usize::MAX` sentinel and the VMM reservation is the live overflow site.

    let session = build_cuda_decoder_unbounded().context(
        "native CUDA decoder must construct on the VMM path when the KV capacity is \
         unbounded (a model with no max_sequence_length metadata): the reservation must \
         resolve the usize::MAX sentinel to a concrete device-memory bound instead of \
         overflowing",
    )?;

    let state = session.cuda.as_ref().expect("CUDA decode state");
    assert!(
        state.kv_commits_on_demand(),
        "the decoder must use the VMM commit-on-demand path; \
         otherwise this test does not exercise the VMM reservation at all"
    );
    // The unbounded sentinel is intended design and must survive untouched: the
    // fix resolves a concrete bound only locally for the VMM reservation.
    assert_eq!(
        state.capacity.max_len,
        usize::MAX,
        "a metadata-less model must keep the unbounded-until-growth-fails sentinel; \
         the fix must not rewrite capacity.max_len"
    );
    assert!(
        !state.bindings.is_empty(),
        "the attention-mask binding must be constructed on the VMM path"
    );
    Ok(())
}

/// Regression guard for the native-CUDA session-reuse corruption bug: a reused
/// `NativeDecodeSession` must re-zero fixed recurrent/conv state on `reset()`,
/// so generation #2 starts from the declared `init: zeros` — not generation #1's
/// terminal state. Before the fix, `rewind(0)` left the recurrent binding stale
/// and the second decode sequence produced different logits (non-deterministic
/// degenerate output on hybrid LinearAttention models). This test is
/// non-vacuous: the logits are a direct function of the incoming recurrent
/// state, so a stale state changes the asserted values.
#[cfg(feature = "native-cuda")]
#[test]
fn native_cuda_reused_session_rezeros_recurrent_state() -> anyhow::Result<()> {
    if std::env::var_os("NXRT_RUN_CUDA_SMOKE").is_none() {
        eprintln!("skipping CUDA smoke; set NXRT_RUN_CUDA_SMOKE=1 to run");
        return Ok(());
    }

    const TOKENS: [TokenId; 3] = [5, 7, 9];
    let mut session = build_cuda_recurrent_logits_decoder(16)?;

    let run_once = |session: &mut NativeDecodeSession| -> anyhow::Result<Vec<f32>> {
        session.reset()?;
        let mut logits = Vec::new();
        for (position, token) in TOKENS.iter().enumerate() {
            let step = session.decode(&[*token], position)?;
            logits.push(step[0][0]);
        }
        Ok(logits)
    };

    let first = run_once(&mut session)?;
    // The incoming recurrent state accumulates the decoded token ids, so the
    // per-step logits form a strictly growing sequence — proving the state does
    // flow into the logits (guards against a vacuous test).
    assert_eq!(
        first[0], 0.0,
        "generation must start from zeroed recurrent state"
    );
    assert!(
        first[1] > first[0] && first[2] > first[1],
        "recurrent state must accumulate into logits: {first:?}"
    );

    let second = run_once(&mut session)?;
    assert_eq!(
        first, second,
        "reused session must re-zero recurrent state on reset(): gen#1 {first:?} != gen#2 {second:?}"
    );
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_empty_rewind_checkpoint_restores_zero_fixed_state() -> anyhow::Result<()> {
    let mut native = build_cuda_recurrent_logits_decoder(16)?;
    let owner = NativeLogicalStateIdentity {
        session_id: SessionId::from(42_u64),
        generation: 1,
    };
    native.bind_logical_state(owner)?;
    native.decode(&[5], 0)?;
    let fixed = native
        .cuda
        .as_ref()
        .unwrap()
        .fixed_state_binding_range
        .start;
    let bytes = |native: &mut NativeDecodeSession| -> anyhow::Result<Vec<u8>> {
        Ok(native.cuda.as_mut().unwrap().bindings[fixed].read_bytes()?)
    };
    assert!(bytes(&mut native)?.iter().any(|&byte| byte != 0));
    native.rewind(0)?;
    let checkpoint = native
        .capture_cuda_turn_checkpoint()?
        .context("stock CUDA checkpoint")?;
    let conditioning = native.capture_conditioning_checkpoint();
    native.decode(&[7], 0)?;
    native.restore_cuda_turn_checkpoint(&checkpoint, conditioning)?;
    native.ensure_logical_state(owner)?;
    assert_eq!(native.current_len(), 0);
    assert!(bytes(&mut native)?.iter().all(|&byte| byte == 0));
    let retry = native.decode(&[9], 0)?;
    let mut fresh = build_cuda_recurrent_logits_decoder(16)?;
    let expected = fresh.decode(&[9], 0)?;
    let bits = |batch: LogitsBatch| {
        batch
            .iter()
            .flat_map(|row| row.iter().map(|value| value.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(retry), bits(expected));
    Ok(())
}

#[cfg(feature = "native-cuda")]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires a CUDA device; enable gpu-tests to execute"
)]
#[test]
fn native_cuda_independent_checkpoint_restores_overwritten_kv_in_place() -> anyhow::Result<()> {
    let mut native = build_cuda_recurrent_logits_decoder(16)?;
    let identity = NativeLogicalStateIdentity {
        session_id: SessionId::from(41_u64),
        generation: 1,
    };
    native.bind_logical_state(identity)?;
    // Allocate the decoder's bucket before either checkpoint.
    for (position, token) in [5, 7, 9].into_iter().enumerate() {
        native.decode(&[token], position)?;
    }
    let kv = native.cuda.as_ref().unwrap().kv_binding_range.start;
    let ptr = native.cuda.as_ref().unwrap().bindings[kv].device_ptr();
    let bytes = |native: &mut NativeDecodeSession| -> anyhow::Result<Vec<u8>> {
        Ok(native.cuda.as_mut().unwrap().bindings[kv].read_bytes_range(0, 4)?)
    };
    let write = |native: &mut NativeDecodeSession, value: f32| -> anyhow::Result<()> {
        native.cuda.as_mut().unwrap().bindings[kv].write_bytes(0, &value.to_ne_bytes())?;
        Ok(())
    };
    write(&mut native, 1.0)?;
    let earlier = native.capture_cuda_session_boundary(identity)?;
    native.decode(&[11], 3)?;
    write(&mut native, 2.0)?;
    let later = native.capture_cuda_session_boundary(identity)?;
    for (checkpoint, len, value) in [(&earlier, 3, 1.0_f32), (&later, 4, 2.0), (&earlier, 3, 1.0)] {
        native.restore_cuda_session_boundary(identity, checkpoint)?;
        assert_eq!(native.current_len(), len);
        assert_eq!(bytes(&mut native)?, value.to_ne_bytes());
        assert_eq!(native.cuda.as_ref().unwrap().bindings[kv].device_ptr(), ptr);
    }
    {
        let _failure = cuda::fail_cuda_fixed_completion(false);
        assert!(
            native
                .restore_cuda_session_boundary(identity, &later)
                .is_err()
        );
    }
    assert_eq!(native.current_len(), 3);
    assert_eq!(bytes(&mut native)?, 1.0_f32.to_ne_bytes());
    Ok(())
}
