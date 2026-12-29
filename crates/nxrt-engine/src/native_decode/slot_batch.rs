//! Zero-copy multi-slot state containers and `O(1)` swap primitives for
//! host/plugin/Metal interleaved continuous batching on [`NativeDecodeSession`].

use super::NativeDecodeSession;
use super::past_state::NativePastMap;

/// Owned physical state for one concurrent slot in a
/// `NativeSlotBatchedDecodeSession` (KV cache + GDN recurrent + Conv + PLE +
/// QSA compressed records/carries).
///
/// Switching the active slot on [`NativeDecodeSession`] is an `O(1)` pointer
/// swap (`std::mem::swap`), preserving Metal UMA shared buffers with zero
/// tensor copies or buffer re-imports.
pub(crate) struct NativeSlotState {
    past: NativePastMap,
    snapshot_funding: Option<super::NativeSnapshotFundingOwner>,
    current_len: usize,
    kv_dirty_rows: usize,
    active: bool,
}

impl NativeSlotState {
    pub(crate) fn empty() -> Self {
        Self {
            past: NativePastMap::empty(),
            snapshot_funding: None,
            current_len: 0,
            kv_dirty_rows: usize::MAX,
            active: false,
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    pub(crate) fn current_len(&self) -> usize {
        self.current_len
    }

    pub(crate) fn assign(&mut self) {
        *self = Self {
            active: true,
            ..Self::empty()
        };
    }

    pub(crate) fn deactivate(&mut self) {
        *self = Self::empty();
    }

    // A restored map can outlive its radix entry. Its payload grant must
    // follow the tensors on both sides of every swap, including unwind.
    fn swap_with(&mut self, session: &mut NativeDecodeSession) {
        std::mem::swap(&mut session.past, &mut self.past);
        std::mem::swap(&mut session.snapshot_funding, &mut self.snapshot_funding);
        std::mem::swap(&mut session.current_len, &mut self.current_len);
        std::mem::swap(&mut session.kv_dirty_rows, &mut self.kv_dirty_rows);
        session.last_conditioning = None;
    }
}

impl NativeDecodeSession {
    /// Maximum concurrent sequences supported via multi-slot interleaved
    /// continuous batching on non-CUDA (CPU / Drift Metal / hybrid GDN+QSA)
    /// decoders. Returns `1` unless the caller explicitly requested
    /// `native_decode_batch >= 2` (e.g., via `--max-batch N`) and the executor
    /// holds no mutable graph-kernel node state that slots would alias.
    pub(crate) fn slot_continuous_batch_limit(&self) -> usize {
        if self.requested_slot_batch >= 2
            && self.cuda.is_none()
            && self.supports_past_snapshots()
            && self.cpu_kv.is_none()
            && self.conditioning_identity.is_none()
        {
            self.requested_slot_batch
        } else {
            1
        }
    }

    /// Expose the configured execution limit before the manager selects
    /// a row. The shared decoder may currently hold another slot's cursor.
    pub(crate) fn slot_prefill_boundary(&self, slot: &NativeSlotState) -> Option<usize> {
        let cap = self.prefill_chunk_size.map(|n| n.get()).or_else(|| {
            if !self.has_plugin_fused {
                return None;
            }
            super::plugin_prefill_cap(
                super::plugin_prefill_scratch_cap(
                    self.has_sparse_indexed_attention,
                    self.fixed_attention_context,
                ),
                self.interactive_prefill_chunk_cap,
            )
        })?;
        slot.current_len().checked_add(cap)
    }

    /// Maximum context length enforced for multi-slot continuous batching.
    pub(crate) fn slot_batch_max_len(&self) -> usize {
        self.fixed_attention_context.unwrap_or(1_048_576)
    }

    /// Execute `f` with `slot`'s `NativePastMap` and cursor swapped into `self`
    /// in `O(1)`, unconditionally swapping the updated state back into `slot`
    /// via an unwind-safe guard even if `f` returns an error or panics.
    pub(crate) fn with_slot_state<T>(
        &mut self,
        slot: &mut NativeSlotState,
        f: impl FnOnce(&mut Self) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        struct SlotSwapGuard<'a> {
            session: &'a mut NativeDecodeSession,
            slot: &'a mut NativeSlotState,
        }
        impl Drop for SlotSwapGuard<'_> {
            fn drop(&mut self) {
                self.session.release_step_transient_buffers();
                self.slot.swap_with(self.session);
                if std::thread::panicking() {
                    // An unwinding forward may have left the swapped-in past
                    // map partially moved or torn; invalidate the affected slot
                    // and reset the shared decoder so neither holds a broken
                    // boundary if the caller catches the unwind.
                    self.slot.deactivate();
                    let _ = self.session.reset();
                }
            }
        }

        self.release_step_transient_buffers();
        slot.swap_with(self);
        let guard = SlotSwapGuard {
            session: self,
            slot,
        };
        f(guard.session)
    }

    /// Clone a slot's state for atomic row-turn rollback (`snapshot_row`).
    pub(crate) fn clone_slot_state(
        &self,
        slot: &NativeSlotState,
    ) -> anyhow::Result<NativeSlotState> {
        slot.past.require_host_completion()?;
        let past = slot
            .past
            .clone_admitted(self.semantic_payload_scope.as_ref())?;
        Ok(NativeSlotState {
            past,
            snapshot_funding: slot.snapshot_funding.clone(),
            current_len: slot.current_len,
            kv_dirty_rows: slot.kv_dirty_rows,
            active: slot.active,
        })
    }
}
