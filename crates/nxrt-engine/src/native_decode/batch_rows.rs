use super::*;

impl NativeDecodeSession {
    /// Batch-N greedy decode step (stage 2b-impl-4, #750). Steps the pinned
    /// `batch` sequences together — one token per sequence — and returns the
    /// `batch` selected token ids. Requires a CUDA decode session pinned at the
    /// same batch extent (via `NXRT_NATIVE_DECODE_BATCH`) whose logits
    /// binding supports the device-argmax fast path; otherwise it errors. This is
    /// the reachable batch-N exercise seam (the single-sequence generation driver
    /// is unchanged and stays the batch-1 byte-identity reference); it is used by
    /// the batch measurement harness in `profile_native`.
    pub fn decode_greedy_batch(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        if past_len != self.current_len {
            bail!(
                "native batch decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        if self.cuda.is_none() {
            bail!("native batch greedy decode requires a CUDA decode session");
        }
        self.decode_cuda_greedy_batch(token_ids, past_len)
    }

    /// Ragged batch-N greedy decode step (stage 3a, #750). Steps the pinned
    /// `batch` sequences together where row `r` sits at its own logical length
    /// `past_lens[r]` and advances only if `advances[r]`. Returns the `batch`
    /// selected token ids. This is the ragged generalization of
    /// [`Self::decode_greedy_batch`]: per-row attention-mask window, per-row
    /// `position_ids`, and a per-row logical length, so genuinely
    /// different-length requests can share one fused forward (the geometry a
    /// continuous batcher needs). Like the uniform entry point it requires a CUDA
    /// decode session pinned at the same batch extent whose logits binding
    /// supports the device-argmax fast path. The single-sequence generation
    /// driver is unchanged and stays the batch-1 byte-identity reference; this is
    /// exercised by `profile_native --ragged-solo-equivalence-prompts`.
    pub fn decode_greedy_batch_ragged(
        &mut self,
        token_ids: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<Vec<TokenId>> {
        if self.cuda.is_none() {
            bail!("native ragged batch greedy decode requires a CUDA decode session");
        }
        self.decode_cuda_greedy_batch_ragged(token_ids, past_lens, advances)
    }

    /// Host-logits ragged batch-N step (stage 3b, #750). Same per-row geometry as
    /// [`Self::decode_greedy_batch_ragged`], but returns host `[batch][vocab]`
    /// logits (one row per batch slot) plus the D2H cost of reading them, instead
    /// of device-argmax token ids. This is the sampler seam a continuous-batch
    /// manager consumes when a real (non-greedy) sampler is attached; the
    /// device-argmax fast path stays the default for greedy decode. Requires a
    /// CUDA decode session pinned at the same batch extent whose logits binding
    /// supports the device-argmax fast path (used for the capture-error latch
    /// read that guards the logits before consumption).
    pub fn decode_greedy_batch_ragged_logits(
        &mut self,
        token_ids: &[TokenId],
        past_lens: &[usize],
        advances: &[bool],
    ) -> anyhow::Result<RaggedLogitsStep> {
        if self.cuda.is_none() {
            bail!("native ragged batch host-logits decode requires a CUDA decode session");
        }
        self.decode_cuda_greedy_batch_ragged_logits(token_ids, past_lens, advances)
    }

    /// Retire batch row `row` mid-flight (stage 3b, #750): mark its slot inactive
    /// so it is no longer stepped and may be recycled by
    /// [`Self::assign_batch_row`]. Host-side only — the captured decode graph and
    /// every peer row are untouched.
    pub fn deactivate_batch_row(&mut self, row: usize) -> anyhow::Result<()> {
        self.cuda
            .as_mut()
            .context("native batch row deactivate requires a CUDA decode session")?
            .deactivate_row(row)
    }

    /// Admit a fresh sequence into batch row `row` mid-flight (stage 3b, #750):
    /// reset that row's cursor to 0 and wipe its mask window so no state leaks
    /// from the previous occupant, then mark it active. Peers keep their lengths,
    /// KV, mask and captured graph — this mutates exactly one row between steps.
    pub fn assign_batch_row(&mut self, row: usize) -> anyhow::Result<()> {
        self.cuda
            .as_mut()
            .context("native batch row assign requires a CUDA decode session")?
            .assign_row(row)
    }

    /// Active batch rows in ascending order (stage 3b, #750).
    pub fn active_batch_rows(&self) -> Vec<usize> {
        self.cuda
            .as_ref()
            .map(DecodeCudaState::active_rows)
            .unwrap_or_default()
    }

    /// Current logical length of batch row `row` (stage 3b, #750).
    pub fn batch_row_len(&self, row: usize) -> anyhow::Result<usize> {
        self.cuda
            .as_ref()
            .context("native batch row length requires a CUDA decode session")?
            .row_len(row)
    }

    pub fn batch_row_is_active(&self, row: usize) -> anyhow::Result<bool> {
        self.cuda
            .as_ref()
            .context("native batch row activity requires a CUDA decode session")?
            .row_is_active(row)
    }

    pub fn snapshot_batch_row_supported(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(DecodeCudaState::supports_row_transactions)
    }

    pub fn restore_batch_row(
        &mut self,
        row: usize,
        target_len: usize,
        active: bool,
    ) -> anyhow::Result<()> {
        self.cuda
            .as_mut()
            .context("native batch row restore requires a CUDA decode session")?
            .restore_row(row, target_len, active)
    }

    /// The pinned persistent-decode batch extent (1 unless
    /// `NXRT_NATIVE_DECODE_BATCH` requested batch-N and a CUDA session was
    /// built). Lets a harness confirm the session actually bound the batch grid.
    pub fn native_decode_batch(&self) -> usize {
        self.cuda.as_ref().map(DecodeCudaState::batch).unwrap_or(1)
    }

    /// The hard physical KV capacity (`max_len`) of the persistent CUDA decode
    /// bindings, if a CUDA decode session is bound. This is the ceiling a
    /// continuous-batch manager clamps per-request context limits to. `None` when
    /// there is no CUDA session (the batched path is unavailable anyway).
    pub fn batch_kv_max_len(&self) -> Option<usize> {
        self.cuda.as_ref().map(DecodeCudaState::hard_max_len)
    }
}
