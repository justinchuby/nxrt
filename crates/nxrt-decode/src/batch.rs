//! Row ownership, checkpointing and sampling contracts for continuous batching.
use nxrt_ir::sample_logits::DeviceSampleParams;
use nxrt_model_io::{DataType, ModelIoError, Result, Value};

/// Read one vocabulary from a packed host tensor without cloning other rows.
pub fn row_logits(logits: &Value, row: usize, seq_index: usize) -> Result<Vec<f32>> {
    let invalid = || {
        ModelIoError::InvalidArgument(format!(
            "expected a Float32 [B, S, V] tensor containing row {row}, sequence {seq_index}, got {:?} {:?}",
            logits.dtype(),
            logits.shape()
        ))
    };
    let &[batch, seq_len, vocab] = logits.shape() else {
        return Err(invalid());
    };
    let [Ok(batch), Ok(seq_len), Ok(vocab)] = [batch, seq_len, vocab].map(usize::try_from) else {
        return Err(invalid());
    };
    if logits.dtype() != DataType::Float32 || row >= batch || seq_index >= seq_len || vocab == 0 {
        return Err(invalid());
    }
    let start = row
        .checked_mul(seq_len)
        .and_then(|n| n.checked_add(seq_index))
        .and_then(|n| n.checked_mul(vocab))
        .ok_or_else(invalid)?;
    let end = start.checked_add(vocab).ok_or_else(invalid)?;
    Ok(logits
        .as_slice_f32()?
        .get(start..end)
        .ok_or_else(invalid)?
        .to_vec())
}

/// Logits produced by one batched decode step, in a form every backend can
/// return without an extra per-step copy of the ~`[B, vocab]` logits.
///
/// Keep packed host tensors, pre-demultiplexed rows and device handles in their
/// original storage until a consumer requests a specific row.
pub enum BatchStepLogits {
    /// Host `[B, 1, vocab]` logits, indexed as the producing call documents
    /// (`step_select`: physical-row; `step_active`: active-row order).
    HostTensor(Value),
    /// Pre-demuxed per-row host logits in the same index order the producing
    /// call documents. `None` marks a row already taken by [`take_row`].
    ///
    /// [`take_row`]: BatchStepLogits::take_row
    HostRows(Vec<Option<Vec<f32>>>),
    /// Logits that are still resident in device memory for this step. Instead of
    /// eagerly copying the whole `[B, vocab]` batch to the host, the manager
    /// routes each row through [`DeviceRowLogits`]: device-portable rows are
    /// sampled entirely on the device (only a 4-byte token id crosses the bus)
    /// and only the rows that genuinely need the full vocabulary — history
    /// dependent processors, logprobs — are copied to the host on demand. This
    /// is the seam that lets a mixed batch pay `(host-required rows) x vocab x 4`
    /// bytes instead of `(all rows) x vocab x 4`.
    Device(Box<dyn DeviceRowLogits>),
}

/// One decode step's logits, still resident in device memory, exposing per-row
/// device selection.
///
/// A continuous-batch manager consults this to route each row independently:
/// [`Self::sample_row`] selects a token entirely on the device (copying back
/// only the 4-byte token id) for device-portable rows, while
/// [`Self::copy_row_to_host`] copies one row's full `[vocab]` logits to the host
/// for the rows that need host-side processors or logprobs. This mirrors the
/// single-row CUDA sampling shape already used by the
/// captured-decode fast path, lifted to the batched seam.
pub trait DeviceRowLogits: Send {
    /// Number of rows carried by this step's buffer.
    fn rows(&self) -> usize;
    /// Vocabulary length of each row.
    fn vocab(&self) -> usize;
    /// Select one token id for `row` entirely on the device, applying `params`.
    /// Only the 4-byte token id is copied back to the host.
    fn sample_row(&mut self, row: usize, params: &DeviceSampleParams) -> Result<u32>;
    /// Copy `row`'s full `[vocab]` logits to the host. Paid only for rows that
    /// need the whole vocabulary host-side.
    fn copy_row_to_host(&mut self, row: usize) -> Result<Vec<f32>>;
}

impl BatchStepLogits {
    /// Take one row's `[vocab]` logits out of the step.
    ///
    /// A packed tensor copies only the requested vocabulary. A pre-split
    /// row transfers ownership and cannot be taken twice.
    pub fn take_row(&mut self, row: usize, seq_index: usize) -> Result<Vec<f32>> {
        match self {
            BatchStepLogits::HostTensor(value) => row_logits(value, row, seq_index),
            BatchStepLogits::HostRows(rows) => {
                rows.get_mut(row).and_then(Option::take).ok_or_else(|| {
                    ModelIoError::InvalidArgument(format!(
                        "batch step logits row {row} already taken or out of range \
                         (have {} rows)",
                        rows.len()
                    ))
                })
            }
            BatchStepLogits::Device(device) => device.copy_row_to_host(row),
        }
    }
}

/// Owned admission-time baseline for one positional decode row.
///
/// The portable fields describe logical residency and activity. A backend with
/// additional mutable row-owned participants attaches an opaque owned state
/// value and restores it through the same trait that created the snapshot.
pub struct BatchedRowSnapshot {
    row: usize,
    logical_len: usize,
    active: bool,
    backend_state: Option<Box<dyn std::any::Any>>,
}

impl std::fmt::Debug for BatchedRowSnapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BatchedRowSnapshot")
            .field("row", &self.row)
            .field("logical_len", &self.logical_len)
            .field("active", &self.active)
            .field("has_backend_state", &self.backend_state.is_some())
            .finish()
    }
}

impl BatchedRowSnapshot {
    /// Build a row baseline whose complete backend state is represented by its
    /// logical residency and activity.
    pub fn new(row: usize, logical_len: usize, active: bool) -> Self {
        Self {
            row,
            logical_len,
            active,
            backend_state: None,
        }
    }

    /// Attach an owned backend-private participant to the portable row
    /// baseline. Restore implementations downcast this only to the exact type
    /// their snapshot implementation created.
    pub fn with_backend_state<T: 'static>(
        row: usize,
        logical_len: usize,
        active: bool,
        state: T,
    ) -> Self {
        Self {
            row,
            logical_len,
            active,
            backend_state: Some(Box::new(state)),
        }
    }

    /// Positional row this snapshot belongs to.
    pub fn row(&self) -> usize {
        self.row
    }

    /// Committed logical cache length captured at admission.
    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    /// Whether the row participated in shared forwards at admission.
    pub fn active(&self) -> bool {
        self.active
    }

    /// Borrow a backend-private snapshot participant by its exact type.
    pub fn backend_state<T: 'static>(&self) -> Option<&T> {
        self.backend_state.as_ref()?.downcast_ref()
    }

    /// Refuse accidental restoration into a different positional row.
    pub fn validate_row(&self, row: usize) -> Result<()> {
        if self.row != row {
            return Err(ModelIoError::InvalidArgument(format!(
                "batched row snapshot belongs to row {}, not requested row {row}",
                self.row
            )));
        }
        Ok(())
    }
}

/// Publication detached from a retired row, borrowing the backend until
/// the manager commits or discards the candidate.
pub type RowPublication<'a> = Box<dyn FnOnce() + 'a>;

/// KV-representation-agnostic operations a continuous-batch manager needs from a
/// batched decode session.
///
/// Logits returned by `step_select`/`step_active` are per-row `Float32 [vocab]`
/// rows carried by [`BatchStepLogits`]; `step_select` indexes them by physical
/// batch slot, while `step_active` indexes them by active row in
/// [`Self::active_rows`] order.
pub trait BatchedDecodeSession<'a> {
    /// Fixed number of physical batch rows.
    fn batch_size(&self) -> usize;
    /// Maximum logical KV length (buffer capacity in tokens).
    fn max_len(&self) -> usize;
    /// Current logical token length of a row.
    fn row_len(&self, row: usize) -> Result<usize>;
    /// Active logical rows in the order `step_active` logits are returned.
    fn active_rows(&self) -> Vec<usize>;
    /// Mark a row inactive (its slot may be recycled by `assign_row`).
    fn deactivate_row(&mut self, row: usize) -> Result<()>;
    /// Reset a row's cursor to zero and mark it active for a new sequence.
    fn assign_row(&mut self, row: usize) -> Result<()>;
    /// Capture every backend-owned mutable participant for one admitted row
    /// before its first mutation. A backend that cannot restore all such state
    /// must fail here so the caller can decline shared batching before the turn
    /// starts.
    fn snapshot_row(&mut self, row: usize) -> Result<BatchedRowSnapshot>;
    /// Restore exactly one row to a snapshot produced by [`Self::snapshot_row`].
    /// Healthy sibling rows must remain untouched.
    fn restore_row(&mut self, row: usize, snapshot: &BatchedRowSnapshot) -> Result<()>;
    /// Advance one token for rows where `advance_rows[row]` is true and the row
    /// is active, returning physical-row-indexed `[vocab]` logits per slot.
    fn step_select(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
        advance_rows: &[bool],
    ) -> Result<BatchStepLogits>;
    /// Advance one token for every active row, returning `[vocab]` logits per
    /// active row ordered by [`Self::active_rows`].
    fn step_active(
        &mut self,
        next_token_ids: &[i64],
        position_ids: &[i64],
    ) -> Result<BatchStepLogits>;
    /// Cumulative device→host logits transfer cost, for backends that read the
    /// logits back to the host each step (the native host-logits seam). The ORT
    /// backends keep logits host-side already and report `None`, so a caller can
    /// tell the manager's honest D2H cost from a backend that pays none.
    fn logits_d2h_stats(&self) -> Option<LogitsD2hStats> {
        None
    }
    /// Whether this batched session supports multi-token chunked prefill per
    /// row (allowing [`ContinuousBatchManager`] to interleave chunked prefill
    /// with active decode steps under decode-repay pacing instead of feeding
    /// prompts one token per step).
    fn supports_chunked_prefill(&self) -> bool {
        false
    }
    /// Whether chunked rows execute independently, including on failure.
    /// A backend returning true accepts one-token `prefill_row_chunk` calls
    /// and guarantees a failed row read, prefix restore or forward leaves
    /// sibling state valid. The manager can then finish those siblings and
    /// restore only the failed rows. Keep false for a shared failure domain.
    fn interleaves_independent_rows(&self) -> bool {
        false
    }
    /// Attempt to restore a cached prefix checkpoint (e.g., from a tiered
    /// RAM+SSD prefix block store) into an empty newly assigned `row`,
    /// returning the number of restored prefix tokens (`0` on miss).
    /// A host-assigned scope partitions both lookup and later publication.
    /// None is a separate partition. If the backend cannot honor a scope,
    /// skip reuse and publication for that request. An optional prefix
    /// length requests an exact checkpoint before the final logits row.
    /// Without it the backend can still reuse a committed checkpoint.
    fn try_restore_prefix_for_row(
        &mut self,
        _row: usize,
        _prompt_tokens: &[u32],
        _scope: Option<&[u8; 32]>,
        _semantic_prefix_len: Option<usize>,
    ) -> Result<usize> {
        Ok(0)
    }
    /// Optional absolute row position at which to end a prefill forward.
    /// The manager still applies its own pacing cap and requests logits only
    /// at the end of the prompt. No extra forward runs inside a chunk.
    fn prefill_boundary(&self, _row: usize) -> Option<usize> {
        None
    }
    /// Deactivate a successfully finished row and detach its optional
    /// publication. The manager calls it once after successful commit.
    /// Dropping it discards the candidate. Aborts use ordinary deactivation.
    fn finish_row(&mut self, row: usize) -> Result<Option<RowPublication<'_>>> {
        self.deactivate_row(row)?;
        Ok(None)
    }
    /// Advance `row` by a multi-token prefill chunk `token_ids` starting at
    /// `start_pos`. When `want_logits` is true, returns the final token's
    /// `[vocab]` FP32 logits row; otherwise returns `Ok(None)`.
    fn prefill_row_chunk(
        &mut self,
        _row: usize,
        _token_ids: &[i64],
        _start_pos: usize,
        _want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        Err(ModelIoError::InvalidArgument(
            "chunked prefill is not supported by this batched decode backend".to_string(),
        ))
    }
}

/// Cumulative device→host logits transfer cost reported by a batched decode
/// backend that round-trips logits to the host each step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LogitsD2hStats {
    /// Total bytes transferred device→host for full per-row vocabularies. On the
    /// native host-logits seam this is every row every step; under the batched
    /// per-row router it is only the rows that needed the whole vocabulary
    /// (`host-required rows x vocab x 4`).
    pub bytes: u128,
    /// Total wall time of those transfers.
    pub time: std::time::Duration,
    /// Number of steps that performed a logits read.
    pub steps: u64,
    /// Rows whose full vocabulary was copied to the host (the expensive D2H).
    pub rows_host_copied: u64,
    /// Rows selected entirely on the device, copying back only the token id.
    pub rows_device_sampled: u64,
    /// Bytes transferred device→host for device-sampled token ids (4 per row).
    pub token_id_bytes: u128,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_rows_select_batch_and_sequence_without_consuming_neighbors() {
        let host = Value::from_vec_f32((0..12).map(|i| i as f32).collect(), &[2, 2, 3]).unwrap();
        let mut logits = BatchStepLogits::HostTensor(host);
        assert_eq!(logits.take_row(1, 0).unwrap(), [6., 7., 8.]);
        assert_eq!(logits.take_row(0, 1).unwrap(), [3., 4., 5.]);
        assert!(logits.take_row(2, 0).is_err());
        assert!(logits.take_row(0, usize::MAX).is_err());
        assert_eq!(logits.take_row(1, 1).unwrap(), [9., 10., 11.]);
    }

    #[test]
    fn owned_rows_are_taken_once_and_snapshots_are_slot_specific() {
        let mut logits = BatchStepLogits::HostRows(vec![Some(vec![1.])]);
        assert_eq!(logits.take_row(0, 0).unwrap(), [1.]);
        assert!(logits.take_row(0, 0).is_err());
        let snapshot = BatchedRowSnapshot::new(2, 7, true);
        assert!(snapshot.validate_row(1).is_err());
        snapshot.validate_row(2).unwrap();
    }
}
