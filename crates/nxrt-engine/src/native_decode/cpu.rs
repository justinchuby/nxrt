use super::*;

/// One provisional logical append to a fixed-capacity Host cache. The
/// cursor comes from the actual bound position tensor. Admission neither
/// publishes the outgoing version nor authorizes asynchronous writes.
#[derive(Clone, Copy)]
struct FixedKvAppend {
    start_row: usize,
    row_count: usize,
}

impl FixedKvAppend {
    fn admit(positions: &Tensor, committed_len: usize, next_len: usize) -> Option<Self> {
        let &[1, rows] = positions.shape.as_slice() else {
            return None;
        };
        if rows == 0
            || !positions.layout.is_contiguous(&positions.shape)
            || committed_len.checked_add(rows)? != next_len
        {
            return None;
        }
        let bytes = positions.try_as_host_bytes().ok()?;
        let matches = |(offset, pos): (usize, i64)| {
            usize::try_from(pos).ok() == committed_len.checked_add(offset)
        };
        let valid = match positions.dtype {
            DataType::Int32 => bytes
                .chunks_exact(4)
                .map(|chunk| i64::from(i32::from_le_bytes(chunk.try_into().unwrap())))
                .enumerate()
                .all(matches),
            DataType::Int64 => bytes
                .chunks_exact(8)
                .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
                .enumerate()
                .all(matches),
            _ => return None,
        };
        valid.then_some(Self {
            start_row: committed_len,
            row_count: rows,
        })
    }

    /// Covers exactly `row_count` contiguous new rows in each head. Check the
    /// entire backing before lending any mutable range to the synchronous binding.
    fn byte_ranges(
        &self,
        shape: &[usize],
        element_bytes: usize,
        backing_bytes: usize,
    ) -> Option<impl ExactSizeIterator<Item = std::ops::Range<usize>> + use<>> {
        fixed_kv_ranges(
            shape,
            element_bytes,
            backing_bytes,
            self.start_row,
            self.row_count,
        )
    }
}

/// Append, undo, checkpoint rollback and reset all address the same BNSH rows.
fn fixed_kv_ranges(
    shape: &[usize],
    element_bytes: usize,
    backing_bytes: usize,
    start_row: usize,
    row_count: usize,
) -> Option<impl ExactSizeIterator<Item = std::ops::Range<usize>> + use<>> {
    let &[1, heads, capacity, width] = shape else {
        return None;
    };
    if start_row.checked_add(row_count)? > capacity
        || heads == 0
        || width == 0
        || element_bytes == 0
    {
        return None;
    }
    let row_bytes = width.checked_mul(element_bytes)?;
    let span_bytes = row_count.checked_mul(row_bytes)?;
    let head_bytes = capacity.checked_mul(row_bytes)?;
    if heads.checked_mul(head_bytes)? != backing_bytes {
        return None;
    }
    let start = start_row * row_bytes;
    Some((0..heads).map(move |head| {
        let offset = head * head_bytes + start;
        offset..offset + span_bytes
    }))
}

/// Validate the complete loan without modifying a byte. The caller can
/// preflight every state before committing the first dirty range.
pub(super) fn prepare_fixed_kv_clear(
    tensor: &mut Tensor,
    keep: usize,
    dirty: usize,
) -> Option<impl FnOnce() + '_> {
    let &[1, _, capacity, _] = tensor.shape.as_slice() else {
        return None;
    };
    if !tensor.layout.is_contiguous(&tensor.shape) || keep > capacity {
        return None;
    }
    let rows = dirty.min(capacity).saturating_sub(keep);
    let ranges = fixed_kv_ranges(
        &tensor.shape,
        tensor.dtype.byte_size(),
        tensor.try_as_host_bytes().ok()?.len(),
        keep,
        rows,
    )?;
    let bytes = tensor.unique_host_bytes_mut().ok()?;
    Some(move || {
        for range in ranges {
            bytes[range].fill(0);
        }
    })
}

/// One record per aliased tensor. For a proven clean tail the original
/// bytes are implicit. Dirty or unknown state still gets an exact backup.
struct FixedKvUndo {
    name: Arc<str>,
    append: FixedKvAppend,
    saved: Option<Vec<u8>>,
}

impl FixedKvUndo {
    fn import_rows(&self, dst: &mut Tensor, source: &Tensor) -> anyhow::Result<()> {
        anyhow::ensure!(
            source.shape == dst.shape
                && source.dtype == dst.dtype
                && source.layout.is_contiguous(&source.shape),
            "staged fixed state changed physical layout"
        );
        let bytes = source.try_as_host_bytes()?;
        let ranges = self
            .append
            .byte_ranges(&dst.shape, dst.dtype.byte_size(), bytes.len())
            .context("staged append exceeds fixed storage")?;
        let target = dst.unique_host_bytes_mut()?;
        for range in ranges {
            target[range.clone()].copy_from_slice(&bytes[range]);
        }
        Ok(())
    }

    fn capture(
        name: Arc<str>,
        append: FixedKvAppend,
        tensor: &mut Tensor,
        dirty_rows: usize,
        zero_seed: bool,
    ) -> Option<Self> {
        let mut ranges = append.byte_ranges(
            &tensor.shape,
            tensor.dtype.byte_size(),
            tensor.try_as_host_bytes().ok()?.len(),
        )?;
        let bytes = tensor.unique_host_bytes_mut().ok()?;
        let saved = if zero_seed && dirty_rows <= append.start_row {
            None
        } else {
            // Validated head spans are equal, disjoint and within backing.
            let first = ranges.next()?;
            let mut saved = Vec::with_capacity(first.len() * (1 + ranges.len()));
            saved.extend_from_slice(&bytes[first]);
            for range in ranges {
                saved.extend_from_slice(&bytes[range]);
            }
            Some(saved)
        };
        Some(Self {
            name,
            append,
            saved,
        })
    }

    fn restore(self, tensor: &mut Tensor) {
        let ranges = self
            .append
            .byte_ranges(
                &tensor.shape,
                tensor.dtype.byte_size(),
                tensor
                    .try_as_host_bytes()
                    .expect("fixed-slot undo retains readable backing")
                    .len(),
            )
            .expect("fixed-slot undo preserves tensor geometry");
        let bytes = tensor
            .unique_host_bytes_mut()
            .expect("fixed-slot undo retains writable backing");
        let mut offset = 0;
        for range in ranges {
            let dst = &mut bytes[range];
            if let Some(saved) = &self.saved {
                dst.copy_from_slice(&saved[offset..offset + dst.len()]);
                offset += dst.len();
            } else {
                dst.fill(0);
            }
        }
    }
}

fn scoped_native_host_inputs<'input>(
    inputs: &[(&'input str, &'input Tensor)],
) -> anyhow::Result<Vec<(&'input str, nxrt_session::HostTensorRef<'input>)>> {
    inputs
        .iter()
        .map(|&(name, tensor)| scoped_native_host_input(name, tensor, false))
        .collect()
}

#[cfg(target_os = "macos")]
pub(super) fn retained_cache_alignment() -> anyhow::Result<usize> {
    // SAFETY: this sysconf query takes no pointer arguments.
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .context("query page alignment for the fixed Host KV allocation")
}

fn scoped_native_host_input<'input>(
    name: &'input str,
    tensor: &'input Tensor,
    retain_original: bool,
) -> anyhow::Result<(&'input str, nxrt_session::HostTensorRef<'input>)> {
    let borrow_context = || {
        format!(
            "borrow Native input '{name}' {:?} {:?} for this synchronous forward",
            tensor.dtype, tensor.shape
        )
    };
    let input = if retain_original {
        tensor.borrow_host().with_context(borrow_context)?
    } else {
        let bytes = tensor.try_as_host_bytes().with_context(borrow_context)?;
        nxrt_session::HostTensorRef::new(tensor.dtype, &tensor.shape, bytes)
            .with_context(borrow_context)?
    };
    Ok((name, input))
}

/// Explicit invocation lifetime, independent of model family or cache profile.
#[derive(Clone, Copy)]
pub(super) enum NativeCpuForwardPurpose<'a> {
    /// Populate draft KV only. The next hidden row comes from the target.
    MtpPrefill,
    Generation,
    NextToken,
    HistoricalReplay(&'a nxrt_session::HostArenaTicket),
}

pub(crate) enum NativeCpuDecodeResult {
    Verified(usize, TokenId),
    Logits(LogitsBatch),
    Token(TokenId),
}

pub(crate) struct NativeCpuVerifyTail<'draft> {
    origin: Arc<()>,
    history: past_state::NativePastVersion,
    base: usize,
    draft: &'draft [TokenId],
    tails: Vec<VerifyTailBinding>,
    replacements: Vec<(String, Tensor)>,
    conditioning: Option<NativeConditioningOutputs>,
}

struct VerifyTailBinding {
    past: String,
    heads: usize,
    capacity: usize,
    row_bytes: usize,
    bytes: Vec<u8>,
}

impl VerifyTailBinding {
    fn publish(&self, history: &mut [u8], base: usize, rows: usize, accepted: usize) {
        for head in 0..self.heads {
            let dst = (head * self.capacity + base) * self.row_bytes;
            let src = head * rows * self.row_bytes;
            let len = accepted * self.row_bytes;
            history[dst..dst + len].copy_from_slice(&self.bytes[src..src + len]);
        }
    }
}

#[cfg(feature = "staged-kv-tail-test-probe")]
fn trace_verify_commit(
    tails: &[VerifyTailBinding],
    base: usize,
    rows: usize,
    accepted: usize,
    inplace: &HashSet<&str>,
) {
    if std::env::var("NXRT_STAGED_KV_TAIL_REPEAT_TEST").as_deref() != Ok("1") {
        return;
    }
    for tail in tails {
        let row = tail.heads * tail.row_bytes;
        println!(
            "{}",
            serde_json::json!({
                "phase":"staged_kv_commit", "binding":tail.past, "base":base,
                "accepted":accepted, "draft":rows, "commit_bytes":row * accepted,
                "history_copy_bytes":if accepted != 0 && !inplace.contains(tail.past.as_str()) {
                    row * tail.capacity
                } else { 0 }
            })
        );
    }
}

impl NativeCpuVerifyTail<'_> {
    fn needs_prefix_replay(&self, accepted: usize) -> bool {
        accepted > 0
            && accepted < self.draft.len()
            && (!self.replacements.is_empty() || self.conditioning.is_some())
    }

    fn verify_positions(positions: &Tensor, base: usize, rows: usize) -> bool {
        if positions.shape != [1, rows] {
            return false;
        }
        let Ok(bytes) = positions.try_as_host_bytes() else {
            return false;
        };
        let matches = |(index, position): (usize, i64)| {
            usize::try_from(position).ok() == base.checked_add(index)
        };
        match positions.dtype {
            DataType::Int32 => bytes
                .chunks_exact(4)
                .map(|b| i64::from(i32::from_le_bytes(b.try_into().unwrap())))
                .enumerate()
                .all(matches),
            DataType::Int64 => bytes
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                .enumerate()
                .all(matches),
            _ => false,
        }
    }
}

/// Default persistent CPU KV cache capacity (sequence positions) when the
/// `NXRT_CPU_KV_MAX_LEN` override is unset. Matches the CUDA default.
pub(crate) const DEFAULT_CPU_KV_MAX_LEN: usize = 4096;

/// Persistent in-place CPU KV cache — the CPU analogue of [`DecodeCudaState`]'s
/// present==past device bindings.
///
/// Reusable per-session host step input buffers for Native CPU decode.
///
/// Avoids rebuilding the `O(context)` all-ones `attention_mask` and small
/// single-token `input_ids`/`position_ids`/`logits_indices` tensors on every
/// decode step. All allocations come from the session's `HostTensorAllocator`
/// and are released on [`Self::clear`] (called by `NativeDecodeSession::reset`)
/// and on session drop.
#[derive(Default)]
pub(super) struct CpuStepInputCache {
    ones_mask: Option<Arc<Tensor>>,
    last_logits_index: Option<Arc<Tensor>>,
    single_valid_tokens: Option<Arc<Tensor>>,
    single_token: Option<Tensor>,
    single_position: Option<Tensor>,
}

impl CpuStepInputCache {
    pub(super) fn clear(&mut self) {
        self.ones_mask = None;
        self.last_logits_index = None;
        self.single_valid_tokens = None;
        self.single_token = None;
        self.single_position = None;
    }

    fn attention_mask(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        total_len: usize,
    ) -> anyhow::Result<Tensor> {
        let current_cap = self.ones_mask.as_ref().map_or(0, |t| t.numel());
        if total_len > current_cap {
            // Release the undersized mask before allocating its replacement so
            // tight Host budgets never have to hold both buffers simultaneously.
            self.ones_mask = None;
            // Allocate exact `total_len` on the first call (respecting tight
            // memory budgets), then double on subsequent growths for amortized
            // O(1) allocation cost across long decodes.
            let target_cap = if current_cap == 0 {
                total_len
            } else {
                current_cap.saturating_mul(2).max(total_len)
            };
            let grown = match tensor::i64_tensor_with(allocator, vec![1, target_cap], |_| 1) {
                Ok(tensor) => tensor,
                Err(_) if target_cap > total_len => {
                    tensor::i64_tensor_with(allocator, vec![1, total_len], |_| 1)?
                }
                Err(error) => return Err(error),
            };
            self.ones_mask = Some(Arc::new(grown));
        }
        let backing = self
            .ones_mask
            .as_ref()
            .expect("ones_mask backing was initialized above");
        Ok(Tensor::borrowed_prefix_view(backing, vec![1, total_len])?)
    }

    fn last_logits_index(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
    ) -> anyhow::Result<Tensor> {
        if self.last_logits_index.is_none() {
            let tensor = tensor::i64_tensor_with(allocator, vec![1], |_| -1)?;
            self.last_logits_index = Some(Arc::new(tensor));
        }
        let backing = self
            .last_logits_index
            .as_ref()
            .expect("last_logits_index backing was initialized above");
        Ok(Tensor::borrowed_prefix_view(backing, vec![1])?)
    }

    fn single_valid_tokens(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
    ) -> anyhow::Result<Tensor> {
        if self.single_valid_tokens.is_none() {
            let tensor = tensor::i64_tensor_with(allocator, vec![1], |_| 1)?;
            self.single_valid_tokens = Some(Arc::new(tensor));
        }
        let backing = self
            .single_valid_tokens
            .as_ref()
            .expect("single_valid_tokens backing was initialized above");
        Ok(Tensor::borrowed_prefix_view(backing, vec![1])?)
    }

    fn single_token(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        token: TokenId,
    ) -> anyhow::Result<Tensor> {
        if let Some(mut tensor) = self.single_token.take()
            && tensor.dtype == DataType::Int64
            && tensor.shape == [1, 1]
            && let Ok(bytes) = tensor.unique_host_bytes_mut()
        {
            bytes.copy_from_slice(&i64::from(token).to_le_bytes());
            return Ok(tensor);
        }
        tensor::i64_tensor_with(allocator, vec![1, 1], |_| i64::from(token))
    }

    fn single_position(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        rank: usize,
        dtype: DataType,
        name: &str,
        position: usize,
    ) -> anyhow::Result<Tensor> {
        let pos_i64 = i64::try_from(position).context("position id exceeds i64 range")?;
        anyhow::ensure!(
            matches!(dtype, DataType::Int32 | DataType::Int64),
            "Native position input '{name}' requires Int32 or Int64, got {dtype:?}; correct the graph dtype"
        );
        anyhow::ensure!(
            dtype != DataType::Int32 || i32::try_from(pos_i64).is_ok(),
            "Native position input '{name}' declared Int32 cannot represent range [{pos_i64}, {pos_i64}]; require coordinates within [{}, {}] or use an Int64 graph port",
            i32::MIN,
            i32::MAX
        );
        let dims = if rank == 1 {
            vec![1, 1]
        } else {
            vec![rank, 1, 1]
        };
        if let Some(mut tensor) = self.single_position.take()
            && tensor.dtype == dtype
            && tensor.shape == dims
            && let Ok(bytes) = tensor.unique_host_bytes_mut()
        {
            if dtype == DataType::Int64 {
                let le = pos_i64.to_le_bytes();
                for chunk in bytes.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&le);
                }
            } else {
                let le = (pos_i64 as i32).to_le_bytes();
                for chunk in bytes.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&le);
                }
            }
            return Ok(tensor);
        }
        tensor::position_tensor_with(allocator, dims, dtype, name, pos_i64, pos_i64, |_| pos_i64)
    }

    fn reclaim(
        &mut self,
        owned: Vec<(String, Tensor)>,
        token_port: Option<&str>,
        position_port: Option<&str>,
        position_rank: usize,
        position_dtype: DataType,
    ) {
        for (name, tensor) in owned {
            if self.single_token.is_none()
                && token_port == Some(name.as_str())
                && tensor.dtype == DataType::Int64
                && tensor.shape == [1, 1]
            {
                self.single_token = Some(tensor);
            } else if self.single_position.is_none()
                && position_port == Some(name.as_str())
                && tensor.dtype == position_dtype
                && ((position_rank == 1 && tensor.shape == [1, 1])
                    || (position_rank > 1 && tensor.shape == [position_rank, 1, 1]))
            {
                self.single_position = Some(tensor);
            }
        }
    }
}

/// Each growable attention KV pair is bound to ONE persistent host buffer of
/// full physical capacity `[1, H, max_len, Dh]`, with the present output aliased
/// onto the past input. The CPU GroupQueryAttention kernel detects that aliasing
/// and appends each step's K/V rows in place (see `group_query_attention.rs`),
/// so the decode loop no longer re-feeds the growing past as freshly-copied host
/// inputs nor round-trips the full present cache to host every step. `input_ids`,
/// `attention_mask` and `position_ids` remain ordinary per-step host inputs, and
/// `logits`/`hidden` still materialize normally, so only the KV traffic changes.
pub(crate) struct DecodeCpuKvState {
    /// One present==past binding per growable KV pair, sorted by past name.
    bindings: Vec<DeviceIoBinding>,
    /// `(present, past)` port names, index-aligned with `bindings`, retained so
    /// a grown cache can be re-bound to the same ports.
    pairs: Vec<(String, String)>,
    pub(crate) max_len: usize,
    logical_len: usize,
    // All backing fields precede the grants that fund them.
    binding_metadata: Vec<Option<crate::ProcessorExternalAdmission>>,
    state_metadata: Option<crate::ProcessorExternalAdmission>,
    metadata_scope: Option<crate::ProcessorAllocationScope>,
}

/// Until the other state tensors are ready, new rows are either outside
/// the logical extent or private to a replacement. Drop aborts either case.
pub(super) struct CpuPrefixStage<'a> {
    target: &'a mut DecodeCpuKvState,
    replacement: Option<Box<DecodeCpuKvState>>,
    len: usize,
}

impl CpuPrefixStage<'_> {
    pub(super) fn ports(&self) -> impl Iterator<Item = &str> {
        self.target.pairs.iter().map(|(_, past)| past.as_str())
    }

    /// An append needs only the original cursor for undo. Otherwise the
    /// caller must retain the displaced bindings until semantic commit.
    pub(super) fn publish(self) -> anyhow::Result<Option<Box<DecodeCpuKvState>>> {
        if let Some(mut next) = self.replacement {
            std::mem::swap(self.target, &mut next);
            Ok(Some(next))
        } else {
            self.target.set_logical_len(self.len)?;
            Ok(None)
        }
    }
}

/// Dense rows borrowed from an admitted block, one span per (batch, head).
struct PrefixRows<'a> {
    bytes: &'a [u8],
    span: usize,
    row_bytes: usize,
}

impl PrefixRows<'_> {
    fn matches_live(&self, binding: &mut DeviceIoBinding, live: usize) -> anyhow::Result<bool> {
        if live == 0 {
            return Ok(true);
        }
        // Different forward widths can round even equal token prefixes
        // differently. Compare actual bytes in bounded chunks before reuse.
        let mut scratch = [0u8; 16 * 1024];
        let capacity = binding.physical_shape()[2];
        for (head, rows) in self.bytes.chunks_exact(self.span).enumerate() {
            let mut offset = block_offset(head, capacity, self.row_bytes);
            for expected in rows[..live * self.row_bytes].chunks(scratch.len()) {
                let buf = &mut scratch[..expected.len()];
                binding.read_bytes_range_into(offset, buf)?;
                if buf != expected {
                    return Ok(false);
                }
                offset += expected.len();
            }
        }
        Ok(true)
    }

    fn write_from(&self, binding: &mut DeviceIoBinding, live: usize) -> anyhow::Result<()> {
        let capacity = binding.physical_shape()[2];
        let skip = live * self.row_bytes;
        if skip < self.span {
            for (head, rows) in self.bytes.chunks_exact(self.span).enumerate() {
                let offset = block_offset(head, capacity, self.row_bytes);
                binding.write_bytes(offset + skip, &rows[skip..])?;
            }
        }
        Ok(())
    }
}

/// Only live rows are copied; unused physical capacity is not durable state.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CpuKvSnapshot {
    pub(super) logical_len: usize,
    pub(super) entries: Vec<CpuKvSnapshotEntry>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CpuKvSnapshotEntry {
    pub(super) pair: (String, String),
    pub(super) shape: Vec<usize>,
    pub(super) dtype: DataType,
    pub(super) rows: CpuKvSnapshotRows,
}

/// One allocation owns every live row; empty snapshots allocate no payload.
#[derive(Debug)]
pub(super) struct CpuKvSnapshotRows {
    blocks: usize,
    row_bytes: usize,
    backing:
        Option<crate::native_file_publication::NativeFilePayload<nxrt_session::OwnedHostArray<u8>>>,
}
/// Rows copied for an incomplete snapshot or a private binding-growth step.
struct PendingCpuKvRows(Option<CpuKvSnapshotRows>);
impl PendingCpuKvRows {
    fn new(rows: CpuKvSnapshotRows) -> Self {
        Self(Some(rows))
    }
    fn rows_mut(&mut self) -> &mut CpuKvSnapshotRows {
        self.0.as_mut().expect("row candidate remains owned")
    }
    fn publish(mut self) -> CpuKvSnapshotRows {
        self.0.take().expect("row candidate publishes once")
    }
}
impl std::ops::Deref for PendingCpuKvRows {
    type Target = CpuKvSnapshotRows;
    fn deref(&self) -> &CpuKvSnapshotRows {
        self.0.as_ref().expect("row candidate remains owned")
    }
}
impl Drop for PendingCpuKvRows {
    fn drop(&mut self) {
        if let Some(rows) = &self.0
            && let Some(backing) = &rows.backing
        {
            backing.require_backing_release();
        }
    }
}
impl PartialEq for CpuKvSnapshotRows {
    fn eq(&self, other: &Self) -> bool {
        self.blocks == other.blocks
            && self.row_bytes == other.row_bytes
            && self.bytes() == other.bytes()
    }
}
impl Eq for CpuKvSnapshotRows {}
impl CpuKvSnapshotRows {
    pub(super) fn descriptor_bytes(&self) -> usize {
        // OwnedHostArray::array constructs one exact-length byte-shape Vec.
        usize::from(self.backing.is_some()) * std::mem::size_of::<usize>()
    }
    pub(super) fn new(
        allocator: &nxrt_session::HostTensorAllocator,
        blocks: usize,
        row_bytes: usize,
    ) -> anyhow::Result<Self> {
        Self::new_with_publication(allocator, blocks, row_bytes, None)
    }
    pub(super) fn read_candidate(
        allocator: &nxrt_session::HostTensorAllocator,
        blocks: usize,
        row_bytes: usize,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<Self> {
        Self::new_with_publication(allocator, blocks, row_bytes, Some(publication))
    }
    fn new_with_publication(
        allocator: &nxrt_session::HostTensorAllocator,
        blocks: usize,
        row_bytes: usize,
        publication: Option<crate::native_file_publication::NativeFileReadLease>,
    ) -> anyhow::Result<Self> {
        let bytes=blocks.checked_mul(row_bytes).context("CPU KV snapshot row allocation overflows; reduce live context or restore intact geometry")?;
        let backing = if bytes == 0 {
            None
        } else {
            Some(crate::native_file_publication::NativeFilePayload::new(allocator.array(bytes).context("admit contiguous CPU KV snapshot rows before copying; release snapshots or increase Host headroom")?, publication))
        };
        Ok(Self {
            blocks,
            row_bytes,
            backing,
        })
    }
    pub(super) fn len(&self) -> usize {
        self.blocks
    }
    fn bytes(&self) -> &[u8] {
        self.backing.as_ref().map_or(&[], |data| data.as_slice())
    }
    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        (0..self.blocks)
            .map(|block| &self.bytes()[block * self.row_bytes..(block + 1) * self.row_bytes])
    }
    pub(super) fn fill(
        &mut self,
        mut write: impl FnMut(&mut [u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        if let Some(data) = &mut self.backing {
            for row in data.as_mut_slice().chunks_exact_mut(self.row_bytes) {
                write(row)?;
            }
        }
        Ok(())
    }
    fn capture(
        allocator: &nxrt_session::HostTensorAllocator,
        binding: &mut DeviceIoBinding,
        live: usize,
        purpose: super::NativeSnapshotPurpose,
    ) -> anyhow::Result<Self> {
        let (blocks, capacity, row_bytes) = live_kv_geometry(binding, live)?;
        let mut rows = PendingCpuKvRows::new(Self::new(
            allocator,
            blocks,
            live.checked_mul(row_bytes)
                .context("CPU KV live row byte size overflow")?,
        )?);
        if purpose != super::NativeSnapshotPurpose::Independent
            && let Some(backing) = &rows.backing
        {
            // Only this fresh serialized row copy; the live binding is untouched.
            backing.require_backing_release();
        }
        let mut block = 0;
        rows.rows_mut().fill(|row| {
            binding.read_bytes_range_into(block_offset(block, capacity, row_bytes), row)?;
            block += 1;
            Ok(())
        })?;
        Ok(rows.publish())
    }
}

fn admit_cpu_metadata(
    scope: Option<&crate::ProcessorAllocationScope>,
    bytes: usize,
) -> anyhow::Result<Option<crate::ProcessorExternalAdmission>> {
    scope.map(|scope| scope.reserve_external(u64::try_from(bytes)?, crate::ProcessorAllocationRole::SemanticState)).transpose()
        .context("admit Native CPU KV descriptor backing before allocation; release retained state or increase Host headroom")
}
fn binding_metadata_bound(past: &str, present: &str, rank: usize) -> anyhow::Result<usize> {
    past.len()
        .checked_add(present.len())
        .and_then(|bytes| bytes.checked_add(rank.checked_mul(2 * std::mem::size_of::<usize>())?))
        .context("Native CPU KV descriptor size overflows; reduce names or rank")
}
fn audit_cpu_metadata(
    grant: &mut Option<crate::ProcessorExternalAdmission>,
    actual: usize,
) -> anyhow::Result<()> {
    if let Some(grant) = grant {
        let actual = u64::try_from(actual)?;
        anyhow::ensure!(
            actual <= grant.bytes(),
            "Native CPU KV descriptor capacity {actual} exceeds admitted {}; use exact-capacity storage",
            grant.bytes()
        );
        grant.shrink_to(actual);
    }
    Ok(())
}

mod kv_capacity;
impl DecodeCpuKvState {
    fn container_descriptor_bytes(
        bindings: &Vec<DeviceIoBinding>,
        pairs: &Vec<(String, String)>,
        grants: &Vec<Option<crate::ProcessorExternalAdmission>>,
    ) -> anyhow::Result<usize> {
        bindings
            .capacity()
            .checked_mul(std::mem::size_of::<DeviceIoBinding>())
            .and_then(|bytes| {
                bytes.checked_add(
                    pairs
                        .capacity()
                        .checked_mul(std::mem::size_of::<(String, String)>())?,
                )
            })
            .and_then(|bytes| {
                bytes.checked_add(grants.capacity().checked_mul(std::mem::size_of::<
                    Option<crate::ProcessorExternalAdmission>,
                >())?)
            })
            .and_then(|bytes| {
                pairs.iter().try_fold(bytes, |sum, (present, past)| {
                    sum.checked_add(present.capacity())?
                        .checked_add(past.capacity())
                })
            })
            .context("Native CPU KV container descriptor capacity overflows")
    }
    pub(super) fn bind_metadata_scope(
        &mut self,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        if let Some(bound) = &self.metadata_scope {
            anyhow::ensure!(
                bound.same_scope(scope),
                "Native CPU KV metadata belongs to another scope; retain the original owner"
            );
            return Ok(());
        }
        let state_metadata = admit_cpu_metadata(
            Some(scope),
            Self::container_descriptor_bytes(&self.bindings, &self.pairs, &self.binding_metadata)?,
        )?;
        let mut grants = Vec::with_capacity(self.bindings.len());
        for binding in &self.bindings {
            grants.push(admit_cpu_metadata(
                Some(scope),
                binding
                    .descriptor_capacity_bytes()
                    .context("Native CPU KV descriptor capacity overflows")?,
            )?);
        }
        self.binding_metadata = grants;
        self.state_metadata = state_metadata;
        self.metadata_scope = Some(scope.clone());
        Ok(())
    }
    pub(super) fn state_layout(
        &self,
    ) -> impl Iterator<Item = (&(String, String), &[usize], DataType)> {
        self.pairs
            .iter()
            .zip(&self.bindings)
            .map(|(pair, binding)| (pair, binding.physical_shape(), binding.dtype))
    }

    /// Borrow the live logical tensors. The codec copies directly into its
    /// admitted frame, skipping unused capacity between heads.
    pub(super) fn prefix_bindings(&mut self) -> impl Iterator<Item = (&str, &mut DeviceIoBinding)> {
        self.pairs
            .iter()
            .zip(&mut self.bindings)
            .map(|((_, past), binding)| (past.as_str(), binding))
    }

    /// Preflight every port, then fill only unused rows if the entire live
    /// prefix matches. Never overwrite the rows needed for rollback.
    pub(super) fn stage_prefix<'a>(
        &mut self,
        session: &InferenceSession,
        len: usize,
        mut payload: impl FnMut(&str, DataType, &[usize]) -> anyhow::Result<&'a [u8]>,
    ) -> anyhow::Result<CpuPrefixStage<'_>> {
        // A cached cut always leaves a prompt row to evaluate. Reserve at
        // least that row so the restored bindings need no immediate regrow.
        let capacity = len
            .checked_add(1)
            .context("CPU prefix cannot include the next prompt row. Use a shorter prefix")?;
        let mut extend = self.logical_len <= len && capacity <= self.max_len;
        let mut sources = Vec::with_capacity(self.bindings.len());
        for (binding, (_, past)) in self.bindings.iter_mut().zip(&self.pairs) {
            let (blocks, _, row_bytes) = live_kv_geometry(binding, self.logical_len)?;
            let [batch, heads, _, width] = *binding.physical_shape() else {
                unreachable!("validated rank-four KV binding")
            };
            let bytes = payload(past, binding.dtype, &[batch, heads, len, width])?;
            let span = len
                .checked_mul(row_bytes)
                .context("CPU prefix head size overflow. Shorten the prefix")?;
            anyhow::ensure!(
                span > 0 && blocks.checked_mul(span) == Some(bytes.len()),
                "invalid live CPU prefix length for '{past}'. Recompute the prefix"
            );
            let source = PrefixRows {
                bytes,
                span,
                row_bytes,
            };
            extend = extend && source.matches_live(binding, self.logical_len)?;
            sources.push(source);
        }
        if extend {
            self.validate_logical_len(len)?;
            for (binding, source) in self.bindings.iter_mut().zip(sources) {
                source.write_from(binding, self.logical_len)?;
            }
            return Ok(CpuPrefixStage {
                target: self,
                replacement: None,
                len,
            });
        }

        // A divergent or longer cut needs independent backing. Size it from
        // the requested cut, never the high-water mark of a former request.
        let mut next = Self {
            bindings: Vec::with_capacity(self.bindings.len()),
            pairs: self.pairs.clone(),
            max_len: capacity,
            logical_len: len,
            binding_metadata: Vec::with_capacity(self.bindings.len()),
            state_metadata: None,
            metadata_scope: self.metadata_scope.clone(),
        };
        next.state_metadata = admit_cpu_metadata(
            next.metadata_scope.as_ref(),
            Self::container_descriptor_bytes(&next.bindings, &next.pairs, &next.binding_metadata)?,
        )?;
        for ((binding, pair), source) in self.bindings.iter_mut().zip(&self.pairs).zip(sources) {
            let (mut new, metadata) = Self::regrow(
                session,
                binding,
                pair,
                capacity,
                0,
                self.metadata_scope.as_ref(),
            )?;
            new.set_logical_axis(2, len)?;
            source.write_from(&mut new, 0)?;
            next.bindings.push(new);
            next.binding_metadata.push(metadata);
        }
        Ok(CpuPrefixStage {
            target: self,
            replacement: Some(Box::new(next)),
            len,
        })
    }
    pub(super) fn snapshot_bytes(&self) -> anyhow::Result<u64> {
        self.bindings.iter().try_fold(0u64, |total, binding| {
            let (blocks, _, row_bytes) = live_kv_geometry(binding, self.logical_len)?;
            let bytes = blocks
                .checked_mul(self.logical_len)
                .and_then(|rows| rows.checked_mul(row_bytes))
                .context("CPU KV snapshot live byte count overflow")?;
            total
                .checked_add(u64::try_from(bytes)?)
                .context("CPU KV snapshot total byte count overflow")
        })
    }

    pub(super) fn snapshot(
        &mut self,
        allocator: &nxrt_session::HostTensorAllocator,
        purpose: super::NativeSnapshotPurpose,
    ) -> anyhow::Result<CpuKvSnapshot> {
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(self.bindings.len())
            .context("reserve admitted Native CPU KV snapshot entry descriptors before copying")?;
        for (binding, pair) in self.bindings.iter_mut().zip(&self.pairs) {
            let rows = CpuKvSnapshotRows::capture(allocator, binding, self.logical_len, purpose)
                .with_context(|| format!("snapshot live CPU KV input '{}'", pair.1))?;
            entries.push(CpuKvSnapshotEntry {
                pair: pair.clone(),
                shape: binding.physical_shape().to_vec(),
                dtype: binding.dtype,
                rows,
            });
        }
        Ok(CpuKvSnapshot {
            logical_len: self.logical_len,
            entries,
        })
    }

    pub(super) fn validate_snapshot_layout(&self, snapshot: &CpuKvSnapshot) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.bindings.len() == snapshot.entries.len()
                && self.pairs.len() == snapshot.entries.len(),
            "CPU KV snapshot binding count differs from the live decoder; restore with the original decoder"
        );
        // Check the complete destination before the first write. Capacity may
        // have grown, but the pair, dtype and non-sequence axes must agree.
        for ((binding, pair), entry) in self.bindings.iter().zip(&self.pairs).zip(&snapshot.entries)
        {
            let (blocks, _, row_bytes) = live_kv_geometry(binding, 0)?;
            let shape = binding.physical_shape();
            let live_bytes = snapshot
                .logical_len
                .checked_mul(row_bytes)
                .context("CPU KV snapshot live row size overflow")?;
            anyhow::ensure!(
                pair == &entry.pair
                    && binding.dtype == entry.dtype
                    && shape.len() == entry.shape.len()
                    && shape
                        .iter()
                        .zip(&entry.shape)
                        .enumerate()
                        .all(|(axis, (a, b))| axis == 2 || a == b)
                    && entry.rows.len() == blocks
                    && entry.rows.iter().all(|rows| rows.len() == live_bytes),
                "CPU KV snapshot for '{}' has mismatched ports, dtype, geometry or live rows; restore with its original decoder",
                pair.1
            );
        }
        Ok(())
    }

    pub(super) fn restore_snapshot(&mut self, snapshot: &CpuKvSnapshot) -> anyhow::Result<()> {
        self.validate_snapshot_layout(snapshot)?;
        for binding in &self.bindings {
            live_kv_geometry(binding, snapshot.logical_len)?;
        }
        for (binding, entry) in self.bindings.iter_mut().zip(&snapshot.entries) {
            let (_, capacity, row_bytes) = live_kv_geometry(binding, snapshot.logical_len)?;
            for (block, rows) in entry.rows.iter().enumerate() {
                binding
                    .write_bytes(block_offset(block, capacity, row_bytes), rows)
                    .with_context(|| format!("restore live CPU KV input '{}'", entry.pair.1))?;
            }
        }
        self.set_logical_len(snapshot.logical_len)
    }

    /// Connector rows are head-major, but a binding has capacity padding
    /// between heads. Only transfer the requested active range.
    pub(super) fn connector_binding(
        &mut self,
        name: &str,
        heads: usize,
        width: usize,
        end: usize,
        dtype: DataType,
    ) -> anyhow::Result<(&mut DeviceIoBinding, usize)> {
        let index = self
            .pairs
            .iter()
            .position(|(_, past)| past == name)
            .context("missing connector binding")?;
        let binding = &mut self.bindings[index];
        let (blocks, capacity, row_bytes) = live_kv_geometry(binding, end)?;
        anyhow::ensure!(
            blocks == heads
                && binding.dtype == dtype
                && width.checked_mul(dtype.byte_size()) == Some(row_bytes),
            "unexpected CPU cache geometry"
        );
        Ok((binding, capacity))
    }

    pub(super) fn contains_past(&self, past: &str) -> bool {
        self.pairs.iter().any(|(_, p)| p == past)
    }

    pub(super) fn contains_present(&self, present: &str) -> bool {
        self.pairs.iter().any(|(p, _)| p == present)
    }
}

pub(super) fn live_kv_geometry(
    binding: &DeviceIoBinding,
    live: usize,
) -> anyhow::Result<(usize, usize, usize)> {
    let shape = binding.physical_shape();
    anyhow::ensure!(
        shape.len() == 4 && live <= shape[2],
        "CPU KV snapshot requires rank-4 storage with capacity >= {live}, got {shape:?}; grow the cache before restoration"
    );
    let blocks = shape[0]
        .checked_mul(shape[1])
        .context("CPU KV snapshot batch/head extent overflow")?;
    let row_bytes = shape[3]
        .checked_mul(binding.dtype.byte_size())
        .context("CPU KV snapshot row byte count overflow")?;
    blocks
        .checked_mul(shape[2])
        .and_then(|rows| rows.checked_mul(row_bytes))
        .context("CPU KV snapshot storage byte count overflow")?;
    Ok((blocks, shape[2], row_bytes))
}

/// Byte offset of `block`'s first row in a `[B, H, capacity, Dh]` cache, where
/// a "block" is one `(batch, head)` pair and `row_bytes == Dh * element_size`.
///
/// Capacity sits on the third axis, so each block owns `capacity` rows and
/// changing the capacity moves every block but the first. This is the whole
/// reason a grow cannot be a single memcpy.
fn block_offset(block: usize, capacity: usize, row_bytes: usize) -> usize {
    block * capacity * row_bytes
}

/// Read the persistent CPU KV cache capacity override, falling back to
/// [`DEFAULT_CPU_KV_MAX_LEN`].
pub(crate) fn cpu_inplace_kv_max_len_from_env() -> anyhow::Result<usize> {
    match std::env::var("NXRT_CPU_KV_MAX_LEN") {
        Ok(value) => {
            let parsed = value.trim().parse::<usize>().with_context(|| {
                format!("invalid NXRT_CPU_KV_MAX_LEN={value:?}: expected a positive integer")
            })?;
            if parsed == 0 {
                bail!("NXRT_CPU_KV_MAX_LEN must be greater than zero");
            }
            Ok(parsed)
        }
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_CPU_KV_MAX_LEN),
        Err(error) => Err(error).context("read NXRT_CPU_KV_MAX_LEN"),
    }
}

/// Verify every `(present, past)` KV pair is exclusively consumed and produced
/// by `com.microsoft::GroupQueryAttention` at its physical-capacity past/present
/// slots (`inputs[3] -> outputs[1]` for key, `inputs[4] -> outputs[2]` for
/// value).
///
/// Checking *every* consumer of `past` (not just "at least one GQA node") is
/// load-bearing: an extra logical-shape consumer (e.g. `Shape` on `past_key`
/// alone) causes the executor to expose logical extent 0 on K while exposing
/// physical capacity on V, which GQA rejects as mismatched cache extents.
pub(crate) fn all_pasts_consumed_by_gqa(
    graph: &nxrt_ir::Graph,
    present_to_past: &HashMap<String, String>,
) -> Result<(), String> {
    if present_to_past.is_empty() {
        return Err("decoder has no growable KV pairs".to_string());
    }
    fn subgraph_mentions_name(graph: &nxrt_ir::Graph, name: &str) -> bool {
        graph.subgraphs().values().any(|sub| {
            sub.values()
                .values()
                .any(|v| v.name.as_deref() == Some(name))
                || subgraph_mentions_name(sub, name)
        })
    }
    let mut matched_gqa: HashMap<nxrt_ir::NodeId, (bool, bool)> = HashMap::new();
    for (present, past) in present_to_past {
        let Some(&past_id) = graph
            .inputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(past.as_str()))
        else {
            return Err(format!("past KV '{past}' is not a top-level graph input"));
        };
        if graph.outputs().contains(&past_id) {
            return Err(format!(
                "past KV '{past}' is also a graph output and cannot alias physical capacity"
            ));
        }
        if subgraph_mentions_name(graph, past) {
            return Err(format!(
                "past KV '{past}' is referenced by a nested subgraph and cannot alias physical capacity"
            ));
        }
        let Some(&present_id) = graph
            .outputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(present.as_str()))
        else {
            return Err(format!(
                "present KV '{present}' is not a top-level graph output"
            ));
        };
        if !graph.uses(present_id).is_empty() || subgraph_mentions_name(graph, present) {
            return Err(format!(
                "present KV '{present}' has internal or nested-subgraph consumers that may expect logical length"
            ));
        }
        let uses = graph.uses(past_id);
        let &[(consumer_id, slot)] = uses.as_slice() else {
            return Err(format!(
                "past KV '{past}' has {} consumers; in-place binding requires a single owning GroupQueryAttention consumer",
                uses.len()
            ));
        };
        let node = graph.node(consumer_id);
        if !matches!(node.domain(), "com.microsoft" | nxrt_ir::RUNTIME_DOMAIN)
            || node.op_type != "GroupQueryAttention"
            || !matches!(slot, 3 | 4)
        {
            return Err(format!(
                "past KV '{past}' is consumed by {}::{} at slot {slot}, which requires logical length",
                node.domain(),
                node.op_type
            ));
        }
        let expected_output_slot = if slot == 3 { 1 } else { 2 };
        if node.outputs().get(expected_output_slot).copied().flatten() != Some(present_id) {
            return Err(format!(
                "present KV '{present}' is not produced by the GroupQueryAttention node consuming '{past}'"
            ));
        }
        let entry = matched_gqa.entry(consumer_id).or_insert((false, false));
        if slot == 3 {
            entry.0 = true;
        } else {
            entry.1 = true;
        }
    }
    for (node_id, (has_k, has_v)) in matched_gqa {
        if !(has_k && has_v) {
            return Err(format!(
                "GroupQueryAttention node {node_id:?} binds only one side of its KV cache (key={has_k}, value={has_v}); in-place binding requires both K and V"
            ));
        }
    }
    Ok(())
}

/// Find every append-only `(present, past)` KV pair exclusively consumed and
/// produced by a `pkg.nxrt._private::StorageAttention` node (`inputs[4] -> outputs[1]`
/// for key, `inputs[5] -> outputs[2]` for value) with both K and V present on
/// that node. Non-append replacement/bounded states are excluded so hybrid
/// decoders keep them in `self.past` while appending full-attention KV in place.
fn eligible_storage_attention_kv_pairs(
    graph: &nxrt_ir::Graph,
    present_to_past: &HashMap<String, String>,
    state_bindings: &state_bindings::NativeStateBindings,
) -> Vec<(String, String)> {
    fn subgraph_mentions_name(graph: &nxrt_ir::Graph, name: &str) -> bool {
        graph.subgraphs().values().any(|sub| {
            sub.values()
                .values()
                .any(|v| v.name.as_deref() == Some(name))
                || subgraph_mentions_name(sub, name)
        })
    }
    type KvPair = (String, String);
    let mut by_node: HashMap<nxrt_ir::NodeId, (Option<KvPair>, Option<KvPair>)> = HashMap::new();
    for (present, past) in present_to_past {
        if !matches!(
            state_bindings.get(past).map(|s| &s.update),
            Some(nxrt_metadata::StateUpdate::Append)
        ) {
            continue;
        }
        let Some(&past_id) = graph
            .inputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(past.as_str()))
        else {
            continue;
        };
        if graph.outputs().contains(&past_id) || subgraph_mentions_name(graph, past) {
            continue;
        }
        let Some(&present_id) = graph
            .outputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some(present.as_str()))
        else {
            continue;
        };
        if !graph.uses(present_id).is_empty() || subgraph_mentions_name(graph, present) {
            continue;
        }
        let uses = graph.uses(past_id);
        let &[(consumer_id, slot)] = uses.as_slice() else {
            continue;
        };
        let node = graph.node(consumer_id);
        let is_storage_attn = node.domain() == nxrt_ir::RUNTIME_DOMAIN
            && node.op_type == nxrt_ir::storage_attention::OP;
        let is_standard_f32_attn = node.is_default_domain()
            && node.op_type == "Attention"
            && graph.value(past_id).dtype() == nxrt_ir::DataType::Float32
            && graph.value(present_id).dtype() == nxrt_ir::DataType::Float32
            && node
                .inputs()
                .first()
                .copied()
                .flatten()
                .is_some_and(|q| graph.value(q).dtype() == nxrt_ir::DataType::Float32);
        if (!is_storage_attn && !is_standard_f32_attn) || !matches!(slot, 4 | 5) {
            continue;
        }
        let expected_output_slot = if slot == 4 { 1 } else { 2 };
        if node.outputs().get(expected_output_slot).copied().flatten() != Some(present_id) {
            continue;
        }
        let entry = by_node.entry(consumer_id).or_insert((None, None));
        if slot == 4 {
            entry.0 = Some((present.clone(), past.clone()));
        } else {
            entry.1 = Some((present.clone(), past.clone()));
        }
    }
    let mut pairs = Vec::new();
    for (k, v) in by_node.into_values() {
        if let (Some(k), Some(v)) = (k, v) {
            pairs.push(k);
            pairs.push(v);
        }
    }
    pairs
}

/// Resolved geometry of the CPU kernel's explicit rank-4 f32/f16/bf16 in-place
/// profile. This stack value owns no allocation and can be computed before
/// admission.
pub(super) struct CpuKvBindingGeometry {
    physical: [usize; 4],
}
impl CpuKvBindingGeometry {
    pub(super) fn resolve(
        past: &nxrt_session::IoMeta,
        present: Option<&nxrt_session::IoMeta>,
        max_len: usize,
    ) -> Result<Self, String> {
        if !matches!(
            past.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
        ) {
            return Err(format!(
                "unsupported KV dtype {:?} (expected Float32, Float16, BFloat16, or Float8E4M3FN)",
                past.dtype
            ));
        }
        let Some(present) = present else {
            return Err("paired present KV output metadata is missing".to_string());
        };
        if present.dtype != past.dtype {
            return Err(format!(
                "present KV dtype {:?} does not match past KV dtype {:?}",
                present.dtype, past.dtype
            ));
        }
        if past.shape.len() != 4 {
            return Err(format!(
                "expected rank-4 KV shape [B, H, S, D], got rank {}",
                past.shape.len()
            ));
        }
        let mut physical = [0; 4];
        for (axis, dim) in past.shape.iter().copied().enumerate() {
            physical[axis] = match axis {
                0 => 1,
                2 => max_len,
                _ => {
                    if let Dim::Static(value) = dim {
                        value
                    } else {
                        return Err(format!(
                            "KV axis {axis} is dynamic ({dim:?}); in-place binding requires static head geometry"
                        ));
                    }
                }
            };
        }
        Ok(Self { physical })
    }
}

#[derive(Clone, Copy)]
pub(super) enum NativeCpuSelection<'a> {
    Verify(&'a device_sampler::transition::Draft<'a>),
    Verified { vocab: usize, rows: usize },
    Selected(usize),
    Logits,
    Greedy,
    Sampled(&'a nxrt_ir::sample_logits::DeviceSampleParams),
}

mod external;
mod inplace;
mod step;
mod step_inputs;
mod verify_tail;

/// Committed-prefix rows that speculative proposers read after a target
/// forward. Both the copying and the in-place KV paths publish them.
struct ProposerRows {
    mtp_hidden_rows: Option<(usize, Vec<f32>)>,
    mtp_hidden: Option<Vec<f32>>,
    tap_features: Option<(usize, Vec<f32>)>,
}

impl ProposerRows {
    fn extract(
        mtp_hidden: Option<&Tensor>,
        tap_features: Option<&Tensor>,
        valid_rows: usize,
    ) -> anyhow::Result<Self> {
        let mtp_hidden_rows = mtp_hidden
            .map(|t| super::verify_traces::extract_prefix_rows_f32(t, valid_rows))
            .transpose()?;
        let last_mtp_hidden = if let Some((rows, ref data)) = mtp_hidden_rows
            && rows > 0
            && data.len() % rows == 0
        {
            let width = data.len() / rows;
            let row_start = (rows - 1) * width;
            Some(data[row_start..row_start + width].to_vec())
        } else {
            mtp_hidden
                .map(|t| super::verify_traces::extract_row_f32(t, valid_rows - 1))
                .transpose()?
        };
        let tap_features = tap_features
            .map(|t| super::verify_traces::extract_prefix_rows_f32(t, valid_rows))
            .transpose()?;
        Ok(Self {
            mtp_hidden_rows,
            mtp_hidden: last_mtp_hidden,
            tap_features,
        })
    }

    fn commit(self, session: &mut NativeDecodeSession) {
        if let Some(h) = self.mtp_hidden {
            session.last_mtp_hidden = Some(h);
        }
        if let Some(rows) = self.mtp_hidden_rows {
            session.last_mtp_hidden_rows = Some(rows);
        }
        if let Some(t) = self.tap_features {
            session.last_tap_features = Some(t);
        }
    }
}

fn fixed_hidden_shape(declared: &[nxrt_ir::Dim], rows: usize) -> Option<Vec<usize>> {
    use nxrt_ir::Dim;
    let [Dim::Static(1), tokens, Dim::Static(width)] = declared else {
        return None;
    };
    (rows > 0 && *width > 0 && tokens.as_static().is_none_or(|n| n == rows))
        .then(|| vec![1, rows, *width])
}

fn shared_logits_shape(declared: &[nxrt_ir::Dim], rows: usize) -> Option<Vec<usize>> {
    use nxrt_ir::Dim;
    match declared {
        [Dim::Static(1), _, _] => fixed_hidden_shape(declared, rows),
        [tokens, Dim::Static(vocab)]
            if rows > 0 && *vocab > 0 && tokens.as_static().is_none_or(|n| n == rows) =>
        {
            Some(vec![rows, *vocab])
        }
        [Dim::Static(vocab)] if rows == 1 && *vocab > 0 => Some(vec![*vocab]),
        _ => None,
    }
}

#[test]
fn shared_logits_require_exact_row_geometry() {
    let shape = nxrt_ir::static_shape([1, 3, 123]);
    assert_eq!(shared_logits_shape(&shape, 3), Some(vec![1, 3, 123]));
    assert_eq!(shared_logits_shape(&shape, 1), None);
    assert_eq!(shared_logits_shape(&shape, 0), None);
    assert_eq!(shared_logits_shape(&nxrt_ir::static_shape([123]), 3), None);
}

fn has_non_finite_logits(logits: &LogitsBatch) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    for row in logits.iter() {
        let mut chunks = row.chunks_exact(8);
        for chunk in &mut chunks {
            let mut non_finite = 0u32;
            for &v in chunk {
                non_finite |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
            }
            if non_finite != 0 {
                return true;
            }
        }
        if chunks.remainder().iter().any(|v| !v.is_finite()) {
            return true;
        }
    }
    false
}

pub(crate) mod connected;
#[cfg(test)]
mod fixed_kv_append_tests;
pub(super) mod window;
