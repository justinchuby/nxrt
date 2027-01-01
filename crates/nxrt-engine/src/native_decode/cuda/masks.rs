use super::*;

impl DecodeCudaState {
    /// Write the valid `1`s for keys `[start, end)` and set the mask's exposed
    /// logical length. `expose_len` is the last-dim extent the graph's mask
    /// island (and hence the Attention kernel) sees: for a single-token decode
    /// step it is the current physical bucket (`max_len`), which freezes the
    /// island to a shape-static `[1,1,1,max_len]` additive bias (correct for a
    /// single query row — verified: the padding suffix maps to `-inf`, the valid
    /// prefix to `0`). Bucket growth invalidates and re-captures the graph at the
    /// new bucket, exactly like ORT shared-buffer KV, so capture eligibility does
    /// not require a session-wide fixed capacity. Multi-token prefill passes
    /// `end` (the growing valid length) because the causal island is
    /// prefix-sensitive for `q_seq > 1` and must see the exact logical length.
    /// The last-dim extent to expose for the attention mask on a single-token
    /// decode step. Frozen to the current physical bucket (`max_len`) so the step
    /// stays CUDA-graph-capture eligible — *unless* the mask binding exposes its
    /// logical valid length to a non-capacity-aware consumer
    /// (`mask_exposes_logical`) that is **not** decode-freeze-safe
    /// (`mask_decode_freeze_safe`), in which case the true valid length
    /// (`total_len`) must be used or the padded width leaks into that consumer's
    /// arithmetic (see [`Self::mask_exposes_logical`]).
    ///
    /// A decode-freeze-safe mask (the additive causal-mask builder cone, e.g.
    /// DeepSeek-V2-Lite) exposes its logical length for prefill but freezes here:
    /// its query-window arithmetic saturates at `q_seq == 1`, so `max_len` yields
    /// the identical additive bias while restoring capture eligibility.
    pub(super) fn decode_mask_expose_len(&self, total_len: usize) -> usize {
        if self.mask_exposes_logical && !self.mask_decode_freeze_safe {
            total_len
        } else {
            self.max_len
        }
    }

    pub(super) fn prepare_decode_workspace(
        &mut self,
        session: &mut InferenceSession,
        target: ProgramTarget,
    ) -> anyhow::Result<()> {
        self.workspace_growth
            .prepare(target, self.kv_growth_events, || {
                session
                    .bound_program(target)?
                    .prepare(&[], &mut self.bindings)
                    .map(super::super::accept_eager_workspace_preparation)
                    .context("prepare native CUDA decode workspace after KV capacity growth")
            })
    }

    pub(super) fn extend_mask(
        &mut self,
        start: usize,
        end: usize,
        expose_len: usize,
    ) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        if end > self.max_len || start > end || expose_len > self.max_len || end > expose_len {
            bail!(
                "invalid CUDA mask update {start}..{end} (expose {expose_len}) for capacity {}",
                self.max_len
            );
        }
        // The mask binding is physically `[batch, max_len]`, so row `r`'s
        // `[start, end)` valid span sits `r × max_len` i64s from the base. Batch
        // decode is uniform-length (all sequences step together), so every row
        // gets the identical `1`s window (stage 2b-impl-4, #750). At `batch == 1`
        // this is a single write at `start × i64` — byte-identical to before.
        let ones = (start..end)
            .flat_map(|_| 1i64.to_le_bytes())
            .collect::<Vec<_>>();
        let row_stride = self.max_len * std::mem::size_of::<i64>();
        for sequence in 0..self.batch {
            let offset = sequence * row_stride + start * std::mem::size_of::<i64>();
            self.bindings[mask_index].write_bytes(offset, &ones)?;
        }
        self.bindings[mask_index].set_logical_shape(vec![self.batch, expose_len])?;
        Ok(())
    }

    /// Ragged per-row attention-mask update (stage 3a, #750). Unlike
    /// [`Self::extend_mask`], which writes one identical `1`s window to every row
    /// (uniform-length batch), this writes `valid_lens[r]` leading `1`s to row
    /// `r` and reflects that row's own length. The model reduces each row's mask
    /// to its own `seqlens_k` (= `valid_lens[r] - 1`) and writes present KV at
    /// that per-row offset, so a shared physical KV buffer carries rows of
    /// genuinely different lengths.
    ///
    /// The full `[0, valid_lens[r])` window is (re)written each step. Because
    /// per-row lengths are monotonic under decode (a row's window only grows, or
    /// stays put when the row is held), this leaves the persistent mask buffer in
    /// the same state an incremental write would, while remaining robust across a
    /// bucket reallocation (which discards prior contents). `expose_len` is
    /// frozen to the physical bucket (`max_len`) exactly as the uniform path
    /// does, so only mask *values* — not the mask *shape* — vary per step and
    /// CUDA-graph capture survives (the reduction sees a fixed-width island whose
    /// `1`-count, not its extent, encodes each row's length).
    ///
    /// At `batch == 1` with a single `valid_lens[0]` this is byte-identical to
    /// `extend_mask(0, valid_lens[0], expose_len)`.
    pub(super) fn extend_mask_ragged(
        &mut self,
        valid_lens: &[usize],
        expose_len: usize,
    ) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        if valid_lens.len() != self.batch {
            bail!(
                "ragged CUDA mask update expects {} per-row lengths, got {}",
                self.batch,
                valid_lens.len()
            );
        }
        if expose_len > self.max_len {
            bail!(
                "invalid ragged CUDA mask expose {expose_len} for capacity {}",
                self.max_len
            );
        }
        let word = std::mem::size_of::<i64>();
        let row_stride = self.max_len * word;
        for (sequence, &valid) in valid_lens.iter().enumerate() {
            if valid > expose_len {
                bail!(
                    "ragged CUDA mask row {sequence} valid length {valid} exceeds expose {expose_len}"
                );
            }
            let ones = (0..valid)
                .flat_map(|_| 1i64.to_le_bytes())
                .collect::<Vec<_>>();
            let offset = sequence * row_stride;
            self.bindings[mask_index].write_bytes(offset, &ones)?;
        }
        self.bindings[mask_index].set_logical_shape(vec![self.batch, expose_len])?;
        Ok(())
    }

    pub(crate) fn set_logical_len(&mut self, len: usize) -> anyhow::Result<()> {
        for binding in &mut self.bindings[self.kv_binding_range.clone()] {
            let mut shape = binding.physical_shape().to_vec();
            shape[2] = len;
            binding.set_logical_shape(shape)?;
        }
        let grew_records = self.csa_record_layouts.iter().any(|layout| {
            layout.records_for_tokens(len) > layout.records_for_tokens(self.logical_len)
        });
        for layout in &self.csa_record_layouts {
            let shape = layout.logical_shape(len);
            if shape[1] > layout.capacity_records {
                bail!(
                    "CUDA CSA {:?} needs {} records at token {len}, capacity is {}",
                    layout.role,
                    shape[1],
                    layout.capacity_records
                );
            }
            self.bindings[layout.binding_index].set_logical_shape(shape)?;
        }
        for layout in &self.csa_selected_indices_layouts {
            self.bindings[layout.binding_index].set_logical_shape(layout.logical_shape(len))?;
        }
        if grew_records {
            self.csa_record_growth_events = self.csa_record_growth_events.saturating_add(1);
        }
        self.logical_len = len;
        Ok(())
    }

    /// Zero the whole attention-mask row for sequence `r` (stage 3b, #750).
    ///
    /// The ragged mask writer ([`Self::extend_mask_ragged`]) only (re)writes each
    /// row's `[0, valid_lens[r])` leading `1`s, and the model derives that row's
    /// `seqlens_k` from the *count* of `1`s in its window. A row that is being
    /// recycled for a freshly-admitted sequence would therefore inherit its
    /// previous occupant's trailing `1`s beyond the new (shorter) window, which
    /// would inflate the new sequence's key count and let it attend stale KV.
    /// Wiping the row to all `0`s here means the next `extend_mask_ragged` leaves
    /// exactly the new sequence's window set — no leakage across the reuse
    /// boundary. This is a pure data write into the persistent mask binding (the
    /// same binding every step writes), so it changes no shape and does not
    /// disturb the captured graph or any peer row.
    pub(super) fn zero_mask_row(&mut self, row: usize) -> anyhow::Result<()> {
        let Some(mask_index) = self.mask_binding else {
            return Ok(());
        };
        let word = std::mem::size_of::<i64>();
        let row_stride = self.max_len * word;
        let zeros = vec![0u8; row_stride];
        self.bindings[mask_index].write_bytes(row * row_stride, &zeros)?;
        Ok(())
    }

    /// Retire row `r`: mark it inactive so its slot may be recycled (stage 3b,
    /// #750). Host-side only — no device binding shape changes — so a captured
    /// decode graph is untouched and the peer rows keep replaying. The row's KV
    /// and mask are left as-is; [`Self::assign_row`] resets them when the slot is
    /// reused, and until then a deactivated row is simply never stepped
    /// (`advances[r] == false`).
    pub(crate) fn deactivate_row(&mut self, row: usize) -> anyhow::Result<()> {
        if row >= self.batch {
            bail!(
                "native CUDA deactivate_row {row} out of range for pinned batch {}",
                self.batch
            );
        }
        self.row_active[row] = false;
        Ok(())
    }

    /// Admit a fresh sequence into row `r` (stage 3b, #750): reset that row's
    /// cursor to length 0, wipe its mask window so no stale key survives the
    /// reuse boundary, and mark it active. Peers are untouched — their
    /// `row_lens`, mask windows and KV are unchanged — and no binding is
    /// reshaped or reallocated, so the captured decode graph survives (the next
    /// fused step replays the same graph with the reset row simply sitting at
    /// length 0). The row's stale KV is progressively overwritten as the new
    /// sequence prefills (each step writes present KV at its own ascending
    /// offset before that offset is ever attended), and the zeroed mask means it
    /// only ever attends keys it has itself just written.
    pub(crate) fn assign_row(&mut self, row: usize) -> anyhow::Result<()> {
        if row >= self.batch {
            bail!(
                "native CUDA assign_row {row} out of range for pinned batch {}",
                self.batch
            );
        }
        if self.batch > 1
            && self.mask_binding.is_none()
            && self
                .row_lens
                .iter()
                .enumerate()
                .any(|(peer, &len)| peer != row && len != 0)
        {
            bail!(
                "native CUDA independent row reuse requires an attention_mask binding when \
                 batch > 1; maskless models cannot isolate row {row} from sibling rows \
                 (row_lens={:?})",
                self.row_lens
            );
        }
        self.zero_mask_row(row)?;
        self.row_lens[row] = 0;
        self.row_active[row] = true;
        Ok(())
    }

    /// Active logical rows in ascending order (stage 3b, #750).
    pub(crate) fn active_rows(&self) -> Vec<usize> {
        (0..self.batch).filter(|&r| self.row_active[r]).collect()
    }

    /// Current logical length of row `r`.
    pub(crate) fn row_len(&self, row: usize) -> anyhow::Result<usize> {
        self.row_lens
            .get(row)
            .copied()
            .with_context(|| format!("native CUDA row_len {row} out of range"))
    }

    pub(crate) fn row_is_active(&self, row: usize) -> anyhow::Result<bool> {
        self.row_active
            .get(row)
            .copied()
            .with_context(|| format!("native CUDA row activity {row} out of range"))
    }

    /// Whether every mutable batch-row participant can be restored
    /// independently. Fixed recurrent/convolution bindings are currently
    /// shared device allocations without a row-slice snapshot seam, and
    /// maskless decoders cannot isolate per-row KV visibility when `batch > 1`.
    pub(crate) fn supports_row_transactions(&self) -> bool {
        self.fixed_state_binding_range.is_empty()
            && (self.batch <= 1 || self.mask_binding.is_some())
    }

    /// Restore one row's cursor, attention visibility, and activity without
    /// changing any sibling row.
    pub(crate) fn restore_row(
        &mut self,
        row: usize,
        target_len: usize,
        active: bool,
    ) -> anyhow::Result<()> {
        let current_len = self.row_len(row)?;
        if target_len > current_len {
            bail!(
                "cannot restore native CUDA row {row} from length {current_len} forward to \
                 baseline length {target_len}"
            );
        }
        if self.batch > 1
            && self.mask_binding.is_none()
            && self
                .row_lens
                .iter()
                .enumerate()
                .any(|(peer, &len)| peer != row && len != target_len)
        {
            bail!(
                "native CUDA independent row restore requires an attention_mask binding when \
                 batch > 1; cannot restore row {row} to {target_len} with sibling row_lens={:?}",
                self.row_lens
            );
        }
        if target_len < current_len
            && let Some(mask_index) = self.mask_binding
        {
            let word = std::mem::size_of::<i64>();
            let row_stride = self.max_len * word;
            let zeros = vec![0u8; (current_len - target_len) * word];
            self.bindings[mask_index].write_bytes(row * row_stride + target_len * word, &zeros)?;
        }
        self.row_lens[row] = target_len;
        self.row_active[row] = active;
        let logical_len = self.row_lens.iter().copied().max().unwrap_or_default();
        if let Some(mask_index) = self.mask_binding {
            self.bindings[mask_index].set_logical_shape(vec![self.batch, logical_len])?;
        }
        self.set_logical_len(logical_len)
    }

    /// Read the current `[batch, 1, vocab]` logits binding back to the host as
    /// one `[vocab]` f32 row per batch slot (stage 3b, #750). This is the
    /// host-logits seam the continuous-batch sampler consumes when a real
    /// (non-greedy) sampler is attached, in contrast to the device-argmax fast
    /// path which never round-trips the full logits. Returns the rows plus the
    /// number of bytes transferred device→host and the wall time of that copy so
    /// the caller can report the D2H cost honestly (`[B,1,vocab]` at vocab
    /// 151936 is ~608 KB per row per step in f32).
    pub(super) fn read_batch_row_logits(
        &mut self,
    ) -> anyhow::Result<(Vec<Vec<f32>>, usize, std::time::Duration)> {
        let start = std::time::Instant::now();
        let bytes = self.bindings[self.logits_binding].read_bytes()?;
        let elapsed = start.elapsed();
        let transferred = bytes.len();
        let logits = Tensor::from_raw(self.logits_dtype, self.logits_shape.clone(), &bytes)?;
        let rows = extract_batch_row_logits(&logits, self.batch)?;
        Ok((rows, transferred, elapsed))
    }

    /// Whether every self-attention KV binding is a rank-4 CUDA cache
    /// (`[1, num_kv_heads, max_len, head_dim]`) in a dtype the paged store can
    /// round-trip losslessly — `f32` (GAP-3 Inc-D) or `f16` (GAP-3 Inc-D.1). The
    /// host paged store is `f32`; ORT already widens `f16` present-KV to `f32`
    /// when mirroring and narrows back on inject (`kv_bridge::mirror_present_kv_to_pages`
    /// / `load_materialized_past`), and the native read/seed use the same `half`
    /// convert ([`kv_dtype_to_f32`] / [`f32_slice_to_dtype_bytes`]), so the
    /// f16→f32→f16 round-trip is bit-exact and byte-comparable against ORT.
    ///
    /// `bf16`, non-rank-4, and in-place / CPU-resident caches stay gated to the
    /// non-paged fallback (Inc-D.2 and later) — no silent-wrong paged run.
    #[allow(dead_code)]
    pub(crate) fn kv_bindings_paged_rank4(&self) -> bool {
        let range = self.kv_binding_range.clone();
        if range.is_empty() {
            return false;
        }
        self.bindings[range].iter().all(|binding| {
            matches!(binding.dtype, DataType::Float32 | DataType::Float16)
                && binding.physical_shape().len() == 4
        })
    }

    /// Read the most recent step's accumulated present KV out of the device
    /// binding whose past-input port is `past_name`, as a host f32 buffer plus
    /// the shape whose row-major strides address it (GAP-3 Inc-D).
    ///
    /// The buffer returned is the FULL capacity-padded allocation
    /// (`[1, H, max_len, head_dim]`), and the shape returned is the matching
    /// **physical/capacity** shape — see [`device_present_kv_view`] for why the
    /// physical (not logical valid) shape is the one that correctly strides the
    /// padded buffer. The caller slices out the freshly-decoded tokens with the
    /// same `extract_present_token` geometry the host-growable and ORT paths use,
    /// so all three mirror byte-identical pages.
    ///
    /// Runs after the decode step's own device→host sync (the KV bindings hold
    /// the committed present KV once the step returns), so no extra
    /// synchronization is required here — this is a pure post-step reader,
    /// mirroring the per-step logits read in [`Self::read_logits`].
    ///
    /// The binding may be `f32` (Inc-D) or `f16` (Inc-D.1); the raw device bytes
    /// are widened to `f32` with the same `half` convert ORT uses
    /// ([`kv_dtype_to_f32`]) so the mirrored pages are byte-identical to ORT's.
    #[allow(dead_code)]
    pub(crate) fn read_present_kv(
        &mut self,
        past_name: &str,
    ) -> anyhow::Result<Option<(Vec<f32>, Vec<usize>)>> {
        let Some(index) = self
            .kv_binding_range
            .clone()
            .find(|&idx| self.bindings[idx].input_name() == past_name)
        else {
            return Ok(None);
        };
        // The device present-KV read-out below strides the padded buffer with
        // hard-coded head-major (BNSH) arithmetic: `capacity_head_stride =
        // physical_shape[2] * head_dim * elem` with a per-head compaction. Under
        // a seq-major (BSNH) physical buffer the same offsets index the wrong
        // bytes (heads are interleaved per token, not laid out as capacity
        // stripes), so this host mirror would silently return mis-indexed KV.
        // Only our own GQA kernel understands the seq-major byte geometry; a
        // host mirror / paged-prefix consumer of `present_*` is a fourth place
        // the layout lives that the seq-major byte geometry does not yet honor.
        // Refuse rather than mis-map (the runtime's hard "error, never
        // mis-index" gate for the converted path).
        if self.kv_layout.is_seq_major() {
            bail!(
                "device present-KV read-out for '{past_name}' is unavailable under the seq-major \
                 (BSNH) KV layout: the host mirror strides the padded buffer with head-major \
                 (BNSH) arithmetic and would mis-index the interleaved seq-major bytes. Seq-major \
                 is supported only on the pure decode path where our GQA kernel is the sole \
                 consumer of the device KV; host-mirror / paged-prefix reuse must run under \
                 head-major KV."
            );
        }
        let binding = &mut self.bindings[index];
        let dtype = binding.dtype;
        let mut physical_shape = binding.physical_shape().to_vec();
        let bytes = if self.kv_commits_on_demand {
            let seq_len = self.logical_len;
            let elem = dtype.checked_storage_bytes(1).with_context(|| {
                format!("device present KV '{past_name}' has unsized dtype {dtype:?}")
            })?;
            let heads = physical_shape[1];
            let head_dim = physical_shape[3];
            let capacity_head_stride = physical_shape[2] * head_dim * elem;
            let live_head_bytes = seq_len * head_dim * elem;
            let mut compact = Vec::with_capacity(heads * live_head_bytes);
            for head in 0..heads {
                compact.extend(
                    binding.read_bytes_range(head * capacity_head_stride, live_head_bytes)?,
                );
            }
            physical_shape[2] = seq_len;
            compact
        } else {
            binding
                .read_bytes()
                .with_context(|| format!("read device present KV for '{past_name}'"))?
        };
        let tensor = Tensor::from_raw(dtype, physical_shape.clone(), &bytes)
            .with_context(|| format!("interpret device present KV bytes for '{past_name}'"))?;
        let values = kv_dtype_to_f32(&tensor)
            .with_context(|| format!("widen device present KV for '{past_name}' to f32"))?;
        Ok(Some(device_present_kv_view(
            values,
            &physical_shape,
            binding.logical_shape(),
        )))
    }

    /// Seed a materialized paged prefix into the device KV bindings so a request
    /// that shares a prompt prefix resumes without recomputing it (GAP-3 Inc-D
    /// device counterpart of the host-growable [`NativeDecodeSession::seed_growable_kv`]).
    ///
    /// `entries` are `(past_input_name, row_major_f32, [1, H, seq_len, head_dim])`
    /// triples — the same compact prefix layout the host path seeds. Because the
    /// device buffer is capacity-strided (`max_len`) while the prefix is compact
    /// (`seq_len`), each head is written into its own capacity-offset slot rather
    /// than as one contiguous blob. The attention-mask prefix `[0, seq_len)` is
    /// marked attendable (the per-step decode only extends `[seq_len, total)`),
    /// and the KV logical length is advanced so the next step appends at
    /// `seq_len`.
    #[allow(dead_code)]
    pub(crate) fn seed_prefix(
        &mut self,
        session: &mut InferenceSession,
        entries: &[(String, Vec<f32>, Vec<usize>)],
        seq_len: usize,
    ) -> anyhow::Result<()> {
        if seq_len == 0 {
            bail!("device paged prefix reuse requires a non-empty prefix");
        }
        // The device seed below writes each head into its own capacity-offset
        // slot (`head * capacity_head_stride`), i.e. head-major (BNSH) byte
        // arithmetic. Under a seq-major (BSNH) physical buffer that offset
        // addresses the wrong bytes, so a shared-prefix seed would corrupt the
        // KV. Prefix sharing therefore does not "fall out" under seq-major with
        // the current device seed: refuse rather than mis-map (the runtime's
        // hard "error, never mis-index" gate for the converted path).
        if self.kv_layout.is_seq_major() {
            bail!(
                "device paged prefix reuse is unavailable under the seq-major (BSNH) KV layout: \
                 the device seed writes each head at a head-major (BNSH) capacity offset and would \
                 mis-index the interleaved seq-major bytes. Seq-major is supported only on the \
                 pure decode path where our GQA kernel is the sole consumer of the device KV; \
                 prefix reuse must run under head-major KV."
            );
        }
        self.ensure_capacity(session, seq_len)?;
        for (name, data, shape) in entries {
            let Some(index) = self
                .kv_binding_range
                .clone()
                .find(|&idx| self.bindings[idx].input_name() == name)
            else {
                bail!("device paged prefix names unknown KV past input '{name}'");
            };
            let binding = &mut self.bindings[index];
            let dtype = binding.dtype;
            let elem_size = dtype.checked_storage_bytes(1).with_context(|| {
                format!("device paged prefix KV '{name}' has unsized dtype {dtype:?}")
            })?;
            let physical = binding.physical_shape().to_vec();
            let heads = physical[1];
            let head_dim = physical[3];
            let max_len = physical[2];
            let expected = vec![1_usize, heads, seq_len, head_dim];
            if shape != &expected {
                bail!(
                    "device paged prefix KV '{name}' shape {shape:?} does not match the binding's \
                     [1, {heads}, {seq_len}, {head_dim}] capacity layout"
                );
            }
            if data.len() != heads * seq_len * head_dim {
                bail!(
                    "device paged prefix KV '{name}' has {} values, expected {}",
                    data.len(),
                    heads * seq_len * head_dim
                );
            }
            let compact_head_stride = seq_len * head_dim;
            let capacity_head_stride = max_len * head_dim;
            for head in 0..heads {
                let compact = &data[head * compact_head_stride..(head + 1) * compact_head_stride];
                // Narrow the f32 paged prefix back to the binding's dtype with the
                // same `half` convert ORT injects with, so f16 seed bytes are the
                // exact inverse of the f16→f32 read-out (bit-exact round-trip).
                let bytes = f32_slice_to_dtype_bytes(dtype, compact)?;
                binding.write_bytes(head * capacity_head_stride * elem_size, &bytes)?;
            }
        }
        self.set_logical_len(seq_len)?;
        self.row_lens.fill(seq_len);
        let expose = self.decode_mask_expose_len(seq_len);
        self.extend_mask(0, seq_len, expose)?;
        Ok(())
    }
}
