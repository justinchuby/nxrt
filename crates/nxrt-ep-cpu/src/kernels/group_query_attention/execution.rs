use super::*;

// ─────────────────────────────────────────────────────────────────────────────

impl GroupQueryAttentionKernel {
    /// Decide whether the present KV outputs alias the past KV inputs onto one
    /// persistent, full-capacity buffer (a present==past device binding — the
    /// CPU analogue of the CUDA in-place KV cache). When they do, the append-only
    /// fast path can write the current step's K/V rows directly into the buffer
    /// instead of widening/copying the whole growing past and round-tripping the
    /// present output.
    ///
    /// The gate is purely structural so it can never fire for an ordinary run:
    /// the present output pointer must be byte-identical to the past input
    /// pointer, both caches must be contiguous f32 at the full physical capacity
    /// (`present_len` elements), and that capacity must already cover the new
    /// `total` (`present_sequence_length == cache.seq`, which the caller derives
    /// as `max(cache.seq, total)`). Key and value must be distinct buffers.
    pub(super) fn detect_inplace_kv(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        present_sequence_length: usize,
        present_len: usize,
        past_key: Option<&PastCache>,
    ) -> bool {
        use nxrt_ir::DataType::Float32;
        let Some(cache) = past_key else {
            return false;
        };
        // Capacity must already hold the new total; `present_sequence_length`
        // equals the physical cache extent exactly in that case.
        if outputs.len() < 3 || present_sequence_length != cache.seq {
            return false;
        }
        if inputs.len() < 5 {
            return false;
        }
        // Restrict to contiguous f32 caches at the exact physical capacity.
        for view in [&inputs[3], &inputs[4]] {
            if view.is_absent()
                || view.dtype != Float32
                || !view.is_contiguous()
                || view.numel() != present_len
            {
                return false;
            }
        }
        for out in [&outputs[1], &outputs[2]] {
            if out.dtype != Float32 || !out.is_contiguous() || out.numel() != present_len {
                return false;
            }
        }
        // Structural aliasing: each present output origin must be the exact same
        // address as its past input origin, computed identically to `data_ptr`.
        let in_ptr =
            |view: &TensorView| (view.data.0 as *const u8).wrapping_add(view.byte_offset) as usize;
        let out_ptr =
            |out: &TensorMut| (out.data.0 as *const u8).wrapping_add(out.byte_offset) as usize;
        let pk_in = in_ptr(&inputs[3]);
        let pv_in = in_ptr(&inputs[4]);
        let pk_out = out_ptr(&outputs[1]);
        let pv_out = out_ptr(&outputs[2]);
        pk_in != 0 && pv_in != 0 && pk_in == pk_out && pv_in == pv_out && pk_in != pv_in
    }

    /// The half-precision counterpart of [`Self::detect_inplace_kv`].
    ///
    /// WHAT: reports the element width/encoding of an aliased `present == past`
    /// KV cache held in `f16` or `bf16`, or `None` when the append path does not
    /// apply.
    ///
    /// WHY: production decoders export their KV cache in half precision, and
    /// until this gate existed every one of them missed the O(1) append. The
    /// f32-only [`Self::detect_inplace_kv`] declined them, so each decode step
    /// paid *two* full passes over the whole cache: `fill_present` widened the
    /// entire `f16` history into f32 scratch, then the trailing output writer
    /// narrowed the entire f32 scratch back into the graph's `present_*`
    /// outputs. Only the second pass is avoidable — the attention core still
    /// needs f32 K/V — but it is the expensive one, because it is a *write* over
    /// `2 * B * H_kv * S * D` elements that dirties the whole cache footprint
    /// every token. Appending in place removes it entirely and leaves an O(new
    /// tokens) narrow behind.
    ///
    /// The gate is deliberately the same *structural* proof the f32 path uses —
    /// identical origins, exact physical capacity, contiguous, no K/V aliasing —
    /// so a caller that does not bind `present` onto `past` keeps today's
    /// behaviour byte for byte. Mixed widths (an `f16` past with a `bf16`
    /// present, say) are rejected: the two encodings share a width but not a
    /// bit layout, so appending under the wrong one would silently corrupt.
    pub(super) fn detect_inplace_kv_half(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        present_sequence_length: usize,
        present_len: usize,
        past_key: Option<&PastCache>,
    ) -> Option<HalfKv> {
        use nxrt_ir::DataType::{BFloat16, Float16};
        let cache = past_key?;
        if outputs.len() < 3 || present_sequence_length != cache.seq || inputs.len() < 5 {
            return None;
        }
        let kind = match inputs[3].dtype {
            Float16 => HalfKv::F16,
            BFloat16 => HalfKv::Bf16,
            _ => return None,
        };
        let want = kind.dtype();
        for view in [&inputs[3], &inputs[4]] {
            if view.is_absent()
                || view.dtype != want
                || !view.is_contiguous()
                || view.numel() != present_len
            {
                return None;
            }
        }
        for out in [&outputs[1], &outputs[2]] {
            if out.dtype != want || !out.is_contiguous() || out.numel() != present_len {
                return None;
            }
        }
        // Structural aliasing, computed exactly as `detect_inplace_kv` does.
        let in_ptr =
            |view: &TensorView| (view.data.0 as *const u8).wrapping_add(view.byte_offset) as usize;
        let out_ptr =
            |out: &TensorMut| (out.data.0 as *const u8).wrapping_add(out.byte_offset) as usize;
        let pk_in = in_ptr(&inputs[3]);
        let pv_in = in_ptr(&inputs[4]);
        let pk_out = out_ptr(&outputs[1]);
        let pv_out = out_ptr(&outputs[2]);
        (pk_in != 0 && pv_in != 0 && pk_in == pk_out && pv_in == pv_out && pk_in != pv_in)
            .then_some(kind)
    }

    /// Decide whether the present KV cache can be *assembled directly inside the
    /// graph's `present_key`/`present_value` outputs* instead of being built in
    /// owned scratch and then memcpy-ed out.
    ///
    /// Without a present==past binding the copy path paid for the whole cache
    /// twice every step: once widening past+current into two `Vec<f32>`, and
    /// once copying those `Vec`s into the outputs. The second pass is pure
    /// overhead — the widen can target the output buffers themselves, which is
    /// exactly the traffic ONNX Runtime's CPU GroupQueryAttention pays.
    ///
    /// The gate is structural and conservative: both present outputs must be
    /// present, contiguous, `Float32`, and exactly `present_len` elements, they
    /// must not overlap each other, and they must not overlap (or even share an
    /// allocation with) any tensor the fill reads — query/key/value/past. The
    /// exact-alias case is handled earlier by [`Self::detect_inplace_kv`]; any
    /// other overlap declines to the owned-scratch path, so behaviour is
    /// byte-identical either way.
    pub(super) fn detect_direct_present(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        present_len: usize,
    ) -> bool {
        use nxrt_ir::DataType::Float32;
        #[cfg(test)]
        if PRESENT_DIRECT_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            return false;
        }
        if outputs.len() < 3 || present_len == 0 {
            return false;
        }
        for out in [&outputs[1], &outputs[2]] {
            if out.is_absent()
                || out.dtype != Float32
                || !out.is_contiguous()
                || out.numel() != present_len
                || out.validate().is_err()
            {
                return false;
            }
        }
        let present_bytes = present_len * size_of::<f32>();
        let out_span = |out: &TensorMut| {
            let base = (out.data.0 as *const u8).wrapping_add(out.byte_offset) as usize;
            (base, base.saturating_add(present_bytes))
        };
        let k_span = out_span(&outputs[1]);
        let v_span = out_span(&outputs[2]);
        if k_span.0 == 0 || v_span.0 == 0 {
            return false;
        }
        let overlaps = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1;
        if overlaps(k_span, v_span) {
            return false;
        }
        // The attention output is written *after* the present buffers on this
        // path, the reverse of the owned-scratch order, so an aliased
        // `outputs[0]` would change which write wins. Decline instead.
        if !outputs[0].is_absent() {
            let attn_bytes = outputs[0].numel() * outputs[0].dtype.byte_size().max(1);
            let attn_base =
                (outputs[0].data.0 as *const u8).wrapping_add(outputs[0].byte_offset) as usize;
            let attn_span = (attn_base, attn_base.saturating_add(attn_bytes));
            let attn_alloc = outputs[0].data.0 as usize;
            if attn_alloc == outputs[1].data.0 as usize
                || attn_alloc == outputs[2].data.0 as usize
                || overlaps(k_span, attn_span)
                || overlaps(v_span, attn_span)
            {
                return false;
            }
        }
        let k_alloc = outputs[1].data.0 as usize;
        let v_alloc = outputs[2].data.0 as usize;
        for view in inputs.iter().take(5) {
            if view.is_absent() {
                continue;
            }
            // Same-allocation check first: it also covers strided views, whose
            // `numel * byte_size` span can under-approximate their real extent.
            let alloc = view.data.0 as usize;
            if alloc == k_alloc || alloc == v_alloc {
                return false;
            }
            let base = (view.data.0 as *const u8).wrapping_add(view.byte_offset) as usize;
            let span = (
                base,
                base.saturating_add(view.numel() * view.dtype.byte_size().max(1)),
            );
            if overlaps(k_span, span) || overlaps(v_span, span) {
                return false;
            }
        }
        true
    }

    /// Widen the past prefix and append the current step's K/V into `present_k`
    /// and `present_v`, which are laid out BNSH-contiguous with
    /// `present_sequence_length` rows per (batch, kv-head).
    ///
    /// Rows beyond a batch's logical `total` are padding that is emitted but
    /// never attended; they are zeroed explicitly here so the caller never has
    /// to pre-zero the whole buffer (which would defeat writing straight into a
    /// graph output).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill_present(
        &self,
        present_k: &mut [f32],
        present_v: &mut [f32],
        past_key: Option<&PastCache>,
        past_value: Option<&PastCache>,
        k: &Bhsd,
        v: &Bhsd,
        past_lengths: &[usize],
        totals: &[usize],
        present_sequence_length: usize,
        cache_dim: usize,
    ) {
        let rows = past_lengths.len() * self.kv_num_heads;
        let row_len = present_sequence_length * cache_dim;
        // `present_*` and the past caches are both BNSH-contiguous, so for a
        // fixed (batch, kv-head) the `[s, d]` block is a single contiguous run
        // in each: widen the whole past prefix straight into `present` (F16C for
        // f16), append the current step after it, then zero whatever unattended
        // capacity is left. Each row touches a disjoint destination range, which
        // is what lets the fan-out below be safe.
        let fill_row = |row_index: usize, dst: &mut [f32], past: Option<&PastCache>, cur: &Bhsd| {
            let b = row_index / self.kv_num_heads;
            let past_len = past_lengths[b];
            if past_len > 0 {
                let cache = past.expect("a nonzero past length implies a past cache");
                let src = row_index * cache.seq * cache_dim;
                cache.widen_run(src, &mut dst[..past_len * cache_dim]);
            }
            let cur_len = cur.seq * cache_dim;
            let cur_start = past_len * cache_dim;
            let src_cur = row_index * cur.seq * cache_dim;
            dst[cur_start..cur_start + cur_len]
                .copy_from_slice(&cur.data[src_cur..src_cur + cur_len]);
            let tail_start = totals[b] * cache_dim;
            if tail_start < row_len {
                dst[tail_start..row_len].fill(0.0);
            }
        };

        // The fill is pure memory traffic, so it only pays to fan out once the
        // cache is large enough that the copy dominates the dispatch. Below the
        // threshold a single-threaded pass is both faster and cheaper.
        let workers = crate::kernels::matmul_nbits::active_decode_worker_count().max(1);
        let per_worker_bytes = row_len * size_of::<f32>() * rows.div_ceil(workers.min(rows.max(1)));
        if rows > 1 && workers > 1 && per_worker_bytes >= min_parallel_present_bytes_per_worker() {
            #[cfg(test)]
            PRESENT_POOLED_FILLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
                present_k,
                row_len,
                rows,
                |row_index, dst| fill_row(row_index, dst, past_key, k),
            );
            crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
                present_v,
                row_len,
                rows,
                |row_index, dst| fill_row(row_index, dst, past_value, v),
            );
        } else {
            for row_index in 0..rows {
                let base = row_index * row_len;
                fill_row(row_index, &mut present_k[base..base + row_len], past_key, k);
                fill_row(
                    row_index,
                    &mut present_v[base..base + row_len],
                    past_value,
                    v,
                );
            }
        }
    }
    /// Append the current step into an aliased half-precision `present == past`
    /// cache and build compact f32 attention scratch sized to `attn_seq_len`
    /// (`total_sequence_length`), rather than full physical cache capacity.
    ///
    /// * **append** — narrow only the `cur.seq` new rows per (batch, kv-head)
    ///   into the persistent cache at `[past_len, total)`. O(new tokens), not
    ///   O(history). The prefix `[0, past_len)` is already resident from earlier
    ///   steps and is never rewritten.
    /// * **widen** — widen only historical `[0, past_len)` rows from the
    ///   persistent cache into `scratch` (strided by `attn_seq_len`), then copy
    ///   the current step's unrounded FP32 `[past_len, total)` rows directly
    ///   from `k`/`v` (matching `fill_present` bit-for-bit, including fused
    ///   RoPE). Any ragged batch tail `[total, attn_seq_len)` is zeroed; for
    ///   batch 1 `total == attn_seq_len`, so zero tail bytes are written.
    ///
    /// # Safety
    ///
    /// `half` must be the aliased cache proven by
    /// [`Self::detect_inplace_kv_half`]: contiguous, `present_len` elements wide,
    /// and no longer aliased by any live `PastCache` borrow. The caller must have
    /// dropped `past_key`/`past_value` first — they view this same memory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_and_widen_half(
        &self,
        kind: HalfKv,
        half_k: &mut [u16],
        half_v: &mut [u16],
        scratch_k: &mut [f32],
        scratch_v: &mut [f32],
        k: &Bhsd,
        v: &Bhsd,
        past_lengths: &[usize],
        present_sequence_length: usize,
        attn_seq_len: usize,
        cache_dim: usize,
    ) {
        let rows = past_lengths.len() * self.kv_num_heads;
        let cap_row_len = present_sequence_length * cache_dim;
        let attn_row_len = attn_seq_len * cache_dim;

        // Pass 1: append only the new rows into the persistent half-precision
        // cache. Single-threaded on purpose — in decode this is one token per
        // (batch, kv-head), far below any fan-out threshold.
        for row_index in 0..rows {
            let b = row_index / self.kv_num_heads;
            let dst_cur = row_index * cap_row_len + past_lengths[b] * cache_dim;
            for (cur, half) in [(k, &mut *half_k), (v, &mut *half_v)] {
                let cur_row_len = cur.seq * cache_dim;
                let src_cur = row_index * cur_row_len;
                kind.narrow_into(
                    &cur.data[src_cur..src_cur + cur_row_len],
                    &mut half[dst_cur..dst_cur + cur_row_len],
                );
            }
        }

        // Pass 2: build compact f32 attention scratch of stride `attn_row_len`.
        // Historical `[0, past_len)` comes from the persistent cache; current
        // `[past_len, total)` comes from the unrounded FP32 `k`/`v` so fused
        // RoPE matches `fill_present` bit-for-bit. `scratch` is zero-initialized
        // by the caller so any ragged `[total, attn_seq_len)` tail is already 0.
        let src_k: &[u16] = half_k;
        let src_v: &[u16] = half_v;
        let widen_row = |row_index: usize, dst: &mut [f32], src: &[u16], cur: &Bhsd| {
            let b = row_index / self.kv_num_heads;
            let past_elems = past_lengths[b] * cache_dim;
            let cur_elems = cur.seq * cache_dim;
            if past_elems > 0 {
                let src_base = row_index * cap_row_len;
                kind.widen_into(
                    &src[src_base..src_base + past_elems],
                    &mut dst[..past_elems],
                );
            }
            let src_cur = row_index * cur_elems;
            dst[past_elems..past_elems + cur_elems]
                .copy_from_slice(&cur.data[src_cur..src_cur + cur_elems]);
        };

        let workers = crate::kernels::matmul_nbits::active_decode_worker_count().max(1);
        let per_worker_bytes =
            attn_row_len * size_of::<f32>() * rows.div_ceil(workers.min(rows.max(1)));
        if rows > 1 && workers > 1 && per_worker_bytes >= min_parallel_present_bytes_per_worker() {
            crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
                scratch_k,
                attn_row_len,
                rows,
                |row_index, dst| widen_row(row_index, dst, src_k, k),
            );
            crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
                scratch_v,
                attn_row_len,
                rows,
                |row_index, dst| widen_row(row_index, dst, src_v, v),
            );
        } else {
            for row_index in 0..rows {
                let base = row_index * attn_row_len;
                widen_row(
                    row_index,
                    &mut scratch_k[base..base + attn_row_len],
                    src_k,
                    k,
                );
                widen_row(
                    row_index,
                    &mut scratch_v[base..base + attn_row_len],
                    src_v,
                    v,
                );
            }
        }
    }
}
