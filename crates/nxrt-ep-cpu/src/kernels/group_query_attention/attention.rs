use super::*;

impl Kernel for GroupQueryAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        #[cfg(feature = "gqa_phase_profile")]
        let _total_phase = phase_prof::Phase::start(&phase_prof::TOTAL_NS);
        check_arity("GroupQueryAttention", inputs, outputs, 7, 14, 1)?;
        if outputs.len() > 3 {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: output_qk is not yet supported".into(),
            ));
        }
        let packed_qkv = inputs[1].is_absent() && inputs[2].is_absent();
        if inputs[1].is_absent() != inputs[2].is_absent() {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: key and value must both be present for unpacked Q/K/V or both absent for packed QKV".into(),
            ));
        }
        if inputs.get(10).is_some_and(|v| !v.is_absent()) {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: attention_bias is not yet supported".into(),
            ));
        }
        let head_sink = match inputs.get(11) {
            Some(view) if !view.is_absent() => {
                if view.shape != [self.num_heads] {
                    return Err(EpError::KernelFailed(format!(
                        "GroupQueryAttention: head_sink must have shape [{}], got {:?}",
                        self.num_heads, view.shape
                    )));
                }
                Some(to_dense_f32_widen("GroupQueryAttention", view)?.into_owned())
            }
            _ => None,
        };
        if inputs.get(12).is_some_and(|v| !v.is_absent())
            || inputs.get(13).is_some_and(|v| !v.is_absent())
        {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: quantized-cache k_scale/v_scale inputs are not yet supported"
                    .into(),
            ));
        }
        if self.local_window_size == 0 || self.local_window_size < -1 {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: local_window_size must be -1 or a positive integer".into(),
            ));
        }

        let (mut q, mut k, v) = if packed_qkv {
            Bhsd::from_packed_qkv(&inputs[0], self.num_heads, self.kv_num_heads)?
        } else {
            (
                Bhsd::from_bsh(&inputs[0], self.num_heads, "query")?,
                Bhsd::from_bsh(&inputs[1], self.kv_num_heads, "key")?,
                Bhsd::from_bsh(&inputs[2], self.kv_num_heads, "value")?,
            )
        };
        if q.batch != k.batch
            || q.batch != v.batch
            || k.seq != v.seq
            || k.dim != q.dim
            || v.dim != q.dim
        {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: incompatible query/key/value batch, sequence, or head dimensions".into(),
            ));
        }

        let has_past_key = !inputs[3].is_absent();
        let has_past_value = !inputs[4].is_absent();
        if has_past_key != has_past_value {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: past_key and past_value must be provided together".into(),
            ));
        }
        #[cfg(feature = "gqa_phase_profile")]
        let _widen_phase = phase_prof::Phase::start(&phase_prof::WIDEN_NS);
        let past_key = has_past_key
            .then(|| PastCache::from_cache(&inputs[3], self.kv_num_heads, "past_key"))
            .transpose()?;
        let past_value = has_past_value
            .then(|| PastCache::from_cache(&inputs[4], self.kv_num_heads, "past_value"))
            .transpose()?;
        #[cfg(feature = "gqa_phase_profile")]
        drop(_widen_phase);
        if let (Some(pk), Some(pv)) = (&past_key, &past_value)
            && (pk.batch != q.batch
                || pv.batch != q.batch
                || pk.seq != pv.seq
                || pk.dim != q.dim
                || pv.dim != q.dim)
        {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: past_key/past_value dimensions are incompatible with Q/K/V"
                    .into(),
            ));
        }

        let seqlens = normalized_sequence_lengths(&inputs[5], q.batch)?;
        if seqlens.iter().any(|&x| x < 0) {
            return Err(EpError::KernelFailed(
                "GroupQueryAttention: seqlens_k must be non-negative int32 [batch_size]".into(),
            ));
        }

        let total_sequence_length = scalar_i64(&inputs[6], "total_sequence_length")?;
        let totals: Vec<usize> = seqlens.iter().map(|&x| x as usize + 1).collect();
        if totals.iter().copied().max().unwrap_or(0) != total_sequence_length {
            return Err(EpError::KernelFailed(format!(
                "GroupQueryAttention: total_sequence_length {total_sequence_length} must equal max(seqlens_k + 1)"
            )));
        }
        let mut past_lengths = Vec::with_capacity(q.batch);
        let mut query_starts = Vec::with_capacity(q.batch);
        for &total in &totals {
            let past = total.checked_sub(k.seq).ok_or_else(|| {
                EpError::KernelFailed(
                    "GroupQueryAttention: seqlens_k + 1 is shorter than current key sequence"
                        .into(),
                )
            })?;
            if past > past_key.as_ref().map_or(0, |cache| cache.seq) {
                return Err(EpError::KernelFailed(
                    "GroupQueryAttention: effective past length exceeds past cache extent".into(),
                ));
            }
            past_lengths.push(past);
            query_starts.push(total.checked_sub(q.seq).ok_or_else(|| {
                EpError::KernelFailed(
                    "GroupQueryAttention: total sequence is shorter than query sequence".into(),
                )
            })?);
        }

        if self.do_rotary {
            let cos_view = inputs.get(7).filter(|v| !v.is_absent()).ok_or_else(|| {
                EpError::KernelFailed("GroupQueryAttention: do_rotary=1 requires cos_cache".into())
            })?;
            let sin_view = inputs.get(8).filter(|v| !v.is_absent()).ok_or_else(|| {
                EpError::KernelFailed("GroupQueryAttention: do_rotary=1 requires sin_cache".into())
            })?;
            if cos_view.shape.len() != 2 || sin_view.shape != cos_view.shape {
                return Err(EpError::KernelFailed(
                    "GroupQueryAttention: cos_cache and sin_cache must have equal rank-2 shapes"
                        .into(),
                ));
            }
            let rotary_half = cos_view.shape[1];
            let rotary_dim = rotary_half.checked_mul(2).ok_or_else(|| {
                EpError::KernelFailed(
                    "GroupQueryAttention: rotary cache dimension is too large".into(),
                )
            })?;
            if rotary_half == 0 || rotary_dim > q.dim {
                return Err(EpError::KernelFailed(format!(
                    "GroupQueryAttention: rotary cache dimension {rotary_half} implies rotary dimension {rotary_dim}, which must be positive and no larger than head_size {}",
                    q.dim
                )));
            }
            let explicit_position_ids = inputs.get(9).filter(|v| !v.is_absent());
            let query_positions = if let Some(position_ids) = explicit_position_ids {
                let ids = to_dense_i64(position_ids)?;
                if position_ids.shape != [q.batch, q.seq] || ids.iter().any(|&x| x < 0) {
                    return Err(EpError::KernelFailed(
                        "GroupQueryAttention: position_ids must be non-negative int64 [batch_size, sequence_length]".into(),
                    ));
                }
                ids.into_iter().map(|x| x as usize).collect()
            } else {
                let mut ids = Vec::with_capacity(q.batch * q.seq);
                for &total in &totals {
                    let start = total.checked_sub(q.seq).ok_or_else(|| {
                        EpError::KernelFailed(
                            "GroupQueryAttention: total sequence is shorter than query sequence"
                                .into(),
                        )
                    })?;
                    ids.extend((0..q.seq).map(|s| start + s));
                }
                ids
            };
            let key_positions = if explicit_position_ids.is_some() && k.seq == q.seq {
                query_positions.clone()
            } else {
                let mut ids = Vec::with_capacity(k.batch * k.seq);
                for &total in &totals {
                    let start = total.checked_sub(k.seq).ok_or_else(|| {
                        EpError::KernelFailed(
                            "GroupQueryAttention: total sequence is shorter than key sequence"
                                .into(),
                        )
                    })?;
                    ids.extend((0..k.seq).map(|s| start + s));
                }
                ids
            };
            let cache_rows = cos_view.shape[0];
            // Only positions up to the live context length are indexed; widening
            // the whole (often 32k-row) cache every call was the dominant GQA
            // decode cost. Bound the widen to the addressed row prefix.
            let max_position = query_positions
                .iter()
                .chain(key_positions.iter())
                .copied()
                .max()
                .unwrap_or(0);
            if max_position >= cache_rows {
                return Err(EpError::KernelFailed(format!(
                    "GroupQueryAttention: rotary position {max_position} exceeds cache rows {cache_rows}"
                )));
            }
            let rows_needed = max_position + 1;
            let cos =
                widen_rotary_prefix("GroupQueryAttention", cos_view, rows_needed, rotary_half)?;
            let sin =
                widen_rotary_prefix("GroupQueryAttention", sin_view, rows_needed, rotary_half)?;
            rotate(
                &mut q,
                &cos,
                &sin,
                rows_needed,
                rotary_dim,
                &query_positions,
                self.rotary_interleaved,
            )?;
            rotate(
                &mut k,
                &cos,
                &sin,
                rows_needed,
                rotary_dim,
                &key_positions,
                self.rotary_interleaved,
            )?;
        }

        let cache_dim = q.dim;
        #[cfg(feature = "gqa_phase_profile")]
        let _present_phase = phase_prof::Phase::start(&phase_prof::PRESENT_NS);
        let present_sequence_length = past_key.as_ref().map_or(total_sequence_length, |cache| {
            cache.seq.max(total_sequence_length)
        });
        let present_len = q.batch * self.kv_num_heads * present_sequence_length * cache_dim;

        // ── In-place persistent KV fast path ────────────────────────────────
        // When the session has bound each `present` output onto its `past`
        // input (a present==past device binding — the CPU analogue of the CUDA
        // in-place KV cache), the past prefix is ALREADY resident in the output
        // buffer at full physical capacity. Detect that purely *structurally* —
        // the present output pointer aliases the past input pointer, both are
        // contiguous f32, and capacity already covers the new total — then
        // append only the current step's K/V rows in place and attend directly
        // over the buffer. This eliminates the O(capacity) past widen/copy and
        // the entire present round-trip the copy path pays every token. Any
        // non-aliased call (every ordinary model/run and test) is byte-identical
        // to before because it falls through to the copy path below.
        let in_place = self.detect_inplace_kv(
            inputs,
            outputs,
            present_sequence_length,
            present_len,
            past_key.as_ref(),
        );
        if in_place {
            PRESENT_INPLACE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }

        // Owned present storage backs only the fall-back copy path; the in-place
        // and direct-write paths fill the aliased/graph output buffers and never
        // touch these.
        let direct_present = !in_place && self.detect_direct_present(inputs, outputs, present_len);
        let inplace_half = if in_place || direct_present {
            None
        } else {
            self.detect_inplace_kv_half(
                inputs,
                outputs,
                present_sequence_length,
                present_len,
                past_key.as_ref(),
            )
        };
        let owned_present_k: Vec<f32>;
        let owned_present_v: Vec<f32>;
        let (present_k, present_v, attn_seq_len): (&[f32], &[f32], usize) = if in_place {
            let pk_ptr = outputs[1].data_ptr_mut::<f32>();
            let pv_ptr = outputs[2].data_ptr_mut::<f32>();
            // Release the immutable past borrows before mutating the aliased
            // buffer: past_key/past_value view the SAME memory as pk_ptr/pv_ptr,
            // so no live `&[f32]` may coexist with the `&mut [f32]` below.
            drop(past_key);
            drop(past_value);
            // SAFETY: `detect_inplace_kv` proved outputs[1]/[2] are contiguous
            // f32 buffers of exactly `present_len` elements. They are the graph
            // outputs, exclusively owned by this kernel invocation. The past
            // prefix [0, past_len) per head is already resident from prior steps;
            // we write only the current [past_len, total) rows, all within each
            // head's [0, present_sequence_length) region, and never read
            // uninitialized capacity (attention is causal-bounded to `total`).
            let present_k = unsafe { std::slice::from_raw_parts_mut(pk_ptr, present_len) };
            let present_v = unsafe { std::slice::from_raw_parts_mut(pv_ptr, present_len) };
            for (b, &past_len) in past_lengths.iter().enumerate() {
                for h in 0..self.kv_num_heads {
                    let head = b * self.kv_num_heads + h;
                    let dst_base = head * present_sequence_length * cache_dim;
                    let cur = k.seq * cache_dim;
                    let dst_cur = dst_base + past_len * cache_dim;
                    let src_cur = head * k.seq * cache_dim;
                    present_k[dst_cur..dst_cur + cur]
                        .copy_from_slice(&k.data[src_cur..src_cur + cur]);
                    present_v[dst_cur..dst_cur + cur]
                        .copy_from_slice(&v.data[src_cur..src_cur + cur]);
                }
            }
            (&*present_k, &*present_v, present_sequence_length)
        } else if let Some(kind) = inplace_half {
            PRESENT_INPLACE_HALF_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let pk_ptr = outputs[1].data_ptr_mut::<u16>();
            let pv_ptr = outputs[2].data_ptr_mut::<u16>();
            // Release the immutable past borrows before mutating the aliased
            // cache: past_key/past_value view the SAME memory as pk_ptr/pv_ptr,
            // so no live borrow may coexist with the `&mut [u16]` below.
            drop(past_key);
            drop(past_value);
            // SAFETY: `detect_inplace_kv_half` proved outputs[1]/[2] are
            // contiguous 16-bit buffers of exactly `present_len` elements,
            // structurally aliased with inputs[3]/[4] and disjoint from each
            // other. They are the graph outputs, exclusively owned by this
            // kernel invocation. `append_and_widen_half` writes only the current
            // [past_len, total) rows and reads only [0, past_len), which prior
            // steps have initialised — never the unattended capacity beyond
            // `total`.
            let half_k = unsafe { std::slice::from_raw_parts_mut(pk_ptr, present_len) };
            let half_v = unsafe { std::slice::from_raw_parts_mut(pv_ptr, present_len) };
            // Compact attention scratch to the live `total_sequence_length`
            // rather than full physical capacity `present_sequence_length`.
            let attn_seq_len = total_sequence_length;
            let attn_len = q.batch * self.kv_num_heads * attn_seq_len * cache_dim;
            let mut scratch_k = vec![0.0f32; attn_len];
            let mut scratch_v = vec![0.0f32; attn_len];
            self.append_and_widen_half(
                kind,
                half_k,
                half_v,
                &mut scratch_k,
                &mut scratch_v,
                &k,
                &v,
                &past_lengths,
                present_sequence_length,
                attn_seq_len,
                cache_dim,
            );
            owned_present_k = scratch_k;
            owned_present_v = scratch_v;
            (&owned_present_k[..], &owned_present_v[..], attn_seq_len)
        } else if direct_present {
            PRESENT_DIRECT_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // No present==past binding, but the graph's present outputs are
            // plain contiguous f32 buffers that overlap nothing we read: build
            // the cache straight inside them and skip the trailing round-trip.
            let pk_ptr = outputs[1].data_ptr_mut::<f32>();
            let pv_ptr = outputs[2].data_ptr_mut::<f32>();
            // SAFETY: `detect_direct_present` proved outputs[1]/[2] are valid,
            // contiguous, non-absent f32 buffers of exactly `present_len`
            // elements that do not overlap each other or any input this kernel
            // reads. They are graph outputs, exclusively owned by this kernel
            // invocation. `fill_present` writes every element in
            // [0, present_sequence_length) per (batch, kv-head) before any read.
            let present_k = unsafe { std::slice::from_raw_parts_mut(pk_ptr, present_len) };
            let present_v = unsafe { std::slice::from_raw_parts_mut(pv_ptr, present_len) };
            self.fill_present(
                present_k,
                present_v,
                past_key.as_ref(),
                past_value.as_ref(),
                &k,
                &v,
                &past_lengths,
                &totals,
                present_sequence_length,
                cache_dim,
            );
            (&*present_k, &*present_v, present_sequence_length)
        } else {
            PRESENT_SCRATCH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // `fill_present` writes every attended row and explicitly zeroes the
            // unattended tail, so the scratch never needs pre-zeroing.
            let mut present_k = Vec::<f32>::with_capacity(present_len);
            let mut present_v = Vec::<f32>::with_capacity(present_len);
            // SAFETY: `fill_present` writes all `present_len` elements of both
            // buffers — the past prefix, the current span and the zeroed tail
            // together cover [0, present_sequence_length) for every (batch,
            // kv-head) — before attention or the output narrow reads them.
            unsafe {
                present_k.set_len(present_len);
                present_v.set_len(present_len);
            }
            self.fill_present(
                &mut present_k,
                &mut present_v,
                past_key.as_ref(),
                past_value.as_ref(),
                &k,
                &v,
                &past_lengths,
                &totals,
                present_sequence_length,
                cache_dim,
            );
            owned_present_k = present_k;
            owned_present_v = present_v;
            (
                &owned_present_k[..],
                &owned_present_v[..],
                present_sequence_length,
            )
        };

        let scale = self
            .scale
            .filter(|&scale| scale != 0.0)
            .unwrap_or_else(|| 1.0 / (cache_dim as f32).sqrt());
        #[cfg(feature = "gqa_phase_profile")]
        {
            drop(_present_phase);
        }
        #[cfg(feature = "gqa_phase_profile")]
        let _attn_phase = phase_prof::Phase::start(&phase_prof::ATTN_NS);
        let group = self.num_heads / self.kv_num_heads;
        let attention_rows = q.batch * q.seq * self.num_heads;
        let mut y_bhsd = vec![0.0; attention_rows * v.dim];
        let compute_row = |b: usize, qh: usize, qs: usize, output_row: &mut [f32]| {
            let kvh = qh / group;
            let causal_limit = query_starts[b] + qs;
            let local_start = if self.local_window_size > 0 {
                (causal_limit + 1).saturating_sub(self.local_window_size as usize)
            } else {
                0
            };
            let q_base = ((b * self.num_heads + qh) * q.seq + qs) * cache_dim;
            let q_row = &q.data[q_base..q_base + cache_dim];
            let kv_head_base = (b * self.kv_num_heads + kvh) * attn_seq_len;
            let k_head =
                &present_k[kv_head_base * cache_dim..(kv_head_base + attn_seq_len) * cache_dim];
            let v_head = &present_v[kv_head_base * v.dim..(kv_head_base + attn_seq_len) * v.dim];
            sdpa_decode_row(
                q_row,
                k_head,
                v_head,
                attn_seq_len,
                local_start,
                causal_limit + 1,
                scale,
                (self.softcap != 0.0).then_some(self.softcap),
                SoftmaxExp::F64Intermediate,
                head_sink.as_ref().map(|sink| sink[qh]),
                output_row,
            );
        };
        let attention_work = attention_rows
            .saturating_mul(total_sequence_length)
            .saturating_mul(cache_dim);
        let worker_count = crate::kernels::matmul_nbits::active_decode_worker_count();
        // KV-group fusion (M=1 decode): every query head in a GQA group attends
        // the *same* KV head over the *same* window, so scoring them one row at
        // a time streams the KV cache `group` times per layer per token. At M=1
        // the window is a GEMV (~2 flops per loaded float), so that repeat
        // traffic — not the arithmetic — is the cost. `sdpa_decode_group` runs
        // the whole group in one pass over K and V, cutting KV bytes by `group`
        // while performing bit-identical arithmetic per head.
        //
        // The fusion costs parallelism: it collapses `batch * num_heads` tasks
        // into `batch * kv_num_heads`. Measured on an 8-worker decode pool,
        // starving the pool dominates the traffic saving by a wide margin — a
        // 2-KV-head geometry runs ~2.6x *slower* fused, a 4-KV-head one ~1.7x
        // slower. And while the attended KV still fits the last-level cache the
        // repeat reads are cheap, so the saving does not pay for the fused
        // path's score-buffer traffic. Both conditions must hold; see
        // `group_fusion_saturates_pool` and `group_fusion_pays_for_traffic`.
        //
        // Measured end to end on Qwen3-0.6B-int4 at ~11.8k context with
        // `NXRT_CPU_DECODE_THREADS=8` (the only batch-1 configuration on a
        // 16-core host where both gates open): median per-pair ratio 1.31x over
        // 5 interleaved trials, token output identical in every run. Note this
        // does not beat the *default* 16-worker per-head config (129 ms/token) —
        // narrowing the pool to reach the gate costs more than the fusion
        // returns at batch 1. It is a win within a given decode width, not a new
        // best configuration, which is part of why the path is opt-in.
        let attended_window = fused_attended_window(total_sequence_length, self.local_window_size);
        let group_fused = q.seq == 1
            && group > 1
            && group_fusion_saturates_pool(q.batch * self.kv_num_heads, worker_count)
            && group_fusion_pays_for_traffic(
                attended_window,
                cache_dim,
                v.dim,
                q.batch * self.kv_num_heads,
            )
            && group_fusion_enabled();
        let compute_group = |b: usize, kvh: usize, out_block: &mut [f32], scores: &mut Vec<f32>| {
            let causal_limit = query_starts[b];
            let local_start = if self.local_window_size > 0 {
                (causal_limit + 1).saturating_sub(self.local_window_size as usize)
            } else {
                0
            };
            let q_base = (b * self.num_heads + kvh * group) * cache_dim;
            let q_group = &q.data[q_base..q_base + group * cache_dim];
            let kv_head_base = (b * self.kv_num_heads + kvh) * attn_seq_len;
            let k_head =
                &present_k[kv_head_base * cache_dim..(kv_head_base + attn_seq_len) * cache_dim];
            let v_head = &present_v[kv_head_base * v.dim..(kv_head_base + attn_seq_len) * v.dim];
            sdpa_decode_group(
                q_group,
                k_head,
                v_head,
                attn_seq_len,
                group,
                cache_dim,
                v.dim,
                local_start,
                causal_limit + 1,
                scale,
                (self.softcap != 0.0).then_some(self.softcap),
                SoftmaxExp::F64Intermediate,
                head_sink
                    .as_deref()
                    .map(|sink| &sink[kvh * group..kvh * group + group]),
                out_block,
                scores,
            );
        };
        // Flash-decoding (split-KV): when the attended window is long and the
        // decode pool has more workers than query heads, the per-head schedule
        // leaves cores idle (it parallelizes only over `attention_rows`). Split
        // each head's window into `split_count` contiguous KV chunks so those
        // idle cores stream the KV cache in parallel, then combine the per-chunk
        // softmax partials with the online-rescale reduction.
        let split_count = if attention_rows >= 1
            && worker_count > attention_rows
            && total_sequence_length >= SPLIT_MIN_KV
        {
            // One idle-core budget per head (floored): only split when there is
            // real headroom past the per-head schedule.
            let cores_per_head = worker_count / attention_rows;
            // Keep each chunk above the fork-join grain floor.
            let grain_limit = (total_sequence_length / SPLIT_MIN_CHUNK).max(1);
            cores_per_head.min(grain_limit)
        } else {
            1
        };
        if split_count > 1 {
            ATTENTION_SPLIT_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let v_head_size = v.dim;
            let num_tasks = attention_rows * split_count;
            let mut partials = vec![
                DecodePartial {
                    max: f64::NEG_INFINITY,
                    sum: 0.0,
                };
                num_tasks
            ];
            let mut partial_outputs = vec![0.0f64; num_tasks * v_head_size];
            let scratch = SplitPartialScratch {
                partials: partials.as_mut_ptr(),
                outputs: partial_outputs.as_mut_ptr(),
            };
            let scratch = &scratch;
            let softcap = (self.softcap != 0.0).then_some(self.softcap);
            crate::kernels::matmul_nbits::decode_parallel_index_tasks(num_tasks, |task_index| {
                let row_index = task_index / split_count;
                let chunk = task_index % split_count;
                let b = row_index / (self.num_heads * q.seq);
                let row_in_batch = row_index % (self.num_heads * q.seq);
                let qh = row_in_batch / q.seq;
                let qs = row_in_batch % q.seq;
                let kvh = qh / group;
                let causal_limit = query_starts[b] + qs;
                let local_start = if self.local_window_size > 0 {
                    (causal_limit + 1).saturating_sub(self.local_window_size as usize)
                } else {
                    0
                };
                let (chunk_lo, chunk_hi) =
                    split_chunk_bounds(local_start, causal_limit + 1, split_count, chunk);
                let q_base = ((b * self.num_heads + qh) * q.seq + qs) * cache_dim;
                let q_row = &q.data[q_base..q_base + cache_dim];
                let kv_head_base = (b * self.kv_num_heads + kvh) * attn_seq_len;
                let k_head =
                    &present_k[kv_head_base * cache_dim..(kv_head_base + attn_seq_len) * cache_dim];
                let v_head = &present_v
                    [kv_head_base * v_head_size..(kv_head_base + attn_seq_len) * v_head_size];
                // SAFETY: this task owns slot `task_index` exclusively (each
                // index runs once), so these writes never alias another task.
                let partial_output = unsafe {
                    std::slice::from_raw_parts_mut(
                        scratch.outputs.add(task_index * v_head_size),
                        v_head_size,
                    )
                };
                let partial = sdpa_decode_partial(
                    q_row,
                    k_head,
                    v_head,
                    attn_seq_len,
                    chunk_lo,
                    chunk_hi,
                    scale,
                    softcap,
                    partial_output,
                );
                unsafe {
                    *scratch.partials.add(task_index) = partial;
                }
            });
            for row_index in 0..attention_rows {
                let base = row_index * split_count;
                let row_in_batch = row_index % (self.num_heads * q.seq);
                let qh = row_in_batch / q.seq;
                let output_slot =
                    &mut y_bhsd[row_index * v_head_size..(row_index + 1) * v_head_size];
                match head_sink.as_ref().map(|sink| sink[qh]) {
                    // The learned attention sink contributes no value vector,
                    // only a softmax denominator term (see
                    // `sdpa_decode_row_accessor`'s doc comment). Modeled here as
                    // one extra synthetic split-K chunk whose "max" is the sink
                    // logit, "sum" is 1 (so its rescaled contribution to the
                    // combined denominator is exactly `exp(sink - global_max)`),
                    // and whose value accumulator is all-zero -- `
                    // combine_decode_partials`'s existing online-rescale formula
                    // folds it in with no changes to that function itself.
                    Some(sink_value) => {
                        let mut row_partials = partials[base..base + split_count].to_vec();
                        row_partials.push(DecodePartial {
                            max: sink_value as f64,
                            sum: 1.0,
                        });
                        let mut row_outputs = partial_outputs
                            [base * v_head_size..(base + split_count) * v_head_size]
                            .to_vec();
                        row_outputs.extend(std::iter::repeat_n(0.0f64, v_head_size));
                        combine_decode_partials(
                            &row_partials,
                            &row_outputs,
                            v_head_size,
                            output_slot,
                        );
                    }
                    None => {
                        combine_decode_partials(
                            &partials[base..base + split_count],
                            &partial_outputs
                                [base * v_head_size..(base + split_count) * v_head_size],
                            v_head_size,
                            output_slot,
                        );
                    }
                }
            }
        } else if group_fused {
            // One task per `(batch, kv_head)` group; each writes the `group`
            // contiguous output rows of that group (`q_seq == 1`, so a query
            // head's single output row sits at `(b * num_heads + qh) * v.dim`
            // and the group's rows are adjacent).
            let group_rows = q.batch * self.kv_num_heads;
            GROUP_FUSED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if group_rows > 1 && attention_work >= MIN_PARALLEL_ATTENTION_WORK {
                // One `group * window` score buffer per *worker*, not per task:
                // the closure runs once per group, so allocating inside it
                // would put a multi-hundred-KiB malloc in the decode hot loop.
                thread_local! {
                    static GROUP_SCORES: std::cell::RefCell<Vec<f32>> =
                        const { std::cell::RefCell::new(Vec::new()) };
                }
                crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
                    &mut y_bhsd,
                    group * v.dim,
                    group_rows,
                    |row_index, out_block| {
                        let b = row_index / self.kv_num_heads;
                        let kvh = row_index % self.kv_num_heads;
                        GROUP_SCORES.with(|scores| {
                            compute_group(b, kvh, out_block, &mut scores.borrow_mut());
                        });
                    },
                );
            } else {
                let mut scores = Vec::new();
                for b in 0..q.batch {
                    for kvh in 0..self.kv_num_heads {
                        let base = (b * self.kv_num_heads + kvh) * group * v.dim;
                        compute_group(b, kvh, &mut y_bhsd[base..base + group * v.dim], &mut scores);
                    }
                }
            }
        } else if attention_rows > 1 && attention_work >= MIN_PARALLEL_ATTENTION_WORK {
            // Route through the active decode pool (the same resident workers the
            // MatMulNBits projections use). Under the persistent SPMD scope this
            // avoids falling to the global Rayon pool, which would contend with
            // the SPMD pool's pinned, spinning workers; under numa-split/flat
            // scopes it runs on their bounded pool exactly as before.
            crate::kernels::matmul_nbits::decode_parallel_output_row_blocks(
                &mut y_bhsd,
                v.dim,
                attention_rows,
                |row_index, output_row| {
                    let b = row_index / (self.num_heads * q.seq);
                    let row_in_batch = row_index % (self.num_heads * q.seq);
                    let qh = row_in_batch / q.seq;
                    let qs = row_in_batch % q.seq;
                    compute_row(b, qh, qs, output_row);
                },
            );
        } else {
            for b in 0..q.batch {
                for qh in 0..self.num_heads {
                    for qs in 0..q.seq {
                        let row_index = (b * self.num_heads + qh) * q.seq + qs;
                        compute_row(
                            b,
                            qh,
                            qs,
                            &mut y_bhsd[row_index * v.dim..(row_index + 1) * v.dim],
                        );
                    }
                }
            }
        }
        #[cfg(feature = "gqa_phase_profile")]
        {
            drop(_attn_phase);
        }
        #[cfg(feature = "gqa_phase_profile")]
        let _out_phase = phase_prof::Phase::start(&phase_prof::OUT_NS);
        // When `q.seq == 1` or `self.num_heads == 1`, `[B, H, S, D]` and
        // `[B, S, H, D]` have identical memory order, so write straight from
        // `y_bhsd` without allocating a copy.
        let transposed_output;
        let output: &[f32] = if q.seq == 1 || self.num_heads == 1 {
            &y_bhsd
        } else {
            let mut reordered = vec![0.0; y_bhsd.len()];
            for b in 0..q.batch {
                for s in 0..q.seq {
                    for h in 0..self.num_heads {
                        let dst = ((b * q.seq + s) * self.num_heads + h) * v.dim;
                        let src = ((b * self.num_heads + h) * q.seq + s) * v.dim;
                        reordered[dst..dst + v.dim].copy_from_slice(&y_bhsd[src..src + v.dim]);
                    }
                }
            }
            transposed_output = reordered;
            &transposed_output
        };
        let decode_fast_write = q.seq == 1 && k.seq == 1;
        if decode_fast_write {
            write_decode_output(&mut outputs[0], output)?;
        } else {
            write_dense_f32_narrow("GroupQueryAttention", &mut outputs[0], output)?;
        }
        // In the in-place, half-precision append and direct-write paths the
        // present outputs ARE the buffers we just filled, so re-emitting them
        // would be a redundant self-copy — skip it. Only the owned-scratch path
        // materializes here.
        if !in_place && !direct_present && inplace_half.is_none() {
            if outputs.len() >= 2 {
                if decode_fast_write {
                    write_decode_output(&mut outputs[1], present_k)?;
                } else {
                    write_dense_f32_narrow("GroupQueryAttention", &mut outputs[1], present_k)?;
                }
            }
            if outputs.len() >= 3 {
                if decode_fast_write {
                    write_decode_output(&mut outputs[2], present_v)?;
                } else {
                    write_dense_f32_narrow("GroupQueryAttention", &mut outputs[2], present_v)?;
                }
            }
        }
        #[cfg(feature = "gqa_phase_profile")]
        {
            drop(_out_phase);
            drop(_total_phase);
            phase_prof::tick();
        }
        Ok(())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    /// GQA FLOPs are `4 * head_size * batch * num_heads * seq_q * seq_k`
    /// (see [`crate::kernels::flops::gqa_flops`]). We deliberately return `None`:
    /// the dominant factor `seq_k` is the KV-cache occupancy, which the op
    /// receives as the runtime **value** inputs `seqlens_k` (input 5) and
    /// `total_sequence_length` (input 6), not as a static tensor shape. It
    /// therefore cannot be known at kernel-build time. Per issue #995 the honest
    /// representation of an unmeasurable quantity is `None`, never a fabricated
    /// number; the cost model computes the real figure via `gqa_flops` once the
    /// KV length is known at placement/runtime.
    fn estimated_flops(&self) -> Option<u64> {
        None
    }
}

/// Normalize the one exporter layout that is unambiguous: a rank-zero
/// `seqlens_k` represents the sole row of a unit batch.
pub(super) fn normalized_sequence_lengths(view: &TensorView, batch: usize) -> Result<Vec<i64>> {
    if view.dtype != nxrt_ir::DataType::Int32 {
        return Err(EpError::KernelFailed(format!(
            "GroupQueryAttention: seqlens_k must be int32, got {:?}",
            view.dtype
        )));
    }
    let scalar = view.shape.is_empty() && view.numel() == 1;
    if scalar {
        if batch == 1 {
            return to_dense_i64(view);
        }
        return Err(EpError::KernelFailed(format!(
            "GroupQueryAttention: scalar seqlens_k can only be promoted to [1] when batch_size is 1, got batch_size {batch}; provide int32 [batch_size] values for every row"
        )));
    }
    if view.shape != [batch] && view.shape != [batch, 1] {
        return Err(EpError::KernelFailed(format!(
            "GroupQueryAttention: seqlens_k must be int32 [batch_size], [batch_size, 1], or a scalar for batch_size 1; got shape {:?}",
            view.shape
        )));
    }
    to_dense_i64(view)
}
