use super::*;

pub(super) fn paged_attention_op(
    ctx: &mut TranslationContext,
    n: &NodeDesc,
) -> Result<(), MlxError> {
    let num_heads = attr_int(n, "num_heads", 0) as i32;
    let kv_heads = attr_int(n, "kv_num_heads", 0) as i32;
    let do_rotary = attr_int(n, "do_rotary", 0) != 0;
    let interleaved = attr_int(n, "rotary_interleaved", 0) != 0;
    let latent = n
        .strings
        .get("kv_cache_layout")
        .map(String::as_str)
        .unwrap_or("SEPARATE")
        == "LATENT";
    if num_heads <= 0 || kv_heads <= 0 || num_heads % kv_heads != 0 {
        return Err("PagedAttention: bad num_heads/kv_num_heads".to_string());
    }
    let f32t = mlx::mlx_dtype__MLX_FLOAT32;

    let input_q = ctx.resolve(&n.inputs[0])?;
    let packed = !present(n, 1) && !present(n, 2);
    let input_shape = ctx.shape_of(input_q);
    let packed_head = input_shape[1] / (num_heads + 2 * kv_heads);
    let (q, key, value) = if packed {
        let q_end = num_heads * packed_head;
        let k_end = q_end + kv_heads * packed_head;
        (
            slice(ctx, input_q, &[0, 0], &[input_shape[0], q_end])?,
            slice(ctx, input_q, &[0, q_end], &[input_shape[0], k_end])?,
            Some(slice(ctx, input_q, &[0, k_end], &input_shape)?),
        )
    } else {
        (
            input_q,
            ctx.resolve(&n.inputs[1])?,
            if latent {
                None
            } else {
                Some(ctx.resolve(&n.inputs[2])?)
            },
        )
    };
    let out_dt = ctx.dtype_of(q);
    let qs = ctx.shape_of(q); // [num_tokens, hidden]
    let hidden = qs[1];
    let head = hidden / num_heads;
    let v_head = match attr_int(n, "v_head_size", 0) as i32 {
        0 => head,
        value => value,
    };
    let kv_hidden = kv_heads * head;
    let v_hidden = kv_heads * v_head;
    let out_hidden = num_heads * v_head;
    let scale = attr_scale(n, head);
    let g = num_heads / kv_heads;

    let mut kcache = ctx.resolve(&n.inputs[3])?;
    let mut vcache = if latent {
        None
    } else {
        Some(ctx.resolve(&n.inputs[4])?)
    };
    let original_kcache = kcache;
    let original_vcache = vcache;
    let kquant = QuantizedCache::resolve(ctx, n, 0, true, kv_heads, head)?;
    let vquant = if latent {
        None
    } else {
        QuantizedCache::resolve(ctx, n, 1, true, kv_heads, v_head)?
    };
    let cache_head = kquant.map_or(head, |q| q.width);
    let vcache_head = vquant.map_or(v_head, |q| q.width);
    let cshape = ctx.shape_of(kcache); // [num_blocks, block_size, kv, head]
    let vcshape = vcache.map(|cache| ctx.shape_of(cache));
    let block_size = cshape[1];
    if cshape[0] <= 0 || block_size <= 0 || vcshape.as_ref().is_some_and(|s| s[..3] != cshape[..3])
    {
        return Err("PagedAttention: caches require matching positive block geometry".to_string());
    }

    // Data-dependent control tensors, read host-side (this op is forced onto the eager path).
    let cum = read_int_input(ctx, &n.inputs[5])?; // [batch+1]
    let past = read_int_input(ctx, &n.inputs[6])?; // [batch]
    let bt = read_int_input(ctx, &n.inputs[7])?; // [batch, max_blocks] flattened
    if cum.len() < 2 {
        return Err(
            "PagedAttention: cumulative_sequence_length must have length batch+1".to_string(),
        );
    }
    let batch = cum.len() - 1;
    let block_table = ctx.resolve(&n.inputs[7])?;
    let bt_shape = ctx.shape_of(block_table);
    if past.len() != batch
        || bt_shape.len() != 2
        || bt_shape[0] != batch as i32
        || cum[0] != 0
        || cum[batch] != qs[0] as i64
        || cum.windows(2).any(|v| v[0] < 0 || v[0] > v[1])
        || past.iter().any(|&v| v < 0 || v > i32::MAX as i64)
    {
        return Err(
            "PagedAttention: inconsistent cumulative lengths, past lengths or block table"
                .to_string(),
        );
    }
    let max_blocks = bt.len() / batch;
    let slot_mapping = if present(n, 10) {
        Some(read_int_input(ctx, &n.inputs[10])?)
    } else {
        None
    };
    if slot_mapping.as_ref().is_some_and(|slots| {
        slots.len() != qs[0] as usize
            || slots
                .iter()
                .any(|&slot| slot < -1 || slot >= cshape[0] as i64 * block_size as i64)
    }) {
        return Err(
            "PagedAttention: slot_mapping must contain -1 or valid physical cache slots"
                .to_string(),
        );
    }
    for b in 0..batch {
        let total = past[b] + cum[b + 1] - cum[b];
        if total > i32::MAX as i64 || total > max_blocks as i64 * block_size as i64 {
            return Err("PagedAttention: sequence exceeds block table capacity".to_string());
        }
        let needed = (total + block_size as i64 - 1) / block_size as i64;
        if bt[b * max_blocks..b * max_blocks + needed as usize]
            .iter()
            .any(|&block| block < 0 || block >= cshape[0] as i64)
        {
            return Err(
                "PagedAttention: block table contains an invalid physical block".to_string(),
            );
        }
    }
    let head_sink = if present(n, 11) {
        Some(ctx.resolve(&n.inputs[11])?)
    } else {
        None
    };
    let q_norm = if present(n, 12) {
        Some((
            ctx.resolve(&n.inputs[12])?,
            ctx.resolve(&n.inputs[13])?,
            n.floats.get("qk_norm_epsilon").copied().unwrap_or(1e-6),
        ))
    } else {
        None
    };
    let mut cache_updated = false;
    let mut written_slots = Vec::new();
    let mut key_patches = Vec::new();
    let mut value_patches = Vec::new();

    // The cache is [max_seq, rotary_dim/2]; consume its exact values, including reduced precision.
    let rope = if do_rotary {
        let cos = ctx.resolve(&n.inputs[8])?;
        let sin = ctx.resolve(&n.inputs[9])?;
        let half = ctx.shape_of(cos)[1];
        Some((cos, sin, 2 * half))
    } else {
        None
    };

    let mut prepared = Vec::new();
    let mut deferred_scatter: Option<(mlx::mlx_array, mlx::mlx_array, Option<mlx::mlx_array>)> =
        None;
    for b in 0..batch {
        let s0 = cum[b] as i32;
        let s1 = cum[b + 1] as i32;
        let nq = s1 - s0;
        if nq <= 0 {
            continue;
        }
        let pastb = past[b] as i32;

        // Slice this sequence's packed rows and split into [1, heads, nq, head].
        let qb = slice(ctx, q, &[s0, 0], &[s1, hidden])?;
        let qb = ctx.reshape(qb, &[1, nq, hidden])?;
        let mut qh = split_heads(ctx, qb, 1, nq, num_heads, head)?; // [1,H,nq,head]
        let kb = slice(ctx, key, &[s0, 0], &[s1, kv_hidden])?;
        let kb = ctx.reshape(kb, &[1, nq, kv_hidden])?;
        let mut kh_new = split_heads(ctx, kb, 1, nq, kv_heads, head)?; // [1,kv,nq,head]
        let separate_vh_new = if let Some(value) = value {
            let vb = slice(ctx, value, &[s0, 0], &[s1, v_hidden])?;
            let vb = ctx.reshape(vb, &[1, nq, v_hidden])?;
            Some(split_heads(ctx, vb, 1, nq, kv_heads, v_head)?)
        } else {
            None
        };

        if let Some((qw, kw, eps)) = q_norm {
            qh = ctx.emit(|res, st| unsafe { mlx::mlx_fast_rms_norm(res, qh, qw, eps, st) })?;
            kh_new =
                ctx.emit(|res, st| unsafe { mlx::mlx_fast_rms_norm(res, kh_new, kw, eps, st) })?;
        }

        // RoPE the new Q and K at absolute positions [past, total).
        if let Some((cos, sin, rot)) = rope {
            let offset = attr_int(n, "rotary_offset", 0) as i32;
            qh = rope_with_offset(ctx, qh, head, rot, offset, interleaved, pastb, cos, sin)?;
            kh_new =
                rope_with_offset(ctx, kh_new, head, rot, offset, interleaved, pastb, cos, sin)?;
        }
        let vh_new = if latent {
            slice(ctx, kh_new, &[0, 0, 0, 0], &[1, kv_heads, nq, v_head])?
        } else {
            separate_vh_new.unwrap()
        };

        let mut write_slots = Vec::with_capacity(nq as usize);
        let mut write_rows = Vec::with_capacity(nq as usize);
        for j in 0..nq as usize {
            let token = s0 as usize + j;
            let slot = if let Some(ref mapping) = slot_mapping {
                mapping[token]
            } else {
                let logical = pastb as usize + j;
                let physical_block = bt[b * max_blocks + logical / block_size as usize];
                physical_block * block_size as i64 + (logical % block_size as usize) as i64
            };
            if slot >= 0 {
                write_slots.push(slot as i32);
                write_rows.push(j as i32);
            }
        }
        if !write_slots.is_empty() {
            written_slots.extend(write_slots.iter().map(|&slot| slot as usize));
            let row_idx =
                (write_rows.len() != nq as usize).then(|| i32_host_array(ctx, &write_rows));
            let slot_idx = i32_host_array(ctx, &write_slots);
            let knew = ctx.transpose(kh_new, &[0, 2, 1, 3])?;
            let knew = ctx.reshape(knew, &[nq, kv_heads, head])?;
            let knew = if let Some(row_idx) = row_idx {
                ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, knew, row_idx, 0, st) })?
            } else {
                knew
            };
            let knew = ctx.reshape(knew, &[write_slots.len() as i32, 1, kv_heads, head])?;
            let knew = if let Some(quant) = kquant {
                quant.encode(ctx, knew)?
            } else {
                knew
            };
            key_patches.push(knew);
            let vnew_patch = if vcache.is_some() {
                let vnew = ctx.transpose(vh_new, &[0, 2, 1, 3])?;
                let vnew = ctx.reshape(vnew, &[nq, kv_heads, v_head])?;
                let vnew = if let Some(row_idx) = row_idx {
                    ctx.emit(|res, st| unsafe { mlx::mlx_take_axis(res, vnew, row_idx, 0, st) })?
                } else {
                    vnew
                };
                let vnew = ctx.reshape(vnew, &[write_slots.len() as i32, 1, kv_heads, v_head])?;
                let vnew = if let Some(quant) = vquant {
                    quant.encode(ctx, vnew)?
                } else {
                    vnew
                };
                value_patches.push(vnew);
                Some(vnew)
            } else {
                None
            };
            if batch == 1 {
                deferred_scatter = Some((slot_idx, knew, vnew_patch));
            } else {
                let flat_slots = cshape[0] * block_size;
                let kc = ctx.reshape(kcache, &[flat_slots, kv_heads, cache_head])?;
                let kc = ctx.emit(|res, st| unsafe {
                    mlx::mlx_scatter_single(res, kc, slot_idx, knew, 0, st)
                })?;
                kcache = ctx.reshape(kc, &cshape)?;
                if let (Some(current_vcache), Some(vnew)) = (vcache, vnew_patch) {
                    let vc = ctx.reshape(current_vcache, &[flat_slots, kv_heads, vcache_head])?;
                    let vc = ctx.emit(|res, st| unsafe {
                        mlx::mlx_scatter_single(res, vc, slot_idx, vnew, 0, st)
                    })?;
                    vcache = Some(ctx.reshape(vc, vcshape.as_ref().unwrap())?);
                }
            }
            cache_updated = true;
        }
        prepared.push((b, nq, pastb, qh, kh_new, vh_new));
    }

    let materialize_scatter =
        |ctx: &mut TranslationContext,
         deferred: &mut Option<(mlx::mlx_array, mlx::mlx_array, Option<mlx::mlx_array>)>,
         kcache: &mut mlx::mlx_array,
         vcache: &mut Option<mlx::mlx_array>|
         -> Result<(), MlxError> {
            if let Some((slot_idx, knew, vnew_patch)) = deferred.take() {
                let flat_slots = cshape[0] * block_size;
                let kc = ctx.reshape(*kcache, &[flat_slots, kv_heads, cache_head])?;
                let kc = ctx.emit(|res, st| unsafe {
                    mlx::mlx_scatter_single(res, kc, slot_idx, knew, 0, st)
                })?;
                *kcache = ctx.reshape(kc, &cshape)?;
                if let (Some(current_vcache), Some(vnew)) = (*vcache, vnew_patch) {
                    let vc = ctx.reshape(current_vcache, &[flat_slots, kv_heads, vcache_head])?;
                    let vc = ctx.emit(|res, st| unsafe {
                        mlx::mlx_scatter_single(res, vc, slot_idx, vnew, 0, st)
                    })?;
                    *vcache = Some(ctx.reshape(vc, vcshape.as_ref().unwrap())?);
                }
            }
            Ok(())
        };

    let window = attr_int(n, "local_window_size", -1) as i32;
    let causal = attr_int(n, "is_causal", 1) != 0;
    let softcap = n.floats.get("softcap").copied().unwrap_or(0.0);
    let distinct_pages = |b: usize, total: i32| -> bool {
        if total <= 0 {
            return false;
        }
        let used = ((total + block_size - 1) / block_size) as usize;
        if used > max_blocks {
            return false;
        }
        let max_pages = cshape[0] as usize;
        if max_pages <= 1024 {
            let mut bits = [0u64; 16];
            return (0..used).all(|i| {
                let page = bt[b * max_blocks + i];
                if page < 0 || (page as usize) >= max_pages {
                    return false;
                }
                let p = page as usize;
                let mask = 1u64 << (p & 63);
                let word = &mut bits[p >> 6];
                if (*word & mask) != 0 {
                    return false;
                }
                *word |= mask;
                true
            });
        }
        let mut seen = std::collections::HashSet::with_capacity(used);
        (0..used).all(|i| {
            let page = bt[b * max_blocks + i];
            page >= 0 && page < cshape[0] as i64 && seen.insert(page)
        })
    };
    let int8_scales = kquant
        .and_then(|q| q.channel_scales(ctx))
        .zip(vquant.and_then(|q| q.channel_scales(ctx)));
    let env_flag_set =
        |name: &str| std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty());
    let no_paged_direct = env_flag_set("ONNXRUNTIME_EP_MLX_NO_PAGED_DIRECT");
    let no_paged_patches = env_flag_set("ONNXRUNTIME_EP_MLX_NO_PAGED_PATCHES");
    let no_gpu_kv_scatter = env_flag_set("ONNXRUNTIME_EP_MLX_NO_GPU_KV_SCATTER");
    let has_sdpa_blocks = std::env::var_os("MLX_SDPA_BLOCKS").is_some();

    let direct_int8 = batch == 1
        && int8_scales.is_some()
        && !latent
        && n.inputs[3].source == crate::engine::Src::CtxInput
        && n.inputs[4].source == crate::engine::Src::CtxInput
        && causal
        && window <= 0
        && slot_mapping.is_none()
        && head_sink.is_none()
        && softcap == 0.0
        && (num_heads, kv_heads, head, v_head, block_size) == (24, 4, 256, 256, 256)
        && prepared
            .first()
            .is_some_and(|&(b, nq, pastb, qh, kh_new, vh_new)| {
                distinct_pages(b, pastb + nq)
                    && written_slots.len() == nq as usize
                    && [qh, kh_new, vh_new]
                        .iter()
                        .all(|&a| ctx.dtype_of(a) == mlx::mlx_dtype__MLX_FLOAT16)
            })
        && !no_paged_direct
        && super::super::paged_attention::gpu_stream(ctx)?;
    let unique_written_slots = if written_slots.len() <= 16 {
        (0..written_slots.len()).all(|i| !written_slots[i + 1..].contains(&written_slots[i]))
    } else {
        let mut seen = std::collections::HashSet::with_capacity(written_slots.len());
        written_slots.iter().all(|&slot| seen.insert(slot))
    };
    let cache_patches = batch == 1
        && ((kquant.is_none() && vquant.is_none()) || direct_int8)
        && !latent
        && unique_written_slots
        && !no_paged_patches;
    let mut outs: Vec<mlx::mlx_array> = Vec::new();
    for (b, nq, pastb, qh, kh_new, vh_new) in prepared {
        let total = pastb + nq;
        if direct_int8 && cache_patches {
            let (ks, vs) = int8_scales.unwrap();
            let position = i32_host_array(ctx, &[pastb, b as i32]);
            let distinct_kv_bindings = n.inputs[3].ctx_index != n.inputs[4].ctx_index
                && matches!(
                    (n.outputs.get(1), n.outputs.get(2)),
                    (Some(ko), Some(vo)) if ko.ctx_index != vo.ctx_index && ko.name != vo.name
                );
            let gpu_scatter = cache_updated
                && distinct_kv_bindings
                && !no_gpu_kv_scatter
                && ctx.can_gpu_scatter_kv_inplace(
                    &n.inputs[3],
                    original_kcache,
                    &written_slots,
                    n.outputs.get(1),
                )?
                && ctx.can_gpu_scatter_kv_inplace(
                    &n.inputs[4],
                    original_vcache.unwrap(),
                    &written_slots,
                    n.outputs.get(2),
                )?;
            let (o, scattered_on_gpu) = super::super::paged_attention::int8_attention(
                ctx,
                &[
                    qh,
                    original_kcache,
                    original_vcache.unwrap(),
                    block_table,
                    key_patches[0],
                    value_patches[0],
                    position,
                    ks,
                    vs,
                ],
                nq,
                total,
                scale,
                gpu_scatter,
            )?;
            if scattered_on_gpu {
                ctx.mark_gpu_scattered_kv(&n.inputs[3], original_kcache, n.outputs.get(1), o)?;
                ctx.mark_gpu_scattered_kv(
                    &n.inputs[4],
                    original_vcache.unwrap(),
                    n.outputs.get(2),
                    o,
                )?;
                kcache = original_kcache;
                vcache = original_vcache;
                deferred_scatter = None;
                cache_updated = false;
            }
            let o = if ctx.shape_of(o).len() == 2 {
                o
            } else {
                let o = ctx.transpose(o, &[0, 2, 1, 3])?;
                ctx.reshape(o, &[nq, out_hidden])?
            };
            outs.push(ctx.astype(o, out_dt)?);
            continue;
        }
        if (1..=8).contains(&nq)
            && !has_sdpa_blocks
            && head == v_head
            && matches!(head, 64 | 96 | 128 | 256)
            && !latent
            && kquant.is_none()
            && vquant.is_none()
            && head_sink.is_none()
            && softcap == 0.0
            && [
                qh,
                kh_new,
                vh_new,
                original_kcache,
                original_vcache.unwrap(),
            ]
            .iter()
            .all(|&a| ctx.dtype_of(a) == mlx::mlx_dtype__MLX_FLOAT16)
            && !no_paged_direct
            && super::super::paged_attention::gpu_stream(ctx)?
        {
            if !cache_patches {
                materialize_scatter(ctx, &mut deferred_scatter, &mut kcache, &mut vcache)?;
            }
            let mut positions = Vec::with_capacity(nq as usize + 5);
            positions.extend_from_slice(&[pastb, nq, max_blocks as i32, b as i32, 0]);
            let mut any_patch = false;
            for row in 0..nq as usize {
                let slot = if !cache_patches {
                    -1
                } else if let Some(mapping) = &slot_mapping {
                    mapping[cum[b] as usize + row] as i32
                } else {
                    let logical = pastb as usize + row;
                    let physical = bt[b * max_blocks + logical / block_size as usize] as i32;
                    physical * block_size + (logical % block_size as usize) as i32
                };
                if slot >= 0 {
                    any_patch = true;
                }
                positions.push(slot);
            }
            if any_patch {
                positions[4] = nq;
            }
            let position = i32_host_array(ctx, &positions);
            let (read_k, read_v) = if cache_patches {
                (original_kcache, original_vcache.unwrap())
            } else {
                (kcache, vcache.unwrap())
            };
            let o = super::super::paged_attention::vector(
                ctx,
                &[qh, read_k, read_v, block_table, kh_new, vh_new, position],
                num_heads,
                kv_heads,
                head,
                block_size,
                max_blocks as i32,
                b as i32,
                nq,
                total,
                causal,
                window,
                scale,
            )?;
            let o = ctx.transpose(o, &[0, 2, 1, 3])?;
            let o = ctx.reshape(o, &[nq, out_hidden])?;
            outs.push(ctx.astype(o, out_dt)?);
            continue;
        }
        // Gather the cached prefix [read_start, past) from the physical blocks and append the new K/V.
        // Quantized PagedAttention reads the updated physical pages for *all* rows, including
        // skipped/remapped current slots. It must not attend to the unquantized new K/V.
        let read_start = if window > 0 && kquant.is_none() && vquant.is_none() && !latent {
            pastb.saturating_sub(window - 1).max(0)
        } else {
            0
        };
        let read_len = if kquant.is_some() {
            total
        } else {
            pastb - read_start
        };
        let visible_total = if kquant.is_some() {
            total
        } else {
            read_len + nq
        };
        let (kh, vh) = if read_len > 0 {
            let first_block = (read_start / block_size) as usize;
            let end_block = ((read_start + read_len + block_size - 1) / block_size) as usize;
            let nblk = end_block - first_block;
            let idx: Vec<i32> = (first_block..end_block)
                .map(|j| bt[b * max_blocks + j] as i32)
                .collect();
            let first_row = read_start - (first_block as i32) * block_size;
            let end_row = first_row + read_len;
            let ring_read_safe = cache_patches
                && kquant.is_none()
                && vquant.is_none()
                && !written_slots.iter().any(|&slot| {
                    let written_block = (slot / block_size as usize) as i32;
                    let written_off = (slot % block_size as usize) as i32;
                    idx.iter().enumerate().any(|(k, &blk)| {
                        if blk != written_block {
                            return false;
                        }
                        let lo = if k == 0 { first_row } else { 0 };
                        let hi = if k + 1 == nblk {
                            end_row - (k as i32) * block_size
                        } else {
                            block_size
                        };
                        written_off >= lo && written_off < hi
                    })
                });
            if !ring_read_safe {
                materialize_scatter(ctx, &mut deferred_scatter, &mut kcache, &mut vcache)?;
            }
            let (gather_k, gather_v) = if ring_read_safe {
                (original_kcache, original_vcache)
            } else {
                (kcache, vcache)
            };
            let idx_arr = i32_host_array(ctx, &idx);
            let gk =
                ctx.emit(|res, s| unsafe { mlx::mlx_take_axis(res, gather_k, idx_arr, 0, s) })?;
            let gk = if let Some(quant) = kquant {
                quant.decode(ctx, gk, head)?
            } else {
                gk
            };
            let gk = ctx.reshape(gk, &[1, (nblk as i32) * block_size, kv_hidden])?;
            let gk = split_heads(ctx, gk, 1, (nblk as i32) * block_size, kv_heads, head)?; // [1,kv,N,head]
            let gk = slice(
                ctx,
                gk,
                &[0, 0, first_row, 0],
                &[1, kv_heads, end_row, head],
            )?;
            let gv = if latent {
                slice(ctx, gk, &[0, 0, 0, 0], &[1, kv_heads, pastb, v_head])?
            } else {
                let gv = ctx.emit(|res, s| unsafe {
                    mlx::mlx_take_axis(res, gather_v.unwrap(), idx_arr, 0, s)
                })?;
                let gv = if let Some(quant) = vquant {
                    quant.decode(ctx, gv, v_head)?
                } else {
                    gv
                };
                let gv = ctx.reshape(gv, &[1, (nblk as i32) * block_size, v_hidden])?;
                let gv = split_heads(ctx, gv, 1, (nblk as i32) * block_size, kv_heads, v_head)?;
                slice(
                    ctx,
                    gv,
                    &[0, 0, first_row, 0],
                    &[1, kv_heads, end_row, v_head],
                )?
            };
            if kquant.is_some() {
                (gk, gv)
            } else {
                (concat2(ctx, gk, kh_new, 2)?, concat2(ctx, gv, vh_new, 2)?)
            }
        } else {
            (kh_new, vh_new)
        };

        let softcap = n.floats.get("softcap").copied().unwrap_or(0.0);
        let native_prefill_gqa = nq > 8
            && g > 1
            && !latent
            && kquant.is_none()
            && vquant.is_none()
            && head_sink.is_none()
            && softcap == 0.0
            && std::env::var_os("ONNXRUNTIME_EP_MLX_PAGED_PREFILL_GQA")
                .is_none_or(|value| value != "0" && !value.is_empty())
            && super::super::paged_attention::gpu_stream(ctx)?;
        let (kh, vh) = if native_prefill_gqa {
            ctx.mark_fast("paged_prefill_native_gqa");
            (kh, vh)
        } else {
            (
                gqa_repeat_heads(ctx, kh, kv_heads, g, visible_total, head)?,
                gqa_repeat_heads(ctx, vh, kv_heads, g, visible_total, v_head)?,
            )
        };
        let mut compute_dt = f32t;
        if use_fp16_paged_sdpa(nq, visible_total, head, causal, window)
            && head == v_head
            && head_sink.is_none()
            && softcap == 0.0
            && [qh, kh, vh]
                .iter()
                .all(|&a| ctx.dtype_of(a) == mlx::mlx_dtype__MLX_FLOAT16)
            && ctx.is_gpu_stream()?
        {
            // MLX 0.32.4's single-pass vector kernel (nq == 1, visible_total < 1024,
            // head in {64, 96, 128, 256}) and Steel FlashAttention (nq > 8, !causal,
            // unwindowed, head in {64, 96, 128}) keep reductions in FP32 and match the
            // FP32 reference in FP16 output precision. Head dim 256 with nq > 1 hits a
            // slower non-Steel fallback in MLX and stays in FP32.
            compute_dt = mlx::mlx_dtype__MLX_FLOAT16;
        }
        let qh = ctx.astype(qh, compute_dt)?;
        let kh = ctx.astype(kh, compute_dt)?;
        let vh = ctx.astype(vh, compute_dt)?;
        let mask = if elide_paged_sdpa_mask(
            nq,
            causal,
            window,
            compute_dt == mlx::mlx_dtype__MLX_FLOAT16,
        ) {
            None
        } else {
            let mut mask = if causal {
                causal_mask_topleft(ctx, nq, visible_total, pastb - read_start, compute_dt)?
            } else {
                ctx.zeros(&[nq, visible_total], compute_dt)?
            };
            if window > 0 {
                let key_pos = ctx.arange(
                    read_start as f64,
                    (read_start + visible_total) as f64,
                    1.0,
                    mlx::mlx_dtype__MLX_INT32,
                )?;
                let key_pos = ctx.reshape(key_pos, &[1, visible_total])?;
                let left = ctx.arange(
                    (pastb - window + 1) as f64,
                    (pastb + nq - window + 1) as f64,
                    1.0,
                    mlx::mlx_dtype__MLX_INT32,
                )?;
                let left = ctx.reshape(left, &[nq, 1])?;
                let allowed = ctx.less_equal(left, key_pos)?;
                let neg = ctx.scalar_f32(f32::NEG_INFINITY);
                mask = ctx.where_(allowed, mask, neg)?;
            }
            let mask = ctx.astype(mask, compute_dt)?;
            let mask = ctx.reshape(mask, &[1, 1, nq, visible_total])?;
            Some(mask)
        };
        let o = paged_sdpa(ctx, qh, kh, vh, scale, mask, head_sink, softcap)?; // [1,H,nq,head]
        let o = ctx.transpose(o, &[0, 2, 1, 3])?; // [1,nq,H,head]
        let o = ctx.reshape(o, &[nq, out_hidden])?;
        outs.push(ctx.astype(o, out_dt)?);
    }

    let output = match outs.len() {
        0 => {
            // No tokens (all sequences empty): bind an empty output tensor.
            ctx.zeros(&[0, out_hidden], out_dt)?
        }
        1 => outs[0],
        _ => {
            let mut vec = VectorArray::new();
            for o in &outs {
                vec.append(*o);
            }
            ctx.emit(|res, s| unsafe { mlx::mlx_concatenate_axis(res, vec.as_raw(), 0, s) })?
        }
    };
    if cache_updated {
        if cache_patches {
            let skip_scatter = deferred_scatter.is_some()
                && ctx.can_skip_scattered_cache(&n.inputs[3], n.outputs.get(1))?
                && (vcache.is_none()
                    || ctx.can_skip_scattered_cache(&n.inputs[4], n.outputs.get(2))?);
            if !skip_scatter {
                materialize_scatter(ctx, &mut deferred_scatter, &mut kcache, &mut vcache)?;
            }
            kcache = ctx.write_back_input_patches(
                &n.inputs[3],
                kcache,
                key_patches[0],
                &written_slots,
                n.outputs.get(1),
            )?;
            vcache = Some(ctx.write_back_input_patches(
                &n.inputs[4],
                vcache.unwrap(),
                value_patches[0],
                &written_slots,
                n.outputs.get(2),
            )?);
        } else {
            materialize_scatter(ctx, &mut deferred_scatter, &mut kcache, &mut vcache)?;
            kcache = ctx.write_back_input_rows(
                &n.inputs[3],
                kcache,
                1,
                &written_slots,
                n.outputs.get(1),
            )?;
            if let Some(current_vcache) = vcache {
                vcache = Some(ctx.write_back_input_rows(
                    &n.inputs[4],
                    current_vcache,
                    1,
                    &written_slots,
                    n.outputs.get(2),
                )?);
            }
        }
    }
    ctx.bind(&n.outputs[0], output);
    if n.outputs.len() > 1 && !n.outputs[1].name.is_empty() {
        ctx.bind(&n.outputs[1], kcache);
    }
    if n.outputs.len() > 2
        && !n.outputs[2].name.is_empty()
        && let Some(vcache) = vcache
    {
        ctx.bind(&n.outputs[2], vcache);
    }
    Ok(())
}

pub(super) fn paged_attention_claim(node: &NodeView) -> ClaimResult {
    require!(
        matches!(node.int_attr("is_causal", 1), 0 | 1),
        "is_causal must be 0 or 1"
    );
    require!(
        (1..=3).contains(&node.num_outputs()),
        "PagedAttention requires 1 to 3 outputs"
    );
    require!(
        node.int_attr("v_head_size", 0) >= 0,
        "v_head_size must be non-negative"
    );
    require!(
        node.int_attr("rotary_offset", 0) >= 0,
        "rotary_offset must be non-negative"
    );
    // T = fp16/bf16 only; output dtype must match the query.
    let out_dt = match node.output_info(0) {
        Some(o) if is_mlx_float(o.dtype) => o.dtype,
        Some(o) => deny!(
            "output must be an MLX float dtype, got {}",
            crate::registry::ort_dtype_name(o.dtype)
        ),
        None => deny!("output lacks tensor type/shape info"),
    };
    require!(
        out_dt == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
            || out_dt == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16,
        "PagedAttention is only supported for fp16/bf16 (T)"
    );
    let ninputs = node.num_inputs();
    require!(
        (8..=17).contains(&ninputs),
        "expects 8 required inputs plus optional rotary, scheduling, normalization, and scale inputs, got {}",
        ninputs
    );
    let layout = node.string_attr("kv_cache_layout", "SEPARATE");
    require!(
        matches!(layout.as_str(), "SEPARATE" | "LATENT"),
        "kv_cache_layout must be SEPARATE or LATENT"
    );
    let latent = layout == "LATENT";
    let quantized = node
        .input_info(3)
        .is_some_and(|v| kv_cache::integer_cache(v.dtype));
    require!(
        !latent || !quantized,
        "quantized LATENT cache contract is not supported"
    );
    let packed = !latent && !node.input_present(1) && !node.input_present(2);
    for idx in if packed {
        vec![0usize]
    } else {
        vec![0usize, 1]
    } {
        match dtype_of(node, idx) {
            Some(dt) => require!(
                dt == out_dt,
                "input {} must share the output float dtype",
                idx
            ),
            None => deny!(
                "input {} (Q/K/V/cache) must be present with a float dtype",
                idx
            ),
        }
    }
    if latent {
        require!(
            !node.input_present(2) && !node.input_present(4),
            "LATENT layout aliases value to key and requires absent value/value_cache"
        );
    } else {
        for idx in if packed { vec![] } else { vec![2usize] } {
            require!(
                dtype_of(node, idx) == Some(out_dt),
                "input {idx} must be present and share the output float dtype"
            );
        }
    }
    // Positional inputs are int32.
    for idx in [5usize, 6, 7] {
        match dtype_of(node, idx) {
            Some(dt) => require!(is_int32(dt), "input {} must be int32", idx),
            None => deny!("input {} (positional) must be present", idx),
        }
    }
    let num_heads = node.int_attr("num_heads", 0);
    let kv_heads = node.int_attr("kv_num_heads", 0);
    require!(
        num_heads > 0 && kv_heads > 0 && num_heads % kv_heads == 0,
        "num_heads ({num_heads}) must be a positive multiple of kv_num_heads ({kv_heads})"
    );
    require!(
        !latent || kv_heads == 1,
        "LATENT layout requires kv_num_heads=1"
    );
    let query = node.input_info(0).unwrap();
    let query_heads = if packed {
        num_heads + 2 * kv_heads
    } else {
        num_heads
    };
    require!(
        query.shape.len() == 2 && query.shape[1] > 0 && query.shape[1] % query_heads == 0,
        "query must have rank 2 and a hidden size divisible by its separate or packed head count"
    );
    let head = query.shape[1] / query_heads;
    kv_cache::claim(node, true, out_dt, kv_heads, head)?;
    let cache_head = if dtype_of(node, 3) == Some(ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
        (head + 1) / 2
    } else {
        head
    };
    let v_head = match node.int_attr("v_head_size", 0) {
        0 => head,
        value => value,
    };
    require!(v_head > 0, "effective v_head_size must be positive");
    if !packed {
        require!(
            node.input_info(1)
                .is_some_and(|v| v.shape.len() == 2 && v.shape[1] == kv_heads * head),
            "key must be [num_tokens,kv_num_heads*head_size]"
        );
        if !latent {
            require!(
                node.input_info(2)
                    .is_some_and(|v| v.shape.len() == 2 && v.shape[1] == kv_heads * v_head),
                "value must be [num_tokens,kv_num_heads*v_head_size]"
            );
        }
    }
    if !latent {
        require!(
            v_head == head,
            "SEPARATE layout requires equal key and value head sizes"
        );
    } else {
        require!(
            v_head <= head,
            "LATENT v_head_size must not exceed head_size"
        );
        if v_head != head {
            require!(
                node.has_attr("scale"),
                "LATENT layout with asymmetric value heads requires an explicit scale"
            );
        }
    }
    require!(
        node.input_info(3).is_some_and(|v| {
            v.shape.len() == 4 && v.shape[2] == kv_heads && v.shape[3] == cache_head
        }),
        "key_cache must be [num_blocks,block_size,kv_num_heads,head_size]"
    );
    if !latent {
        require!(
            node.input_info(4).is_some_and(|v| {
                v.shape.len() == 4 && v.shape[2] == kv_heads && v.shape[3] == cache_head
            }),
            "value_cache must be [num_blocks,block_size,kv_num_heads,v_head_size]"
        );
    }
    require!(
        node.output_info(0).is_some_and(|v| {
            v.shape.len() == 2 && (v.shape[1] < 0 || v.shape[1] == num_heads * v_head)
        }),
        "output must be [num_tokens,num_heads*v_head_size]"
    );
    require!(
        node.int_attr("local_window_size", -1) == -1 || node.int_attr("local_window_size", -1) > 0,
        "local_window_size must be -1 or positive"
    );
    require!(
        node.float_attr("softcap", 0.0).is_finite() && node.float_attr("softcap", 0.0) >= 0.0,
        "softcap must be finite and non-negative"
    );
    // do_rotary=1 needs the cos/sin caches present (inputs 8, 9).
    if node.int_attr("do_rotary", 0) != 0 {
        require!(
            node.input_present(8) && node.input_present(9),
            "do_rotary=1 requires cos_cache and sin_cache inputs"
        );
        match (dtype_of(node, 8), dtype_of(node, 9)) {
            (Some(c), Some(s)) => require!(
                c == out_dt && s == out_dt,
                "cos_cache/sin_cache must share the output float dtype"
            ),
            _ => deny!("do_rotary=1 requires typed cos_cache/sin_cache"),
        }
        let cos = node.input_info(8).unwrap();
        let sin = node.input_info(9).unwrap();
        require!(
            cos.shape.len() == 2 && cos.shape == sin.shape && cos.shape[1] > 0,
            "cos/sin caches must have matching [positions,rotary_dim/2] shapes"
        );
        let rotary_dim = cos.shape[1] * 2;
        require!(
            node.int_attr("rotary_offset", 0) + rotary_dim <= head,
            "rotary_offset + rotary_dim must not exceed head_size"
        );
        require!(
            node.int_attr("rotary_offset", 0) % 8 == 0,
            "rotary_offset must be a multiple of 8"
        );
    }
    if node.input_present(10) {
        require!(
            node.input_info(10).is_some_and(|v| is_int32(v.dtype)
                && v.shape.len() == 1
                && (v.shape[0] < 0 || query.shape[0] < 0 || v.shape[0] == query.shape[0])),
            "slot_mapping must be int32 [num_tokens]"
        );
    }
    if node.input_present(11) {
        require!(
            node.input_info(11)
                .is_some_and(|v| v.dtype == out_dt && v.shape == [num_heads]),
            "head_sink must be [num_heads] in activation dtype"
        );
    }
    require!(
        node.input_present(12) == node.input_present(13),
        "q_norm_weight and k_norm_weight must be provided together"
    );
    if node.input_present(12) {
        for idx in [12usize, 13] {
            require!(
                node.input_info(idx)
                    .is_some_and(|v| v.dtype == out_dt && v.shape == [head]),
                "Q/K norm weight {idx} must be [head_size] in activation dtype"
            );
        }
    }
    if node.input_present(16) {
        require!(
            node.input_info(16)
                .is_some_and(|v| is_int32(v.dtype) && (v.shape == [2] || v.shape == [3])),
            "attention_metadata must be int32 [2] or [3]"
        );
    }
    if latent {
        require!(
            !node.output_present(2),
            "LATENT layout has no separate value cache output"
        );
    }
    for idx in 1..node.num_outputs().min(3) {
        if node.output_present(idx) {
            require!(
                node.output_info(idx)
                    .is_some_and(|v| Some(v.dtype) == dtype_of(node, idx + 2)),
                "cache output {idx} must retain cache storage dtype"
            );
        }
    }
    Ok(())
}
