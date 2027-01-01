use super::*;

pub(super) fn fp4_roundtrip(values: &mut [f32]) -> Result<Vec<u8>> {
    if !values.len().is_multiple_of(FP4_E2M1_BLOCK_SIZE) {
        return Err(error(format!(
            "FP4 index width {} must be divisible by {FP4_E2M1_BLOCK_SIZE}",
            values.len()
        )));
    }
    let blocks = values.len() / FP4_E2M1_BLOCK_SIZE;
    let packed_width = blocks
        .checked_mul(FP4_E2M1_PACKED_BYTES + 1)
        .ok_or_else(|| error("FP4 index packed width overflow"))?;
    let mut packed = Vec::with_capacity(packed_width);
    for block in values.as_chunks_mut::<FP4_E2M1_BLOCK_SIZE>().0 {
        let input = block.to_vec();
        let mut exponent = 0u8;
        let mut codes = [0u8; FP4_E2M1_PACKED_BYTES];
        quantize_fp4_e2m1_block(&input, &mut exponent, &mut codes, block)?;
        packed.push(exponent);
        packed.extend_from_slice(&codes);
    }
    Ok(packed)
}

pub(super) fn finalize_index_record(
    pooled: &[f32],
    norm: &[f32],
    dim: usize,
    rope_dim: usize,
    block_start: usize,
) -> Result<(Vec<f32>, Vec<u8>)> {
    if pooled.len() != dim || norm.len() != dim || rope_dim > dim {
        return Err(error("index record finalization width mismatch"));
    }
    let mut record = pooled
        .iter()
        .map(|&value| half::bf16::from_f32(value).to_f32())
        .collect::<Vec<_>>();
    let square_sum = record.iter().try_fold(0.0f32, |sum, &value| {
        let next = sum + value * value;
        next.is_finite()
            .then_some(next)
            .ok_or_else(|| error("index RMSNorm square sum is non-finite"))
    })?;
    let inverse_rms = (square_sum / dim as f32 + 1.0e-6).sqrt().recip();
    for (value, &weight) in record.iter_mut().zip(norm) {
        *value = half::bf16::from_f32(*value * inverse_rms * weight).to_f32();
    }
    apply_compressed_rope(&mut record[dim - rope_dim..], block_start)?;
    hadamard_bf16(&mut record)?;
    let packed = fp4_roundtrip(&mut record)?;
    Ok((record, packed))
}

pub(super) fn finalize_index_query(
    source: &[f32],
    rope_dim: usize,
    position: usize,
) -> Result<Vec<f32>> {
    if rope_dim > source.len() {
        return Err(error("index query RoPE width exceeds index head dimension"));
    }
    let mut query = source
        .iter()
        .map(|&value| half::bf16::from_f32(value).to_f32())
        .collect::<Vec<_>>();
    apply_compressed_rope(&mut query[source.len() - rope_dim..], position)?;
    hadamard_bf16(&mut query)?;
    let _ = fp4_roundtrip(&mut query)?;
    Ok(query)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_ratio4_topk(
    query: &[f32],
    weights: &[f32],
    keys: &[f32],
    query_shape: [usize; 4],
    records: usize,
    query_start: usize,
    topk_width: usize,
    rope_dim: usize,
) -> Result<Vec<i32>> {
    let [batch, sequence, index_heads, index_dim] = query_shape;
    let mut selected = fallible_filled(
        checked_product(&[batch, sequence, topk_width], "ratio-4 selected indices")?,
        -1i32,
        "ratio-4 selected indices",
    )?;
    let weight_scale = 1.0 / (index_dim as f32).sqrt() / (index_heads as f32).sqrt();
    for b in 0..batch {
        for s in 0..sequence {
            let position = query_start
                .checked_add(s)
                .filter(|&value| value <= isize::MAX as usize)
                .ok_or_else(|| error("ratio-4 selection query position overflow"))?;
            let valid_records = position
                .checked_add(1)
                .ok_or_else(|| error("ratio-4 causal record count overflow"))?
                / 4;
            let mut transformed = Vec::with_capacity(
                index_heads
                    .checked_mul(index_dim)
                    .ok_or_else(|| error("index query workspace overflow"))?,
            );
            for head in 0..index_heads {
                let offset = flat4([b, s, head, 0], query_shape, "ratio-4 index query row")?;
                let end = offset
                    .checked_add(index_dim)
                    .ok_or_else(|| error("ratio-4 index query row end overflow"))?;
                transformed.extend(finalize_index_query(
                    query
                        .get(offset..end)
                        .ok_or_else(|| error("ratio-4 index query row is out of bounds"))?,
                    rope_dim,
                    position,
                )?);
            }
            let weight_row = b
                .checked_mul(sequence)
                .and_then(|value| value.checked_add(s))
                .and_then(|value| value.checked_mul(index_heads))
                .ok_or_else(|| error("ratio-4 index weight row overflow"))?;
            let mut scores = Vec::with_capacity(valid_records);
            for record in 0..valid_records.min(records) {
                let key_row = b
                    .checked_mul(records)
                    .and_then(|value| value.checked_add(record))
                    .and_then(|value| value.checked_mul(index_dim))
                    .ok_or_else(|| error("ratio-4 index key row overflow"))?;
                let mut score = 0.0f32;
                for head in 0..index_heads {
                    let query_row = head
                        .checked_mul(index_dim)
                        .ok_or_else(|| error("ratio-4 transformed query row overflow"))?;
                    let dot = dot(&transformed, query_row, keys, key_row, index_dim)?;
                    let weight_offset = weight_row
                        .checked_add(head)
                        .ok_or_else(|| error("ratio-4 index weight offset overflow"))?;
                    let weight = *weights
                        .get(weight_offset)
                        .ok_or_else(|| error("ratio-4 index weight is out of bounds"))?;
                    score += dot.max(0.0) * weight * weight_scale;
                }
                if !score.is_finite() {
                    return Err(error(format!(
                        "ratio-4 index score is non-finite at [batch={b}, query={s}, record={record}]"
                    )));
                }
                scores.push((record, score));
            }
            scores.sort_unstable_by(|left, right| {
                right
                    .1
                    .total_cmp(&left.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            let row = b
                .checked_mul(sequence)
                .and_then(|value| value.checked_add(s))
                .and_then(|value| value.checked_mul(topk_width))
                .ok_or_else(|| error("ratio-4 selected row overflow"))?;
            for (slot, &(record, _)) in scores.iter().take(topk_width).enumerate() {
                let destination = row
                    .checked_add(slot)
                    .ok_or_else(|| error("ratio-4 selected index offset overflow"))?;
                *selected
                    .get_mut(destination)
                    .ok_or_else(|| error("ratio-4 selected index is out of bounds"))? =
                    i32::try_from(record)
                        .map_err(|_| error("selected compressed index exceeds i32::MAX"))?;
            }
        }
    }
    Ok(selected)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ratio4_attention(
    query: &[f32],
    query_shape: [usize; 4],
    current_kv: &[f32],
    current_kv_shape: [usize; 3],
    current_kv_base: usize,
    compressed: &[f32],
    compressed_records: usize,
    selected: &[i32],
    topk_width: usize,
    query_start: usize,
    dense_candidates: usize,
    sink: &[f32],
    configured_scale: f32,
    attention_bias: Option<&AttentionBias>,
) -> Result<Vec<f32>> {
    let [batch, sequence, heads, dim] = query_shape;
    let candidate_count = dense_candidates
        .checked_add(topk_width)
        .ok_or_else(|| error("ratio-4 attention candidate count overflow"))?;
    let mut output = fallible_filled(
        checked_product(&query_shape, "ratio-4 attention output")?,
        0.0f32,
        "ratio-4 attention output",
    )?;
    let mut scores = fallible_filled(
        candidate_count,
        f32::NEG_INFINITY,
        "ratio-4 attention scores",
    )?;
    let scale = if configured_scale == 0.0 {
        1.0 / (dim as f32).sqrt()
    } else {
        configured_scale
    };
    for b in 0..batch {
        for s in 0..sequence {
            let position = query_start
                .checked_add(s)
                .filter(|&value| value <= isize::MAX as usize)
                .ok_or_else(|| error("ratio-4 attention query position overflow"))?;
            let dense_start = current_kv_base.max(
                position
                    .checked_add(1)
                    .ok_or_else(|| error("ratio-4 dense-window position overflow"))?
                    .saturating_sub(128),
            );
            let selected_row = b
                .checked_mul(sequence)
                .and_then(|value| value.checked_add(s))
                .and_then(|value| value.checked_mul(topk_width))
                .ok_or_else(|| error("ratio-4 selected attention row overflow"))?;
            for (h, sink_value) in sink.iter().copied().enumerate().take(heads) {
                scores.fill(f32::NEG_INFINITY);
                let query_row = flat4([b, s, h, 0], query_shape, "ratio-4 query row")?;
                let mut maximum = f32::NEG_INFINITY;
                for (candidate, score_slot) in scores.iter_mut().enumerate().take(dense_candidates)
                {
                    let absolute = dense_start
                        .checked_add(candidate)
                        .ok_or_else(|| error("ratio-4 dense candidate overflow"))?;
                    if absolute > position {
                        continue;
                    }
                    let relative = absolute
                        .checked_sub(current_kv_base)
                        .ok_or_else(|| error("ratio-4 dense candidate precedes storage"))?;
                    if relative >= current_kv_shape[1] {
                        continue;
                    }
                    let kv_row = flat3([b, relative, 0], current_kv_shape, "ratio-4 dense KV row")?;
                    let mut score = dot(query, query_row, current_kv, kv_row, dim)? * scale;
                    if let Some(bias) = attention_bias {
                        score += bias.at(b, h, s, candidate)?;
                    }
                    *score_slot = score;
                    maximum = maximum.max(score);
                }
                for slot in 0..topk_width {
                    let selected_offset = selected_row
                        .checked_add(slot)
                        .ok_or_else(|| error("ratio-4 selected attention offset overflow"))?;
                    let raw = *selected.get(selected_offset).ok_or_else(|| {
                        error("ratio-4 selected attention index is out of bounds")
                    })?;
                    let Ok(record) = usize::try_from(raw) else {
                        continue;
                    };
                    if record >= compressed_records {
                        return Err(error("ratio-4 selected compressed record is out of bounds"));
                    }
                    let candidate = dense_candidates
                        .checked_add(slot)
                        .ok_or_else(|| error("ratio-4 compressed candidate overflow"))?;
                    let kv_row = flat3(
                        [b, record, 0],
                        [batch, compressed_records, dim],
                        "ratio-4 compressed KV row",
                    )?;
                    let mut score = dot(query, query_row, compressed, kv_row, dim)? * scale;
                    if let Some(bias) = attention_bias {
                        score += bias.at(b, h, s, candidate)?;
                    }
                    scores[candidate] = score;
                    maximum = maximum.max(score);
                }
                if maximum == f32::NEG_INFINITY {
                    continue;
                }
                let denominator = scores
                    .iter()
                    .filter(|&&score| score != f32::NEG_INFINITY)
                    .map(|&score| (score - maximum).exp())
                    .sum::<f32>()
                    + (sink_value - maximum).exp();
                if denominator == 0.0 || !denominator.is_finite() {
                    return Err(error(format!(
                        "ratio-4 softmax denominator is invalid at [batch={b}, head={h}, query={s}]"
                    )));
                }
                let output_row = flat4([b, s, h, 0], query_shape, "ratio-4 output row")?;
                for (candidate, &score) in scores.iter().enumerate() {
                    if score == f32::NEG_INFINITY {
                        continue;
                    }
                    let probability = (score - maximum).exp() / denominator;
                    if candidate < dense_candidates {
                        let absolute = dense_start
                            .checked_add(candidate)
                            .ok_or_else(|| error("ratio-4 dense value position overflow"))?;
                        let relative = absolute
                            .checked_sub(current_kv_base)
                            .ok_or_else(|| error("ratio-4 dense value precedes storage"))?;
                        let kv_row = flat3(
                            [b, relative, 0],
                            current_kv_shape,
                            "ratio-4 dense value row",
                        )?;
                        accumulate_value(
                            &mut output,
                            output_row,
                            current_kv,
                            kv_row,
                            dim,
                            probability,
                        )?;
                    } else {
                        let slot = candidate - dense_candidates;
                        let selected_offset = selected_row
                            .checked_add(slot)
                            .ok_or_else(|| error("ratio-4 selected value offset overflow"))?;
                        let selected_record = *selected.get(selected_offset).ok_or_else(|| {
                            error("ratio-4 selected value index is out of bounds")
                        })?;
                        let record = usize::try_from(selected_record)
                            .map_err(|_| error("invalid selected compressed value index"))?;
                        let kv_row = flat3(
                            [b, record, 0],
                            [batch, compressed_records, dim],
                            "ratio-4 compressed value row",
                        )?;
                        accumulate_value(
                            &mut output,
                            output_row,
                            compressed,
                            kv_row,
                            dim,
                            probability,
                        )?;
                    }
                }
            }
        }
    }
    Ok(output)
}

pub(super) fn write_dense_i32(out: &mut TensorMut, values: &[i32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(
        values
            .len()
            .checked_mul(std::mem::size_of::<i32>())
            .ok_or_else(|| error("selected_indices byte count overflow"))?,
    );
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    write_dense_bytes(out, &bytes)
}

pub(super) fn write_shared_selected_i32(
    out: &mut TensorMut,
    shared: &[i32],
    batch: usize,
    index_heads: usize,
    sequence: usize,
    topk: usize,
) -> Result<()> {
    let mut replicated = fallible_filled(
        checked_product(
            &[batch, index_heads, sequence, topk],
            "replicated selected indices",
        )?,
        -1i32,
        "replicated selected indices",
    )?;
    let row_width = sequence
        .checked_mul(topk)
        .ok_or_else(|| error("shared selected row width overflow"))?;
    for b in 0..batch {
        let source = b
            .checked_mul(row_width)
            .ok_or_else(|| error("shared selected source offset overflow"))?;
        let source_end = source
            .checked_add(row_width)
            .ok_or_else(|| error("shared selected source end overflow"))?;
        let source = shared
            .get(source..source_end)
            .ok_or_else(|| error("shared selected source is out of bounds"))?;
        for head in 0..index_heads {
            let destination = b
                .checked_mul(index_heads)
                .and_then(|value| value.checked_add(head))
                .and_then(|value| value.checked_mul(row_width))
                .ok_or_else(|| error("replicated selected destination overflow"))?;
            let destination_end = destination
                .checked_add(row_width)
                .ok_or_else(|| error("replicated selected destination end overflow"))?;
            replicated
                .get_mut(destination..destination_end)
                .ok_or_else(|| error("replicated selected destination is out of bounds"))?
                .copy_from_slice(source);
        }
    }
    write_dense_i32(out, &replicated)
}

pub(super) fn shape3(name: &str, shape: &[usize]) -> Result<[usize; 3]> {
    shape
        .try_into()
        .map_err(|_| error(format!("{name} must be rank 3, got shape {shape:?}")))
}

pub(super) fn flat3(index: [usize; 3], shape: [usize; 3], what: &str) -> Result<usize> {
    index[0]
        .checked_mul(shape[1])
        .and_then(|value| value.checked_add(index[1]))
        .and_then(|value| value.checked_mul(shape[2]))
        .and_then(|value| value.checked_add(index[2]))
        .ok_or_else(|| error(format!("{what} offset overflow")))
}

pub(super) fn checked_position(value: i64, what: &str) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&position| position <= isize::MAX as usize)
        .ok_or_else(|| {
            error(format!(
                "{what} must be non-negative and <= isize::MAX, got {value}"
            ))
        })
}

pub(super) fn require_finite(name: &str, values: &[f32]) -> Result<()> {
    if let Some((index, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(error(format!(
            "{name}[{index}] must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(super) fn carry_offset(
    batch: usize,
    slot: usize,
    state: usize,
    dim: usize,
    ratio: usize,
    width: usize,
) -> Result<usize> {
    batch
        .checked_mul(ratio)
        .and_then(|value| value.checked_add(slot))
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(state))
        .and_then(|value| value.checked_mul(width))
        .and_then(|value| value.checked_add(dim))
        .ok_or_else(|| error("compression carry offset overflow"))
}

pub(super) fn validate_carry(carry: &[f32], batch: usize, ratio: usize, dim: usize) -> Result<()> {
    for b in 0..batch {
        for slot in 0..ratio {
            for d in 0..dim {
                let kv = carry[carry_offset(b, slot, 0, d, ratio, dim)?];
                let score = carry[carry_offset(b, slot, 1, d, ratio, dim)?];
                if !kv.is_finite() {
                    return Err(error(format!(
                        "past_compression_carry kv_state[{b},{slot},{d}] must be finite"
                    )));
                }
                if !(score.is_finite() || score == f32::NEG_INFINITY) {
                    return Err(error(format!(
                        "past_compression_carry score_state[{b},{slot},{d}] must be finite or -inf"
                    )));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn reset_ratio128_carry(
    carry: &mut [f32],
    batch: usize,
    ratio: usize,
    dim: usize,
) -> Result<()> {
    for b in 0..batch {
        reset_ratio128_row(carry, b, ratio, dim)?;
    }
    Ok(())
}

pub(super) fn reset_ratio128_row(
    carry: &mut [f32],
    batch: usize,
    ratio: usize,
    dim: usize,
) -> Result<()> {
    for slot in 0..ratio {
        for d in 0..dim {
            let kv = carry_offset(batch, slot, 0, d, ratio, dim)?;
            let score = carry_offset(batch, slot, 1, d, ratio, dim)?;
            carry[kv] = 0.0;
            carry[score] = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

pub(super) fn pool_ratio128_record(
    carry: &[f32],
    batch: usize,
    ratio: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let mut pooled = fallible_filled(dim, 0.0f32, "pooled compressed record")?;
    for (d, destination) in pooled.iter_mut().enumerate() {
        let mut maximum = f32::NEG_INFINITY;
        for slot in 0..ratio {
            maximum = maximum.max(carry[carry_offset(batch, slot, 1, d, ratio, dim)?]);
        }
        if !maximum.is_finite() {
            return Err(error(format!(
                "compression block has no finite score for dimension {d}"
            )));
        }
        let mut denominator = 0.0f32;
        let mut numerator = 0.0f32;
        for slot in 0..ratio {
            let score = carry[carry_offset(batch, slot, 1, d, ratio, dim)?];
            if score == f32::NEG_INFINITY {
                continue;
            }
            let weight = (score - maximum).exp();
            denominator += weight;
            numerator += weight * carry[carry_offset(batch, slot, 0, d, ratio, dim)?];
        }
        if denominator == 0.0 || !denominator.is_finite() || !numerator.is_finite() {
            return Err(error(format!(
                "compression softmax is invalid for dimension {d}"
            )));
        }
        *destination = numerator / denominator;
    }
    Ok(pooled)
}
