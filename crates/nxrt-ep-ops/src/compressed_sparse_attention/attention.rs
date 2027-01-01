use super::*;

pub(super) fn finalize_attention_record(
    pooled: &[f32],
    norm: &[f32],
    dim: usize,
    rope_dim: usize,
    block_start: usize,
    cache_format: CacheFormat,
) -> Result<(Vec<f32>, Option<Vec<u8>>)> {
    if pooled.len() != dim || norm.len() != dim {
        return Err(error("compressed record finalization width mismatch"));
    }
    if rope_dim > dim || !rope_dim.is_multiple_of(2) {
        return Err(error(format!(
            "qk_rope_head_dim must be even and <= head_dim, got {rope_dim} for {dim}"
        )));
    }
    let mut record = pooled
        .iter()
        .map(|&value| half::bf16::from_f32(value).to_f32())
        .collect::<Vec<_>>();
    let square_sum = record.iter().try_fold(0.0f32, |sum, &value| {
        let next = sum + value * value;
        next.is_finite()
            .then_some(next)
            .ok_or_else(|| error("RMSNorm square sum is non-finite"))
    })?;
    let inverse_rms = (square_sum / dim as f32 + 1.0e-6).sqrt().recip();
    for (value, &weight) in record.iter_mut().zip(norm) {
        *value = half::bf16::from_f32(*value * inverse_rms * weight).to_f32();
    }
    apply_compressed_rope(&mut record[dim - rope_dim..], block_start)?;

    let non_rope = dim - rope_dim;
    if !non_rope.is_multiple_of(FP8_E4M3_BLOCK_SIZE) {
        return Err(error(format!(
            "non-RoPE head dimension {non_rope} must be divisible by {FP8_E4M3_BLOCK_SIZE}"
        )));
    }
    let stored_width = cache_format.stored_width(dim, rope_dim)?;
    let mut packed =
        (cache_format == CacheFormat::Fp8E4m3Block64).then(|| Vec::with_capacity(stored_width));
    for block_start in (0..non_rope).step_by(FP8_E4M3_BLOCK_SIZE) {
        let block_end = block_start
            .checked_add(FP8_E4M3_BLOCK_SIZE)
            .ok_or_else(|| error("FP8 finalization block end overflow"))?;
        let mut scale = 0u8;
        let mut codes = [0u8; FP8_E4M3_PACKED_BYTES];
        let mut dequantized = [0.0f32; FP8_E4M3_BLOCK_SIZE];
        quantize_fp8_e4m3_block(
            &record[block_start..block_end],
            &mut scale,
            &mut codes,
            &mut dequantized,
        )?;
        record[block_start..block_end].copy_from_slice(&dequantized);
        if let Some(bytes) = packed.as_mut() {
            bytes.push(scale);
            bytes.extend_from_slice(&codes);
        }
    }
    if let Some(bytes) = packed.as_mut() {
        for &value in &record[non_rope..] {
            bytes.extend_from_slice(&half::bf16::from_f32(value).to_bits().to_le_bytes());
        }
        if bytes.len() != stored_width {
            return Err(error(format!(
                "hybrid FP8/BF16 record has {} bytes, expected {stored_width}",
                bytes.len()
            )));
        }
    }
    Ok((record, packed))
}

pub(super) fn apply_compressed_rope(tail: &mut [f32], position: usize) -> Result<()> {
    if tail.is_empty() {
        return Ok(());
    }
    if !tail.len().is_multiple_of(2) {
        return Err(error("compressed RoPE tail width must be even"));
    }
    const BASE: f32 = 160_000.0;
    const FACTOR: f32 = 16.0;
    const LOW: f32 = 15.0;
    const HIGH: f32 = 25.0;
    let rope_dim = tail.len();
    let position = position as f32;
    for pair in 0..rope_dim / 2 {
        let ramp = ((pair as f32 - LOW) / (HIGH - LOW)).clamp(0.0, 1.0);
        let base_frequency = BASE.powf(-((2 * pair) as f32) / rope_dim as f32);
        let frequency = base_frequency * (1.0 - ramp) + base_frequency / FACTOR * ramp;
        let (sin, cos) = (position * frequency).sin_cos();
        let offset = pair
            .checked_mul(2)
            .ok_or_else(|| error("compressed RoPE pair offset overflow"))?;
        let imaginary_offset = offset
            .checked_add(1)
            .ok_or_else(|| error("compressed RoPE imaginary offset overflow"))?;
        let real = tail[offset];
        let imaginary = tail[imaginary_offset];
        tail[offset] = half::bf16::from_f32(real * cos - imaginary * sin).to_f32();
        tail[imaginary_offset] = half::bf16::from_f32(real * sin + imaginary * cos).to_f32();
    }
    Ok(())
}

pub(super) fn combine_logical_records(
    past: &[f32],
    emitted: &[f32],
    batch: usize,
    past_records: usize,
    emitted_records: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let total_records = past_records
        .checked_add(emitted_records)
        .ok_or_else(|| error("combined logical record count overflow"))?;
    let mut combined = fallible_filled(
        checked_product(&[batch, total_records, dim], "combined logical cache")?,
        0.0f32,
        "combined logical cache",
    )?;
    for b in 0..batch {
        let destination = b
            .checked_mul(total_records)
            .and_then(|value| value.checked_mul(dim))
            .ok_or_else(|| error("combined logical destination overflow"))?;
        let past_offset = b
            .checked_mul(past_records)
            .and_then(|value| value.checked_mul(dim))
            .ok_or_else(|| error("past logical source overflow"))?;
        let past_len = past_records
            .checked_mul(dim)
            .ok_or_else(|| error("past logical row width overflow"))?;
        let past_destination_end = destination
            .checked_add(past_len)
            .ok_or_else(|| error("past logical destination end overflow"))?;
        let past_source_end = past_offset
            .checked_add(past_len)
            .ok_or_else(|| error("past logical source end overflow"))?;
        combined
            .get_mut(destination..past_destination_end)
            .ok_or_else(|| error("past logical destination is out of bounds"))?
            .copy_from_slice(
                past.get(past_offset..past_source_end)
                    .ok_or_else(|| error("past logical source is out of bounds"))?,
            );
        let emitted_offset = b
            .checked_mul(emitted_records)
            .and_then(|value| value.checked_mul(dim))
            .ok_or_else(|| error("emitted logical source overflow"))?;
        let emitted_len = emitted_records
            .checked_mul(dim)
            .ok_or_else(|| error("emitted logical row width overflow"))?;
        let emitted_destination = past_destination_end;
        let emitted_destination_end = emitted_destination
            .checked_add(emitted_len)
            .ok_or_else(|| error("emitted logical destination end overflow"))?;
        let emitted_source_end = emitted_offset
            .checked_add(emitted_len)
            .ok_or_else(|| error("emitted logical source end overflow"))?;
        combined
            .get_mut(emitted_destination..emitted_destination_end)
            .ok_or_else(|| error("emitted logical destination is out of bounds"))?
            .copy_from_slice(
                emitted
                    .get(emitted_offset..emitted_source_end)
                    .ok_or_else(|| error("emitted logical source is out of bounds"))?,
            );
    }
    Ok(combined)
}

pub(super) fn combine_packed_records(
    past: &[u8],
    emitted: &[u8],
    batch: usize,
    past_records: usize,
    emitted_records: usize,
    width: usize,
) -> Result<Vec<u8>> {
    let total_records = past_records
        .checked_add(emitted_records)
        .ok_or_else(|| error("combined packed record count overflow"))?;
    let mut combined = fallible_filled(
        checked_product(&[batch, total_records, width], "combined packed cache")?,
        0u8,
        "combined packed cache",
    )?;
    for b in 0..batch {
        let destination = b
            .checked_mul(total_records)
            .and_then(|value| value.checked_mul(width))
            .ok_or_else(|| error("combined packed destination overflow"))?;
        let past_offset = b
            .checked_mul(past_records)
            .and_then(|value| value.checked_mul(width))
            .ok_or_else(|| error("past packed source overflow"))?;
        let past_len = past_records
            .checked_mul(width)
            .ok_or_else(|| error("past packed row width overflow"))?;
        let past_destination_end = destination
            .checked_add(past_len)
            .ok_or_else(|| error("past packed destination end overflow"))?;
        let past_source_end = past_offset
            .checked_add(past_len)
            .ok_or_else(|| error("past packed source end overflow"))?;
        combined
            .get_mut(destination..past_destination_end)
            .ok_or_else(|| error("past packed destination is out of bounds"))?
            .copy_from_slice(
                past.get(past_offset..past_source_end)
                    .ok_or_else(|| error("past packed source is out of bounds"))?,
            );
        let emitted_offset = b
            .checked_mul(emitted_records)
            .and_then(|value| value.checked_mul(width))
            .ok_or_else(|| error("emitted packed source overflow"))?;
        let emitted_len = emitted_records
            .checked_mul(width)
            .ok_or_else(|| error("emitted packed row width overflow"))?;
        let emitted_destination = past_destination_end;
        let emitted_destination_end = emitted_destination
            .checked_add(emitted_len)
            .ok_or_else(|| error("emitted packed destination end overflow"))?;
        let emitted_source_end = emitted_offset
            .checked_add(emitted_len)
            .ok_or_else(|| error("emitted packed source end overflow"))?;
        combined
            .get_mut(emitted_destination..emitted_destination_end)
            .ok_or_else(|| error("emitted packed destination is out of bounds"))?
            .copy_from_slice(
                emitted
                    .get(emitted_offset..emitted_source_end)
                    .ok_or_else(|| error("emitted packed source is out of bounds"))?,
            );
    }
    Ok(combined)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ratio128_attention(
    query: &[f32],
    query_shape: [usize; 4],
    current_kv: &[f32],
    current_kv_shape: [usize; 3],
    current_kv_base: usize,
    compressed: &[f32],
    compressed_records: usize,
    query_start: usize,
    dense_candidates: usize,
    sink: &[f32],
    configured_scale: f32,
    attention_bias: Option<&AttentionBias>,
) -> Result<Vec<f32>> {
    let [batch, sequence, heads, dim] = query_shape;
    let candidate_count = dense_candidates
        .checked_add(compressed_records)
        .ok_or_else(|| error("ratio-128 candidate count overflow"))?;
    checked_layout(
        &[candidate_count],
        std::mem::size_of::<f32>(),
        "ratio-128 attention score row",
    )?;
    let mut output = fallible_filled(
        checked_product(&query_shape, "ratio-128 attention output")?,
        0.0f32,
        "ratio-128 attention output",
    )?;
    let mut scores = fallible_filled(candidate_count, f32::NEG_INFINITY, "attention scores")?;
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
                .ok_or_else(|| error("attention query position overflow"))?;
            let dense_start = current_kv_base.max(
                position
                    .checked_add(1)
                    .ok_or_else(|| error("attention dense-window position overflow"))?
                    .saturating_sub(128),
            );
            let valid_compressed = position
                .checked_add(1)
                .ok_or_else(|| error("compressed attention position overflow"))?
                / 128;
            for (h, sink_value) in sink.iter().copied().enumerate().take(heads) {
                scores.fill(f32::NEG_INFINITY);
                let query_row = flat4([b, s, h, 0], query_shape, "stateful query row")?;
                let mut maximum = f32::NEG_INFINITY;
                for (candidate, score_slot) in scores.iter_mut().enumerate().take(dense_candidates)
                {
                    let absolute = dense_start
                        .checked_add(candidate)
                        .ok_or_else(|| error("dense candidate position overflow"))?;
                    if absolute > position {
                        continue;
                    }
                    let relative = absolute
                        .checked_sub(current_kv_base)
                        .ok_or_else(|| error("dense candidate precedes current_kv storage"))?;
                    if relative >= current_kv_shape[1] {
                        continue;
                    }
                    let kv_row = flat3(
                        [b, relative, 0],
                        current_kv_shape,
                        "current_kv attention row",
                    )?;
                    let mut score = dot(query, query_row, current_kv, kv_row, dim)?;
                    score *= scale;
                    if let Some(bias) = attention_bias {
                        score += bias.at(b, h, s, candidate)?;
                    }
                    *score_slot = score;
                    maximum = maximum.max(score);
                }
                for record in 0..compressed_records.min(valid_compressed) {
                    let candidate = dense_candidates
                        .checked_add(record)
                        .ok_or_else(|| error("compressed candidate offset overflow"))?;
                    let kv_row = flat3(
                        [b, record, 0],
                        [batch, compressed_records, dim],
                        "compressed attention row",
                    )?;
                    let mut score = dot(query, query_row, compressed, kv_row, dim)?;
                    score *= scale;
                    if let Some(bias) = attention_bias {
                        score += bias.at(b, h, s, candidate)?;
                    }
                    scores[candidate] = score;
                    maximum = maximum.max(score);
                }
                if maximum == f32::NEG_INFINITY {
                    continue;
                }
                let mut denominator = 0.0f32;
                for &score in &scores {
                    if score != f32::NEG_INFINITY {
                        denominator += (score - maximum).exp();
                    }
                }
                denominator += (sink_value - maximum).exp();
                if denominator == 0.0 || !denominator.is_finite() {
                    return Err(error(format!(
                        "softmax denominator is invalid at [batch={b}, head={h}, query={s}]"
                    )));
                }
                let output_row = flat4([b, s, h, 0], query_shape, "stateful output row")?;
                for (candidate, &score) in scores.iter().enumerate().take(dense_candidates) {
                    if score == f32::NEG_INFINITY {
                        continue;
                    }
                    let absolute = dense_start
                        .checked_add(candidate)
                        .ok_or_else(|| error("dense value position overflow"))?;
                    let relative = absolute
                        .checked_sub(current_kv_base)
                        .ok_or_else(|| error("dense value precedes current_kv storage"))?;
                    let kv_row = flat3([b, relative, 0], current_kv_shape, "current_kv value row")?;
                    accumulate_value(
                        &mut output,
                        output_row,
                        current_kv,
                        kv_row,
                        dim,
                        (score - maximum).exp() / denominator,
                    )?;
                }
                for record in 0..compressed_records.min(valid_compressed) {
                    let candidate = dense_candidates
                        .checked_add(record)
                        .ok_or_else(|| error("compressed value candidate overflow"))?;
                    let score = scores[candidate];
                    if score == f32::NEG_INFINITY {
                        continue;
                    }
                    let kv_row = flat3(
                        [b, record, 0],
                        [batch, compressed_records, dim],
                        "compressed value row",
                    )?;
                    accumulate_value(
                        &mut output,
                        output_row,
                        compressed,
                        kv_row,
                        dim,
                        (score - maximum).exp() / denominator,
                    )?;
                }
            }
        }
    }
    Ok(output)
}

pub(super) fn dot(
    left: &[f32],
    left_offset: usize,
    right: &[f32],
    right_offset: usize,
    dim: usize,
) -> Result<f32> {
    let left_end = left_offset
        .checked_add(dim)
        .ok_or_else(|| error("dot left end overflow"))?;
    let right_end = right_offset
        .checked_add(dim)
        .ok_or_else(|| error("dot right end overflow"))?;
    let left = left
        .get(left_offset..left_end)
        .ok_or_else(|| error("dot left row is out of bounds"))?;
    let right = right
        .get(right_offset..right_end)
        .ok_or_else(|| error("dot right row is out of bounds"))?;
    Ok(left
        .iter()
        .zip(right)
        .fold(0.0f32, |sum, (&a, &b)| sum + a * b))
}

pub(super) fn accumulate_value(
    output: &mut [f32],
    output_offset: usize,
    value: &[f32],
    value_offset: usize,
    dim: usize,
    probability: f32,
) -> Result<()> {
    let output_end = output_offset
        .checked_add(dim)
        .ok_or_else(|| error("attention output end overflow"))?;
    let value_end = value_offset
        .checked_add(dim)
        .ok_or_else(|| error("attention value end overflow"))?;
    let output = output
        .get_mut(output_offset..output_end)
        .ok_or_else(|| error("attention output row is out of bounds"))?;
    let value = value
        .get(value_offset..value_end)
        .ok_or_else(|| error("attention value row is out of bounds"))?;
    for (destination, &source) in output.iter_mut().zip(value) {
        *destination += probability * source;
    }
    Ok(())
}
