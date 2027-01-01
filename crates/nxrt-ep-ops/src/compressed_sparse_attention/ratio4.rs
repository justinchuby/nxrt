use super::*;

pub(super) enum CacheOutput {
    F32(Vec<f32>),
    U8(Vec<u8>),
}

pub(super) struct Ratio4Stream {
    pub(super) logical: Vec<f32>,
    pub(super) packed: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compress_ratio4_stream<F>(
    source_kv: &[f32],
    source_gate: &[f32],
    ape: &[f32],
    norm: &[f32],
    carry: &mut [f32],
    batch: usize,
    sequence: usize,
    start: usize,
    output_width: usize,
    packed_width: usize,
    emitted_per_batch: usize,
    finalize: F,
) -> Result<Ratio4Stream>
where
    F: Fn(&[f32], &[f32], usize) -> Result<(Vec<f32>, Vec<u8>)>,
{
    const RATIO: usize = 4;
    const CARRY_SLOTS: usize = 8;
    let source_width = output_width
        .checked_mul(2)
        .ok_or_else(|| error("ratio-4 source width overflow"))?;
    let mut logical = fallible_filled(
        checked_product(
            &[batch, emitted_per_batch, output_width],
            "ratio-4 emitted logical records",
        )?,
        0.0f32,
        "ratio-4 emitted logical records",
    )?;
    let mut packed = fallible_filled(
        checked_product(
            &[batch, emitted_per_batch, packed_width],
            "ratio-4 emitted packed records",
        )?,
        0u8,
        "ratio-4 emitted packed records",
    )?;
    let mut emitted_counts = fallible_filled(batch, 0usize, "ratio-4 emitted counts")?;

    for b in 0..batch {
        for s in 0..sequence {
            let position = start
                .checked_add(s)
                .filter(|&value| value <= isize::MAX as usize)
                .ok_or_else(|| error("ratio-4 absolute position overflow"))?;
            let phase = position % RATIO;
            let slot = RATIO
                .checked_add(phase)
                .ok_or_else(|| error("ratio-4 current carry slot overflow"))?;
            let source_row = flat3(
                [b, s, 0],
                [batch, sequence, source_width],
                "ratio-4 compressor source",
            )?;
            let ape_row = phase
                .checked_mul(source_width)
                .ok_or_else(|| error("ratio-4 APE row overflow"))?;
            let source_end = source_row
                .checked_add(source_width)
                .ok_or_else(|| error("ratio-4 compressor source end overflow"))?;
            let ape_end = ape_row
                .checked_add(source_width)
                .ok_or_else(|| error("ratio-4 APE row end overflow"))?;
            let kv_row = source_kv
                .get(source_row..source_end)
                .ok_or_else(|| error("ratio-4 compressor KV row is out of bounds"))?;
            let gate_row = source_gate
                .get(source_row..source_end)
                .ok_or_else(|| error("ratio-4 compressor gate row is out of bounds"))?;
            let ape_row = ape
                .get(ape_row..ape_end)
                .ok_or_else(|| error("ratio-4 compressor APE row is out of bounds"))?;
            for d in 0..source_width {
                carry[carry_offset(b, slot, 0, d, CARRY_SLOTS, source_width)?] = kv_row[d];
                carry[carry_offset(b, slot, 1, d, CARRY_SLOTS, source_width)?] =
                    gate_row[d] + ape_row[d];
            }
            // "Overlap factor 2" is the two-channel 8-slot carry; the source
            // still emits one record at each four-token boundary.
            if !position
                .checked_add(1)
                .ok_or_else(|| error("ratio-4 boundary position overflow"))?
                .is_multiple_of(RATIO)
            {
                continue;
            }

            let block_start = position
                .checked_add(1)
                .and_then(|value| value.checked_sub(RATIO))
                .ok_or_else(|| error("ratio-4 block start underflow"))?;
            let pooled = pool_ratio4_record(carry, b, output_width, source_width, CARRY_SLOTS)?;
            let (record, bytes) = finalize(&pooled, norm, block_start)?;
            if record.len() != output_width || bytes.len() != packed_width {
                return Err(error("ratio-4 finalized record width mismatch"));
            }
            let emitted = emitted_counts[b];
            if emitted >= emitted_per_batch {
                return Err(error("ratio-4 emitted more records than expected"));
            }
            let logical_offset = b
                .checked_mul(emitted_per_batch)
                .and_then(|value| value.checked_add(emitted))
                .and_then(|value| value.checked_mul(output_width))
                .ok_or_else(|| error("ratio-4 logical record offset overflow"))?;
            let packed_offset = b
                .checked_mul(emitted_per_batch)
                .and_then(|value| value.checked_add(emitted))
                .and_then(|value| value.checked_mul(packed_width))
                .ok_or_else(|| error("ratio-4 packed record offset overflow"))?;
            let logical_end = logical_offset
                .checked_add(output_width)
                .ok_or_else(|| error("ratio-4 logical record end overflow"))?;
            let packed_end = packed_offset
                .checked_add(packed_width)
                .ok_or_else(|| error("ratio-4 packed record end overflow"))?;
            logical
                .get_mut(logical_offset..logical_end)
                .ok_or_else(|| error("ratio-4 logical record is out of bounds"))?
                .copy_from_slice(&record);
            packed
                .get_mut(packed_offset..packed_end)
                .ok_or_else(|| error("ratio-4 packed record is out of bounds"))?
                .copy_from_slice(&bytes);
            emitted_counts[b] = emitted
                .checked_add(1)
                .ok_or_else(|| error("ratio-4 emitted count overflow"))?;

            for previous_slot in 0..RATIO {
                let current_slot = RATIO
                    .checked_add(previous_slot)
                    .ok_or_else(|| error("ratio-4 shift slot overflow"))?;
                for state in 0..2 {
                    for d in 0..source_width {
                        let source =
                            carry_offset(b, current_slot, state, d, CARRY_SLOTS, source_width)?;
                        let destination =
                            carry_offset(b, previous_slot, state, d, CARRY_SLOTS, source_width)?;
                        carry[destination] = carry[source];
                        carry[source] = if state == 0 { 0.0 } else { f32::NEG_INFINITY };
                    }
                }
            }
        }
    }
    if emitted_counts
        .iter()
        .any(|&count| count != emitted_per_batch)
    {
        return Err(error(format!(
            "ratio-4 record emission mismatch: expected {emitted_per_batch} per batch, got {emitted_counts:?}"
        )));
    }
    Ok(Ratio4Stream { logical, packed })
}

pub(super) fn pool_ratio4_record(
    carry: &[f32],
    batch: usize,
    output_width: usize,
    source_width: usize,
    carry_slots: usize,
) -> Result<Vec<f32>> {
    const RATIO: usize = 4;
    let mut pooled = fallible_filled(output_width, 0.0f32, "ratio-4 pooled record")?;
    for (d, destination) in pooled.iter_mut().enumerate() {
        let mut maximum = f32::NEG_INFINITY;
        for candidate in 0..RATIO * 2 {
            let (slot, channel) = if candidate < RATIO {
                (candidate, 0)
            } else {
                (candidate, output_width)
            };
            let source_dim = channel
                .checked_add(d)
                .ok_or_else(|| error("ratio-4 pooled source dimension overflow"))?;
            maximum = maximum
                .max(carry[carry_offset(batch, slot, 1, source_dim, carry_slots, source_width)?]);
        }
        if !maximum.is_finite() {
            return Err(error(format!(
                "ratio-4 compression block has no finite score for dimension {d}"
            )));
        }
        let mut numerator = 0.0f32;
        let mut denominator = 0.0f32;
        for candidate in 0..RATIO * 2 {
            let (slot, channel) = if candidate < RATIO {
                (candidate, 0)
            } else {
                (candidate, output_width)
            };
            let source_dim = channel
                .checked_add(d)
                .ok_or_else(|| error("ratio-4 pooled source dimension overflow"))?;
            let score = carry[carry_offset(batch, slot, 1, source_dim, carry_slots, source_width)?];
            if score == f32::NEG_INFINITY {
                continue;
            }
            let weight = (score - maximum).exp();
            numerator += weight
                * carry[carry_offset(batch, slot, 0, source_dim, carry_slots, source_width)?];
            denominator += weight;
        }
        if denominator == 0.0 || !denominator.is_finite() || !numerator.is_finite() {
            return Err(error(format!(
                "ratio-4 compression softmax is invalid for dimension {d}"
            )));
        }
        *destination = numerator / denominator;
    }
    Ok(pooled)
}

pub(super) fn reset_ratio4_carry(
    carry: &mut [f32],
    batch: usize,
    slots: usize,
    width: usize,
) -> Result<()> {
    for b in 0..batch {
        reset_ratio128_row(carry, b, slots, width)?;
    }
    Ok(())
}

pub(super) fn hadamard_bf16(values: &mut [f32]) -> Result<()> {
    if !values.len().is_power_of_two() {
        return Err(unsupported(format!(
            "Hadamard index width must be a power of two, got {}",
            values.len()
        )));
    }
    let mut span = 1usize;
    while span < values.len() {
        let step = span
            .checked_mul(2)
            .ok_or_else(|| error("Hadamard step overflow"))?;
        for start in (0..values.len()).step_by(step) {
            for offset in 0..span {
                let left = start
                    .checked_add(offset)
                    .ok_or_else(|| error("Hadamard left offset overflow"))?;
                let right = left
                    .checked_add(span)
                    .ok_or_else(|| error("Hadamard right offset overflow"))?;
                let a = values[left];
                let b = values[right];
                values[left] = a + b;
                values[right] = a - b;
            }
        }
        span = step;
    }
    let scale = 1.0 / (values.len() as f32).sqrt();
    for value in values {
        *value = half::bf16::from_f32(*value * scale).to_f32();
    }
    Ok(())
}
