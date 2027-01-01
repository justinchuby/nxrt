use super::*;

pub(in super::super) fn projection_plan() -> super::super::decoded_projection::DecodedProjectionPlan
{
    super::super::decoded_projection::DecodedProjectionPlan::for_current_pool(
        std::num::NonZeroUsize::new(if super::super::matmul::serial_projection_is_portable() {
            4
        } else {
            1
        })
        .unwrap(),
    )
}

/// Write one projection into caller-owned initialized staging. Geometry errors
/// are rejected before calculation; a decoder/compute failure may alter staging.
/// Callers publish their actual tensor output only after this succeeds.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn linear_packed_prepared(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    plan: super::super::decoded_projection::DecodedProjectionPlan,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    if fused_fp32::available_for(format) {
        return fused_fp32::linear_packed_prepared_fused(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            scratch,
            output,
        );
    }
    if super::super::matmul::serial_projection_is_portable() {
        linear_packed_prepared_tiled::<4>(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            scratch,
            output,
        )
    } else {
        linear_packed_prepared_tiled::<1>(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            scratch,
            output,
        )
    }
}

/// Apply canonical compressed rows without materializing the full f32 weight
/// matrix. Portable compute keeps at most four decoded rows per worker;
/// reference/AVX2 routes retain one row. Every tile is reused across tokens.
#[cfg(test)]
pub(super) fn linear_packed_grouped(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    if fused_fp32::available_for(format) {
        let plan = projection_plan();
        let [cols, dec] = plan.workspace_elements(rows, in_features, out_features)?;
        let mut backing = vec![0.0f32; cols + dec];
        let scratch = ProjectionScratch::test_binding(&mut backing);
        let out_len = rows
            .checked_mul(out_features)
            .ok_or_else(|| error("output element count overflow"))?;
        let mut output = vec![0.0f32; out_len];
        fused_fp32::linear_packed_prepared_fused(
            format,
            packed,
            input,
            rows,
            in_features,
            out_features,
            bias,
            plan,
            &scratch,
            &mut output,
        )?;
        return Ok(output);
    }
    if super::super::matmul::serial_projection_is_portable() {
        linear_packed_tiled::<4>(format, packed, input, rows, in_features, out_features, bias)
    } else {
        linear_packed_tiled::<1>(format, packed, input, rows, in_features, out_features, bias)
    }
}

/// Validated packed rows and their resolved canonical decoder. Storage policy
/// does not choose another representation parser or arithmetic implementation.
#[derive(Clone, Copy)]
pub(in super::super) struct PackedProjectionRows<'a> {
    pub(super) packed: &'a [u8],
    pub(super) stride: usize,
    pub(super) in_features: usize,
    pub(super) block_values: usize,
    pub(super) block_bytes: usize,
    pub(super) decode: fn(&[u8], &mut [f32]),
}

impl<'a> PackedProjectionRows<'a> {
    pub(in super::super) fn new(
        format: BlockFormat,
        packed: &'a [u8],
        input: &[f32],
        rows: usize,
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
    ) -> Result<Self> {
        let stride = in_features
            .div_ceil(format.qk())
            .checked_mul(format.block_bytes())
            .ok_or_else(|| error("streamed packed row byte count overflow"))?;
        let expected = out_features
            .checked_mul(stride)
            .ok_or_else(|| error("streamed packed projection byte count overflow"))?;
        if packed.len() != expected
            || rows.checked_mul(in_features) != Some(input.len())
            || bias.is_some_and(|bias| bias.len() != out_features)
        {
            return Err(error(format!(
                "streamed projection geometry mismatch: packed={} (expected {expected}), input={} for [{rows},{in_features}], bias={:?} for {out_features} outputs",
                packed.len(),
                input.len(),
                bias.map(<[f32]>::len)
            )));
        }
        Ok(Self {
            packed,
            stride,
            in_features,
            block_values: format.qk(),
            block_bytes: format.block_bytes(),
            decode: format.decoder(),
        })
    }

    pub(super) fn decoder(self) -> impl FnMut(usize, &mut [f32]) -> Result<()> + 'a {
        let mut block = [0.0f32; IQ_SUPER_QK];
        move |feature, weight_row: &mut [f32]| {
            let packed_row = &self.packed[feature * self.stride..(feature + 1) * self.stride];
            for (index, bytes) in packed_row.chunks_exact(self.block_bytes).enumerate() {
                let start = index * self.block_values;
                let count = self.block_values.min(self.in_features - start);
                let target = &mut weight_row[start..start + count];
                if count == self.block_values {
                    (self.decode)(bytes, target);
                } else {
                    (self.decode)(bytes, &mut block[..self.block_values]);
                    target.copy_from_slice(&block[..count]);
                }
            }
            Ok(())
        }
    }
}

pub(super) fn project_packed_tile<const FEATURE_TILE: usize>(
    input: &[f32],
    decoded: &mut [f32],
    output: &mut [f32],
    rows: usize,
    k: usize,
    features: usize,
) -> Result<()> {
    #[cfg(target_arch = "aarch64")]
    if features == 4
        && super::super::matmul::project_four(input, decoded, rows, k, |start, tile| {
            for (j, col) in output.chunks_exact_mut(rows).enumerate() {
                for (i, row) in tile.iter().enumerate() {
                    col[start + i] = row[j];
                }
            }
        })
    {
        return Ok(());
    }
    // C^T = decoded_rows * input^T writes the column-major tile directly.
    // Keep the established reference/AVX2 geometry and portable K order.
    if FEATURE_TILE == 1 {
        super::super::matmul::gemm_bt_serial(input, decoded, output, rows, k, 1)
    } else {
        super::super::matmul::gemm_bt_serial(decoded, input, output, features, k, rows)
    }
}

/// Choose a 16-column-aligned work-stealing tile width for fused packed operators,
/// falling back to bounded evenly divided strips on portable targets.
pub(in super::super) fn choose_fused_col_chunk(
    out_features: usize,
    rows: usize,
    in_features: usize,
    shard_limit: usize,
) -> Option<usize> {
    if fused_fp32::available() {
        return fused_fp32::choose_col_chunk(out_features, rows, in_features, shard_limit);
    }
    let pool_threads =
        super::super::decoded_projection::active_projection_pool_width().min(shard_limit);
    if pool_threads <= 1 || out_features <= 16 {
        return None;
    }
    let work = rows
        .saturating_mul(in_features)
        .saturating_mul(out_features);
    if work < 16_384 {
        return None;
    }
    Some(
        out_features
            .div_ceil(pool_threads * 4)
            .max(16)
            .next_multiple_of(16)
            .min(out_features),
    )
}

/// Run up to `shard_limit` concurrently active logical shards across `0..num_tiles`
/// dynamic tiles.
#[inline]
pub(in super::super) fn run_bounded_fused_tiles<F>(shard_limit: usize, num_tiles: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    fused_fp32::run_bounded_tiles(shard_limit, num_tiles, f);
}

pub(super) const STRIP_STACK_VALUES: usize = 4096;

/// A four-column tile can borrow unused staging if it exceeds stack capacity.
pub(in super::super) fn strip_scratch_width(rows: usize, k: usize) -> usize {
    if cfg!(target_arch = "aarch64") && rows >= 8 && k > STRIP_STACK_VALUES / 4 {
        k.checked_mul(4).unwrap_or(0)
    } else {
        0
    }
}

/// Project columns `col_start..col_start + col_len` for `rows` tokens into
/// `dst_ptr` (row stride `dst_stride`, column offset `dst_col_offset`) on the
/// current worker thread, using 0-ULP fused AVX2+FMA when available and portable
/// `gemm_bt_serial` decoding otherwise.
///
/// # Safety
/// `dst_ptr` must be valid for exclusive writes at
/// `row * dst_stride + (dst_col_offset..dst_col_offset + col_len)` for every
/// `row in 0..rows`, with `dst_col_offset + col_len <= dst_stride`.
#[allow(clippy::too_many_arguments)]
pub(in super::super) unsafe fn project_col_strip_serial(
    format: BlockFormat,
    rows_meta: PackedProjectionRows<'_>,
    input: &[f32],
    rows: usize,
    force_multirow: bool,
    scratch: &mut [f32],
    bias: Option<&[f32]>,
    col_start: usize,
    col_len: usize,
    dst_stride: usize,
    dst_col_offset: usize,
    dst_ptr: *mut f32,
) -> Result<()> {
    let in_features = rows_meta.in_features;
    #[cfg(not(target_arch = "aarch64"))]
    let _ = scratch;
    if rows == 0 || col_len == 0 {
        return Ok(());
    }
    if fused_fp32::available_for(format) {
        // SAFETY: `fused_fp32::available_for(format)` is true and caller verified `dst_ptr` bounds.
        unsafe {
            fused_fp32::project_col_strip_avx2(
                format,
                rows_meta,
                input,
                rows,
                force_multirow,
                in_features,
                bias,
                col_start,
                col_len,
                dst_stride,
                dst_col_offset,
                dst_ptr,
            );
        }
        return Ok(());
    }

    if in_features == 0 {
        let bias_strip = bias.map(|b| &b[col_start..col_start + col_len]);
        for r in 0..rows {
            // SAFETY: caller verified `dst_ptr` owns `dst_col_offset..+col_len` per row;
            // `bias_strip` is bounds-checked above and raw-pointer writes keep uninit destinations sound.
            unsafe {
                let row_ptr = dst_ptr.add(r * dst_stride + dst_col_offset);
                if let Some(strip) = bias_strip {
                    std::ptr::copy_nonoverlapping(strip.as_ptr(), row_ptr, col_len);
                } else {
                    for c in 0..col_len {
                        row_ptr.add(c).write(0.0);
                    }
                }
            }
        }
        return Ok(());
    }

    let mut decode_row = rows_meta.decoder();
    let mut stack_w = [0.0f32; STRIP_STACK_VALUES];
    let mut stack_col = [0.0f32; 256];

    // Feed the NEON 8x4 kernel without growing per-worker scratch. Decode each
    // weight row once and borrow successive token windows from the input.
    #[cfg(target_arch = "aarch64")]
    let tile = if scratch.len() > stack_w.len() {
        scratch
    } else {
        &mut stack_w[..]
    };
    #[cfg(target_arch = "aarch64")]
    // Decode four independent Q8_0 outputs together even for one token.
    // gemm_bt_serial vectorizes across columns and keeps the scalar K order.
    // This is distinct from standalone SDOT, which reduces within a block.
    if (rows >= 8 || (rows == 1 && uses_q8_0_f32_neon(format, in_features)))
        && col_len >= 4
        && in_features <= tile.len() / 4
    {
        let window = stack_col.len() / 4;
        let input = &input[..rows * in_features];
        for local in (0..col_len).step_by(4) {
            let width = (col_len - local).min(4);
            let col = col_start + local;
            let weights = &mut tile[..width * in_features];
            for (j, weight) in weights.chunks_exact_mut(in_features).enumerate() {
                decode_row(col + j, weight)?;
            }
            let offsets = bias.map(|b| &b[col..col + width]);
            if super::super::matmul::project_four(
                input,
                weights,
                rows,
                in_features,
                |start, tile| {
                    for (i, row) in tile.into_iter().enumerate() {
                        let base = (start + i) * dst_stride + dst_col_offset + local;
                        for (j, value) in row.into_iter().enumerate() {
                            let out = offsets.map_or(value, |b| value + b[j]);
                            // SAFETY: project_four accepts only full strips. Every
                            // store stays within the caller's exclusive columns.
                            unsafe { dst_ptr.add(base + j).write(out) };
                        }
                    }
                },
            ) {
                continue;
            }
            for (index, tokens) in input.chunks(window * in_features).enumerate() {
                let count = tokens.len() / in_features;
                let output = &mut stack_col[..count * width];
                super::super::matmul::gemm_bt_serial(
                    tokens,
                    weights,
                    output,
                    count,
                    in_features,
                    width,
                )?;
                for (r, values) in output.chunks_exact(width).enumerate() {
                    let base = (index * window + r) * dst_stride + dst_col_offset + local;
                    for (j, &value) in values.iter().enumerate() {
                        let out = offsets.map_or(value, |b| value + b[j]);
                        // SAFETY: the window stays within rows and local + j
                        // is inside the caller's exclusive column strip.
                        unsafe { dst_ptr.add(base + j).write(out) };
                    }
                }
            }
        }
        return Ok(());
    }

    let mut heap_w = Vec::new();
    let w_buf: &mut [f32] = if in_features <= stack_w.len() {
        &mut stack_w[..in_features]
    } else {
        heap_w.resize(in_features, 0.0);
        &mut heap_w
    };
    let mut heap_col = Vec::new();
    let col_out: &mut [f32] = if rows <= stack_col.len() {
        &mut stack_col[..rows]
    } else {
        heap_col.resize(rows, 0.0);
        &mut heap_col
    };

    for local_c in 0..col_len {
        let col = col_start + local_c;
        decode_row(col, w_buf)?;
        super::super::matmul::gemm_bt_serial(input, w_buf, col_out, rows, in_features, 1)?;
        let b_val = bias.map(|b| b[col]);
        let dst_c = dst_col_offset + local_c;
        for (r, &val) in col_out.iter().enumerate() {
            let out = if let Some(b) = b_val { val + b } else { val };
            // SAFETY: caller verified `dst_ptr` owns `r * dst_stride + dst_c`.
            unsafe {
                dst_ptr.add(r * dst_stride + dst_c).write(out);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_packed_prepared_tiled<const FEATURE_TILE: usize>(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    plan: super::super::decoded_projection::DecodedProjectionPlan,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    let packed_rows =
        PackedProjectionRows::new(format, packed, input, rows, in_features, out_features, bias)?;
    let make_decoder = || packed_rows.decoder();
    let project = project_packed_tile::<FEATURE_TILE>;
    let (columns, decoded) = plan.split_scratch(rows, in_features, out_features, scratch)?;
    plan.project::<FEATURE_TILE, _>(
        input,
        rows,
        in_features,
        out_features,
        bias,
        output,
        columns,
        decoded,
        make_decoder,
        project,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_packed_tiled<const FEATURE_TILE: usize>(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let packed_rows =
        PackedProjectionRows::new(format, packed, input, rows, in_features, out_features, bias)?;
    let make_decoder = || packed_rows.decoder();
    let project = project_packed_tile::<FEATURE_TILE>;
    let elements = rows.checked_mul(out_features).ok_or_else(|| {
        error("owned projection output element count overflows; reduce batch or output features")
    })?;
    let mut output = super::super::decoded_projection::zeroed_f32(
        "block-quantized projection",
        "owned output staging",
        elements,
    )?;
    super::super::decoded_projection::linear_decoded_grouped_into::<FEATURE_TILE, _>(
        "block-quantized projection",
        input,
        rows,
        in_features,
        out_features,
        bias,
        &mut output,
        make_decoder,
        project,
        super::super::decoded_projection::dispatch_decoded_columns,
    )?;
    Ok(output)
}
