use super::*;

/// Each split subgroup stores one float4 per row before reduction.
/// A single subgroup needs no shared memory. All split counts are powers of two.
fn split_groups(
    rows: usize,
    mut groups: usize,
    bytes: u32,
    supports: impl Fn(u32) -> Result<bool>,
) -> Result<usize> {
    if groups == 1 {
        return Ok(1);
    }
    let capacity = bytes as usize / 16 / rows;
    while groups > 1 {
        if groups <= capacity && supports(groups as u32 * 32)? {
            break;
        }
        groups /= 2;
    }
    Ok(groups)
}

fn half_split(rows: usize, slices: usize, vec8: usize) -> usize {
    let (width_limit, minimum_depth, four_limit) = match rows {
        1 => (512, 64, 127),
        _ => (256, 32, 128),
    };
    if slices >= width_limit || vec8 < minimum_depth {
        1
    } else if slices < 128 && vec8 >= 256 {
        8
    } else if slices <= four_limit && vec8 >= 128 {
        4
    } else {
        2
    }
}

fn q8_split(rows: usize, slices: usize, blocks: usize) -> usize {
    // Multiple row tiles or wide outputs already expose independent work.
    if projection_rows(rows).1 > 1
        || slices > 512
        || blocks < 32
        || (rows == 1 && slices == 512 && blocks < 128)
    {
        1
    } else if slices < 128 && blocks >= 256 {
        8
    } else if blocks >= 128 && (rows > 1 || slices <= 128) {
        4
    } else {
        2
    }
}

#[test]
fn split_groups_fit_partial_storage_and_threads() -> Result<()> {
    assert_eq!(split_groups(1, 8, 127, |_| Ok(true))?, 4);
    assert_eq!(split_groups(1, 8, 128, |_| Ok(true))?, 8);
    let pick = |bytes, limit| split_groups(3, 8, bytes, |n| Ok(n <= limit));
    for groups in [2, 4, 8] {
        let bytes = 3 * 16 * groups;
        assert_eq!(pick(bytes, 256)?, groups as usize);
        assert_eq!(pick(bytes - 1, 256)?, groups as usize / 2);
        assert_eq!(pick(bytes, groups * 32 - 1)?, groups as usize / 2);
    }
    assert_eq!(pick(0, 256)?, 1);
    Ok(())
}

#[test]
fn projection_split_respects_width_and_tile_boundaries() {
    assert_eq!(q8_split(1, 512, 127), 1);
    assert_eq!(q8_split(1, 512, 128), 2);
    assert_eq!(q8_split(1, 128, 128), 4);
    assert_eq!(q8_split(1, 129, 128), 2);
    assert_eq!(q8_split(2, 512, 128), 4);
    assert_eq!(q8_split(1, 513, 128), 1);
    assert_eq!(q8_split(1, 127, 256), 8);
    assert_eq!(q8_split(4, 512, 127), 2);
    assert_eq!(q8_split(5, 512, 128), 1);
    assert_eq!(half_split(1, 128, 128), 2);
    assert_eq!(half_split(2, 128, 128), 4);
    assert_eq!(half_split(1, 256, 64), 2);
    assert_eq!(half_split(2, 256, 64), 1);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph(
    builder: &mut crate::drift::builder::Builder,
    node: &Node,
    activation: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    weight_info: (DataType, &[usize]),
    output_shape: &[usize],
    subgroup: bool,
    activation_matches_weights: bool,
    head_view: Option<[i32; 3]>,
) -> Result<crate::drift::builder::Value> {
    emit_graph_with_gate(
        builder,
        node,
        activation,
        weights,
        input_shape,
        weight_info,
        output_shape,
        subgroup,
        activation_matches_weights,
        head_view,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_with_gate(
    builder: &mut crate::drift::builder::Builder,
    node: &Node,
    activation: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    (weight_dtype, weight_shape): (DataType, &[usize]),
    output_shape: &[usize],
    subgroup: bool,
    activation_matches_weights: bool,
    head_view: Option<[i32; 3]>,
    scalar_sigmoid_gate: Option<&crate::drift::builder::Value>,
    input_gate: Option<&crate::drift::builder::Value>,
) -> Result<crate::drift::builder::Value> {
    emit_matrix(
        builder,
        &Matrix::from_node(node)?,
        activation,
        weights,
        input_shape,
        (weight_dtype, weight_shape),
        output_shape,
        subgroup,
        activation_matches_weights,
        head_view,
        scalar_sigmoid_gate,
        input_gate,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_matrix(
    builder: &mut crate::drift::builder::Builder,
    matrix: &Matrix,
    activation: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    (weight_dtype, weight_shape): (DataType, &[usize]),
    output_shape: &[usize],
    subgroup: bool,
    activation_matches_weights: bool,
    head_view: Option<[i32; 3]>,
    scalar_sigmoid_gate: Option<&crate::drift::builder::Value>,
    input_gate: Option<&crate::drift::builder::Value>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let rows = matrix.graph_rows(input_shape, weight_dtype, weight_shape, output_shape)?;
    let (depth, columns) = (matrix.k, matrix.n);
    let weight_bytes = matrix.row_bytes * columns;
    let wire_words = i32::try_from(weight_bytes / 4)
        .map_err(|_| invalid("packed word count exceeds GPU limits"))?;
    if !weight_bytes.is_multiple_of(4) || weights.shape() != [1, 1, 1, wire_words] {
        return Err(invalid(
            "whole-graph weight port must preserve the exact word-aligned input bytes",
        ));
    }
    let activation_wire = super::super::bhwc(&[rows, depth])
        .ok_or_else(|| invalid("activation exceeds GPU limits"))?;
    let output_wire =
        super::super::bhwc(&[rows, columns]).ok_or_else(|| invalid("output exceeds GPU limits"))?;
    let output_shape = super::super::bhwc(output_shape)
        .ok_or_else(|| invalid("output rank exceeds GPU limits"))?;
    let (activation, direct_act_layout) = if let Some([groups, channels, width]) = head_view {
        let heads = groups
            .checked_mul(channels)
            .filter(|&heads| {
                groups > 1
                    && channels > 1
                    && width > 0
                    && width % 4 == 0
                    && heads
                        .checked_mul(width)
                        .is_some_and(|count| count as usize == depth)
            })
            .ok_or_else(|| invalid("head view geometry does not match the projection width"))?;
        if !subgroup
            || !supports_projection_view(rows)
            || matrix.weights != DataType::Uint8
            || activation.shape() != [1, rows as i32, heads, width]
        {
            return Err(invalid(
                "head view requires one Q8_0 row tile in dense head storage",
            ));
        }
        (activation.clone(), None)
    } else if input_gate.is_some() && rows == 1 && matrix.weights == DataType::Uint8 {
        let stored = activation.storage_view()?;
        match stored.shape() {
            [1, heads, 1, head_w]
                if head_w > 0
                    && head_w % 4 == 0
                    && heads.checked_mul(head_w) == Some(depth as i32) =>
            {
                (stored, Some((true, head_w / 4)))
            }
            [1, 1, heads, head_w]
                if head_w > 0
                    && head_w % 4 == 0
                    && heads.checked_mul(head_w) == Some(depth as i32) =>
            {
                (stored, Some((false, head_w / 4)))
            }
            _ => (builder.reshape(activation, activation_wire)?, None),
        }
    } else {
        (builder.reshape(activation, activation_wire)?, None)
    };
    if matrix.weights != DataType::Uint8 {
        use nxrt_ep_api::registry::try_select_kernel;
        enum Half {
            Vector8,
            Partial4,
            Verify8,
            Short4,
            WideTile,
            NarrowTile,
            General,
        }
        // Keep the reduction and intermediate precision of each implementation.
        // Check device limits lazily, in priority order.
        const KERNELS: &[Half] = &[
            Half::Vector8,
            Half::Partial4,
            Half::Verify8,
            Half::Short4,
            Half::WideTile,
            Half::NarrowTile,
            Half::General,
        ];
        let choice = try_select_kernel(KERNELS, |kind| -> Result<bool> {
            Ok(match kind {
                Half::Vector8 => rows == 1 && depth.is_multiple_of(8) && subgroup,
                Half::Partial4 => rows == 1 && depth.is_multiple_of(4),
                Half::Verify8 => {
                    subgroup
                        && (2..=8).contains(&rows)
                        && depth.is_multiple_of(8)
                        && builder.supports_x_workgroup(32)?
                }
                Half::Short4 => {
                    subgroup
                        && (2..=3).contains(&rows)
                        && depth.is_multiple_of(4)
                        && builder.supports_x_workgroup(32)?
                }
                Half::WideTile => {
                    subgroup
                        && rows >= 4
                        && depth.is_multiple_of(32)
                        && columns >= 8
                        && builder.supports_x_workgroup(128)?
                }
                Half::NarrowTile => {
                    subgroup
                        && rows >= 4
                        && depth.is_multiple_of(8)
                        && columns < 8
                        && builder.supports_x_workgroup(128)?
                }
                Half::General => true,
            })
        })?;
        let result = match choice.expect("unconditional general kernel").implementation {
            Half::Vector8 => {
                // Single-dispatch subgroup-parallel BF16/F16 GEMV: each 32-lane
                // simdgroup computes four output columns (one float4 slice) while
                // reading x once and loading 16-byte (8-element) weight vectors.
                let slices = columns.div_ceil(4);
                let vec8 = depth / 8;
                let sg_per_slice = split_groups(
                    1,
                    half_split(rows, slices, vec8),
                    builder.max_workgroup_bytes()?,
                    |threads| builder.supports_x_workgroup(threads),
                )?;
                let (launch, group, source) = if sg_per_slice == 1 {
                    let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                        4usize
                    } else {
                        1usize
                    };
                    let wg_threads = (sg_per_wg * 32) as u32;
                    let groups_z = slices.div_ceil(sg_per_wg) as u32;
                    (
                        Some([wg_threads, 1, groups_z]),
                        Some([wg_threads, 1, 1]),
                        metal_half_gemv_4col(matrix.weights, columns, depth, sg_per_wg),
                    )
                } else {
                    let wg_threads = (sg_per_slice * 32) as u32;
                    (
                        Some([wg_threads, 1, slices as u32]),
                        Some([wg_threads, 1, 1]),
                        metal_half_gemv_4col_split(matrix.weights, columns, depth, sg_per_slice),
                    )
                };
                // SAFETY: metal_half_gemv reads one activation row and indexes only
                // validated word-aligned packed BF16/F16 weight extents.
                unsafe {
                    builder.shader(
                        &source,
                        &[(c"x", &activation), (c"weights", weights)],
                        &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                        launch,
                        group,
                    )
                }?[0]
                    .clone()
            }
            Half::Partial4 => {
                let partials = depth.div_ceil(HALF_VALUES_PER_PARTIAL).min(MAX_PARTIALS);
                // The native sum combines sixteen partials in increasing order.
                // Keep those partials local for narrow, otherwise dispatch-bound projections.
                let fused = partials == 16
                    && columns.div_ceil(4) <= 32
                    && subgroup
                    && builder.supports_x_workgroup(16)?;
                let partial_shape = [
                    1,
                    if fused { 1 } else { partials as i32 },
                    1,
                    columns as i32,
                ];
                let launch = fused.then_some([16, 1, columns.div_ceil(4) as u32]);
                let group = fused.then_some([16, 1, 1]);
                // SAFETY: half_dot reads one row and indexes only validated packed words.
                let partial = unsafe {
                    builder.shader(
                        &half_dot(matrix.weights, columns, depth, partials, fused, subgroup),
                        &[(c"x", &activation), (c"weights", weights)],
                        &[(c"output", Tensor::new(partial_shape, Scalar::F32)?)],
                        launch,
                        group,
                    )
                }?;
                if fused || partials == 1 {
                    partial[0].clone()
                } else {
                    builder.reduce(crate::drift::builder::Reduction::Sum, &partial[0], 1 << 1)?
                }
            }
            Half::Verify8 => {
                // Small-M BF16/F16 weight-reusing GEMM (for speculative verify S=2..8):
                // each 32-lane simdgroup owns 4 columns and reuses every 16-byte weight
                // load across all `rows` tokens, with K-split for narrow matrices.
                let slices = columns.div_ceil(4);
                let vec8 = depth / 8;
                let sg_per_slice = split_groups(
                    rows,
                    half_split(rows, slices, vec8),
                    builder.max_workgroup_bytes()?,
                    |threads| builder.supports_x_workgroup(threads),
                )?;
                let (launch, group, source) = if sg_per_slice == 1 {
                    let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                        4usize
                    } else {
                        1usize
                    };
                    let wg_threads = (sg_per_wg * 32) as u32;
                    (
                        Some([wg_threads, 1, slices.div_ceil(sg_per_wg) as u32]),
                        Some([wg_threads, 1, 1]),
                        metal_half_gemm_small_m(matrix.weights, rows, columns, depth, sg_per_wg, 1),
                    )
                } else {
                    let wg_threads = (sg_per_slice * 32) as u32;
                    (
                        Some([wg_threads, 1, slices as u32]),
                        Some([wg_threads, 1, 1]),
                        metal_half_gemm_small_m(
                            matrix.weights,
                            rows,
                            columns,
                            depth,
                            1,
                            sg_per_slice,
                        ),
                    )
                };
                // SAFETY: validated packed BF16/F16 weight layout and 8-aligned depth.
                unsafe {
                    builder.shader(
                        &source,
                        &[(c"x", &activation), (c"weights", weights)],
                        &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                        launch,
                        group,
                    )
                }?[0]
                    .clone()
            }
            Half::Short4 => {
                // Reuse each weight vector across the short row tile while
                // accumulating in the order of the native F32 convolution.
                // SAFETY: every workgroup owns output slices across all input
                // rows, and the aligned packed weight layout was validated above.
                unsafe {
                    builder.shader(
                        &half_short_prefill(matrix.weights, columns, depth, rows),
                        &[(c"x", &activation), (c"weights", weights)],
                        &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                        Some([32, 1, columns.div_ceil(32) as u32]),
                        Some([32, 1, 1]),
                    )
                }?[0]
                    .clone()
            }
            Half::WideTile => {
                // Repack widened activations at their original precision. For large
                // native FP32 inputs, amortize a cached BHWC4-to-row-major reshape
                // across the output tiles without narrowing the activation.
                let tensor_ops = activation_matches_weights && builder.supports_tensor_ops()?;
                let mixed = !activation_matches_weights
                    && mixed_projection_fits(rows, columns, depth)
                    && builder.supports_tensor_ops()?;
                let packed = if mixed {
                    Some(builder.reshape(&activation, [1, rows as i32, (depth / 4) as i32, 4])?)
                } else if tensor_ops {
                    builder.pack_half_rowmajor(&activation, matrix.weights, rows, depth)?
                } else {
                    None
                };
                if let Some(x_packed) = packed {
                    // Split-K only handles short rows with matching half inputs.
                    let split_k: usize = if depth >= 8192
                        && rows <= 64
                        && columns >= 32
                        && columns.is_multiple_of(32)
                        && (rows.div_ceil(64) * columns.div_ceil(32)) <= 256
                    {
                        if depth.is_multiple_of(3072) {
                            3
                        } else if depth.is_multiple_of(4096) {
                            4
                        } else if depth.is_multiple_of(2048) {
                            2
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                    let split_words = if split_k > 1 {
                        split_k
                            .checked_mul(rows)
                            .and_then(|v| v.checked_mul(columns))
                            .and_then(|v| i32::try_from(v).ok())
                    } else {
                        None
                    };
                    if let Some(partial_words) = split_words {
                        let tile_m = if rows >= 48 { 64 } else { 32 };
                        let row_tiles = rows.div_ceil(tile_m);
                        let col_tiles = columns.div_ceil(32);
                        let k_chunk = depth / split_k;
                        let mm_source = metal_half_gemm_m4_direct_splitk(
                            matrix.weights,
                            rows,
                            columns,
                            depth,
                            tile_m,
                            row_tiles,
                            k_chunk,
                        );
                        // SAFETY: `x_packed`, `weights`, and `partial` are contiguous
                        // flat buffers covering `[rows, depth]`, `[columns, depth]`,
                        // and `[split_k, rows, columns]` respectively (`columns % 32 == 0`).
                        let partial = unsafe {
                            builder.shader(
                                &mm_source,
                                &[(c"x", &x_packed), (c"weights", weights)],
                                &[(
                                    c"output",
                                    Tensor::new([1, 1, 1, partial_words], Scalar::F32)?,
                                )],
                                Some([128, (split_k * row_tiles) as u32, col_tiles as u32]),
                                Some([128, 1, 1]),
                            )
                        }?[0]
                            .clone();
                        let slices = columns / 4;
                        let red_wg = if slices >= 256 && builder.supports_x_workgroup(256)? {
                            256usize
                        } else {
                            128usize
                        };
                        let red_source =
                            metal_half_gemm_splitk_reduce(rows, slices, split_k, red_wg);
                        // SAFETY: reduces `split_k` contiguous `[rows, slices]` float4
                        // slices from `partial` into `args.output` `[1, 1, rows, columns]`.
                        unsafe {
                            builder.shader(
                                &red_source,
                                &[(c"partial", &partial)],
                                &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                                Some([red_wg as u32, rows as u32, slices.div_ceil(red_wg) as u32]),
                                Some([red_wg as u32, 1, 1]),
                            )
                        }?[0]
                            .clone()
                    } else {
                        let (tile_m, tile_n) = if rows >= 128 && columns >= 64 {
                            (64usize, 64usize)
                        } else if rows >= 48 && columns >= 32 {
                            (64usize, 32usize)
                        } else {
                            (32usize, 32usize)
                        };
                        let row_tiles = rows.div_ceil(tile_m) as u32;
                        let col_tiles = columns.div_ceil(tile_n) as u32;
                        let source = metal_half_gemm_m4_direct(
                            matrix.weights,
                            mixed,
                            rows,
                            columns,
                            depth,
                            tile_m,
                            tile_n,
                        );
                        // SAFETY: `x_packed` and `weights` are contiguous row-major
                        // buffers (FP32 or matching half input, half weights).
                        // Bounds are clamped via `dextents`.
                        unsafe {
                            builder.shader(
                                &source,
                                &[(c"x", &x_packed), (c"weights", weights)],
                                &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                                Some([128, row_tiles, col_tiles]),
                                Some([128, 1, 1]),
                            )
                        }?[0]
                            .clone()
                    }
                } else {
                    let use_m4_32x32 =
                        tensor_ops && (rows.div_ceil(64) * columns.div_ceil(64)) < 256;
                    let (row_tiles, col_tiles, source) = if use_m4_32x32 {
                        (
                            rows.div_ceil(32) as u32,
                            columns.div_ceil(32) as u32,
                            metal_half_gemm_m4_32x32(matrix.weights, rows, columns, depth / 32),
                        )
                    } else if tensor_ops {
                        (
                            rows.div_ceil(64) as u32,
                            columns.div_ceil(64) as u32,
                            metal_half_gemm_m4_64x64(matrix.weights, rows, columns, depth / 32),
                        )
                    } else {
                        (
                            rows.div_ceil(64) as u32,
                            columns.div_ceil(32) as u32,
                            metal_half_gemm_simdgroup_64x32(
                                matrix.weights,
                                rows,
                                columns,
                                depth / 32,
                            ),
                        )
                    };
                    // SAFETY: validated packed BF16/F16 weight layout and aligned depth.
                    unsafe {
                        builder.shader(
                            &source,
                            &[(c"x", &activation), (c"weights", weights)],
                            &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                            Some([128, row_tiles, col_tiles]),
                            Some([128, 1, 1]),
                        )
                    }?[0]
                        .clone()
                }
            }
            Half::NarrowTile => {
                let row_groups = rows.div_ceil(4) as u32;
                let source = metal_half_gemm_narrow(matrix.weights, rows, columns, depth);
                // SAFETY: validated packed BF16/F16 weight layout and aligned depth.
                unsafe {
                    builder.shader(
                        &source,
                        &[(c"x", &activation), (c"weights", weights)],
                        &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                        Some([128, row_groups, 1]),
                        Some([128, 1, 1]),
                    )
                }?[0]
                    .clone()
            }
            Half::General => {
                // SAFETY: half_transpose emits a checked [K,N] matrix from the validated packed words.
                let rhs = unsafe {
                    builder.shader(
                        &half_transpose(matrix.weights, depth),
                        &[(c"weights", weights)],
                        &[(
                            c"output",
                            Tensor::new([1, 1, depth as i32, columns as i32], Scalar::F32)?,
                        )],
                        None,
                        None,
                    )
                }?;
                builder.matmul(&activation, &rhs[0])?
            }
        };
        return builder.reshape(&result, output_shape);
    }
    let format = matrix.format.unwrap_or(Format::Q8_0);
    if format != Format::Q8_0 {
        if head_view.is_some() || input_gate.is_some() || scalar_sigmoid_gate.is_some() {
            return Err(invalid("fused head/gate projections require Q8_0 format"));
        }
        let (block, _) = format.block();
        let blocks = depth / block;
        let table = packed_codecs::iq::needs_grid(format)
            .then(|| builder.iq_table())
            .transpose()?;
        let mut inputs = vec![(c"x", &activation), (c"weights", weights)];
        inputs.extend(table.as_ref().map(|value| (c"iq_table", value)));
        if subgroup
            && matches!(
                format,
                Format::Q1_0
                    | Format::Q4_0
                    | Format::Q4K
                    | Format::Q5K
                    | Format::Q6K
                    | Format::Iq4Xs
                    | Format::Iq3S
            )
            && rows <= 65535
            && builder.supports_x_workgroup(32)?
        {
            let slices = columns.div_ceil(4);
            let sg_per_wg = projection_subgroups(builder, format, rows, slices)?;
            let wg_threads = (sg_per_wg * 32) as u32;
            let groups_z = slices.div_ceil(sg_per_wg) as u32;
            let (source, groups_y) = if format == Format::Q4_0 {
                (
                    metal_q4_0_projection(columns, blocks, sg_per_wg, false),
                    rows,
                )
            } else {
                metal_k_projection(format, rows, columns, blocks, sg_per_wg)
            };
            // SAFETY: reads validated `[1, 1, rows, depth]` FP32 activations and exact
            // block-aligned packed weights (`columns * row_bytes`).
            let result = unsafe {
                builder.shader(
                    &source,
                    &inputs,
                    &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                    Some([wg_threads, groups_y as u32, groups_z]),
                    Some([wg_threads, 1, 1]),
                )
            }?;
            return builder.reshape(&result[0], output_shape);
        }
        let blocks_per_partial = (32 * BLOCKS_PER_PARTIAL / block).max(1);
        let partials = blocks.div_ceil(blocks_per_partial).min(MAX_PARTIALS);
        let use_subgroup =
            rows == 1 && partials > 1 && subgroup && builder.supports_x_workgroup(32)?;
        let source = projection_shader(
            columns,
            blocks,
            partials,
            use_subgroup,
            &codec_dot(format, matrix.row_bytes),
        );
        let (out_desc, grid, group) = if use_subgroup {
            (
                Tensor::new(output_wire, Scalar::F32)?,
                Some([32, rows as u32, columns.div_ceil(4) as u32]),
                Some([32, 1, 1]),
            )
        } else {
            (
                Tensor::new(
                    [1, partials as i32, rows as i32, columns as i32],
                    Scalar::F32,
                )?,
                None,
                None,
            )
        };
        // SAFETY: validated packed geometry and the canonical grid used by codec_dot.
        let partial =
            unsafe { builder.shader(&source, &inputs, &[(c"output", out_desc)], grid, group) }?;
        let result = if use_subgroup || partials == 1 {
            partial[0].clone()
        } else {
            builder.reduce(crate::drift::builder::Reduction::Sum, &partial[0], 1 << 1)?
        };
        return builder.reshape(&result, output_shape);
    }
    let (block, block_bytes) = Format::Q8_0.block();
    let blocks = depth / block;
    if subgroup
        && rows >= 64
        && columns >= 16
        && head_view.is_none()
        && input_gate.is_none()
        && scalar_sigmoid_gate.is_none()
        && builder.supports_x_workgroup(128)?
        && let Some(tile) = q8_prefill_tile(rows, columns, builder.supports_tensor_ops()?)
    {
        let source = (tile.shader)(rows, columns, blocks);
        // SAFETY: the shader and grid use the same registered tile dimensions.
        // The dense Q8_0 layout and wire extents were validated above.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"x", &activation), (c"weights", weights)],
                &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                Some([
                    128,
                    rows.div_ceil(tile.m) as u32,
                    columns.div_ceil(tile.n) as u32,
                ]),
                Some([128, 1, 1]),
            )
        }?;
        return builder.reshape(&result[0], output_shape);
    }
    // Smaller or gated prefill shares each weight load across up to four rows.
    if subgroup && rows >= 2 && input_gate.is_none() {
        let (tile_m, row_tiles) = projection_rows(rows);
        let slices = columns.div_ceil(4);
        let has_gate = scalar_sigmoid_gate.is_some();
        // With one row tile, splitting deep dots keeps more subgroups
        // busy on medium-width outputs. Wider outputs and multiple row
        // tiles already expose independent work without a shared reduction.
        let sg_per_slice = split_groups(
            rows,
            q8_split(rows, slices, blocks),
            builder.max_workgroup_bytes()?,
            |threads| builder.supports_x_workgroup(threads),
        )?;
        let (grid, group, source) = if sg_per_slice == 1 {
            let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                4usize
            } else {
                1usize
            };
            let wg_threads = (sg_per_wg * 32) as u32;
            let groups_z = slices.div_ceil(sg_per_wg) as u32;
            (
                Some([wg_threads, row_tiles as u32, groups_z]),
                Some([wg_threads, 1, 1]),
                metal_q8_gemm_prefill(
                    rows, columns, blocks, tile_m, sg_per_wg, has_gate, None, head_view,
                ),
            )
        } else {
            let wg_threads = (sg_per_slice * 32) as u32;
            (
                Some([wg_threads, 1, slices as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_gemm_prefill_split(
                    rows,
                    columns,
                    blocks,
                    sg_per_slice,
                    has_gate,
                    head_view,
                ),
            )
        };
        let gate_wire = scalar_sigmoid_gate
            .map(|g| builder.reshape(g, [1, 1, rows as i32, 1]))
            .transpose()?;
        let mut ports = vec![(c"x", &activation), (c"weights", weights)];
        if let Some(ref g) = gate_wire {
            ports.push((c"gate", g));
        }
        // SAFETY: validated dense Q8_0 weight layout and row/column extents.
        let result = unsafe {
            builder.shader(
                &source,
                &ports,
                &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                grid,
                group,
            )
        }?;
        return builder.reshape(&result[0], output_shape);
    }
    // Spread each short row's packed dot across lanes. Larger tiles keep the
    // column-parallel path, which uses fewer workgroups per row.
    let ordered_rows = subgroup && (9..=ROW_TILE).contains(&rows);
    let subgroup = subgroup && rows <= 8;
    if subgroup && blocks > BLOCKS_PER_PARTIAL {
        // Each 32-lane simdgroup computes four output columns (one float4 slice)
        // in lockstep, reusing x across all four columns and loading Q8_0 weights
        // with packed_char4. Share K across subgroups for deep, narrow dots.
        let slices = columns.div_ceil(4);
        let sg_per_slice = split_groups(
            1,
            q8_split(1, slices, blocks),
            builder.max_workgroup_bytes()?,
            |threads| builder.supports_x_workgroup(threads),
        )?;
        let read_x_pair = if let Some([groups, channels, head_width]) = head_view {
            let head_slices = head_width / 4;
            format!(
                "int s0 = block * 8 + w_lane * 2; \
                 int h0 = s0 / {head_slices}; \
                 int sh0 = (h0 % {groups}) * {channels} + h0 / {groups}; \
                 float4 x0 = args.x.Read(sh0, 0, s0 % {head_slices}); \
                 int s1 = s0 + 1; \
                 int h1 = s1 / {head_slices}; \
                 int sh1 = (h1 % {groups}) * {channels} + h1 / {groups}; \
                 float4 x1 = args.x.Read(sh1, 0, s1 % {head_slices});"
            )
        } else if input_gate.is_some() {
            match direct_act_layout {
                Some((true, hs)) => format!(
                    "int s0 = block * 8 + w_lane * 2; int s1 = s0 + 1; \
                     float4 x0 = args.x.Read(0, s0 / {hs}, s0 % {hs}) * args.in_gate.Read(0, 0, s0); \
                     float4 x1 = args.x.Read(0, s1 / {hs}, s1 % {hs}) * args.in_gate.Read(0, 0, s1);"
                ),
                Some((false, hs)) => format!(
                    "int s0 = block * 8 + w_lane * 2; int s1 = s0 + 1; \
                     float4 x0 = args.x.Read(s0 / {hs}, 0, s0 % {hs}) * args.in_gate.Read(0, 0, s0); \
                     float4 x1 = args.x.Read(s1 / {hs}, 0, s1 % {hs}) * args.in_gate.Read(0, 0, s1);"
                ),
                None => "int s0 = block * 8 + w_lane * 2; int s1 = s0 + 1; \
                         float4 x0 = args.x.Read(row, 0, s0) * args.in_gate.Read(0, 0, s0); \
                         float4 x1 = args.x.Read(row, 0, s1) * args.in_gate.Read(0, 0, s1);"
                    .to_owned(),
            }
        } else {
            "int s0 = block * 8 + w_lane * 2; \
             float4 x0 = args.x.Read(row, 0, s0); \
             float4 x1 = args.x.Read(row, 0, s0 + 1);"
                .to_owned()
        };
        let has_gate = scalar_sigmoid_gate.is_some();
        let (grid, group, source) = if sg_per_slice == 1 {
            let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                4usize
            } else {
                1usize
            };
            let wg_threads = (sg_per_wg * 32) as u32;
            let groups_z = slices.div_ceil(sg_per_wg) as u32;
            (
                Some([wg_threads, rows as u32, groups_z]),
                Some([wg_threads, 1, 1]),
                metal_q8_4col(columns, blocks, sg_per_wg, &read_x_pair, has_gate),
            )
        } else {
            let wg_threads = (sg_per_slice * 32) as u32;
            (
                Some([wg_threads, rows as u32, slices as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_4col_split(columns, blocks, sg_per_slice, &read_x_pair, has_gate),
            )
        };
        let gate_wire = scalar_sigmoid_gate
            .map(|g| builder.reshape(g, [1, 1, rows as i32, 1]))
            .transpose()?;
        let in_gate_wire = input_gate
            .map(|ig| {
                let stored = ig.storage_view()?;
                if stored.shape() == [1, 1, 1, depth as i32] {
                    Ok(stored)
                } else {
                    builder.reshape(ig, [1, 1, 1, depth as i32])
                }
            })
            .transpose()?;
        let mut ports = vec![(c"x", &activation), (c"weights", weights)];
        if let Some(ref g) = gate_wire {
            ports.push((c"gate", g));
        }
        if let Some(ref ig) = in_gate_wire {
            ports.push((c"in_gate", ig));
        }
        // SAFETY: the shader is the in-tree Q8_0 4-column projection. Activation,
        // output, and original compressed weight extents were checked above.
        let result = unsafe {
            builder.shader(
                &source,
                &ports,
                &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                grid,
                group,
            )
        }?;
        return builder.reshape(&result[0], output_shape);
    }
    let dot = if subgroup {
        // The 32-lane capability is provided by Metal. Its buffer handle
        // lets the shader read the original, half-aligned Q8_0 blocks.
        metal_q8_dot(blocks)
    } else {
        q8_bank(block_bytes, matrix.row_bytes, 0, "column")
    };
    let dot = if let Some([groups, channels, head_width]) = head_view {
        let slices = head_width / 4;
        dot.replace(
            "float4 x = args.x.Read(row, 0, block * 8 + word);",
            &format!(
                "int activation_slice = block * 8 + word; int head = activation_slice / {slices}; \
                 int source_head = (head % {groups}) * {channels} + head / {groups}; \
                 float4 x = args.x.Read(source_head, 0, activation_slice % {slices});"
            ),
        )
    } else {
        dot
    };
    let source = if ordered_rows {
        ordered_row_projection(columns, blocks, &dot)
    } else if subgroup && blocks <= BLOCKS_PER_PARTIAL {
        short_subgroup_projection(columns, blocks, &dot)
    } else {
        projection_shader(columns, blocks, 1, subgroup, &dot)
    };
    let group_width = 32;
    let grid = if ordered_rows {
        Some([(columns.next_multiple_of(32)) as u32, rows as u32, 1])
    } else {
        subgroup.then_some([group_width, rows as u32, columns.div_ceil(4) as u32])
    };
    let group = (subgroup || ordered_rows).then_some([group_width, 1, 1]);
    // SAFETY: the shader is the in-tree Q8_0 projection. Activation, output,
    // and original compressed weight extents were checked above.
    let result = unsafe {
        builder.shader(
            &source,
            &[(c"x", &activation), (c"weights", weights)],
            &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
            grid,
            group,
        )
    }?;
    builder.reshape(&result[0], output_shape)
}

pub(crate) fn emit_partition(
    builder: &mut crate::drift::builder::Builder,
    matrix: &Matrix,
    x: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    left: crate::drift::builder::Tensor,
    right: crate::drift::builder::Tensor,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    let [1, 1, rows, cut] = left.shape() else {
        return Err(invalid("invalid projection partition"));
    };
    let columns = matrix.n;
    let slices = columns / 4;
    if weights.shape() != [1, 1, 1, (matrix.row_bytes * columns / 4) as i32]
        || !matches!(rows, 2..=4)
        || cut <= 0
        || cut % 4 != 0
        || cut >= columns as i32
        || right.shape() != [1, 1, rows, columns as i32 - cut]
        || matrix.format != Some(Format::Q8_0)
        || !columns.is_multiple_of(4)
        || q8_split(rows as usize, slices, matrix.k / 32) != 1
    {
        return Err(invalid("invalid Q8 partition layout"));
    }
    let x = builder.reshape(x, [1, 1, rows, matrix.k as i32])?;
    let groups = if builder.supports_x_workgroup(128)? {
        4
    } else {
        1
    };
    let threads = (groups * 32) as u32;
    let source = metal_q8_gemm_prefill(
        rows as usize,
        columns,
        matrix.k / 32,
        rows as usize,
        groups,
        false,
        Some(cut as usize / 4),
        None,
    );
    // SAFETY: A subgroup writes one aligned slice in exactly one output for each row.
    let values = unsafe {
        builder.shader(
            &source,
            &[(c"x", &x), (c"weights", weights)],
            &[(c"left", left), (c"right", right)],
            Some([threads, 1, slices.div_ceil(groups) as u32]),
            Some([threads, 1, 1]),
        )?
    };
    let [a, b] = values
        .try_into()
        .map_err(|_| invalid("expected two partition outputs"))?;
    Ok((a, b))
}
