use super::*;

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_checked(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    opset: u64,
    inputs: &[crate::drift::builder::Value],
    shapes: &[Vec<usize>],
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let invalid = || {
        EpError::KernelFailed("Drift ScatterElements requires matching nonempty FP32, INT64 or aligned packed half data and updates, INT64 indices, a valid axis, and bounded geometry".into())
    };
    let ([data, indices, updates], [shape, index_shape, update_shape]) = (inputs, shapes) else {
        return Err(invalid());
    };
    let axis = elements_axis(node, shape.len()).ok_or_else(invalid)?;
    if shape.len() != index_shape.len()
        || index_shape.len() != update_shape.len()
        || index_shape
            .iter()
            .zip(update_shape)
            .any(|(&i, &u)| i != 1 && i != u)
        || shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .any(|(dim, (&extent, &index))| dim != axis && index > extent)
        || node
            .attributes
            .keys()
            .any(|attr| !matches!(attr.as_str(), "axis" | "reduction"))
    {
        return Err(invalid());
    }
    let reduction = ScatterReduction::parse(node, opset)
        .map_err(|error| EpError::KernelFailed(error.to_string()))?;
    let packed_half = matches!(dtype, DataType::Float16 | DataType::BFloat16);
    let packed_fp8 = dtype == DataType::Float8E4M3FN;
    let packed_narrow = packed_half || packed_fp8;
    let packed_shapes;
    let (shape, update_shape) = if packed_narrow {
        let align = if packed_fp8 { 16 } else { 8 };
        let divisor = if packed_fp8 { 4 } else { 2 };
        if reduction != ScatterReduction::None
            || axis + 1 == shape.len()
            || shape.last() != update_shape.last()
            || !shape
                .last()
                .is_some_and(|&n| n > 0 && n.is_multiple_of(align))
            || index_shape.last() != Some(&1)
        {
            return Err(EpError::KernelFailed(
                "packed narrow ScatterElements requires overwrite with a shared index per aligned row".into(),
            ));
        }
        packed_shapes = [shape, update_shape].map(|logical| {
            let mut words = logical.clone();
            *words.last_mut().expect("validated channel axis") /= divisor;
            words
        });
        (&packed_shapes[0], &packed_shapes[1])
    } else {
        (shape, update_shape)
    };
    let (word_width, scalar, ty) = match dtype {
        DataType::Float32 => (1, Scalar::F32, "float4"),
        DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN => (1, Scalar::I32, "int4"),
        DataType::Int64 => (2, Scalar::I32, "int4"),
        _ => return Err(invalid()),
    };
    // A channel-broadcast index selects the same destination for all four
    // words of an aligned FP32 slice.
    let aligned_update = (dtype == DataType::Float32 || packed_narrow)
        && axis + 1 < shape.len()
        && shape
            .last()
            .is_some_and(|channels| channels.is_multiple_of(4))
        && shape.last() == update_shape.last()
        && index_shape.last() == Some(&1);
    let vector_update = aligned_update && reduction == ScatterReduction::None;
    let single_vector_add =
        aligned_update && dtype == DataType::Float32 && reduction == ScatterReduction::Add;
    let update = match (dtype, reduction) {
        (
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN,
            ScatterReduction::None,
        ) if vector_update => "result = args.values.Read(0, 0, element / 4);".to_owned(),
        (DataType::Float32, ScatterReduction::None) => {
            "result[lane] = args.values.Read(0, 0, element / 4)[element % 4];".to_owned()
        }
        (DataType::Float32, ScatterReduction::Add) => {
            "result[lane] += args.values.Read(0, 0, element / 4)[element % 4];".to_owned()
        }
        (DataType::Float32, ScatterReduction::Mul) => {
            "result[lane] *= args.values.Read(0, 0, element / 4)[element % 4];".to_owned()
        }
        (DataType::Float32, ScatterReduction::Min | ScatterReduction::Max) => {
            // Match indexed scatter's NaN propagation even under fast math.
            // Each output lane visits all updates in index order.
            let compare = compare_update(reduction);
            format!(
                "int bits = ucl::Reinterpret<float, int>(result[lane]);\n\
                 int update = ucl::Reinterpret<float, int>(args.values.Read(0, 0, element / 4)[element % 4]);\n\
                 {compare}\n\
                 result[lane] = ucl::Reinterpret<int, float>(bits);"
            )
        }
        (DataType::Int64, ScatterReduction::None) => [
            READ_INT64_UPDATE,
            "result[lane] = update[low_lane]; result[lane + 1] = update[low_lane + 1];",
        ]
        .concat(),
        (DataType::Int64, ScatterReduction::Add) => [READ_INT64_UPDATE, ADD_INT64_UPDATE].concat(),
        _ => {
            return Err(EpError::KernelFailed(format!(
                "whole-graph ScatterElements reduction is unsupported for {dtype:?}; use none or add for INT64, or none, add, mul, min or max for FP32"
            )));
        }
    };
    let source_shape = super::super::bhwc(shape).ok_or_else(invalid)?;
    let index_wire = super::super::bhwc(index_shape).ok_or_else(invalid)?;
    let update_wire = super::super::bhwc(update_shape).ok_or_else(invalid)?;
    let axis = axis + 4 - shape.len();
    let extent = source_shape[axis];
    let length = update_wire[axis];
    let count = |shape: &[usize], limit| {
        checked_numel(shape)
            .filter(|&n| n > 0 && n <= limit)
            .map(|n| n as i32)
            .ok_or_else(invalid)
    };
    let output_count = count(shape, (i32::MAX - 3) as usize / word_width as usize)?;
    let index_count = count(index_shape, (i32::MAX - 3) as usize / 2)?;
    let update_count = count(update_shape, (i32::MAX - 3) as usize / word_width as usize)?;
    let flat = Tensor::new([1, 1, 1, output_count * word_width], scalar)?;
    let stride_words = source_shape[axis + 1..].iter().product::<i32>() * word_width;
    if (vector_update || single_vector_add)
        && index_count == length
        && (length == 1 || (narrow_updates && index_wire[axis] == length))
        && shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (extent, updates))| dim + 4 - shape.len() == axis || extent == updates)
    {
        let data = graph.reshape(data, flat.shape())?;
        let indices = graph.reshape(indices, [1, 1, 1, 2 * length])?;
        let update_width = if narrow_updates {
            let factor = if dtype == DataType::Float8E4M3FN {
                4
            } else {
                2
            };
            update_count
                .checked_mul(factor)
                .filter(|&n| n <= i32::MAX - 3)
                .ok_or_else(invalid)?
        } else {
            update_count
        };
        let stored_updates = updates.storage_view()?;
        let grouped_updates = match stored_updates.shape() {
            [1, 1, rows, channels]
                if rows > 1
                    && channels > 0
                    && channels % 4 == 0
                    && rows.checked_mul(channels) == Some(update_width) =>
            {
                Some(channels / 4)
            }
            _ => None,
        };
        let updates = if grouped_updates.is_some() {
            stored_updates
        } else {
            graph.reshape(updates, [1, 1, 1, update_width])?
        };
        let read_replacement = if narrow_updates {
            let (base, factor) = match dtype {
                DataType::Float16 => (crate::region::word_cast_shader::pack_f16_scatter_slice(), 2),
                DataType::Float8E4M3FN => (
                    crate::region::word_cast_shader::pack_f8e4m3_scatter_slice(),
                    4,
                ),
                _ => return Err(invalid()),
            };
            if let Some(row_slices) = grouped_updates {
                base.replace(
                    &format!("args.values.Read(0, 0, {factor} * source_slice + index / 4)[index % 4]"),
                    &format!(
                        "args.values.Read(({factor} * source_slice + index / 4) / {row_slices}, 0, ({factor} * source_slice + index / 4) % {row_slices})[index % 4]"
                    ),
                )
            } else {
                base
            }
        } else if single_vector_add {
            if let Some(row_slices) = grouped_updates {
                format!(
                    "replacement = args.data.Read(0, 0, slice) + args.values.Read(source_slice / {row_slices}, 0, source_slice % {row_slices});"
                )
            } else {
                "replacement = args.data.Read(0, 0, slice) + args.values.Read(0, 0, source_slice);"
                    .to_owned()
            }
        } else if let Some(row_slices) = grouped_updates {
            format!(
                "replacement = args.values.Read(source_slice / {row_slices}, 0, source_slice % {row_slices});"
            )
        } else {
            "replacement = args.values.Read(0, 0, source_slice);".to_owned()
        };
        let grid = super::super::region::builder::word_grid(output_count as usize);
        let [gx, gy, _] = grid;
        let stride = stride_words / 4;
        let write_status = if report_invalid {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            ""
        };
        let lookup = row_lookup(length, extent, stride);
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  {lookup}
  {ty} replacement;
  if (hit) {{
    int row = slice / ({stride} * {extent});
    int source_slice = (row * {length} + source_row) * {stride} + slice % {stride};
    {read_replacement}
  }} else {{
    replacement = args.data.Read(0, 0, slice);
  }}
  args.output.Write(replacement, 0, 0, slice);
  {write_status}
}}
"#
        );
        let mut outputs = vec![(c"output", flat)];
        if report_invalid {
            outputs.push((c"failed", Tensor::new([1, 1, 1, 1], Scalar::F32)?));
        }
        // SAFETY: every invocation owns one aligned output slice. The
        // replacement read removes exactly the indexed axis from that slice.
        let mut values = unsafe {
            graph.shader(
                &shader,
                &[
                    (c"data", &data),
                    (c"indices", &indices),
                    (c"values", &updates),
                ],
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        let failed = values.pop_if(|_| report_invalid);
        return Ok((graph.reshape(&values[0], output.shape())?, failed));
    }
    if narrow_updates {
        return Err(invalid());
    }
    // Multi-row shared-1D-index fast path: replace O(extent * length) per-slice
    // linear index scans with a single-workgroup O(extent + length) inverse map
    // `(last_i, count, first_i)` + O(1) gather-scatter (with exact sequential
    // fallback only for target slots with duplicate `Add` hits).
    if (vector_update || single_vector_add)
        && length > 1
        && index_count == length
        && index_wire[axis] == length
        && stride_words % 4 == 0
        && extent < i32::MAX - 3
        && shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (ext, upd))| dim + 4 - shape.len() == axis || ext == upd)
        && graph.supports_x_workgroup(256)?
    {
        let data = graph.reshape(data, flat.shape())?;
        let indices = graph.reshape(indices, [1, 1, 1, index_count * 2])?;
        let updates = graph.reshape(updates, [1, 1, 1, update_count * word_width])?;
        let inv_shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  device atomic_int* inv = reinterpret_cast<device atomic_int*>(args.inv.GetHandle());
  for (int t = local; t < {extent}; t += 256) {{
    int base = args.inv.GetAddress(t, 0, 0) * 4;
    atomic_store_explicit(&inv[base + 0], -1, memory_order_relaxed);
    atomic_store_explicit(&inv[base + 1], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[base + 2], {length}, memory_order_relaxed);
    atomic_store_explicit(&inv[base + 3], 0, memory_order_relaxed);
  }}
  if (local == 0) {{
    int fbase = args.inv.GetAddress({extent}, 0, 0) * 4;
    atomic_store_explicit(&inv[fbase + 0], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[fbase + 1], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[fbase + 2], 0, memory_order_relaxed);
    atomic_store_explicit(&inv[fbase + 3], 0, memory_order_relaxed);
  }}
  threadgroup_barrier(mem_flags::mem_device);
  int fbase = args.inv.GetAddress({extent}, 0, 0) * 4;
  for (int i = local; i < {length}; i += 256) {{
    int packed = i * 2;
    int4 idx = args.indices.Read(0, 0, packed / 4);
    int sel = idx[packed % 4];
    int hi = idx[(packed + 1) % 4];
    bool valid = (hi == (sel < 0 ? -1 : 0)) && (sel >= -{extent}) && (sel < {extent});
    if (!valid) {{
      atomic_fetch_or_explicit(&inv[fbase + 0], 1, memory_order_relaxed);
    }} else {{
      if (sel < 0) sel += {extent};
      int base = args.inv.GetAddress(sel, 0, 0) * 4;
      atomic_fetch_max_explicit(&inv[base + 0], i, memory_order_relaxed);
      atomic_fetch_add_explicit(&inv[base + 1], 1, memory_order_relaxed);
      atomic_fetch_min_explicit(&inv[base + 2], i, memory_order_relaxed);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_device);
}}
"#
        );
        // SAFETY: `inv` has `extent + 1` int4 slots (`0..extent` for targets, `extent` for
        // out-of-bounds flag); a single 256-thread workgroup initializes and fills it with
        // device-scope barriers before the scatter shader reads it.
        let inv = unsafe {
            graph.shader(
                &inv_shader,
                &[(c"indices", &indices)],
                &[(c"inv", Tensor::new([1, 1, extent + 1, 4], Scalar::I32)?)],
                Some([256, 1, 1]),
                Some([256, 1, 1]),
            )
        }?[0]
            .clone();

        let grid = super::super::region::builder::word_grid(output_count as usize);
        let [gx, gy, _] = grid;
        let stride = stride_words / 4;
        let write_status = if report_invalid {
            format!(
                "if (slice == 0) {{ args.failed.Write(float4(args.inv.Read({extent}, 0, 0).x != 0 ? 1.0f : 0.0f), 0, 0, 0); }}"
            )
        } else {
            String::new()
        };
        let body = if vector_update {
            format!(
                r#"
  {ty} result;
  if (info.x >= 0) {{
    int outer = slice / ({stride} * {extent});
    int src_slice = outer * ({stride} * {length}) + info.x * {stride} + slice % {stride};
    result = args.values.Read(0, 0, src_slice);
  }} else {{
    result = args.data.Read(0, 0, slice);
  }}
"#
            )
        } else {
            format!(
                r#"
  {ty} result = args.data.Read(0, 0, slice);
  if (info.y == 1) {{
    int outer = slice / ({stride} * {extent});
    int src_slice = outer * ({stride} * {length}) + info.x * {stride} + slice % {stride};
    result += args.values.Read(0, 0, src_slice);
  }} else if (info.y > 1) {{
    int outer = slice / ({stride} * {extent});
    int inner = slice % {stride};
    for (int i = info.z; i <= info.x; ++i) {{
      int packed = i * 2;
      int4 idx = args.indices.Read(0, 0, packed / 4);
      int sel = idx[packed % 4];
      int hi = idx[(packed + 1) % 4];
      if (hi == (sel < 0 ? -1 : 0) && sel >= -{extent} && sel < {extent}) {{
        if (sel < 0) sel += {extent};
        if (sel == target) {{
          result += args.values.Read(0, 0, outer * ({stride} * {length}) + i * {stride} + inner);
        }}
      }}
    }}
  }}
"#
            )
        };
        let scatter_shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int target = (slice / {stride}) % {extent};
  int4 info = args.inv.Read(target, 0, 0);
  {body}
  args.output.Write(result, 0, 0, slice);
  {write_status}
}}
"#
        );
        let mut outputs = vec![(c"output", flat)];
        if report_invalid {
            outputs.push((c"failed", Tensor::new([1, 1, 1, 1], Scalar::F32)?));
        }
        let mut shader_inputs = vec![(c"data", &data), (c"inv", &inv), (c"values", &updates)];
        if single_vector_add {
            shader_inputs.push((c"indices", &indices));
        }
        // SAFETY: validated flat tensor sizes and shared 1D index bounds; each thread
        // writes one disjoint output slice.
        let mut values = unsafe {
            graph.shader(
                &scatter_shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        let failed = values.pop_if(|_| report_invalid);
        return Ok((graph.reshape(&values[0], output.shape())?, failed));
    }
    // A row-aligned slice shares the same index stream across all four
    // destinations. Traverse once and preserve duplicate update order.
    // An elided Expand may leave a single shared row of indices.
    // Keep the update offset row-local even when the index offset is shared.
    let shared_row = index_wire == [1, 1, 1, length];
    let channel_scatter = axis == 3
        && dtype == DataType::Float32
        && extent % 4 == 0
        && (index_shape == update_shape || shared_row)
        && source_shape[..3] == update_wire[..3];
    // Every position on the scatter axis checks the same list of indices.
    // If a four-word invocation cannot straddle that axis, only the first
    // position needs to materialize its flags.
    let (status_words, write_status) = if channel_scatter {
        // Only the first slice writes status. Its group checks every index.
        (
            output_count / extent * 4,
            format!(
                "if (target == 0) {{ args.failed.Write(failed, 0, 0, slice / {}); }}",
                extent / 4
            ),
        )
    } else if extent > 1 && stride_words % 4 == 0 {
        let stride_slices = stride_words / 4;
        (
            output_count * word_width / extent,
            format!(
                "if ((slice / {stride_slices}) % {extent} == 0) {{\n                   int flag_slice = slice / ({stride_slices} * {extent}) * {stride_slices} + slice % {stride_slices};\n                   args.failed.Write(failed, 0, 0, flag_slice);\n}}"
            ),
        )
    } else {
        (
            output_count * word_width,
            "args.failed.Write(failed, 0, 0, slice);".to_owned(),
        )
    };
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, status_words], Scalar::F32)?,
        ));
    }
    let data = graph.reshape(data, flat.shape())?;
    let indices = graph.reshape(indices, [1, 1, 1, index_count * 2])?;
    let updates = graph.reshape(updates, [1, 1, 1, update_count * word_width])?;
    let grid = super::super::region::builder::word_grid((output_count * word_width) as usize);
    let [gx, gy, _] = grid;
    let [_, h, w, c] = source_shape;
    let [ib, ih, iw, ic] = update_wire;
    let checked_index = super::super::gather_elements::CHECKED_INDEX;
    let read_index = if index_shape == update_shape {
        checked_index.to_owned()
    } else if channel_scatter {
        checked_index.replace("element * 2", "i * 2")
    } else {
        let [_, h, w, c] = index_wire;
        format!(
            "int index_element = (((index_b % {} * {h} + index_y % {h}) * {w} + index_x % {w}) * {c}) + index_c % {c};\n{}",
            index_wire[0],
            checked_index.replace("element * 2", "index_element * 2"),
        )
    };
    // Each complete subgroup covers 128 channels in one row. For sparse
    // updates, skip entire chunks with no destinations in that interval.
    let cooperative = channel_scatter
        && extent % 128 == 0
        && gx % 32 == 0
        && length >= 32
        && length <= extent / 8
        && graph.supports_subgroup_32()?;
    let source = if cooperative {
        SCATTER_CHANNELS_COOPERATIVE
    } else if channel_scatter {
        SCATTER_CHANNELS
    } else {
        SCATTER_CHECKED
    };
    let mut shader = source
        .replace("READ_INDEX", &read_index)
        .replace("UPDATE_VALUE", &update)
        .replace(
            "WRITE_STATUS",
            if report_invalid { &write_status } else { "" },
        )
        .replace("RESULT_TYPE", ty)
        .replace("WORD_WIDTH", &word_width.to_string())
        .replace(
            "LANE_STEP",
            &(if vector_update { 4 } else { word_width }).to_string(),
        );
    for (name, value) in [
        ("GRID_X", gx),
        ("GRID_Y", gy),
        ("DATA_H", h),
        ("DATA_W", w),
        ("DATA_C", c),
        ("INDEX_B", ib),
        ("INDEX_H", ih),
        ("INDEX_W", iw),
        ("INDEX_C", ic),
        ("SCATTER_AXIS", axis as i32),
        ("AXIS_LENGTH", length),
        ("AXIS_EXTENT", extent),
    ] {
        shader = shader.replace(name, &value.to_string());
    }
    // SAFETY: flat tensor sizes and geometry are validated above. One thread
    // owns each output word, and only validated destinations are matched.
    let values = unsafe {
        graph.shader(
            &shader,
            &[
                (c"data", &data),
                (c"indices", &indices),
                (c"values", &updates),
            ],
            &outputs,
            Some(grid.map(|n| n as u32)),
            cooperative.then_some([32, 1, 1]),
        )
    }?;
    let result = graph.reshape(&values[0], output.shape())?;
    let failed = values
        .get(1)
        .map(|status| graph.reduce(Reduction::Max, status, 1 << 3))
        .transpose()?;
    Ok((result, failed))
}

/// In-place `ScatterElements` update into an aliased live Metal buffer (`data`
/// is omitted from shader inputs because `output` already holds the committed
/// cache in unified memory; only the validated `[selected, selected+1)` rows
/// for each of the `length >= 1` update rows are written).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_checked_in_place(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    opset: u64,
    indices: &crate::drift::builder::Value,
    updates: &crate::drift::builder::Value,
    shapes: &[Vec<usize>],
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let invalid = || {
        EpError::KernelFailed(
            "Drift in-place ScatterElements requires contiguous 1D-indexed vector-aligned overwrite"
                .into(),
        )
    };
    let [shape, index_shape, update_shape] = shapes else {
        return Err(invalid());
    };
    let axis = elements_axis(node, shape.len()).ok_or_else(invalid)?;
    let reduction = ScatterReduction::parse(node, opset).map_err(EpError::KernelFailed)?;
    let (scalar, ty, elem_align, elem_div) = match dtype {
        DataType::Float32 if !narrow_updates => (Scalar::F32, "float4", 4i32, 1i32),
        DataType::Float16 if narrow_updates => (Scalar::I32, "int4", 8i32, 2i32),
        DataType::Float8E4M3FN if narrow_updates => (Scalar::I32, "int4", 16i32, 4i32),
        _ => return Err(invalid()),
    };
    let source_shape = super::super::bhwc(shape).ok_or_else(invalid)?;
    let update_wire = super::super::bhwc(update_shape).ok_or_else(invalid)?;
    let axis_bhwc = axis + 4 - shape.len();
    let extent = source_shape[axis_bhwc];
    let length = update_wire[axis_bhwc];
    let count = |s: &[usize], limit| {
        checked_numel(s)
            .filter(|&n| n > 0 && n <= limit)
            .map(|n| n as i32)
            .ok_or_else(invalid)
    };
    let output_count = {
        let n = count(shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    let index_count = count(index_shape, (i32::MAX - 3) as usize / 2)?;
    let update_count = {
        let n = count(update_shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    if reduction != ScatterReduction::None
        || length < 1
        || index_count != length
        || !shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (ext, upd))| dim + 4 - shape.len() == axis_bhwc || ext == upd)
    {
        return Err(invalid());
    }
    let flat = Tensor::new([1, 1, 1, output_count], scalar)?;
    let stride_words = {
        let raw_stride = source_shape[axis_bhwc + 1..].iter().product::<i32>();
        if raw_stride % elem_align != 0 {
            return Err(invalid());
        }
        raw_stride / elem_div
    };
    let stride = stride_words / 4;
    let total_slices = update_count / 4;
    let indices = graph.reshape(indices, [1, 1, 1, 2 * length])?;
    let update_width = if narrow_updates {
        update_count
            .checked_mul(elem_div)
            .filter(|&n| n <= i32::MAX - 3)
            .ok_or_else(invalid)?
    } else {
        update_count
    };
    let stored = updates.storage_view()?;
    let grouped = match stored.shape() {
        [1, 1, rows, channels]
            if rows > 1
                && channels > 0
                && channels % 4 == 0
                && rows.checked_mul(channels) == Some(update_width) =>
        {
            Some(channels / 4)
        }
        _ => None,
    };
    let upd_port = if grouped.is_some() {
        stored
    } else {
        graph.reshape(updates, [1, 1, 1, update_width])?
    };
    let read_replacement = if narrow_updates {
        let base = if dtype == DataType::Float8E4M3FN {
            crate::region::word_cast_shader::pack_f8e4m3_scatter_slice()
        } else {
            crate::region::word_cast_shader::pack_f16_scatter_slice()
        };
        if let Some(row_ch_slices) = grouped {
            base.replace(
                &format!(
                    "args.values.Read(0, 0, {elem_div} * source_slice + index / 4)[index % 4]"
                ),
                &format!(
                    "args.values.Read(({elem_div} * source_slice + index / 4) / {row_ch_slices}, 0, ({elem_div} * source_slice + index / 4) % {row_ch_slices})[index % 4]"
                ),
            )
        } else {
            base
        }
    } else if let Some(row_ch_slices) = grouped {
        format!(
            "replacement = args.values.Read(source_slice / {row_ch_slices}, 0, source_slice % {row_ch_slices});"
        )
    } else {
        "replacement = args.values.Read(0, 0, source_slice);".to_owned()
    };
    let grid = super::super::region::builder::word_grid(update_count as usize);
    let [gx, gy, _] = grid;
    let write_status = if !report_invalid {
        ""
    } else if length == 1 {
        "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
    } else {
        "if (head == 0 && inner == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, u);"
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int row_and_head = slice / {stride};
  int u = row_and_head % {length};
  int head = row_and_head / {length};
  int4 idx_vec = args.indices.Read(0, 0, u / 2);
  int selected = (u % 2 == 0) ? idx_vec.x : idx_vec.z;
  int hi = (u % 2 == 0) ? idx_vec.y : idx_vec.w;
  bool valid = hi == (selected < 0 ? -1 : 0)
      && selected >= -{extent} && selected < {extent};
  if (valid && selected < 0) selected += {extent};
  if (valid) {{
    int target_slice = (head * {extent} + selected) * {stride} + inner;
    int source_slice = slice;
    {ty} replacement;
    {read_replacement}
    args.output.Write(replacement, 0, 0, target_slice);
  }}
  {write_status}
}}
"#
    );
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        let failed_channels = if length == 1 { 1 } else { length * 4 };
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, failed_channels], Scalar::F32)?,
        ));
    }
    // SAFETY: `output` aliases the caller's live MetalSharedTensor; only the
    // validated rows `[selected, selected+1)` are written on success, and zero
    // bytes are written for any out-of-bounds index.
    let mut values = unsafe {
        graph.shader(
            &shader,
            &[(c"indices", &indices), (c"values", &upd_port)],
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let status = if report_invalid {
        let raw = values.pop().expect("in-place scatter status output");
        Some(if length == 1 {
            raw
        } else {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        })
    } else {
        None
    };
    let res = graph.reshape(&values[0], output.shape())?;
    Ok((res, status))
}

/// Fuse two single-index `ScatterElements` updates sharing identical geometry,
/// axis, dtype, and index tensor (e.g. QSA K and V cache updates) into one
/// 2-output shader, cutting KV scatter dispatches in half (`-10` dispatches).
/// When `data_a` / `data_b` are `None` (`in_place`), writes only the single
/// updated row directly into the caller's aliased `MetalSharedTensor` outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_checked_pair(
    graph: &mut crate::drift::builder::Builder,
    node_a: &Node,
    opset: u64,
    data_a: Option<&crate::drift::builder::Value>,
    data_b: Option<&crate::drift::builder::Value>,
    indices: &crate::drift::builder::Value,
    updates_a: &crate::drift::builder::Value,
    updates_b: &crate::drift::builder::Value,
    shapes: &[Vec<usize>],
    dtype: DataType,
    output_a: crate::drift::builder::Tensor,
    output_b: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let invalid = || {
        EpError::KernelFailed(
            "Drift paired ScatterElements requires matching 1D-indexed vector-aligned caches"
                .into(),
        )
    };
    let [shape, index_shape, update_shape] = shapes else {
        return Err(invalid());
    };
    let axis = elements_axis(node_a, shape.len()).ok_or_else(invalid)?;
    let reduction = ScatterReduction::parse(node_a, opset).map_err(EpError::KernelFailed)?;
    let (scalar, word_width, ty) = match dtype {
        DataType::Float32 if !narrow_updates => (Scalar::F32, 1_i32, "float4"),
        DataType::Float16 | DataType::Float8E4M3FN if narrow_updates => {
            (Scalar::I32, 1_i32, "int4")
        }
        _ => return Err(invalid()),
    };
    let source_shape = super::super::bhwc(shape).ok_or_else(invalid)?;
    let update_wire = super::super::bhwc(update_shape).ok_or_else(invalid)?;
    let axis_bhwc = axis + 4 - shape.len();
    let extent = source_shape[axis_bhwc];
    let length = update_wire[axis_bhwc];
    let count = |s: &[usize], limit| {
        checked_numel(s)
            .filter(|&n| n > 0 && n <= limit)
            .map(|n| n as i32)
            .ok_or_else(invalid)
    };
    let (elem_align, elem_div) = match dtype {
        DataType::Float8E4M3FN => (16, 4),
        DataType::Float16 => (8, 2),
        _ => (4, 1),
    };
    let output_count = {
        let n = count(shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    let index_count = count(index_shape, (i32::MAX - 3) as usize / 2)?;
    let update_count = {
        let n = count(update_shape, (i32::MAX - 3) as usize)?;
        if n % elem_align != 0 {
            return Err(invalid());
        }
        n / elem_div
    };
    let in_place = data_a.is_none() && data_b.is_none();
    if data_a.is_some() != data_b.is_some() {
        return Err(invalid());
    }
    if reduction != ScatterReduction::None
        || length < 1
        || index_count != length
        || !shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .all(|(dim, (ext, upd))| dim + 4 - shape.len() == axis_bhwc || ext == upd)
    {
        return Err(invalid());
    }
    let flat = Tensor::new([1, 1, 1, output_count * word_width], scalar)?;
    let stride_words = {
        let raw_stride = source_shape[axis_bhwc + 1..].iter().product::<i32>();
        if raw_stride % elem_align != 0 {
            return Err(invalid());
        }
        raw_stride / elem_div
    };
    let indices = graph.reshape(indices, [1, 1, 1, 2 * length])?;
    let update_width = if narrow_updates {
        update_count
            .checked_mul(elem_div)
            .filter(|&n| n <= i32::MAX - 3)
            .ok_or_else(invalid)?
    } else {
        update_count
    };
    let bind_upd = |graph: &mut crate::drift::builder::Builder,
                    upd: &crate::drift::builder::Value,
                    port_name: &str|
     -> Result<(crate::drift::builder::Value, String)> {
        let stored = upd.storage_view()?;
        let grouped = match stored.shape() {
            [1, 1, rows, channels]
                if rows > 1
                    && channels > 0
                    && channels % 4 == 0
                    && rows.checked_mul(channels) == Some(update_width) =>
            {
                Some(channels / 4)
            }
            _ => None,
        };
        let port_val = if grouped.is_some() {
            stored
        } else {
            graph.reshape(upd, [1, 1, 1, update_width])?
        };
        let expr = if narrow_updates {
            let base = if dtype == DataType::Float8E4M3FN {
                crate::region::word_cast_shader::pack_f8e4m3_scatter_slice()
            } else {
                crate::region::word_cast_shader::pack_f16_scatter_slice()
            }
            .replace("args.values", &format!("args.{port_name}"));
            if let Some(row_slices) = grouped {
                base.replace(
                    &format!(
                        "args.{port_name}.Read(0, 0, {elem_div} * source_slice + index / 4)[index % 4]"
                    ),
                    &format!(
                        "args.{port_name}.Read(({elem_div} * source_slice + index / 4) / {row_slices}, 0, ({elem_div} * source_slice + index / 4) % {row_slices})[index % 4]"
                    ),
                )
            } else {
                base
            }
        } else if let Some(row_slices) = grouped {
            format!(
                "replacement = args.{port_name}.Read(source_slice / {row_slices}, 0, source_slice % {row_slices});"
            )
        } else {
            format!("replacement = args.{port_name}.Read(0, 0, source_slice);")
        };
        Ok((port_val, expr))
    };
    let (upd_a, read_a) = bind_upd(graph, updates_a, "values_a")?;
    let (upd_b, read_b) = bind_upd(graph, updates_b, "values_b")?;
    let stride = stride_words / 4;
    let write_status = if !report_invalid {
        ""
    } else if !in_place || length == 1 {
        "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
    } else {
        "if (head == 0 && inner == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, u);"
    };
    let mut outputs = vec![(c"output_a", flat), (c"output_b", flat)];
    if report_invalid {
        let failed_channels = if in_place && length > 1 {
            length * 4
        } else {
            1
        };
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, failed_channels], Scalar::F32)?,
        ));
    }
    let mut values = if in_place {
        let total_slices = update_count / 4;
        let grid = super::super::region::builder::word_grid(update_count as usize);
        let [gx, gy, _] = grid;
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int row_and_head = slice / {stride};
  int u = row_and_head % {length};
  int head = row_and_head / {length};
  int4 idx_vec = args.indices.Read(0, 0, u / 2);
  int selected = (u % 2 == 0) ? idx_vec.x : idx_vec.z;
  int hi = (u % 2 == 0) ? idx_vec.y : idx_vec.w;
  bool valid = hi == (selected < 0 ? -1 : 0)
      && selected >= -{extent} && selected < {extent};
  if (valid && selected < 0) selected += {extent};
  if (valid) {{
    int target_slice = (head * {extent} + selected) * {stride} + inner;
    int source_slice = slice;
    {ty} rep_a;
    {ty} rep_b;
    {{
      {ty} replacement;
      {read_a}
      rep_a = replacement;
    }}
    {{
      {ty} replacement;
      {read_b}
      rep_b = replacement;
    }}
    args.output_a.Write(rep_a, 0, 0, target_slice);
    args.output_b.Write(rep_b, 0, 0, target_slice);
  }}
  {write_status}
}}
"#
        );
        // SAFETY: `output_a` and `output_b` alias the caller's live MetalSharedTensor
        // buffers; only validated rows are written on success and 0 bytes on OOB.
        unsafe {
            graph.shader(
                &shader,
                &[
                    (c"indices", &indices),
                    (c"values_a", &upd_a),
                    (c"values_b", &upd_b),
                ],
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    } else {
        let data_a = graph.reshape(data_a.expect("data_a"), flat.shape())?;
        let data_b = graph.reshape(data_b.expect("data_b"), flat.shape())?;
        let grid = super::super::region::builder::word_grid(output_count as usize);
        let [gx, gy, _] = grid;
        let lookup = row_lookup(length, extent, stride);
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output_a.Slices()) return;
  {lookup}
  {ty} rep_a;
  {ty} rep_b;
  if (hit) {{
    int row = slice / ({stride} * {extent});
    int source_slice = (row * {length} + source_row) * {stride} + slice % {stride};
    {{
      {ty} replacement;
      {read_a}
      rep_a = replacement;
    }}
    {{
      {ty} replacement;
      {read_b}
      rep_b = replacement;
    }}
  }} else {{
    rep_a = args.data_a.Read(0, 0, slice);
    rep_b = args.data_b.Read(0, 0, slice);
  }}
  args.output_a.Write(rep_a, 0, 0, slice);
  args.output_b.Write(rep_b, 0, 0, slice);
  {write_status}
}}
"#
        );
        // SAFETY: validated matched flat cache extents; every thread writes one disjoint slice of both caches.
        unsafe {
            graph.shader(
                &shader,
                &[
                    (c"data_a", &data_a),
                    (c"data_b", &data_b),
                    (c"indices", &indices),
                    (c"values_a", &upd_a),
                    (c"values_b", &upd_b),
                ],
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    };
    let status = if report_invalid {
        let raw = values.pop().expect("scatter pair status output");
        Some(if in_place && length > 1 {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        } else {
            raw
        })
    } else {
        None
    };
    let res_a = graph.reshape(&values[0], output_a.shape())?;
    let res_b = graph.reshape(&values[1], output_b.shape())?;
    Ok((res_a, res_b, status))
}

const SCATTER_CHANNELS: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= GRID_X || gy >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;
  float4 result = args.data.Read(0, 0, slice);
  float4 failed = ucl::Init<float4>(0.0f);
  int base = (slice * 4 / AXIS_EXTENT) * AXIS_LENGTH;
  int target = slice * 4 % AXIS_EXTENT;
  for (int i = 0; i < AXIS_LENGTH; ++i) {
    int element = base + i;
    int lane = 0;
    READ_INDEX
    if (selected >= target && selected < target + 4) {
      lane = selected - target;
      UPDATE_VALUE
    }
  }
  args.output.Write(result, 0, 0, slice);
  WRITE_STATUS
}
"#;

// One lane checks each signed index. Each matching lane contributes a
// distinct bit. Visiting set bits from low to high preserves update order,
// including duplicate destinations across consecutive chunks.
const SCATTER_CHANNELS_COOPERATIVE: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;
  int tid = ucl::GetLocalId<0>();
  float4 result = args.data.Read(0, 0, slice);
  float4 failed = ucl::Init<float4>(0.0f);
  int base = (slice * 4 / AXIS_EXTENT) * AXIS_LENGTH;
  int target = slice * 4 % AXIS_EXTENT;
  int tile = target - tid * 4;
  for (int start = 0; start < AXIS_LENGTH; start += 32) {
    int i = start + tid;
    int dest = -1;
    if (i < AXIS_LENGTH) {
      int element = base + i;
      (void)element;  // A shared index row uses i directly.
      int lane = 0;
      // Decoding an invalid index continues the inner loop. Keep that lane in the vote
      // with dest = -1 so all 32 lanes participate.
      do {
        READ_INDEX
        dest = selected;
      } while (false);
    }
    uint mask = simd_sum(dest >= tile && dest < tile + 128 ? 1u << tid : 0u);
    while (mask != 0u) {
      uint owner = ctz(mask);
      int selected = simd_broadcast(dest, owner);
      if (selected >= target && selected < target + 4) {
        int lane = selected - target;
        int element = base + start + int(owner);
        UPDATE_VALUE
      }
      mask &= mask - 1u;
    }
  }
  failed.x = simd_max(failed.x);
  args.output.Write(result, 0, 0, slice);
  WRITE_STATUS
}
"#;
