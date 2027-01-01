use super::*;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TensorScatterBounds {
    pub(crate) capacity: usize,
    pub(crate) sequence: usize,
    pub(crate) circular: bool,
}

impl TensorScatterBounds {
    pub(super) fn start(self, row: usize, index: i64) -> Result<usize> {
        let Self {
            capacity,
            sequence,
            circular,
        } = self;
        let start = u64::try_from(index).map_err(|_| {
            EpError::KernelFailed(format!(
                "ML Drift TensorScatter: write_indices[{row}]={index} must be nonnegative"
            ))
        })?;
        if circular {
            Ok((start % capacity as u64) as usize)
        } else if start <= (capacity - sequence) as u64 {
            Ok(start as usize)
        } else {
            Err(EpError::KernelFailed(format!(
                "ML Drift TensorScatter: write_indices[{row}]={index} with update length {sequence} exceeds linear cache capacity {capacity}; use a smaller index or circular mode"
            )))
        }
    }

    pub(crate) fn validate(self, input: &TensorView<'_>) -> Result<()> {
        for (row, index) in nxrt_ep_api::tensor::host::to_dense_i64(input)?
            .into_iter()
            .enumerate()
        {
            self.start(row, index)?;
        }
        Ok(())
    }
}

pub(crate) struct TensorScatterGeometry {
    pub(super) batch: i32,
    pub(super) prefix: i32,
    pub(super) capacity: i32,
    pub(super) sequence: i32,
    pub(super) inner_words: i32,
    pub(super) output_words: i32,
    pub(super) update_words: i32,
    pub(super) word_width: i32,
    pub(super) elem_div: i32,
    pub(super) scalar: crate::drift::builder::Scalar,
    pub(super) ty: &'static str,
    pub(crate) aligned_vector: bool,
    pub(super) circular: bool,
}

pub(crate) fn parse_tensor_scatter_geometry(
    node: &Node,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
    dtype: DataType,
    narrow_updates: bool,
) -> Result<TensorScatterGeometry> {
    use crate::drift::builder::Scalar;

    let invalid = || {
        EpError::KernelFailed(
            "Drift TensorScatter requires matching past_cache and update ranks/dtypes, a non-batch axis, 0 < sequence <= capacity, optional [batch] INT64 write_indices, and bounded geometry"
                .into(),
        )
    };
    let (axis, circular) = tensor_scatter_axis_mode(node, shape.len()).ok_or_else(invalid)?;
    if shape.len() != update_shape.len()
        || shape[axis] == 0
        || update_shape[axis] == 0
        || update_shape[axis] > shape[axis]
        || shape
            .iter()
            .zip(update_shape)
            .enumerate()
            .any(|(d, (a, b))| d != axis && a != b)
        || index_shape.is_some_and(|idx| idx != [shape[0]])
    {
        return Err(invalid());
    }
    let packed_narrow = matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN
    );
    if narrow_updates && !matches!(dtype, DataType::Float16 | DataType::Float8E4M3FN) {
        return Err(invalid());
    }
    let (word_width, elem_align, elem_div, scalar, ty) = match dtype {
        DataType::Float32 => (1i32, 4usize, 1i32, Scalar::F32, "float4"),
        DataType::Float16 | DataType::BFloat16 => (1, 8, 2, Scalar::I32, "int4"),
        DataType::Float8E4M3FN => (1, 16, 4, Scalar::I32, "int4"),
        DataType::Int64 => (2, 1, 1, Scalar::I32, "int4"),
        _ => return Err(invalid()),
    };
    let inner_elems = checked_numel(&shape[axis + 1..]).ok_or_else(invalid)?;
    if packed_narrow && (axis + 1 >= shape.len() || !inner_elems.is_multiple_of(elem_align)) {
        return Err(EpError::KernelFailed(
            "packed narrow TensorScatter requires an aligned non-final sequence axis".into(),
        ));
    }
    let total_elems = checked_numel(shape).ok_or_else(invalid)?;
    let upd_elems = checked_numel(update_shape).ok_or_else(invalid)?;
    if total_elems == 0 || upd_elems == 0 {
        return Err(invalid());
    }
    let to_i32 = |n: usize| {
        i32::try_from(n)
            .ok()
            .filter(|&v| v > 0 && v <= i32::MAX - 3)
            .ok_or_else(invalid)
    };
    let output_words = to_i32((total_elems / elem_div as usize) * word_width as usize)?;
    let update_words = to_i32((upd_elems / elem_div as usize) * word_width as usize)?;
    let inner_words = to_i32((inner_elems / elem_div as usize) * word_width as usize)?;
    let batch = to_i32(shape[0])?;
    let prefix = to_i32(checked_numel(&shape[1..axis]).ok_or_else(invalid)?)?;
    let capacity = to_i32(shape[axis])?;
    let sequence = to_i32(update_shape[axis])?;
    let aligned_vector = (dtype == DataType::Float32 || packed_narrow)
        && inner_words % 4 == 0
        && output_words % 4 == 0;
    Ok(TensorScatterGeometry {
        batch,
        prefix,
        capacity,
        sequence,
        inner_words,
        output_words,
        update_words,
        word_width,
        elem_div,
        scalar,
        ty,
        aligned_vector,
        circular,
    })
}

pub(super) fn tensor_scatter_read_start_snippet(
    has_indices: bool,
    circular: bool,
    capacity: i32,
    sequence: i32,
    batch_var: &str,
) -> String {
    if !has_indices {
        return "bool valid = true; int start = 0;".to_owned();
    }
    let read_lo_hi = format!(
        "int4 idx_vec = args.indices.Read(0, 0, ({batch_var}) / 2);\n  \
         int lo = (({batch_var}) % 2 == 0) ? idx_vec.x : idx_vec.z;\n  \
         int hi = (({batch_var}) % 2 == 0) ? idx_vec.y : idx_vec.w;"
    );
    if circular {
        format!(
            "{read_lo_hi}\n  \
             bool valid = (hi >= 0);\n  \
             uint u_lo = ucl::Reinterpret<int, uint>(lo);\n  \
             uint u_hi = ucl::Reinterpret<int, uint>(hi);\n  \
             uint rem = u_lo % {capacity}u;\n  \
             if (valid && u_hi != 0u) {{\n    \
               uint r = u_hi % {capacity}u;\n    \
               for (int bit = 0; bit < 32; ++bit) {{\n      \
                 r = (r >= {capacity}u - r) ? (r - ({capacity}u - r)) : (r + r);\n    \
               }}\n    \
               rem = (rem >= {capacity}u - r) ? (rem - ({capacity}u - r)) : (rem + r);\n  \
             }}\n  \
             int start = valid ? int(rem) : 0;"
        )
    } else {
        let max_start = (capacity - sequence) as u32;
        format!(
            "{read_lo_hi}\n  \
             bool valid = (hi == 0) && (ucl::Reinterpret<int, uint>(lo) <= {max_start}u);\n  \
             int start = valid ? lo : 0;"
        )
    }
}

pub(super) fn bind_tensor_scatter_update(
    graph: &mut crate::drift::builder::Builder,
    updates: &crate::drift::builder::Value,
    port_name: &str,
    dtype: DataType,
    narrow_updates: bool,
    update_words: i32,
    elem_div: i32,
) -> Result<(crate::drift::builder::Value, String)> {
    let invalid = || EpError::KernelFailed("Drift TensorScatter update size overflow".into());
    let update_width = if narrow_updates {
        update_words
            .checked_mul(elem_div)
            .filter(|&n| n <= i32::MAX - 3)
            .ok_or_else(invalid)?
    } else {
        update_words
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
    let port_val = if grouped.is_some() {
        stored
    } else {
        graph.reshape(updates, [1, 1, 1, update_width])?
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
}

/// Whole-graph `TensorScatter` (ai.onnx opset 24+) lowering with O(1) per-slot
/// linear or circular write addressing, optional `write_indices`, and optional
/// fused FP32 -> FP16/FP8 narrowing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tensor_scatter_checked(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    data: &crate::drift::builder::Value,
    updates: &crate::drift::builder::Value,
    write_indices: Option<&crate::drift::builder::Value>,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let geom = parse_tensor_scatter_geometry(
        node,
        shape,
        update_shape,
        index_shape,
        dtype,
        narrow_updates,
    )?;
    let report_invalid = report_invalid && write_indices.is_some();
    let flat = Tensor::new([1, 1, 1, geom.output_words], geom.scalar)?;
    let data = graph.reshape(data, flat.shape())?;
    let indices = write_indices
        .map(|idx| graph.reshape(idx, [1, 1, 1, 2 * geom.batch]))
        .transpose()?;
    let read_start = tensor_scatter_read_start_snippet(
        indices.is_some(),
        geom.circular,
        geom.capacity,
        geom.sequence,
        "b",
    );
    let hit_expr = if geom.circular {
        format!(
            "int dist = pos - start; if (dist < 0) dist += {}; bool hit = valid && (dist < {}); int u = dist;",
            geom.capacity, geom.sequence
        )
    } else {
        format!(
            "bool hit = valid && (pos >= start) && (pos < start + {}); int u = pos - start;",
            geom.sequence
        )
    };

    if geom.aligned_vector {
        let (upd_port, read_replacement) = bind_tensor_scatter_update(
            graph,
            updates,
            "values",
            dtype,
            narrow_updates,
            geom.update_words,
            geom.elem_div,
        )?;
        let stride = geom.inner_words / 4;
        let grid = super::super::region::builder::word_grid(geom.output_words as usize);
        let [gx, gy, _] = grid;
        let write_status = if !report_invalid {
            ""
        } else if geom.batch == 1 {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            "if (pos == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
        }
        .replace("PREFIX", &geom.prefix.to_string());
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  int inner = slice % {stride};
  int pos_and_group = slice / {stride};
  int pos = pos_and_group % {capacity};
  int group = pos_and_group / {capacity};
  int b = group / {prefix};
  {read_start}
  {hit_expr}
  {ty} replacement;
  if (hit) {{
    int source_slice = (group * {sequence} + u) * {stride} + inner;
    {read_replacement}
  }} else {{
    replacement = args.data.Read(0, 0, slice);
  }}
  args.output.Write(replacement, 0, 0, slice);
  {write_status}
}}
"#,
            capacity = geom.capacity,
            prefix = geom.prefix,
            sequence = geom.sequence,
            ty = geom.ty,
        );
        let mut shader_inputs = vec![(c"data", &data), (c"values", &upd_port)];
        if let Some(idx) = &indices {
            shader_inputs.push((c"indices", idx));
        }
        let mut outputs = vec![(c"output", flat)];
        if report_invalid {
            let failed_ch = if geom.batch == 1 { 1 } else { geom.batch * 4 };
            outputs.push((c"failed", Tensor::new([1, 1, 1, failed_ch], Scalar::F32)?));
        }
        // SAFETY: validated contiguous flat cache/update extents; each thread writes one disjoint output slice.
        let mut values = unsafe {
            graph.shader(
                &shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        let status = if report_invalid {
            let raw = values.pop().expect("tensor_scatter status output");
            Some(if geom.batch == 1 {
                raw
            } else {
                graph.reduce(Reduction::Max, &raw, 1 << 3)?
            })
        } else {
            None
        };
        return Ok((graph.reshape(&values[0], output.shape())?, status));
    }

    if narrow_updates {
        return Err(EpError::KernelFailed(
            "packed narrow TensorScatter requires vector-aligned inner dimension".into(),
        ));
    }
    // General scalar/unaligned elementwise fallback (FP32 unaligned or INT64).
    let upd_port = graph.reshape(updates, [1, 1, 1, geom.update_words])?;
    let grid = super::super::region::builder::word_grid(geom.output_words as usize);
    let [gx, gy, _] = grid;
    let inner_elems = geom.inner_words / geom.word_width;
    let total_elems = geom.output_words / geom.word_width;
    let copy_lane = if geom.word_width == 2 {
        "int src_word = src_elem * 2;\n      \
         int4 uv = args.values.Read(0, 0, src_word / 4);\n      \
         result[lane] = uv[src_word % 4];\n      \
         result[lane + 1] = uv[(src_word % 4) + 1];"
    } else {
        "result[lane] = args.values.Read(0, 0, src_elem / 4)[src_elem % 4];"
    };
    let write_status = if report_invalid {
        "args.failed.Write(failed, 0, 0, slice);"
    } else {
        ""
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  {ty} result = args.data.Read(0, 0, slice);
  float4 failed = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; lane += {word_width}) {{
    int elem = (slice * 4 + lane) / {word_width};
    if (elem >= {total_elems}) continue;
    int inner = elem % {inner_elems};
    int pos_and_group = elem / {inner_elems};
    int pos = pos_and_group % {capacity};
    int group = pos_and_group / {capacity};
    int b = group / {prefix};
    {read_start}
    if (!valid) failed[lane] = 1.0f;
    {hit_expr}
    if (hit) {{
      int src_elem = (group * {sequence} + u) * {inner_elems} + inner;
      {copy_lane}
    }}
  }}
  args.output.Write(result, 0, 0, slice);
  {write_status}
}}
"#,
        ty = geom.ty,
        word_width = geom.word_width,
        capacity = geom.capacity,
        prefix = geom.prefix,
        sequence = geom.sequence,
    );
    let mut shader_inputs = vec![(c"data", &data), (c"values", &upd_port)];
    if let Some(idx) = &indices {
        shader_inputs.push((c"indices", idx));
    }
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        outputs.push((
            c"failed",
            Tensor::new([1, 1, 1, geom.output_words], Scalar::F32)?,
        ));
    }
    // SAFETY: validated flat tensor bounds; each thread owns one disjoint output slice.
    let mut values = unsafe {
        graph.shader(
            &shader,
            &shader_inputs,
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let status = if report_invalid {
        let raw = values.pop().expect("tensor_scatter scalar status output");
        Some(graph.reduce(Reduction::Max, &raw, 1 << 3)?)
    } else {
        None
    };
    Ok((graph.reshape(&values[0], output.shape())?, status))
}

/// In-place `TensorScatter` into an aliased live `MetalSharedTensor` (`data` is
/// omitted because `output` already backs the cache; writes only the `sequence`
/// updated rows per batch/head in O(update_numel)).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tensor_scatter_checked_in_place(
    graph: &mut crate::drift::builder::Builder,
    node: &Node,
    updates: &crate::drift::builder::Value,
    write_indices: Option<&crate::drift::builder::Value>,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
    dtype: DataType,
    output: crate::drift::builder::Tensor,
    report_invalid: bool,
    narrow_updates: bool,
) -> Result<(
    crate::drift::builder::Value,
    Option<crate::drift::builder::Value>,
)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};

    let geom = parse_tensor_scatter_geometry(
        node,
        shape,
        update_shape,
        index_shape,
        dtype,
        narrow_updates,
    )?;
    if !geom.aligned_vector {
        return Err(EpError::KernelFailed(
            "Drift in-place TensorScatter requires vector-aligned inner dimension".into(),
        ));
    }
    let report_invalid = report_invalid && write_indices.is_some();
    let flat = Tensor::new([1, 1, 1, geom.output_words], geom.scalar)?;
    let indices = write_indices
        .map(|idx| graph.reshape(idx, [1, 1, 1, 2 * geom.batch]))
        .transpose()?;
    let (upd_port, read_replacement) = bind_tensor_scatter_update(
        graph,
        updates,
        "values",
        dtype,
        narrow_updates,
        geom.update_words,
        geom.elem_div,
    )?;
    let read_start = tensor_scatter_read_start_snippet(
        indices.is_some(),
        geom.circular,
        geom.capacity,
        geom.sequence,
        "b",
    );
    let target_pos_expr = if geom.circular {
        format!(
            "int target_pos = (start >= {cap} - u) ? (start - ({cap} - u)) : (start + u);",
            cap = geom.capacity
        )
    } else {
        "int target_pos = start + u;".to_owned()
    };
    let stride = geom.inner_words / 4;
    let total_slices = geom.update_words / 4;
    let grid = super::super::region::builder::word_grid(geom.update_words as usize);
    let [gx, gy, _] = grid;
    let write_status = if !report_invalid {
        ""
    } else if geom.batch == 1 {
        "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
    } else {
        "if (u == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
    }
    .replace("PREFIX", &geom.prefix.to_string());
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int u_and_group = slice / {stride};
  int u = u_and_group % {sequence};
  int group = u_and_group / {sequence};
  int b = group / {prefix};
  {read_start}
  if (valid) {{
    {target_pos_expr}
    int target_slice = (group * {capacity} + target_pos) * {stride} + inner;
    int source_slice = slice;
    {ty} replacement;
    {read_replacement}
    args.output.Write(replacement, 0, 0, target_slice);
  }}
  {write_status}
}}
"#,
        sequence = geom.sequence,
        prefix = geom.prefix,
        capacity = geom.capacity,
        ty = geom.ty,
    );
    let mut shader_inputs = vec![(c"values", &upd_port)];
    if let Some(idx) = &indices {
        shader_inputs.push((c"indices", idx));
    }
    let mut outputs = vec![(c"output", flat)];
    if report_invalid {
        let failed_ch = if geom.batch == 1 { 1 } else { geom.batch * 4 };
        outputs.push((c"failed", Tensor::new([1, 1, 1, failed_ch], Scalar::F32)?));
    }
    // SAFETY: `output` aliases the caller's live MetalSharedTensor; only validated
    // `[target_pos]` rows are written, and 0 bytes are written on out-of-bounds indices.
    let mut values = unsafe {
        graph.shader(
            &shader,
            &shader_inputs,
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    let status = if report_invalid {
        let raw = values.pop().expect("in-place tensor_scatter status output");
        Some(if geom.batch == 1 {
            raw
        } else {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        })
    } else {
        None
    };
    Ok((graph.reshape(&values[0], output.shape())?, status))
}

/// Fuse two `TensorScatter` K+V cache updates sharing identical geometry, axis,
/// mode, dtype, and `write_indices` into one 2-output shader (works both
/// in-place and out-of-place for any `sequence >= 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tensor_scatter_checked_pair(
    graph: &mut crate::drift::builder::Builder,
    node_a: &Node,
    data_a: Option<&crate::drift::builder::Value>,
    data_b: Option<&crate::drift::builder::Value>,
    write_indices: Option<&crate::drift::builder::Value>,
    updates_a: &crate::drift::builder::Value,
    updates_b: &crate::drift::builder::Value,
    shape: &[usize],
    update_shape: &[usize],
    index_shape: Option<&[usize]>,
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

    let geom = parse_tensor_scatter_geometry(
        node_a,
        shape,
        update_shape,
        index_shape,
        dtype,
        narrow_updates,
    )?;
    let in_place = data_a.is_none() && data_b.is_none();
    if data_a.is_some() != data_b.is_some() || !geom.aligned_vector {
        return Err(EpError::KernelFailed(
            "Drift paired TensorScatter requires matching aligned caches".into(),
        ));
    }
    let report_invalid = report_invalid && write_indices.is_some();
    let flat = Tensor::new([1, 1, 1, geom.output_words], geom.scalar)?;
    let indices = write_indices
        .map(|idx| graph.reshape(idx, [1, 1, 1, 2 * geom.batch]))
        .transpose()?;
    let (upd_a, read_a) = bind_tensor_scatter_update(
        graph,
        updates_a,
        "values_a",
        dtype,
        narrow_updates,
        geom.update_words,
        geom.elem_div,
    )?;
    let (upd_b, read_b) = bind_tensor_scatter_update(
        graph,
        updates_b,
        "values_b",
        dtype,
        narrow_updates,
        geom.update_words,
        geom.elem_div,
    )?;
    let read_start = tensor_scatter_read_start_snippet(
        indices.is_some(),
        geom.circular,
        geom.capacity,
        geom.sequence,
        "b",
    );
    let stride = geom.inner_words / 4;
    let mut outputs = vec![(c"output_a", flat), (c"output_b", flat)];
    if report_invalid {
        let failed_ch = if geom.batch == 1 { 1 } else { geom.batch * 4 };
        outputs.push((c"failed", Tensor::new([1, 1, 1, failed_ch], Scalar::F32)?));
    }
    let mut values = if in_place {
        let total_slices = geom.update_words / 4;
        let grid = super::super::region::builder::word_grid(geom.update_words as usize);
        let [gx, gy, _] = grid;
        let target_pos_expr = if geom.circular {
            format!(
                "int target_pos = (start >= {cap} - u) ? (start - ({cap} - u)) : (start + u);",
                cap = geom.capacity
            )
        } else {
            "int target_pos = start + u;".to_owned()
        };
        let write_status = if !report_invalid {
            ""
        } else if geom.batch == 1 {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            "if (u == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
        }
        .replace("PREFIX", &geom.prefix.to_string());
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= {total_slices}) return;
  int inner = slice % {stride};
  int u_and_group = slice / {stride};
  int u = u_and_group % {sequence};
  int group = u_and_group / {sequence};
  int b = group / {prefix};
  {read_start}
  if (valid) {{
    {target_pos_expr}
    int target_slice = (group * {capacity} + target_pos) * {stride} + inner;
    int source_slice = slice;
    {ty} rep_a;
    {ty} rep_b;
    {{ {ty} replacement; {read_a} rep_a = replacement; }}
    {{ {ty} replacement; {read_b} rep_b = replacement; }}
    args.output_a.Write(rep_a, 0, 0, target_slice);
    args.output_b.Write(rep_b, 0, 0, target_slice);
  }}
  {write_status}
}}
"#,
            sequence = geom.sequence,
            prefix = geom.prefix,
            capacity = geom.capacity,
            ty = geom.ty,
        );
        let mut shader_inputs = vec![(c"values_a", &upd_a), (c"values_b", &upd_b)];
        if let Some(idx) = &indices {
            shader_inputs.push((c"indices", idx));
        }
        // SAFETY: `output_a`/`output_b` alias live MetalSharedTensors; only validated rows are written.
        unsafe {
            graph.shader(
                &shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    } else {
        let data_a = graph.reshape(data_a.expect("data_a"), flat.shape())?;
        let data_b = graph.reshape(data_b.expect("data_b"), flat.shape())?;
        let grid = super::super::region::builder::word_grid(geom.output_words as usize);
        let [gx, gy, _] = grid;
        let hit_expr = if geom.circular {
            format!(
                "int dist = pos - start; if (dist < 0) dist += {}; bool hit = valid && (dist < {}); int u = dist;",
                geom.capacity, geom.sequence
            )
        } else {
            format!(
                "bool hit = valid && (pos >= start) && (pos < start + {}); int u = pos - start;",
                geom.sequence
            )
        };
        let write_status = if !report_invalid {
            ""
        } else if geom.batch == 1 {
            "if (slice == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, 0);"
        } else {
            "if (pos == 0 && inner == 0 && (group % PREFIX) == 0) args.failed.Write(float4(valid ? 0.0f : 1.0f), 0, 0, b);"
        }
        .replace("PREFIX", &geom.prefix.to_string());
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output_a.Slices()) return;
  int inner = slice % {stride};
  int pos_and_group = slice / {stride};
  int pos = pos_and_group % {capacity};
  int group = pos_and_group / {capacity};
  int b = group / {prefix};
  {read_start}
  {hit_expr}
  {ty} rep_a;
  {ty} rep_b;
  if (hit) {{
    int source_slice = (group * {sequence} + u) * {stride} + inner;
    {{ {ty} replacement; {read_a} rep_a = replacement; }}
    {{ {ty} replacement; {read_b} rep_b = replacement; }}
  }} else {{
    rep_a = args.data_a.Read(0, 0, slice);
    rep_b = args.data_b.Read(0, 0, slice);
  }}
  args.output_a.Write(rep_a, 0, 0, slice);
  args.output_b.Write(rep_b, 0, 0, slice);
  {write_status}
}}
"#,
            capacity = geom.capacity,
            prefix = geom.prefix,
            sequence = geom.sequence,
            ty = geom.ty,
        );
        let mut shader_inputs = vec![
            (c"data_a", &data_a),
            (c"data_b", &data_b),
            (c"values_a", &upd_a),
            (c"values_b", &upd_b),
        ];
        if let Some(idx) = &indices {
            shader_inputs.push((c"indices", idx));
        }
        // SAFETY: validated matched flat cache extents; each thread writes one disjoint slice of both caches.
        unsafe {
            graph.shader(
                &shader,
                &shader_inputs,
                &outputs,
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?
    };
    let status = if report_invalid {
        let raw = values.pop().expect("paired tensor_scatter status output");
        Some(if geom.batch == 1 {
            raw
        } else {
            graph.reduce(Reduction::Max, &raw, 1 << 3)?
        })
    } else {
        None
    };
    let res_a = graph.reshape(&values[0], output_a.shape())?;
    let res_b = graph.reshape(&values[1], output_b.shape())?;
    Ok((res_a, res_b, status))
}
