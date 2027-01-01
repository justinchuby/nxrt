use super::*;

pub(super) fn constant_f32_vec(graph: &Graph, node: &Node, slot: usize) -> Result<Vec<f32>> {
    let id = node.inputs().get(slot).copied().flatten().ok_or_else(|| {
        unsupported(
            node,
            format!("input slot {slot} requires a constant 1D FP32 parameter"),
        )
    })?;
    if let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&id)
        && graph.is_constant_initializer(id)
    {
        if tensor.dtype != DataType::Float32
            || tensor.dims.len() != 1
            || tensor.checked_expected_bytes() != Some(tensor.data.len())
        {
            return Err(unsupported(
                node,
                format!("input slot {slot} has invalid FP32 parameter storage"),
            ));
        }
        return nxrt_ir::read_vec_le::<f32>(&tensor.data).map_err(|error| unsupported(node, error));
    }
    if let Some(producer_id) = graph.value(id).producer() {
        let producer = graph.node(producer_id);
        if producer.is_default_domain() && producer.op_type == "Constant" {
            if let Some(nxrt_ir::Attribute::Tensor(tensor)) = producer.attr("value") {
                if tensor.dtype != DataType::Float32
                    || tensor.dims.len() != 1
                    || tensor.checked_expected_bytes() != Some(tensor.data.len())
                {
                    return Err(unsupported(
                        node,
                        format!("input slot {slot} has invalid Constant FP32 parameter storage"),
                    ));
                }
                return nxrt_ir::read_vec_le::<f32>(&tensor.data)
                    .map_err(|error| unsupported(node, error));
            }
            if let Some(nxrt_ir::Attribute::Floats(values)) = producer.attr("value_floats") {
                return Ok(values.clone());
            }
        }
    }
    Err(unsupported(
        node,
        format!("input slot {slot} requires a constant 1D FP32 parameter"),
    ))
}

pub(in super::super) fn resize_axes(node: &Node, version: u64, rank: usize) -> Option<Vec<usize>> {
    match node.attr("axes") {
        None => Some((0..rank).collect()),
        Some(attr) if version >= 18 => {
            let axes = attr.as_ints()?;
            if axes.is_empty() {
                return None;
            }
            nxrt_ir::squeeze::normalize_axes(axes, rank).ok()
        }
        _ => None,
    }
}

pub(in super::super) fn is_graph_resize(graph: &Graph, node: &Node) -> bool {
    if !node.is_default_domain()
        || node.op_type != "Resize"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || graph.effective_opset(node).unwrap_or(0) < 11
        || node.outputs().len() != 1
    {
        return false;
    }
    let (Some(Some(x_id)), Some(Some(y_id))) = (node.inputs().first(), node.outputs().first())
    else {
        return false;
    };
    if !matches!(
        graph.value(*x_id).dtype(),
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || graph.value(*y_id).dtype() != graph.value(*x_id).dtype()
    {
        return false;
    }
    if graph.value(*x_id).dtype() != DataType::Float32
        && (!cfg!(target_endian = "little")
            || !graph
                .value(*x_id)
                .tensor_shape()
                .is_some_and(|dims| (1..=4).contains(&dims.len())))
    {
        return false;
    }
    let mode = node
        .attr("mode")
        .and_then(|a| a.as_str())
        .unwrap_or("nearest");
    if mode == "linear" {
        let Some(dims) = graph.value(*x_id).tensor_shape() else {
            return false;
        };
        if !(1..=4).contains(&dims.len()) {
            return false;
        }
        let Some(axes) = resize_axes(node, graph.effective_opset(node).unwrap_or(0), dims.len())
        else {
            return false;
        };
        // A full-rank control vector can include the unchanged batch and channel axes.
        let leading = dims.len().saturating_sub(2);
        let spatial = if node.inputs().get(2).copied().flatten().is_some() {
            constant_f32_vec(graph, node, 2).is_ok_and(|scales| {
                scales.len() == axes.len()
                    && axes
                        .iter()
                        .zip(scales)
                        .all(|(&axis, s)| axis >= leading || s == 1.)
            })
        } else {
            constant_i64(graph, node, 3).is_ok_and(|sizes| {
                sizes.len() == axes.len()
                    && axes.iter().zip(sizes).all(|(&axis, n)| {
                        axis >= leading
                            || dims[axis]
                                .as_static()
                                .is_some_and(|dim| usize::try_from(n).ok() == Some(dim))
                    })
            })
        };
        if !spatial {
            return false;
        }
    } else if mode != "nearest" {
        return false;
    }
    let coord_mode = node
        .attr("coordinate_transformation_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("half_pixel");
    if !matches!(
        coord_mode,
        "asymmetric" | "half_pixel" | "pytorch_half_pixel" | "align_corners"
    ) {
        return false;
    }
    let nearest_mode = node
        .attr("nearest_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("round_prefer_floor");
    if !matches!(nearest_mode, "floor" | "ceil" | "round_prefer_floor") {
        return false;
    }
    if node.attr("axes").is_some()
        && !graph.value(*x_id).tensor_shape().is_some_and(|shape| {
            resize_axes(node, graph.effective_opset(node).unwrap_or(0), shape.len()).is_some()
        })
        || node
            .attr("keep_aspect_ratio_policy")
            .and_then(|a| a.as_str())
            .is_some_and(|s| s != "stretch")
        || node
            .attr("antialias")
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0)
        || node
            .attr("exclude_outside")
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0)
    {
        return false;
    }
    if node.attr("axes").is_some()
        && graph
            .value(*x_id)
            .tensor_shape()
            .is_some_and(|s| s.len() > 4)
    {
        let (Ok(input), Ok(output)) = (logical_shape(graph, *x_id), logical_shape(graph, *y_id))
        else {
            return false;
        };
        // Compact singleton axes only when they need no coordinate mapping.
        if input.len() != output.len()
            || retained_axes(&output).len() > 4
            || input.iter().zip(&output).any(|(&x, &y)| y == 1 && x != 1)
        {
            return false;
        }
    }
    let has_scales = node.inputs().get(2).copied().flatten().is_some();
    let has_sizes = node.inputs().get(3).copied().flatten().is_some();
    if !has_scales && !has_sizes {
        return false;
    }
    if has_scales && constant_f32_vec(graph, node, 2).is_err() {
        return false;
    }
    if has_sizes && !has_static_int64_param(graph, node, 3) {
        return false;
    }
    true
}

// Interpolate the two trailing logical dimensions. Both wire formats accumulate
// in FP32. Packed outputs round once, after all contributing taps are summed.
pub(super) fn linear_resize_lane(
    dtype: DataType,
    row: &str,
    col: &str,
    [_, ih, iw, ic]: [i32; 4],
) -> String {
    use crate::region::word_cast_shader::{
        PACK_BF16, PACK_F16, UNPACK_BF16, UNPACK_F16, half_bits,
    };
    let (read, write) = if dtype == DataType::Float32 {
        (
            "float sample_value = args.src.Read(r, oy, c / 4, ob)[c % 4];".to_owned(),
            "res[lane] = value;".to_owned(),
        )
    } else {
        let (unpack, pack) = if dtype == DataType::Float16 {
            (UNPACK_F16, PACK_F16)
        } else {
            (UNPACK_BF16, PACK_BF16)
        };
        (
            format!(
                "int src = ((ob * {ih} + oy) * {iw} + r) * {ic} + c;
            uint bits = {}; {unpack}
            float sample_value = as_type<float>(widened);",
                half_bits("src", "src")
            ),
            format!(
                "uint bits = as_type<uint>(value);
            uint exponent = (bits >> 23u) & 255u;
            uint fraction = bits & 0x7fffffu;
            {pack}
            result[lane / 2] |= as_type<int>(narrowed << ((lane & 1) * 16));"
            ),
        )
    };
    format!(
        r#"
    float row = clamp(float({row}), 0.0f, float({iw} - 1));
    float col = clamp(float({col}), 0.0f, float({ic} - 1));
    float fy = row - float(int(row));
    float fx = col - float(int(col));
    float value = 0.0f;
    for (int dy = 0; dy < 2; ++dy) {{
      int r = int(row) + dy;
      float wy = dy == 0 ? 1.0f - fy : fy;
      if (wy == 0.0f || r >= {iw}) continue;
      for (int dx = 0; dx < 2; ++dx) {{
        int c = int(col) + dx;
        float wx = dx == 0 ? 1.0f - fx : fx;
        if (wx == 0.0f || c >= {ic}) continue;
        {read}
        value += (wy * wx) * sample_value;
      }}
    }}
    {write}"#
    )
}

pub(super) fn resize_scales(
    graph: &Graph,
    node: &Node,
    in_shape: &[usize],
    out_shape: &[usize],
) -> Result<Vec<f32>> {
    let axes = resize_axes(
        node,
        graph.effective_opset(node).unwrap_or(0),
        in_shape.len(),
    )
    .ok_or_else(|| unsupported(node, "invalid Resize axes"))?;
    // Controls follow the declared axis order, not sorted wire order.
    let mut scales = vec![1.0f32; in_shape.len()];
    if node.inputs().get(2).copied().flatten().is_some() {
        let raw = constant_f32_vec(graph, node, 2)?;
        if raw.len() != axes.len() || raw.iter().any(|&v| !v.is_finite() || v <= 0.) {
            return Err(unsupported(node, "Resize invalid scales"));
        }
        for (&axis, scale) in axes.iter().zip(raw) {
            scales[axis] = scale;
        }
    } else {
        let sizes = constant_i64(graph, node, 3)?;
        if sizes.len() != axes.len() {
            return Err(unsupported(node, "Resize invalid sizes"));
        }
        for (&axis, size) in axes.iter().zip(sizes) {
            if usize::try_from(size).ok() != Some(out_shape[axis]) {
                return Err(unsupported(node, "Resize sizes disagree with output"));
            }
            scales[axis] = size as f32 / in_shape[axis] as f32;
        }
    }
    if in_shape
        .iter()
        .zip(out_shape)
        .enumerate()
        .any(|(i, (a, b))| a != b && !axes.contains(&i))
    {
        return Err(unsupported(node, "Resize changed an unselected axis"));
    }
    Ok(scales)
}

/// Plan only a direct filter. Computed FP32 filters use the ordinary
/// padded layout unless an exclusive half-to-float Cast can be elided.
/// Materialize the public resize normally whenever this proof fails.
pub(in super::super) fn resize_call(
    graph: &Graph,
    resize: &Node,
    info: &ffi::NxrtDriftDeviceInfo,
) -> Option<(NodeId, Node)> {
    if resize.op_type != "Resize"
        || info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS) == 0
    {
        return None;
    }
    let [Some(output)] = resize.outputs() else {
        return None;
    };
    let anchor = doubled_conv(graph, resize, *output)?;
    let conv = graph.node(anchor);
    let packed = graph.value(*output).dtype() != DataType::Float32;
    if !crate::region::spatial::doubled_storage(
        packed,
        crate::drift::builder::supports_x(info, 256),
        info.max_workgroup_bytes,
    ) {
        return None;
    }
    let filter = conv.inputs()[1]?;
    if !packed
        && half_conv_weight_source(graph, filter).is_none()
        && !(graph.inputs().contains(&filter) && dense_filter_port(graph, filter).is_some())
    {
        return None;
    }
    let call = fixed::spatial::Spatial::conv(graph, conv, None, resize.inputs()[0]);
    fixed::select(graph, &call)?;
    Some((anchor, call))
}

// Recognize sampling independently of device and filter layout eligibility.
pub(in super::super) fn doubled_conv(
    graph: &Graph,
    node: &Node,
    output: ValueId,
) -> Option<NodeId> {
    if !is_graph_resize(graph, node)
        || graph.outputs().contains(&output)
        || node
            .attr("mode")
            .and_then(|a| a.as_str())
            .unwrap_or("nearest")
            != "nearest"
        || node.attr("coordinate_transformation_mode")?.as_str()? != "asymmetric"
        || node.attr("nearest_mode")?.as_str()? != "floor"
    {
        return None;
    }
    let [(consumer, 0)] = graph.uses(output)[..] else {
        return None;
    };
    let conv = graph.node(consumer);
    if conv.op_type != "Conv"
        || !(is_graph_conv_or_transpose(graph, conv) || packed_convolution(graph, conv))
        || conv.has_runtime_artifact()
        || !conv.overload.is_empty()
        || conv.attr("group").and_then(|a| a.as_int()).unwrap_or(1) != 1
    {
        return None;
    }
    let src = logical_shape(graph, node.inputs()[0]?).ok()?;
    let dst = logical_shape(graph, output).ok()?;
    let [b, c, h, w] = src[..] else { return None };
    // Match the exact floor(float(index) / 2) mapping of the unfused shader.
    if src.contains(&0)
        || h.max(w) > 1 << 23
        || dst != [b, c, h * 2, w * 2]
        || w % 4 != 0
        || resize_scales(graph, node, &src, &dst).ok()? != [1., 1., 2., 2.]
    {
        return None;
    }
    Some(consumer)
}

pub(in super::super) fn emit_graph_resize(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    x: &Value,
    output: ValueId,
) -> Result<Value> {
    let x_id = node.inputs()[0].unwrap();
    let in_shape = logical_shape(graph, x_id)?;
    let out_shape = logical_shape(graph, output)?;
    if in_shape.len() != out_shape.len() || in_shape.contains(&0) || out_shape.contains(&0) {
        return Err(unsupported(node, "Resize rank mismatch or empty shape"));
    }
    let scales = resize_scales(graph, node, &in_shape, &out_shape)?;
    let kept = retained_axes(&out_shape);
    if kept.len() > 4 {
        return Err(unsupported(node, "Resize exceeds four non-unit axes"));
    }
    let in_wire = aligned_wire(&in_shape, &out_shape)
        .ok_or_else(|| unsupported(node, "Resize input exceeds BHWC limits"))?;
    let out_wire = wire_shape(&out_shape)
        .ok_or_else(|| unsupported(node, "Resize output exceeds BHWC limits"))?;
    let mut wire_scales = [1.0f32; 4];
    for (slot, &axis) in kept.iter().enumerate() {
        wire_scales[4 - kept.len() + slot] = scales[axis];
    }
    let coord_mode = node
        .attr("coordinate_transformation_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("half_pixel");
    let nearest_mode = node
        .attr("nearest_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("round_prefer_floor");
    let linear = node.attr("mode").and_then(|a| a.as_str()) == Some("linear");
    if linear && (in_wire[..2] != out_wire[..2] || wire_scales[..2] != [1., 1.]) {
        return Err(unsupported(
            node,
            "linear Resize requires unchanged leading dimensions",
        ));
    }
    let map_expr = |out_var: &str, in_dim: i32, out_dim: i32, scale: f32| -> String {
        if in_dim == out_dim && scale == 1.0 {
            return out_var.to_string();
        }
        let raw = match coord_mode {
            "asymmetric" => format!("(float({out_var}) / {scale:.9e}f)"),
            "half_pixel" => format!("((float({out_var}) + 0.5f) / {scale:.9e}f - 0.5f)"),
            "pytorch_half_pixel" => {
                if out_dim > 1 {
                    format!("((float({out_var}) + 0.5f) / {scale:.9e}f - 0.5f)")
                } else {
                    "0.0f".to_string()
                }
            }
            "align_corners" => {
                if out_dim > 1 {
                    format!(
                        "(float({out_var}) * float({in_m1}) / float({out_m1}))",
                        in_m1 = in_dim - 1,
                        out_m1 = out_dim - 1
                    )
                } else {
                    "0.0f".to_string()
                }
            }
            _ => unreachable!("validated coord_mode"),
        };
        if linear {
            return raw;
        }
        let rounded = match nearest_mode {
            "floor" => format!("int(floor({raw}))"),
            "ceil" => format!("int(ceil({raw}))"),
            "round_prefer_floor" => format!("int(ceil({raw} - 0.5f))"),
            _ => unreachable!("validated nearest_mode"),
        };
        format!("clamp({rounded}, 0, {})", in_dim - 1)
    };
    let [ib, ih, iw, ic] = in_wire;
    let [ob, oh, ow, oc] = out_wire;
    let mb = map_expr("ob", ib, ob, wire_scales[0]);
    let my = map_expr("oy", ih, oh, wire_scales[1]);
    let mx = map_expr("ox", iw, ow, wire_scales[2]);
    let mc = map_expr("oc", ic, oc, wire_scales[3]);
    if graph.value(x_id).dtype() != DataType::Float32 {
        let count = |shape: &[usize]| {
            nxrt_ir::checked_numel(shape)
                .filter(|&v| v <= i32::MAX as usize)
                .ok_or_else(|| unsupported(node, "Resize exceeds packed index limits"))
        };
        count(&in_shape)?;
        let total = count(&out_shape)?;
        if x.shape() != tensor(graph, x_id)?.shape() {
            return Err(unsupported(node, "Resize requires packed input"));
        }
        let target = tensor(graph, output)?;
        let grid = crate::region::builder::word_grid(target.shape()[3] as usize);
        let lane_body = if linear {
            linear_resize_lane(graph.value(x_id).dtype(), &mx, &mc, in_wire)
        } else {
            format!(
                r#"    int src = ((({mb}) * {ih} + ({my})) * {iw} + ({mx})) * {ic} + ({mc});
    int word = args.src.Read(0, 0, src / 8)[(src / 2) % 4];
    uint bits = (as_type<uint>(word) >> ((src & 1) * 16)) & 65535u;
    result[lane / 2] |= as_type<int>(bits << ((lane & 1) * 16));"#
            )
        };
        let body = format!(
            r#"
  int4 result = int4(0);
  for (int lane = 0; lane < 8; ++lane) {{
    int index = slice * 8 + lane;
    if (index >= {total}) break;
    int oc = index % {oc};
    int ox = (index / {oc}) % {ow};
    int oy = (index / {oc} / {ow}) % {oh};
    int ob = index / {oc} / {ow} / {oh};
    {lane_body}
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
        );
        let source = crate::packed_codecs::flat_program(grid, &[&body]);
        // SAFETY: The mapped coordinates are clamped to each input axis,
        // both linear offsets fit i32 and the last partial slice is masked.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"src", x)],
                &[(c"output", target)],
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        return Ok(result[0].clone());
    }
    let x_aligned = if x.shape() == in_wire {
        x.clone()
    } else {
        builder.reshape(x, in_wire)?
    };
    let slices = (oc as usize).div_ceil(4) as u32;
    let lane_body = if linear {
        linear_resize_lane(DataType::Float32, &mx, &mc, in_wire)
    } else {
        format!(
            r#"  int ib = {mb};
  int iy = {my};
  int ix = {mx};
    int ic_i = {mc};
    res[lane] = args.src.Read(ix, iy, ic_i / 4, ib)[ic_i % 4];"#
        )
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int oc = os * 4 + lane;
    if (oc >= {oc}) break;
    {lane_body}
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: coordinates are clamped to `[0, in_dim - 1]` and output writes are bounds-checked.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", &x_aligned)],
            &[(c"output", Tensor::new(out_wire, Scalar::F32)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}
