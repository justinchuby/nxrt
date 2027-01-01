use super::*;

pub(in super::super) fn emit_graph_split(
    graph: &Graph,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    node: &Node,
    opset: u64,
) -> Result<()> {
    if opset < 11 {
        return Err(unsupported(node, "Split requires opset >= 11"));
    }
    let Some(Some(input_id)) = node.inputs().first() else {
        return Err(unsupported(node, "Split missing data input"));
    };
    let dtype = graph.value(*input_id).dtype();
    if !matches!(dtype, DataType::Float32 | DataType::Int64 | DataType::Bool) {
        return Err(unsupported(node, "Split requires FP32, INT64, or BOOL"));
    }
    let shape = logical_shape(graph, *input_id)?;
    let rank = shape.len();
    let raw_axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0);
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank)
        .map_err(|error| unsupported(node, error))?[0];
    let num_outputs = node.outputs().len();
    if let Some(attr_n) = node.attr("num_outputs").and_then(|a| a.as_int())
        && attr_n as usize != num_outputs
    {
        return Err(unsupported(
            node,
            "Split num_outputs disagrees with output count",
        ));
    }
    let extent = shape[axis];
    let sizes: Vec<usize> = if node.inputs().get(1).copied().flatten().is_some() {
        constant_i64(graph, node, 1)?
            .into_iter()
            .map(|v| usize::try_from(v).map_err(|_| unsupported(node, "negative Split size")))
            .collect::<Result<Vec<_>>>()?
    } else if let Some(attr_split) = node.attr("split").and_then(|a| a.as_ints()) {
        attr_split
            .iter()
            .map(|&v| usize::try_from(v).map_err(|_| unsupported(node, "negative Split size")))
            .collect::<Result<Vec<_>>>()?
    } else {
        let chunk = extent.div_ceil(num_outputs);
        let mut remaining = extent;
        (0..num_outputs)
            .map(|_| {
                let take = remaining.min(chunk);
                remaining -= take;
                take
            })
            .collect()
    };
    if sizes.len() != num_outputs || sizes.iter().sum::<usize>() != extent {
        return Err(unsupported(node, "Split sizes do not partition axis"));
    }
    let kept = if dtype == DataType::Float32 {
        retained_axes(&shape)
    } else {
        (0..rank).collect()
    };
    if kept.len() > 4 {
        return Err(unsupported(node, "Split exceeds four non-unit axes"));
    }
    let input = bind_value(graph, builder, values, *input_id)?;
    let mut offset = 0usize;
    for (slot, &size) in sizes.iter().enumerate() {
        let Some(out_id) = node.outputs()[slot] else {
            offset += size;
            continue;
        };
        if graph.value(out_id).dtype() != dtype {
            return Err(unsupported(node, "Split output dtype mismatch"));
        }
        let mut expected = shape.clone();
        expected[axis] = size;
        if expected != logical_shape(graph, out_id)? || size == 0 {
            return Err(unsupported(node, "Split output shape mismatch or empty"));
        }
        let target = tensor(graph, out_id)?.shape();
        let sliced = if size == extent {
            input.clone()
        } else {
            let wire_pos = kept
                .iter()
                .position(|&a| a == axis)
                .ok_or_else(|| unsupported(node, "Split axis not retained in wire shape"))?;
            let wire_axis = 4 - kept.len() + wire_pos;
            let words = if dtype == DataType::Int64 && wire_axis == 3 {
                2
            } else {
                1
            };
            let mut start = [0; 4];
            let mut end = input.shape();
            start[wire_axis] = i32::try_from(offset * words)
                .map_err(|_| unsupported(node, "Split start overflow"))?;
            end[wire_axis] = i32::try_from((offset + size) * words)
                .map_err(|_| unsupported(node, "Split end overflow"))?;
            builder.slice(&input, start, end, [1; 4])?
        };
        let result = if sliced.shape() == target {
            sliced
        } else {
            builder.reshape(&sliced, target)?
        };
        values.insert(out_id, result);
        offset += size;
    }
    Ok(())
}

pub(in super::super) fn emit_graph_reduce_l2(
    builder: &mut Builder,
    input: &Value,
    mask: u32,
) -> Result<Value> {
    let [b, h, w, c] = input.shape();
    let slices = (c as usize).div_ceil(4) as u32;
    // Fast single-pass coalesced ReduceL2 shader when reducing a single non-C axis
    // (`b`, `h`, or `w`), keeping `s = C/4` 100% coalesced with zero squared scratch tensor.
    if mask.count_ones() == 1 && (mask & 8) == 0 {
        let (out_shape, grid, shader) = match mask {
            1 => (
                [1, h, w, c],
                [slices, w as u32, h as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int y = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || x >= {w} || y >= {h}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int bi = 0; bi < {b}; ++bi) {{
    float4 v = args.src.Read(x, y, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, x, y, s, 0);
}}
"#
                ),
            ),
            2 => (
                [b, 1, w, c],
                [slices, w as u32, b as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int bi = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || x >= {w} || bi >= {b}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int yi = 0; yi < {h}; ++yi) {{
    float4 v = args.src.Read(x, yi, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, x, 0, s, bi);
}}
"#
                ),
            ),
            4 => (
                [b, h, 1, c],
                [slices, h as u32, b as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int yi = ucl::GetGlobalId<1>();
  int bi = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || yi >= {h} || bi >= {b}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int xi = 0; xi < {w}; ++xi) {{
    float4 v = args.src.Read(xi, yi, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, 0, yi, s, bi);
}}
"#
                ),
            ),
            _ => unreachable!("validated mask"),
        };
        // SAFETY: grid coordinates and loop bounds match exact `[b, h, w, c]` extents.
        let res = unsafe {
            builder.shader(
                &shader,
                &[(c"src", input)],
                &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                Some(grid),
                None,
            )
        }?;
        return Ok(res[0].clone());
    }
    let sq = builder.binary(Binary::Mul, input, input)?;
    let sum = builder.reduce(crate::drift::builder::Reduction::Sum, &sq, mask)?;
    builder.unary(Unary::Sqrt, &sum)
}

pub(in super::super) fn row_major_strides(dims: &[usize]) -> Result<Vec<i32>> {
    let mut strides = vec![1i32; dims.len()];
    let mut acc = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] =
            i32::try_from(acc).map_err(|_| invalid("high-rank tensor stride exceeds i32 range"))?;
        acc = acc
            .checked_mul(dims[i])
            .ok_or_else(|| invalid("high-rank tensor element count overflows"))?;
    }
    if acc > i32::MAX as usize {
        return Err(invalid("high-rank tensor element count exceeds i32 range"));
    }
    Ok(strides)
}

pub(in super::super) fn emit_nd_tile(
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    in_dims: &[usize],
    out_dims: &[usize],
    out_wire: [i32; 4],
) -> Result<Value> {
    let in_strides = row_major_strides(in_dims).map_err(|e| unsupported(node, e))?;
    let out_strides = row_major_strides(out_dims).map_err(|e| unsupported(node, e))?;
    let [_ib, ih, iw, ic] = input.shape();
    let [ob, oh, ow, oc] = out_wire;
    let mut coord_map = String::new();
    for d in 0..out_dims.len() {
        let os = out_strides[d];
        let id = in_dims[d] as i32;
        let is = in_strides[d];
        coord_map.push_str(&format!(
            "    {{ int coord = rem / {os}; rem -= coord * {os}; in_flat += (coord % {id}) * {is}; }}\n"
        ));
    }
    let slices = (oc as usize).div_ceil(4) as u32;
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
  int base_flat = ((ob * {oh} + oy) * {ow} + ox) * {oc} + os * 4;
  for (int lane = 0; lane < 4; ++lane) {{
    int c_lane = os * 4 + lane;
    if (c_lane >= {oc}) break;
    int rem = base_flat + lane;
    int in_flat = 0;
{coord_map}    int ic_i = in_flat % {ic};
    int t = in_flat / {ic};
    int ix_i = t % {iw};
    t /= {iw};
    int iy_i = t % {ih};
    int ib_i = t / {ih};
    res[lane] = args.src.Read(ix_i, iy_i, ic_i / 4, ib_i)[ic_i % 4];
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: `in_flat` is bounded by input numel and output indices are bounds-checked.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", input)],
            &[(c"output", Tensor::new(out_wire, Scalar::F32)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

pub(in super::super) fn emit_nd_transpose(
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    in_dims: &[usize],
    out_dims: &[usize],
    perm: &[i64],
    (out_wire, scalar): ([i32; 4], Scalar),
) -> Result<Value> {
    let vector = match scalar {
        Scalar::F32 => "float4",
        Scalar::I32 => "int4",
        _ => return Err(unsupported(node, "unsupported transpose storage")),
    };
    if !nxrt_ir::checked_numel(in_dims).is_some_and(|n| n > 0 && n <= i32::MAX as usize) {
        return Err(unsupported(node, "transpose exceeds signed word offsets"));
    }
    let in_strides = row_major_strides(in_dims).map_err(|e| unsupported(node, e))?;
    let out_strides = row_major_strides(out_dims).map_err(|e| unsupported(node, e))?;
    let [_ib, ih, iw, ic] = input.shape();
    let [ob, oh, ow, oc] = out_wire;
    let mut coord_map = String::new();
    for (d, &src_axis) in perm.iter().enumerate() {
        let os = out_strides[d];
        let is = in_strides[src_axis as usize];
        coord_map.push_str(&format!(
            "    {{ int coord = rem / {os}; rem -= coord * {os}; in_flat += coord * {is}; }}\n"
        ));
    }
    let slices = (oc as usize).div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  {vector} res = ucl::Init<{vector}>(0);
  int base_flat = ((ob * {oh} + oy) * {ow} + ox) * {oc} + os * 4;
  for (int lane = 0; lane < 4; ++lane) {{
    int c_lane = os * 4 + lane;
    if (c_lane >= {oc}) break;
    int rem = base_flat + lane;
    int in_flat = 0;
{coord_map}    int ic_i = in_flat % {ic};
    int t = in_flat / {ic};
    int ix_i = t % {iw};
    t /= {iw};
    int iy_i = t % {ih};
    int ib_i = t / {ih};
    res[lane] = args.src.Read(ix_i, iy_i, ic_i / 4, ib_i)[ic_i % 4];
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: `perm` is a validated bijection so `in_flat` is strictly within input bounds.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", input)],
            &[(c"output", Tensor::new(out_wire, scalar)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}
