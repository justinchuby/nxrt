//! Read complementary last-axis slices directly in a packed GLU.
//! A private row bias can be consumed here with its original rounding point.
use super::*;
use std::collections::HashSet;

const TILE: usize = 64;
const AREA: usize = TILE * TILE;
const ELEMENTS: usize = 2 * AREA;

pub(in super::super) fn projection_fits(bytes: u32) -> bool {
    ELEMENTS * size_of::<u16>() <= bytes as usize
}

pub(in super::super) struct Gate {
    input: ValueId,
    bias: Option<ValueId>,
    pub(in super::super) output: ValueId,
    width: usize,
    offset: usize,
    count: usize,
    math: Math,
    projection: Option<Product>,
}

#[derive(Clone, Copy)]
struct Product {
    x: ValueId,
    weights: ValueId,
    k: usize,
}

pub(in super::super) fn find(
    g: &Graph,
    skip: &mut HashSet<NodeId>,
    can_project: bool,
) -> HashMap<NodeId, Gate> {
    let mut result = HashMap::new();
    let mut captured = None;
    for node in g.nodes().values() {
        if !matches!(node.op_type.as_str(), "SwiGLU" | "GeGLU") || skip.contains(&node.id()) {
            continue;
        }
        let captures = captured.get_or_insert_with(|| {
            g.captured_inputs_by_node()
                .into_values()
                .flatten()
                .collect::<HashSet<_>>()
        });
        if let Some((gate, private)) = recognize(g, node, captures, skip, can_project) {
            skip.extend(private);
            result.insert(node.id(), gate);
        }
    }
    result
}

fn recognize(
    g: &Graph,
    node: &Node,
    captured: &HashSet<ValueId>,
    skip: &HashSet<NodeId>,
    can_project: bool,
) -> Option<(Gate, Vec<NodeId>)> {
    let Operation::Standard(math) = parse(g, node, g.effective_opset(node)?)? else {
        return None;
    };
    let ([Some(gate), Some(up)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let dtype = g.value(*output).dtype();
    let shape = logical_shape(g, *output).ok()?;
    let width = *shape.last()?;
    let count = nxrt_ir::checked_numel(&shape).filter(|&n| n > 0 && n <= i32::MAX as usize / 2)?;
    let mut packed = shape.clone();
    *packed.last_mut()? = width * 2;
    let private = |id: ValueId, uses: usize| {
        let producer = g.value(id).producer()?;
        (!skip.contains(&producer)
            && !captured.contains(&id)
            && !g.outputs().contains(&id)
            && g.uses(id).len() == uses)
            .then(|| g.node(producer))
    };
    let slice = |id| {
        let n = private(id, 1)?;
        let src = n.input_values().next()?;
        if n.has_runtime_artifact()
            || !n.overload.is_empty()
            || g.value(src).dtype() != dtype
            || logical_shape(g, id).ok()? != shape
            || logical_shape(g, src).ok()? != packed
        {
            return None;
        }
        let plan = static_slice_plan(g, n, g.effective_opset(n)?, &packed, &shape).ok()?;
        let (last, outer) = plan.split_last()?;
        if outer.iter().any(|a| a.start != 0 || a.step != 1) || last.step != 1 {
            return None;
        }
        Some((n.id(), src, usize::try_from(last.start).ok()?))
    };
    let (first, input, offset) = slice(*gate)?;
    let (second, other, opposite) = slice(*up)?;
    if input != other || !matches!((offset,opposite),(0,w)|(w,0) if w==width) {
        return None;
    }
    let mut nodes = vec![first, second];
    let mut gate = Gate {
        input,
        bias: None,
        output: *output,
        width,
        offset,
        count,
        math,
        projection: None,
    };
    if let Some(add) = private(input, 2)
        && crate::elementwise::narrow_add_ports(add, g, g.effective_opset(add)?).is_some()
        && let [Some(x), Some(b)] = add.inputs()
        && logical_shape(g, *x).ok()? == packed
        && logical_shape(g, *b).ok()? == [width * 2]
    {
        gate.input = *x;
        gate.bias = Some(*b);
        nodes.push(add.id());
    }
    // Only consume a private unscaled product. An intervening Add rounds
    // separately, unlike Gemm with a built-in bias.
    if can_project
        && width.is_multiple_of(TILE)
        && (count / width).is_multiple_of(TILE)
        && let Some(gemm) = private(gate.input, if gate.bias.is_some() { 1 } else { 2 })
        && let Some(geo) = half_projection::Projection::transposed_product(g, gemm)
        && geo.k.is_multiple_of(8)
    {
        gate.projection = Some(Product {
            x: gemm.inputs()[0]?,
            weights: gemm.inputs()[1]?,
            k: geo.k,
        });
        nodes.push(gemm.id());
    }
    Some((gate, nodes))
}

impl Gate {
    pub(in super::super) fn emit(
        &self,
        g: &Graph,
        builder: &mut Builder,
        values: &mut HashMap<ValueId, Value>,
    ) -> Result<Value> {
        let Self {
            input,
            bias,
            output,
            width,
            offset,
            count,
            math,
            projection,
        } = *self;
        let elem = if g.value(output).dtype() == DataType::Float16 {
            "half"
        } else {
            "bfloat"
        };

        let b = bias
            .map(|id| bind_value(g, builder, values, id))
            .transpose()?;
        let target = tensor(g, output)?;
        if target.shape() != [1, 1, 1, count.div_ceil(2) as i32]
            || b.as_ref()
                .is_some_and(|v| v.shape() != [1, 1, 1, width as i32])
        {
            return Err(invalid("split GLU requires flat packed buffers"));
        }
        let add = if b.is_some() {
            format!(
                r#"
  device const {elem}* bias = reinterpret_cast<device const {elem}*>(args.bias.GetHandle());
  v = float({elem}(v + float(bias[col + {offset}])));
  u = float({elem}(u + float(bias[col + {other}])));"#,
                other = width - offset
            )
        } else {
            String::new()
        };
        let body = expression(math, "lane", "u");
        if let Some(Product { x, weights, k }) = projection {
            let x = bind_value(g, builder, values, x)?;
            let weights = bind_value(g, builder, values, weights)?;
            let rows = count / width;
            if x.shape() != [1, 1, 1, (rows * k / 2) as i32]
                || weights.shape() != [1, 1, 1, (width * k) as i32]
            {
                return Err(invalid("projected GLU requires flat packed matrix ports"));
            }
            let mut ports = vec![(c"x", &x), (c"weights", &weights)];
            if let Some(b) = &b {
                ports.push((c"bias", b));
            }
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  device {elem}* x = reinterpret_cast<device {elem}*>(args.x.GetHandle());
  device {elem}* w = reinterpret_cast<device {elem}*>(args.weights.GetHandle());
  device {elem}* y = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  int row0 = ucl::GetGroupId<1>() * {TILE};
  int col0 = ucl::GetGroupId<2>() * {TILE};
  auto lhs = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      x + row0 * {k}, dextents<int32_t, 2>({k}, {TILE}));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({TILE}, {TILE}, mpp::tensor_ops::dynamic_length_v<int>, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm;
  // With relaxed precision disabled, each destination store rounds the
  // product to its ONNX type before the separate bias and activation.
  threadgroup {elem} tile[{ELEMENTS}];
  #pragma unroll
  for (int side = 0; side < 2; ++side) {{
    auto rhs = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
        w + (col0 + (side == 0 ? {offset} : {other})) * {k}, dextents<int32_t, 2>({k}, {TILE}));
    auto dst = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(
        tile + side * {AREA}, dextents<int32_t, 2>({TILE}, {TILE}));
    mm.run(lhs, rhs, dst);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int i = ucl::GetLocalId<0>() * 4; i < {AREA}; i += 128 * 4) {{
    int row = row0 + i / {TILE};
    int column = col0 + i % {TILE};
    {elem}4 packed;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {{
      int col = column + d;
      float v = float(tile[i+d]);
      float u = float(tile[i+{AREA}+d]);
      {add}
      {body}
      packed[d] = {elem}(result);
    }}
    reinterpret_cast<device packed_uint2*>(y)[(row * {width} + column) / 4] = as_type<uint2>(packed);
  }}
}}
"#,
                other = width - offset
            );
            // SAFETY: complete tiles on both halves, validated Gemm
            // dimensions and packed lengths. Each complete tile row is
            // a multiple of four. Packed stores only require word alignment.
            let result = unsafe {
                builder.shader(
                    &source,
                    &ports,
                    &[(c"output", target)],
                    Some([128, (rows / TILE) as u32, (width / TILE) as u32]),
                    Some([128, 1, 1]),
                )
            }?;
            return Ok(result[0].clone());
        }
        let x = bind_value(g, builder, values, input)?;
        if x.shape() != [1, 1, 1, count as i32] {
            return Err(invalid("split GLU requires a flat packed source"));
        }
        let mut ports = vec![(c"src", &x)];
        if let Some(b) = &b {
            ports.push((c"bias", b));
        }
        let tail = if count % 2 == 1 {
            format!("if (idx == 0) dest[{count}] = {elem}(0);")
        } else {
            String::new()
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  uint idx = ucl::GetGlobalId<0>();
  if (idx >= {count}u) return;
  device const {elem}* src = reinterpret_cast<device const {elem}*>(args.src.GetHandle());
  device {elem}* dest = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  uint col = idx % {width}u;
  uint base = idx + (idx - col);
  float v = float(src[base + {offset}]);
  float u = float(src[base + {other}]);
  {add}
  {body}
  dest[idx] = {elem}(result);
  {tail}
}}
"#,
            other = width - offset
        );
        // SAFETY: each thread reads the same column in both halves of a
        // validated row and owns one output. Only thread zero writes padding.
        let result = unsafe {
            builder.shader(
                &source,
                &ports,
                &[(c"output", target)],
                Some([count as u32, 1, 1]),
                None,
            )
        }?;
        Ok(result[0].clone())
    }
}
