//! Read complementary last-axis slices directly in a packed GLU.
//! A private row bias can be consumed here with its original rounding point.
use super::*;
pub(in crate::drift::graph) mod wire;
use std::collections::HashSet;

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
    tile: usize,
}

#[cfg(test)]
pub(in super::super) fn find(
    g: &Graph,
    skip: &mut HashSet<NodeId>,
    scratch: usize,
) -> HashMap<NodeId, Gate> {
    let order = g.topological_order().unwrap();
    let mut selection = super::super::selection::Selection::new(g, &order);
    schedule(g, skip, scratch, &mut selection, |_| true)
}
pub(in super::super) fn schedule(
    g: &Graph,
    skip: &mut HashSet<NodeId>,
    scratch: usize,
    selection: &mut super::super::selection::Selection<'_>,
    admit: impl Fn(&Gate) -> bool,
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
        if let Some((gate, private)) = recognize(g, node, captures, skip, scratch)
            && gate.spec().decode(g, scratch).is_some()
            && selection.commit(
                super::super::selection::Candidate::new(node.id(), private),
                skip,
                || admit(&gate),
            )
        {
            result.insert(node.id(), gate);
        }
    }
    result
}

// A partial 32-wide dual projection can cost more than a standalone
// product and gate. Keep complete tiles. For a row tail prefer a wide
// tile only when it spans multiple groups without extra padded rows.
fn gate_tile(rows: usize, width: usize, tile: usize, scratch: usize) -> Option<usize> {
    const WIDE: usize = 64;
    if tile == WIDE || (rows.is_multiple_of(tile) && width.is_multiple_of(tile)) {
        return Some(tile);
    }
    (rows > WIDE
        && width.is_multiple_of(WIDE)
        && rows.next_multiple_of(tile) == rows.next_multiple_of(WIDE)
        && scratch >= 2 * WIDE * WIDE * size_of::<u16>())
    .then_some(WIDE)
}

fn recognize(
    g: &Graph,
    node: &Node,
    captured: &HashSet<ValueId>,
    skip: &HashSet<NodeId>,
    scratch: usize,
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
        && let Some([x, b]) = crate::elementwise::narrow_add_data_first(add, g)
        && half_projection::channel_bias(b, packed.len(), width * 2)
    {
        gate.input = x.id();
        gate.bias = Some(b.id());
        nodes.push(add.id());
    }
    // Only consume a private unscaled product. An intervening Add rounds
    // separately, unlike Gemm with a built-in bias.
    if scratch > 0
        && let Some(gemm) = private(gate.input, if gate.bias.is_some() { 1 } else { 2 })
        && let Some((geo, tile)) = half_projection::Projection::transposed_product(g, gemm, scratch)
        && let Some(tile) = gate_tile(geo.rows, width, tile, scratch)
    {
        gate.projection = Some(Product {
            x: gemm.inputs()[0]?,
            weights: gemm.inputs()[1]?,
            k: geo.k,
            tile,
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
        if let Some(product) = projection {
            let Product {
                x,
                weights,
                k,
                tile,
            } = product;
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
            let source = product.source(elem, self);
            // SAFETY: clamp each input tensor to its own half and skip
            // inactive lanes after the barrier. Tiled Gemm requires N=2*width
            // divisible by eight, so every live four-element store fits.
            let result = unsafe {
                builder.shader(
                    &source,
                    &ports,
                    &[(c"output", target)],
                    Some([128, rows.div_ceil(tile) as u32, width.div_ceil(tile) as u32]),
                    Some([128, 1, 1]),
                )
            }?;
            return Ok(result[0].clone());
        }
        let add = bias_add(
            elem,
            b.is_some(),
            &offset.to_string(),
            &(width - offset).to_string(),
        );
        let body = expression(math, "lane", "u");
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

fn bias_add(elem: &str, biased: bool, offset: &str, other: &str) -> String {
    if biased {
        format!(
            r#"
  device const {elem}* bias = reinterpret_cast<device const {elem}*>(args.bias.GetHandle());
  v = float({elem}(v + float(bias[col + {offset}])));
  u = float({elem}(u + float(bias[col + {other}])));"#
        )
    } else {
        String::new()
    }
}

impl Product {
    fn source(self, elem: &str, gate: &Gate) -> String {
        let Self { k, tile, .. } = self;
        let full =
            gate.width.is_multiple_of(tile) && (gate.count / gate.width).is_multiple_of(tile);
        let biased = gate.bias.is_some();
        let area = tile * tile;
        let elements = 2 * area;
        // Two half values per word. The two projection halves give
        // width bias words and width * depth weight words with no padding.
        let dimensions = if biased {
            "int width = args.bias.Channels(); int depth = args.weights.Channels() / width;"
                .to_owned()
        } else {
            format!("int depth = {k}; int width = args.weights.Channels() / depth;")
        };
        let (offset, other) = if gate.offset != 0 {
            ("width", "0")
        } else {
            ("0", "width")
        };
        let add = bias_add(elem, biased, offset, other);
        let body = expression(gate.math, "lane", "u");
        let (bounds, m, n, guard) = if full {
            (
                String::new(),
                tile.to_string(),
                tile.to_string(),
                String::new(),
            )
        } else {
            (
                "\n  int rows = args.x.Channels() / (depth / 2);".to_owned(),
                format!("min({tile}, rows - row0)"),
                format!("min({tile}, width - col0)"),
                "\n    if (row >= rows || column >= width) continue;".to_owned(),
            )
        };
        format!(
            r#"
MAIN_FUNCTION($0) {{
  device {elem}* x = reinterpret_cast<device {elem}*>(args.x.GetHandle());
  device {elem}* w = reinterpret_cast<device {elem}*>(args.weights.GetHandle());
  device {elem}* y = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  {dimensions}{bounds}
  int row0 = ucl::GetGroupId<1>() * {tile};
  int col0 = ucl::GetGroupId<2>() * {tile};
  auto lhs = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      x + row0 * depth, dextents<int32_t, 2>(depth, {m}));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({tile}, {tile}, mpp::tensor_ops::dynamic_length_v<int>, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm;
  // With relaxed precision disabled, each destination store rounds the
  // product to its ONNX type before the separate bias and activation.
  threadgroup {elem} tile[{elements}];
  #pragma unroll
  for (int side = 0; side < 2; ++side) {{
    auto rhs = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
        w + (col0 + (side == 0 ? {offset} : {other})) * depth, dextents<int32_t, 2>(depth, {n}));
    auto dst = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(
        tile + side * {area}, dextents<int32_t, 2>({tile}, {tile}));
    mm.run(lhs, rhs, dst);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int i = ucl::GetLocalId<0>() * 4; i < {area}; i += 128 * 4) {{
    int row = row0 + i / {tile};
    int column = col0 + i % {tile};{guard}
    {elem}4 packed;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {{
      int col = column + d;
      float v = float(tile[i+d]);
      float u = float(tile[i+{area}+d]);
      {add}
      {body}
      packed[d] = {elem}(result);
    }}
    reinterpret_cast<device packed_uint2*>(y)[(row * width + column) / 4] = as_type<uint2>(packed);
  }}
}}
"#
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_gate_reuses_metal_source_across_widths() {
        let source = |dims, biased, reverse| {
            let (g, _, _) = super::super::tests::projected_gate(
                "GeGLU",
                DataType::Float16,
                dims,
                biased,
                reverse,
            );
            let gate = find(&g, &mut HashSet::new(), 16384)
                .into_values()
                .next()
                .unwrap();
            gate.projection.unwrap().source("half", &gate)
        };
        for reverse in [true, false] {
            let base = source([8192, 320, 1280], true, reverse);
            assert_eq!(base, source([2048, 640, 2560], true, reverse));
            assert_eq!(base, source([512, 1280, 5120], true, reverse));
            assert_ne!(base, source([512, 1280, 5120], true, !reverse));
            assert_ne!(base, source([513, 1280, 5120], true, reverse));
            let tail = source([129, 136, 68], false, reverse);
            assert_eq!(tail, source([161, 136, 156], false, reverse));
            assert_ne!(tail, source([161, 144, 156], false, reverse));
        }
    }
}
