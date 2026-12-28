//! Read complementary last-axis slices directly in a packed GLU.
//! A private row bias can be consumed here with its original rounding point.
use super::*;
use std::collections::HashSet;

pub(in super::super) struct Gate {
    input: ValueId,
    bias: Option<ValueId>,
    pub(in super::super) output: ValueId,
    width: usize,
    offset: usize,
    count: usize,
    math: Math,
}

pub(in super::super) fn find(g: &Graph, skip: &mut HashSet<NodeId>) -> HashMap<NodeId, Gate> {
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
        if let Some((gate, private)) = recognize(g, node, captures, skip) {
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
        } = *self;
        let elem = if g.value(output).dtype() == DataType::Float16 {
            "half"
        } else {
            "bfloat"
        };
        let x = bind_value(g, builder, values, input)?;
        let b = bias
            .map(|id| bind_value(g, builder, values, id))
            .transpose()?;
        let target = tensor(g, output)?;
        if x.shape() != [1, 1, 1, count as i32]
            || target.shape() != [1, 1, 1, count.div_ceil(2) as i32]
            || b.as_ref()
                .is_some_and(|v| v.shape() != [1, 1, 1, width as i32])
        {
            return Err(invalid("split GLU requires flat packed buffers"));
        }
        let mut ports = vec![(c"src", &x)];
        let add = if let Some(b) = &b {
            ports.push((c"bias", b));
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
        let tail = if count % 2 == 1 {
            format!("if (idx == 0) dest[{count}] = {elem}(0);")
        } else {
            String::new()
        };
        let body = expression(math, "lane", "u");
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
